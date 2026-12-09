//! Zero-whitespace ultra-dense tiny-skia + fontdue WebP/PNG renderer:
//! `PanelKind::{Line, Scatter, Hist}` with dual Y-axes (`y` | `y2`), per-series X equations (`y@x`),
//! raw-under-smooth, `[id]` zoom badges, right-edge value pills, and `gallery` stitching.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use fontdue::{Font, FontSettings};
use tiny_skia::{
    Color, LineCap, LineJoin, Paint, PathBuilder, Pixmap, PixmapMut, Rect, Stroke, StrokeDash,
    Transform,
};

use crate::data::Table;
use crate::expr::{apply_ema, apply_roll, eval_expr, parse_expr, RollKind};
use crate::summary::fmt_num;
use crate::toon::RenderSpec;

const BG: [u8; 4] = [17, 19, 24, 255];
const PANEL_BG: [u8; 4] = [23, 26, 34, 255];
const BORDER: [u8; 4] = [44, 50, 66, 255];
const GRID: [u8; 4] = [34, 39, 52, 255];
const TEXT_MAIN: [u8; 4] = [230, 234, 244, 255];
const TEXT_DIM: [u8; 4] = [142, 150, 170, 255];
const SEAM_COL: [u8; 4] = [255, 209, 102, 185];

const PALETTE: [[u8; 3]; 8] = [
    [76, 201, 240],  // cyan
    [255, 159, 28],  // amber
    [122, 229, 130], // mint
    [247, 37, 133],  // magenta
    [255, 209, 102], // gold
    [179, 136, 255], // lavender
    [255, 107, 107], // coral
    [46, 196, 182],  // teal
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PanelKind {
    Line,
    Scatter,
    Hist,
}

impl PanelKind {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "line" | "lines" => Ok(Self::Line),
            "scatter" | "pts" => Ok(Self::Scatter),
            "hist" | "histogram" => Ok(Self::Hist),
            _ => Err(format!("unknown panel kind '{s}' (use line, scatter, or hist)")),
        }
    }

    pub fn to_str(self) -> &'static str {
        match self {
            Self::Line => "line",
            Self::Scatter => "scatter",
            Self::Hist => "hist",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum SmoothMode {
    Off,
    Ema(f64),
    Roll(usize),
}

impl SmoothMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        let lo = s.trim().to_ascii_lowercase();
        if lo == "off" || lo == "none" || lo == "0" { return Ok(Self::Off); }
        if let Some(v) = lo.strip_prefix("ema:") {
            let a = v.parse::<f64>().map_err(|_| format!("bad ema smooth '{s}'"))?;
            return Ok(Self::Ema(a.clamp(0.0, 0.9999)));
        }
        if let Some(v) = lo.strip_prefix("roll:") {
            let w = v.parse::<usize>().map_err(|_| format!("bad roll smooth '{s}'"))?;
            return Ok(Self::Roll(w.max(1)));
        }
        if let Ok(a) = lo.parse::<f64>() { return Ok(Self::Ema(a.clamp(0.0, 0.9999))); }
        Err(format!("invalid --smooth '{s}' (use off, ema:0.9, or roll:25)"))
    }

    pub fn to_str(self) -> String {
        match self {
            Self::Off => "off".into(),
            Self::Ema(a) => format!("ema:{a}"),
            Self::Roll(w) => format!("roll:{w}"),
        }
    }

    fn apply(self, v: &[f64]) -> Vec<f64> {
        match self {
            Self::Off => v.to_vec(),
            Self::Ema(a) => apply_ema(v, a),
            Self::Roll(w) => apply_roll(v, w, RollKind::Mean),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YScale {
    Linear,
    Log,
    Symlog,
}

impl YScale {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "lin" | "linear" => Ok(Self::Linear),
            "log" | "log10" => Ok(Self::Log),
            "symlog" => Ok(Self::Symlog),
            _ => Err(format!("invalid scale '{s}' (use lin, log, or symlog)")),
        }
    }

    pub fn to_str(self) -> &'static str {
        match self {
            Self::Linear => "lin",
            Self::Log => "log",
            Self::Symlog => "symlog",
        }
    }

    fn map(self, v: f64) -> f64 {
        match self {
            Self::Linear => v,
            Self::Log => if v > 0.0 { v.log10() } else { f64::NAN },
            Self::Symlog => v.signum() * (1.0 + v.abs()).ln(),
        }
    }

    fn inv(self, u: f64) -> f64 {
        match self {
            Self::Linear => u,
            Self::Log => 10.0_f64.powf(u),
            Self::Symlog => u.signum() * (u.abs().exp() - 1.0),
        }
    }
}

#[derive(Clone, Debug)]
pub struct PanelSpec {
    pub id: String,
    pub kind: PanelKind,
    pub title: String,
    pub y_exprs: Vec<String>,
    pub y2_exprs: Vec<String>,
    pub y_scale: YScale,
    pub y2_scale: YScale,
    pub y_range: Option<(f64, f64)>,
    pub y2_range: Option<(f64, f64)>,
}

impl PanelSpec {
    /// Parse CLI shorthand: `[kind:][Title=][ymin:ymax][log:]e1,e2 | [y2min:y2max][log:]e3`
    pub fn parse_cli(raw: &str, idx: usize, default_scale: YScale) -> Result<Self, String> {
        let mut s = raw.trim();
        let mut kind = PanelKind::Line;
        for (pfx, k) in [("scatter:", PanelKind::Scatter), ("hist:", PanelKind::Hist), ("line:", PanelKind::Line)] {
            if let Some(rest) = s.strip_prefix(pfx) {
                kind = k;
                s = rest.trim();
                break;
            }
        }
        let (title_opt, body) = if let Some((t, b)) = split_top_level_char(s, '=') {
            (Some(t.trim().to_string()), b.trim())
        } else {
            (None, s)
        };
        let (left_raw, right_raw) = match split_top_level_char(body, '|') {
            Some((l, r)) => (l.trim(), Some(r.trim())),
            None => (body, None),
        };
        let (y_range, y_scale, y_exprs) = parse_axis_group(left_raw, default_scale)?;
        if y_exprs.is_empty() {
            return Err(format!("empty panel spec '{raw}'"));
        }
        let (y2_range, y2_scale, y2_exprs) = match right_raw {
            Some(r) if !r.is_empty() => parse_axis_group(r, default_scale)?,
            _ => (None, y_scale, Vec::new()),
        };
        let title = title_opt.unwrap_or_else(|| {
            if y2_exprs.is_empty() {
                y_exprs.join(" / ")
            } else {
                format!("{} | {}", y_exprs.join(","), y2_exprs.join(","))
            }
        });
        Ok(Self {
            id: format!("p{idx}"),
            kind,
            title,
            y_exprs,
            y2_exprs,
            y_scale,
            y2_scale,
            y_range,
            y2_range,
        })
    }
}

fn parse_axis_group(raw: &str, default_scale: YScale) -> Result<(Option<(f64, f64)>, YScale, Vec<String>), String> {
    let mut s = raw.trim();
    let mut range = None;
    if let Some(rest) = s.strip_prefix('[') {
        if let Some(end) = rest.find(']') {
            range = Some(crate::toon::parse_range(&rest[..end])?);
            s = rest[end + 1..].trim();
        }
    }
    let mut scale = default_scale;
    for (pfx, sc) in [("log:", YScale::Log), ("symlog:", YScale::Symlog), ("lin:", YScale::Linear)] {
        if let Some(rest) = s.strip_prefix(pfx) {
            scale = sc;
            s = rest.trim();
            break;
        }
    }
    Ok((range, scale, split_top_level_commas(s)))
}

fn split_top_level_char(s: &str, sep: char) -> Option<(&str, &str)> {
    let (mut depth, mut in_str) = (0i32, false);
    for (i, ch) in s.char_indices() {
        match ch {
            '"' | '\'' => in_str = !in_str,
            '(' | '[' if !in_str => depth += 1,
            ')' | ']' if !in_str => depth -= 1,
            c if c == sep && !in_str && depth == 0 => return Some((&s[..i], &s[i + 1..])),
            _ => {}
        }
    }
    None
}

pub fn split_top_level_commas(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let (mut depth, mut in_str, mut start) = (0i32, false, 0usize);
    for (i, ch) in s.char_indices() {
        match ch {
            '"' | '\'' => in_str = !in_str,
            '(' if !in_str => depth += 1,
            ')' if !in_str => depth -= 1,
            ',' if !in_str && depth == 0 => {
                let p = s[start..i].trim();
                if !p.is_empty() { out.push(p.to_string()); }
                start = i + 1;
            }
            _ => {}
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() { out.push(tail.to_string()); }
    out
}

struct PanelBox {
    px: f32,
    py: f32,
    ph: f32,
    plot_x: f32,
    plot_y: f32,
    plot_w: f32,
    plot_h: f32,
}

pub fn render_spec(tables: &[Table], spec: &RenderSpec, out_path: &Path) -> Result<(), String> {
    if tables.is_empty() || spec.panels.is_empty() {
        return Err("nothing to render".into());
    }
    let font = load_mono_font();
    let mut pix = Pixmap::new(spec.width, spec.height)
        .ok_or_else(|| format!("invalid canvas {}x{}", spec.width, spec.height))?;
    pix.fill(Color::from_rgba8(BG[0], BG[1], BG[2], BG[3]));

    let x_ast = parse_expr(&spec.x)?;
    let x_vecs: Vec<Vec<f64>> = tables.iter().map(|t| eval_expr(&x_ast, t)).collect::<Result<Vec<_>, _>>()?;

    let pad = 5.0_f32;
    let header_h = if spec.title.is_some() { 19.0_f32 } else { 0.0_f32 };
    if let Some(title) = &spec.title {
        draw_text(&mut pix.as_mut(), font.as_ref(), title, pad + 2.0, 3.5, 12.0, TEXT_MAIN);
        let hint = format!("x={}  smooth={}", spec.x, spec.smooth.to_str());
        let tw = measure_text(font.as_ref(), &hint, 10.0);
        draw_text(&mut pix.as_mut(), font.as_ref(), &hint, (spec.width as f32 - pad - tw - 2.0).max(pad), 5.0, 10.0, TEXT_DIM);
    }

    let n = spec.panels.len();
    let cols = spec.cols.unwrap_or_else(|| match n {
        1 => 1,
        2 => 2,
        3..=4 => 2,
        5..=6 => 3,
        7..=9 => 3,
        _ => 4,
    });
    let rows = n.div_ceil(cols);
    let gap = 5.0_f32;
    let pw = ((spec.width as f32 - 2.0 * pad - gap * (cols.saturating_sub(1) as f32)) / cols as f32).max(80.0);
    let ph = ((spec.height as f32 - 2.0 * pad - header_h - gap * (rows.saturating_sub(1) as f32)) / rows as f32).max(60.0);

    for (pi, panel) in spec.panels.iter().enumerate() {
        let px = pad + (pi % cols) as f32 * (pw + gap);
        let py = pad + header_h + (pi / cols) as f32 * (ph + gap);
        fill_rect(&mut pix.as_mut(), px, py, pw, ph, PANEL_BG);
        stroke_rect(&mut pix.as_mut(), px, py, pw, ph, BORDER, 1.0);

        let has_y2 = panel.kind == PanelKind::Line && !panel.y2_exprs.is_empty();
        let right_pad = if has_y2 { 38.0 } else { 4.0 };
        let pb = PanelBox {
            px,
            py,
            ph,
            plot_x: px + 38.0,
            plot_y: py + 3.0,
            plot_w: (pw - 38.0 - right_pad).max(24.0),
            plot_h: (ph - 17.0).max(20.0),
        };

        // Thin exhaustive dispatcher over PanelKind
        match panel.kind {
            PanelKind::Line => render_line_panel(&mut pix.as_mut(), font.as_ref(), tables, &x_vecs, spec, panel, &pb),
            PanelKind::Scatter => render_scatter_panel(&mut pix.as_mut(), font.as_ref(), tables, &x_vecs, spec, panel, &pb),
            PanelKind::Hist => render_hist_panel(&mut pix.as_mut(), font.as_ref(), tables, &x_vecs, spec, panel, &pb),
        }
    }

    save_pixmap(&pix, out_path)
}

struct LineSeries {
    label: String,
    color: [u8; 3],
    right_axis: bool,
    xs: Vec<f64>,
    raw: Vec<f64>,
    smooth: Vec<f64>,
}

fn eval_series_xy(expr_spec: &str, tbl: &Table, default_x: &[f64]) -> Option<(Vec<f64>, Vec<f64>)> {
    let (y_s, x_s) = match split_top_level_char(expr_spec, '@') {
        Some((y, x)) => (y.trim(), Some(x.trim())),
        None => (expr_spec.trim(), None),
    };
    let y = eval_expr(&parse_expr(y_s).ok()?, tbl).ok()?;
    let x = match x_s {
        Some(xs) => eval_expr(&parse_expr(xs).ok()?, tbl).ok()?,
        None => default_x.to_vec(),
    };
    Some((x, y))
}

fn render_line_panel(
    pix: &mut PixmapMut<'_>,
    font: Option<&Font>,
    tables: &[Table],
    x_vecs: &[Vec<f64>],
    spec: &RenderSpec,
    panel: &PanelSpec,
    pb: &PanelBox,
) {
    let compare = tables.len() > 1;
    let use_smooth = !matches!(spec.smooth, SmoothMode::Off);
    let mut series = Vec::new();
    let mut cidx = 0usize;

    for (right_axis, exprs) in [(false, &panel.y_exprs), (true, &panel.y2_exprs)] {
        for (ti, tbl) in tables.iter().enumerate() {
            for expr_str in exprs {
                let Some((xs, raw)) = eval_series_xy(expr_str, tbl, &x_vecs[ti]) else { continue };
                let sm = spec.smooth.apply(&raw);
                let base_lbl = expr_str.split('@').next().unwrap_or(expr_str);
                let lbl = if compare {
                    if exprs.len() == 1 && panel.y2_exprs.is_empty() {
                        tbl.name.clone()
                    } else {
                        format!("{}:{base_lbl}", tbl.name)
                    }
                } else if right_axis {
                    format!("{base_lbl}(R)")
                } else {
                    base_lbl.to_string()
                };
                series.push(LineSeries {
                    label: lbl,
                    color: PALETTE[cidx % PALETTE.len()],
                    right_axis,
                    xs,
                    raw,
                    smooth: sm,
                });
                cidx += 1;
            }
        }
    }

    let (x_min, x_max) = spec.x_range.unwrap_or_else(|| {
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for s in &series {
            for &x in &s.xs {
                if x.is_finite() { lo = lo.min(x); hi = hi.max(x); }
            }
        }
        if lo.is_finite() && hi.is_finite() && (hi - lo).abs() > 1e-12 { (lo, hi) } else { (0.0, 1.0) }
    });

    let compute_y_bounds = |right: bool, scale: YScale, fixed: Option<(f64, f64)>| -> (f64, f64) {
        if let Some((lo, hi)) = fixed {
            return (scale.map(lo), scale.map(hi));
        }
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for s in series.iter().filter(|s| s.right_axis == right) {
            for i in 0..s.xs.len() {
                let x = s.xs[i];
                if !x.is_finite() || x < x_min || x > x_max { continue; }
                for &v in &[s.raw[i], s.smooth[i]] {
                    if v.is_finite() {
                        let m = scale.map(v);
                        if m.is_finite() { lo = lo.min(m); hi = hi.max(m); }
                    }
                }
            }
        }
        if !lo.is_finite() || !hi.is_finite() { (0.0, 1.0) }
        else if (hi - lo).abs() < 1e-12 { (lo - 0.5, hi + 0.5) }
        else { let p = (hi - lo) * 0.06; (lo - p, hi + p) }
    };

    let (y1_lo, y1_hi) = compute_y_bounds(false, panel.y_scale, panel.y_range);
    let has_y2 = !panel.y2_exprs.is_empty();
    let (y2_lo, y2_hi) = if has_y2 {
        compute_y_bounds(true, panel.y2_scale, panel.y2_range)
    } else {
        (y1_lo, y1_hi)
    };

    let map_x = |x: f64| -> f32 {
        let t = ((x - x_min) / (x_max - x_min).max(1e-12)).clamp(0.0, 1.0);
        pb.plot_x + (t as f32) * pb.plot_w
    };
    let map_y_for = |right: bool, y: f64| -> Option<f32> {
        let (sc, lo, hi) = if right { (panel.y2_scale, y2_lo, y2_hi) } else { (panel.y_scale, y1_lo, y1_hi) };
        let m = sc.map(y);
        if !m.is_finite() { return None; }
        let t = (m - lo) / (hi - lo).max(1e-12);
        Some(pb.plot_y + pb.plot_h - (t.clamp(-0.02, 1.02) as f32) * pb.plot_h)
    };

    // Gridlines + left/right Y ticks + bottom X ticks
    draw_axes_grid(pix, font, pb, x_min, x_max, (y1_lo, y1_hi, panel.y_scale), has_y2.then_some((y2_lo, y2_hi, panel.y2_scale)));

    // Stitched resume seams
    if !compare {
        for &(seam_idx, _) in &tables[0].seams {
            if let Some(&sx_val) = x_vecs[0].get(seam_idx) {
                if sx_val.is_finite() && sx_val >= x_min && sx_val <= x_max {
                    let sx = map_x(sx_val);
                    draw_line(pix, sx, pb.plot_y, sx, pb.plot_y + pb.plot_h, SEAM_COL, 1.1, true);
                }
            }
        }
    }

    // Plot series + collect right-edge value pills
    let mut badges: Vec<(f32, String, [u8; 3])> = Vec::new();
    for s in &series {
        let my = |y: f64| map_y_for(s.right_axis, y);
        if use_smooth {
            let raw_pts = collect_screen_pts(&s.xs, &s.raw, x_min, x_max, &map_x, &my, pb.plot_w as usize);
            draw_polyline(pix, &raw_pts, [s.color[0], s.color[1], s.color[2], 55], 1.0);
            let sm_pts = collect_screen_pts(&s.xs, &s.smooth, x_min, x_max, &map_x, &my, pb.plot_w as usize);
            draw_polyline(pix, &sm_pts, [s.color[0], s.color[1], s.color[2], 245], 1.7);
            if let Some((py, val)) = last_valid_in_range(&s.xs, &s.smooth, x_min, x_max, &my) {
                badges.push((py, fmt_num(val), s.color));
            }
        } else {
            let pts = collect_screen_pts(&s.xs, &s.raw, x_min, x_max, &map_x, &my, pb.plot_w as usize);
            draw_polyline(pix, &pts, [s.color[0], s.color[1], s.color[2], 240], 1.5);
            if let Some((py, val)) = last_valid_in_range(&s.xs, &s.raw, x_min, x_max, &my) {
                badges.push((py, fmt_num(val), s.color));
            }
        }
    }

    draw_right_badges(pix, font, pb, badges);
    let legend: Vec<(&str, [u8; 3])> = series.iter().map(|s| (s.label.as_str(), s.color)).collect();
    let sc_tag = if has_y2 && panel.y_scale != panel.y2_scale {
        format!(" [{}|{}]", panel.y_scale.to_str(), panel.y2_scale.to_str())
    } else if panel.y_scale != YScale::Linear {
        format!(" [{}]", panel.y_scale.to_str())
    } else {
        String::new()
    };
    draw_panel_header(pix, font, pb, &panel.id, &format!("{}{sc_tag}", panel.title), &legend);
}

fn render_scatter_panel(
    pix: &mut PixmapMut<'_>,
    font: Option<&Font>,
    tables: &[Table],
    x_vecs: &[Vec<f64>],
    spec: &RenderSpec,
    panel: &PanelSpec,
    pb: &PanelBox,
) {
    // Supports `x:y`, `x:y:color`, or plain `y` (uses global `--x`).
    struct Pts {
        label: String,
        color: [u8; 3],
        pts: Vec<(f64, f64, Option<f64>)>,
    }
    let mut groups = Vec::new();
    let mut cidx = 0usize;
    for (ti, tbl) in tables.iter().enumerate() {
        for expr_str in &panel.y_exprs {
            let parts: Vec<&str> = expr_str.split(':').map(|s| s.trim()).collect();
            let (xv, yv, cv) = match parts.len() {
                1 => (
                    x_vecs[ti].clone(),
                    match parse_expr(parts[0]).and_then(|a| eval_expr(&a, tbl)) { Ok(v) => v, Err(_) => continue },
                    None,
                ),
                2 => (
                    match parse_expr(parts[0]).and_then(|a| eval_expr(&a, tbl)) { Ok(v) => v, Err(_) => continue },
                    match parse_expr(parts[1]).and_then(|a| eval_expr(&a, tbl)) { Ok(v) => v, Err(_) => continue },
                    None,
                ),
                _ => (
                    match parse_expr(parts[0]).and_then(|a| eval_expr(&a, tbl)) { Ok(v) => v, Err(_) => continue },
                    match parse_expr(parts[1]).and_then(|a| eval_expr(&a, tbl)) { Ok(v) => v, Err(_) => continue },
                    parse_expr(parts[2]).and_then(|a| eval_expr(&a, tbl)).ok(),
                ),
            };
            let mut pts = Vec::new();
            for i in 0..xv.len().min(yv.len()) {
                if xv[i].is_finite() && yv[i].is_finite() {
                    let c = cv.as_ref().and_then(|v| v.get(i).copied()).filter(|v| v.is_finite());
                    pts.push((xv[i], yv[i], c));
                }
            }
            groups.push(Pts {
                label: if tables.len() > 1 { tbl.name.clone() } else { expr_str.clone() },
                color: PALETTE[cidx % PALETTE.len()],
                pts,
            });
            cidx += 1;
        }
    }

    let (x_min, x_max) = spec.x_range.unwrap_or_else(|| {
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for g in &groups { for &(x, _, _) in &g.pts { lo = lo.min(x); hi = hi.max(x); } }
        if lo.is_finite() && (hi - lo).abs() > 1e-12 { let p = (hi - lo) * 0.04; (lo - p, hi + p) } else { (0.0, 1.0) }
    });
    let (y_lo, y_hi) = panel.y_range.map(|(a, b)| (panel.y_scale.map(a), panel.y_scale.map(b))).unwrap_or_else(|| {
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for g in &groups {
            for &(x, y, _) in &g.pts {
                if x >= x_min && x <= x_max {
                    let m = panel.y_scale.map(y);
                    if m.is_finite() { lo = lo.min(m); hi = hi.max(m); }
                }
            }
        }
        if lo.is_finite() && (hi - lo).abs() > 1e-12 { let p = (hi - lo) * 0.06; (lo - p, hi + p) } else { (0.0, 1.0) }
    });
    let (mut c_lo, mut c_hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for g in &groups { for &(_, _, c) in &g.pts { if let Some(v) = c { c_lo = c_lo.min(v); c_hi = c_hi.max(v); } } }

    draw_axes_grid(pix, font, pb, x_min, x_max, (y_lo, y_hi, panel.y_scale), None);

    for g in &groups {
        for &(x, y, c) in &g.pts {
            if x < x_min || x > x_max { continue; }
            let m = panel.y_scale.map(y);
            if !m.is_finite() { continue; }
            let sx = pb.plot_x + (((x - x_min) / (x_max - x_min).max(1e-12)) as f32) * pb.plot_w;
            let sy = pb.plot_y + pb.plot_h - (((m - y_lo) / (y_hi - y_lo).max(1e-12)).clamp(0.0, 1.0) as f32) * pb.plot_h;
            let rgb = match c {
                Some(v) if c_hi > c_lo => ramp_color(((v - c_lo) / (c_hi - c_lo)).clamp(0.0, 1.0)),
                _ => g.color,
            };
            fill_rect(pix, sx - 2.0, sy - 2.0, 4.0, 4.0, [rgb[0], rgb[1], rgb[2], 210]);
        }
    }

    let legend: Vec<(&str, [u8; 3])> = groups.iter().map(|g| (g.label.as_str(), g.color)).collect();
    draw_panel_header(pix, font, pb, &panel.id, &panel.title, &legend);
}

fn render_hist_panel(
    pix: &mut PixmapMut<'_>,
    font: Option<&Font>,
    tables: &[Table],
    x_vecs: &[Vec<f64>],
    spec: &RenderSpec,
    panel: &PanelSpec,
    pb: &PanelBox,
) {
    let mut vals: Vec<f64> = Vec::new();
    for (ti, tbl) in tables.iter().enumerate() {
        for expr_str in &panel.y_exprs {
            let Ok(v) = parse_expr(expr_str).and_then(|a| eval_expr(&a, tbl)) else { continue };
            for (i, &y) in v.iter().enumerate() {
                if !y.is_finite() { continue; }
                if let Some((xl, xh)) = spec.x_range {
                    let x = x_vecs[ti].get(i).copied().unwrap_or(f64::NAN);
                    if !x.is_finite() || x < xl || x > xh { continue; }
                }
                vals.push(y);
            }
        }
    }
    if vals.is_empty() {
        draw_panel_header(pix, font, pb, &panel.id, &panel.title, &[]);
        return;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let (v_min, v_max) = panel.y_range.unwrap_or((vals[0], *vals.last().unwrap()));
    let span = (v_max - v_min).max(1e-12);
    let n_bins = 28usize;
    let mut counts = vec![0u32; n_bins];
    for &v in &vals {
        let b = (((v - v_min) / span) * n_bins as f64).floor() as isize;
        counts[b.clamp(0, (n_bins - 1) as isize) as usize] += 1;
    }
    let max_c = (*counts.iter().max().unwrap_or(&1)).max(1) as f64;
    draw_axes_grid(pix, font, pb, v_min, v_max, (0.0, max_c * 1.08, YScale::Linear), None);

    let bw = pb.plot_w / n_bins as f32;
    let col = PALETTE[0];
    for (bi, &cnt) in counts.iter().enumerate() {
        if cnt == 0 { continue; }
        let bh = (cnt as f64 / (max_c * 1.08)) as f32 * pb.plot_h;
        let bx = pb.plot_x + bi as f32 * bw + 0.5;
        let by = pb.plot_y + pb.plot_h - bh;
        fill_rect(pix, bx, by, (bw - 1.0).max(1.0), bh, [col[0], col[1], col[2], 195]);
    }

    // Vertical mean & p95 markers
    let mean = vals.iter().sum::<f64>() / vals.len() as f64;
    let p95 = vals[((vals.len() as f64 * 0.95) as usize).min(vals.len() - 1)];
    for (v, c) in [(mean, [255, 209, 102, 230]), (p95, [247, 37, 133, 230])] {
        let sx = pb.plot_x + (((v - v_min) / span).clamp(0.0, 1.0) as f32) * pb.plot_w;
        draw_line(pix, sx, pb.plot_y, sx, pb.plot_y + pb.plot_h, c, 1.3, true);
    }
    let stats = format!("μ={} p95={}", fmt_num(mean), fmt_num(p95));
    draw_right_badges(pix, font, pb, vec![(pb.plot_y + 14.0, stats, PALETTE[4])]);
    draw_panel_header(pix, font, pb, &panel.id, &panel.title, &[]);
}

fn draw_axes_grid(
    pix: &mut PixmapMut<'_>,
    font: Option<&Font>,
    pb: &PanelBox,
    x_min: f64,
    x_max: f64,
    y1: (f64, f64, YScale),
    y2: Option<(f64, f64, YScale)>,
) {
    for ti in 0..4 {
        let frac = ti as f64 / 3.0;
        let py_line = pb.plot_y + pb.plot_h - (frac as f32) * pb.plot_h;
        draw_line(pix, pb.plot_x, py_line, pb.plot_x + pb.plot_w, py_line, GRID, 1.0, false);

        let y1_val = y1.2.inv(y1.0 + frac * (y1.1 - y1.0));
        let s1 = fmt_num(y1_val);
        let tw = measure_text(font, &s1, 9.5);
        draw_text(
            pix,
            font,
            &s1,
            (pb.plot_x - tw - 3.0).max(pb.px + 1.0),
            (py_line - 4.5).clamp(pb.py + 1.0, pb.py + pb.ph - 12.0),
            9.5,
            TEXT_DIM,
        );
        if let Some((lo2, hi2, sc2)) = y2 {
            let y2_val = sc2.inv(lo2 + frac * (hi2 - lo2));
            let s2 = fmt_num(y2_val);
            draw_text(
                pix,
                font,
                &s2,
                pb.plot_x + pb.plot_w + 3.0,
                (py_line - 4.5).clamp(pb.py + 1.0, pb.py + pb.ph - 12.0),
                9.5,
                [255, 195, 110, 220],
            );
        }
    }
    for ti in 0..4 {
        let frac = ti as f64 / 3.0;
        let px_line = pb.plot_x + (frac as f32) * pb.plot_w;
        draw_line(pix, px_line, pb.plot_y, px_line, pb.plot_y + pb.plot_h, GRID, 1.0, false);
        let sx = fmt_num(x_min + frac * (x_max - x_min));
        let tw = measure_text(font, &sx, 9.5);
        let tx = if ti == 0 {
            px_line
        } else if ti == 3 {
            (px_line - tw).max(pb.plot_x)
        } else {
            (px_line - tw * 0.5).clamp(pb.plot_x, pb.plot_x + pb.plot_w - tw)
        };
        draw_text(pix, font, &sx, tx, pb.plot_y + pb.plot_h + 2.0, 9.5, TEXT_DIM);
    }
}

fn draw_right_badges(pix: &mut PixmapMut<'_>, font: Option<&Font>, pb: &PanelBox, mut badges: Vec<(f32, String, [u8; 3])>) {
    badges.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut prev_y = -1e9_f32;
    for (mut by, txt, col) in badges {
        by = by.clamp(pb.plot_y + 13.0, pb.plot_y + pb.plot_h - 10.0);
        if by - prev_y < 12.0 {
            by = (prev_y + 12.0).min(pb.plot_y + pb.plot_h - 10.0);
        }
        prev_y = by;
        let tw = measure_text(font, &txt, 9.5);
        let bx = (pb.plot_x + pb.plot_w - tw - 5.0).max(pb.plot_x + 2.0);
        fill_rect(pix, bx - 2.0, by - 5.5, tw + 5.0, 11.5, [17, 19, 24, 215]);
        draw_text(pix, font, &txt, bx + 0.5, by - 4.5, 9.5, [col[0], col[1], col[2], 255]);
    }
}

fn draw_panel_header(
    pix: &mut PixmapMut<'_>,
    font: Option<&Font>,
    pb: &PanelBox,
    id: &str,
    title: &str,
    legend: &[(&str, [u8; 3])],
) {
    let hdr = format!("[{id}] {title}");
    let show_leg = legend.len() > 1;
    let tw = measure_text(font, &hdr, 10.0);
    let mut pill_w = tw + 8.0;
    let mut pill_h = 13.5_f32;
    if show_leg {
        let mut lw = 6.0_f32;
        for (lbl, _) in legend {
            lw += 10.0 + measure_text(font, &short_lbl(lbl, 16), 9.0) + 5.0;
        }
        pill_w = pill_w.max(lw.min(pb.plot_w - 6.0));
        pill_h = 24.5;
    }
    fill_rect(pix, pb.plot_x + 2.0, pb.plot_y + 2.0, pill_w.min(pb.plot_w - 4.0), pill_h, [17, 19, 24, 205]);
    draw_text(pix, font, &hdr, pb.plot_x + 5.0, pb.plot_y + 3.5, 10.0, TEXT_MAIN);
    if show_leg {
        let mut lx = pb.plot_x + 5.0;
        let ly = pb.plot_y + 14.5;
        for (lbl, col) in legend {
            let s = short_lbl(lbl, 16);
            let sw = measure_text(font, &s, 9.0);
            if lx + 9.0 + sw > pb.plot_x + pb.plot_w - 3.0 { break; }
            fill_rect(pix, lx, ly + 2.5, 6.0, 5.0, [col[0], col[1], col[2], 255]);
            draw_text(pix, font, &s, lx + 8.0, ly, 9.0, TEXT_DIM);
            lx += 13.0 + sw;
        }
    }
}

pub fn render_gallery(
    inputs: &[PathBuf],
    labels: &[String],
    cols_opt: Option<usize>,
    tile_w_opt: Option<u32>,
    out_path: &Path,
) -> Result<(), String> {
    if inputs.is_empty() { return Err("gallery requires at least one image".into()); }
    let font = load_mono_font();
    let imgs: Vec<Pixmap> = inputs.iter().map(|p| load_pixmap(p)).collect::<Result<Vec<_>, _>>()?;
    let tw = tile_w_opt.unwrap_or_else(|| imgs[0].width().min(800));
    let th = ((imgs[0].height() as f32 * (tw as f32 / imgs[0].width().max(1) as f32)).round() as u32).max(64);
    let cols = cols_opt.unwrap_or(inputs.len().min(4));
    let rows = inputs.len().div_ceil(cols);
    let (hdr, gap, pad) = (19u32, 5u32, 5u32);
    let cw = pad * 2 + cols as u32 * tw + (cols.saturating_sub(1) as u32) * gap;
    let ch = pad * 2 + rows as u32 * (th + hdr) + (rows.saturating_sub(1) as u32) * gap;
    let mut out = Pixmap::new(cw, ch).ok_or_else(|| format!("invalid gallery size {cw}x{ch}"))?;
    out.fill(Color::from_rgba8(BG[0], BG[1], BG[2], BG[3]));

    for (idx, img) in imgs.iter().enumerate() {
        let ox = pad + (idx % cols) as u32 * (tw + gap);
        let oy = pad + (idx / cols) as u32 * (th + hdr + gap);
        fill_rect(&mut out.as_mut(), ox as f32, oy as f32, tw as f32, (th + hdr) as f32, PANEL_BG);
        let lbl = labels.get(idx).cloned().unwrap_or_else(|| {
            inputs[idx].file_stem().and_then(|s| s.to_str()).unwrap_or("img").to_string()
        });
        draw_text(&mut out.as_mut(), font.as_ref(), &lbl, ox as f32 + 5.0, oy as f32 + 3.5, 11.0, TEXT_MAIN);
        let sc = (tw as f32 / img.width().max(1) as f32).min(th as f32 / img.height().max(1) as f32);
        let dx = ox as f32 + (tw as f32 - img.width() as f32 * sc) * 0.5;
        let dy = (oy + hdr) as f32 + (th as f32 - img.height() as f32 * sc) * 0.5;
        let mut paint = tiny_skia::PixmapPaint::default();
        paint.quality = tiny_skia::FilterQuality::Bilinear;
        out.draw_pixmap(0, 0, img.as_ref(), &paint, Transform::from_scale(sc, sc).post_translate(dx, dy), None);
        stroke_rect(&mut out.as_mut(), ox as f32, oy as f32, tw as f32, (th + hdr) as f32, BORDER, 1.0);
    }
    save_pixmap(&out, out_path)
}

fn ramp_color(t: f64) -> [u8; 3] {
    // Smooth cyan -> amber -> magenta perceptually vivid ramp
    let (a, b, f) = if t < 0.5 {
        (PALETTE[0], PALETTE[4], t * 2.0)
    } else {
        (PALETTE[4], PALETTE[3], (t - 0.5) * 2.0)
    };
    [
        (a[0] as f64 + (b[0] as f64 - a[0] as f64) * f) as u8,
        (a[1] as f64 + (b[1] as f64 - a[1] as f64) * f) as u8,
        (a[2] as f64 + (b[2] as f64 - a[2] as f64) * f) as u8,
    ]
}

fn short_lbl(s: &str, max: usize) -> String {
    if s.len() <= max { s.to_string() } else { format!("{}…", &s[..max.saturating_sub(1)]) }
}

fn collect_screen_pts(
    xs: &[f64],
    ys: &[f64],
    x_min: f64,
    x_max: f64,
    map_x: &dyn Fn(f64) -> f32,
    map_y: &dyn Fn(f64) -> Option<f32>,
    plot_w: usize,
) -> Vec<(f32, f32)> {
    let mut raw = Vec::new();
    for i in 0..xs.len().min(ys.len()) {
        let (x, y) = (xs[i], ys[i]);
        if !x.is_finite() || !y.is_finite() || x < x_min || x > x_max { continue; }
        if let Some(py) = map_y(y) { raw.push((map_x(x), py)); }
    }
    if raw.len() <= plot_w.max(64) * 2 { return raw; }
    let mut out = Vec::with_capacity(plot_w * 2);
    let mut i = 0;
    while i < raw.len() {
        let col = raw[i].0.floor() as i32;
        let (first, mut ymin, mut ymax, mut last) = (raw[i], raw[i], raw[i], raw[i]);
        i += 1;
        while i < raw.len() && raw[i].0.floor() as i32 == col {
            let p = raw[i];
            if p.1 < ymin.1 { ymin = p; }
            if p.1 > ymax.1 { ymax = p; }
            last = p;
            i += 1;
        }
        out.push(first);
        if (ymin.1 - first.1).abs() > 0.5 { out.push(ymin); }
        if (ymax.1 - ymin.1).abs() > 0.5 { out.push(ymax); }
        if (last.1 - ymax.1).abs() > 0.5 { out.push(last); }
    }
    out
}

fn last_valid_in_range(xs: &[f64], ys: &[f64], x_min: f64, x_max: f64, map_y: &dyn Fn(f64) -> Option<f32>) -> Option<(f32, f64)> {
    for i in (0..xs.len().min(ys.len())).rev() {
        let (x, y) = (xs[i], ys[i]);
        if x.is_finite() && y.is_finite() && x >= x_min && x <= x_max {
            if let Some(py) = map_y(y) { return Some((py, y)); }
        }
    }
    None
}

fn fill_rect(pix: &mut PixmapMut<'_>, x: f32, y: f32, w: f32, h: f32, rgba: [u8; 4]) {
    let Some(rect) = Rect::from_xywh(x, y, w, h) else { return };
    let mut paint = Paint::default();
    paint.set_color_rgba8(rgba[0], rgba[1], rgba[2], rgba[3]);
    pix.fill_rect(rect, &paint, Transform::identity(), None);
}

fn stroke_rect(pix: &mut PixmapMut<'_>, x: f32, y: f32, w: f32, h: f32, rgba: [u8; 4], width: f32) {
    let mut pb = PathBuilder::new();
    pb.move_to(x + 0.5, y + 0.5);
    pb.line_to(x + w - 0.5, y + 0.5);
    pb.line_to(x + w - 0.5, y + h - 0.5);
    pb.line_to(x + 0.5, y + h - 0.5);
    pb.close();
    let Some(path) = pb.finish() else { return };
    let mut paint = Paint::default();
    paint.set_color_rgba8(rgba[0], rgba[1], rgba[2], rgba[3]);
    pix.stroke_path(&path, &paint, &Stroke { width, ..Stroke::default() }, Transform::identity(), None);
}

fn draw_line(pix: &mut PixmapMut<'_>, x0: f32, y0: f32, x1: f32, y1: f32, rgba: [u8; 4], width: f32, dashed: bool) {
    let mut pb = PathBuilder::new();
    pb.move_to(x0, y0);
    pb.line_to(x1, y1);
    let Some(path) = pb.finish() else { return };
    let mut paint = Paint::default();
    paint.set_color_rgba8(rgba[0], rgba[1], rgba[2], rgba[3]);
    let mut stroke = Stroke { width, ..Stroke::default() };
    if dashed { stroke.dash = StrokeDash::new(vec![4.0, 3.0], 0.0); }
    pix.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
}

fn draw_polyline(pix: &mut PixmapMut<'_>, pts: &[(f32, f32)], rgba: [u8; 4], width: f32) {
    if pts.len() < 2 {
        if let Some(&(x, y)) = pts.first() { fill_rect(pix, x - 1.5, y - 1.5, 3.0, 3.0, rgba); }
        return;
    }
    let mut pb = PathBuilder::new();
    pb.move_to(pts[0].0, pts[0].1);
    for &(x, y) in &pts[1..] { pb.line_to(x, y); }
    let Some(path) = pb.finish() else { return };
    let mut paint = Paint::default();
    paint.set_color_rgba8(rgba[0], rgba[1], rgba[2], rgba[3]);
    paint.anti_alias = true;
    let stroke = Stroke { width, line_cap: LineCap::Round, line_join: LineJoin::Round, ..Stroke::default() };
    pix.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
}

fn load_mono_font() -> Option<Font> {
    for p in [
        "/System/Library/Fonts/SFNSMono.ttf",
        "/System/Library/Fonts/Supplemental/Andale Mono.ttf",
        "/System/Library/Fonts/Monaco.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    ] {
        if let Ok(bytes) = fs::read(p) {
            if let Ok(font) = Font::from_bytes(bytes, FontSettings::default()) { return Some(font); }
        }
    }
    None
}

fn measure_text(font: Option<&Font>, text: &str, size: f32) -> f32 {
    font.map(|f| text.chars().map(|ch| f.metrics(ch, size).advance_width).sum())
        .unwrap_or_else(|| text.len() as f32 * size * 0.6)
}

fn draw_text(pix: &mut PixmapMut<'_>, font: Option<&Font>, text: &str, x: f32, y: f32, size: f32, rgba: [u8; 4]) {
    let Some(f) = font else { return };
    let (w, h) = (pix.width() as i32, pix.height() as i32);
    let data = pix.data_mut();
    let baseline = y + size * 0.82;
    let mut pen_x = x;
    let (ca, sr, sg, sb) = (rgba[3] as f32 / 255.0, rgba[0] as f32, rgba[1] as f32, rgba[2] as f32);
    for ch in text.chars() {
        let (m, bitmap) = f.rasterize(ch, size);
        let (gx, gy) = ((pen_x + m.xmin as f32).round() as i32, (baseline - m.ymin as f32 - m.height as f32).round() as i32);
        for row in 0..m.height {
            let py = gy + row as i32;
            if py < 0 || py >= h { continue; }
            for col in 0..m.width {
                let px = gx + col as i32;
                if px < 0 || px >= w { continue; }
                let cov = bitmap[row * m.width + col];
                if cov == 0 { continue; }
                let a = (cov as f32 / 255.0) * ca;
                let inv = 1.0 - a;
                let idx = ((py * w + px) as usize) * 4;
                data[idx] = (sr * a + data[idx] as f32 * inv).clamp(0.0, 255.0) as u8;
                data[idx + 1] = (sg * a + data[idx + 1] as f32 * inv).clamp(0.0, 255.0) as u8;
                data[idx + 2] = (sb * a + data[idx + 2] as f32 * inv).clamp(0.0, 255.0) as u8;
                data[idx + 3] = (255.0 * a + data[idx + 3] as f32 * inv).clamp(0.0, 255.0) as u8;
            }
        }
        pen_x += m.advance_width;
    }
}

fn save_pixmap(pix: &Pixmap, out_path: &Path) -> Result<(), String> {
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
    }
    let is_webp = out_path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("webp"));
    if !is_webp {
        return pix.save_png(out_path).map_err(|e| format!("write PNG {}: {e}", out_path.display()));
    }
    let png_bytes = pix.encode_png().map_err(|e| format!("encode PNG buffer: {e}"))?;
    let mut child = Command::new("cwebp")
        .args(["-quiet", "-q", "95", "-o"])
        .arg(out_path)
        .args(["--", "-"])
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to run cwebp (install libwebp or use .png): {e}"))?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(&png_bytes).map_err(|e| format!("pipe to cwebp: {e}"))?;
    }
    let out = child.wait_with_output().map_err(|e| format!("cwebp wait: {e}"))?;
    if !out.status.success() {
        return Err(format!("cwebp failed: {}", String::from_utf8_lossy(&out.stderr)));
    }
    Ok(())
}

fn load_pixmap(path: &Path) -> Result<Pixmap, String> {
    let is_webp = path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("webp"));
    if !is_webp {
        return Pixmap::load_png(path).map_err(|e| format!("read PNG {}: {e}", path.display()));
    }
    let out = Command::new("dwebp")
        .arg(path)
        .args(["-o", "-"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| format!("run dwebp for {}: {e}", path.display()))?;
    if !out.status.success() {
        return Err(format!("dwebp failed on {}: {}", path.display(), String::from_utf8_lossy(&out.stderr)));
    }
    Pixmap::decode_png(&out.stdout).map_err(|e| format!("decode dwebp PNG: {e}"))
}

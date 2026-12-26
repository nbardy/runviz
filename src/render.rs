//! Zero-whitespace ultra-dense tiny-skia + fontdue WebP/PNG renderer:
//! `PanelKind::{Line, Scatter, Hist}` with dual Y-axes (`y` | `y2`), per-series X equations (`y@x`),
//! raw-under-smooth, `[id]` zoom badges, right-edge value pills, and `gallery` stitching.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use fontdue::{Font, FontSettings, Metrics};
use tiny_skia::{
    Color, LineCap, LineJoin, Paint, PathBuilder, Pixmap, PixmapMut, Stroke, StrokeDash, Transform,
};

use crate::data::Table;
use crate::expr::{apply_ema, apply_roll, eval_expr, parse_expr, RollKind};
use crate::summary::fmt_num;
use crate::toon::RenderSpec;
use crate::webp_fast::save_webp_fast;

pub(crate) const BG: [u8; 4] = [15, 17, 22, 255];
pub(crate) const PANEL_BG: [u8; 4] = [21, 24, 32, 255];
pub(crate) const BORDER: [u8; 4] = [50, 58, 76, 255];
pub(crate) const GRID: [u8; 4] = [36, 42, 56, 255];
pub(crate) const TEXT_MAIN: [u8; 4] = [240, 244, 252, 255];
pub(crate) const TEXT_DIM: [u8; 4] = [190, 198, 218, 255];
const SEAM_COL: [u8; 4] = [255, 209, 102, 195];

const PALETTE: [[u8; 3]; 16] = [
    [76, 201, 240],  // cyan
    [255, 159, 28],  // amber
    [122, 229, 130], // mint
    [247, 37, 133],  // magenta
    [255, 209, 102], // gold
    [179, 136, 255], // lavender
    [255, 107, 107], // coral
    [46, 196, 182],  // teal
    [144, 224, 239], // ice blue
    [244, 162, 97],  // peach
    [181, 228, 140], // lime
    [255, 133, 192], // pink
    [114, 137, 218], // periwinkle
    [224, 122, 95],  // terracotta
    [6, 214, 160],   // emerald
    [216, 226, 220], // silver
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PanelKind {
    Line,
    Scatter,
    Hist,
    Bar,
    Heatmap,
}

impl PanelKind {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "line" | "lines" => Ok(Self::Line),
            "scatter" | "pts" => Ok(Self::Scatter),
            "hist" | "histogram" => Ok(Self::Hist),
            "bar" | "bars" | "rank" => Ok(Self::Bar),
            "heatmap" | "heat" | "matrix" => Ok(Self::Heatmap),
            _ => Err(format!("unknown panel kind '{s}' (use line, scatter, hist, bar, or heatmap)")),
        }
    }

    pub fn to_str(self) -> &'static str {
        match self {
            Self::Line => "line",
            Self::Scatter => "scatter",
            Self::Hist => "hist",
            Self::Bar => "bar",
            Self::Heatmap => "heatmap",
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
        for (pfx, k) in [
            ("heatmap:", PanelKind::Heatmap),
            ("heat:", PanelKind::Heatmap),
            ("bar:", PanelKind::Bar),
            ("scatter:", PanelKind::Scatter),
            ("hist:", PanelKind::Hist),
            ("line:", PanelKind::Line),
        ] {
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

type AxisGroup = (Option<(f64, f64)>, YScale, Vec<String>);

fn parse_axis_group(raw: &str, default_scale: YScale) -> Result<AxisGroup, String> {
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

pub(crate) struct FontCache {
    font: Option<Font>,
    glyphs: HashMap<(char, u16), (Metrics, Vec<u8>)>,
}

impl FontCache {
    pub(crate) fn load() -> Self {
        Self { font: load_mono_font(), glyphs: HashMap::with_capacity(256) }
    }

    fn get(&mut self, ch: char, size: f32) -> Option<&(Metrics, Vec<u8>)> {
        let f = self.font.as_ref()?;
        let sk = (size * 10.0).round().clamp(10.0, 2000.0) as u16;
        Some(self.glyphs.entry((ch, sk)).or_insert_with(|| f.rasterize(ch, size)))
    }

    pub(crate) fn measure(&mut self, text: &str, size: f32) -> f32 {
        if self.font.is_none() {
            return text.len() as f32 * size * 0.6;
        }
        let mut w = 0.0_f32;
        for ch in text.chars() {
            if let Some((m, _)) = self.get(ch, size) {
                w += m.advance_width;
            }
        }
        w
    }

    pub(crate) fn draw(&mut self, pix: &mut PixmapMut<'_>, text: &str, x: f32, y: f32, size: f32, rgba: [u8; 4]) {
        if self.font.is_none() { return; }
        let (w, h) = (pix.width() as i32, pix.height() as i32);
        let data = pix.data_mut();
        let baseline = y + size * 0.82;
        let mut pen_x = x;
        let (sr, sg, sb, sa) = (rgba[0] as u32, rgba[1] as u32, rgba[2] as u32, rgba[3] as u32);
        for ch in text.chars() {
            let sk = (size * 10.0).round().clamp(10.0, 2000.0) as u16;
            let f = self.font.as_ref().unwrap();
            let (m, bitmap) = self.glyphs.entry((ch, sk)).or_insert_with(|| f.rasterize(ch, size));
            let (gx, gy) = (
                (pen_x + m.xmin as f32).round() as i32,
                (baseline - m.ymin as f32 - m.height as f32).round() as i32,
            );
            let (mw, mh) = (m.width, m.height);
            for row in 0..mh {
                let py = gy + row as i32;
                if py < 0 || py >= h { continue; }
                let row_off = row * mw;
                let dst_row = (py * w) as usize;
                for col in 0..mw {
                    let px = gx + col as i32;
                    if px < 0 || px >= w { continue; }
                    let cov = bitmap[row_off + col] as u32;
                    if cov == 0 { continue; }
                    let a = (cov * sa + 127) / 255;
                    let inv = 255 - a;
                    let idx = (dst_row + px as usize) * 4;
                    data[idx] = ((sr * a + data[idx] as u32 * inv + 127) / 255) as u8;
                    data[idx + 1] = ((sg * a + data[idx + 1] as u32 * inv + 127) / 255) as u8;
                    data[idx + 2] = ((sb * a + data[idx + 2] as u32 * inv + 127) / 255) as u8;
                    data[idx + 3] = 255;
                }
            }
            pen_x += m.advance_width;
        }
    }
}

fn fnv1a_hash4(s: &str) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{:04x}", (h ^ (h >> 32)) as u16)
}

fn strip_common_affixes(items: &[String]) -> Vec<String> {
    if items.len() < 2 {
        return items.to_vec();
    }
    let bytes: Vec<&[u8]> = items.iter().map(|s| s.as_bytes()).collect();
    let min_len = bytes.iter().map(|b| b.len()).min().unwrap_or(0);
    let mut pfx = 0usize;
    while pfx < min_len && bytes.iter().all(|b| b[pfx] == bytes[0][pfx]) {
        pfx += 1;
    }
    // Snap common prefix to a clean delimiter boundary (_, ., /, :, -) if one exists before pfx
    let snap_pfx = if pfx > 0 && pfx < min_len {
        let mut p = pfx;
        while p > 0 && !matches!(bytes[0][p - 1], b'_' | b'.' | b'/' | b':' | b'-') {
            p -= 1;
        }
        p
    } else {
        0
    };
    let mut sfx = 0usize;
    while sfx < min_len.saturating_sub(snap_pfx)
        && bytes.iter().all(|b| b[b.len() - 1 - sfx] == bytes[0][bytes[0].len() - 1 - sfx])
    {
        sfx += 1;
    }
    let snap_sfx = if sfx > 1 {
        let mut s = sfx;
        while s > 0 && !matches!(bytes[0][bytes[0].len() - s], b'_' | b'.' | b'-' | b')') {
            s -= 1;
        }
        s
    } else {
        0
    };
    let stripped: Vec<String> = items
        .iter()
        .map(|s| {
            let end = s.len().saturating_sub(snap_sfx);
            if snap_pfx < end { s[snap_pfx..end].to_string() } else { s.clone() }
        })
        .collect();
    if stripped.iter().any(|s| s.trim().is_empty()) {
        items.to_vec()
    } else {
        stripped
    }
}

pub fn compact_run_keys(raw: &[String]) -> Vec<(String, String)> {
    let diffs = strip_common_affixes(raw);
    let mut out = Vec::with_capacity(raw.len());
    for (i, (orig, diff)) in raw.iter().zip(diffs.iter()).enumerate() {
        let h4 = fnv1a_hash4(orig);
        let tok = diff
            .split(['_', '-', '/', ' '])
            .find(|seg| !seg.is_empty())
            .unwrap_or(diff.as_str());
        let key = if orig.len() <= 12 {
            orig.clone()
        } else if !tok.is_empty() && tok.len() <= 10 && tok.chars().all(|c| c.is_ascii_alphanumeric()) {
            tok.to_string()
        } else {
            format!("r{i}·{h4}")
        };
        out.push((key, h4));
    }
    let mut seen: HashMap<String, usize> = HashMap::new();
    for (k, _) in &out {
        *seen.entry(k.clone()).or_insert(0) += 1;
    }
    for (i, (k, h4)) in out.iter_mut().enumerate() {
        if seen.get(k).copied().unwrap_or(0) > 1 {
            *k = format!("r{i}·{h4}");
        }
    }
    out
}

fn build_compact_run_keys(tables: &[Table]) -> Vec<(String, String)> {
    let raw: Vec<String> = tables.iter().map(|t| t.name.clone()).collect();
    compact_run_keys(&raw)
}

fn split_alias_expr(raw: &str) -> (Option<&str>, &str) {
    let s = raw.trim();
    let bytes = s.as_bytes();
    let (mut depth, mut in_str) = (0i32, false);
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'"' | b'\'' => in_str = !in_str,
            b'(' | b'[' if !in_str => depth += 1,
            b')' | b']' if !in_str => depth -= 1,
            b'=' if !in_str && depth == 0 => {
                let prev = if i > 0 { bytes[i - 1] } else { 0 };
                let next = if i + 1 < bytes.len() { bytes[i + 1] } else { 0 };
                if !matches!(prev, b'=' | b'!' | b'<' | b'>') && next != b'=' {
                    let alias = s[..i].trim();
                    let expr = s[i + 1..].trim();
                    if !alias.is_empty() && !expr.is_empty() {
                        return (Some(alias), expr);
                    }
                }
            }
            _ => {}
        }
    }
    (None, s)
}

const PANEL_PAD: f32 = 6.0;
const PANEL_GAP: f32 = 6.0;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PruneReport {
    pub orig_panels: usize,
    pub kept_panels: usize,
    pub dropped_panels: usize,
    pub dropped_series: usize,
    pub orig_height: u32,
    pub new_height: u32,
}

fn default_grid_cols(n: usize, cols: Option<usize>) -> usize {
    cols.unwrap_or(match n {
        1 => 1,
        2 => 2,
        3..=4 => 2,
        5..=6 => 3,
        7..=9 => 3,
        _ => 4,
    })
    .max(1)
}

fn header_chrome_h(spec: &RenderSpec, compare: bool) -> f32 {
    let title_h = if spec.title.is_some() { 22.0_f32 } else { 0.0_f32 };
    let banner_h = if compare { 18.0_f32 } else { 0.0_f32 };
    title_h + banner_h
}

fn in_x_range(x: f64, x_range: Option<(f64, f64)>) -> bool {
    x.is_finite() && x_range.is_none_or(|(lo, hi)| x >= lo && x <= hi)
}

fn line_series_has_data(
    expr_str: &str,
    scale: YScale,
    tables: &[Table],
    x_vecs: &[Vec<f64>],
    x_range: Option<(f64, f64)>,
    mask_zero: bool,
) -> bool {
    let (_, clean_expr) = split_alias_expr(expr_str);
    tables.iter().enumerate().any(|(ti, tbl)| {
        let Some((xs, mut ys)) = eval_series_xy(clean_expr, tbl, &x_vecs[ti]) else {
            return false;
        };
        mask_zeros_inplace(&mut ys, mask_zero);
        xs.iter()
            .zip(ys.iter())
            .any(|(&x, &y)| in_x_range(x, x_range) && y.is_finite() && scale.map(y).is_finite())
    })
}

fn scatter_series_has_data(
    expr_str: &str,
    scale: YScale,
    tables: &[Table],
    x_vecs: &[Vec<f64>],
    x_range: Option<(f64, f64)>,
) -> bool {
    let parts: Vec<&str> = expr_str.split(':').map(|s| s.trim()).collect();
    let eff_x_range = if parts.len() >= 2 { None } else { x_range };
    tables.iter().enumerate().any(|(ti, tbl)| {
        let (x_owned, yv) = match parts.len() {
            1 => match parse_expr(parts[0]).and_then(|a| eval_expr(&a, tbl)) {
                Ok(y) => (None, y),
                Err(_) => return false,
            },
            _ => match (
                parse_expr(parts[0]).and_then(|a| eval_expr(&a, tbl)),
                parse_expr(parts[1]).and_then(|a| eval_expr(&a, tbl)),
            ) {
                (Ok(x), Ok(y)) => (Some(x), y),
                _ => return false,
            },
        };
        let xv = x_owned.as_deref().unwrap_or(&x_vecs[ti]);
        xv.iter()
            .zip(yv.iter())
            .any(|(&vx, &vy)| in_x_range(vx, eff_x_range) && vy.is_finite() && scale.map(vy).is_finite())
    })
}

fn hist_series_has_data(
    expr_str: &str,
    tables: &[Table],
    x_vecs: &[Vec<f64>],
    x_range: Option<(f64, f64)>,
    mask_zero: bool,
) -> bool {
    tables.iter().enumerate().any(|(ti, tbl)| {
        let Ok(mut ys) = parse_expr(expr_str).and_then(|a| eval_expr(&a, tbl)) else {
            return false;
        };
        mask_zeros_inplace(&mut ys, mask_zero);
        ys.iter().enumerate().any(|(i, &y)| {
            if !y.is_finite() {
                return false;
            }
            match x_range {
                Some((lo, hi)) => x_vecs[ti]
                    .get(i)
                    .copied()
                    .is_some_and(|x| x.is_finite() && x >= lo && x <= hi),
                None => true,
            }
        })
    })
}

/// Drop missing series from multi-series panels, drop panels with zero remaining data,
/// and auto-reflow grid columns & canvas height so zero empty panels are rendered.
pub fn prune_empty_panels(tables: &[Table], spec: &mut RenderSpec) -> Result<PruneReport, String> {
    if tables.is_empty() || spec.panels.is_empty() {
        return Ok(PruneReport {
            orig_panels: spec.panels.len(),
            kept_panels: spec.panels.len(),
            dropped_panels: 0,
            dropped_series: 0,
            orig_height: spec.height,
            new_height: spec.height,
        });
    }
    let x_ast = parse_expr(&spec.x)?;
    let x_vecs: Vec<Vec<f64>> = tables
        .iter()
        .map(|t| eval_expr(&x_ast, t))
        .collect::<Result<Vec<_>, _>>()?;

    let orig_panels = spec.panels.len();
    let orig_height = spec.height;
    let orig_cols = default_grid_cols(orig_panels, spec.cols);
    let orig_rows = orig_panels.div_ceil(orig_cols);
    let delta_mode = spec.delta_vs.is_some();

    let mut dropped_series = 0usize;
    let mut kept = Vec::with_capacity(orig_panels);
    for mut panel in std::mem::take(&mut spec.panels) {
        match panel.kind {
            PanelKind::Line => {
                let y_scale = if delta_mode { YScale::Linear } else { panel.y_scale };
                let y2_scale = if delta_mode { YScale::Linear } else { panel.y2_scale };
                let y_before = panel.y_exprs.len();
                let y2_before = panel.y2_exprs.len();
                panel
                    .y_exprs
                    .retain(|e| line_series_has_data(e, y_scale, tables, &x_vecs, spec.x_range, spec.mask_zero));
                panel
                    .y2_exprs
                    .retain(|e| line_series_has_data(e, y2_scale, tables, &x_vecs, spec.x_range, spec.mask_zero));
                dropped_series +=
                    (y_before - panel.y_exprs.len()) + (y2_before - panel.y2_exprs.len());
                if panel.y_exprs.is_empty() && !panel.y2_exprs.is_empty() {
                    panel.y_exprs = std::mem::take(&mut panel.y2_exprs);
                    panel.y_scale = panel.y2_scale;
                    panel.y_range = panel.y2_range.take();
                } else if panel.y2_exprs.is_empty() {
                    panel.y2_range = None;
                    panel.y2_scale = panel.y_scale;
                }
                if !panel.y_exprs.is_empty() {
                    kept.push(panel);
                }
            }
            PanelKind::Scatter => {
                let before = panel.y_exprs.len();
                panel
                    .y_exprs
                    .retain(|e| scatter_series_has_data(e, panel.y_scale, tables, &x_vecs, spec.x_range));
                dropped_series += before - panel.y_exprs.len();
                if !panel.y_exprs.is_empty() {
                    kept.push(panel);
                }
            }
            PanelKind::Hist => {
                let before = panel.y_exprs.len();
                panel
                    .y_exprs
                    .retain(|e| hist_series_has_data(e, tables, &x_vecs, spec.x_range, spec.mask_zero));
                dropped_series += before - panel.y_exprs.len();
                if !panel.y_exprs.is_empty() {
                    kept.push(panel);
                }
            }
            PanelKind::Bar | PanelKind::Heatmap => {
                let before = panel.y_exprs.len();
                panel
                    .y_exprs
                    .retain(|e| line_series_has_data(e, YScale::Linear, tables, &x_vecs, spec.x_range, spec.mask_zero));
                dropped_series += before - panel.y_exprs.len();
                if !panel.y_exprs.is_empty() {
                    kept.push(panel);
                }
            }
        }
    }

    if kept.is_empty() {
        return Err(format!(
            "--prune-empty removed all {orig_panels} panels (no matching series with finite data)"
        ));
    }

    spec.panels = kept;
    let kept_panels = spec.panels.len();
    if spec.cols.is_some_and(|c| c > kept_panels) {
        spec.cols = Some(kept_panels.max(1));
    }
    let new_cols = default_grid_cols(kept_panels, spec.cols);
    let new_rows = kept_panels.div_ceil(new_cols);
    if new_rows < orig_rows {
        let chrome_h = 2.0 * PANEL_PAD + header_chrome_h(spec, tables.len() > 1);
        let orig_ph = ((spec.height as f32
            - chrome_h
            - (orig_rows.saturating_sub(1) as f32) * PANEL_GAP)
            / orig_rows as f32)
            .max(70.0);
        spec.height = (chrome_h
            + new_rows as f32 * orig_ph
            + (new_rows.saturating_sub(1) as f32) * PANEL_GAP)
            .round()
            .max(120.0) as u32;
    }

    Ok(PruneReport {
        orig_panels,
        kept_panels,
        dropped_panels: orig_panels - kept_panels,
        dropped_series,
        orig_height,
        new_height: spec.height,
    })
}

pub fn render_spec(tables: &[Table], spec: &RenderSpec, out_path: &Path) -> Result<(), String> {
    if tables.is_empty() || spec.panels.is_empty() {
        return Err("nothing to render".into());
    }
    let mut fc = FontCache::load();
    let mut pix = Pixmap::new(spec.width, spec.height)
        .ok_or_else(|| format!("invalid canvas {}x{}", spec.width, spec.height))?;
    pix.fill(Color::from_rgba8(BG[0], BG[1], BG[2], BG[3]));

    let x_ast = parse_expr(&spec.x)?;
    let x_vecs: Vec<Vec<f64>> = tables.iter().map(|t| eval_expr(&x_ast, t)).collect::<Result<Vec<_>, _>>()?;
    let run_keys = build_compact_run_keys(tables);
    let compare = tables.len() > 1;

    let pad = PANEL_PAD;
    let title_h = if spec.title.is_some() { 22.0_f32 } else { 0.0_f32 };
    let banner_rows = if compare {
        let mut rows = 1usize;
        let mut bx = pad + 2.0;
        for (tbl, (key, h4)) in tables.iter().zip(run_keys.iter()) {
            let entry = if tbl.name == *key {
                format!("{key} [{h4}]")
            } else {
                format!("{key} [{h4}]: {}", short_lbl(&tbl.name, 20))
            };
            let ew = fc.measure(&entry, 10.5) + 22.0;
            if bx > pad + 2.0 && bx + ew > spec.width as f32 - pad {
                rows += 1;
                bx = pad + 2.0;
            }
            bx += ew;
        }
        rows.min(3)
    } else {
        0
    };
    let banner_h = banner_rows as f32 * 16.0 + if banner_rows > 0 { 4.0 } else { 0.0 };
    let header_h = title_h + banner_h;

    if let Some(title) = &spec.title {
        fc.draw(&mut pix.as_mut(), title, pad + 2.0, 3.0, 14.0, TEXT_MAIN);
        let mut hints = vec![format!("x={}", spec.x), format!("smooth={}", spec.smooth.to_str())];
        if let Some(dv) = &spec.delta_vs { hints.push(format!("Δvs={dv}")); }
        if spec.mask_zero { hints.push("mask0".into()); }
        if let Some((lo, hi)) = spec.y_clip { hints.push(format!("clip=p{lo:.0}:p{hi:.0}")); }
        let hint = hints.join("  ");
        let tw = fc.measure(&hint, 11.5);
        fc.draw(&mut pix.as_mut(), &hint, (spec.width as f32 - pad - tw - 2.0).max(pad), 5.0, 11.5, TEXT_DIM);
    }
    let delta_ref_idx = resolve_delta_ref(tables, &run_keys, spec.delta_vs.as_deref())?;
    if compare {
        let mut bx = pad + 2.0;
        let mut by = title_h + 2.0;
        let mut row = 0usize;
        for (i, (tbl, (key, h4))) in tables.iter().zip(run_keys.iter()).enumerate() {
            let col = PALETTE[i % PALETTE.len()];
            let ref_tag = if delta_ref_idx == Some(i) { "★" } else { "" };
            let entry = if tbl.name == *key {
                format!("{key}{ref_tag} [{h4}]")
            } else {
                format!("{key}{ref_tag} [{h4}]: {}", short_lbl(&tbl.name, 20))
            };
            let ew = fc.measure(&entry, 10.5);
            if bx > pad + 2.0 && bx + 14.0 + ew > spec.width as f32 - pad {
                row += 1;
                if row >= banner_rows { break; }
                bx = pad + 2.0;
                by += 16.0;
            }
            fill_rect(&mut pix.as_mut(), bx, by + 3.0, 8.0, 7.0, [col[0], col[1], col[2], 255]);
            fc.draw(
                &mut pix.as_mut(),
                &entry,
                bx + 11.0,
                by,
                10.5,
                if delta_ref_idx == Some(i) { [255, 224, 130, 255] } else { TEXT_DIM },
            );
            bx += 22.0 + ew;
        }
    }

    let n = spec.panels.len();
    let cols = default_grid_cols(n, spec.cols);
    let rows = n.div_ceil(cols);
    let gap = PANEL_GAP;
    let pw = ((spec.width as f32 - 2.0 * pad - gap * (cols.saturating_sub(1) as f32)) / cols as f32).max(100.0);
    let ph = ((spec.height as f32 - 2.0 * pad - header_h - gap * (rows.saturating_sub(1) as f32)) / rows as f32).max(70.0);
    let ctx = RenderCtx { tables, run_keys: &run_keys, x_vecs: &x_vecs, spec, delta_ref_idx };

    for (pi, panel) in spec.panels.iter().enumerate() {
        let px = pad + (pi % cols) as f32 * (pw + gap);
        let py = pad + header_h + (pi / cols) as f32 * (ph + gap);
        fill_rect(&mut pix.as_mut(), px, py, pw, ph, PANEL_BG);
        stroke_rect(&mut pix.as_mut(), px, py, pw, ph, BORDER);

        let has_y2 = panel.kind == PanelKind::Line && !panel.y2_exprs.is_empty();
        let left_pad = 48.0_f32;
        let right_pad = if has_y2 { 48.0 } else { 6.0 };
        let pb = PanelBox {
            px,
            py,
            ph,
            plot_x: px + left_pad,
            plot_y: py + 4.0,
            plot_w: (pw - left_pad - right_pad).max(32.0),
            plot_h: (ph - 21.0).max(24.0),
        };

        // Thin exhaustive dispatcher over PanelKind
        match panel.kind {
            PanelKind::Line => render_line_panel(&mut pix.as_mut(), &mut fc, &ctx, panel, &pb),
            PanelKind::Scatter => render_scatter_panel(&mut pix.as_mut(), &mut fc, &ctx, panel, &pb),
            PanelKind::Hist => render_hist_panel(&mut pix.as_mut(), &mut fc, &ctx, panel, &pb),
            PanelKind::Bar => render_bar_panel(&mut pix.as_mut(), &mut fc, &ctx, panel, &pb),
            PanelKind::Heatmap => render_heatmap_panel(&mut pix.as_mut(), &mut fc, &ctx, panel, &pb),
        }
    }

    save_pixmap(&pix, out_path)
}

struct RenderCtx<'a> {
    tables: &'a [Table],
    run_keys: &'a [(String, String)],
    x_vecs: &'a [Vec<f64>],
    spec: &'a RenderSpec,
    delta_ref_idx: Option<usize>,
}

fn resolve_delta_ref(tables: &[Table], run_keys: &[(String, String)], target: Option<&str>) -> Result<Option<usize>, String> {
    let Some(t) = target.map(str::trim).filter(|s| !s.is_empty()) else { return Ok(None); };
    if let Ok(idx) = t.parse::<usize>() {
        if idx < tables.len() { return Ok(Some(idx)); }
        return Err(format!("--delta-vs index {idx} out of range (0..{})", tables.len()));
    }
    if let Some(i) = run_keys.iter().position(|(k, _)| k.eq_ignore_ascii_case(t)) {
        return Ok(Some(i));
    }
    if let Some(i) = tables.iter().position(|tbl| tbl.name.eq_ignore_ascii_case(t) || tbl.name.contains(t)) {
        return Ok(Some(i));
    }
    let avail: Vec<&str> = run_keys.iter().map(|(k, _)| k.as_str()).collect();
    Err(format!("--delta-vs '{t}' not found (available: {})", avail.join(", ")))
}

fn interp_at(ref_xs: &[f64], ref_ys: &[f64], x: f64) -> f64 {
    let mut pts: Vec<(f64, f64)> = ref_xs
        .iter()
        .zip(ref_ys.iter())
        .filter_map(|(&rx, &ry)| (rx.is_finite() && ry.is_finite()).then_some((rx, ry)))
        .collect();
    if pts.is_empty() || !x.is_finite() { return f64::NAN; }
    pts.sort_by(|a, b| a.0.total_cmp(&b.0));
    if pts.len() == 1 {
        return if (pts[0].0 - x).abs() <= 1e-9 { pts[0].1 } else { f64::NAN };
    }
    // Exact or bracketed linear interpolation (no extrapolation beyond ref's range)
    if x < pts[0].0 - 1e-9 || x > pts.last().unwrap().0 + 1e-9 { return f64::NAN; }
    if (x - pts[0].0).abs() <= 1e-9 { return pts[0].1; }
    for w in pts.windows(2) {
        let (x0, y0) = w[0];
        let (x1, y1) = w[1];
        if (x - x1).abs() <= 1e-9 { return y1; }
        if x >= x0 && x <= x1 {
            let span = x1 - x0;
            if span.abs() < 1e-12 { return y1; }
            return y0 + (y1 - y0) * ((x - x0) / span);
        }
    }
    f64::NAN
}

fn mask_zeros_inplace(ys: &mut [f64], mask_zero: bool) {
    if !mask_zero { return; }
    for v in ys {
        if v.is_finite() && *v == 0.0 {
            *v = f64::NAN;
        }
    }
}

fn fmt_signed(v: f64) -> String {
    if !v.is_finite() { return "nan".into(); }
    let s = fmt_num(v.abs());
    if v > 0.0 { format!("+{s}") } else if v < 0.0 { format!("-{s}") } else { "0".into() }
}

struct LineSeries {
    label: String,
    short_key: String,
    color: [u8; 3],
    right_axis: bool,
    is_ref: bool,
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

fn render_line_panel(pix: &mut PixmapMut<'_>, fc: &mut FontCache, ctx: &RenderCtx<'_>, panel: &PanelSpec, pb: &PanelBox) {
    let (tables, run_keys, x_vecs, spec) = (ctx.tables, ctx.run_keys, ctx.x_vecs, ctx.spec);
    let compare = tables.len() > 1;
    let use_smooth = !matches!(spec.smooth, SmoothMode::Off);
    let delta_mode = ctx.delta_ref_idx.is_some();
    let eff_y_scale = if delta_mode { YScale::Linear } else { panel.y_scale };
    let eff_y2_scale = if delta_mode { YScale::Linear } else { panel.y2_scale };
    let mut series = Vec::new();

    // Pre-compact metric labels inside this panel (explicit alias=expr wins, else strip shared prefixes!)
    let mut all_exprs: Vec<(bool, &str, Option<&str>, String)> = Vec::new();
    for (right_axis, exprs) in [(false, &panel.y_exprs), (true, &panel.y2_exprs)] {
        for expr_str in exprs {
            let (alias, clean_expr) = split_alias_expr(expr_str);
            let base = alias.unwrap_or_else(|| clean_expr.split('@').next().unwrap_or(clean_expr));
            all_exprs.push((right_axis, clean_expr, alias, base.to_string()));
        }
    }
    let raw_metric_lbls: Vec<String> = all_exprs.iter().map(|(_, _, _, b)| b.clone()).collect();
    let short_metric_lbls = strip_common_affixes(&raw_metric_lbls);

    for (ei, &(right_axis, clean_expr, alias, _)) in all_exprs.iter().enumerate() {
        let metric_lbl = alias.unwrap_or(short_metric_lbls[ei].as_str());
        let total_exprs = all_exprs.len();
        let ref_xy: Option<(Vec<f64>, Vec<f64>)> = ctx.delta_ref_idx.and_then(|ri| {
            let (rx, mut ry) = eval_series_xy(clean_expr, &tables[ri], &x_vecs[ri])?;
            mask_zeros_inplace(&mut ry, spec.mask_zero);
            Some((rx, ry))
        });

        for (ti, tbl) in tables.iter().enumerate() {
            let Some((xs, mut raw)) = eval_series_xy(clean_expr, tbl, &x_vecs[ti]) else { continue };
            mask_zeros_inplace(&mut raw, spec.mask_zero);
            let is_ref = ctx.delta_ref_idx == Some(ti);
            if let Some((rxs, rys)) = ref_xy.as_ref() {
                for (i, &x) in xs.iter().enumerate() {
                    if raw[i].is_finite() {
                        let rv = interp_at(rxs, rys, x);
                        raw[i] = if rv.is_finite() { raw[i] - rv } else { f64::NAN };
                    }
                }
            }
            let finite_cnt = xs.iter().zip(raw.iter()).filter(|(x, y)| x.is_finite() && y.is_finite()).count();
            if finite_cnt == 0 { continue; }
            let sm = spec.smooth.apply(&raw);
            let rkey = &run_keys[ti].0;
            let lbl = if compare {
                if total_exprs == 1 {
                    rkey.clone()
                } else if right_axis {
                    format!("{rkey}:{metric_lbl}(R)")
                } else {
                    format!("{rkey}:{metric_lbl}")
                }
            } else if right_axis {
                format!("{metric_lbl}(R)")
            } else {
                metric_lbl.to_string()
            };
            // Deterministic color keyed by run index (or metric index in single-run mode)
            let col_idx = if compare {
                (ti + ei * tables.len()) % PALETTE.len()
            } else {
                ei % PALETTE.len()
            };
            series.push(LineSeries {
                label: lbl,
                short_key: if compare { rkey.clone() } else { metric_lbl.to_string() },
                color: PALETTE[col_idx],
                right_axis,
                is_ref,
                xs,
                raw,
                smooth: sm,
            });
        }
    }

    if series.is_empty() {
        draw_no_data_panel(pix, fc, pb, &panel.id, &panel.title);
        return;
    }

    let (x_min, x_max) = spec.x_range.unwrap_or_else(|| {
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for s in &series {
            for (&x, &y) in s.xs.iter().zip(s.raw.iter()) {
                if x.is_finite() && y.is_finite() { lo = lo.min(x); hi = hi.max(x); }
            }
        }
        // 1-row runs (lo == hi) pad X symmetrically instead of blanking
        if lo.is_finite() && hi.is_finite() {
            if (hi - lo).abs() > 1e-12 { (lo, hi) } else { (lo - 0.5, hi + 0.5) }
        } else {
            (0.0, 1.0)
        }
    });

    let compute_y_bounds = |right: bool, scale: YScale, fixed: Option<(f64, f64)>| -> (f64, f64, usize) {
        if let Some((lo, hi)) = fixed {
            return (scale.map(lo), scale.map(hi), 0);
        }
        let mut vals = Vec::new();
        for s in series.iter().filter(|s| s.right_axis == right) {
            for i in 0..s.xs.len() {
                let x = s.xs[i];
                if !x.is_finite() || x < x_min || x > x_max { continue; }
                for &v in &[s.raw[i], s.smooth[i]] {
                    if v.is_finite() {
                        let m = scale.map(v);
                        if m.is_finite() { vals.push(m); }
                    }
                }
            }
        }
        if vals.is_empty() { return (0.0, 1.0, 0); }
        vals.sort_by(|a, b| a.total_cmp(b));
        let (mut lo, mut hi, mut clipped) = (vals[0], *vals.last().unwrap(), 0usize);
        if let Some((plo, phi)) = spec.y_clip {
            let li = (((vals.len() - 1) as f64) * (plo / 100.0).clamp(0.0, 0.49)).round() as usize;
            let hi_i = (((vals.len() - 1) as f64) * (phi / 100.0).clamp(0.51, 1.0)).round() as usize;
            let nlo = vals[li];
            let nhi = vals[hi_i];
            if nhi > nlo + 1e-12 {
                clipped = vals.iter().filter(|&&v| v < nlo || v > nhi).count();
                lo = nlo;
                hi = nhi;
            }
        }
        if (hi - lo).abs() < 1e-12 { (lo - 0.5, hi + 0.5, clipped) }
        else { let p = (hi - lo) * 0.08; (lo - p, hi + p, clipped) }
    };

    let (y1_lo, y1_hi, y1_clipped) = compute_y_bounds(false, eff_y_scale, if delta_mode { None } else { panel.y_range });
    let has_y2 = !panel.y2_exprs.is_empty();
    let (y2_lo, y2_hi, _) = if has_y2 {
        compute_y_bounds(true, eff_y2_scale, if delta_mode { None } else { panel.y2_range })
    } else {
        (y1_lo, y1_hi, 0)
    };

    let map_x = |x: f64| -> f32 {
        let t = ((x - x_min) / (x_max - x_min).max(1e-12)).clamp(0.0, 1.0);
        pb.plot_x + (t as f32) * pb.plot_w
    };
    let map_y_for = |right: bool, y: f64| -> Option<f32> {
        let (sc, lo, hi) = if right { (eff_y2_scale, y2_lo, y2_hi) } else { (eff_y_scale, y1_lo, y1_hi) };
        let m = sc.map(y);
        if !m.is_finite() { return None; }
        let t = (m - lo) / (hi - lo).max(1e-12);
        Some(pb.plot_y + pb.plot_h - (t.clamp(-0.02, 1.02) as f32) * pb.plot_h)
    };

    // Gridlines + left/right Y ticks + bottom X ticks
    draw_axes_grid(pix, fc, pb, x_min, x_max, (y1_lo, y1_hi, eff_y_scale), has_y2.then_some((y2_lo, y2_hi, eff_y2_scale)));

    // Dashed y=0 reference line in delta mode
    if delta_mode && y1_lo <= 0.0 && y1_hi >= 0.0 {
        if let Some(y0) = map_y_for(false, 0.0) {
            draw_hdashed(pix, pb.plot_x, pb.plot_x + pb.plot_w, y0, [255, 224, 130, 175], 1.2);
        }
    }

    // Stitched resume seams
    if !compare {
        for &(seam_idx, _) in &tables[0].seams {
            if let Some(&sx_val) = x_vecs[0].get(seam_idx) {
                if sx_val.is_finite() && sx_val >= x_min && sx_val <= x_max {
                    let sx = map_x(sx_val);
                    draw_vdashed(pix, sx, pb.plot_y, pb.plot_y + pb.plot_h, SEAM_COL, 1.1);
                }
            }
        }
    }

    // Plot series + collect labeled right-edge value pills (with x-end marker for shorter runs)
    let mut badges: Vec<(f32, String, [u8; 3])> = Vec::new();
    for s in &series {
        let my = |y: f64| map_y_for(s.right_axis, y);
        let alpha = if delta_mode && s.is_ref { 150 } else { 242 };
        let lw = if delta_mode && s.is_ref { 1.1 } else { 1.65 };
        let vals_to_draw = if use_smooth { &s.smooth } else { &s.raw };
        if use_smooth {
            let raw_segs = collect_screen_segs(&s.xs, &s.raw, x_min, x_max, &map_x, &my, pb.plot_w as usize);
            draw_polyline_segs(pix, &raw_segs, [s.color[0], s.color[1], s.color[2], 55], 1.0);
        }
        let segs = collect_screen_segs(&s.xs, vals_to_draw, x_min, x_max, &map_x, &my, pb.plot_w as usize);
        draw_polyline_segs(pix, &segs, [s.color[0], s.color[1], s.color[2], alpha], lw);
        let n_pts: usize = segs.iter().map(|g| g.len()).sum();
        if n_pts <= 25 {
            for seg in &segs {
                for &(px, py) in seg {
                    fill_rect(pix, px - 2.2, py - 2.2, 4.4, 4.4, [s.color[0], s.color[1], s.color[2], alpha]);
                }
            }
        }
        if let Some((lx, py, val)) = last_valid_in_range(&s.xs, vals_to_draw, x_min, x_max, &my) {
            let val_s = if delta_mode { fmt_signed(val) } else { fmt_num(val) };
            let txt = if compare { format!("{} {}", short_lbl(&s.short_key, 8), val_s) } else { val_s };
            let ex = map_x(lx);
            if ex < pb.plot_x + pb.plot_w - 6.0 {
                fill_rect(pix, ex - 2.5, py - 2.5, 5.0, 5.0, [s.color[0], s.color[1], s.color[2], 255]);
            }
            badges.push((py, txt, s.color));
        }
    }

    let badge_w = draw_right_badges(pix, fc, pb, badges);
    let legend: Vec<(&str, [u8; 3])> = series.iter().map(|s| (s.label.as_str(), s.color)).collect();
    let mut tags = String::new();
    if delta_mode {
        if let Some(ri) = ctx.delta_ref_idx { tags.push_str(&format!(" Δvs {}", run_keys[ri].0)); }
    }
    if y1_clipped > 0 {
        tags.push_str(&format!(" ▲{y1_clipped}"));
    }
    let sc_tag = if has_y2 && eff_y_scale != eff_y2_scale {
        format!(" [{}|{}]", eff_y_scale.to_str(), eff_y2_scale.to_str())
    } else if eff_y_scale != YScale::Linear {
        format!(" [{}]", eff_y_scale.to_str())
    } else {
        String::new()
    };
    let hdr = format!("[{}] {}{tags}{sc_tag}", panel.id, panel.title);
    draw_panel_header(pix, fc, pb, &hdr, &legend, badge_w);
}

fn render_scatter_panel(pix: &mut PixmapMut<'_>, fc: &mut FontCache, ctx: &RenderCtx<'_>, panel: &PanelSpec, pb: &PanelBox) {
    let (tables, run_keys, x_vecs, spec) = (ctx.tables, ctx.run_keys, ctx.x_vecs, ctx.spec);
    // Supports `x:y`, `x:y:color`, or plain `y` (uses global `--x`).
    struct Pts {
        label: String,
        color: [u8; 3],
        pts: Vec<(f64, f64, Option<f64>)>,
    }
    let mut groups = Vec::new();
    let mut uses_explicit_x = false;
    for (ti, tbl) in tables.iter().enumerate() {
        for (ei, expr_str) in panel.y_exprs.iter().enumerate() {
            let parts: Vec<&str> = expr_str.split(':').map(|s| s.trim()).collect();
            if parts.len() >= 2 { uses_explicit_x = true; }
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
            let col_idx = if tables.len() > 1 { ti } else { ei };
            groups.push(Pts {
                label: if tables.len() > 1 { run_keys[ti].0.clone() } else { expr_str.clone() },
                color: PALETTE[col_idx % PALETTE.len()],
                pts,
            });
        }
    }

    // Do not let global spec.x_range hijack explicit `x:y` scatter panels
    let eff_x_range = if uses_explicit_x { None } else { spec.x_range };
    let (x_min, x_max) = eff_x_range.unwrap_or_else(|| {
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for g in &groups { for &(x, _, _) in &g.pts { lo = lo.min(x); hi = hi.max(x); } }
        if lo.is_finite() && (hi - lo).abs() > 1e-12 { let p = (hi - lo) * 0.04; (lo - p, hi + p) } else if lo.is_finite() { (lo - 0.5, hi + 0.5) } else { (0.0, 1.0) }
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

    draw_axes_grid(pix, fc, pb, x_min, x_max, (y_lo, y_hi, panel.y_scale), None);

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
    let hdr = format!("[{}] {}", panel.id, panel.title);
    draw_panel_header(pix, fc, pb, &hdr, &legend, 0.0);
}

fn render_hist_panel(pix: &mut PixmapMut<'_>, fc: &mut FontCache, ctx: &RenderCtx<'_>, panel: &PanelSpec, pb: &PanelBox) {
    let (tables, run_keys, x_vecs, spec) = (ctx.tables, ctx.run_keys, ctx.x_vecs, ctx.spec);
    let mut per_run: Vec<(String, [u8; 3], Vec<f64>)> = Vec::new();
    let mut all_vals: Vec<f64> = Vec::new();
    for (ti, tbl) in tables.iter().enumerate() {
        let mut rvals = Vec::new();
        for expr_str in &panel.y_exprs {
            let Ok(mut v) = parse_expr(expr_str).and_then(|a| eval_expr(&a, tbl)) else { continue };
            mask_zeros_inplace(&mut v, spec.mask_zero);
            for (i, &y) in v.iter().enumerate() {
                if !y.is_finite() { continue; }
                if let Some((xl, xh)) = spec.x_range {
                    let x = x_vecs[ti].get(i).copied().unwrap_or(f64::NAN);
                    if !x.is_finite() || x < xl || x > xh { continue; }
                }
                rvals.push(y);
                all_vals.push(y);
            }
        }
        if !rvals.is_empty() {
            per_run.push((run_keys[ti].0.clone(), PALETTE[ti % PALETTE.len()], rvals));
        }
    }
    if all_vals.is_empty() {
        draw_no_data_panel(pix, fc, pb, &panel.id, &panel.title);
        return;
    }
    all_vals.sort_by(|a, b| a.total_cmp(b));
    let (v_min, v_max, overflow) = if let Some((lo, hi)) = panel.y_range {
        (lo, hi, all_vals.iter().filter(|&&v| v < lo || v > hi).count())
    } else if let Some((plo, phi)) = spec.y_clip {
        let li = (((all_vals.len() - 1) as f64) * (plo / 100.0).clamp(0.0, 0.49)).round() as usize;
        let hi = (((all_vals.len() - 1) as f64) * (phi / 100.0).clamp(0.51, 1.0)).round() as usize;
        let (lo, hi_v) = (all_vals[li], all_vals[hi]);
        (lo, hi_v, all_vals.iter().filter(|&&v| v < lo || v > hi_v).count())
    } else {
        (all_vals[0], *all_vals.last().unwrap(), 0)
    };
    let span = (v_max - v_min).max(1e-12);
    let n_bins = 28usize;
    let mut run_counts: Vec<Vec<u32>> = Vec::with_capacity(per_run.len());
    let mut max_c = 1u32;
    for (_, _, rvals) in &per_run {
        let mut counts = vec![0u32; n_bins];
        for &v in rvals {
            if v < v_min || v > v_max { continue; }
            let b = (((v - v_min) / span) * n_bins as f64).floor() as isize;
            let bi = b.clamp(0, (n_bins - 1) as isize) as usize;
            counts[bi] += 1;
            if counts[bi] > max_c { max_c = counts[bi]; }
        }
        run_counts.push(counts);
    }
    draw_axes_grid(pix, fc, pb, v_min, v_max, (0.0, max_c as f64 * 1.08, YScale::Linear), None);

    let bw = pb.plot_w / n_bins as f32;
    let alpha = if per_run.len() > 1 { 95 } else { 195 };
    for ((_, col, _), counts) in per_run.iter().zip(run_counts.iter()) {
        for (bi, &cnt) in counts.iter().enumerate() {
            if cnt == 0 { continue; }
            let bh = (cnt as f64 / (max_c as f64 * 1.08)) as f32 * pb.plot_h;
            let bx = pb.plot_x + bi as f32 * bw + 0.5;
            let by = pb.plot_y + pb.plot_h - bh;
            fill_rect(pix, bx, by, (bw - 1.0).max(1.0), bh, [col[0], col[1], col[2], alpha]);
            if per_run.len() > 1 {
                hline_fast(pix, bx, bx + (bw - 1.0).max(1.0), by, [col[0], col[1], col[2], 235]);
            }
        }
    }

    let mean = all_vals.iter().sum::<f64>() / all_vals.len() as f64;
    let p95 = all_vals[((all_vals.len() as f64 * 0.95) as usize).min(all_vals.len() - 1)];
    for (v, c) in [(mean, [255, 209, 102, 230]), (p95, [247, 37, 133, 230])] {
        let sx = pb.plot_x + (((v - v_min) / span).clamp(0.0, 1.0) as f32) * pb.plot_w;
        draw_vdashed(pix, sx, pb.plot_y, pb.plot_y + pb.plot_h, c, 1.3);
    }
    let stats = if overflow > 0 {
        format!("μ={} p95={} ▲{overflow}", fmt_num(mean), fmt_num(p95))
    } else {
        format!("μ={} p95={}", fmt_num(mean), fmt_num(p95))
    };
    let badge_w = draw_right_badges(pix, fc, pb, vec![(pb.plot_y + 18.0, stats, PALETTE[4])]);
    let leg: Vec<(&str, [u8; 3])> = per_run.iter().map(|(k, c, _)| (k.as_str(), *c)).collect();
    let hdr = format!("[{}] {}", panel.id, panel.title);
    draw_panel_header(pix, fc, pb, &hdr, &leg, badge_w);
}

fn last_valid_val(xs: &[f64], ys: &[f64], x_range: Option<(f64, f64)>) -> Option<(f64, f64)> {
    let mut best: Option<(f64, f64)> = None;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        if !x.is_finite() || !y.is_finite() { continue; }
        if let Some((xl, xh)) = x_range {
            if x < xl || x > xh { continue; }
        }
        if best.is_none_or(|(bx, _)| x >= bx) {
            best = Some((x, y));
        }
    }
    best
}

fn render_bar_panel(pix: &mut PixmapMut<'_>, fc: &mut FontCache, ctx: &RenderCtx<'_>, panel: &PanelSpec, pb: &PanelBox) {
    let (tables, run_keys, x_vecs, spec) = (ctx.tables, ctx.run_keys, ctx.x_vecs, ctx.spec);
    let Some(expr_str) = panel.y_exprs.first() else {
        draw_no_data_panel(pix, fc, pb, &panel.id, &panel.title);
        return;
    };
    let (_, clean_expr) = split_alias_expr(expr_str);
    let delta_mode = ctx.delta_ref_idx.is_some();

    let ref_val: Option<f64> = ctx.delta_ref_idx.and_then(|ri| {
        let (rx, mut ry) = eval_series_xy(clean_expr, &tables[ri], &x_vecs[ri])?;
        mask_zeros_inplace(&mut ry, spec.mask_zero);
        last_valid_val(&rx, &ry, spec.x_range).map(|(_, v)| v)
    });

    let mut rows: Vec<(String, f64, f64, [u8; 3], bool)> = Vec::new();
    for (ti, tbl) in tables.iter().enumerate() {
        let Some((xs, mut ys)) = eval_series_xy(clean_expr, tbl, &x_vecs[ti]) else { continue };
        mask_zeros_inplace(&mut ys, spec.mask_zero);
        let Some((lx, raw_v)) = last_valid_val(&xs, &ys, spec.x_range) else { continue };
        let val = if let Some(rv) = ref_val { raw_v - rv } else { raw_v };
        rows.push((run_keys[ti].0.clone(), lx, val, PALETTE[ti % PALETTE.len()], ctx.delta_ref_idx == Some(ti)));
    }
    if rows.is_empty() {
        draw_no_data_panel(pix, fc, pb, &panel.id, &panel.title);
        return;
    }
    rows.sort_by(|a, b| a.2.total_cmp(&b.2));

    let (mut lo, mut hi) = if let Some((a, b)) = panel.y_range {
        (a, b)
    } else {
        let v0 = rows[0].2;
        let v1 = rows.last().unwrap().2;
        (v0.min(0.0), v1.max(0.0))
    };
    if (hi - lo).abs() < 1e-12 { lo -= 0.5; hi += 0.5; }
    let pad_span = (hi - lo) * 0.08;
    if lo < 0.0 { lo -= pad_span; }
    hi += pad_span;

    let top = pb.plot_y + 20.0;
    let avail_h = (pb.plot_h - 24.0).max(20.0);
    let label_w = 56.0_f32.min(pb.plot_w * 0.28);
    let val_w = 52.0_f32;
    let bar_x0 = pb.plot_x + label_w;
    let bar_w = (pb.plot_w - label_w - val_w).max(30.0);
    let row_h = (avail_h / rows.len() as f32).max(9.0);
    let zero_frac = ((0.0 - lo) / (hi - lo).max(1e-12)).clamp(0.0, 1.0) as f32;
    let zero_x = bar_x0 + zero_frac * bar_w;

    for f in [0.0_f32, 0.25, 0.5, 0.75, 1.0] {
        vline_fast(pix, bar_x0 + f * bar_w, top, top + avail_h, GRID);
    }
    vline_fast(pix, zero_x, top, top + avail_h, [255, 224, 130, 170]);

    let sz = (row_h * 0.72).clamp(8.5, 11.0);
    for (i, (key, _lx, val, col, is_ref)) in rows.iter().enumerate() {
        let ry = top + i as f32 * row_h;
        let bh = (row_h - 2.5).max(4.0);
        let by = ry + (row_h - bh) * 0.5;
        let k_s = short_lbl(key, 9);
        let kw = fc.measure(&k_s, sz);
        fc.draw(
            pix,
            &k_s,
            (bar_x0 - kw - 4.0).max(pb.px + 2.0),
            by + (bh - sz) * 0.5 - 1.0,
            sz,
            if *is_ref { [255, 224, 130, 255] } else { TEXT_DIM },
        );

        let vf = ((val - lo) / (hi - lo).max(1e-12)).clamp(0.0, 1.0) as f32;
        let vx = bar_x0 + vf * bar_w;
        let bx = vx.min(zero_x);
        let bw = (vx - zero_x).abs().max(1.5);
        let bar_col = if delta_mode {
            if *is_ref { [255, 224, 130] } else if *val < 0.0 { [46, 196, 182] } else { [255, 107, 107] }
        } else {
            *col
        };
        fill_rect(pix, bx, by, bw, bh, [bar_col[0], bar_col[1], bar_col[2], 215]);
        if *is_ref {
            stroke_rect(pix, bx, by, bw, bh, [255, 224, 130, 255]);
        }

        let vs = if delta_mode { fmt_signed(*val) } else { fmt_num(*val) };
        fc.draw(pix, &vs, bar_x0 + bar_w + 4.0, by + (bh - sz) * 0.5 - 1.0, sz, [bar_col[0], bar_col[1], bar_col[2], 255]);
    }
    let tag = match ctx.delta_ref_idx {
        Some(ri) => format!(" Δvs {}", run_keys[ri].0),
        None => String::new(),
    };
    let hdr = format!("[{}] {}{tag} [bar]", panel.id, panel.title);
    draw_panel_header(pix, fc, pb, &hdr, &[], 0.0);
}

fn render_heatmap_panel(pix: &mut PixmapMut<'_>, fc: &mut FontCache, ctx: &RenderCtx<'_>, panel: &PanelSpec, pb: &PanelBox) {
    let (tables, run_keys, x_vecs, spec) = (ctx.tables, ctx.run_keys, ctx.x_vecs, ctx.spec);
    let delta_mode = ctx.delta_ref_idx.is_some();

    // Mode A: multiple comma-separated expressions -> rows = runs, cols = metrics (last valid in x_range)
    // Mode B: single expression -> rows = runs, cols = sorted union of X steps (up to 10)
    let mut col_labels: Vec<String>;
    let mut matrix: Vec<Vec<f64>> = vec![Vec::new(); tables.len()];

    if panel.y_exprs.is_empty() {
        draw_no_data_panel(pix, fc, pb, &panel.id, &panel.title);
        return;
    }
    if panel.y_exprs.len() >= 2 {
        let raw_lbls: Vec<String> = panel
            .y_exprs
            .iter()
            .map(|e| {
                let (al, cl) = split_alias_expr(e);
                al.unwrap_or(cl).to_string()
            })
            .collect();
        col_labels = strip_common_affixes(&raw_lbls);
        for (ei, expr_str) in panel.y_exprs.iter().enumerate() {
            let (_, clean_expr) = split_alias_expr(expr_str);
            let ref_v = ctx.delta_ref_idx.and_then(|ri| {
                let (rx, mut ry) = eval_series_xy(clean_expr, &tables[ri], &x_vecs[ri])?;
                mask_zeros_inplace(&mut ry, spec.mask_zero);
                last_valid_val(&rx, &ry, spec.x_range).map(|(_, v)| v)
            });
            for (ti, tbl) in tables.iter().enumerate() {
                let val = eval_series_xy(clean_expr, tbl, &x_vecs[ti])
                    .and_then(|(xs, mut ys)| {
                        mask_zeros_inplace(&mut ys, spec.mask_zero);
                        last_valid_val(&xs, &ys, spec.x_range).map(|(_, v)| v)
                    })
                    .map(|v| if let Some(rv) = ref_v { v - rv } else { v })
                    .unwrap_or(f64::NAN);
                matrix[ti].push(val);
            }
            if col_labels[ei].chars().count() > 8 {
                col_labels[ei] = short_lbl(&col_labels[ei], 8);
            }
        }
    } else {
        let (_, clean_expr) = split_alias_expr(&panel.y_exprs[0]);
        let mut all_x: Vec<i64> = Vec::new();
        let mut per_tbl: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
        for (ti, tbl) in tables.iter().enumerate() {
            let (xs, mut ys) = eval_series_xy(clean_expr, tbl, &x_vecs[ti]).unwrap_or_default();
            mask_zeros_inplace(&mut ys, spec.mask_zero);
            for (&x, &y) in xs.iter().zip(ys.iter()) {
                if !x.is_finite() || !y.is_finite() { continue; }
                if let Some((xl, xh)) = spec.x_range {
                    if x < xl || x > xh { continue; }
                }
                all_x.push(x.round() as i64);
            }
            per_tbl.push((xs, ys));
        }
        all_x.sort();
        all_x.dedup();
        if all_x.len() > 10 {
            let step = (all_x.len() - 1) as f64 / 9.0;
            all_x = (0..10).map(|i| all_x[(i as f64 * step).round() as usize]).collect();
            all_x.dedup();
        }
        col_labels = all_x.iter().map(|&x| fmt_num(x as f64)).collect();
        let ref_xy = ctx.delta_ref_idx.map(|ri| per_tbl[ri].clone());
        for (ti, (xs, ys)) in per_tbl.iter().enumerate() {
            for &tx in &all_x {
                let v = interp_at(xs, ys, tx as f64);
                let out_v = if let Some((rxs, rys)) = ref_xy.as_ref() {
                    let rv = interp_at(rxs, rys, tx as f64);
                    if v.is_finite() && rv.is_finite() { v - rv } else { f64::NAN }
                } else {
                    v
                };
                matrix[ti].push(out_v);
            }
        }
    }

    let mut vals: Vec<f64> = matrix.iter().flat_map(|r| r.iter().copied()).filter(|v| v.is_finite()).collect();
    if vals.is_empty() || col_labels.is_empty() {
        draw_no_data_panel(pix, fc, pb, &panel.id, &panel.title);
        return;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let (v_lo, v_hi) = if let Some((a, b)) = panel.y_range {
        (a, b)
    } else if delta_mode {
        let m = vals[0].abs().max(vals.last().unwrap().abs()).max(1e-9);
        (-m, m)
    } else if let Some((plo, phi)) = spec.y_clip {
        let li = (((vals.len() - 1) as f64) * (plo / 100.0).clamp(0.0, 0.49)).round() as usize;
        let hi = (((vals.len() - 1) as f64) * (phi / 100.0).clamp(0.51, 1.0)).round() as usize;
        (vals[li], vals[hi])
    } else {
        (vals[0], *vals.last().unwrap())
    };

    let n_rows = tables.len();
    let n_cols = col_labels.len();
    let top = pb.plot_y + 22.0;
    let bot_lbl_h = 15.0_f32;
    let label_w = 56.0_f32.min(pb.plot_w * 0.25);
    let grid_x = pb.plot_x + label_w;
    let grid_w = (pb.plot_w - label_w - 4.0).max(32.0);
    let grid_h = (pb.plot_h - 24.0 - bot_lbl_h).max(24.0);
    let cw = grid_w / n_cols as f32;
    let ch = grid_h / n_rows as f32;
    let sz_r = (ch * 0.65).clamp(8.0, 10.5);
    let sz_c = (cw * 0.22).clamp(8.0, 10.0);

    for (ri, row) in matrix.iter().enumerate() {
        let y = top + ri as f32 * ch;
        let is_ref = ctx.delta_ref_idx == Some(ri);
        let rk = short_lbl(&run_keys[ri].0, 8);
        let kw = fc.measure(&rk, sz_r);
        fc.draw(pix, &rk, (grid_x - kw - 4.0).max(pb.px + 2.0), y + (ch - sz_r) * 0.5 - 1.0, sz_r, if is_ref { [255, 224, 130, 255] } else { TEXT_DIM });
        for (ci, &v) in row.iter().enumerate() {
            let x = grid_x + ci as f32 * cw;
            if !v.is_finite() {
                fill_rect(pix, x + 0.5, y + 0.5, (cw - 1.0).max(1.0), (ch - 1.0).max(1.0), [30, 32, 42, 255]);
                continue;
            }
            let t = ((v - v_lo) / (v_hi - v_lo).max(1e-12)).clamp(0.0, 1.0);
            let rgb = if delta_mode { diverging_color(t) } else { heat_color(t) };
            fill_rect(pix, x + 0.5, y + 0.5, (cw - 1.0).max(1.0), (ch - 1.0).max(1.0), [rgb[0], rgb[1], rgb[2], 240]);
            if cw >= 32.0 && ch >= 12.0 {
                let txt = if delta_mode { fmt_signed(v) } else { fmt_num(v) };
                let tsz = (ch * 0.52).clamp(7.5, 9.5);
                let tw = fc.measure(&txt, tsz);
                if tw + 2.0 <= cw {
                    let lum = 0.299 * rgb[0] as f32 + 0.587 * rgb[1] as f32 + 0.114 * rgb[2] as f32;
                    let fg = if lum > 145.0 { [15, 17, 22, 255] } else { [245, 248, 255, 255] };
                    fc.draw(pix, &txt, x + (cw - tw) * 0.5, y + (ch - tsz) * 0.5 - 1.0, tsz, fg);
                }
            }
        }
    }
    for (ci, cl) in col_labels.iter().enumerate() {
        let x = grid_x + ci as f32 * cw;
        let tw = fc.measure(cl, sz_c);
        fc.draw(pix, cl, x + (cw - tw) * 0.5, top + grid_h + 2.0, sz_c, TEXT_DIM);
    }
    let tag = match ctx.delta_ref_idx {
        Some(ri) => format!(" Δvs {}", run_keys[ri].0),
        None => String::new(),
    };
    let hdr = format!("[{}] {}{tag} [heat {}-{}]", panel.id, panel.title, fmt_num(v_lo), fmt_num(v_hi));
    draw_panel_header(pix, fc, pb, &hdr, &[], 0.0);
}

fn heat_color(t: f64) -> [u8; 3] {
    // Deep indigo -> teal -> gold (perceptually crisp sequential ramp)
    let (a, b, f) = if t < 0.5 {
        ([34, 40, 86], [38, 166, 154], t * 2.0)
    } else {
        ([38, 166, 154], [255, 209, 102], (t - 0.5) * 2.0)
    };
    [
        (a[0] as f64 + (b[0] as f64 - a[0] as f64) * f) as u8,
        (a[1] as f64 + (b[1] as f64 - a[1] as f64) * f) as u8,
        (a[2] as f64 + (b[2] as f64 - a[2] as f64) * f) as u8,
    ]
}

fn diverging_color(t: f64) -> [u8; 3] {
    // Teal (negative / lower) -> slate (0) -> coral (positive / higher)
    let (a, b, f) = if t < 0.5 {
        ([46, 196, 182], [35, 39, 52], t * 2.0)
    } else {
        ([35, 39, 52], [255, 107, 107], (t - 0.5) * 2.0)
    };
    [
        (a[0] as f64 + (b[0] as f64 - a[0] as f64) * f) as u8,
        (a[1] as f64 + (b[1] as f64 - a[1] as f64) * f) as u8,
        (a[2] as f64 + (b[2] as f64 - a[2] as f64) * f) as u8,
    ]
}

fn draw_axes_grid(
    pix: &mut PixmapMut<'_>,
    fc: &mut FontCache,
    pb: &PanelBox,
    x_min: f64,
    x_max: f64,
    y1: (f64, f64, YScale),
    y2: Option<(f64, f64, YScale)>,
) {
    let tick_sz = 11.0_f32;
    for ti in 0..4 {
        let frac = ti as f64 / 3.0;
        let py_line = pb.plot_y + pb.plot_h - (frac as f32) * pb.plot_h;
        hline_fast(pix, pb.plot_x, pb.plot_x + pb.plot_w, py_line, GRID);

        let y1_val = y1.2.inv(y1.0 + frac * (y1.1 - y1.0));
        let s1 = fmt_num(y1_val);
        let tw = fc.measure(&s1, tick_sz);
        fc.draw(
            pix,
            &s1,
            (pb.plot_x - tw - 4.0).max(pb.px + 2.0),
            (py_line - 5.5).clamp(pb.py + 2.0, pb.py + pb.ph - 15.0),
            tick_sz,
            TEXT_DIM,
        );
        if let Some((lo2, hi2, sc2)) = y2 {
            let y2_val = sc2.inv(lo2 + frac * (hi2 - lo2));
            let s2 = fmt_num(y2_val);
            fc.draw(
                pix,
                &s2,
                pb.plot_x + pb.plot_w + 4.0,
                (py_line - 5.5).clamp(pb.py + 2.0, pb.py + pb.ph - 15.0),
                tick_sz,
                [255, 204, 122, 240],
            );
        }
    }
    for ti in 0..4 {
        let frac = ti as f64 / 3.0;
        let px_line = pb.plot_x + (frac as f32) * pb.plot_w;
        vline_fast(pix, px_line, pb.plot_y, pb.plot_y + pb.plot_h, GRID);
        let sx = fmt_num(x_min + frac * (x_max - x_min));
        let tw = fc.measure(&sx, tick_sz);
        let tx = if ti == 0 {
            px_line
        } else if ti == 3 {
            (px_line - tw).max(pb.plot_x)
        } else {
            (px_line - tw * 0.5).clamp(pb.plot_x, pb.plot_x + pb.plot_w - tw)
        };
        fc.draw(pix, &sx, tx, pb.plot_y + pb.plot_h + 3.0, tick_sz, TEXT_DIM);
    }
}

/// Draw right-edge value pills and return the horizontal width occupied from `plot_x + plot_w`.
fn draw_right_badges(
    pix: &mut PixmapMut<'_>,
    fc: &mut FontCache,
    pb: &PanelBox,
    mut badges: Vec<(f32, String, [u8; 3])>,
) -> f32 {
    if badges.is_empty() { return 0.0; }
    badges.sort_by(|a, b| a.0.total_cmp(&b.0));
    let sz = 11.0_f32;
    let gap = 14.5_f32;
    let top_lim = pb.plot_y + 16.0;
    let bot_lim = pb.plot_y + pb.plot_h - 9.0;
    let mut ys: Vec<f32> = badges.iter().map(|b| b.0.clamp(top_lim, bot_lim)).collect();
    // 2-pass bidirectional de-overlapping: push down, then pull up from bottom floor!
    for i in 1..ys.len() {
        if ys[i] - ys[i - 1] < gap {
            ys[i] = ys[i - 1] + gap;
        }
    }
    if let Some(last) = ys.last_mut() {
        if *last > bot_lim {
            *last = bot_lim;
        }
    }
    for i in (0..ys.len().saturating_sub(1)).rev() {
        if ys[i + 1] - ys[i] < gap {
            ys[i] = (ys[i + 1] - gap).max(top_lim);
        }
    }
    let mut max_tw = 0.0_f32;
    for (by, (_, txt, col)) in ys.into_iter().zip(badges) {
        let tw = fc.measure(&txt, sz);
        max_tw = max_tw.max(tw);
        let bx = (pb.plot_x + pb.plot_w - tw - 6.0).max(pb.plot_x + 2.0);
        fill_rect(pix, bx - 3.0, by - 6.5, tw + 6.0, 13.5, [15, 17, 22, 225]);
        fc.draw(pix, &txt, bx, by - 5.5, sz, [col[0], col[1], col[2], 255]);
    }
    max_tw + 9.0
}

#[derive(Clone, Debug)]
struct LegendItem {
    text: String,
    color: [u8; 3],
    text_w: f32,
    has_swatch: bool,
}

#[derive(Clone, Debug)]
struct HeaderLayout {
    hdr_text: String,
    pill_x: f32,
    pill_y: f32,
    pill_w: f32,
    pill_h: f32,
    lines: Vec<Vec<LegendItem>>,
}

fn fit_text(measure: &mut impl FnMut(&str, f32) -> f32, text: &str, size: f32, max_w: f32) -> (String, f32) {
    let w = measure(text, size);
    if w <= max_w || text.is_empty() {
        return (text.to_string(), w);
    }
    let ell_w = measure("…", size);
    if max_w <= ell_w {
        return (String::new(), 0.0);
    }
    let chars: Vec<char> = text.chars().collect();
    let (mut lo, mut hi) = (0usize, chars.len());
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        let cand: String = chars[..mid].iter().chain(std::iter::once(&'…')).collect();
        if measure(&cand, size) <= max_w {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    if lo == 0 {
        ("…".to_string(), ell_w)
    } else {
        let out: String = chars[..lo].iter().chain(std::iter::once(&'…')).collect();
        let ow = measure(&out, size);
        (out, ow)
    }
}

fn layout_panel_header(
    measure: &mut impl FnMut(&str, f32) -> f32,
    pb: &PanelBox,
    hdr: &str,
    legend: &[(&str, [u8; 3])],
    right_badge_w: f32,
) -> HeaderLayout {
    const TITLE_SZ: f32 = 12.0;
    const LEG_SZ: f32 = 10.5;
    const PAD_X: f32 = 4.0;
    const SWATCH_W: f32 = 9.5;
    const ITEM_GAP: f32 = 7.0;
    const HDR_H: f32 = 16.5;
    const LINE_H: f32 = 13.5;

    let avail_w = (pb.plot_w - 4.0).max(16.0);
    let right_margin = if right_badge_w > 0.0 {
        right_badge_w + 8.0
    } else {
        6.0
    };
    let min_pill_w = 40.0_f32.min(avail_w);
    let max_pill_w = (pb.plot_w - 2.0 - right_margin).max(min_pill_w).min(avail_w);
    let inner_w = (max_pill_w - 2.0 * PAD_X).max(8.0);

    let (hdr_text, hdr_w) = fit_text(measure, hdr, TITLE_SZ, inner_w);
    let max_lines = (((pb.plot_h * 0.45) - HDR_H) / LINE_H).floor().clamp(1.0, 4.0) as usize;

    let mut lines: Vec<Vec<LegendItem>> = Vec::new();
    let mut max_line_w = 0.0_f32;
    if legend.len() > 1 {
        let mut cur_line: Vec<LegendItem> = Vec::new();
        let mut cur_w = 0.0_f32;
        let max_item_text_w = (inner_w - SWATCH_W).max(4.0);

        for (idx, &(lbl, col)) in legend.iter().enumerate() {
            let compact = short_lbl(lbl, 18);
            let (s, sw) = fit_text(measure, &compact, LEG_SZ, max_item_text_w);
            let item_w = SWATCH_W + sw;
            let need_w = if cur_line.is_empty() { item_w } else { ITEM_GAP + item_w };

            if !cur_line.is_empty() && cur_w + need_w > inner_w {
                if lines.len() + 1 >= max_lines {
                    let mut rem = legend.len() - idx;
                    loop {
                        let tag = format!("+{rem}");
                        let tag_w = measure(&tag, LEG_SZ);
                        let tag_need = if cur_line.is_empty() { tag_w } else { ITEM_GAP + tag_w };
                        if cur_w + tag_need <= inner_w {
                            cur_line.push(LegendItem {
                                text: tag,
                                color: [TEXT_DIM[0], TEXT_DIM[1], TEXT_DIM[2]],
                                text_w: tag_w,
                                has_swatch: false,
                            });
                            cur_w += tag_need;
                            break;
                        }
                        if let Some(popped) = cur_line.pop() {
                            let popped_w = SWATCH_W + popped.text_w;
                            cur_w = if cur_line.is_empty() {
                                0.0
                            } else {
                                (cur_w - ITEM_GAP - popped_w).max(0.0)
                            };
                            rem += 1;
                        } else {
                            break;
                        }
                    }
                    break;
                }
                max_line_w = max_line_w.max(cur_w);
                lines.push(cur_line);
                cur_line = Vec::new();
                cur_w = 0.0;
            }

            let add_w = if cur_line.is_empty() { item_w } else { ITEM_GAP + item_w };
            cur_line.push(LegendItem {
                text: s,
                color: col,
                text_w: sw,
                has_swatch: true,
            });
            cur_w += add_w;
        }
        if !cur_line.is_empty() {
            max_line_w = max_line_w.max(cur_w);
            lines.push(cur_line);
        }
    }

    let pill_w = (hdr_w.max(max_line_w) + 2.0 * PAD_X).min(max_pill_w);
    let pill_h = HDR_H + (lines.len() as f32) * LINE_H;
    HeaderLayout {
        hdr_text,
        pill_x: pb.plot_x + 2.0,
        pill_y: pb.plot_y + 2.0,
        pill_w,
        pill_h,
        lines,
    }
}

fn draw_panel_header(
    pix: &mut PixmapMut<'_>,
    fc: &mut FontCache,
    pb: &PanelBox,
    hdr: &str,
    legend: &[(&str, [u8; 3])],
    right_badge_w: f32,
) {
    let title_sz = 12.0_f32;
    let leg_sz = 10.5_f32;
    let lay = layout_panel_header(&mut |s, sz| fc.measure(s, sz), pb, hdr, legend, right_badge_w);
    fill_rect(pix, lay.pill_x, lay.pill_y, lay.pill_w, lay.pill_h, [15, 17, 22, 215]);
    fc.draw(pix, &lay.hdr_text, lay.pill_x + 4.0, lay.pill_y + 1.5, title_sz, TEXT_MAIN);
    for (li, row) in lay.lines.iter().enumerate() {
        let mut lx = lay.pill_x + 4.0;
        let ly = lay.pill_y + 16.0 + (li as f32) * 13.5;
        for (ii, item) in row.iter().enumerate() {
            if ii > 0 {
                lx += 7.0;
            }
            if item.has_swatch {
                fill_rect(pix, lx, ly + 2.5, 7.0, 6.0, [item.color[0], item.color[1], item.color[2], 255]);
                fc.draw(pix, &item.text, lx + 9.5, ly, leg_sz, TEXT_DIM);
                lx += 9.5 + item.text_w;
            } else {
                fc.draw(pix, &item.text, lx, ly, leg_sz, TEXT_DIM);
                lx += item.text_w;
            }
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
    let mut fc = FontCache::load();
    let imgs: Vec<Pixmap> = inputs.iter().map(|p| load_pixmap(p)).collect::<Result<Vec<_>, _>>()?;
    let tw = tile_w_opt.unwrap_or_else(|| imgs[0].width().min(800));
    let th = ((imgs[0].height() as f32 * (tw as f32 / imgs[0].width().max(1) as f32)).round() as u32).max(64);
    let cols = cols_opt.unwrap_or(inputs.len().min(4));
    let rows = inputs.len().div_ceil(cols);
    let (hdr, gap, pad) = (22u32, 6u32, 6u32);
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
        fc.draw(&mut out.as_mut(), &lbl, ox as f32 + 6.0, oy as f32 + 4.0, 12.5, TEXT_MAIN);
        let sc = (tw as f32 / img.width().max(1) as f32).min(th as f32 / img.height().max(1) as f32);
        let dx = ox as f32 + (tw as f32 - img.width() as f32 * sc) * 0.5;
        let dy = (oy + hdr) as f32 + (th as f32 - img.height() as f32 * sc) * 0.5;
        let paint = tiny_skia::PixmapPaint { quality: tiny_skia::FilterQuality::Bilinear, ..Default::default() };
        out.draw_pixmap(0, 0, img.as_ref(), &paint, Transform::from_scale(sc, sc).post_translate(dx, dy), None);
        stroke_rect(&mut out.as_mut(), ox as f32, oy as f32, tw as f32, (th + hdr) as f32, BORDER);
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

fn short_lbl(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    if let Some(stem) = s.strip_suffix("(R)").filter(|_| max_chars >= 5) {
        let prefix: String = stem.chars().take(max_chars - 4).collect();
        return format!("{prefix}…(R)");
    }
    let prefix: String = s.chars().take(max_chars.saturating_sub(1)).collect();
    format!("{prefix}…")
}

fn collect_screen_segs(
    xs: &[f64],
    ys: &[f64],
    x_min: f64,
    x_max: f64,
    map_x: &dyn Fn(f64) -> f32,
    map_y: &dyn Fn(f64) -> Option<f32>,
    plot_w: usize,
) -> Vec<Vec<(f32, f32)>> {
    let mut segs: Vec<Vec<(f32, f32)>> = Vec::new();
    let mut cur: Vec<(f32, f32)> = Vec::new();
    for i in 0..xs.len().min(ys.len()) {
        let (x, y) = (xs[i], ys[i]);
        if !x.is_finite() || x < x_min || x > x_max { continue; }
        if !y.is_finite() {
            if !cur.is_empty() { segs.push(std::mem::take(&mut cur)); }
            continue;
        }
        if let Some(py) = map_y(y) {
            cur.push((map_x(x), py));
        } else if !cur.is_empty() {
            segs.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() { segs.push(cur); }
    let cap = plot_w.max(64) * 2;
    for seg in &mut segs {
        if seg.len() <= cap { continue; }
        let mut out = Vec::with_capacity(cap);
        let mut i = 0;
        while i < seg.len() {
            let col = seg[i].0.floor() as i32;
            let (first, mut ymin, mut ymax, mut last) = (seg[i], seg[i], seg[i], seg[i]);
            i += 1;
            while i < seg.len() && seg[i].0.floor() as i32 == col {
                let p = seg[i];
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
        *seg = out;
    }
    segs
}

fn draw_polyline_segs(pix: &mut PixmapMut<'_>, segs: &[Vec<(f32, f32)>], rgba: [u8; 4], width: f32) {
    for seg in segs {
        draw_polyline(pix, seg, rgba, width);
    }
}

fn draw_no_data_panel(pix: &mut PixmapMut<'_>, fc: &mut FontCache, pb: &PanelBox, id: &str, title: &str) {
    let hdr = format!("[{id}] {title}");
    draw_panel_header(pix, fc, pb, &hdr, &[], 0.0);
    let msg = "NO DATA (missing / all-null / masked)";
    let tw = fc.measure(msg, 12.0);
    let mx = pb.plot_x + (pb.plot_w - tw) * 0.5;
    let my = pb.plot_y + pb.plot_h * 0.5 - 6.0;
    fill_rect(pix, mx - 8.0, my - 4.0, tw + 16.0, 20.0, [48, 28, 34, 230]);
    stroke_rect(pix, mx - 8.0, my - 4.0, tw + 16.0, 20.0, [255, 107, 107, 200]);
    fc.draw(pix, msg, mx, my, 12.0, [255, 160, 160, 255]);
}

pub(crate) fn draw_hdashed(pix: &mut PixmapMut<'_>, x0: f32, x1: f32, y: f32, rgba: [u8; 4], width: f32) {
    let mut pb = PathBuilder::new();
    pb.move_to(x0, y);
    pb.line_to(x1, y);
    let Some(path) = pb.finish() else { return };
    let mut paint = Paint::default();
    paint.set_color_rgba8(rgba[0], rgba[1], rgba[2], rgba[3]);
    let stroke = Stroke { width, dash: StrokeDash::new(vec![5.0, 3.0], 0.0), ..Stroke::default() };
    pix.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
}

fn last_valid_in_range(xs: &[f64], ys: &[f64], x_min: f64, x_max: f64, map_y: &dyn Fn(f64) -> Option<f32>) -> Option<(f64, f32, f64)> {
    for i in (0..xs.len().min(ys.len())).rev() {
        let (x, y) = (xs[i], ys[i]);
        if x.is_finite() && y.is_finite() && x >= x_min && x <= x_max {
            if let Some(py) = map_y(y) { return Some((x, py, y)); }
        }
    }
    None
}

pub(crate) fn fill_rect(pix: &mut PixmapMut<'_>, x: f32, y: f32, w: f32, h: f32, rgba: [u8; 4]) {
    let (pw, ph) = (pix.width() as i32, pix.height() as i32);
    let x0 = (x.floor() as i32).clamp(0, pw);
    let y0 = (y.floor() as i32).clamp(0, ph);
    let x1 = ((x + w).ceil() as i32).clamp(0, pw);
    let y1 = ((y + h).ceil() as i32).clamp(0, ph);
    if x0 >= x1 || y0 >= y1 { return; }
    let data = pix.data_mut();
    let a = rgba[3] as u32;
    if a == 255 {
        for py in y0..y1 {
            let row = (py * pw) as usize;
            for px in x0..x1 {
                let idx = (row + px as usize) * 4;
                data[idx] = rgba[0];
                data[idx + 1] = rgba[1];
                data[idx + 2] = rgba[2];
                data[idx + 3] = 255;
            }
        }
    } else if a > 0 {
        let inv = 255 - a;
        let (sr, sg, sb) = (rgba[0] as u32 * a, rgba[1] as u32 * a, rgba[2] as u32 * a);
        for py in y0..y1 {
            let row = (py * pw) as usize;
            for px in x0..x1 {
                let idx = (row + px as usize) * 4;
                data[idx] = ((sr + data[idx] as u32 * inv + 127) / 255) as u8;
                data[idx + 1] = ((sg + data[idx + 1] as u32 * inv + 127) / 255) as u8;
                data[idx + 2] = ((sb + data[idx + 2] as u32 * inv + 127) / 255) as u8;
                data[idx + 3] = 255;
            }
        }
    }
}

pub(crate) fn hline_fast(pix: &mut PixmapMut<'_>, x0: f32, x1: f32, y: f32, rgba: [u8; 4]) {
    fill_rect(pix, x0, y.round(), (x1 - x0).max(1.0), 1.0, rgba);
}

pub(crate) fn vline_fast(pix: &mut PixmapMut<'_>, x: f32, y0: f32, y1: f32, rgba: [u8; 4]) {
    fill_rect(pix, x.round(), y0, 1.0, (y1 - y0).max(1.0), rgba);
}

pub(crate) fn stroke_rect(pix: &mut PixmapMut<'_>, x: f32, y: f32, w: f32, h: f32, rgba: [u8; 4]) {
    hline_fast(pix, x, x + w, y, rgba);
    hline_fast(pix, x, x + w, y + h - 1.0, rgba);
    vline_fast(pix, x, y, y + h, rgba);
    vline_fast(pix, x + w - 1.0, y, y + h, rgba);
}

fn draw_vdashed(pix: &mut PixmapMut<'_>, x: f32, y0: f32, y1: f32, rgba: [u8; 4], width: f32) {
    let mut pb = PathBuilder::new();
    pb.move_to(x, y0);
    pb.line_to(x, y1);
    let Some(path) = pb.finish() else { return };
    let mut paint = Paint::default();
    paint.set_color_rgba8(rgba[0], rgba[1], rgba[2], rgba[3]);
    let stroke = Stroke { width, dash: StrokeDash::new(vec![4.0, 3.0], 0.0), ..Stroke::default() };
    pix.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
}

pub(crate) fn draw_polyline(pix: &mut PixmapMut<'_>, pts: &[(f32, f32)], rgba: [u8; 4], width: f32) {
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

pub(crate) fn save_pixmap(pix: &Pixmap, out_path: &Path) -> Result<(), String> {
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
    }
    let is_webp = out_path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("webp"));
    if !is_webp {
        return pix.save_png(out_path).map_err(|e| format!("write PNG {}: {e}", out_path.display()));
    }
    save_webp_fast(pix.data(), pix.width(), pix.height(), out_path)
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

#[cfg(test)]
mod tests {
    use super::*;

    fn mono_measure(text: &str, size: f32) -> f32 {
        text.chars().count() as f32 * size * 0.6
    }

    fn line_pixel_width(row: &[LegendItem]) -> f32 {
        let mut w = 0.0_f32;
        for (i, item) in row.iter().enumerate() {
            if i > 0 {
                w += 7.0;
            }
            w += if item.has_swatch { 9.5 } else { 0.0 } + item.text_w;
        }
        w
    }

    #[test]
    fn legend_respects_right_badge_margin_and_wraps_multiarm() {
        let pb = PanelBox {
            px: 0.0,
            py: 0.0,
            ph: 360.0,
            plot_x: 48.0,
            plot_y: 4.0,
            plot_w: 496.0,
            plot_h: 339.0,
        };
        let badge_w = 44.0_f32;
        let legend = vec![
            ("ctrl_4m:starters", PALETTE[0]),
            ("exp_4m:starters", PALETTE[1]),
            ("ctrl_4m:bench", PALETTE[2]),
            ("exp_4m:bench", PALETTE[3]),
            ("ctrl_4m:team", PALETTE[4]),
            ("exp_4m:team", PALETTE[5]),
            ("ctrl_4m:rep_players_r_variation(R)", PALETTE[6]),
            ("exp_4m:rep_players_r_variation(R)", PALETTE[7]),
            ("ctrl_4m:global", PALETTE[0]),
            ("exp_4m:global", PALETTE[1]),
        ];
        let long_hdr = "[isotropy_cos] Very Long Multi-Arm Panel Title That Must Not Collide With Right Edge Badges Or Axis Ticks";
        let lay = layout_panel_header(&mut mono_measure, &pb, long_hdr, &legend, badge_w);

        let badge_left_x = pb.plot_x + pb.plot_w - badge_w;
        assert!(
            lay.pill_x + lay.pill_w <= badge_left_x - 8.0 + 1e-3,
            "pill right {} collided with badge left {}",
            lay.pill_x + lay.pill_w,
            badge_left_x
        );
        assert!(lay.hdr_text.ends_with('…'), "expected long header to truncate cleanly");
        assert!(
            mono_measure(&lay.hdr_text, 12.0) <= lay.pill_w - 8.0 + 1e-3,
            "header text overflowed pill"
        );
        assert!(
            lay.lines.len() >= 2 && lay.lines.len() <= 4,
            "expected clean 2-4 line wrapping, got {}",
            lay.lines.len()
        );
        let total_items: usize = lay.lines.iter().map(Vec::len).sum();
        assert_eq!(total_items, legend.len(), "all 10 legend entries should fit without loss");
        for row in &lay.lines {
            let rw = line_pixel_width(row);
            assert!(
                lay.pill_x + 4.0 + rw <= badge_left_x - 12.0 + 1e-3,
                "legend line right edge {} breached right-badge gutter",
                lay.pill_x + 4.0 + rw
            );
        }
        // Dual-axis (R) suffix preserved on truncated labels
        let has_r_tag = lay
            .lines
            .iter()
            .flatten()
            .any(|it| it.text.ends_with("…(R)"));
        assert!(has_r_tag, "expected truncated dual-axis label to preserve (R) suffix");
    }

    #[test]
    fn legend_overflow_caps_lines_and_stays_inside_margin() {
        let pb = PanelBox {
            px: 0.0,
            py: 0.0,
            ph: 220.0,
            plot_x: 48.0,
            plot_y: 4.0,
            plot_w: 340.0,
            plot_h: 199.0,
        };
        let badge_w = 48.0_f32;
        let names: Vec<String> = (0..24).map(|i| format!("arm{i}:metric_val")).collect();
        let legend: Vec<(&str, [u8; 3])> = names
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_str(), PALETTE[i % PALETTE.len()]))
            .collect();

        let lay = layout_panel_header(&mut mono_measure, &pb, "[p0] Stress", &legend, badge_w);
        let badge_left_x = pb.plot_x + pb.plot_w - badge_w;
        assert!(lay.pill_x + lay.pill_w <= badge_left_x - 8.0 + 1e-3);
        assert!(lay.lines.len() <= 4);
        let last_item = lay.lines.last().unwrap().last().unwrap();
        assert!(!last_item.has_swatch && last_item.text.starts_with('+'));
        for row in &lay.lines {
            assert!(line_pixel_width(row) <= lay.pill_w - 8.0 + 1e-3);
        }
    }

    #[test]
    fn prune_empty_drops_missing_panels_and_series_and_reflows_height() {
        let jsonl = "\
{\"step\": 100, \"a\": 1.0, \"b\": 2.0, \"y2_only\": 5.0, \"nonpos\": 0.0}\n\
{\"step\": 200, \"a\": 1.5, \"b\": 2.5, \"y2_only\": 6.0, \"nonpos\": -1.0}\n";
        let tbl = Table::parse_jsonl("run_a", jsonl, Path::new(".")).unwrap();

        let toon_src = "\
title: Master 12-Panel Spec
size: 1800x1520
cols: 3
x: step
smooth: off
panels[12]{id,kind,title,y,y2,yrange,y2range,scale}:
  p1,line,Full,\"a,b\",,,,lin
  p2,line,Partial,\"a_lbl=a,missing_col,b_lbl=b\",,,,lin
  p3,line,DropY2,a,missing_y2,,0:1,lin|log
  p4,line,PromoteY2,missing_y,y2_only,,0:10,lin|log
  p5,line,Keep5,a,,,,lin
  p6,line,Keep6,b,,,,lin
  p7,line,Keep7,a,,,,lin
  p8,scatter,ScatterPartial,\"step:a,step:missing_col\",,,,lin
  p9,hist,HistPartial,\"b,missing_col\",,,,lin
  e1,line,EmptyMissing,\"rep_cka_clean,rep_cka_noisy\",,,,lin
  e2,line,EmptyLogNonPos,nonpos,,,,log
  e3,hist,EmptyHist,rep_missing_hist,,,,lin
";
        let mut spec = RenderSpec::parse_toon(toon_src).unwrap();
        let rep = prune_empty_panels(&[tbl], &mut spec).unwrap();

        assert_eq!(rep.orig_panels, 12);
        assert_eq!(rep.kept_panels, 9);
        assert_eq!(rep.dropped_panels, 3);
        // Dropped series: p2(1) + p3(1) + p4(1) + p8(1) + p9(1) + e1(2) + e2(1) + e3(1) = 9
        assert_eq!(rep.dropped_series, 9);
        assert_eq!(spec.panels.len(), 9);

        // Partial multi-series resolution
        let p2 = spec.panels.iter().find(|p| p.id == "p2").unwrap();
        assert_eq!(p2.y_exprs, vec!["a_lbl=a", "b_lbl=b"]);

        // Dangling y2 cleared cleanly
        let p3 = spec.panels.iter().find(|p| p.id == "p3").unwrap();
        assert!(p3.y2_exprs.is_empty());
        assert_eq!(p3.y2_range, None);

        // y2 promoted to y when y is absent
        let p4 = spec.panels.iter().find(|p| p.id == "p4").unwrap();
        assert_eq!(p4.y_exprs, vec!["y2_only"]);
        assert!(p4.y2_exprs.is_empty());
        assert_eq!(p4.y_scale, YScale::Log);
        assert_eq!(p4.y_range, Some((0.0, 10.0)));

        // Canvas height reflowed cleanly from 4 rows -> 3 rows
        assert_eq!(rep.orig_height, 1520);
        assert!(
            rep.new_height < 1200 && rep.new_height > 1100,
            "expected ~1150px for 3/4 rows, got {}",
            rep.new_height
        );
        assert_eq!(spec.height, rep.new_height);

        // Emitted TOON manifest round-trips cleanly
        let reparsed = RenderSpec::parse_toon(&spec.to_toon()).unwrap();
        assert_eq!(reparsed.panels.len(), 9);
        assert_eq!(reparsed.height, rep.new_height);
    }

    #[test]
    fn prune_empty_clamps_cols_and_errors_when_all_empty() {
        let jsonl = "{\"step\": 1, \"ok\": 1.0}\n{\"step\": 2, \"ok\": 2.0}\n";
        let tbl = Table::parse_jsonl("r", jsonl, Path::new(".")).unwrap();

        let toon_two = "\
size: 1800x1520
cols: 3
x: step
panels[4]{id,kind,title,y,y2,yrange,y2range,scale}:
  k1,line,K1,ok,,,,lin
  k2,line,K2,ok*2,,,,lin
  e1,line,E1,nope1,,,,lin
  e2,line,E2,nope2,,,,lin
";
        let mut spec = RenderSpec::parse_toon(toon_two).unwrap();
        let rep = prune_empty_panels(std::slice::from_ref(&tbl), &mut spec).unwrap();
        assert_eq!(rep.kept_panels, 2);
        assert_eq!(spec.cols, Some(2));
        assert!(spec.height < 850);

        let toon_none = "\
size: 1600x960
x: step
panels[2]{id,kind,title,y,y2,yrange,y2range,scale}:
  e1,line,E1,nope1,,,,lin
  e2,line,E2,nope2,,,,lin
";
        let mut spec_none = RenderSpec::parse_toon(toon_none).unwrap();
        let err = prune_empty_panels(&[tbl], &mut spec_none).unwrap_err();
        assert!(err.contains("--prune-empty"));
    }

    #[test]
    fn interp_at_interpolates_and_refuses_extrapolation() {
        let xs = [0.0, 10.0, 20.0];
        let ys = [1.0, 3.0, 7.0];
        assert!((interp_at(&xs, &ys, 5.0) - 2.0).abs() < 1e-9);
        assert!((interp_at(&xs, &ys, 15.0) - 5.0).abs() < 1e-9);
        assert!((interp_at(&xs, &ys, 0.0) - 1.0).abs() < 1e-9);
        assert!(interp_at(&xs, &ys, -1.0).is_nan());
        assert!(interp_at(&xs, &ys, 25.0).is_nan());
    }

    #[test]
    fn mask_zeros_replaces_exact_sentinel_only() {
        let mut ys = [0.0, 0.001, -0.0, 2.5, f64::NAN];
        mask_zeros_inplace(&mut ys, true);
        assert!(ys[0].is_nan());
        assert!((ys[1] - 0.001).abs() < 1e-12);
        assert!(ys[2].is_nan());
        assert!((ys[3] - 2.5).abs() < 1e-12);
    }

    #[test]
    fn collect_screen_segs_splits_on_nan_and_log_gaps() {
        let xs = [0.0, 1.0, 2.0, 3.0, 4.0];
        let ys = [1.0, 2.0, f64::NAN, 4.0, 5.0];
        let segs = collect_screen_segs(&xs, &ys, 0.0, 4.0, &|x| x as f32, &|y| Some(y as f32), 100);
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].len(), 2);
        assert_eq!(segs[1].len(), 2);
    }

    #[test]
    fn prune_empty_respects_mask_zero_delta_vs_bar_and_heatmap() {
        let jsonl = "\
{\"step\": 1, \"zeros\": 0.0, \"neg\": -0.5, \"val\": 2.0}\n\
{\"step\": 2, \"zeros\": 0.0, \"neg\": -0.2, \"val\": 3.0}\n";
        let tbl = Table::parse_jsonl("r", jsonl, Path::new(".")).unwrap();
        let toon_src = "\
mask_zero: true
delta_vs: r
x: step
panels[4]{id,kind,title,y,y2,yrange,y2range,scale}:
  p_zero,line,AllZero,zeros,,,,lin
  p_neg,line,NegDelta,neg,,,,log
  p_bar,bar,BarVal,val,,,,lin
  p_heat,heatmap,HeatVal,\"val,zeros\",,,,lin
";
        let mut spec = RenderSpec::parse_toon(toon_src).unwrap();
        let rep = prune_empty_panels(&[tbl], &mut spec).unwrap();
        assert_eq!(rep.dropped_panels, 1);
        assert_eq!(rep.kept_panels, 3);
        let ids: Vec<&str> = spec.panels.iter().map(|p| p.id.as_str()).collect();
        assert_eq!(ids, vec!["p_neg", "p_bar", "p_heat"]);
        let heat = spec.panels.iter().find(|p| p.id == "p_heat").unwrap();
        assert_eq!(heat.y_exprs, vec!["val"]);
    }
}

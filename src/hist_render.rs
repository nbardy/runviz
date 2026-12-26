//! Publication-grade dark-theme histogram-over-time & cross-layer distribution renderers (v2.1):
//!   - `HistMode::Histmap`   (default): 2D Inferno PDF heatmap over time + `p50`/`p10-p90`/`p01-p99`
//!     contours + exact overflow callouts + resume-seam markers + calibrated health badges.
//!   - `HistMode::Ridgeline`: Overlapping filled density slices across time (cool -> warm) with
//!     true symlog Jacobian PDF & collision-free ticks.
//!   - `HistMode::Layerhist`: Scale-grouped cross-layer snapshot matrix (Weights / Emb / ReLU² /
//!     Linear / Logits) with amber `zero%` bars, density strip + boxplot + whiskers + overflow
//!     callouts (`◀ -111`, `79.5 ▶`) + calibrated health pills.
//!   - `HistMode::Diffmap`:   Diverging blue/red density drift `Δp_t = p_t - p_0` + `W1/σ` EMD badge.
//!   - `HistMode::Tail`:      Log-CCDF survival `log10 P(|x|/rms > z)` vs Gaussian & ReLU² theory.

use std::path::Path;

use tiny_skia::{Paint, PathBuilder, Pixmap, PixmapMut, Transform};

use crate::hist::{
    fmt_kurt, interval_mass, inv_symlog, is_relu_like, nice_bounds, nice_step, symlog,
    wasserstein1_norm, HistRecord,
};
use crate::render::{
    draw_hdashed, draw_polyline, fill_rect, hline_fast, save_pixmap, stroke_rect, vline_fast,
    FontCache, BG, BORDER, GRID, PANEL_BG, TEXT_DIM, TEXT_MAIN,
};
use crate::summary::fmt_num;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HistMode {
    Histmap,
    Ridgeline,
    Layerhist,
    Diffmap,
    Tail,
}

impl HistMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "histmap" | "heatmap" | "heat" | "map" => Ok(Self::Histmap),
            "ridgeline" | "ridge" | "joy" | "joyplot" => Ok(Self::Ridgeline),
            "layerhist" | "layers" | "snapshot" | "matrix" => Ok(Self::Layerhist),
            "diffmap" | "diff" | "drift" | "emd" => Ok(Self::Diffmap),
            "tail" | "ccdf" | "survival" => Ok(Self::Tail),
            other => Err(format!(
                "unknown --mode '{other}' (use histmap, ridgeline, layerhist, diffmap, or tail)"
            )),
        }
    }
}

pub struct HistRenderOpts {
    pub mode: HistMode,
    pub symlog: bool,
    pub group_scale: bool,
    pub step: Option<i64>,
    pub width: u32,
    pub height: Option<u32>,
    pub cols: Option<usize>,
    pub title: Option<String>,
}

/// Perceptual dark-theme Magma/Inferno colormap for normalized density `t in [0, 1]`.
fn inferno_lut(t: f32) -> [u8; 4] {
    let t = t.clamp(0.0, 1.0);
    const STOPS: [[f32; 3]; 6] = [
        [21.0, 24.0, 32.0],
        [45.0, 25.0, 92.0],
        [124.0, 34.0, 128.0],
        [204.0, 66.0, 88.0],
        [249.0, 152.0, 40.0],
        [252.0, 244.0, 178.0],
    ];
    let scaled = t * ((STOPS.len() - 1) as f32);
    let idx = (scaled.floor() as usize).min(STOPS.len() - 2);
    let f = scaled - (idx as f32);
    let a = STOPS[idx];
    let b = STOPS[idx + 1];
    [
        (a[0] + (b[0] - a[0]) * f).round() as u8,
        (a[1] + (b[1] - a[1]) * f).round() as u8,
        (a[2] + (b[2] - a[2]) * f).round() as u8,
        255,
    ]
}

/// Diverging dark-theme colormap for `Δp_t in [-1, +1]`: cyan-blue (lost) -> panel bg -> coral-amber (gained).
fn diverging_lut(v: f32) -> [u8; 4] {
    let v = v.clamp(-1.0, 1.0);
    let s = v.signum() * v.abs().powf(0.65);
    let base = [21.0_f32, 24.0, 32.0];
    if s < 0.0 {
        let t = -s;
        let hi = [56.0_f32, 189.0, 248.0];
        let mid = [30.0_f32, 80.0, 168.0];
        let c = if t < 0.5 {
            let u = t * 2.0;
            [base[0] + (mid[0] - base[0]) * u, base[1] + (mid[1] - base[1]) * u, base[2] + (mid[2] - base[2]) * u]
        } else {
            let u = (t - 0.5) * 2.0;
            [mid[0] + (hi[0] - mid[0]) * u, mid[1] + (hi[1] - mid[1]) * u, mid[2] + (hi[2] - mid[2]) * u]
        };
        [c[0].round() as u8, c[1].round() as u8, c[2].round() as u8, 255]
    } else {
        let t = s;
        let mid = [184.0_f32, 52.0, 74.0];
        let hi = [255.0_f32, 188.0, 66.0];
        let c = if t < 0.5 {
            let u = t * 2.0;
            [base[0] + (mid[0] - base[0]) * u, base[1] + (mid[1] - base[1]) * u, base[2] + (mid[2] - base[2]) * u]
        } else {
            let u = (t - 0.5) * 2.0;
            [mid[0] + (hi[0] - mid[0]) * u, mid[1] + (hi[1] - mid[1]) * u, mid[2] + (hi[2] - mid[2]) * u]
        };
        [c[0].round() as u8, c[1].round() as u8, c[2].round() as u8, 255]
    }
}

/// Cool-to-warm step color for ridgeline & tail slices (`t in [0, 1]`).
fn ridge_color(t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    const STOPS: [[f32; 3]; 4] = [
        [76.0, 201.0, 240.0],
        [122.0, 229.0, 130.0],
        [255.0, 183.0, 52.0],
        [247.0, 67.0, 133.0],
    ];
    let s = t * ((STOPS.len() - 1) as f32);
    let i = (s.floor() as usize).min(STOPS.len() - 2);
    let f = s - (i as f32);
    let a = STOPS[i];
    let b = STOPS[i + 1];
    [
        (a[0] + (b[0] - a[0]) * f).round() as u8,
        (a[1] + (b[1] - a[1]) * f).round() as u8,
        (a[2] + (b[2] - a[2]) * f).round() as u8,
    ]
}

fn flag_color(flag: &str) -> [u8; 4] {
    match flag {
        "NAN_INF" => [255, 72, 96, 255],
        "DEAD" => [255, 136, 77, 255],
        "SPIKE" => [255, 209, 102, 255],
        "OUTLIER" => [255, 118, 117, 255],
        "COLLAPSE" => [247, 88, 178, 255],
        "DRIFT" | "SHIFT" => [144, 224, 239, 255],
        _ => [180, 190, 210, 255],
    }
}

fn layer_global_bounds(recs: &[HistRecord]) -> (f64, f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    let mut lt_sum = 0.0;
    for r in recs {
        lo = lo.min(r.lo);
        hi = hi.max(r.hi);
        lt_sum += r.linthresh.max(1e-4);
    }
    let (nlo, nhi) = nice_bounds(lo, hi);
    let lt = (lt_sum / (recs.len().max(1) as f64)).max(1e-4);
    (nlo, nhi, lt)
}

/// True probability density `f(x) = mass / dx` over `[val_lo, val_hi]`.
/// Exact Jacobian in `symlog` space: prevents unimodal Gaussians from rendering as fake bimodal camels!
fn sample_pdf(rec: &HistRecord, val_lo: f64, val_hi: f64) -> f64 {
    let dx = (val_hi - val_lo).abs();
    if dx <= 1e-15 {
        return 0.0;
    }
    interval_mass(rec, val_lo, val_hi) / dx
}

/// Generate clean ticks in either linear or symlog space (`0, ±lt, ±10^k, ±2*10^k, ±5*10^k`).
fn generate_ticks(v_lo: f64, v_hi: f64, use_sym: bool, lt: f64, target: usize) -> Vec<f64> {
    if !use_sym {
        let step = nice_step(v_hi - v_lo, target);
        let mut out = Vec::new();
        let mut v = (v_lo / step).ceil() * step;
        let mut guard = 0;
        while v <= v_hi + step * 1e-6 && guard < 24 {
            out.push(if v.abs() < step * 1e-4 { 0.0 } else { v });
            v += step;
            guard += 1;
        }
        return out;
    }
    let mut cands = Vec::new();
    if v_lo <= 0.0 && v_hi >= 0.0 {
        cands.push(0.0);
    }
    let max_abs = v_lo.abs().max(v_hi.abs()).max(lt * 2.0);
    let min_exp = (lt.max(1e-6)).log10().floor() as i32;
    let max_exp = max_abs.log10().ceil() as i32;
    for exp in min_exp..=max_exp {
        let base = 10_f64.powi(exp);
        for &m in &[1.0_f64, 2.0, 5.0] {
            let val = m * base;
            if val < lt * 0.6 {
                continue;
            }
            if val >= v_lo && val <= v_hi {
                cands.push(val);
            }
            if -val >= v_lo && -val <= v_hi {
                cands.push(-val);
            }
        }
    }
    cands.sort_by(|a, b| a.total_cmp(b));
    cands.dedup_by(|a, b| (*a - *b).abs() < lt * 1e-3);
    cands
}

fn draw_header_bar(
    pix: &mut PixmapMut<'_>,
    fc: &mut FontCache,
    w: u32,
    title: &str,
    subtitle: &str,
) {
    fill_rect(pix, 0.0, 0.0, w as f32, 34.0, [18, 21, 29, 255]);
    hline_fast(pix, 0.0, w as f32, 33.0, BORDER);
    fc.draw(pix, title, 12.0, 9.0, 14.0, TEXT_MAIN);
    let sw = fc.measure(subtitle, 10.5);
    fc.draw(pix, subtitle, (w as f32 - sw - 12.0).max(12.0), 11.0, 10.5, TEXT_DIM);
}

fn draw_badge(
    pix: &mut PixmapMut<'_>,
    fc: &mut FontCache,
    x_right: f32,
    y: f32,
    text: &str,
    fg: [u8; 4],
) -> f32 {
    let tw = fc.measure(text, 9.5);
    let bw = tw + 8.0;
    let x = x_right - bw;
    fill_rect(pix, x, y, bw, 14.0, [fg[0] / 5, fg[1] / 5, fg[2] / 5, 235]);
    stroke_rect(pix, x, y, bw, 14.0, [fg[0], fg[1], fg[2], 180]);
    fc.draw(pix, text, x + 4.0, y + 2.5, 9.5, fg);
    x - 4.0
}

fn draw_overflow_pill(
    pix: &mut PixmapMut<'_>,
    fc: &mut FontCache,
    x: f32,
    y: f32,
    text: &str,
    align_right: bool,
) {
    let tw = fc.measure(text, 8.5);
    let bw = tw + 6.0;
    let bx = if align_right { x - bw } else { x };
    fill_rect(pix, bx, y, bw, 12.0, [56, 16, 26, 235]);
    stroke_rect(pix, bx, y, bw, 12.0, [255, 78, 102, 220]);
    fc.draw(pix, text, bx + 3.0, y + 2.0, 8.5, [255, 165, 175, 255]);
}

fn fit_name(fc: &mut FontCache, name: &str, size: f32, max_w: f32) -> String {
    if fc.measure(name, size) <= max_w {
        return name.to_string();
    }
    let chars: Vec<char> = name.chars().collect();
    let mut start = 1usize;
    while start < chars.len() {
        let cand: String = std::iter::once('…').chain(chars[start..].iter().copied()).collect();
        if fc.measure(&cand, size) <= max_w {
            return cand;
        }
        start += 1;
    }
    "…".into()
}

/// Detect resume seams where `wall_s` reset backwards between consecutive steps.
fn detect_resume_seams(recs: &[HistRecord]) -> Vec<f64> {
    let mut seams = Vec::new();
    for i in 1..recs.len() {
        if recs[i].wall_s + 1.0 < recs[i - 1].wall_s {
            seams.push(0.5 * (recs[i - 1].step as f64 + recs[i].step as f64));
        }
    }
    seams
}

fn draw_vdashed(pix: &mut PixmapMut<'_>, x: f32, y0: f32, y1: f32, rgba: [u8; 4], width: f32) {
    let mut pb = PathBuilder::new();
    pb.move_to(x, y0);
    pb.line_to(x, y1);
    let Some(path) = pb.finish() else { return };
    let mut paint = Paint::default();
    paint.set_color_rgba8(rgba[0], rgba[1], rgba[2], rgba[3]);
    let stroke = tiny_skia::Stroke {
        width,
        dash: tiny_skia::StrokeDash::new(vec![4.0, 3.0], 0.0),
        ..tiny_skia::Stroke::default()
    };
    pix.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
}

pub fn render_histograms(
    layers: &[(String, Vec<HistRecord>)],
    opts: &HistRenderOpts,
    out_path: &Path,
) -> Result<(), String> {
    if layers.is_empty() {
        return Err("no layers matched for histogram rendering".into());
    }
    match opts.mode {
        HistMode::Histmap => render_histmap_grid(layers, opts, out_path),
        HistMode::Ridgeline => render_ridgeline_grid(layers, opts, out_path),
        HistMode::Layerhist => render_layerhist_matrix(layers, opts, out_path),
        HistMode::Diffmap => render_diffmap_grid(layers, opts, out_path),
        HistMode::Tail => render_tail_ccdf_grid(layers, opts, out_path),
    }
}

fn render_histmap_grid(
    layers: &[(String, Vec<HistRecord>)],
    opts: &HistRenderOpts,
    out_path: &Path,
) -> Result<(), String> {
    let n = layers.len();
    let cols = opts.cols.unwrap_or(match n {
        1 => 1,
        2 => 2,
        3..=6 => 3,
        _ => 4,
    });
    let rows = n.div_ceil(cols);
    let w = opts.width;
    let h = opts.height.unwrap_or_else(|| (44 + rows as u32 * 265).max(520));

    let mut pix = Pixmap::new(w, h).ok_or("failed to allocate pixmap")?;
    let mut pm = pix.as_mut();
    fill_rect(&mut pm, 0.0, 0.0, w as f32, h as f32, BG);
    let mut fc = FontCache::load();

    let scale_tag = if opts.symlog { "symlog PDF" } else { "lin PDF" };
    let title = opts
        .title
        .clone()
        .unwrap_or_else(|| format!("Layer Distribution Evolution ({n} layers · histmap · {scale_tag})"));
    let legend = "Inferno(log1p PDF) | White=p50 Cyan=p10/90 Amber=p01/99 Red=min/max | Gold dash=seam";
    draw_header_bar(&mut pm, &mut fc, w, &title, legend);

    let pad = 8.0_f32;
    let top_y = 40.0_f32;
    let pw = (w as f32 - pad * (cols as f32 + 1.0)) / (cols as f32);
    let ph = (h as f32 - top_y - pad * (rows as f32 + 1.0)) / (rows as f32);

    for (idx, (name, recs)) in layers.iter().enumerate() {
        let col = idx % cols;
        let row = idx / cols;
        let px = pad + (col as f32) * (pw + pad);
        let py = top_y + (row as f32) * (ph + pad);

        fill_rect(&mut pm, px, py, pw, ph, PANEL_BG);
        stroke_rect(&mut pm, px, py, pw, ph, BORDER);

        let Some(last) = recs.last() else { continue };
        let cflags = last.calibrated_flags();
        let mut rx = px + pw - 6.0;
        for fl in &cflags {
            rx = draw_badge(&mut pm, &mut fc, rx, py + 5.0, fl, flag_color(fl));
        }
        let stat_txt = format!(
            "rms={} z={:.0}% k={}",
            fmt_num(last.rms),
            last.zero_frac * 100.0,
            fmt_kurt(last.kurt)
        );
        let sw = fc.measure(&stat_txt, 9.5);
        let stat_x = rx - sw - 2.0;
        let max_name_w = (stat_x - (px + 14.0)).max(60.0);
        let disp_name = fit_name(&mut fc, name, 11.5, max_name_w);
        fc.draw(&mut pm, &disp_name, px + 8.0, py + 6.0, 11.5, TEXT_MAIN);
        if stat_x > px + 8.0 + fc.measure(&disp_name, 11.5) + 6.0 {
            fc.draw(&mut pm, &stat_txt, stat_x, py + 7.0, 9.5, TEXT_DIM);
        }

        let plot_x = px + 54.0;
        let plot_y = py + 24.0;
        let plot_w = (pw - 64.0).max(20.0);
        let plot_h = (ph - 44.0).max(20.0);
        stroke_rect(&mut pm, plot_x, plot_y, plot_w, plot_h, [40, 46, 62, 255]);

        let (v_lo, v_hi, lt) = layer_global_bounds(recs);
        let use_sym = opts.symlog || last.scale == "symlog";
        let (t_lo, t_hi) = if use_sym {
            (symlog(v_lo, lt), symlog(v_hi, lt))
        } else {
            (v_lo, v_hi)
        };
        let map_y = |v: f64| -> f32 {
            let tv = if use_sym { symlog(v, lt) } else { v };
            let frac = ((tv - t_lo) / (t_hi - t_lo).max(1e-15)).clamp(0.0, 1.0);
            plot_y + plot_h - (frac as f32) * plot_h
        };

        let s_min = recs.first().map(|r| r.step).unwrap_or(0) as f64;
        let s_max = recs.last().map(|r| r.step).unwrap_or(1).max(recs[0].step + 1) as f64;
        let map_x = |s: f64| -> f32 {
            let frac = ((s - s_min) / (s_max - s_min).max(1.0)).clamp(0.0, 1.0);
            plot_x + (frac as f32) * plot_w
        };

        // 1. 2D true-PDF heatmap (excluding Dirac-zero bin from normalization on sparse ReLU²)
        let relu_like = is_relu_like(name, last.min, last.zero_frac, last.skew);
        let n_ybins = 64_usize;
        let mut col_dens: Vec<Vec<f64>> = Vec::with_capacity(recs.len());
        let mut max_d = 1e-9_f64;
        for r in recs.iter() {
            let mut dcol = Vec::with_capacity(n_ybins);
            for yb in 0..n_ybins {
                let f0 = (yb as f64) / (n_ybins as f64);
                let f1 = ((yb + 1) as f64) / (n_ybins as f64);
                let t0 = t_lo + f0 * (t_hi - t_lo);
                let t1 = t_lo + f1 * (t_hi - t_lo);
                let (a, b) = if use_sym { (inv_symlog(t0, lt), inv_symlog(t1, lt)) } else { (t0, t1) };
                let d = sample_pdf(r, a, b);
                if !(relu_like && yb == 0) && d > max_d {
                    max_d = d;
                }
                dcol.push(d);
            }
            col_dens.push(dcol);
        }
        let scale_k = 12.0 / max_d.max(1e-9);
        let log_denom = (1.0 + 12.0_f64).ln();
        let cell_h = plot_h / (n_ybins as f32);
        for (i, r) in recs.iter().enumerate() {
            let cx = map_x(r.step as f64);
            let x0 = if i == 0 {
                plot_x
            } else {
                0.5 * (map_x(recs[i - 1].step as f64) + cx)
            };
            let x1 = if i + 1 == recs.len() {
                plot_x + plot_w
            } else {
                0.5 * (cx + map_x(recs[i + 1].step as f64))
            };
            let cw = (x1 - x0).max(1.0);
            for (yb, &d) in col_dens[i].iter().enumerate() {
                if d <= 0.0 {
                    continue;
                }
                let cy = plot_y + plot_h - ((yb + 1) as f32) * cell_h;
                let col_px = if relu_like && yb == 0 && r.zero_frac >= 0.25 {
                    [232, 168, 56, 220] // distinct amber Dirac-zero band
                } else {
                    let norm = ((1.0 + (d * scale_k).min(12.0)).ln() / log_denom) as f32;
                    inferno_lut(norm)
                };
                fill_rect(&mut pm, x0, cy, cw + 0.5, cell_h + 0.5, col_px);
            }
        }

        // Resume seams (amber vertical dashes)
        for seam_s in detect_resume_seams(recs) {
            let sx = map_x(seam_s);
            draw_vdashed(&mut pm, sx, plot_y, plot_y + plot_h, [255, 209, 102, 150], 1.0);
        }

        // 2. Collision-free Y ticks (linear or symlog!)
        let ticks = generate_ticks(v_lo, v_hi, use_sym, lt, 5);
        let mut last_tick_y = f32::INFINITY;
        for tv in ticks {
            let gy = map_y(tv);
            if gy < plot_y + 5.0 || gy > plot_y + plot_h - 5.0 {
                continue;
            }
            let is_zero = tv.abs() < 1e-12;
            if is_zero {
                draw_hdashed(&mut pm, plot_x, plot_x + plot_w, gy, [255, 255, 255, 95], 1.0);
            } else {
                hline_fast(&mut pm, plot_x, plot_x + plot_w, gy, [255, 255, 255, 22]);
            }
            if (last_tick_y - gy).abs() >= 13.0 {
                let lbl = fmt_num(tv);
                let lw = fc.measure(&lbl, 9.0);
                fc.draw(&mut pm, &lbl, plot_x - lw - 4.0, gy - 4.5, 9.0, TEXT_DIM);
                last_tick_y = gy;
            }
        }

        // 3. Quantile contour trajectories + outlier dots + exact overflow badges
        let mut p01_pts = Vec::with_capacity(recs.len());
        let mut p99_pts = Vec::with_capacity(recs.len());
        let mut p10_pts = Vec::with_capacity(recs.len());
        let mut p90_pts = Vec::with_capacity(recs.len());
        let mut p50_pts = Vec::with_capacity(recs.len());
        for r in recs.iter() {
            let x = map_x(r.step as f64);
            p01_pts.push((x, map_y(r.p01)));
            p99_pts.push((x, map_y(r.p99)));
            p10_pts.push((x, map_y(r.p10)));
            p90_pts.push((x, map_y(r.p90)));
            p50_pts.push((x, map_y(r.p50)));
            if r.max > r.p99 {
                let oy = map_y(r.max).clamp(plot_y + 2.0, plot_y + plot_h - 2.0);
                fill_rect(&mut pm, x - 1.5, oy - 1.5, 3.0, 3.0, [255, 78, 102, 230]);
            }
            if r.min < r.p01 {
                let oy = map_y(r.min).clamp(plot_y + 2.0, plot_y + plot_h - 2.0);
                fill_rect(&mut pm, x - 1.5, oy - 1.5, 3.0, 3.0, [255, 78, 102, 230]);
            }
        }
        draw_polyline(&mut pm, &p01_pts, [255, 196, 77, 175], 1.1);
        draw_polyline(&mut pm, &p99_pts, [255, 196, 77, 175], 1.1);
        draw_polyline(&mut pm, &p10_pts, [76, 201, 240, 210], 1.3);
        draw_polyline(&mut pm, &p90_pts, [76, 201, 240, 210], 1.3);
        draw_polyline(&mut pm, &p50_pts, [250, 252, 255, 245], 1.8);

        // Exact numeric overflow callouts on latest step when min/max exceeds nice bounds!
        if last.max > v_hi * 1.05 {
            let tag = format!("▲ {}", fmt_num(last.max));
            draw_overflow_pill(&mut pm, &mut fc, plot_x + plot_w - 3.0, plot_y + 3.0, &tag, true);
        }
        if last.min < v_lo - (v_hi - v_lo) * 0.05 {
            let tag = format!("▼ {}", fmt_num(last.min));
            draw_overflow_pill(&mut pm, &mut fc, plot_x + plot_w - 3.0, plot_y + plot_h - 15.0, &tag, true);
        }

        // 4. Actual logged X-axis step labels (start, closest mid, end)
        let mid_rec = &recs[recs.len() / 2];
        let mut x_ticks = vec![recs[0].step];
        if recs.len() >= 3 && mid_rec.step != recs[0].step && mid_rec.step != last.step {
            x_ticks.push(mid_rec.step);
        }
        if last.step != recs[0].step {
            x_ticks.push(last.step);
        }
        for (ti, &sv) in x_ticks.iter().enumerate() {
            let gx = map_x(sv as f64);
            let lbl = format!("{sv}");
            let lw = fc.measure(&lbl, 9.0);
            let lx = if ti == 0 {
                gx
            } else if ti + 1 == x_ticks.len() {
                (gx - lw).max(plot_x)
            } else {
                (gx - lw * 0.5).clamp(plot_x, plot_x + plot_w - lw)
            };
            fc.draw(&mut pm, &lbl, lx, plot_y + plot_h + 4.0, 9.0, TEXT_DIM);
        }
    }

    save_pixmap(&pix, out_path)
}

fn render_ridgeline_grid(
    layers: &[(String, Vec<HistRecord>)],
    opts: &HistRenderOpts,
    out_path: &Path,
) -> Result<(), String> {
    let n = layers.len();
    let cols = opts.cols.unwrap_or(match n {
        1 => 1,
        2 => 2,
        3..=6 => 3,
        _ => 4,
    });
    let rows = n.div_ceil(cols);
    let w = opts.width;
    let h = opts.height.unwrap_or_else(|| (44 + rows as u32 * 280).max(520));

    let mut pix = Pixmap::new(w, h).ok_or("failed to allocate pixmap")?;
    let mut pm = pix.as_mut();
    fill_rect(&mut pm, 0.0, 0.0, w as f32, h as f32, BG);
    let mut fc = FontCache::load();

    let scale_tag = if opts.symlog { "symlog PDF" } else { "lin PDF" };
    let title = opts
        .title
        .clone()
        .unwrap_or_else(|| format!("Layer Distribution Ridgelines ({n} layers · {scale_tag})"));
    draw_header_bar(
        &mut pm,
        &mut fc,
        w,
        &title,
        "Early (cyan) -> Late (magenta) · shared amplitude (sqrt PDF) · ReLU² non-zero scaled",
    );

    let pad = 8.0_f32;
    let top_y = 40.0_f32;
    let pw = (w as f32 - pad * (cols as f32 + 1.0)) / (cols as f32);
    let ph = (h as f32 - top_y - pad * (rows as f32 + 1.0)) / (rows as f32);

    for (idx, (name, recs)) in layers.iter().enumerate() {
        let col = idx % cols;
        let row = idx / cols;
        let px = pad + (col as f32) * (pw + pad);
        let py = top_y + (row as f32) * (ph + pad);
        fill_rect(&mut pm, px, py, pw, ph, PANEL_BG);
        stroke_rect(&mut pm, px, py, pw, ph, BORDER);

        let Some(last) = recs.last() else { continue };
        let cflags = last.calibrated_flags();
        let mut rx = px + pw - 6.0;
        for fl in &cflags {
            rx = draw_badge(&mut pm, &mut fc, rx, py + 5.0, fl, flag_color(fl));
        }
        let max_name_w = (rx - (px + 14.0)).max(60.0);
        let disp_name = fit_name(&mut fc, name, 11.5, max_name_w);
        fc.draw(&mut pm, &disp_name, px + 8.0, py + 6.0, 11.5, TEXT_MAIN);

        let plot_x = px + 46.0;
        let plot_y = py + 28.0;
        let plot_w = (pw - 56.0).max(20.0);
        let plot_h = (ph - 48.0).max(20.0);
        let (v_lo, v_hi, lt) = layer_global_bounds(recs);
        let use_sym = opts.symlog || last.scale == "symlog";
        let (t_lo, t_hi) = if use_sym {
            (symlog(v_lo, lt), symlog(v_hi, lt))
        } else {
            (v_lo, v_hi)
        };
        let map_x = |v: f64| -> f32 {
            let tv = if use_sym { symlog(v, lt) } else { v };
            let frac = ((tv - t_lo) / (t_hi - t_lo).max(1e-15)).clamp(0.0, 1.0);
            plot_x + (frac as f32) * plot_w
        };

        let max_slices = 10_usize;
        let slice_idxs: Vec<usize> = if recs.len() <= max_slices {
            (0..recs.len()).collect()
        } else {
            (0..max_slices)
                .map(|k| k * (recs.len() - 1) / (max_slices - 1))
                .collect()
        };
        let ns = slice_idxs.len().max(1);
        let spacing = plot_h / ((ns as f32) + 1.5);
        let peak_h = spacing * 1.85;

        if v_lo <= 0.0 && v_hi >= 0.0 {
            let zx = map_x(0.0);
            vline_fast(&mut pm, zx, plot_y, plot_y + plot_h, [255, 255, 255, 50]);
        }

        let relu_like = is_relu_like(name, last.min, last.zero_frac, last.skew);
        let n_xbins = 64_usize;
        let mut all_slices: Vec<Vec<(f32, f64)>> = Vec::with_capacity(ns);
        let mut global_max = 1e-9_f64;
        for &ri in &slice_idxs {
            let r = &recs[ri];
            let mut dens = Vec::with_capacity(n_xbins);
            for xb in 0..n_xbins {
                let f0 = (xb as f64) / (n_xbins as f64);
                let f1 = ((xb + 1) as f64) / (n_xbins as f64);
                let t0 = t_lo + f0 * (t_hi - t_lo);
                let t1 = t_lo + f1 * (t_hi - t_lo);
                let (a, b) = if use_sym { (inv_symlog(t0, lt), inv_symlog(t1, lt)) } else { (t0, t1) };
                let d = sample_pdf(r, a, b);
                if !(relu_like && xb == 0) && d > global_max {
                    global_max = d;
                }
                dens.push((plot_x + ((xb as f32 + 0.5) / n_xbins as f32) * plot_w, d));
            }
            all_slices.push(dens);
        }

        for (si, &ri) in slice_idxs.iter().enumerate() {
            let r = &recs[ri];
            let base_y = plot_y + spacing * ((si as f32) + 2.1);
            let frac_t = if ns <= 1 { 1.0 } else { (si as f32) / ((ns - 1) as f32) };
            let col_rgb = ridge_color(frac_t);

            let mut pb = PathBuilder::new();
            pb.move_to(plot_x, base_y);
            let mut pts = Vec::with_capacity(n_xbins);
            for &(gx, d) in &all_slices[si] {
                let ratio = (d / global_max).min(1.15);
                let h_px = (ratio.sqrt() as f32) * peak_h;
                let gy = (base_y - h_px).max(py + 22.0);
                pb.line_to(gx, gy);
                pts.push((gx, gy));
            }
            pb.line_to(plot_x + plot_w, base_y);
            pb.close();
            if let Some(path) = pb.finish() {
                let mut paint = Paint::default();
                paint.set_color_rgba8(col_rgb[0], col_rgb[1], col_rgb[2], 70);
                paint.anti_alias = true;
                pm.fill_path(&path, &paint, tiny_skia::FillRule::Winding, Transform::identity(), None);
            }
            hline_fast(&mut pm, plot_x, plot_x + plot_w, base_y, [60, 68, 86, 120]);
            draw_polyline(&mut pm, &pts, [col_rgb[0], col_rgb[1], col_rgb[2], 235], 1.4);

            let slbl = format!("s{}", r.step);
            let sw = fc.measure(&slbl, 9.0);
            fc.draw(&mut pm, &slbl, plot_x - sw - 4.0, base_y - 8.0, 9.0, TEXT_DIM);
        }

        // Collision-free bottom X ticks
        let ticks = generate_ticks(v_lo, v_hi, use_sym, lt, 5);
        let mut last_tx = f32::NEG_INFINITY;
        for xv in ticks {
            let gx = map_x(xv);
            let lbl = fmt_num(xv);
            let lw = fc.measure(&lbl, 9.0);
            let lx = (gx - lw * 0.5).clamp(plot_x, plot_x + plot_w - lw);
            if lx >= last_tx + 8.0 {
                fc.draw(&mut pm, &lbl, lx, plot_y + plot_h + 4.0, 9.0, TEXT_DIM);
                last_tx = lx + lw;
            }
        }
    }

    save_pixmap(&pix, out_path)
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum LayerGroup {
    WeightsCore,
    WeightsEmb,
    ActRelu2,
    ActLinear,
    ActLogits,
}

impl LayerGroup {
    fn classify(name: &str, r: &HistRecord) -> Self {
        let lo = name.to_ascii_lowercase();
        if lo.starts_with("w/") || lo.starts_with("g/") {
            if lo.contains("emb") || r.rms > 0.15 {
                Self::WeightsEmb
            } else {
                Self::WeightsCore
            }
        } else if lo.contains("logit") {
            Self::ActLogits
        } else if is_relu_like(name, r.min, r.zero_frac, r.skew) {
            Self::ActRelu2
        } else {
            Self::ActLinear
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::WeightsCore => "Weights — core / projections",
            Self::WeightsEmb => "Weights — embeddings / large-scale",
            Self::ActRelu2 => "Activations — sparse ReLU² (amber = zero%, strip = positive PDF)",
            Self::ActLinear => "Activations — linear / residual / prefix",
            Self::ActLogits => "Logits",
        }
    }
}

fn render_layerhist_matrix(
    layers: &[(String, Vec<HistRecord>)],
    opts: &HistRenderOpts,
    out_path: &Path,
) -> Result<(), String> {
    let mut rows_data: Vec<(&str, &HistRecord)> = Vec::new();
    let mut chosen_step: i64 = 0;
    for (name, recs) in layers {
        let picked = if let Some(target) = opts.step {
            recs.iter()
                .min_by_key(|r| (r.step - target).abs())
                .or_else(|| recs.last())
        } else {
            recs.last()
        };
        if let Some(r) = picked {
            chosen_step = chosen_step.max(r.step);
            rows_data.push((name.as_str(), r));
        }
    }
    if rows_data.is_empty() {
        return Err("no records for layerhist".into());
    }

    // Partition into scale groups (or single flat group if --no-group-scale)
    let mut groups: Vec<(String, Vec<(&str, &HistRecord)>)> = Vec::new();
    if opts.group_scale {
        for g_kind in [
            LayerGroup::WeightsCore,
            LayerGroup::WeightsEmb,
            LayerGroup::ActRelu2,
            LayerGroup::ActLinear,
            LayerGroup::ActLogits,
        ] {
            let bucket: Vec<(&str, &HistRecord)> = rows_data
                .iter()
                .copied()
                .filter(|&(nm, r)| LayerGroup::classify(nm, r) == g_kind)
                .collect();
            if !bucket.is_empty() {
                groups.push((g_kind.label().to_string(), bucket));
            }
        }
    } else {
        groups.push(("All Layers (shared scale)".into(), rows_data.clone()));
    }

    let n_total = rows_data.len();
    let row_h = 28.0_f32;
    let group_hdr_h = 24.0_f32;
    let group_axis_h = 24.0_f32;
    let group_gap = 10.0_f32;
    let total_body_h: f32 = groups
        .iter()
        .map(|(_, g)| group_hdr_h + (g.len() as f32) * row_h + group_axis_h + group_gap)
        .sum();
    let w = opts.width;
    let h = opts.height.unwrap_or_else(|| (52.0 + total_body_h).ceil() as u32).max(340);

    let mut pix = Pixmap::new(w, h).ok_or("failed to allocate pixmap")?;
    let mut pm = pix.as_mut();
    fill_rect(&mut pm, 0.0, 0.0, w as f32, h as f32, BG);
    let mut fc = FontCache::load();

    let scale_tag = if opts.symlog { "symlog PDF" } else { "lin PDF" };
    let title = opts.title.clone().unwrap_or_else(|| {
        format!("Cross-Layer Distribution Snapshot ({n_total} layers @ step {chosen_step} · {scale_tag})")
    });
    draw_header_bar(
        &mut pm,
        &mut fc,
        w,
        &title,
        "Strip=PDF  Box=p10..90  White=p50  Whiskers=p01..99  Red=min/max (◀/▶=overflow)",
    );

    let left_x = 225.0_f32;
    let right_x = (w as f32) - 365.0;
    let plot_w = (right_x - left_x).max(160.0);
    let mut cur_y = 42.0_f32;

    for (g_title, g_rows) in &groups {
        // Compute tight nice bounds for THIS group so weights & acts never crush each other!
        let mut g_lo = f64::INFINITY;
        let mut g_hi = f64::NEG_INFINITY;
        let mut lt_sum = 0.0;
        for &(_, r) in g_rows {
            g_lo = g_lo.min(r.lo);
            g_hi = g_hi.max(r.hi);
            lt_sum += r.linthresh.max(1e-5);
        }
        let (v_lo, v_hi) = nice_bounds(g_lo, g_hi);
        let lt = (lt_sum / (g_rows.len().max(1) as f64)).max(1e-5);
        let use_sym = opts.symlog;
        let (t_lo, t_hi) = if use_sym {
            (symlog(v_lo, lt), symlog(v_hi, lt))
        } else {
            (v_lo, v_hi)
        };
        let map_x = |v: f64| -> f32 {
            let tv = if use_sym { symlog(v, lt) } else { v };
            let frac = ((tv - t_lo) / (t_hi - t_lo).max(1e-15)).clamp(0.0, 1.0);
            left_x + (frac as f32) * plot_w
        };

        let hdr_txt = format!("{}   [{} .. {}]", g_title, fmt_num(v_lo), fmt_num(v_hi));
        fc.draw(&mut pm, &hdr_txt, 12.0, cur_y + 5.0, 11.0, [215, 224, 244, 255]);
        let top_y = cur_y + group_hdr_h;
        let bot_y = top_y + (g_rows.len() as f32) * row_h;
        fill_rect(&mut pm, left_x, top_y, plot_w, bot_y - top_y, PANEL_BG);
        stroke_rect(&mut pm, left_x, top_y, plot_w, bot_y - top_y, BORDER);

        // Collision-free vertical grid & value axis
        let ticks = generate_ticks(v_lo, v_hi, use_sym, lt, 8);
        let mut last_tx = f32::NEG_INFINITY;
        for xv in ticks {
            let gx = map_x(xv);
            let is_zero = xv.abs() < 1e-12;
            vline_fast(
                &mut pm,
                gx,
                top_y,
                bot_y,
                if is_zero { [255, 255, 255, 95] } else { GRID },
            );
            let lbl = fmt_num(xv);
            let lw = fc.measure(&lbl, 9.5);
            let lx = (gx - lw * 0.5).clamp(left_x - 10.0, right_x - lw + 10.0);
            if lx >= last_tx + 10.0 {
                fc.draw(&mut pm, &lbl, lx, bot_y + 5.0, 9.5, TEXT_DIM);
                last_tx = lx + lw;
            }
        }

        let n_xbins = 96_usize;
        let cell_w = plot_w / (n_xbins as f32);

        for (idx, &(name, r)) in g_rows.iter().enumerate() {
            let ry = top_y + (idx as f32) * row_h;
            if idx > 0 {
                hline_fast(&mut pm, 8.0, (w as f32) - 8.0, ry, [32, 37, 50, 180]);
            }
            let short_name = fit_name(&mut fc, name, 10.5, left_x - 20.0);
            fc.draw(&mut pm, &short_name, 12.0, ry + 8.0, 10.5, TEXT_MAIN);

            let relu_like = is_relu_like(name, r.min, r.zero_frac, r.skew);
            let mut dens = Vec::with_capacity(n_xbins);
            let mut max_d = 1e-9_f64;
            for xb in 0..n_xbins {
                let f0 = (xb as f64) / (n_xbins as f64);
                let f1 = ((xb + 1) as f64) / (n_xbins as f64);
                let t0 = t_lo + f0 * (t_hi - t_lo);
                let t1 = t_lo + f1 * (t_hi - t_lo);
                let (a, b) = if use_sym { (inv_symlog(t0, lt), inv_symlog(t1, lt)) } else { (t0, t1) };
                let d = sample_pdf(r, a, b);
                if !(relu_like && xb == 0) && d > max_d {
                    max_d = d;
                }
                dens.push(d);
            }
            let scale_k = 12.0 / max_d.max(1e-9);
            let log_den = (1.0 + 12.0_f64).ln();
            for (xb, &d) in dens.iter().enumerate() {
                if d <= 0.0 {
                    continue;
                }
                let col_px = if relu_like && xb == 0 && r.zero_frac >= 0.25 {
                    [232, 168, 56, 225]
                } else {
                    let norm = ((1.0 + (d * scale_k).min(12.0)).ln() / log_den) as f32;
                    inferno_lut(norm)
                };
                fill_rect(
                    &mut pm,
                    left_x + (xb as f32) * cell_w,
                    ry + 4.0,
                    cell_w + 0.5,
                    row_h - 8.0,
                    col_px,
                );
            }

            // Whiskers p01..p99, box p10..p90, median p50, and min/max dots or exact overflow pills!
            let cy = ry + row_h * 0.5;
            let x01 = map_x(r.p01);
            let x99 = map_x(r.p99);
            let x10 = map_x(r.p10);
            let x90 = map_x(r.p90);
            let x50 = map_x(r.p50);
            hline_fast(&mut pm, x01, x99, cy, [255, 209, 102, 220]);
            stroke_rect(&mut pm, x10, cy - 5.0, (x90 - x10).max(2.0), 10.0, [76, 201, 240, 235]);
            fill_rect(&mut pm, x50 - 1.0, cy - 7.0, 2.5, 14.0, [255, 255, 255, 255]);

            if r.min < v_lo - (v_hi - v_lo) * 0.03 {
                let tag = format!("◀ {}", fmt_num(r.min));
                draw_overflow_pill(&mut pm, &mut fc, left_x + 3.0, ry + 8.0, &tag, false);
            } else if r.min < r.p01 {
                let xm = map_x(r.min);
                fill_rect(&mut pm, xm - 2.0, cy - 2.0, 4.0, 4.0, [255, 78, 102, 240]);
            }
            if r.max > v_hi + (v_hi - v_lo) * 0.03 {
                let tag = format!("{} ▶", fmt_num(r.max));
                draw_overflow_pill(&mut pm, &mut fc, right_x - 3.0, ry + 8.0, &tag, true);
            } else if r.max > r.p99 {
                let xm = map_x(r.max);
                fill_rect(&mut pm, xm - 2.0, cy - 2.0, 4.0, 4.0, [255, 78, 102, 240]);
            }

            // Right-edge compact stats + calibrated health flags (zero collision!)
            let stats = format!(
                "rms={:<6} z={:>3.0}% k={:>5} cr={:>4.1}",
                fmt_num(r.rms),
                r.zero_frac * 100.0,
                fmt_kurt(r.kurt),
                r.crest().min(999.9),
            );
            fc.draw(&mut pm, &stats, right_x + 8.0, ry + 8.0, 9.5, TEXT_DIM);
            let mut bx = (w as f32) - 8.0;
            let cflags = r.calibrated_flags();
            if cflags.is_empty() {
                draw_badge(&mut pm, &mut fc, bx, ry + 7.0, "OK", [122, 229, 130, 230]);
            } else {
                for fl in &cflags {
                    bx = draw_badge(&mut pm, &mut fc, bx, ry + 7.0, fl, flag_color(fl));
                }
            }
        }

        cur_y = bot_y + group_axis_h + group_gap;
    }

    save_pixmap(&pix, out_path)
}

/// Wave-2 `--mode diffmap`: diverging `Δp_t = p_t - p_0` density drift + exact `W1/σ` EMD badge.
fn render_diffmap_grid(
    layers: &[(String, Vec<HistRecord>)],
    opts: &HistRenderOpts,
    out_path: &Path,
) -> Result<(), String> {
    let n = layers.len();
    let cols = opts.cols.unwrap_or(match n {
        1 => 1,
        2 => 2,
        3..=6 => 3,
        _ => 4,
    });
    let rows = n.div_ceil(cols);
    let w = opts.width;
    let h = opts.height.unwrap_or_else(|| (44 + rows as u32 * 265).max(520));

    let mut pix = Pixmap::new(w, h).ok_or("failed to allocate pixmap")?;
    let mut pm = pix.as_mut();
    fill_rect(&mut pm, 0.0, 0.0, w as f32, h as f32, BG);
    let mut fc = FontCache::load();

    let title = opts
        .title
        .clone()
        .unwrap_or_else(|| format!("Layer Density Drift Δp_t = p_t - p_0 ({n} layers · diffmap)"));
    draw_header_bar(
        &mut pm,
        &mut fc,
        w,
        &title,
        "Cyan/Blue = lost mass vs s0  |  Red/Gold = gained mass  |  Badge = W1/σ0 EMD & Δrms%",
    );

    let pad = 8.0_f32;
    let top_y = 40.0_f32;
    let pw = (w as f32 - pad * (cols as f32 + 1.0)) / (cols as f32);
    let ph = (h as f32 - top_y - pad * (rows as f32 + 1.0)) / (rows as f32);

    for (idx, (name, recs)) in layers.iter().enumerate() {
        let col = idx % cols;
        let row = idx / cols;
        let px = pad + (col as f32) * (pw + pad);
        let py = top_y + (row as f32) * (ph + pad);
        fill_rect(&mut pm, px, py, pw, ph, PANEL_BG);
        stroke_rect(&mut pm, px, py, pw, ph, BORDER);

        let (Some(first), Some(last)) = (recs.first(), recs.last()) else { continue };
        let w1 = wasserstein1_norm(first, last);
        let drms_pct = 100.0 * (last.rms - first.rms) / first.rms.max(1e-9);
        let badge_txt = format!("W1={w1:.3} Δrms={drms_pct:+.1}%");
        let badge_col = if w1 > 0.25 {
            [255, 188, 66, 255]
        } else if w1 > 0.08 {
            [76, 201, 240, 255]
        } else {
            [170, 182, 204, 255]
        };
        let rx = draw_badge(&mut pm, &mut fc, px + pw - 6.0, py + 5.0, &badge_txt, badge_col);
        let disp_name = fit_name(&mut fc, name, 11.5, (rx - (px + 12.0)).max(60.0));
        fc.draw(&mut pm, &disp_name, px + 8.0, py + 6.0, 11.5, TEXT_MAIN);

        let plot_x = px + 54.0;
        let plot_y = py + 24.0;
        let plot_w = (pw - 64.0).max(20.0);
        let plot_h = (ph - 44.0).max(20.0);
        stroke_rect(&mut pm, plot_x, plot_y, plot_w, plot_h, [40, 46, 62, 255]);

        let (v_lo, v_hi, lt) = layer_global_bounds(recs);
        let use_sym = opts.symlog;
        let (t_lo, t_hi) = if use_sym { (symlog(v_lo, lt), symlog(v_hi, lt)) } else { (v_lo, v_hi) };
        let map_y = |v: f64| -> f32 {
            let tv = if use_sym { symlog(v, lt) } else { v };
            let frac = ((tv - t_lo) / (t_hi - t_lo).max(1e-15)).clamp(0.0, 1.0);
            plot_y + plot_h - (frac as f32) * plot_h
        };
        let s_min = first.step as f64;
        let s_max = last.step.max(first.step + 1) as f64;
        let map_x = |s: f64| -> f32 {
            let frac = ((s - s_min) / (s_max - s_min).max(1.0)).clamp(0.0, 1.0);
            plot_x + (frac as f32) * plot_w
        };

        let relu_like = is_relu_like(name, last.min, last.zero_frac, last.skew);
        let n_ybins = 64_usize;
        let mut base_col = Vec::with_capacity(n_ybins);
        for yb in 0..n_ybins {
            let t0 = t_lo + (yb as f64 / n_ybins as f64) * (t_hi - t_lo);
            let t1 = t_lo + ((yb + 1) as f64 / n_ybins as f64) * (t_hi - t_lo);
            let (a, b) = if use_sym { (inv_symlog(t0, lt), inv_symlog(t1, lt)) } else { (t0, t1) };
            base_col.push(sample_pdf(first, a, b));
        }

        let mut diffs: Vec<Vec<f64>> = Vec::with_capacity(recs.len());
        let mut max_abs_d = 1e-9_f64;
        for r in recs {
            let mut col_v = Vec::with_capacity(n_ybins);
            for (yb, &b0) in base_col.iter().enumerate() {
                let t0 = t_lo + (yb as f64 / n_ybins as f64) * (t_hi - t_lo);
                let t1 = t_lo + ((yb + 1) as f64 / n_ybins as f64) * (t_hi - t_lo);
                let (a, b) = if use_sym { (inv_symlog(t0, lt), inv_symlog(t1, lt)) } else { (t0, t1) };
                let dv = sample_pdf(r, a, b) - b0;
                if !(relu_like && yb == 0) && dv.abs() > max_abs_d {
                    max_abs_d = dv.abs();
                }
                col_v.push(dv);
            }
            diffs.push(col_v);
        }

        let cell_h = plot_h / (n_ybins as f32);
        for (i, r) in recs.iter().enumerate() {
            let cx = map_x(r.step as f64);
            let x0 = if i == 0 { plot_x } else { 0.5 * (map_x(recs[i - 1].step as f64) + cx) };
            let x1 = if i + 1 == recs.len() { plot_x + plot_w } else { 0.5 * (cx + map_x(recs[i + 1].step as f64)) };
            let cw = (x1 - x0).max(1.0);
            for (yb, &dv) in diffs[i].iter().enumerate() {
                let norm = (dv / max_abs_d).clamp(-1.0, 1.0) as f32;
                if norm.abs() < 0.02 {
                    continue;
                }
                let cy = plot_y + plot_h - ((yb + 1) as f32) * cell_h;
                fill_rect(&mut pm, x0, cy, cw + 0.5, cell_h + 0.5, diverging_lut(norm));
            }
        }

        for seam_s in detect_resume_seams(recs) {
            draw_vdashed(&mut pm, map_x(seam_s), plot_y, plot_y + plot_h, [255, 209, 102, 160], 1.0);
        }

        let ticks = generate_ticks(v_lo, v_hi, use_sym, lt, 5);
        let mut last_ty = f32::INFINITY;
        for tv in ticks {
            let gy = map_y(tv);
            if gy < plot_y + 5.0 || gy > plot_y + plot_h - 5.0 {
                continue;
            }
            if tv.abs() < 1e-12 {
                draw_hdashed(&mut pm, plot_x, plot_x + plot_w, gy, [255, 255, 255, 95], 1.0);
            } else {
                hline_fast(&mut pm, plot_x, plot_x + plot_w, gy, [255, 255, 255, 22]);
            }
            if (last_ty - gy).abs() >= 13.0 {
                let lbl = fmt_num(tv);
                let lw = fc.measure(&lbl, 9.0);
                fc.draw(&mut pm, &lbl, plot_x - lw - 4.0, gy - 4.5, 9.0, TEXT_DIM);
                last_ty = gy;
            }
        }

        // Actual step ticks
        for (ti, &sv) in [first.step, last.step].iter().enumerate() {
            let gx = map_x(sv as f64);
            let lbl = format!("{sv}");
            let lw = fc.measure(&lbl, 9.0);
            let lx = if ti == 0 { gx } else { (gx - lw).max(plot_x) };
            fc.draw(&mut pm, &lbl, lx, plot_y + plot_h + 4.0, 9.0, TEXT_DIM);
        }
    }

    save_pixmap(&pix, out_path)
}

/// Fast complementary error function approximation (Abramowitz & Stegun 7.1.26, max err 1.5e-7).
fn erfc_approx(x: f64) -> f64 {
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let r = poly * (-ax * ax).exp();
    if x >= 0.0 { r } else { 2.0 - r }
}

/// Wave-2 `--mode tail`: Log-CCDF survival `log10 P(|x|/rms > z)` vs analytical Gaussian & ReLU².
fn render_tail_ccdf_grid(
    layers: &[(String, Vec<HistRecord>)],
    opts: &HistRenderOpts,
    out_path: &Path,
) -> Result<(), String> {
    let n = layers.len();
    let cols = opts.cols.unwrap_or(match n {
        1 => 1,
        2 => 2,
        3..=6 => 3,
        _ => 4,
    });
    let rows = n.div_ceil(cols);
    let w = opts.width;
    let h = opts.height.unwrap_or_else(|| (44 + rows as u32 * 265).max(520));

    let mut pix = Pixmap::new(w, h).ok_or("failed to allocate pixmap")?;
    let mut pm = pix.as_mut();
    fill_rect(&mut pm, 0.0, 0.0, w as f32, h as f32, BG);
    let mut fc = FontCache::load();

    let title = opts
        .title
        .clone()
        .unwrap_or_else(|| format!("Log-CCDF Tail Survival log10 P(|x|/rms > z) ({n} layers · tail)"));
    draw_header_bar(
        &mut pm,
        &mut fc,
        w,
        &title,
        "Early (cyan) -> Late (magenta) | Gray=Gaussian N(0,1) | Gold=ReLU(N)^2 | Dot=max/rms",
    );

    let pad = 8.0_f32;
    let top_y = 40.0_f32;
    let pw = (w as f32 - pad * (cols as f32 + 1.0)) / (cols as f32);
    let ph = (h as f32 - top_y - pad * (rows as f32 + 1.0)) / (rows as f32);

    for (idx, (name, recs)) in layers.iter().enumerate() {
        let col = idx % cols;
        let row = idx / cols;
        let px = pad + (col as f32) * (pw + pad);
        let py = top_y + (row as f32) * (ph + pad);
        fill_rect(&mut pm, px, py, pw, ph, PANEL_BG);
        stroke_rect(&mut pm, px, py, pw, ph, BORDER);

        let Some(last) = recs.last() else { continue };
        let cflags = last.calibrated_flags();
        let mut rx = px + pw - 6.0;
        for fl in &cflags {
            rx = draw_badge(&mut pm, &mut fc, rx, py + 5.0, fl, flag_color(fl));
        }
        let stat_txt = format!("cr={:.1}x k={}", last.crest().min(999.9), fmt_kurt(last.kurt));
        let sw = fc.measure(&stat_txt, 9.5);
        let stat_x = rx - sw - 2.0;
        let disp_name = fit_name(&mut fc, name, 11.5, (stat_x - (px + 12.0)).max(60.0));
        fc.draw(&mut pm, &disp_name, px + 8.0, py + 6.0, 11.5, TEXT_MAIN);
        if stat_x > px + 8.0 + fc.measure(&disp_name, 11.5) + 6.0 {
            fc.draw(&mut pm, &stat_txt, stat_x, py + 7.0, 9.5, TEXT_DIM);
        }

        let plot_x = px + 46.0;
        let plot_y = py + 24.0;
        let plot_w = (pw - 56.0).max(20.0);
        let plot_h = (ph - 44.0).max(20.0);
        stroke_rect(&mut pm, plot_x, plot_y, plot_w, plot_h, [40, 46, 62, 255]);

        let max_crest = recs.iter().map(HistRecord::crest).fold(6.0_f64, f64::max);
        let z_hi = nice_bounds(0.0, max_crest.clamp(6.0, 50.0)).1;
        let y_min = -5.0_f64; // log10(1e-5)
        let y_max = 0.0_f64;  // log10(1.0)
        let map_x = |z: f64| -> f32 { plot_x + ((z / z_hi).clamp(0.0, 1.0) as f32) * plot_w };
        let map_y = |lp: f64| -> f32 {
            let frac = ((lp - y_min) / (y_max - y_min)).clamp(0.0, 1.0);
            plot_y + plot_h - (frac as f32) * plot_h
        };

        // Y grid: 10^0, 10^-1, ..., 10^-5
        for dec in -5..=0 {
            let gy = map_y(dec as f64);
            hline_fast(&mut pm, plot_x, plot_x + plot_w, gy, [255, 255, 255, 22]);
            let lbl = format!("1e{dec}");
            let lw = fc.measure(&lbl, 8.5);
            fc.draw(&mut pm, &lbl, plot_x - lw - 4.0, gy - 4.0, 8.5, TEXT_DIM);
        }

        // Reference theory curves: Gaussian P(|Z|>z) = erfc(z/sqrt(2)) and ReLU(N)^2 P(Y/rms>z) = 0.5*erfc(sqrt(z*sqrt(1.5)/2))
        let mut g_pts = Vec::new();
        let mut r_pts = Vec::new();
        let rms_r2 = 1.5_f64.sqrt();
        for k in 0..=80 {
            let z = (k as f64 / 80.0) * z_hi;
            let pg = erfc_approx(z / std::f64::consts::SQRT_2);
            if pg >= 1e-5 {
                g_pts.push((map_x(z), map_y(pg.log10())));
            }
            let pr = 0.5 * erfc_approx((z * rms_r2).sqrt() / std::f64::consts::SQRT_2);
            if pr >= 1e-5 {
                r_pts.push((map_x(z), map_y(pr.log10())));
            }
        }
        draw_polyline(&mut pm, &g_pts, [145, 155, 178, 130], 1.2);
        if is_relu_like(name, last.min, last.zero_frac, last.skew) {
            draw_polyline(&mut pm, &r_pts, [255, 209, 102, 165], 1.3);
        }

        // Plot up to 5 time slices from quantile ladder (p50..p999 + max)
        let n_sl = recs.len().min(5);
        for si in 0..n_sl {
            let ri = if n_sl <= 1 { 0 } else { si * (recs.len() - 1) / (n_sl - 1) };
            let r = &recs[ri];
            let rms = r.rms.max(1e-12);
            let frac = if n_sl <= 1 { 1.0 } else { si as f32 / (n_sl - 1) as f32 };
            let c = ridge_color(frac);
            // Empirical survival curve built from stored histogram + exact quantiles
            let mut pts = Vec::new();
            let q_pairs: [(f64, f64); 6] = [
                (r.p75.abs().max(r.p25.abs()) / rms, 0.50),
                (r.p90.abs().max(r.p10.abs()) / rms, 0.20),
                (r.p95.abs().max(r.p05.abs()) / rms, 0.10),
                (r.p99.abs().max(r.p01.abs()) / rms, 0.02),
                (r.p999.abs().max(r.p001.abs()) / rms, 0.002),
                (r.crest(), 1.0 / (r.n.max(1) as f64)),
            ];
            let mut prev_z = 0.0_f64;
            for (z_raw, p_surv) in q_pairs {
                let z = z_raw.max(prev_z);
                prev_z = z;
                pts.push((map_x(z), map_y(p_surv.max(1e-5).log10())));
            }
            draw_polyline(&mut pm, &pts, [c[0], c[1], c[2], 235], if si + 1 == n_sl { 1.8 } else { 1.1 });
            if let Some(&(mx, my)) = pts.last() {
                fill_rect(&mut pm, mx - 2.5, my - 2.5, 5.0, 5.0, [c[0], c[1], c[2], 255]);
            }
        }

        // X ticks (z = |x|/rms)
        let xstep = nice_step(z_hi, 5);
        let mut xv = 0.0;
        let mut g = 0;
        while xv <= z_hi + xstep * 1e-6 && g < 12 {
            let gx = map_x(xv);
            let lbl = format!("{}σ", fmt_num(xv));
            let lw = fc.measure(&lbl, 8.5);
            fc.draw(&mut pm, &lbl, (gx - lw * 0.5).clamp(plot_x, plot_x + plot_w - lw), plot_y + plot_h + 4.0, 8.5, TEXT_DIM);
            xv += xstep;
            g += 1;
        }
    }

    save_pixmap(&pix, out_path)
}

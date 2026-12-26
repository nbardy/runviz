//! Publication-grade dark-theme histogram-over-time & cross-layer distribution renderers:
//!   - `HistMode::Histmap`   (default): 2D log-density heatmap over time + `p50`/`p10-p90`/`p01-p99`
//!     quantile contours + `min/max` outlier markers + health badges (`DEAD`/`SPIKE`/`NAN`/`COLLAPSE`).
//!   - `HistMode::Ridgeline`: Overlapping filled density slices across time (cool -> warm).
//!   - `HistMode::Layerhist`: Cross-layer snapshot matrix (all layers stacked horizontally at one step
//!     with density strip + boxplot + whiskers + right-edge health pills).

use std::collections::BTreeMap;
use std::path::Path;

use tiny_skia::{Paint, PathBuilder, Pixmap, PixmapMut, Transform};

use crate::hist::{inv_symlog, nice_bounds, nice_step, symlog, HistRecord};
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
}

impl HistMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "histmap" | "heatmap" | "heat" | "map" => Ok(Self::Histmap),
            "ridgeline" | "ridge" | "joy" | "joyplot" => Ok(Self::Ridgeline),
            "layerhist" | "layers" | "snapshot" | "matrix" => Ok(Self::Layerhist),
            other => Err(format!(
                "unknown --mode '{other}' (use histmap, ridgeline, or layerhist)"
            )),
        }
    }
}

pub struct HistRenderOpts {
    pub mode: HistMode,
    pub symlog: bool,
    pub step: Option<i64>,
    pub width: u32,
    pub height: Option<u32>,
    pub cols: Option<usize>,
    pub title: Option<String>,
}

/// Perceptual dark-theme Magma/Inferno colormap for normalized density `t in [0, 1]`.
fn inferno_lut(t: f32) -> [u8; 4] {
    let t = t.clamp(0.0, 1.0);
    // 6 smooth control stops from PANEL_BG -> deep indigo -> violet -> crimson -> amber -> cream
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

/// Cool-to-warm step color for ridgeline slices (`t in [0, 1]`).
fn ridge_color(t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    const STOPS: [[f32; 3]; 4] = [
        [76.0, 201.0, 240.0],  // cyan (early)
        [122.0, 229.0, 130.0], // mint
        [255.0, 183.0, 52.0],  // amber
        [247.0, 67.0, 133.0],  // magenta (late)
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
        "COLLAPSE" => [247, 88, 178, 255],
        "DRIFT" => [144, 224, 239, 255],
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

/// Exact probability mass integrated over `[val_lo, val_hi]` via interval overlap.
/// Invariant to per-step `[rec.lo, rec.hi]` nice-bound changes and preserves sub-bin Dirac spikes.
fn sample_hist_density(rec: &HistRecord, val_lo: f64, val_hi: f64) -> f64 {
    let nb = rec.counts.len();
    if nb == 0 || rec.hi <= rec.lo || val_hi <= val_lo {
        return 0.0;
    }
    if val_hi <= rec.lo || val_lo >= rec.hi {
        return 0.0;
    }
    let total: f64 = rec.counts.iter().map(|&c| c as f64).sum::<f64>().max(1.0);
    let use_sym = rec.scale == "symlog";
    let (r_lo, r_hi, q_lo, q_hi) = if use_sym {
        (
            symlog(rec.lo, rec.linthresh),
            symlog(rec.hi, rec.linthresh),
            symlog(val_lo.max(rec.lo), rec.linthresh),
            symlog(val_hi.min(rec.hi), rec.linthresh),
        )
    } else {
        (rec.lo, rec.hi, val_lo.max(rec.lo), val_hi.min(rec.hi))
    };
    if q_hi <= q_lo {
        return 0.0;
    }
    let span = (r_hi - r_lo).max(1e-15);
    let bin_w = span / (nb as f64);
    let k0 = (((q_lo - r_lo) / bin_w).floor() as isize).clamp(0, (nb - 1) as isize) as usize;
    let k1 = (((q_hi - r_lo) / bin_w).ceil() as isize).clamp(0, nb as isize) as usize;
    let mut mass = 0.0_f64;
    for k in k0..k1 {
        let c = rec.counts[k];
        if c == 0 {
            continue;
        }
        let b0 = r_lo + (k as f64) * bin_w;
        let b1 = b0 + bin_w;
        let ov = (q_hi.min(b1) - q_lo.max(b0)).max(0.0);
        if ov > 0.0 {
            mass += (c as f64 / total) * (ov / bin_w);
        }
    }
    mass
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
    let sw = fc.measure(subtitle, 11.0);
    fc.draw(pix, subtitle, (w as f32 - sw - 12.0).max(12.0), 11.0, 11.0, TEXT_DIM);
}

fn draw_badge(
    pix: &mut PixmapMut<'_>,
    fc: &mut FontCache,
    x_right: f32,
    y: f32,
    text: &str,
    fg: [u8; 4],
) -> f32 {
    let tw = fc.measure(text, 10.0);
    let bw = tw + 8.0;
    let x = x_right - bw;
    fill_rect(pix, x, y, bw, 14.0, [fg[0] / 5, fg[1] / 5, fg[2] / 5, 235]);
    stroke_rect(pix, x, y, bw, 14.0, [fg[0], fg[1], fg[2], 180]);
    fc.draw(pix, text, x + 4.0, y + 2.0, 10.0, fg);
    x - 4.0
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

pub fn render_histograms(
    by_layer: &BTreeMap<String, Vec<HistRecord>>,
    opts: &HistRenderOpts,
    out_path: &Path,
) -> Result<(), String> {
    if by_layer.is_empty() {
        return Err("no layers matched for histogram rendering".into());
    }
    match opts.mode {
        HistMode::Histmap => render_histmap_grid(by_layer, opts, out_path),
        HistMode::Ridgeline => render_ridgeline_grid(by_layer, opts, out_path),
        HistMode::Layerhist => render_layerhist_matrix(by_layer, opts, out_path),
    }
}

fn render_histmap_grid(
    by_layer: &BTreeMap<String, Vec<HistRecord>>,
    opts: &HistRenderOpts,
    out_path: &Path,
) -> Result<(), String> {
    let layers: Vec<(&String, &Vec<HistRecord>)> = by_layer.iter().collect();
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
        .unwrap_or_else(|| format!("Layer Distribution Evolution ({n} layers · histmap)"));
    let legend = "Density: Inferno(log1p)  |  White=p50  Cyan=p10/90  Amber=p01/99  Red=min/max";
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

        // Panel header: layer name (left-elided if needed) + compact live stats + anomaly pills
        let Some(last) = recs.last() else { continue };
        let mut rx = px + pw - 6.0;
        for fl in &last.flags {
            rx = draw_badge(&mut pm, &mut fc, rx, py + 5.0, fl, flag_color(fl));
        }
        let stat_txt = format!(
            "rms={} z={:.0}% k={:.1}",
            fmt_num(last.rms),
            last.zero_frac * 100.0,
            last.kurt.clamp(-99.9, 999.9)
        );
        let sw = fc.measure(&stat_txt, 9.5);
        let stat_x = rx - sw - 2.0;
        let max_name_w = (stat_x - (px + 14.0)).max(60.0);
        let disp_name = fit_name(&mut fc, name, 11.5, max_name_w);
        fc.draw(&mut pm, &disp_name, px + 8.0, py + 6.0, 11.5, TEXT_MAIN);
        if stat_x > px + 8.0 + fc.measure(&disp_name, 11.5) + 6.0 {
            fc.draw(&mut pm, &stat_txt, stat_x, py + 7.0, 9.5, TEXT_DIM);
        }

        let plot_x = px + 52.0;
        let plot_y = py + 24.0;
        let plot_w = (pw - 62.0).max(20.0);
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

        // 1. Render 2D log-density heatmap columns (one vertical strip per recorded step)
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
                let d = sample_hist_density(r, a, b);
                if d > max_d {
                    max_d = d;
                }
                dcol.push(d);
            }
            col_dens.push(dcol);
        }
        let log_denom = (1.0 + max_d * 60.0).ln().max(1e-9);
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
                let norm = ((1.0 + d * 60.0).ln() / log_denom) as f32;
                let cy = plot_y + plot_h - ((yb + 1) as f32) * cell_h;
                fill_rect(&mut pm, x0, cy, cw + 0.5, cell_h + 0.5, inferno_lut(norm));
            }
        }

        // 2. Subtle Y grid + nice ticks + y=0 reference line
        let ystep = nice_step(v_hi - v_lo, 4);
        let first_tick = (v_lo / ystep).ceil() * ystep;
        let mut tv = first_tick;
        let mut guard = 0;
        while tv <= v_hi + ystep * 1e-6 && guard < 12 {
            let gy = map_y(tv);
            if gy >= plot_y + 4.0 && gy <= plot_y + plot_h - 4.0 {
                let is_zero = tv.abs() < ystep * 1e-4;
                if is_zero {
                    draw_hdashed(&mut pm, plot_x, plot_x + plot_w, gy, [255, 255, 255, 90], 1.0);
                } else {
                    hline_fast(&mut pm, plot_x, plot_x + plot_w, gy, [255, 255, 255, 22]);
                }
                let lbl = fmt_num(if is_zero { 0.0 } else { tv });
                let lw = fc.measure(&lbl, 9.5);
                fc.draw(&mut pm, &lbl, plot_x - lw - 4.0, gy - 5.0, 9.5, TEXT_DIM);
            }
            tv += ystep;
            guard += 1;
        }

        // 3. Quantile contour trajectories: p01/p99 (amber), p10/p90 (cyan), p50 (crisp white)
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

            // Outlier scatter dots for min/max whenever outside [p01, p99]
            if r.max > r.p99 {
                let oy = map_y(r.max).clamp(plot_y + 1.5, plot_y + plot_h - 1.5);
                fill_rect(&mut pm, x - 1.5, oy - 1.5, 3.0, 3.0, [255, 78, 102, 225]);
            }
            if r.min < r.p01 {
                let oy = map_y(r.min).clamp(plot_y + 1.5, plot_y + plot_h - 1.5);
                fill_rect(&mut pm, x - 1.5, oy - 1.5, 3.0, 3.0, [255, 78, 102, 225]);
            }
        }
        draw_polyline(&mut pm, &p01_pts, [255, 196, 77, 175], 1.1);
        draw_polyline(&mut pm, &p99_pts, [255, 196, 77, 175], 1.1);
        draw_polyline(&mut pm, &p10_pts, [76, 201, 240, 210], 1.3);
        draw_polyline(&mut pm, &p90_pts, [76, 201, 240, 210], 1.3);
        draw_polyline(&mut pm, &p50_pts, [250, 252, 255, 245], 1.8);

        // 4. X-axis step labels (start, mid, end)
        let x_ticks = [
            (s_min, plot_x),
            (0.5 * (s_min + s_max), plot_x + plot_w * 0.5),
            (s_max, plot_x + plot_w),
        ];
        for (ti, &(sv, gx)) in x_ticks.iter().enumerate() {
            let lbl = format!("{}", sv.round() as i64);
            let lw = fc.measure(&lbl, 9.5);
            let lx = match ti {
                0 => gx,
                2 => (gx - lw).max(plot_x),
                _ => gx - lw * 0.5,
            };
            fc.draw(&mut pm, &lbl, lx, plot_y + plot_h + 4.0, 9.5, TEXT_DIM);
        }
    }

    save_pixmap(&pix, out_path)
}

fn render_ridgeline_grid(
    by_layer: &BTreeMap<String, Vec<HistRecord>>,
    opts: &HistRenderOpts,
    out_path: &Path,
) -> Result<(), String> {
    let layers: Vec<(&String, &Vec<HistRecord>)> = by_layer.iter().collect();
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

    let title = opts
        .title
        .clone()
        .unwrap_or_else(|| format!("Layer Distribution Ridgelines ({n} layers)"));
    draw_header_bar(&mut pm, &mut fc, w, &title, "Early (cyan) -> Late (magenta) · shared nice bounds");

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
        let mut rx = px + pw - 6.0;
        for fl in &last.flags {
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

        // Pick up to 10 evenly spaced slices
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

        let n_xbins = 64_usize;
        for (si, &ri) in slice_idxs.iter().enumerate() {
            let r = &recs[ri];
            let base_y = plot_y + spacing * ((si as f32) + 2.1);
            let frac_t = if ns <= 1 { 1.0 } else { (si as f32) / ((ns - 1) as f32) };
            let col_rgb = ridge_color(frac_t);

            let mut dens = Vec::with_capacity(n_xbins);
            let mut local_max = 1e-9_f64;
            for xb in 0..n_xbins {
                let f0 = (xb as f64) / (n_xbins as f64);
                let f1 = ((xb + 1) as f64) / (n_xbins as f64);
                let t0 = t_lo + f0 * (t_hi - t_lo);
                let t1 = t_lo + f1 * (t_hi - t_lo);
                let (a, b) = if use_sym { (inv_symlog(t0, lt), inv_symlog(t1, lt)) } else { (t0, t1) };
                let d = sample_hist_density(r, a, b);
                if d > local_max {
                    local_max = d;
                }
                dens.push((plot_x + ((xb as f32 + 0.5) / n_xbins as f32) * plot_w, d));
            }

            let mut pb = PathBuilder::new();
            pb.move_to(plot_x, base_y);
            let mut pts = Vec::with_capacity(n_xbins);
            for &(gx, d) in &dens {
                let h_px = ((d / local_max).sqrt() as f32) * peak_h;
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

            // Step label on left
            let slbl = format!("s{}", r.step);
            let sw = fc.measure(&slbl, 9.0);
            fc.draw(&mut pm, &slbl, plot_x - sw - 4.0, base_y - 8.0, 9.0, TEXT_DIM);
        }

        // Bottom X nice value labels
        let xstep = nice_step(v_hi - v_lo, 4);
        let mut xv = (v_lo / xstep).ceil() * xstep;
        let mut g = 0;
        while xv <= v_hi + xstep * 1e-6 && g < 10 {
            let gx = map_x(xv);
            let lbl = fmt_num(if xv.abs() < xstep * 1e-4 { 0.0 } else { xv });
            let lw = fc.measure(&lbl, 9.5);
            fc.draw(&mut pm, &lbl, (gx - lw * 0.5).clamp(plot_x, plot_x + plot_w - lw), plot_y + plot_h + 4.0, 9.5, TEXT_DIM);
            xv += xstep;
            g += 1;
        }
    }

    save_pixmap(&pix, out_path)
}

fn render_layerhist_matrix(
    by_layer: &BTreeMap<String, Vec<HistRecord>>,
    opts: &HistRenderOpts,
    out_path: &Path,
) -> Result<(), String> {
    // Pick target step record for each layer (closest <= target step, or latest).
    let mut rows_data: Vec<(&String, &HistRecord)> = Vec::new();
    let mut chosen_step: i64 = 0;
    for (name, recs) in by_layer {
        let picked = if let Some(target) = opts.step {
            recs.iter()
                .min_by_key(|r| (r.step - target).abs())
                .or_else(|| recs.last())
        } else {
            recs.last()
        };
        if let Some(r) = picked {
            chosen_step = chosen_step.max(r.step);
            rows_data.push((name, r));
        }
    }
    let n = rows_data.len();
    let row_h = 30.0_f32;
    let w = opts.width;
    let h = opts.height.unwrap_or_else(|| (84 + (n as u32) * (row_h as u32)).max(360));

    let mut pix = Pixmap::new(w, h).ok_or("failed to allocate pixmap")?;
    let mut pm = pix.as_mut();
    fill_rect(&mut pm, 0.0, 0.0, w as f32, h as f32, BG);
    let mut fc = FontCache::load();

    let title = opts
        .title
        .clone()
        .unwrap_or_else(|| format!("Cross-Layer Distribution Snapshot ({n} layers @ step {chosen_step})"));
    draw_header_bar(
        &mut pm,
        &mut fc,
        w,
        &title,
        "Strip=Density  Box=p10..p90  White=p50  Whiskers=p01..p99  Red=min/max",
    );

    let left_x = 225.0_f32;
    let right_x = (w as f32) - 340.0;
    let plot_w = (right_x - left_x).max(160.0);
    let top_y = 44.0_f32;
    let bot_y = top_y + (n as f32) * row_h;

    // Global shared value bounds across all layers so scales are directly comparable!
    let mut g_lo = f64::INFINITY;
    let mut g_hi = f64::NEG_INFINITY;
    let mut lt_sum = 0.0;
    for &(_, r) in &rows_data {
        g_lo = g_lo.min(r.lo);
        g_hi = g_hi.max(r.hi);
        lt_sum += r.linthresh.max(1e-4);
    }
    let (v_lo, v_hi) = nice_bounds(g_lo, g_hi);
    let lt = (lt_sum / (n.max(1) as f64)).max(1e-4);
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

    fill_rect(&mut pm, left_x, top_y, plot_w, bot_y - top_y, PANEL_BG);
    stroke_rect(&mut pm, left_x, top_y, plot_w, bot_y - top_y, BORDER);

    // Vertical grid & nice value axis
    let xstep = nice_step(v_hi - v_lo, 8);
    let mut xv = (v_lo / xstep).ceil() * xstep;
    let mut g = 0;
    while xv <= v_hi + xstep * 1e-6 && g < 16 {
        let gx = map_x(xv);
        let is_zero = xv.abs() < xstep * 1e-4;
        vline_fast(
            &mut pm,
            gx,
            top_y,
            bot_y,
            if is_zero { [255, 255, 255, 95] } else { GRID },
        );
        let lbl = fmt_num(if is_zero { 0.0 } else { xv });
        let lw = fc.measure(&lbl, 10.0);
        fc.draw(&mut pm, &lbl, gx - lw * 0.5, bot_y + 6.0, 10.0, TEXT_DIM);
        xv += xstep;
        g += 1;
    }

    let n_xbins = 96_usize;
    let cell_w = plot_w / (n_xbins as f32);

    for (idx, &(name, r)) in rows_data.iter().enumerate() {
        let ry = top_y + (idx as f32) * row_h;
        if idx > 0 {
            hline_fast(&mut pm, 8.0, (w as f32) - 8.0, ry, [32, 37, 50, 180]);
        }
        // Layer label on left
        let short_name = fit_name(&mut fc, name, 11.0, left_x - 20.0);
        fc.draw(&mut pm, &short_name, 12.0, ry + 9.0, 11.0, TEXT_MAIN);

        // Density strip
        let mut dens = Vec::with_capacity(n_xbins);
        let mut max_d = 1e-9_f64;
        for xb in 0..n_xbins {
            let f0 = (xb as f64) / (n_xbins as f64);
            let f1 = ((xb + 1) as f64) / (n_xbins as f64);
            let t0 = t_lo + f0 * (t_hi - t_lo);
            let t1 = t_lo + f1 * (t_hi - t_lo);
            let (a, b) = if use_sym { (inv_symlog(t0, lt), inv_symlog(t1, lt)) } else { (t0, t1) };
            let d = sample_hist_density(r, a, b);
            if d > max_d {
                max_d = d;
            }
            dens.push(d);
        }
        let log_den = (1.0 + max_d * 60.0).ln().max(1e-9);
        for (xb, &d) in dens.iter().enumerate() {
            if d <= 0.0 {
                continue;
            }
            let norm = ((1.0 + d * 60.0).ln() / log_den) as f32;
            fill_rect(
                &mut pm,
                left_x + (xb as f32) * cell_w,
                ry + 4.0,
                cell_w + 0.5,
                row_h - 8.0,
                inferno_lut(norm),
            );
        }

        // Whiskers p01..p99, box p10..p90, median p50, and red min/max dots
        let cy = ry + row_h * 0.5;
        let x01 = map_x(r.p01);
        let x99 = map_x(r.p99);
        let x10 = map_x(r.p10);
        let x90 = map_x(r.p90);
        let x50 = map_x(r.p50);
        hline_fast(&mut pm, x01, x99, cy, [255, 209, 102, 220]);
        stroke_rect(&mut pm, x10, cy - 5.0, (x90 - x10).max(2.0), 10.0, [76, 201, 240, 235]);
        fill_rect(&mut pm, x50 - 1.0, cy - 7.0, 2.5, 14.0, [255, 255, 255, 255]);
        if r.min < r.p01 {
            let xm = map_x(r.min);
            fill_rect(&mut pm, xm - 2.0, cy - 2.0, 4.0, 4.0, [255, 78, 102, 240]);
        }
        if r.max > r.p99 {
            let xm = map_x(r.max);
            fill_rect(&mut pm, xm - 2.0, cy - 2.0, 4.0, 4.0, [255, 78, 102, 240]);
        }

        // Right-edge compact stats + health flags
        let stats = format!(
            "rms={:<6} z={:>3.0}% k={:>4.1}",
            fmt_num(r.rms),
            r.zero_frac * 100.0,
            r.kurt.clamp(-99.9, 999.9)
        );
        fc.draw(&mut pm, &stats, right_x + 8.0, ry + 9.0, 10.0, TEXT_DIM);
        let mut bx = (w as f32) - 8.0;
        for fl in &r.flags {
            bx = draw_badge(&mut pm, &mut fc, bx, ry + 8.0, fl, flag_color(fl));
        }
    }

    save_pixmap(&pix, out_path)
}

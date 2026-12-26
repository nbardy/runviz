//! Eigenvalue & singular-value spectrum engine (`runviz spec`):
//! Loads `spectra.jsonl`, computes stable rank / effective rank / power-law tail exponent /
//! spectral health flags, prints `--summary`, and renders:
//!   - `SpecMode::Scree`   (default): Log-log scree curves early (cyan) -> late (magenta) + `k^-1` guide
//!   - `SpecMode::Specmap`: 2D Inferno spectrum heatmap over time (X=step, Y=log rank k) + `eff_rank` line

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use tiny_skia::{Pixmap, PixmapMut};

use crate::hist::{matches_glob, nice_step};
use crate::render::{
    draw_hdashed, draw_polyline, fill_rect, hline_fast, save_pixmap, stroke_rect, FontCache, BG,
    BORDER, PANEL_BG, TEXT_DIM, TEXT_MAIN,
};
use crate::summary::fmt_num;

#[derive(Clone, Debug)]
pub struct SpecRecord {
    pub step: i64,
    #[allow(dead_code)]
    pub wall_s: f64,
    pub name: String,
    pub kind: String,
    pub s: Vec<f64>,
    pub stable_rank: f64,
    pub eff_rank: f64,
    pub top1_var: f64,
    pub alpha: f64,
    pub cond: f64,
    pub flags: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecMode {
    Scree,
    Specmap,
}

impl SpecMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "scree" | "loglog" | "curves" => Ok(Self::Scree),
            "specmap" | "heatmap" | "map" => Ok(Self::Specmap),
            other => Err(format!("unknown spec --mode '{other}' (use scree or specmap)")),
        }
    }
}

pub struct SpecRenderOpts {
    pub mode: SpecMode,
    pub width: u32,
    pub height: Option<u32>,
    pub cols: Option<usize>,
    pub title: Option<String>,
}

/// Compute derived spectral metrics & health flags from descending singular values / sqrt-eigenvalues.
pub fn spectral_stats(s_desc: &[f64]) -> (f64, f64, f64, f64, f64, Vec<String>) {
    let pos: Vec<f64> = s_desc.iter().copied().filter(|v| v.is_finite() && *v > 0.0).collect();
    if pos.is_empty() {
        return (0.0, 0.0, 1.0, 0.0, 0.0, vec!["RANK_COLLAPSE".into()]);
    }
    let eigs: Vec<f64> = pos.iter().map(|v| v * v).collect();
    let e_sum: f64 = eigs.iter().sum::<f64>().max(1e-30);
    let s1 = pos[0];
    let stable_rank = e_sum / (s1 * s1).max(1e-30);
    let top1_var = (s1 * s1) / e_sum;
    let mut ent = 0.0_f64;
    for &e in &eigs {
        let p = e / e_sum;
        if p > 1e-15 {
            ent -= p * p.ln();
        }
    }
    let eff_rank = ent.exp();
    let s_mid = pos[pos.len() / 2].max(1e-12);
    let cond_med = s1 / s_mid;
    let s_last = pos[pos.len() - 1].max(1e-12);
    let cond = s1 / s_last;

    // Power-law tail exponent beta on eigenvalues lambda_k ~ k^(-beta) over k in [2..min(64, n/2)]
    let k_end = pos.len().min(64);
    let alpha = if k_end >= 4 {
        let mut sx = 0.0;
        let mut sy = 0.0;
        let mut sxx = 0.0;
        let mut sxy = 0.0;
        let mut cnt = 0.0;
        for (idx, &e) in eigs.iter().enumerate().take(k_end).skip(1) {
            if e <= 1e-24 {
                continue;
            }
            let x = ((idx + 1) as f64).ln();
            let y = e.ln();
            sx += x;
            sy += y;
            sxx += x * x;
            sxy += x * y;
            cnt += 1.0;
        }
        let denom = cnt * sxx - sx * sx;
        if cnt >= 3.0 && denom.abs() > 1e-12 {
            -((cnt * sxy - sx * sy) / denom)
        } else {
            0.0
        }
    } else {
        0.0
    };

    let mut flags = Vec::new();
    if eff_rank < 8.0 || top1_var > 0.60 {
        flags.push("RANK_COLLAPSE".into());
    }
    if pos.len() >= 2 && s1 / pos[1].max(1e-12) > 5.0 {
        flags.push("SPIKE_EIG".into());
    }
    if cond_med > 20.0 {
        flags.push("ILL_COND".into());
    }
    (stable_rank, eff_rank, top1_var, alpha, cond, flags)
}

impl SpecRecord {
    pub fn from_json(v: &Value) -> Option<Self> {
        let obj = v.as_object()?;
        let name = obj.get("name")?.as_str()?.to_string();
        let step = obj.get("step")?.as_i64()?;
        let s_arr = obj.get("s")?.as_array()?;
        let mut s: Vec<f64> = s_arr.iter().filter_map(Value::as_f64).filter(|x| x.is_finite() && *x >= 0.0).collect();
        if s.is_empty() {
            return None;
        }
        s.sort_by(|a, b| b.total_cmp(a));
        let (sr, er, t1, al, cd, fl) = spectral_stats(&s);
        let get_f = |k: &str, d: f64| obj.get(k).and_then(Value::as_f64).unwrap_or(d);
        Some(Self {
            step,
            wall_s: get_f("wall_s", 0.0),
            name,
            kind: obj.get("kind").and_then(Value::as_str).unwrap_or("svd").to_string(),
            s,
            stable_rank: get_f("stable_rank", sr),
            eff_rank: get_f("eff_rank", er),
            top1_var: get_f("top1_var", t1),
            alpha: get_f("alpha", al),
            cond: get_f("cond", cd),
            flags: fl,
        })
    }
}

pub fn resolve_spec_path(input: &Path) -> Result<PathBuf, String> {
    if input.is_dir() {
        let p = input.join("spectra.jsonl");
        if p.is_file() {
            return Ok(p);
        }
        return Err(format!("no spectra.jsonl found in {}", input.display()));
    }
    if input.is_file() {
        Ok(input.to_path_buf())
    } else {
        Err(format!("spectrum path not found: {}", input.display()))
    }
}

pub fn load_spectra(path: &Path) -> Result<BTreeMap<String, Vec<SpecRecord>>, String> {
    let p = resolve_spec_path(path)?;
    let f = File::open(&p).map_err(|e| format!("open {}: {e}", p.display()))?;
    let mut by_layer: BTreeMap<String, Vec<SpecRecord>> = BTreeMap::new();
    for line in BufReader::new(f).lines() {
        let ln = line.map_err(|e| format!("read {}: {e}", p.display()))?;
        let t = ln.trim();
        if t.is_empty() {
            continue;
        }
        if let Ok(v) = serde_json::from_str::<Value>(t) {
            if let Some(rec) = SpecRecord::from_json(&v) {
                by_layer.entry(rec.name.clone()).or_default().push(rec);
            }
        }
    }
    for recs in by_layer.values_mut() {
        let mut latest: BTreeMap<i64, SpecRecord> = BTreeMap::new();
        for r in recs.drain(..) {
            latest.insert(r.step, r);
        }
        *recs = latest.into_values().collect();
    }
    if by_layer.is_empty() {
        return Err(format!("no valid spectrum records in {}", p.display()));
    }
    Ok(by_layer)
}

pub fn filter_spec_layers(
    by_layer: &BTreeMap<String, Vec<SpecRecord>>,
    patterns: &[String],
) -> Vec<(String, Vec<SpecRecord>)> {
    by_layer
        .iter()
        .filter(|(name, _)| {
            patterns.is_empty()
                || patterns.iter().any(|pat| {
                    if pat.contains('*') || pat.contains('?') {
                        matches_glob(pat, name)
                    } else {
                        name.contains(pat.as_str())
                    }
                })
        })
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

pub fn print_spec_summary(layers: &[(String, Vec<SpecRecord>)], as_json: bool) -> Result<(), String> {
    if as_json {
        let mut arr = Vec::new();
        for (name, recs) in layers {
            let (Some(first), Some(last)) = (recs.first(), recs.last()) else { continue };
            arr.push(json!({
                "layer": name,
                "kind": last.kind,
                "steps": recs.len(),
                "srank_first": (first.stable_rank * 100.0).round() / 100.0,
                "srank_last": (last.stable_rank * 100.0).round() / 100.0,
                "erank_first": (first.eff_rank * 100.0).round() / 100.0,
                "erank_last": (last.eff_rank * 100.0).round() / 100.0,
                "top1_var_last": (last.top1_var * 10000.0).round() / 10000.0,
                "alpha_last": (last.alpha * 100.0).round() / 100.0,
                "cond_last": (last.cond * 100.0).round() / 100.0,
                "flags": last.flags,
            }));
        }
        println!("{}", serde_json::to_string_pretty(&arr).unwrap_or_default());
        return Ok(());
    }
    println!(
        "{:<26} {:>4} {:>16} {:>16} {:>7} {:>6} {:>8} FLAGS",
        "LAYER", "PTS", "SRANK (0 -> N)", "ERANK (0 -> N)", "TOP1%", "ALPHA", "COND"
    );
    println!("{}", "-".repeat(102));
    for (name, recs) in layers {
        let (Some(first), Some(last)) = (recs.first(), recs.last()) else { continue };
        let sr = format!("{:.1}->{:.1}", first.stable_rank, last.stable_rank);
        let er = format!("{:.1}->{:.1}", first.eff_rank, last.eff_rank);
        let fl = if last.flags.is_empty() { "OK".into() } else { last.flags.join(",") };
        println!(
            "{:<26} {:>4} {:>16} {:>16} {:>6.1}% {:>6.2} {:>8} {}",
            name,
            recs.len(),
            sr,
            er,
            last.top1_var * 100.0,
            last.alpha,
            fmt_num(last.cond),
            fl
        );
    }
    Ok(())
}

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

fn step_color(t: f32) -> [u8; 3] {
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

fn spec_flag_col(f: &str) -> [u8; 4] {
    match f {
        "RANK_COLLAPSE" => [247, 88, 178, 255],
        "SPIKE_EIG" => [255, 209, 102, 255],
        "ILL_COND" => [255, 118, 117, 255],
        _ => [180, 190, 210, 255],
    }
}

fn draw_badge(pm: &mut PixmapMut<'_>, fc: &mut FontCache, xr: f32, y: f32, txt: &str, fg: [u8; 4]) -> f32 {
    let bw = fc.measure(txt, 9.5) + 8.0;
    let x = xr - bw;
    fill_rect(pm, x, y, bw, 14.0, [fg[0] / 5, fg[1] / 5, fg[2] / 5, 235]);
    stroke_rect(pm, x, y, bw, 14.0, [fg[0], fg[1], fg[2], 180]);
    fc.draw(pm, txt, x + 4.0, y + 2.5, 9.5, fg);
    x - 4.0
}

pub fn render_spectra(
    layers: &[(String, Vec<SpecRecord>)],
    opts: &SpecRenderOpts,
    out_path: &Path,
) -> Result<(), String> {
    if layers.is_empty() {
        return Err("no spectrum layers matched".into());
    }
    let n = layers.len();
    let cols = opts.cols.unwrap_or(match n {
        1 => 1,
        2..=4 => 2,
        5..=6 => 3,
        _ => 4,
    });
    let rows = n.div_ceil(cols);
    let w = opts.width;
    let h = opts.height.unwrap_or_else(|| (44 + rows as u32 * 265).max(520));

    let mut pix = Pixmap::new(w, h).ok_or("failed to allocate pixmap")?;
    let mut pm = pix.as_mut();
    fill_rect(&mut pm, 0.0, 0.0, w as f32, h as f32, BG);
    let mut fc = FontCache::load();

    let (title, sub) = match opts.mode {
        SpecMode::Scree => (
            opts.title.clone().unwrap_or_else(|| format!("Singular / Eigenvalue Scree ({n} layers)")),
            "Early (cyan) -> Late (magenta) | Dashed gray = k^-1 power-law guide | Y = log10(λ_k / λ_1)",
        ),
        SpecMode::Specmap => (
            opts.title.clone().unwrap_or_else(|| format!("Spectrum Evolution Heatmap ({n} layers · specmap)")),
            "Inferno = log10(λ_k / λ_1) vs log-rank k | White = effective rank | Cyan = stable rank",
        ),
    };
    fill_rect(&mut pm, 0.0, 0.0, w as f32, 34.0, [18, 21, 29, 255]);
    hline_fast(&mut pm, 0.0, w as f32, 33.0, BORDER);
    fc.draw(&mut pm, &title, 12.0, 9.0, 14.0, TEXT_MAIN);
    let sw = fc.measure(sub, 10.5);
    fc.draw(&mut pm, sub, (w as f32 - sw - 12.0).max(12.0), 11.0, 10.5, TEXT_DIM);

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
            rx = draw_badge(&mut pm, &mut fc, rx, py + 5.0, fl, spec_flag_col(fl));
        }
        let stxt = format!("er={:.1} sr={:.1} α={:.2}", last.eff_rank, last.stable_rank, last.alpha);
        let stw = fc.measure(&stxt, 9.5);
        fc.draw(&mut pm, name, px + 8.0, py + 6.0, 11.0, TEXT_MAIN);
        if rx - stw > px + fc.measure(name, 11.0) + 14.0 {
            fc.draw(&mut pm, &stxt, rx - stw - 2.0, py + 7.0, 9.5, TEXT_DIM);
        }

        let plot_x = px + 46.0;
        let plot_y = py + 24.0;
        let plot_w = (pw - 56.0).max(20.0);
        let plot_h = (ph - 44.0).max(20.0);
        stroke_rect(&mut pm, plot_x, plot_y, plot_w, plot_h, [40, 46, 62, 255]);

        let max_k = recs.iter().map(|r| r.s.len()).max().unwrap_or(2).max(2);
        let log_kmax = (max_k as f64).log10().max(0.3);

        match opts.mode {
            SpecMode::Scree => {
                let y_lo = -4.0_f64;
                let y_hi = 0.1_f64;
                let map_x = |k: f64| -> f32 {
                    plot_x + ((k.max(1.0).log10() / log_kmax).clamp(0.0, 1.0) as f32) * plot_w
                };
                let map_y = |ly: f64| -> f32 {
                    let frac = ((ly - y_lo) / (y_hi - y_lo)).clamp(0.0, 1.0);
                    plot_y + plot_h - (frac as f32) * plot_h
                };

                for dec in -4..=0 {
                    let gy = map_y(dec as f64);
                    hline_fast(&mut pm, plot_x, plot_x + plot_w, gy, [255, 255, 255, 22]);
                    let lbl = format!("1e{dec}");
                    let lw = fc.measure(&lbl, 8.5);
                    fc.draw(&mut pm, &lbl, plot_x - lw - 4.0, gy - 4.0, 8.5, TEXT_DIM);
                }

                // Reference k^-1 line (Stringer healthy power-law)
                let ref_pts = vec![(map_x(1.0), map_y(0.0)), (map_x(max_k as f64), map_y(-(max_k as f64).log10()))];
                draw_polyline(&mut pm, &ref_pts, [160, 170, 195, 110], 1.1);

                let n_sl = recs.len().min(6);
                for si in 0..n_sl {
                    let ri = if n_sl <= 1 { 0 } else { si * (recs.len() - 1) / (n_sl - 1) };
                    let r = &recs[ri];
                    let e1 = (r.s[0] * r.s[0]).max(1e-30);
                    let c = step_color(if n_sl <= 1 { 1.0 } else { si as f32 / (n_sl - 1) as f32 });
                    let pts: Vec<(f32, f32)> = r
                        .s
                        .iter()
                        .enumerate()
                        .map(|(k, &sv)| {
                            let ly = ((sv * sv) / e1).max(1e-4).log10();
                            (map_x((k + 1) as f64), map_y(ly))
                        })
                        .collect();
                    draw_polyline(&mut pm, &pts, [c[0], c[1], c[2], 235], if si + 1 == n_sl { 1.8 } else { 1.1 });
                }

                for k_lbl in [1usize, 4, 16, 64, max_k] {
                    if k_lbl > max_k {
                        continue;
                    }
                    let gx = map_x(k_lbl as f64);
                    let lbl = format!("k={k_lbl}");
                    let lw = fc.measure(&lbl, 8.5);
                    fc.draw(&mut pm, &lbl, (gx - lw * 0.5).clamp(plot_x, plot_x + plot_w - lw), plot_y + plot_h + 4.0, 8.5, TEXT_DIM);
                }
            }
            SpecMode::Specmap => {
                let s_min = recs.first().map(|r| r.step).unwrap_or(0) as f64;
                let s_max = last.step.max(recs[0].step + 1) as f64;
                let map_x = |s: f64| -> f32 {
                    plot_x + (((s - s_min) / (s_max - s_min).max(1.0)).clamp(0.0, 1.0) as f32) * plot_w
                };
                let map_y_rank = |rk: f64| -> f32 {
                    let frac = (rk.max(1.0).log10() / log_kmax).clamp(0.0, 1.0);
                    plot_y + plot_h - (frac as f32) * plot_h
                };

                let n_yb = 48_usize;
                let cell_h = plot_h / (n_yb as f32);
                for (i, r) in recs.iter().enumerate() {
                    let cx = map_x(r.step as f64);
                    let x0 = if i == 0 { plot_x } else { 0.5 * (map_x(recs[i - 1].step as f64) + cx) };
                    let x1 = if i + 1 == recs.len() { plot_x + plot_w } else { 0.5 * (cx + map_x(recs[i + 1].step as f64)) };
                    let cw = (x1 - x0).max(1.0);
                    let e1 = (r.s[0] * r.s[0]).max(1e-30);
                    for yb in 0..n_yb {
                        let rk = 10_f64.powf(((yb as f64 + 0.5) / n_yb as f64) * log_kmax);
                        let ki = ((rk.round() as usize).saturating_sub(1)).min(r.s.len() - 1);
                        let ly = ((r.s[ki] * r.s[ki]) / e1).max(1e-4).log10();
                        let norm = ((ly + 4.0) / 4.0).clamp(0.0, 1.0) as f32;
                        let cy = plot_y + plot_h - ((yb + 1) as f32) * cell_h;
                        fill_rect(&mut pm, x0, cy, cw + 0.5, cell_h + 0.5, inferno_lut(norm));
                    }
                }

                let er_pts: Vec<(f32, f32)> = recs.iter().map(|r| (map_x(r.step as f64), map_y_rank(r.eff_rank))).collect();
                let sr_pts: Vec<(f32, f32)> = recs.iter().map(|r| (map_x(r.step as f64), map_y_rank(r.stable_rank))).collect();
                draw_polyline(&mut pm, &sr_pts, [76, 201, 240, 220], 1.4);
                draw_polyline(&mut pm, &er_pts, [255, 255, 255, 245], 1.8);

                for rk_t in [1usize, 4, 16, 64, max_k] {
                    if rk_t > max_k {
                        continue;
                    }
                    let gy = map_y_rank(rk_t as f64);
                    draw_hdashed(&mut pm, plot_x, plot_x + plot_w, gy, [255, 255, 255, 35], 1.0);
                    let lbl = format!("{rk_t}");
                    let lw = fc.measure(&lbl, 8.5);
                    fc.draw(&mut pm, &lbl, plot_x - lw - 4.0, gy - 4.0, 8.5, TEXT_DIM);
                }

                let xstep = nice_step(s_max - s_min, 3);
                let _ = xstep;
                for (ti, &sv) in [recs[0].step, last.step].iter().enumerate() {
                    let gx = map_x(sv as f64);
                    let lbl = format!("{sv}");
                    let lw = fc.measure(&lbl, 8.5);
                    let lx = if ti == 0 { gx } else { (gx - lw).max(plot_x) };
                    fc.draw(&mut pm, &lbl, lx, plot_y + plot_h + 4.0, 8.5, TEXT_DIM);
                }
            }
        }
    }

    save_pixmap(&pix, out_path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spectral_stats_recovers_identity_and_rank1_collapse() {
        let eye = vec![1.0_f64; 32];
        let (sr, er, t1, _al, cd, fl) = spectral_stats(&eye);
        assert!((sr - 32.0).abs() < 1e-6);
        assert!((er - 32.0).abs() < 1e-6);
        assert!((t1 - 1.0 / 32.0).abs() < 1e-6);
        assert!((cd - 1.0).abs() < 1e-6);
        assert!(fl.is_empty());

        let mut col = vec![1e-4_f64; 32];
        col[0] = 10.0;
        let (sr2, er2, t1_2, _, _, fl2) = spectral_stats(&col);
        assert!(sr2 < 1.01 && er2 < 1.01 && t1_2 > 0.99);
        assert!(fl2.contains(&"RANK_COLLAPSE".to_string()));
        assert!(fl2.contains(&"SPIKE_EIG".to_string()));
    }
}

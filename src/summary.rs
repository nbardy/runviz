//! Compact numeric telemetry digest + automated anomaly flags (<300 tokens stdout).

use crate::data::Table;
use crate::expr::{eval_expr, parse_expr};

pub fn run_summary(
    table: &Table,
    x_expr: &str,
    metrics: &[String],
    json_out: bool,
) -> Result<(), String> {
    let x_vec = eval_expr(&parse_expr(x_expr)?, table)?;
    let chosen: Vec<String> = if metrics.is_empty() {
        table.auto_metrics(x_expr, 12)
    } else {
        metrics.to_vec()
    };

    let x_first = x_vec.iter().copied().find(|v| v.is_finite()).unwrap_or(0.0);
    let x_last = x_vec.iter().rev().copied().find(|v| v.is_finite()).unwrap_or(0.0);
    let seam_idx = table.seams.last().map(|(i, _)| *i);

    let mut rows = Vec::new();
    for m in &chosen {
        let Ok(ast) = parse_expr(m) else { continue };
        let Ok(vals) = eval_expr(&ast, table) else { continue };
        let valid: Vec<(usize, f64, f64)> = vals
            .iter()
            .enumerate()
            .filter_map(|(i, &y)| {
                let x = x_vec[i];
                if x.is_finite() && y.is_finite() {
                    Some((i, x, y))
                } else {
                    None
                }
            })
            .collect();
        if valid.is_empty() {
            continue;
        }
        let n = valid.len();
        let first = valid[0].2;
        let last = valid[n - 1].2;
        let min = valid.iter().map(|t| t.2).fold(f64::INFINITY, f64::min);
        let max = valid.iter().map(|t| t.2).fold(f64::NEG_INFINITY, f64::max);
        let tail_k = (n / 10).clamp(1, 20);
        let tail_mean = valid[n - tail_k..].iter().map(|t| t.2).sum::<f64>() / (tail_k as f64);

        // Linear-regression slope over post-seam segment (or second half if no seam).
        let seg_start = seam_idx.unwrap_or(table.len / 2);
        let seg: Vec<(f64, f64)> = valid
            .iter()
            .filter(|(i, _, _)| *i >= seg_start)
            .map(|(_, x, y)| (*x, *y))
            .collect();
        let all_pts: Vec<(f64, f64)> = valid.iter().map(|(_, x, y)| (*x, *y)).collect();
        let slope = ols_slope(if seg.len() >= 3 { &seg } else { &all_pts });

        let mean = valid.iter().map(|t| t.2).sum::<f64>() / (n as f64);
        let std = (valid.iter().map(|t| (t.2 - mean).powi(2)).sum::<f64>() / (n as f64)).sqrt();

        let mut flags = Vec::new();
        if vals.iter().any(|v| v.is_infinite()) {
            flags.push("INF");
        }
        if std > 1e-9 && (max - mean).abs() > 4.0 * std {
            flags.push("SPIKE");
        }
        if first.abs() > 1e-6 && (last / first).abs() > 2.5 && (last - first).abs() > 0.2 {
            flags.push("DRIFT");
        }
        if (max - min).abs() < 1e-9 {
            flags.push("CONST");
        }

        rows.push((m.clone(), n, first, min, max, last, tail_mean, slope, flags));
    }

    if json_out {
        let j_rows: Vec<serde_json::Value> = rows
            .into_iter()
            .map(|(m, n, first, min, max, last, tail, slope, flags)| {
                serde_json::json!({
                    "metric": m, "n": n,
                    "first": round4(first), "min": round4(min), "max": round4(max),
                    "last": round4(last), "tail10_mean": round4(tail),
                    "slope_per_x": slope, "flags": flags,
                })
            })
            .collect();
        let doc = serde_json::json!({
            "run": table.name,
            "rows": table.len,
            "x": x_expr,
            "x_range": [round4(x_first), round4(x_last)],
            "seams": table.seams.iter().map(|(i, s)| serde_json::json!({"idx": i, "label": s, "x": x_vec.get(*i).copied().unwrap_or(0.0)})).collect::<Vec<_>>(),
            "metrics": j_rows,
        });
        println!("{}", serde_json::to_string_pretty(&doc).unwrap());
    } else {
        println!(
            "runviz summary | {} | rows={} | {}={}..{}{}",
            table.name,
            table.len,
            x_expr,
            fmt_num(x_first),
            fmt_num(x_last),
            if table.seams.is_empty() {
                String::new()
            } else {
                format!(" | seams={}", table.seams.len())
            }
        );
        println!(
            "{:<22} {:>9} {:>9} {:>9} {:>9} {:>9} {:>10}  {}",
            "metric", "first", "min", "max", "last", "tail10%", "slope/dx", "flags"
        );
        for (m, _n, first, min, max, last, tail, slope, flags) in rows {
            println!(
                "{:<22} {:>9} {:>9} {:>9} {:>9} {:>9} {:>10}  {}",
                truncate(&m, 22),
                fmt_num(first),
                fmt_num(min),
                fmt_num(max),
                fmt_num(last),
                fmt_num(tail),
                fmt_slope(slope),
                flags.join(",")
            );
        }
    }
    Ok(())
}

fn ols_slope(pts: &[(f64, f64)]) -> f64 {
    if pts.len() < 2 {
        return 0.0;
    }
    let n = pts.len() as f64;
    let mx = pts.iter().map(|p| p.0).sum::<f64>() / n;
    let my = pts.iter().map(|p| p.1).sum::<f64>() / n;
    let mut num = 0.0;
    let mut den = 0.0;
    for &(x, y) in pts {
        let dx = x - mx;
        num += dx * (y - my);
        den += dx * dx;
    }
    if den.abs() < 1e-18 { 0.0 } else { num / den }
}

fn round4(v: f64) -> f64 {
    (v * 10000.0).round() / 10000.0
}

fn truncate(s: &str, max: usize) -> String {
    if s.len() <= max {
        s.to_string()
    } else {
        format!("{}…", &s[..max.saturating_sub(1)])
    }
}

pub fn fmt_num(v: f64) -> String {
    if !v.is_finite() {
        return "nan".into();
    }
    let a = v.abs();
    if a == 0.0 {
        "0".into()
    } else if a >= 1e5 || (a < 1e-3 && a > 0.0) {
        format!("{v:.2e}")
    } else if a >= 1000.0 {
        format!("{:.1}k", v / 1000.0)
    } else if a >= 100.0 {
        format!("{v:.1}")
    } else if a >= 10.0 {
        format!("{v:.2}")
    } else {
        format!("{v:.3}")
    }
}

fn fmt_slope(v: f64) -> String {
    if !v.is_finite() || v.abs() < 1e-12 {
        "0".into()
    } else {
        format!("{v:+.2e}")
    }
}

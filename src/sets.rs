//! Named Run Sets (`.toon`), predicate filtering, and compact multi-run leaderboards (`runviz rank`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

use crate::data::{find_log_file, Table};
use crate::render::compact_run_keys;
use crate::toon::unquote;

#[derive(Clone, Debug, Default)]
pub struct RunSetSpec {
    pub where_preds: Vec<String>,
    pub rank_by: Option<String>,
    pub top: Option<usize>,
}

#[derive(Clone, Debug, Default)]
pub struct RunSetFile {
    pub runs_dir: Option<PathBuf>,
    pub sets: BTreeMap<String, RunSetSpec>,
}

impl RunSetFile {
    pub fn load(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("failed to read run sets {}: {e}", path.display()))?;
        let mut out = Self::parse_toon(&text)?;
        if let Some(ref rd) = out.runs_dir {
            if rd.is_relative() {
                if let Some(parent) = path.parent() {
                    let rel = parent.join(rd);
                    if rel.exists() {
                        out.runs_dir = Some(rel);
                    }
                }
            }
        }
        Ok(out)
    }

    pub fn parse_toon(text: &str) -> Result<Self, String> {
        let mut out = Self::default();
        let mut in_sets = false;
        let mut cur_set: Option<String> = None;
        let mut in_where = false;

        for raw in text.lines() {
            let line = raw.trim_end();
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let indent = line.len() - line.trim_start_matches([' ', '\t']).len();
            if indent == 0 {
                in_sets = trimmed == "sets:";
                cur_set = None;
                in_where = false;
                if !in_sets {
                    if let Some((k, v)) = trimmed.split_once(':') {
                        if k.trim().eq_ignore_ascii_case("runs_dir") {
                            let val = unquote(v.trim());
                            if !val.is_empty() {
                                out.runs_dir = Some(PathBuf::from(val));
                            }
                        }
                    }
                }
                continue;
            }
            if !in_sets {
                continue;
            }
            if indent <= 2 && trimmed.ends_with(':') {
                let name = trimmed.trim_end_matches(':').trim().to_string();
                out.sets.entry(name.clone()).or_default();
                cur_set = Some(name);
                in_where = false;
                continue;
            }
            let Some(ref sname) = cur_set else { continue };
            let spec = out.sets.get_mut(sname).unwrap();
            if let Some(rest) = trimmed.strip_prefix("- ") {
                if in_where {
                    let pred = unquote(rest.trim());
                    if !pred.is_empty() {
                        spec.where_preds.push(pred);
                    }
                }
                continue;
            }
            in_where = false;
            if let Some((k, v)) = trimmed.split_once(':') {
                let key = k.trim().to_ascii_lowercase();
                let val = unquote(v.trim());
                match key.as_str() {
                    "where" => {
                        in_where = true;
                        if !val.is_empty() {
                            spec.where_preds.push(val);
                        }
                    }
                    "rank_by" | "by" if !val.is_empty() => spec.rank_by = Some(val),
                    "top" if !val.is_empty() => {
                        spec.top = Some(val.parse().map_err(|_| format!("bad top '{val}'"))?);
                    }
                    _ => {}
                }
            }
        }
        Ok(out)
    }
}

#[derive(Clone, Debug)]
pub struct RunEntry {
    pub path: PathBuf,
    pub name: String,
    pub status: String,
    pub rows: usize,
    pub disk_mb: f64,
    pub table: Table,
    pub score: f64,
    pub last_val: f64,
}

enum FieldVal {
    Num(f64),
    Str(String),
    Missing,
}

fn load_config(dir: &Path) -> Value {
    for fname in ["meta.json", "config.json"] {
        let Ok(txt) = fs::read_to_string(dir.join(fname)) else { continue };
        let Ok(v) = serde_json::from_str::<Value>(&txt) else { continue };
        if fname == "meta.json" {
            if let Some(cfg) = v.get("config").filter(|c| c.is_object()) {
                return cfg.clone();
            }
        }
        return v;
    }
    Value::Null
}

fn dir_size_bytes(dir: &Path, depth: usize) -> u64 {
    if depth == 0 {
        return 0;
    }
    let Ok(rd) = fs::read_dir(dir) else { return 0 };
    rd.flatten()
        .filter_map(|e| e.metadata().ok().map(|m| (e.path(), m)))
        .map(|(p, m)| if m.is_file() { m.len() } else if m.is_dir() { dir_size_bytes(&p, depth - 1) } else { 0 })
        .sum()
}

fn col_agg(table: &Table, agg: &str, col: &str) -> Option<f64> {
    let vals = table.cols.get(col)?;
    let mut iter = vals.iter().copied().filter(|v| v.is_finite());
    match agg {
        "max" => iter.reduce(f64::max),
        "min" => iter.reduce(f64::min),
        "first" => iter.next(),
        "last" => iter.next_back(),
        _ => None,
    }
}

fn is_meta_lhs(lhs: &str) -> bool {
    matches!(lhs, "name" | "status" | "disk_mb") || lhs.starts_with("config.")
}

fn eval_meta_field(name: &str, status: &str, disk_mb: f64, config: &Value, expr: &str) -> FieldVal {
    match expr {
        "name" => return FieldVal::Str(name.to_string()),
        "status" => return FieldVal::Str(status.to_string()),
        "disk_mb" => return FieldVal::Num(disk_mb),
        _ => {}
    }
    if let Some(rest) = expr.strip_prefix("config.") {
        let mut cur = config;
        for part in rest.split('.') {
            cur = match cur.get(part) {
                Some(v) => v,
                None => return FieldVal::Missing,
            };
        }
        return match cur {
            Value::Number(n) => n.as_f64().map_or(FieldVal::Missing, FieldVal::Num),
            Value::Bool(b) => FieldVal::Num(if *b { 1.0 } else { 0.0 }),
            Value::String(s) => FieldVal::Str(s.clone()),
            Value::Null => FieldVal::Missing,
            other => FieldVal::Str(other.to_string()),
        };
    }
    FieldVal::Missing
}

fn eval_table_field(table: &Table, expr: &str) -> FieldVal {
    if expr == "rows" {
        return FieldVal::Num(table.len as f64);
    }
    for agg in ["max", "min", "last", "first"] {
        if let Some(inner) = expr
            .strip_prefix(agg)
            .and_then(|s| s.strip_prefix('('))
            .and_then(|s| s.strip_suffix(')'))
        {
            return col_agg(table, agg, inner.trim()).map_or(FieldVal::Missing, FieldVal::Num);
        }
    }
    col_agg(table, "last", expr).map_or(FieldVal::Missing, FieldVal::Num)
}

fn split_pred(pred: &str) -> Result<(&str, &str, &str), String> {
    for op in ["!=", "<=", ">=", "==", "!~", "<", ">", "~"] {
        if let Some(idx) = pred.find(op) {
            return Ok((pred[..idx].trim(), op, pred[idx + op.len()..].trim()));
        }
    }
    Err(format!("invalid predicate '{pred}' (expected op: ==, !=, <, <=, >, >=, ~, !~)"))
}

fn compare_field(val: FieldVal, op: &str, rhs_raw: &str) -> bool {
    let rhs = unquote(rhs_raw);
    let rhs_num = match rhs.as_str() {
        "true" => Some(1.0),
        "false" => Some(0.0),
        _ => rhs.parse::<f64>().ok(),
    };
    match val {
        FieldVal::Num(v) => match op {
            "==" => rhs_num.is_some_and(|r| (v - r).abs() <= 1e-9),
            "!=" => rhs_num.is_none_or(|r| (v - r).abs() > 1e-9),
            "<" => rhs_num.is_some_and(|r| v < r),
            "<=" => rhs_num.is_some_and(|r| v <= r),
            ">" => rhs_num.is_some_and(|r| v > r),
            ">=" => rhs_num.is_some_and(|r| v >= r),
            "~" => v.to_string().contains(&rhs),
            "!~" => !v.to_string().contains(&rhs),
            _ => false,
        },
        FieldVal::Str(s) => match op {
            "==" => s == rhs,
            "!=" => s != rhs,
            "~" => s.contains(&rhs),
            "!~" => !s.contains(&rhs),
            _ => false,
        },
        FieldVal::Missing => matches!(op, "!=" | "!~"),
    }
}

pub fn select_runs(
    runs_dir: &Path,
    where_preds: &[String],
    rank_by: Option<&str>,
    top: Option<usize>,
) -> Result<(Vec<RunEntry>, String), String> {
    let rd = fs::read_dir(runs_dir)
        .map_err(|e| format!("failed to scan runs dir {}: {e}", runs_dir.display()))?;
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);
    let rank_expr = rank_by.unwrap_or("max(eval_mean_wins)").to_string();
    let score_col = rank_expr
        .find('(')
        .and_then(|a| rank_expr.rfind(')').map(|b| rank_expr[a + 1..b].trim()))
        .unwrap_or(rank_expr.trim());

    // Split predicates into cheap metadata checks (skip parsing JSONL on filtered-out runs!) vs table checks.
    let mut meta_preds = Vec::new();
    let mut table_preds = Vec::new();
    for pred in where_preds {
        let parsed = split_pred(pred)?;
        if is_meta_lhs(parsed.0) {
            meta_preds.push(parsed);
        } else {
            table_preds.push(parsed);
        }
    }

    let mut entries = Vec::new();
    for item in rd.flatten() {
        let p = item.path();
        if !p.is_dir() {
            continue;
        }
        let Some(log_file) = find_log_file(&p) else { continue };
        let mtime = fs::metadata(&log_file)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        let status = if mtime > 0.0 && (now - mtime).max(0.0) < 300.0 { "live" } else { "done" };
        let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("run").to_string();
        let config = load_config(&p);
        let need_disk = meta_preds.iter().any(|(l, _, _)| *l == "disk_mb");
        let disk_mb_opt = if need_disk { Some(dir_size_bytes(&p, 2) as f64 / (1024.0 * 1024.0)) } else { None };
        if !meta_preds.iter().all(|&(lhs, op, rhs)| {
            compare_field(eval_meta_field(&name, status, disk_mb_opt.unwrap_or(0.0), &config, lhs), op, rhs)
        }) {
            continue;
        }

        let Ok(table) = Table::load_single(&p) else { continue };
        if table.len == 0 {
            continue;
        }
        if !table_preds.iter().all(|&(lhs, op, rhs)| compare_field(eval_table_field(&table, lhs), op, rhs)) {
            continue;
        }

        let disk_mb = disk_mb_opt.unwrap_or_else(|| dir_size_bytes(&p, 2) as f64 / (1024.0 * 1024.0));
        let score = match if is_meta_lhs(rank_expr.trim()) {
            eval_meta_field(&name, status, disk_mb, &config, rank_expr.trim())
        } else {
            eval_table_field(&table, rank_expr.trim())
        } {
            FieldVal::Num(v) => v,
            _ => f64::NEG_INFINITY,
        };
        let last_val = col_agg(&table, "last", score_col).unwrap_or(f64::NAN);
        let rows = table.len;
        entries.push(RunEntry {
            path: p,
            name,
            status: status.to_string(),
            rows,
            disk_mb,
            table,
            score,
            last_val,
        });
    }

    entries.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.name.cmp(&b.name))
    });
    if let Some(k) = top {
        entries.truncate(k);
    }
    Ok((entries, rank_expr))
}

pub fn print_rank_table(entries: &[RunEntry], rank_expr: &str, as_json: bool) -> Result<(), String> {
    let raw_names: Vec<String> = entries.iter().map(|e| e.name.clone()).collect();
    let keys = compact_run_keys(&raw_names);
    if as_json {
        let arr: Vec<Value> = entries
            .iter()
            .enumerate()
            .map(|(i, e)| {
                json!({
                    "rank": i + 1,
                    "key": keys[i].0,
                    "id": keys[i].1,
                    "name": e.name,
                    "path": e.path.display().to_string(),
                    "status": e.status,
                    "score": if e.score.is_finite() { json!(e.score) } else { Value::Null },
                    "last": if e.last_val.is_finite() { json!(e.last_val) } else { Value::Null },
                    "rows": e.rows,
                    "disk_mb": (e.disk_mb * 10.0).round() / 10.0,
                })
            })
            .collect();
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({ "rank_by": rank_expr, "runs": arr }))
                .map_err(|e| e.to_string())?
        );
        return Ok(());
    }
    println!(
        "{:>2}  {:<28} {:<4} {:<4} {:>10} {:>10} {:>5} {:>7}",
        "#", "run_key", "id", "st", rank_expr, "last", "rows", "mb"
    );
    for (i, e) in entries.iter().enumerate() {
        let sc = if e.score.is_finite() { format!("{:.4}", e.score) } else { "-".into() };
        let lv = if e.last_val.is_finite() { format!("{:.4}", e.last_val) } else { "-".into() };
        println!(
            "{:>2}  {:<28} {:<4} {:<4} {:>10} {:>10} {:>5} {:>7.1}",
            i + 1, keys[i].0, keys[i].1, e.status, sc, lv, e.rows, e.disk_mb
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_run_sets_toon() {
        let txt = "\
runs_dir: runs
sets:
  clean_v2:
    where:
      - config.auto_tactical_seeds == 0
      - config.eval_ghosts_path ~ eval-v2.json
    rank_by: max(eval_mean_wins)
    top: 10
";
        let f = RunSetFile::parse_toon(txt).unwrap();
        assert_eq!(f.runs_dir, Some(PathBuf::from("runs")));
        let s = &f.sets["clean_v2"];
        assert_eq!(s.where_preds.len(), 2);
        assert_eq!(s.rank_by.as_deref(), Some("max(eval_mean_wins)"));
        assert_eq!(s.top, Some(10));
    }
}

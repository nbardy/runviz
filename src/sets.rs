//! Named Run Sets (`.toon`), predicate filtering, and compact multi-run leaderboards (`runviz rank`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

use crate::data::Table;
use crate::render::compact_run_keys;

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
                in_sets = false;
                cur_set = None;
                in_where = false;
                if trimmed == "sets:" {
                    in_sets = true;
                    continue;
                }
                if let Some((k, v)) = trimmed.split_once(':') {
                    if k.trim().eq_ignore_ascii_case("runs_dir") {
                        let val = unquote(v.trim());
                        if !val.is_empty() {
                            out.runs_dir = Some(PathBuf::from(val));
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
                    "rank_by" | "by" => {
                        if !val.is_empty() {
                            spec.rank_by = Some(val);
                        }
                    }
                    "top" => {
                        if !val.is_empty() {
                            spec.top = Some(val.parse().map_err(|_| format!("bad top '{val}'"))?);
                        }
                    }
                    _ => {}
                }
            }
        }
        Ok(out)
    }
}

fn unquote(s: &str) -> String {
    let t = s.trim();
    if (t.starts_with('"') && t.ends_with('"')) || (t.starts_with('\'') && t.ends_with('\'')) {
        t[1..t.len().saturating_sub(1)].to_string()
    } else {
        t.to_string()
    }
}

#[derive(Clone, Debug)]
pub struct RunEntry {
    pub path: PathBuf,
    pub name: String,
    pub status: String,
    pub rows: usize,
    pub disk_mb: f64,
    pub config: Value,
    pub table: Table,
    pub score: f64,
    pub last_val: f64,
}

#[derive(Clone, Debug)]
enum FieldVal {
    Num(f64),
    Str(String),
    Missing,
}

fn find_log_file(dir: &Path) -> Option<PathBuf> {
    ["log.jsonl", "log.jsonl.gz", "train.jsonl", "metrics.jsonl"]
        .iter()
        .map(|f| dir.join(f))
        .find(|p| p.is_file())
}

fn load_config(dir: &Path) -> Value {
    if let Ok(txt) = fs::read_to_string(dir.join("meta.json")) {
        if let Ok(v) = serde_json::from_str::<Value>(&txt) {
            if let Some(cfg) = v.get("config") {
                if cfg.is_object() {
                    return cfg.clone();
                }
            }
            return v;
        }
    }
    if let Ok(txt) = fs::read_to_string(dir.join("config.json")) {
        if let Ok(v) = serde_json::from_str::<Value>(&txt) {
            return v;
        }
    }
    Value::Null
}

fn dir_size_bytes(dir: &Path, depth: usize) -> u64 {
    if depth == 0 {
        return 0;
    }
    let Ok(rd) = fs::read_dir(dir) else { return 0 };
    let mut tot = 0u64;
    for ent in rd.flatten() {
        let Ok(md) = ent.metadata() else { continue };
        if md.is_file() {
            tot += md.len();
        } else if md.is_dir() {
            tot += dir_size_bytes(&ent.path(), depth - 1);
        }
    }
    tot
}

fn col_agg(table: &Table, agg: &str, col: &str) -> Option<f64> {
    let vals = table.cols.get(col)?;
    let mut iter = vals.iter().copied().filter(|v| v.is_finite());
    match agg {
        "max" => iter.reduce(f64::max),
        "min" => iter.reduce(f64::min),
        "first" => iter.next(),
        "last" => iter.last(),
        _ => None,
    }
}

fn eval_field(entry: &RunEntry, raw: &str) -> FieldVal {
    let expr = raw.trim();
    match expr {
        "name" => return FieldVal::Str(entry.name.clone()),
        "status" => return FieldVal::Str(entry.status.clone()),
        "rows" => return FieldVal::Num(entry.rows as f64),
        "disk_mb" => return FieldVal::Num(entry.disk_mb),
        _ => {}
    }
    if let Some(rest) = expr.strip_prefix("config.") {
        let mut cur = &entry.config;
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
    for agg in ["max", "min", "last", "first"] {
        if let Some(inner) = expr
            .strip_prefix(agg)
            .and_then(|s| s.strip_prefix('('))
            .and_then(|s| s.strip_suffix(')'))
        {
            return col_agg(&entry.table, agg, inner.trim())
                .map_or(FieldVal::Missing, FieldVal::Num);
        }
    }
    // Bare column name defaults to `last(col)`
    col_agg(&entry.table, "last", expr).map_or(FieldVal::Missing, FieldVal::Num)
}

fn split_pred(pred: &str) -> Result<(&str, &str, &str), String> {
    for op in ["!=", "<=", ">=", "==", "!~", "<", ">", "~"] {
        if let Some(idx) = pred.find(op) {
            return Ok((pred[..idx].trim(), op, pred[idx + op.len()..].trim()));
        }
    }
    Err(format!("invalid predicate '{pred}' (expected op: ==, !=, <, <=, >, >=, ~, !~)"))
}

pub fn eval_predicate(entry: &RunEntry, pred: &str) -> Result<bool, String> {
    let (lhs, op, rhs_raw) = split_pred(pred)?;
    let rhs = unquote(rhs_raw);
    let rhs_num = match rhs.as_str() {
        "true" => Some(1.0),
        "false" => Some(0.0),
        _ => rhs.parse::<f64>().ok(),
    };
    match eval_field(entry, lhs) {
        FieldVal::Num(v) => match op {
            "==" => Ok(rhs_num.is_some_and(|r| (v - r).abs() <= 1e-9)),
            "!=" => Ok(rhs_num.is_none_or(|r| (v - r).abs() > 1e-9)),
            "<" => Ok(rhs_num.is_some_and(|r| v < r)),
            "<=" => Ok(rhs_num.is_some_and(|r| v <= r)),
            ">" => Ok(rhs_num.is_some_and(|r| v > r)),
            ">=" => Ok(rhs_num.is_some_and(|r| v >= r)),
            "~" => Ok(v.to_string().contains(&rhs)),
            "!~" => Ok(!v.to_string().contains(&rhs)),
            _ => Ok(false),
        },
        FieldVal::Str(s) => match op {
            "==" => Ok(s == rhs),
            "!=" => Ok(s != rhs),
            "~" => Ok(s.contains(&rhs)),
            "!~" => Ok(!s.contains(&rhs)),
            _ => Ok(false),
        },
        FieldVal::Missing => Ok(matches!(op, "!=" | "!~")),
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

    let mut entries = Vec::new();
    for item in rd.flatten() {
        let p = item.path();
        if !p.is_dir() {
            continue;
        }
        let Some(log_file) = find_log_file(&p) else { continue };
        let Ok(table) = Table::load_single(&p) else { continue };
        if table.len == 0 {
            continue;
        }
        let mtime = fs::metadata(&log_file)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        let status = if mtime > 0.0 && (now - mtime).max(0.0) < 300.0 {
            "live".to_string()
        } else {
            "done".to_string()
        };
        let disk_mb = dir_size_bytes(&p, 2) as f64 / (1024.0 * 1024.0);
        let config = load_config(&p);
        let name = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("run")
            .to_string();
        let rows = table.len;
        let mut entry = RunEntry {
            path: p,
            name,
            status,
            rows,
            disk_mb,
            config,
            table,
            score: f64::NAN,
            last_val: f64::NAN,
        };
        let mut keep = true;
        for pred in where_preds {
            if !eval_predicate(&entry, pred)? {
                keep = false;
                break;
            }
        }
        if !keep {
            continue;
        }
        entry.score = match eval_field(&entry, &rank_expr) {
            FieldVal::Num(v) => v,
            _ => f64::NEG_INFINITY,
        };
        entry.last_val = col_agg(&entry.table, "last", score_col).unwrap_or(f64::NAN);
        entries.push(entry);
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

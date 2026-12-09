//! Columnar JSONL/CSV & run-directory loader with `resume_from` lineage auto-stitching and media index.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::Value;

#[derive(Clone, Debug)]
pub struct MediaItem {
    pub name: String,
    pub path: PathBuf,
    pub step: i64,
    pub caption: String,
}

#[derive(Clone, Debug)]
pub struct Table {
    pub name: String,
    pub len: usize,
    pub cols: HashMap<String, Vec<f64>>,
    pub col_order: Vec<String>,
    pub seams: Vec<(usize, String)>,
    pub media: Vec<MediaItem>,
}

impl Table {
    /// Load either a run directory (following `meta.json` `resume_from` lineage!) or a `.jsonl`/`.csv` file.
    pub fn load_path(path: &Path) -> Result<Self, String> {
        let mut visited = HashSet::new();
        Self::load_with_lineage(path, &mut visited)
    }

    fn load_with_lineage(path: &Path, visited: &mut HashSet<PathBuf>) -> Result<Self, String> {
        let canon = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        if !visited.insert(canon) {
            return Err(format!("cycle in resume_from lineage at {}", path.display()));
        }

        if path.is_dir() {
            let meta_path = path.join("meta.json");
            let mut chain: Vec<Table> = Vec::new();
            if meta_path.is_file() {
                if let Ok(txt) = fs::read_to_string(&meta_path) {
                    if let Ok(v) = serde_json::from_str::<Value>(&txt) {
                        if let Some(parent) = v.get("resume_from").and_then(|x| x.as_str()) {
                            let p = Path::new(parent);
                            let resolved = if p.is_absolute() || p.exists() {
                                p.to_path_buf()
                            } else {
                                path.join(p)
                            };
                            if resolved.exists() {
                                chain.push(Self::load_with_lineage(&resolved, visited)?);
                            }
                        }
                    }
                }
            }
            let log_file = ["log.jsonl", "log.jsonl.gz", "train.jsonl", "metrics.jsonl"]
                .iter()
                .map(|f| path.join(f))
                .find(|p| p.is_file())
                .ok_or_else(|| format!("no log.jsonl(.gz) or train.jsonl found in {}", path.display()))?;
            let mut cur = Self::load_file(&log_file)?;
            if let Some(dn) = path.file_name().and_then(|s| s.to_str()) {
                cur.name = dn.to_string();
            }
            chain.push(cur);
            Self::stitch(chain)
        } else {
            Self::load_file(path)
        }
    }

    pub fn load_file(path: &Path) -> Result<Self, String> {
        let is_gz = path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("gz"));
        let text = if is_gz {
            let out = std::process::Command::new("gzip")
                .args(["-dc"])
                .arg(path)
                .output()
                .map_err(|e| format!("failed to run gzip -dc on {}: {e}", path.display()))?;
            if !out.status.success() {
                return Err(format!("gzip -dc failed on {}: {}", path.display(), String::from_utf8_lossy(&out.stderr)));
            }
            String::from_utf8(out.stdout).map_err(|e| format!("invalid utf-8 in {}: {e}", path.display()))?
        } else {
            fs::read_to_string(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?
        };
        let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
        let name = base_dir
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty() && *s != ".")
            .map(|s| s.to_string())
            .unwrap_or_else(|| {
                path.file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("run")
                    .to_string()
            });

        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        if ext.eq_ignore_ascii_case("csv") || ext.eq_ignore_ascii_case("tsv") {
            Self::parse_delimited(&name, &text, ext.eq_ignore_ascii_case("tsv"))
        } else {
            Self::parse_jsonl(&name, &text, base_dir)
        }
    }

    pub fn parse_jsonl(name: &str, text: &str, base_dir: &Path) -> Result<Self, String> {
        let mut rows: Vec<Vec<(String, f64)>> = Vec::new();
        let mut col_order: Vec<String> = Vec::new();
        let mut seen: HashMap<String, usize> = HashMap::new();
        let mut media: Vec<MediaItem> = Vec::new();

        for line in text.lines() {
            let s = line.trim();
            if s.is_empty() || !s.starts_with('{') {
                continue;
            }
            let Ok(Value::Object(map)) = serde_json::from_str::<Value>(s) else {
                continue;
            };
            if let Some(mname) = map.get("_media").and_then(|x| x.as_str()) {
                if let Some(mp) = map.get("path").and_then(|x| x.as_str()) {
                    let p = Path::new(mp);
                    let full = if p.is_absolute() || p.exists() { p.to_path_buf() } else { base_dir.join(p) };
                    media.push(MediaItem {
                        name: mname.to_string(),
                        path: full,
                        step: map.get("step").and_then(|x| x.as_i64()).unwrap_or(0),
                        caption: map.get("caption").and_then(|x| x.as_str()).unwrap_or("").to_string(),
                    });
                }
                continue;
            }
            let mut row = Vec::with_capacity(map.len());
            for (k, v) in map {
                let num = match v {
                    Value::Number(n) => n.as_f64(),
                    Value::Bool(b) => Some(if b { 1.0 } else { 0.0 }),
                    Value::Array(arr) => {
                        for (idx, item) in arr.iter().enumerate() {
                            if let Some(fv) = item.as_f64() {
                                let ak = format!("{k}_{idx}");
                                if !seen.contains_key(&ak) {
                                    seen.insert(ak.clone(), col_order.len());
                                    col_order.push(ak.clone());
                                }
                                row.push((ak, fv));
                            }
                        }
                        None
                    }
                    _ => None,
                };
                if let Some(fv) = num {
                    if !seen.contains_key(&k) {
                        seen.insert(k.clone(), col_order.len());
                        col_order.push(k.clone());
                    }
                    row.push((k, fv));
                }
            }
            if !row.is_empty() {
                rows.push(row);
            }
        }

        if rows.is_empty() {
            return Err(format!("no numeric JSONL rows parsed from '{name}'"));
        }

        let len = rows.len();
        let mut cols: HashMap<String, Vec<f64>> = col_order
            .iter()
            .map(|k| (k.clone(), vec![f64::NAN; len]))
            .collect();
        for (i, row) in rows.into_iter().enumerate() {
            for (k, v) in row {
                if let Some(col) = cols.get_mut(&k) {
                    col[i] = v;
                }
            }
        }
        // Alias `elapsed_s` -> `wall_s` if `wall_s` wasn't logged directly.
        if !cols.contains_key("wall_s") {
            if let Some(el) = cols.get("elapsed_s").cloned() {
                cols.insert("wall_s".into(), el);
            }
        }
        if !cols.contains_key("_idx") {
            cols.insert("_idx".into(), (0..len).map(|i| i as f64).collect());
        }

        Ok(Self {
            name: name.to_string(),
            len,
            cols,
            col_order,
            seams: Vec::new(),
            media,
        })
    }

    fn parse_delimited(name: &str, text: &str, tsv: bool) -> Result<Self, String> {
        let sep = if tsv { '\t' } else { ',' };
        let mut lines = text.lines().filter(|l| !l.trim().is_empty());
        let header = lines.next().ok_or_else(|| format!("empty delimited file '{name}'"))?;
        let col_order: Vec<String> = header.split(sep).map(|s| s.trim().to_string()).collect();
        let mut data: Vec<Vec<f64>> = vec![Vec::new(); col_order.len()];
        let mut len = 0usize;
        for line in lines {
            let parts: Vec<&str> = line.split(sep).collect();
            for (ci, col) in data.iter_mut().enumerate() {
                col.push(parts.get(ci).and_then(|s| s.trim().parse::<f64>().ok()).unwrap_or(f64::NAN));
            }
            len += 1;
        }
        if len == 0 {
            return Err(format!("no data rows in '{name}'"));
        }
        let mut cols: HashMap<String, Vec<f64>> = col_order.iter().cloned().zip(data).collect();
        cols.entry("_idx".into()).or_insert_with(|| (0..len).map(|i| i as f64).collect());
        Ok(Self {
            name: name.to_string(),
            len,
            cols,
            col_order,
            seams: Vec::new(),
            media: Vec::new(),
        })
    }

    pub fn stitch(tables: Vec<Table>) -> Result<Self, String> {
        if tables.is_empty() {
            return Err("no input tables to stitch".into());
        }
        if tables.len() == 1 {
            return Ok(tables.into_iter().next().unwrap());
        }

        let all_have_step = tables.iter().all(|t| t.cols.contains_key("step"));
        let mut col_order = Vec::new();
        let mut seen = HashSet::new();
        let mut media = Vec::new();
        for t in &tables {
            media.extend(t.media.iter().cloned());
            for k in &t.col_order {
                if seen.insert(k.clone()) {
                    col_order.push(k.clone());
                }
            }
        }
        let name = tables.iter().map(|t| t.name.as_str()).collect::<Vec<_>>().join(" -> ");

        // Offset cumulative `wall_s` across stitched segments so wall time is monotonically continuous!
        let mut wall_offsets = vec![0.0_f64; tables.len()];
        let mut acc_wall = 0.0_f64;
        for (ti, t) in tables.iter().enumerate() {
            wall_offsets[ti] = acc_wall;
            if let Some(wv) = t.cols.get("wall_s") {
                if let Some(&last_w) = wv.iter().rev().find(|v| v.is_finite()) {
                    acc_wall += last_w;
                }
            }
        }

        if all_have_step {
            let mut by_step: BTreeMap<i64, HashMap<String, f64>> = BTreeMap::new();
            let mut seam_steps: Vec<(i64, String)> = Vec::new();
            for (ti, t) in tables.iter().enumerate() {
                let steps = &t.cols["step"];
                if ti > 0 {
                    if let Some(&first_s) = steps.iter().find(|v| v.is_finite()) {
                        seam_steps.push((first_s.round() as i64, format!("resume {}", first_s.round() as i64)));
                    }
                }
                for i in 0..t.len {
                    let s = steps[i];
                    if !s.is_finite() { continue; }
                    let entry = by_step.entry(s.round() as i64).or_default();
                    for k in &t.col_order {
                        let v = t.cols[k][i];
                        if v.is_finite() {
                            let adj = if k == "wall_s" || k == "elapsed_s" { v + wall_offsets[ti] } else { v };
                            entry.insert(k.clone(), adj);
                        }
                    }
                    if let Some(wv) = t.cols.get("wall_s") {
                        if wv[i].is_finite() {
                            entry.insert("wall_s".into(), wv[i] + wall_offsets[ti]);
                        }
                    }
                }
            }
            let len = by_step.len();
            let mut cols: HashMap<String, Vec<f64>> = col_order.iter().map(|k| (k.clone(), vec![f64::NAN; len])).collect();
            if !cols.contains_key("wall_s") {
                cols.insert("wall_s".into(), vec![f64::NAN; len]);
            }
            let mut step_to_idx = HashMap::with_capacity(len);
            for (idx, (st, row)) in by_step.into_iter().enumerate() {
                step_to_idx.insert(st, idx);
                for (k, v) in row {
                    if let Some(col) = cols.get_mut(&k) {
                        col[idx] = v;
                    }
                }
            }
            let seams = seam_steps
                .into_iter()
                .filter_map(|(st, lbl)| step_to_idx.get(&st).map(|&i| (i, lbl)))
                .collect();
            cols.insert("_idx".into(), (0..len).map(|i| i as f64).collect());
            Ok(Self { name, len, cols, col_order, seams, media })
        } else {
            let total_len: usize = tables.iter().map(|t| t.len).sum();
            let mut cols: HashMap<String, Vec<f64>> = col_order.iter().map(|k| (k.clone(), vec![f64::NAN; total_len])).collect();
            let mut seams = Vec::new();
            let mut off = 0usize;
            for (ti, t) in tables.iter().enumerate() {
                if ti > 0 { seams.push((off, format!("run {}", ti + 1))); }
                for k in &t.col_order {
                    let dst = cols.get_mut(k).unwrap();
                    dst[off..off + t.len].copy_from_slice(&t.cols[k]);
                }
                off += t.len;
            }
            cols.insert("_idx".into(), (0..total_len).map(|i| i as f64).collect());
            Ok(Self { name, len: total_len, cols, col_order, seams, media })
        }
    }

    pub fn get_col(&self, name: &str) -> Option<&[f64]> {
        self.cols.get(name).map(|v| v.as_slice())
    }

    pub fn auto_metrics(&self, x_col: &str, max_panels: usize) -> Vec<String> {
        let skip = ["step", "epoch", "elapsed_s", "wall_s", "dt_s", "clock_s", "_idx", "total_steps"];
        let mut out = Vec::new();
        for k in &self.col_order {
            if k == x_col || skip.contains(&k.as_str()) { continue; }
            let Some(v) = self.cols.get(k) else { continue };
            let (mut lo, mut hi, mut n) = (f64::INFINITY, f64::NEG_INFINITY, 0usize);
            for &x in v {
                if x.is_finite() { lo = lo.min(x); hi = hi.max(x); n += 1; }
            }
            if n >= 2 && (hi - lo).abs() > 1e-12 {
                out.push(k.clone());
                if out.len() >= max_panels { break; }
            }
        }
        out
    }
}

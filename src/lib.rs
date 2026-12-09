//! Minimal non-blocking Rust logger library for `runviz` (`Run::init`, `run.log`, `run.media`, `run.finish`).
//!
//! All hardware probing, JSON serialization, and file flushing run on a dedicated background
//! thread so `run.log(...)` never blocks the training loop.

use std::fs::{self, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::mpsc::{self, Sender};
use std::thread::{self, JoinHandle};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Map, Value};

enum Msg {
    Line(Value),
    Stop,
}

pub struct Run {
    pub dir: PathBuf,
    t0: Instant,
    t_prev: Instant,
    step: i64,
    tx: Option<Sender<Msg>>,
    worker: Option<JoinHandle<()>>,
}

impl Run {
    pub fn init(dir: impl AsRef<Path>, config: Value, resume_from: Option<&Path>) -> Result<Self, String> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
        let now = Instant::now();
        let clock_s = unix_s();
        let resume_s = resume_from.map(|p| p.display().to_string());
        let (tx, rx) = mpsc::channel::<Msg>();
        let w_dir = dir.clone();

        let worker = thread::Builder::new()
            .name("runviz-writer".into())
            .spawn(move || {
                let mut meta = Map::new();
                meta.insert("started_clock_s".into(), Value::from(clock_s));
                meta.insert("config".into(), config);
                meta.insert("hardware".into(), probe_hardware());
                if let Some(g) = probe_git() {
                    meta.insert("git".into(), g);
                }
                if let Some(p) = resume_s {
                    meta.insert("resume_from".into(), Value::from(p));
                }
                if let Ok(txt) = serde_json::to_string_pretty(&Value::Object(meta)) {
                    let _ = fs::write(w_dir.join("meta.json"), format!("{txt}\n"));
                }
                let Ok(fh) = OpenOptions::new().create(true).append(true).open(w_dir.join("log.jsonl")) else {
                    return;
                };
                let mut writer = BufWriter::with_capacity(32 * 1024, fh);
                while let Ok(msg) = rx.recv() {
                    match msg {
                        Msg::Stop => break,
                        Msg::Line(v) => {
                            if let Ok(s) = serde_json::to_string(&v) {
                                let _ = writeln!(writer, "{s}");
                            }
                            // Drain any queued messages into one batched flush.
                            let mut stop = false;
                            while let Ok(nxt) = rx.try_recv() {
                                match nxt {
                                    Msg::Stop => { stop = true; break; }
                                    Msg::Line(v2) => {
                                        if let Ok(s) = serde_json::to_string(&v2) {
                                            let _ = writeln!(writer, "{s}");
                                        }
                                    }
                                }
                            }
                            let _ = writer.flush();
                            if stop { break; }
                        }
                    }
                }
                let _ = writer.flush();
            })
            .map_err(|e| format!("spawn writer thread: {e}"))?;

        Ok(Self {
            dir,
            t0: now,
            t_prev: now,
            step: 0,
            tx: Some(tx),
            worker: Some(worker),
        })
    }

    pub fn log(&mut self, step: Option<i64>, metrics: &[(&str, f64)]) -> Result<(), String> {
        let now = Instant::now();
        self.step = step.unwrap_or(self.step + 1);
        let wall_s = (now - self.t0).as_secs_f64();
        let dt_s = (now - self.t_prev).as_secs_f64();
        self.t_prev = now;

        let mut map = Map::with_capacity(metrics.len() + 4);
        map.insert("step".into(), Value::from(self.step));
        map.insert("wall_s".into(), Value::from((wall_s * 1e4).round() / 1e4));
        map.insert("dt_s".into(), Value::from((dt_s * 1e4).round() / 1e4));
        map.insert("clock_s".into(), Value::from(unix_s()));
        for &(k, v) in metrics {
            if v.is_finite() {
                map.insert(k.into(), Value::from(v));
            }
        }
        if let Some(tx) = &self.tx {
            tx.send(Msg::Line(Value::Object(map))).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    pub fn media(&mut self, name: &str, path: impl AsRef<Path>, step: Option<i64>, caption: &str) -> Result<(), String> {
        let mut map = Map::new();
        map.insert("_media".into(), Value::from(name));
        map.insert("path".into(), Value::from(path.as_ref().display().to_string()));
        map.insert("step".into(), Value::from(step.unwrap_or(self.step)));
        map.insert("wall_s".into(), Value::from((self.t0.elapsed().as_secs_f64() * 1e4).round() / 1e4));
        map.insert("clock_s".into(), Value::from(unix_s()));
        if !caption.is_empty() {
            map.insert("caption".into(), Value::from(caption));
        }
        if let Some(tx) = &self.tx {
            tx.send(Msg::Line(Value::Object(map))).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<(), String> {
        self.shutdown();
        Ok(())
    }

    fn shutdown(&mut self) {
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(Msg::Stop);
        }
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

impl Drop for Run {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn unix_s() -> f64 {
    let d = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    (d.as_secs_f64() * 1000.0).round() / 1000.0
}

fn cmd_out(bin: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(bin).args(args).output().ok()?;
    if out.status.success() {
        let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if !s.is_empty() { Some(s) } else { None }
    } else {
        None
    }
}

fn probe_hardware() -> Value {
    let mut hw = Map::new();
    hw.insert("os".into(), Value::from(std::env::consts::OS));
    hw.insert("arch".into(), Value::from(std::env::consts::ARCH));
    if let Some(n) = std::thread::available_parallelism().ok().map(|p| p.get()) {
        hw.insert("cpu_cores".into(), Value::from(n as u64));
    }
    if let Some(smi) = cmd_out("nvidia-smi", &["--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"]) {
        let gpus: Vec<Value> = smi
            .lines()
            .filter_map(|ln| {
                let p: Vec<&str> = ln.split(',').map(|s| s.trim()).collect();
                if p.len() >= 2 {
                    let vram = p[1].parse::<f64>().unwrap_or(0.0);
                    Some(serde_json::json!({"name": p[0], "vram_mib": vram as u64, "driver": p.get(2).copied().unwrap_or("")}))
                } else {
                    None
                }
            })
            .collect();
        if !gpus.is_empty() {
            hw.insert("gpu_count".into(), Value::from(gpus.len() as u64));
            hw.insert("gpu".into(), gpus[0]["name"].clone());
            hw.insert("gpus".into(), Value::Array(gpus));
            return Value::Object(hw);
        }
    }
    if cfg!(target_os = "macos") {
        if let Some(chip) = cmd_out("sysctl", &["-n", "machdep.cpu.brand_string"]) {
            hw.insert("gpu".into(), Value::from(chip));
        }
    }
    Value::Object(hw)
}

fn probe_git() -> Option<Value> {
    let sha = cmd_out("git", &["rev-parse", "--short", "HEAD"])?;
    let dirty = cmd_out("git", &["status", "--porcelain"]).is_some();
    Some(serde_json::json!({"sha": sha, "dirty": dirty}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn async_logger_writes_meta_and_jsonl() {
        let td = std::env::temp_dir().join(format!("runviz_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&td);
        let mut r = Run::init(&td, serde_json::json!({"lr": 0.02}), None).unwrap();
        r.log(Some(1), &[("loss", 1.25), ("bpk", 9.0)]).unwrap();
        r.log(Some(2), &[("loss", 0.95), ("bpk", 7.8)]).unwrap();
        r.finish().unwrap();
        assert!(td.join("meta.json").is_file());
        let lines = fs::read_to_string(td.join("log.jsonl")).unwrap();
        assert_eq!(lines.lines().count(), 2);
        let _ = fs::remove_dir_all(&td);
    }
}

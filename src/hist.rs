//! Fast tensor histogram math, Wilkinson/Heckbert nice bounds & boxes, zero-dependency
//! POSIX `mmap` ring-buffer ingest (`runviz ingest-hist`), and `histograms.jsonl` I/O.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::summary::fmt_num;

pub const RING_MAGIC: &[u8; 8] = b"RVHIST01";
pub const RING_HEADER_SIZE: usize = 64;
pub const FRAME_HEADER_SIZE: usize = 32;
pub const FLAG_EOF: u32 = 1;

pub const DTYPE_F32: u8 = 0;
pub const DTYPE_F16: u8 = 1;
pub const DTYPE_BF16: u8 = 2;

#[allow(dead_code)]
pub const SCALE_LIN: u8 = 0;
pub const SCALE_SYMLOG: u8 = 1;

#[derive(Clone, Debug)]
pub struct HistRecord {
    pub step: i64,
    pub wall_s: f64,
    pub name: String,
    pub scale: String,
    pub linthresh: f64,
    pub n: u64,
    pub nan: u64,
    pub inf: u64,
    pub zero_frac: f64,
    pub mean: f64,
    pub std: f64,
    pub rms: f64,
    pub skew: f64,
    pub kurt: f64,
    pub min: f64,
    pub max: f64,
    pub p001: f64,
    pub p01: f64,
    pub p05: f64,
    pub p10: f64,
    pub p25: f64,
    pub p50: f64,
    pub p75: f64,
    pub p90: f64,
    pub p95: f64,
    pub p99: f64,
    pub p999: f64,
    pub lo: f64,
    pub hi: f64,
    pub bins: usize,
    pub counts: Vec<u32>,
    pub underflow: u32,
    pub overflow: u32,
    pub flags: Vec<String>,
}

impl HistRecord {
    pub fn to_json_line(&self) -> String {
        let v = json!({
            "step": self.step,
            "wall_s": round_n(self.wall_s, 4),
            "name": self.name,
            "scale": self.scale,
            "linthresh": round_sig(self.linthresh),
            "n": self.n,
            "nan": self.nan,
            "inf": self.inf,
            "zero_frac": round_n(self.zero_frac, 5),
            "mean": round_sig(self.mean),
            "std": round_sig(self.std),
            "rms": round_sig(self.rms),
            "skew": round_n(self.skew, 4),
            "kurt": round_n(self.kurt, 4),
            "min": round_sig(self.min),
            "max": round_sig(self.max),
            "p001": round_sig(self.p001),
            "p01": round_sig(self.p01),
            "p05": round_sig(self.p05),
            "p10": round_sig(self.p10),
            "p25": round_sig(self.p25),
            "p50": round_sig(self.p50),
            "p75": round_sig(self.p75),
            "p90": round_sig(self.p90),
            "p95": round_sig(self.p95),
            "p99": round_sig(self.p99),
            "p999": round_sig(self.p999),
            "lo": round_sig(self.lo),
            "hi": round_sig(self.hi),
            "bins": self.bins,
            "counts": self.counts,
            "underflow": self.underflow,
            "overflow": self.overflow,
            "flags": self.flags,
        });
        v.to_string()
    }

    pub fn from_json(v: &Value) -> Option<Self> {
        let obj = v.as_object()?;
        let name = obj.get("name")?.as_str()?.to_string();
        let step = obj.get("step")?.as_i64()?;
        let counts_arr = obj.get("counts")?.as_array()?;
        let counts: Vec<u32> = counts_arr.iter().filter_map(|x| x.as_u64().map(|u| u as u32)).collect();
        if counts.is_empty() {
            return None;
        }
        let get_f = |k: &str, d: f64| obj.get(k).and_then(|x| x.as_f64()).unwrap_or(d);
        let get_u = |k: &str, d: u64| obj.get(k).and_then(|x| x.as_u64()).unwrap_or(d);
        let flags = obj
            .get("flags")
            .and_then(|x| x.as_array())
            .map(|arr| arr.iter().filter_map(|x| x.as_str().map(String::from)).collect())
            .unwrap_or_default();
        let lo = get_f("lo", -1.0);
        let hi = get_f("hi", 1.0);
        Some(Self {
            step,
            wall_s: get_f("wall_s", 0.0),
            name,
            scale: obj.get("scale").and_then(|x| x.as_str()).unwrap_or("lin").to_string(),
            linthresh: get_f("linthresh", 1e-3),
            n: get_u("n", counts.iter().map(|&c| c as u64).sum()),
            nan: get_u("nan", 0),
            inf: get_u("inf", 0),
            zero_frac: get_f("zero_frac", 0.0),
            mean: get_f("mean", 0.0),
            std: get_f("std", 0.0),
            rms: get_f("rms", 0.0),
            skew: get_f("skew", 0.0),
            kurt: get_f("kurt", 0.0),
            min: get_f("min", lo),
            max: get_f("max", hi),
            p001: get_f("p001", lo),
            p01: get_f("p01", lo),
            p05: get_f("p05", lo),
            p10: get_f("p10", lo),
            p25: get_f("p25", lo),
            p50: get_f("p50", 0.5 * (lo + hi)),
            p75: get_f("p75", hi),
            p90: get_f("p90", hi),
            p95: get_f("p95", hi),
            p99: get_f("p99", hi),
            p999: get_f("p999", hi),
            lo,
            hi,
            bins: counts.len(),
            counts,
            underflow: get_u("underflow", 0) as u32,
            overflow: get_u("overflow", 0) as u32,
            flags,
        })
    }
}

fn round_n(v: f64, places: i32) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    let m = 10_f64.powi(places);
    (v * m).round() / m
}

fn round_sig(v: f64) -> f64 {
    if !v.is_finite() || v == 0.0 {
        return 0.0;
    }
    let exp = v.abs().log10().floor() as i32;
    let scale = 10_f64.powi(5 - exp);
    if scale.is_finite() && scale > 0.0 {
        (v * scale).round() / scale
    } else {
        v
    }
}

/// Bit-exact `bf16` (IEEE-754 truncated binary32) to `f32`.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Bit-exact IEEE-754 `f16` (binary16) to `f32` (handles normals, subnormals, zero, inf, NaN).
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x03ff) as u32;
    let out_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Subnormal: normalize mantissa
            let mut m = frac;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            let f_exp = ((e + 127) as u32) << 23;
            sign | f_exp | (m << 13)
        }
    } else if exp == 0x1f {
        // Inf or NaN
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        let f_exp = (exp + 112) << 23;
        sign | f_exp | (frac << 13)
    };
    f32::from_bits(out_bits)
}

/// Decode raw little-endian bytes (`f32`/`f16`/`bf16`) into reusable `out` buffer.
pub fn decode_payload(raw: &[u8], dtype: u8, n_elems: usize, out: &mut Vec<f32>) -> Result<(), String> {
    out.clear();
    out.reserve(n_elems);
    match dtype {
        DTYPE_F32 => {
            if raw.len() < n_elems * 4 {
                return Err(format!("f32 payload truncated: {} < {}", raw.len(), n_elems * 4));
            }
            for &ch in raw[..n_elems * 4].as_chunks::<4>().0 {
                out.push(f32::from_le_bytes(ch));
            }
        }
        DTYPE_F16 => {
            if raw.len() < n_elems * 2 {
                return Err(format!("f16 payload truncated: {} < {}", raw.len(), n_elems * 2));
            }
            for &ch in raw[..n_elems * 2].as_chunks::<2>().0 {
                out.push(f16_to_f32(u16::from_le_bytes(ch)));
            }
        }
        DTYPE_BF16 => {
            if raw.len() < n_elems * 2 {
                return Err(format!("bf16 payload truncated: {} < {}", raw.len(), n_elems * 2));
            }
            for &ch in raw[..n_elems * 2].as_chunks::<2>().0 {
                out.push(bf16_to_f32(u16::from_le_bytes(ch)));
            }
        }
        other => return Err(format!("unsupported dtype code {other}")),
    }
    Ok(())
}

/// Signed log transform used in `symlog` histogram mode and rendering.
#[inline]
pub fn symlog(x: f64, linthresh: f64) -> f64 {
    let lt = linthresh.max(1e-12);
    x.signum() * (1.0 + x.abs() / lt).ln()
}

/// Inverse of `symlog`.
#[inline]
pub fn inv_symlog(y: f64, linthresh: f64) -> f64 {
    let lt = linthresh.max(1e-12);
    y.signum() * lt * (y.abs().exp() - 1.0)
}

/// Heckbert/Wilkinson nice step size snapped to `1-2-5 × 10^k`.
pub fn nice_step(range: f64, target_ticks: usize) -> f64 {
    let r = range.abs();
    if !r.is_finite() || r <= 0.0 {
        return 1.0;
    }
    let raw = r / (target_ticks.max(1) as f64);
    let exp = raw.log10().floor();
    let pow10 = 10_f64.powf(exp);
    let frac = raw / pow10;
    let nice = if frac <= 1.25 {
        1.0
    } else if frac <= 2.5 {
        2.0
    } else if frac <= 6.0 {
        5.0
    } else {
        10.0
    };
    nice * pow10
}

/// Compute clean, nice-number-rounded bounds `[lo, hi]` with crisp `1-2-5 × 10^k` edges.
pub fn nice_bounds(lo_raw: f64, hi_raw: f64) -> (f64, f64) {
    if !lo_raw.is_finite() || !hi_raw.is_finite() {
        return (-1.0, 1.0);
    }
    let (mut lo, mut hi) = if lo_raw <= hi_raw { (lo_raw, hi_raw) } else { (hi_raw, lo_raw) };
    let span = hi - lo;
    if span <= 1e-12 {
        let pad = (lo.abs() * 0.1).max(1e-4);
        lo -= pad;
        hi += pad;
    } else {
        let margin = span * 0.04;
        lo -= margin;
        hi += margin;
    }
    let step = nice_step(hi - lo, 6);
    let nice_lo = (lo / step).floor() * step;
    let nice_hi = (hi / step).ceil() * step;
    // Preserve exact 0 boundary for non-negative distributions (e.g. ReLU / ReLU²).
    let nice_lo = if lo_raw >= 0.0 && nice_lo < 0.0 { 0.0 } else { nice_lo };
    let nice_hi = if hi_raw <= 0.0 && nice_hi > 0.0 { 0.0 } else { nice_hi };
    if (nice_hi - nice_lo).abs() <= 1e-15 {
        (nice_lo - 1e-4, nice_hi + 1e-4)
    } else {
        (nice_lo, nice_hi)
    }
}

fn sorted_quantile(sorted: &[f32], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let pos = q.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let i0 = pos.floor() as usize;
    let i1 = (i0 + 1).min(sorted.len() - 1);
    let frac = pos - (i0 as f64);
    (sorted[i0] as f64) * (1.0 - frac) + (sorted[i1] as f64) * frac
}

/// Compute exact distribution stats + Wilkinson nice-bounded histogram boxes on `values`.
pub fn compute_histogram(
    name: &str,
    step: i64,
    wall_s: f64,
    values: &[f32],
    bins: usize,
    scale_mode: u8,
) -> HistRecord {
    let bins = bins.clamp(8, 256);
    let n_total = values.len() as u64;
    let mut nan_cnt: u64 = 0;
    let mut inf_cnt: u64 = 0;
    let mut zero_cnt: u64 = 0;
    let mut finite: Vec<f32> = Vec::with_capacity(values.len());
    let mut sum = 0.0_f64;
    let mut sum_sq = 0.0_f64;

    for &v in values {
        if v.is_nan() {
            nan_cnt += 1;
        } else if v.is_infinite() {
            inf_cnt += 1;
        } else {
            let vf = v as f64;
            if vf.abs() < 1e-7 {
                zero_cnt += 1;
            }
            sum += vf;
            sum_sq += vf * vf;
            finite.push(v);
        }
    }

    let nf = finite.len();
    if nf == 0 {
        return HistRecord {
            step,
            wall_s,
            name: name.to_string(),
            scale: if scale_mode == SCALE_SYMLOG { "symlog".into() } else { "lin".into() },
            linthresh: 1e-3,
            n: n_total,
            nan: nan_cnt,
            inf: inf_cnt,
            zero_frac: 0.0,
            mean: 0.0,
            std: 0.0,
            rms: 0.0,
            skew: 0.0,
            kurt: 0.0,
            min: 0.0,
            max: 0.0,
            p001: 0.0,
            p01: 0.0,
            p05: 0.0,
            p10: 0.0,
            p25: 0.0,
            p50: 0.0,
            p75: 0.0,
            p90: 0.0,
            p95: 0.0,
            p99: 0.0,
            p999: 0.0,
            lo: -1.0,
            hi: 1.0,
            bins,
            counts: vec![0; bins],
            underflow: 0,
            overflow: 0,
            flags: vec!["NAN_INF".into()],
        };
    }

    let nf_f = nf as f64;
    let mean = sum / nf_f;
    let rms = (sum_sq / nf_f).sqrt();
    let mut m2 = 0.0_f64;
    let mut m3 = 0.0_f64;
    let mut m4 = 0.0_f64;
    for &v in &finite {
        let d = (v as f64) - mean;
        let d2 = d * d;
        m2 += d2;
        m3 += d2 * d;
        m4 += d2 * d2;
    }
    let var = (m2 / nf_f).max(0.0);
    let std = var.sqrt();
    let (skew, kurt) = if std > 1e-12 {
        ((m3 / nf_f) / (std * std * std), (m4 / nf_f) / (var * var) - 3.0)
    } else {
        (0.0, 0.0)
    };
    let zero_frac = (zero_cnt as f64) / nf_f;

    // Sort finite slice (~1.2 ms for 131K f32 in Rust!) for exact quantiles & robust nice bounds.
    finite.sort_unstable_by(|a, b| a.total_cmp(b));
    let min_v = finite[0] as f64;
    let max_v = finite[nf - 1] as f64;
    let p001 = sorted_quantile(&finite, 0.001);
    let p005 = sorted_quantile(&finite, 0.005);
    let p01 = sorted_quantile(&finite, 0.01);
    let p05 = sorted_quantile(&finite, 0.05);
    let p10 = sorted_quantile(&finite, 0.10);
    let p25 = sorted_quantile(&finite, 0.25);
    let p50 = sorted_quantile(&finite, 0.50);
    let p75 = sorted_quantile(&finite, 0.75);
    let p90 = sorted_quantile(&finite, 0.90);
    let p95 = sorted_quantile(&finite, 0.95);
    let p99 = sorted_quantile(&finite, 0.99);
    let p995 = sorted_quantile(&finite, 0.995);
    let p999 = sorted_quantile(&finite, 0.999);

    // Robust nice bounds: use [p005, p995] unless full [min, max] is within 1.35x of core span.
    let core_span = (p995 - p005).max(1e-12);
    let full_span = max_v - min_v;
    let (raw_lo, raw_hi) = if full_span <= core_span * 1.35 {
        (min_v, max_v)
    } else {
        (p005, p995)
    };
    let (lo, hi) = nice_bounds(raw_lo, raw_hi);

    let use_symlog = scale_mode == SCALE_SYMLOG;
    let linthresh = (std * 0.1).max(1e-4);
    let (t_lo, t_hi) = if use_symlog {
        (symlog(lo, linthresh), symlog(hi, linthresh))
    } else {
        (lo, hi)
    };
    let inv_span = (bins as f64) / (t_hi - t_lo).max(1e-15);

    let mut counts = vec![0_u32; bins];
    let mut underflow: u32 = 0;
    let mut overflow: u32 = 0;
    for &v in &finite {
        let vf = v as f64;
        if vf < lo {
            underflow += 1;
        } else if vf > hi {
            overflow += 1;
        } else {
            let tv = if use_symlog { symlog(vf, linthresh) } else { vf };
            let b = (((tv - t_lo) * inv_span).floor() as isize).clamp(0, (bins - 1) as isize) as usize;
            counts[b] += 1;
        }
    }

    let mut flags = Vec::new();
    if nan_cnt > 0 || inf_cnt > 0 {
        flags.push("NAN_INF".into());
    }
    if zero_frac > 0.85 {
        flags.push("DEAD".into());
    }
    if kurt > 25.0 || (rms > 1e-9 && max_v.abs().max(min_v.abs()) > 20.0 * rms) {
        flags.push("SPIKE".into());
    }
    if std < 1e-5 {
        flags.push("COLLAPSE".into());
    }
    if std > 1e-9 && mean.abs() > 3.0 * std {
        flags.push("DRIFT".into());
    }

    HistRecord {
        step,
        wall_s,
        name: name.to_string(),
        scale: if use_symlog { "symlog".into() } else { "lin".into() },
        linthresh,
        n: n_total,
        nan: nan_cnt,
        inf: inf_cnt,
        zero_frac,
        mean,
        std,
        rms,
        skew,
        kurt,
        min: min_v,
        max: max_v,
        p001,
        p01,
        p05,
        p10,
        p25,
        p50,
        p75,
        p90,
        p95,
        p99,
        p999,
        lo,
        hi,
        bins,
        counts,
        underflow,
        overflow,
        flags,
    }
}

/// Zero-dependency POSIX `mmap` view over the shared histogram ring buffer file.
#[cfg(unix)]
mod unix_mmap {
    use std::ffi::c_void;
    use std::fs::File;
    use std::os::unix::io::AsRawFd;

    const PROT_READ: i32 = 0x1;
    const PROT_WRITE: i32 = 0x2;
    const MAP_SHARED: i32 = 0x1;

    extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
        fn kill(pid: i32, sig: i32) -> i32;
    }

    pub struct MmapRegion {
        ptr: *mut u8,
        len: usize,
    }

    impl MmapRegion {
        pub fn map_rw(file: &File, len: usize) -> Result<Self, String> {
            let p = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    len,
                    PROT_READ | PROT_WRITE,
                    MAP_SHARED,
                    file.as_raw_fd(),
                    0,
                )
            };
            if p == usize::MAX as *mut c_void || p.is_null() {
                return Err(format!("mmap failed: {}", std::io::Error::last_os_error()));
            }
            Ok(Self { ptr: p as *mut u8, len })
        }

        #[inline]
        pub fn as_ptr(&self) -> *mut u8 {
            self.ptr
        }

        #[inline]
        pub fn len(&self) -> usize {
            self.len
        }
    }

    impl Drop for MmapRegion {
        fn drop(&mut self) {
            unsafe {
                let _ = munmap(self.ptr as *mut c_void, self.len);
            }
        }
    }

    pub fn pid_alive(pid: u32) -> bool {
        if pid == 0 {
            return true;
        }
        unsafe { kill(pid as i32, 0) == 0 }
    }
}

#[cfg(unix)]
#[repr(C)]
struct RingHeader {
    magic: [u8; 8],
    version: u32,
    flags: AtomicU32,
    capacity: u64,
    write_pos: AtomicU64,
    read_pos: AtomicU64,
    dropped: AtomicU64,
    _reserved: [u8; 16],
}

#[cfg(unix)]
fn ring_read_bytes(data: *const u8, cap: usize, mut off: usize, dst: &mut [u8]) {
    let first = dst.len().min(cap - off);
    unsafe {
        std::ptr::copy_nonoverlapping(data.add(off), dst.as_mut_ptr(), first);
        if first < dst.len() {
            off = 0;
            std::ptr::copy_nonoverlapping(data.add(off), dst.as_mut_ptr().add(first), dst.len() - first);
        }
    }
}

/// Run the background `runviz ingest-hist` daemon reading frames out of `<ring_path>` and writing
/// compact JSON lines to `<out_jsonl>`.
#[cfg(unix)]
pub fn run_ingest_hist(ring_path: &Path, out_jsonl: &Path, parent_pid: Option<u32>) -> Result<(), String> {
    if let Some(parent) = out_jsonl.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
    }
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(ring_path)
        .map_err(|e| format!("open ring {}: {e}", ring_path.display()))?;
    let meta = file.metadata().map_err(|e| format!("stat ring: {e}"))?;
    let file_len = meta.len() as usize;
    if file_len <= RING_HEADER_SIZE {
        return Err(format!("ring file too small ({file_len} bytes)"));
    }
    let region = unix_mmap::MmapRegion::map_rw(&file, file_len)?;
    let hdr = unsafe { &*(region.as_ptr() as *const RingHeader) };
    if &hdr.magic != RING_MAGIC {
        return Err("invalid ring magic (expected RVHIST01)".into());
    }
    let cap = (hdr.capacity as usize).min(region.len() - RING_HEADER_SIZE);
    let data_ptr = unsafe { region.as_ptr().add(RING_HEADER_SIZE) as *const u8 };

    let out_f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(out_jsonl)
        .map_err(|e| format!("open {}: {e}", out_jsonl.display()))?;
    let mut writer = BufWriter::with_capacity(64 * 1024, out_f);
    let mut scratch_frame: Vec<u8> = Vec::with_capacity(512 * 1024);
    let mut scratch_vals: Vec<f32> = Vec::with_capacity(131_072);
    let mut idle_spins: u32 = 0;
    let mut last_flush = Instant::now();
    let mut dirty = false;

    loop {
        let wp = hdr.write_pos.load(Ordering::Acquire);
        let rp = hdr.read_pos.load(Ordering::Acquire);
        if rp < wp {
            idle_spins = 0;
            let avail = (wp - rp) as usize;
            if avail < 4 {
                thread::sleep(Duration::from_micros(50));
                continue;
            }
            let mut len_buf = [0_u8; 4];
            ring_read_bytes(data_ptr, cap, (rp as usize) % cap, &mut len_buf);
            let frame_len = u32::from_le_bytes(len_buf) as usize;
            if frame_len < FRAME_HEADER_SIZE || frame_len > cap {
                return Err(format!("corrupt frame_len={frame_len} (cap={cap})"));
            }
            if avail < frame_len {
                thread::sleep(Duration::from_micros(50));
                continue;
            }
            scratch_frame.resize(frame_len, 0);
            ring_read_bytes(data_ptr, cap, (rp as usize) % cap, &mut scratch_frame);
            hdr.read_pos.store(rp + (frame_len as u64), Ordering::Release);

            // Parse frame header:
            // [0..4] frame_len u32
            // [4..12] step i64
            // [12..20] wall_s f64
            // [20] dtype u8, [21] bins u8, [22] scale u8, [23] reserved u8
            // [24..26] name_len u16, [26..28] pad u16
            // [28..32] n_elems u32
            let step = i64::from_le_bytes(scratch_frame[4..12].try_into().unwrap());
            let wall_s = f64::from_le_bytes(scratch_frame[12..20].try_into().unwrap());
            let dtype = scratch_frame[20];
            let bins = scratch_frame[21] as usize;
            let scale_mode = scratch_frame[22];
            let name_len = u16::from_le_bytes(scratch_frame[24..26].try_into().unwrap()) as usize;
            let n_elems = u32::from_le_bytes(scratch_frame[28..32].try_into().unwrap()) as usize;

            let name_end = FRAME_HEADER_SIZE + name_len;
            let payload_off = (name_end + 7) & !7;
            if payload_off <= frame_len {
                let name = String::from_utf8_lossy(&scratch_frame[FRAME_HEADER_SIZE..name_end]).to_string();
                let payload = &scratch_frame[payload_off..frame_len];
                if decode_payload(payload, dtype, n_elems, &mut scratch_vals).is_ok() {
                    let rec = compute_histogram(&name, step, wall_s, &scratch_vals, bins, scale_mode);
                    let _ = writeln!(writer, "{}", rec.to_json_line());
                    dirty = true;
                }
            }
            if dirty && last_flush.elapsed() >= Duration::from_millis(150) {
                let _ = writer.flush();
                last_flush = Instant::now();
                dirty = false;
            }
        } else {
            if dirty {
                let _ = writer.flush();
                last_flush = Instant::now();
                dirty = false;
            }
            let flags = hdr.flags.load(Ordering::Acquire);
            if (flags & FLAG_EOF) != 0 {
                break;
            }
            if let Some(pid) = parent_pid {
                if !unix_mmap::pid_alive(pid) {
                    // Drain any final bytes written just before parent exit.
                    if hdr.write_pos.load(Ordering::Acquire) == hdr.read_pos.load(Ordering::Acquire) {
                        break;
                    }
                }
            }
            idle_spins = idle_spins.saturating_add(1);
            let sleep_us = if idle_spins < 20 { 100 } else { 2_000 };
            thread::sleep(Duration::from_micros(sleep_us));
        }
    }
    let _ = writer.flush();
    Ok(())
}

#[cfg(not(unix))]
pub fn run_ingest_hist(_ring_path: &Path, _out_jsonl: &Path, _parent_pid: Option<u32>) -> Result<(), String> {
    Err("mmap ring-buffer ingest is only supported on Unix/macOS/Linux".into())
}

/// Resolve a run directory or explicit `histograms.jsonl` file path.
pub fn resolve_hist_path(input: &Path) -> Result<PathBuf, String> {
    if input.is_dir() {
        let p = input.join("histograms.jsonl");
        if p.is_file() {
            return Ok(p);
        }
        return Err(format!("no histograms.jsonl found in {}", input.display()));
    }
    if input.is_file() {
        Ok(input.to_path_buf())
    } else {
        Err(format!("histogram path not found: {}", input.display()))
    }
}

/// Load and group histogram records by layer name (sorted by step, deduping exact restart seams).
pub fn load_histograms(path: &Path) -> Result<BTreeMap<String, Vec<HistRecord>>, String> {
    let p = resolve_hist_path(path)?;
    let f = File::open(&p).map_err(|e| format!("open {}: {e}", p.display()))?;
    let mut by_layer: BTreeMap<String, Vec<HistRecord>> = BTreeMap::new();
    for line in BufReader::new(f).lines() {
        let ln = line.map_err(|e| format!("read {}: {e}", p.display()))?;
        let trimmed = ln.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
            if let Some(rec) = HistRecord::from_json(&v) {
                by_layer.entry(rec.name.clone()).or_default().push(rec);
            }
        }
    }
    for recs in by_layer.values_mut() {
        // Deduplicate non-monotonic restarts (keep latest write per step) and sort ascending.
        let mut latest_by_step: BTreeMap<i64, HistRecord> = BTreeMap::new();
        for r in recs.drain(..) {
            latest_by_step.insert(r.step, r);
        }
        *recs = latest_by_step.into_values().collect();
    }
    if by_layer.is_empty() {
        return Err(format!("no valid histogram records in {}", p.display()));
    }
    Ok(by_layer)
}

/// Simple wildcard glob matcher (`*` matches any sequence) for `--layers`.
pub fn matches_glob(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0, 0);
    let (mut star_p, mut star_t) = (None, 0);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_p = Some(pi);
            star_t = ti;
            pi += 1;
        } else if let Some(sp) = star_p {
            pi = sp + 1;
            star_t += 1;
            ti = star_t;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

pub fn filter_layers(
    by_layer: &BTreeMap<String, Vec<HistRecord>>,
    patterns: &[String],
) -> BTreeMap<String, Vec<HistRecord>> {
    if patterns.is_empty() {
        return by_layer.clone();
    }
    let mut out = BTreeMap::new();
    for (name, recs) in by_layer {
        let hit = patterns.iter().any(|pat| {
            if pat.contains('*') || pat.contains('?') {
                matches_glob(pat, name)
            } else {
                name.contains(pat.as_str())
            }
        });
        if hit {
            out.insert(name.clone(), recs.clone());
        }
    }
    out
}

/// Print a compact health & distribution evolution summary table across all layers.
pub fn print_hist_summary(by_layer: &BTreeMap<String, Vec<HistRecord>>, as_json: bool) -> Result<(), String> {
    if as_json {
        let mut arr = Vec::new();
        for (name, recs) in by_layer {
            let Some(first) = recs.first() else { continue };
            let Some(last) = recs.last() else { continue };
            arr.push(json!({
                "layer": name,
                "steps": recs.len(),
                "step_first": first.step,
                "step_last": last.step,
                "rms_first": round_sig(first.rms),
                "rms_last": round_sig(last.rms),
                "zero_frac_last": round_n(last.zero_frac, 4),
                "kurt_last": round_n(last.kurt, 2),
                "p01_last": round_sig(last.p01),
                "p50_last": round_sig(last.p50),
                "p99_last": round_sig(last.p99),
                "min_last": round_sig(last.min),
                "max_last": round_sig(last.max),
                "flags": last.flags,
            }));
        }
        println!("{}", serde_json::to_string_pretty(&arr).unwrap_or_default());
        return Ok(());
    }

    println!(
        "{:<26} {:>5} {:>15} {:>7} {:>7} {:>18} {:>16} FLAGS",
        "LAYER", "PTS", "RMS (0 -> N)", "ZERO%", "KURT", "P01 .. P99", "MIN .. MAX"
    );
    println!("{}", "-".repeat(108));
    for (name, recs) in by_layer {
        let Some(first) = recs.first() else { continue };
        let Some(last) = recs.last() else { continue };
        let rms_s = format!("{}->{}", fmt_num(first.rms), fmt_num(last.rms));
        let p_s = format!("{}..{}", fmt_num(last.p01), fmt_num(last.p99));
        let mm_s = format!("{}..{}", fmt_num(last.min), fmt_num(last.max));
        let fl = if last.flags.is_empty() { "OK".into() } else { last.flags.join(",") };
        println!(
            "{:<26} {:>5} {:>15} {:>6.1}% {:>7.1} {:>18} {:>16} {}",
            name,
            recs.len(),
            rms_s,
            last.zero_frac * 100.0,
            last.kurt,
            p_s,
            mm_s,
            fl
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_and_f16_decoders_are_exact() {
        assert_eq!(bf16_to_f32(0x3f80), 1.0_f32);
        assert_eq!(bf16_to_f32(0xc000), -2.0_f32);
        assert_eq!(bf16_to_f32(0x0000), 0.0_f32);
        assert_eq!(f16_to_f32(0x3c00), 1.0_f32);
        assert_eq!(f16_to_f32(0xc000), -2.0_f32);
        assert_eq!(f16_to_f32(0x0000), 0.0_f32);
        assert!(f16_to_f32(0x7c00).is_infinite());
        assert!(f16_to_f32(0x7e00).is_nan());
        // Smallest positive f16 subnormal = 2^-24
        let sub = f16_to_f32(0x0001);
        assert!((sub - 2.0_f32.powi(-24)).abs() < 1e-12);
    }

    #[test]
    fn nice_bounds_isolates_extreme_outliers_and_preserves_zero() {
        let mut vals: Vec<f32> = (0..1000).map(|i| (i as f32) / 1000.0).collect();
        vals.push(99.0); // 1 extreme outlier
        let rec = compute_histogram("pre0.relu2", 100, 1.0, &vals, 64, SCALE_LIN);
        assert_eq!(rec.lo, 0.0);
        assert!(rec.hi <= 1.25, "expected nice hi <= 1.25, got {}", rec.hi);
        assert_eq!(rec.overflow, 1);
        assert_eq!(rec.underflow, 0);
        assert!(rec.flags.contains(&"SPIKE".to_string()));
        assert_eq!(rec.counts.iter().sum::<u32>() + rec.overflow + rec.underflow, vals.len() as u32);
    }

    #[test]
    fn dead_layer_and_nan_flags_trigger() {
        let mut vals = vec![0.0_f32; 950];
        vals.extend(vec![1.0_f32; 49]);
        vals.push(f32::NAN);
        let rec = compute_histogram("dead_layer", 50, 0.5, &vals, 32, SCALE_LIN);
        assert!(rec.flags.contains(&"DEAD".to_string()));
        assert!(rec.flags.contains(&"NAN_INF".to_string()));
        assert_eq!(rec.nan, 1);
    }

    #[cfg(unix)]
    #[test]
    fn mmap_ring_buffer_roundtrip_with_wraparound() {
        let td = std::env::temp_dir().join(format!("runviz_hist_ring_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&td);
        fs::create_dir_all(&td).unwrap();
        let ring_p = td.join("test.ring");
        let out_p = td.join("histograms.jsonl");

        // Small 4 KiB data ring so multiple frames force wrap-around!
        let cap: usize = 4096;
        let total = RING_HEADER_SIZE + cap;
        let mut buf = vec![0_u8; total];
        buf[0..8].copy_from_slice(RING_MAGIC);
        buf[8..12].copy_from_slice(&1_u32.to_le_bytes());
        buf[16..24].copy_from_slice(&(cap as u64).to_le_bytes());
        fs::write(&ring_p, &buf).unwrap();

        let rp_clone = ring_p.clone();
        let op_clone = out_p.clone();
        let handle = thread::spawn(move || run_ingest_hist(&rp_clone, &op_clone, None).unwrap());

        // Write 12 bf16 frames forcing multiple wraparounds
        let f = OpenOptions::new().read(true).write(true).open(&ring_p).unwrap();
        let region = unix_mmap::MmapRegion::map_rw(&f, total).unwrap();
        let hdr = unsafe { &*(region.as_ptr() as *const RingHeader) };
        let data = unsafe { region.as_ptr().add(RING_HEADER_SIZE) };

        for s in 0..12_i64 {
            let name = format!("core{}.act", s % 2);
            let nb = name.as_bytes();
            let n_elems = 400_usize;
            let payload_off = (FRAME_HEADER_SIZE + nb.len() + 7) & !7;
            let frame_len = (payload_off + n_elems * 2 + 7) & !7;
            let mut frame = vec![0_u8; frame_len];
            frame[0..4].copy_from_slice(&(frame_len as u32).to_le_bytes());
            frame[4..12].copy_from_slice(&(s * 10).to_le_bytes());
            frame[12..20].copy_from_slice(&(s as f64 * 0.5).to_le_bytes());
            frame[20] = DTYPE_BF16;
            frame[21] = 32;
            frame[22] = SCALE_LIN;
            frame[24..26].copy_from_slice(&(nb.len() as u16).to_le_bytes());
            frame[28..32].copy_from_slice(&(n_elems as u32).to_le_bytes());
            frame[FRAME_HEADER_SIZE..FRAME_HEADER_SIZE + nb.len()].copy_from_slice(nb);
            for k in 0..n_elems {
                let fv = ((k as f32) / 200.0 - 1.0) * (1.0 + s as f32 * 0.1);
                let b16 = (fv.to_bits() >> 16) as u16;
                frame[payload_off + k * 2..payload_off + k * 2 + 2].copy_from_slice(&b16.to_le_bytes());
            }

            loop {
                let wp = hdr.write_pos.load(Ordering::Acquire);
                let rp = hdr.read_pos.load(Ordering::Acquire);
                if (wp - rp) as usize + frame_len <= cap {
                    let off = (wp as usize) % cap;
                    let first = frame_len.min(cap - off);
                    unsafe {
                        std::ptr::copy_nonoverlapping(frame.as_ptr(), data.add(off), first);
                        if first < frame_len {
                            std::ptr::copy_nonoverlapping(frame.as_ptr().add(first), data, frame_len - first);
                        }
                    }
                    hdr.write_pos.store(wp + frame_len as u64, Ordering::Release);
                    break;
                }
                thread::sleep(Duration::from_micros(100));
            }
        }
        hdr.flags.fetch_or(FLAG_EOF, Ordering::Release);
        handle.join().unwrap();

        let loaded = load_histograms(&out_p).unwrap();
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded["core0.act"].len(), 6);
        assert_eq!(loaded["core1.act"].len(), 6);
        let _ = fs::remove_dir_all(&td);
    }
}

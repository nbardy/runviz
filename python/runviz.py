"""Minimal zero-dependency non-blocking telemetry & tensor histogram logger for `runviz`.

All file I/O (and optional gzip compression) runs on a background writer thread so
`run.log(...)` never blocks the training loop (~2 us main-thread cost).

Tensor histograms (`run.hist`, `run.hist_model`, `run.attach_activation_hooks`):
- For CUDA tensors, copies straight from GPU to a reusable pinned CPU byte buffer on a
  dedicated side CUDA stream (`non_blocking=True` + `torch.cuda.Event()`, ZERO main-thread
  GPU sync!).
- A background feeder thread waits on the CUDA event and streams raw `f32`/`f16`/`bf16`
  bytes into a shared POSIX `mmap` ring buffer (`.runviz_hist.ring`) consumed out-of-process
  by `runviz ingest-hist` (Rust — zero GIL contention, Wilkinson 1-2-5 nice bounds & bins,
  exact quantiles, kurtosis, zero-fraction, and health flags -> `histograms.jsonl`).
- Automatically falls back to pure-Python/NumPy histogramming if the `runviz` binary is
  not available on PATH.

Usage:
    import runviz
    run = runviz.init("runs/exp1", config={"lr": 0.02}, resume_from="runs/exp0")
    run.log({"loss": 0.81, "bpk": 7.82}, step=step)
    run.hist("act/pre0_ffn", hidden_states, step=step)
    run.hist_model(model, step=step, weights=True, grads=False)
    hooks = run.attach_activation_hooks(model, every_n_steps=100)
    run.media("sheet", "contact_sheet.webp", step=step)
    run.finish()
"""

from __future__ import annotations

import atexit
import fnmatch
import gzip
import json
import math
import mmap
import os
from pathlib import Path
import platform
import queue
import re
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
from typing import Any, Callable


_RING_MAGIC = b"RVHIST01"
_RING_HEADER_SIZE = 64
_FRAME_HEADER_STRUCT = struct.Struct("<IqdBBBBHHI")
_RING_FLAG_EOF = 1

_DTYPE_F32 = 0
_DTYPE_F16 = 1
_DTYPE_BF16 = 2

_SCALE_LIN = 0
_SCALE_SYMLOG = 1


def _cmd_out(cmd: list[str], timeout: float = 2.0) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return r.stdout.strip() if r.returncode == 0 else ""
    except Exception:
        return ""


def _find_runviz_bin() -> str | None:
    env_bin = os.environ.get("RUNVIZ_BIN")
    if env_bin and os.path.isfile(env_bin) and os.access(env_bin, os.X_OK):
        return env_bin
    found = shutil.which("runviz")
    if found:
        return found
    for cand in (
        Path.home() / ".local" / "bin" / "runviz",
        Path(__file__).resolve().parent.parent / "target" / "release" / "runviz",
        Path(__file__).resolve().parent.parent / "target" / "debug" / "runviz",
    ):
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def _probe_hardware() -> dict[str, Any]:
    hw: dict[str, Any] = {
        "host": socket.gethostname(),
        "os": platform.system(),
        "arch": platform.machine(),
        "cpu_cores": os.cpu_count() or 0,
    }
    smi = _cmd_out(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"])
    if smi:
        gpus = []
        for ln in smi.splitlines():
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) >= 2:
                gpus.append({"name": parts[0], "vram_mib": int(float(parts[1])), "driver": parts[2] if len(parts) > 2 else ""})
        if gpus:
            hw["gpu_count"] = len(gpus)
            hw["gpu"] = gpus[0]["name"]
            hw["gpu_vram_gib"] = round(gpus[0]["vram_mib"] / 1024.0, 1)
            hw["gpus"] = gpus
            return hw
    if platform.system() == "Darwin":
        chip = _cmd_out(["sysctl", "-n", "machdep.cpu.brand_string"])
        mem_b = _cmd_out(["sysctl", "-n", "hw.memsize"])
        if chip:
            hw["gpu"] = chip
        if mem_b.isdigit():
            hw["ram_gib"] = round(int(mem_b) / (1024.0**3), 1)
    return hw


def _probe_git() -> dict[str, Any]:
    sha = _cmd_out(["git", "rev-parse", "--short", "HEAD"])
    if not sha:
        return {}
    dirty = bool(_cmd_out(["git", "status", "--porcelain"]))
    return {"sha": sha, "dirty": dirty}


def _nice_step(span: float, target_ticks: int = 8) -> float:
    if not math.isfinite(span) or span <= 0.0:
        return 1.0
    rough = span / max(target_ticks, 1)
    exp = math.floor(math.log10(rough))
    base = 10.0**exp
    frac = rough / base
    nice = 1.0 if frac <= 1.25 else (2.0 if frac <= 2.5 else (5.0 if frac <= 6.5 else 10.0))
    return nice * base


def _nice_bounds(lo: float, hi: float) -> tuple[float, float]:
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return (-1.0, 1.0)
    if hi <= lo:
        pad = max(abs(lo) * 0.1, 1e-3)
        lo -= pad
        hi += pad
    step = _nice_step(hi - lo, 8)
    nlo = math.floor(lo / step) * step
    nhi = math.ceil(hi / step) * step
    if nhi <= nlo:
        nhi = nlo + step
    return (0.0 if abs(nlo) < step * 1e-6 else nlo, 0.0 if abs(nhi) < step * 1e-6 else nhi)


def _py_fallback_histogram(
    name: str,
    step: int,
    wall_s: float,
    raw_bytes: bytes | memoryview,
    dtype_code: int,
    n_elems: int,
    bins: int,
    scale_code: int,
) -> dict[str, Any]:
    """Fast vectorized NumPy (with stdlib fallback) matching Rust `compute_histogram` schema."""
    bins = max(8, min(128, int(bins)))
    use_sym = scale_code == _SCALE_SYMLOG
    try:
        import numpy as np

        if dtype_code == _DTYPE_F32:
            arr = np.frombuffer(raw_bytes, dtype="<f4", count=n_elems).astype(np.float64, copy=False)
        elif dtype_code == _DTYPE_BF16:
            u16 = np.frombuffer(raw_bytes, dtype="<u2", count=n_elems)
            u32 = u16.astype(np.uint32) << np.uint32(16)
            arr = u32.view("<f4").astype(np.float64, copy=False)
        else:  # f16
            arr = np.frombuffer(raw_bytes, dtype="<f2", count=n_elems).astype(np.float64, copy=False)

        n_total = int(arr.size)
        nan_cnt = int(np.isnan(arr).sum())
        inf_cnt = int(np.isinf(arr).sum())
        finite = arr[np.isfinite(arr)]
        nf = int(finite.size)
        if nf == 0:
            return {
                "step": step, "wall_s": round(wall_s, 4), "name": name,
                "scale": "symlog" if use_sym else "lin",
                "linthresh": 1e-3, "n": n_total, "nan": nan_cnt, "inf": inf_cnt,
                "zero_frac": 0.0, "mean": 0.0, "std": 0.0, "rms": 0.0, "skew": 0.0, "kurt": 0.0,
                "min": 0.0, "max": 0.0, "p001": 0.0, "p01": 0.0, "p05": 0.0, "p10": 0.0,
                "p25": 0.0, "p50": 0.0, "p75": 0.0, "p90": 0.0, "p95": 0.0, "p99": 0.0, "p999": 0.0,
                "lo": -1.0, "hi": 1.0, "bins": bins, "counts": [0] * bins, "underflow": 0, "overflow": 0,
                "flags": ["NAN_INF"] if (nan_cnt or inf_cnt) else ["EMPTY"],
            }

        zero_frac = float((np.abs(finite) < 1e-7).mean())
        mean = float(finite.mean())
        rms = float(np.sqrt(np.mean(finite * finite)))
        d = finite - mean
        d2 = d * d
        var = max(float(d2.mean()), 0.0)
        std = math.sqrt(var)
        if std > 1e-12:
            skew = float((d2 * d).mean()) / (std * std * std)
            kurt = float((d2 * d2).mean()) / (var * var) - 3.0
        else:
            skew, kurt = 0.0, 0.0

        qs = np.quantile(finite, [0.0, 0.001, 0.005, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.995, 0.999, 1.0])
        min_v, p001, p005, p01, p05, p10, p25, p50, p75, p90, p95, p99, p995, p999, max_v = [float(x) for x in qs]

        core_span = max(p995 - p005, 1e-12)
        raw_lo, raw_hi = (min_v, max_v) if (max_v - min_v) <= core_span * 1.35 else (p005, p995)
        lo, hi = _nice_bounds(raw_lo, raw_hi)
        if raw_lo >= 0.0 and lo < 0.0:
            lo = 0.0
        if raw_hi <= 0.0 and hi > 0.0:
            hi = 0.0

        linthresh = max(std * 0.1, 1e-4)
        underflow = int((finite < lo).sum())
        overflow = int((finite > hi).sum())
        in_rng = finite[(finite >= lo) & (finite <= hi)]
        if use_sym:
            t_lo = math.copysign(math.log1p(abs(lo) / linthresh), lo)
            t_hi = math.copysign(math.log1p(abs(hi) / linthresh), hi)
            tv = np.sign(in_rng) * np.log1p(np.abs(in_rng) / linthresh)
            counts_arr, _ = np.histogram(tv, bins=bins, range=(t_lo, t_hi))
        else:
            counts_arr, _ = np.histogram(in_rng, bins=bins, range=(lo, hi))
        counts = [int(c) for c in counts_arr]

        max_abs = max(abs(min_v), abs(max_v))
        crest = (max_abs / rms) if rms > 1e-9 else 0.0
        lo_name = name.lower()
        relu_like = (
            any(k in lo_name for k in ("relu", "gelu2", "silu2"))
            or (min_v >= -1e-6 and zero_frac >= 0.20 and skew > 1.8)
        )
        flags: list[str] = []
        if nan_cnt > 0 or inf_cnt > 0:
            flags.append("NAN_INF")
        if zero_frac > 0.85:
            flags.append("DEAD")
        if std < 1e-5:
            flags.append("COLLAPSE")
        if "logit" in lo_name:
            if max_abs > 28.0 or kurt > 40.0:
                flags.append("SPIKE")
            if std > 1e-9 and abs(mean) > 4.5 * std:
                flags.append("SHIFT")
        elif relu_like:
            if kurt > 120.0 or crest > 35.0:
                flags.append("SPIKE")
        else:
            if kurt > 25.0 or crest > 15.0:
                flags.append("SPIKE")
            elif kurt > 10.0 or crest > 8.0:
                flags.append("OUTLIER")
            if std > 1e-9 and abs(mean) > 3.0 * std:
                flags.append("DRIFT")

        return {
            "step": step, "wall_s": round(wall_s, 4), "name": name,
            "scale": "symlog" if use_sym else "lin", "linthresh": linthresh,
            "n": n_total, "nan": nan_cnt, "inf": inf_cnt, "zero_frac": round(zero_frac, 5),
            "mean": mean, "std": std, "rms": rms, "skew": round(skew, 4), "kurt": round(kurt, 4),
            "min": min_v, "max": max_v,
            "p001": p001, "p01": p01, "p05": p05, "p10": p10, "p25": p25, "p50": p50,
            "p75": p75, "p90": p90, "p95": p95, "p99": p99, "p999": p999,
            "lo": lo, "hi": hi, "bins": bins, "counts": counts,
            "underflow": underflow, "overflow": overflow, "flags": flags,
        }
    except ImportError:
        pass

    import array

    vals: list[float] = []
    if dtype_code == _DTYPE_F32:
        arr = array.array("f")
        arr.frombytes(bytes(raw_bytes[: n_elems * 4]))
        vals = list(arr)
    elif dtype_code == _DTYPE_BF16:
        u16 = array.array("H")
        u16.frombytes(bytes(raw_bytes[: n_elems * 2]))
        u32 = array.array("I", (x << 16 for x in u16))
        f32 = array.array("f")
        f32.frombytes(u32.tobytes())
        vals = list(f32)
    else:  # f16
        vals = [struct.unpack_from("<e", raw_bytes, i * 2)[0] for i in range(n_elems)]

    nan_cnt = 0
    inf_cnt = 0
    zero_cnt = 0
    finite: list[float] = []
    for v in vals:
        if math.isnan(v):
            nan_cnt += 1
        elif math.isinf(v):
            inf_cnt += 1
        else:
            if abs(v) <= 1e-7:
                zero_cnt += 1
            finite.append(v)

    n_total = len(vals)
    if not finite:
        return {
            "step": step, "wall_s": round(wall_s, 4), "name": name,
            "scale": "symlog" if use_sym else "lin",
            "linthresh": 1e-3, "n": n_total, "nan": nan_cnt, "inf": inf_cnt,
            "zero_frac": 0.0, "mean": 0.0, "std": 0.0, "rms": 0.0, "skew": 0.0, "kurt": 0.0,
            "min": 0.0, "max": 0.0, "p001": 0.0, "p01": 0.0, "p05": 0.0, "p10": 0.0,
            "p25": 0.0, "p50": 0.0, "p75": 0.0, "p90": 0.0, "p95": 0.0, "p99": 0.0, "p999": 0.0,
            "lo": -1.0, "hi": 1.0, "bins": bins, "counts": [0] * bins, "underflow": 0, "overflow": 0,
            "flags": ["NAN_INF"] if (nan_cnt or inf_cnt) else ["EMPTY"],
        }

    nf = len(finite)
    mean = sum(finite) / nf
    rms = math.sqrt(sum(v * v for v in finite) / nf)
    m2 = sum((v - mean) ** 2 for v in finite) / nf
    std = math.sqrt(max(m2, 0.0))
    if std > 1e-12:
        skew = sum(((v - mean) / std) ** 3 for v in finite) / nf
        kurt = sum(((v - mean) / std) ** 4 for v in finite) / nf - 3.0
    else:
        skew = 0.0
        kurt = 0.0
    finite.sort()

    def q(p: float) -> float:
        idx = p * (nf - 1)
        lo_i = int(math.floor(idx))
        hi_i = min(lo_i + 1, nf - 1)
        return finite[lo_i] * (1.0 - (idx - lo_i)) + finite[hi_i] * (idx - lo_i)

    p001, p01, p05, p10, p25, p50, p75, p90, p95, p99, p999 = (
        q(0.001), q(0.01), q(0.05), q(0.10), q(0.25), q(0.50), q(0.75), q(0.90), q(0.95), q(0.99), q(0.999)
    )
    min_v, max_v = finite[0], finite[-1]
    c_lo, c_hi = q(0.005), q(0.995)
    lo, hi = _nice_bounds(min_v, max_v) if (c_hi - c_lo) < 1e-12 else _nice_bounds(c_lo, c_hi)
    if lo < 0.0 < hi and abs(lo + hi) < 0.15 * (hi - lo):
        m = max(abs(lo), abs(hi))
        lo, hi = -m, m

    linthresh = max(std * 0.25, 1e-3)
    sym = lambda x: math.copysign(math.asinh(abs(x) / linthresh), x)
    t_lo = sym(lo) if use_sym else lo
    t_hi = sym(hi) if use_sym else hi
    inv_span = bins / max(t_hi - t_lo, 1e-12)
    counts = [0] * bins
    underflow = 0
    overflow = 0
    for v in finite:
        if v < lo:
            underflow += 1
        elif v > hi:
            overflow += 1
        else:
            tv = sym(v) if use_sym else v
            b = max(0, min(bins - 1, int(math.floor((tv - t_lo) * inv_span))))
            counts[b] += 1

    zero_frac = zero_cnt / nf
    flags = []
    if nan_cnt > 0 or inf_cnt > 0:
        flags.append("NAN_INF")
    if zero_frac > 0.85:
        flags.append("DEAD")
    if kurt > 25.0 or (rms > 1e-9 and max(abs(min_v), abs(max_v)) > 20.0 * rms):
        flags.append("SPIKE")
    if std < 1e-5:
        flags.append("COLLAPSE")
    if std > 1e-9 and abs(mean) > 3.0 * std:
        flags.append("DRIFT")

    return {
        "step": step, "wall_s": round(wall_s, 4), "name": name,
        "scale": "symlog" if use_sym else "lin", "linthresh": linthresh,
        "n": n_total, "nan": nan_cnt, "inf": inf_cnt, "zero_frac": round(zero_frac, 5),
        "mean": mean, "std": std, "rms": rms, "skew": round(skew, 4), "kurt": round(kurt, 4),
        "min": min_v, "max": max_v,
        "p001": p001, "p01": p01, "p05": p05, "p10": p10, "p25": p25, "p50": p50,
        "p75": p75, "p90": p90, "p95": p95, "p99": p99, "p999": p999,
        "lo": lo, "hi": hi, "bins": bins, "counts": counts,
        "underflow": underflow, "overflow": overflow, "flags": flags,
    }


class _HistRingClient:
    """Off-thread async GPU -> pinned CPU -> POSIX mmap ring buffer -> Rust `ingest-hist`.

    Zero GPU synchronization on the main training thread.
    """

    def __init__(
        self,
        run_dir: Path,
        *,
        out_jsonl: Path | None = None,
        ring_bytes: int = 32 * 1024 * 1024,
        max_queue: int = 256,
    ):
        self.run_dir = run_dir
        self.out_jsonl = Path(out_jsonl) if out_jsonl is not None else (run_dir / "histograms.jsonl")
        self.ring_path = run_dir / ".runviz_hist.ring"
        self.capacity = max(4 * 1024 * 1024, (int(ring_bytes) // 8) * 8)
        self._closed = False
        self.dropped = 0
        self._q: queue.Queue[tuple[Any, ...] | None] = queue.Queue(maxsize=max_queue)
        self._flush_lock = threading.Lock()
        self._pending = 0
        self._idle_cond = threading.Condition(self._flush_lock)

        # Reusable pinned CPU byte buffer pool keyed by power-of-2 bucket size (for CUDA non_blocking DMA).
        self._pool_lock = threading.Lock()
        self._pinned_pool: dict[int, list[Any]] = {}
        self._copy_streams: dict[int, Any] = {}

        self._ring_file: Any = None
        self._mm: mmap.mmap | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._write_pos = 0
        self._use_rust = False

        bin_path = _find_runviz_bin()
        if bin_path is not None and os.name == "posix":
            try:
                self._init_mmap_and_daemon(bin_path)
                self._use_rust = True
            except Exception:
                self._cleanup_mmap()
                self._use_rust = False

        self._thread = threading.Thread(target=self._feeder_loop, daemon=True, name="runviz-hist-feeder")
        self._thread.start()

    def _init_mmap_and_daemon(self, bin_path: str) -> None:
        total_len = _RING_HEADER_SIZE + self.capacity
        f = open(self.ring_path, "w+b")
        f.truncate(total_len)
        mm = mmap.mmap(f.fileno(), total_len, access=mmap.ACCESS_WRITE)
        # Header: magic(8s), version(u32), flags(u32), capacity(u64), write_pos(u64), read_pos(u64), dropped(u64), reserved(16s)
        mm[0:48] = struct.pack("<8sIIQQQQ", _RING_MAGIC, 1, 0, self.capacity, 0, 0, 0)
        mm[48:64] = b"\x00" * 16
        self._ring_file = f
        self._mm = mm
        self._proc = subprocess.Popen(
            [bin_path, "ingest-hist", str(self.ring_path), str(self.out_jsonl), "--parent-pid", str(os.getpid())],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def _cleanup_mmap(self) -> None:
        if self._mm is not None:
            try:
                self._mm.close()
            except Exception:
                pass
            self._mm = None
        if self._ring_file is not None:
            try:
                self._ring_file.close()
            except Exception:
                pass
            self._ring_file = None

    def _acquire_pinned(self, n_bytes: int, torch_mod: Any) -> tuple[int, Any]:
        bucket = 1 << max(12, (n_bytes - 1).bit_length())
        with self._pool_lock:
            lst = self._pinned_pool.get(bucket)
            if lst:
                return bucket, lst.pop()
        return bucket, torch_mod.empty(bucket, dtype=torch_mod.uint8, pin_memory=True)

    def _release_pinned(self, bucket: int, buf: Any) -> None:
        with self._pool_lock:
            lst = self._pinned_pool.setdefault(bucket, [])
            if len(lst) < 16:
                lst.append(buf)

    def _get_copy_stream(self, dev_idx: int, torch_mod: Any) -> Any:
        st = self._copy_streams.get(dev_idx)
        if st is None:
            st = torch_mod.cuda.Stream(device=dev_idx)
            self._copy_streams[dev_idx] = st
        return st

    def submit(
        self,
        name: str,
        tensor: Any,
        *,
        step: int,
        wall_s: float,
        bins: int = 64,
        max_elems: int = 131_072,
        scale: str = "lin",
        dtype: str | None = None,
    ) -> bool:
        """Capture tensor off the main thread with zero CUDA sync. Returns False if dropped."""
        if self._closed:
            return False
        scale_code = _SCALE_SYMLOG if str(scale).lower() in ("symlog", "log") else _SCALE_LIN
        bins_clamped = max(8, min(128, int(bins)))
        max_elems = max(16, int(max_elems))

        # Fast-path: PyTorch Tensor (CUDA / MPS / CPU)
        if hasattr(tensor, "detach") and hasattr(tensor, "numel") and hasattr(tensor, "view"):
            import torch

            t = tensor.detach().reshape(-1)
            n = int(t.numel())
            if n == 0:
                return False
            if n > max_elems:
                # Odd stride is coprime to all powers of 2 (e.g. d_model=2048), preventing channel aliasing!
                stride = max(1, n // max_elems) | 1
                t = t[::stride][:max_elems]
                n = int(t.numel())

            if t.dtype == torch.float32:
                dtype_code, elem_bytes = _DTYPE_F32, 4
            elif t.dtype == torch.float16:
                dtype_code, elem_bytes = _DTYPE_F16, 2
            elif t.dtype == torch.bfloat16:
                dtype_code, elem_bytes = _DTYPE_BF16, 2
            else:
                t = t.float()
                dtype_code, elem_bytes = _DTYPE_F32, 4

            if not t.is_contiguous():
                t = t.contiguous()
            n_bytes = n * elem_bytes

            if t.is_cuda:
                dev_idx = t.device.index or 0
                cstream = self._get_copy_stream(dev_idx, torch)
                cur_stream = torch.cuda.current_stream(dev_idx)
                bucket, pinned = self._acquire_pinned(n_bytes, torch)
                with torch.cuda.stream(cstream):
                    cstream.wait_stream(cur_stream)
                    src_u8 = t.view(torch.uint8)
                    pinned[:n_bytes].copy_(src_u8, non_blocking=True)
                    t.record_stream(cstream)
                    ev = torch.cuda.Event()
                    ev.record(cstream)
                item = (name, step, wall_s, dtype_code, bins_clamped, scale_code, n, n_bytes, bucket, pinned, ev)
            else:
                # CPU or MPS tensor -> contiguous CPU byte view
                t_cpu = t.cpu() if t.device.type != "cpu" else t
                raw_bytes = bytes(t_cpu.view(torch.uint8).numpy().tobytes())
                item = (name, step, wall_s, dtype_code, bins_clamped, scale_code, n, n_bytes, 0, raw_bytes, None)

        else:
            # NumPy array / buffer / Python sequence
            try:
                import numpy as np

                arr = np.asarray(tensor).reshape(-1)
                n = int(arr.size)
                if n == 0:
                    return False
                if n > max_elems:
                    stride = max(1, n // max_elems) | 1
                    arr = arr[::stride][:max_elems]
                    n = int(arr.size)
                if dtype == "bf16" and arr.dtype == np.uint16:
                    dtype_code, elem_bytes = _DTYPE_BF16, 2
                    arr = np.ascontiguousarray(arr, dtype="<u2")
                elif arr.dtype == np.float16:
                    dtype_code, elem_bytes = _DTYPE_F16, 2
                    arr = np.ascontiguousarray(arr, dtype="<f2")
                else:
                    dtype_code, elem_bytes = _DTYPE_F32, 4
                    arr = np.ascontiguousarray(arr, dtype="<f4")
                raw_bytes = arr.tobytes()
                n_bytes = n * elem_bytes
            except ImportError:
                import array

                seq = list(tensor)
                n = len(seq)
                if n == 0:
                    return False
                if n > max_elems:
                    stride = max(1, n // max_elems) | 1
                    seq = seq[::stride][:max_elems]
                    n = len(seq)
                raw_bytes = array.array("f", (float(x) for x in seq)).tobytes()
                dtype_code = _DTYPE_F32
                n_bytes = n * 4
            item = (name, step, wall_s, dtype_code, bins_clamped, scale_code, n, n_bytes, 0, raw_bytes, None)

        try:
            with self._flush_lock:
                self._pending += 1
            self._q.put_nowait(item)
            return True
        except queue.Full:
            with self._flush_lock:
                self._pending = max(0, self._pending - 1)
                if self._pending == 0:
                    self._idle_cond.notify_all()
            self.dropped += 1
            return False

    def _ring_write_frame(self, frame: bytes) -> bool:
        mm = self._mm
        if mm is None:
            return False
        flen = len(frame)
        if flen >= self.capacity - 64:
            self.dropped += 1
            return False

        # Bounded backpressure wait if Rust daemon is briefly catching up
        deadline = time.monotonic() + 2.0
        while True:
            rp = struct.unpack_from("<Q", mm, 32)[0]
            used = self._write_pos - rp
            if self.capacity - used > flen:
                break
            if time.monotonic() > deadline:
                self.dropped += 1
                struct.pack_into("<Q", mm, 40, self.dropped)
                return False
            time.sleep(0.0005)

        off = self._write_pos % self.capacity
        first = min(flen, self.capacity - off)
        base = _RING_HEADER_SIZE
        mm[base + off : base + off + first] = frame[:first]
        if first < flen:
            mm[base : base + (flen - first)] = frame[first:]
        self._write_pos += flen
        # Publish write_pos AFTER frame bytes are written.
        struct.pack_into("<Q", mm, 24, self._write_pos)
        return True

    def _feeder_loop(self) -> None:
        fallback_fh = None
        try:
            while True:
                item = self._q.get()
                if item is None:
                    break
                name, step, wall_s, dtype_code, bins, scale_code, n_elems, n_bytes, bucket, buf, ev = item
                if ev is not None:
                    ev.synchronize()
                    raw_view: bytes | memoryview = memoryview(buf.numpy())[:n_bytes]
                else:
                    raw_view = buf

                if self._use_rust and self._mm is not None:
                    name_b = name.encode("utf-8")[:4096]
                    name_end = 32 + len(name_b)
                    payload_off = (name_end + 7) & ~7
                    pad_mid = payload_off - name_end
                    raw_end = payload_off + n_bytes
                    frame_len = (raw_end + 7) & ~7
                    pad_end = frame_len - raw_end
                    hdr = _FRAME_HEADER_STRUCT.pack(
                        frame_len,
                        int(step),
                        float(wall_s),
                        dtype_code,
                        bins,
                        scale_code,
                        0,
                        len(name_b),
                        0,
                        n_elems,
                    )
                    frame = b"".join((hdr, name_b, b"\x00" * pad_mid, bytes(raw_view), b"\x00" * pad_end))
                    self._ring_write_frame(frame)
                else:
                    rec = _py_fallback_histogram(name, step, wall_s, raw_view, dtype_code, n_elems, bins, scale_code)
                    if fallback_fh is None:
                        fallback_fh = self.out_jsonl.open("a", encoding="utf-8")
                    fallback_fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
                    fallback_fh.flush()

                if bucket and buf is not None:
                    self._release_pinned(bucket, buf)
                with self._flush_lock:
                    self._pending = max(0, self._pending - 1)
                    if self._pending == 0:
                        self._idle_cond.notify_all()
        finally:
            if fallback_fh is not None:
                fallback_fh.close()

    def flush(self, timeout: float = 10.0) -> None:
        """Wait until all currently enqueued tensors are written (to mmap ring or JSONL)."""
        deadline = time.monotonic() + max(0.05, float(timeout))
        with self._flush_lock:
            while self._pending > 0:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    break
                self._idle_cond.wait(timeout=rem)
        if self._mm is not None:
            while time.monotonic() < deadline:
                rp = struct.unpack_from("<Q", self._mm, 32)[0]
                if rp >= self._write_pos:
                    break
                time.sleep(0.002)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._q.put(None, timeout=5.0)
        except Exception:
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=15.0)
        if self._mm is not None:
            try:
                struct.pack_into("<I", self._mm, 12, _RING_FLAG_EOF)
            except Exception:
                pass
        if self._proc is not None:
            try:
                self._proc.wait(timeout=15.0)
            except Exception:
                self._proc.kill()
            self._proc = None
        self._cleanup_mmap()
        try:
            if self.ring_path.exists():
                self.ring_path.unlink()
        except Exception:
            pass


class ActivationHookGroup:
    """Handle returned by `run.attach_activation_hooks(...)`; call `.remove()` to detach."""

    def __init__(self, handles: list[Any], enabled_box: list[bool]):
        self._handles = handles
        self._enabled = enabled_box

    def set_enabled(self, enabled: bool) -> None:
        self._enabled[0] = bool(enabled)

    def remove(self) -> None:
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles.clear()


class Run:
    def __init__(
        self,
        dir: str | Path,
        config: dict[str, Any] | None = None,
        *,
        resume_from: str | Path | None = None,
        compress: bool = False,
        hist_ring_bytes: int = 32 * 1024 * 1024,
        hist_jsonl: str | Path | None = None,
    ):
        self.dir = Path(dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.t0 = time.monotonic()
        self.t_prev = self.t0
        self.step = 0
        self._closed = False
        self._compress = bool(compress)
        self._hist_ring_bytes = int(hist_ring_bytes)
        self._hist_jsonl = Path(hist_jsonl) if hist_jsonl is not None else None
        self._hist_client: _HistRingClient | None = None
        self._hist_lock = threading.Lock()
        self._media_q: queue.Queue[tuple[Any, ...] | None] | None = None
        self._media_thread: threading.Thread | None = None
        self._media_lock = threading.Lock()
        self._log_path = self.dir / ("log.jsonl.gz" if self._compress else "log.jsonl")
        self._q: queue.SimpleQueue[dict[str, Any] | None] = queue.SimpleQueue()

        # Offload hardware/git probe + meta.json + batched JSONL/gzip writes off the main thread.
        self._thread = threading.Thread(
            target=self._worker,
            args=(config or {}, str(resume_from) if resume_from is not None else None, round(time.time(), 3)),
            daemon=True,
            name="runviz-writer",
        )
        self._thread.start()
        atexit.register(self.finish)

    def _get_hist_client(self) -> _HistRingClient:
        c = self._hist_client
        if c is not None:
            return c
        with self._hist_lock:
            if self._hist_client is None:
                self._hist_client = _HistRingClient(
                    self.dir, out_jsonl=self._hist_jsonl, ring_bytes=self._hist_ring_bytes
                )
            return self._hist_client

    def flush_hist(self, timeout: float = 10.0) -> None:
        if self._hist_client is not None:
            self._hist_client.flush(timeout=timeout)

    def _worker(self, config: dict[str, Any], resume_from: str | None, started_clock_s: float) -> None:
        meta: dict[str, Any] = {
            "started_clock_s": started_clock_s,
            "config": config,
            "hardware": _probe_hardware(),
        }
        git_info = _probe_git()
        if git_info:
            meta["git"] = git_info
        if resume_from is not None:
            meta["resume_from"] = resume_from
        (self.dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

        opener = (lambda p: gzip.open(p, "at", encoding="utf-8", compresslevel=3)) if self._compress else (lambda p: p.open("a", encoding="utf-8"))
        with opener(self._log_path) as fh:
            while True:
                item = self._q.get()
                if item is None:
                    break
                # Drain any queued items in one batch before flushing so NFS/FUSE stays fast.
                batch = [item]
                done = False
                while True:
                    try:
                        nxt = self._q.get_nowait()
                    except queue.Empty:
                        break
                    if nxt is None:
                        done = True
                        break
                    batch.append(nxt)
                fh.write("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in batch))
                fh.flush()
                if done:
                    break

    def log(self, metrics: dict[str, Any], *, step: int | None = None) -> None:
        now = time.monotonic()
        self.step = self.step + 1 if step is None else int(step)
        rec = {
            "step": self.step,
            "wall_s": round(now - self.t0, 4),
            "dt_s": round(now - self.t_prev, 4),
            "clock_s": round(time.time(), 3),
            **metrics,
        }
        self.t_prev = now
        self._q.put_nowait(rec)

    def hist(
        self,
        name: str,
        tensor: Any,
        *,
        step: int | None = None,
        bins: int = 64,
        max_elems: int = 131_072,
        scale: str = "lin",
        dtype: str | None = None,
    ) -> bool:
        """Non-blocking tensor histogram (CUDA -> pinned CPU -> mmap ring -> Rust ingest)."""
        if self._closed:
            return False
        s = self.step if step is None else int(step)
        wall_s = time.monotonic() - self.t0
        return self._get_hist_client().submit(
            name,
            tensor,
            step=s,
            wall_s=wall_s,
            bins=bins,
            max_elems=max_elems,
            scale=scale,
            dtype=dtype,
        )

    def hist_model(
        self,
        model: Any,
        *,
        step: int | None = None,
        weights: bool = True,
        grads: bool = False,
        layer_filter: str | list[str] | Callable[[str], bool] | None = None,
        min_numel: int = 64,
        bins: int = 64,
        max_elems: int = 131_072,
        scale: str = "lin",
    ) -> int:
        """Snapshot all matching parameter weights and/or gradients asynchronously."""
        s = self.step if step is None else int(step)
        wall_s = time.monotonic() - self.t0
        client = self._get_hist_client()
        count = 0
        for pname, param in model.named_parameters():
            if int(param.numel()) < min_numel:
                continue
            if not _match_layer_filter(pname, layer_filter):
                continue
            if weights:
                if client.submit(f"w/{pname}", param, step=s, wall_s=wall_s, bins=bins, max_elems=max_elems, scale=scale):
                    count += 1
            if grads and param.grad is not None:
                if client.submit(f"g/{pname}", param.grad, step=s, wall_s=wall_s, bins=bins, max_elems=max_elems, scale=scale):
                    count += 1
        return count

    def attach_activation_hooks(
        self,
        model: Any,
        *,
        every_n_steps: int = 100,
        layer_filter: str | list[str] | Callable[[str], bool] | None = None,
        leaf_only: bool = True,
        bins: int = 64,
        max_elems: int = 131_072,
        scale: str = "lin",
        step_fn: Callable[[], int] | None = None,
    ) -> ActivationHookGroup:
        """Attach lightweight forward hooks that async-capture layer output activations every N steps."""
        enabled = [True]
        last_step_seen: dict[str, int] = {}
        handles: list[Any] = []
        every = max(1, int(every_n_steps))

        for mname, mod in model.named_modules():
            if not mname:
                continue
            if leaf_only and any(True for _ in mod.children()):
                continue
            if not _match_layer_filter(mname, layer_filter):
                continue

            def _make_hook(layer_name: str) -> Callable[..., None]:
                def _hook(_mod: Any, _inp: Any, out: Any) -> None:
                    if not enabled[0] or self._closed:
                        return
                    cur_step = int(step_fn()) if step_fn is not None else self.step
                    if cur_step % every != 0:
                        return
                    if last_step_seen.get(layer_name) == cur_step:
                        return
                    last_step_seen[layer_name] = cur_step
                    ten = out[0] if isinstance(out, (tuple, list)) and len(out) > 0 else out
                    if hasattr(ten, "detach") and hasattr(ten, "numel") and int(ten.numel()) > 0:
                        self.hist(
                            f"act/{layer_name}",
                            ten,
                            step=cur_step,
                            bins=bins,
                            max_elems=max_elems,
                            scale=scale,
                        )
                return _hook

            handles.append(mod.register_forward_hook(_make_hook(mname)))

        return ActivationHookGroup(handles, enabled)

    def spec(
        self,
        name: str,
        tensor: Any,
        *,
        step: int | None = None,
        kind: str = "auto",
        top_k: int = 128,
        max_rows: int = 2048,
    ) -> bool:
        """Async singular-value / covariance-eigenvalue spectrum logger -> `spectra.jsonl`.

        - 2D weights (`kind="svd"` or 2D tensor): computes singular values.
        - Activations (`kind="cov"` or `ndim >= 3` or `rows > 2*cols`): computes `sqrt(eigvalsh(H^T H / N))`.
        - Precomputed 1D spectrum (`kind="values"` or `ndim == 1`): logs directly.
        """
        if self._closed:
            return False
        s = self.step if step is None else int(step)
        wall_s = round(time.monotonic() - self.t0, 4)
        top_k = max(4, min(512, int(top_k)))
        vals: list[float] = []
        used_kind = kind

        if hasattr(tensor, "detach") and hasattr(tensor, "ndim"):
            import torch

            with torch.no_grad():
                t = tensor.detach()
                if t.ndim == 1 or kind == "values":
                    sv = t.float().reshape(-1).abs()
                    used_kind = "values"
                else:
                    mat = t.reshape(-1, t.shape[-1]).float()
                    if mat.shape[0] > max_rows:
                        stride = max(1, mat.shape[0] // max_rows) | 1
                        mat = mat[::stride][:max_rows]
                    if kind == "cov" or (kind == "auto" and (t.ndim >= 3 or mat.shape[0] > 2 * mat.shape[1])):
                        mc = mat - mat.mean(dim=0, keepdim=True)
                        gram = (mc.T @ mc) / max(1, mc.shape[0])
                        eigs = torch.linalg.eigvalsh(gram).clamp_min(0.0)
                        sv = torch.sqrt(eigs)
                        used_kind = "cov"
                    else:
                        sv = torch.linalg.svdvals(mat)
                        used_kind = "svd"
                sv = torch.sort(sv, descending=True).values[:top_k]
                vals = [float(x) for x in sv.cpu().tolist() if math.isfinite(float(x)) and float(x) >= 0.0]
        else:
            import numpy as np

            arr = np.asarray(tensor, dtype=np.float64)
            if arr.ndim == 1 or kind == "values":
                sv_np = np.sort(np.abs(arr.reshape(-1)))[::-1][:top_k]
                used_kind = "values"
            else:
                mat = arr.reshape(-1, arr.shape[-1])
                if mat.shape[0] > max_rows:
                    stride = max(1, mat.shape[0] // max_rows) | 1
                    mat = mat[::stride][:max_rows]
                if kind == "cov" or (kind == "auto" and (arr.ndim >= 3 or mat.shape[0] > 2 * mat.shape[1])):
                    mc = mat - mat.mean(axis=0, keepdims=True)
                    gram = (mc.T @ mc) / max(1, mc.shape[0])
                    sv_np = np.sqrt(np.maximum(np.linalg.eigvalsh(gram), 0.0))[::-1][:top_k]
                    used_kind = "cov"
                else:
                    sv_np = np.linalg.svd(mat, compute_uv=False)[:top_k]
                    used_kind = "svd"
            vals = [float(x) for x in sv_np if math.isfinite(float(x)) and float(x) >= 0.0]

        if not vals:
            return False
        rec = {
            "step": s,
            "wall_s": wall_s,
            "name": name,
            "kind": used_kind,
            "s": [round(v, 6) for v in vals],
        }
        spec_path = self.dir / "spectra.jsonl"
        with spec_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
        return True

    def media(self, name: str, path: str | Path, *, step: int | None = None, caption: str = "") -> None:
        rec: dict[str, Any] = {
            "_media": name,
            "path": str(path),
            "step": self.step if step is None else int(step),
            "wall_s": round(time.monotonic() - self.t0, 4),
            "clock_s": round(time.time(), 3),
        }
        if caption:
            rec["caption"] = caption
        self._q.put_nowait(rec)

    @staticmethod
    def _coerce_pil_image(obj: Any) -> Any:
        from PIL import Image

        if isinstance(obj, Image.Image):
            return obj
        arr = obj
        if hasattr(arr, "detach") and hasattr(arr, "cpu") and hasattr(arr, "numpy"):
            arr = arr.detach().cpu().numpy()
        import numpy as np

        np_arr = np.asarray(arr)
        if np_arr.ndim == 3 and np_arr.shape[0] in (1, 3, 4) and np_arr.shape[-1] not in (1, 3, 4):
            np_arr = np.transpose(np_arr, (1, 2, 0))
        if np_arr.ndim == 3 and np_arr.shape[-1] == 1:
            np_arr = np_arr[..., 0]
        if np.issubdtype(np_arr.dtype, np.floating):
            scale = 255.0 if float(np.nanmax(np_arr)) <= 1.0 + 1e-4 else 1.0
            np_arr = np.clip(np.nan_to_num(np_arr, nan=0.0) * scale, 0.0, 255.0).astype(np.uint8)
        elif np_arr.dtype != np.uint8:
            np_arr = np.clip(np_arr, 0, 255).astype(np.uint8)
        return Image.fromarray(np_arr)

    def _ensure_media_worker(self) -> queue.Queue[tuple[Any, ...] | None]:
        with self._media_lock:
            if self._media_q is None:
                self._media_q = queue.Queue(maxsize=16)
                self._media_thread = threading.Thread(
                    target=self._media_worker,
                    args=(self._media_q,),
                    daemon=True,
                    name="runviz-media",
                )
                self._media_thread.start()
            return self._media_q

    def _media_worker(self, mq: queue.Queue[tuple[Any, ...] | None]) -> None:
        while True:
            item = mq.get()
            if item is None:
                mq.task_done()
                return
            try:
                name, payload, out_path, rel_path, step_i, caption, fmt, quality, lossless, on_done = item
                img_obj = payload() if callable(payload) else payload
                pil_img = self._coerce_pil_image(img_obj)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = out_path.with_name(f".{out_path.name}.tmp")
                save_kw: dict[str, Any] = {}
                fmt_u = fmt.upper()
                if fmt_u == "WEBP":
                    save_kw["quality"] = int(quality)
                    if lossless:
                        save_kw["lossless"] = True
                pil_img.save(tmp_path, format=fmt_u, **save_kw)
                tmp_path.replace(out_path)
                self.media(name, rel_path, step=step_i, caption=caption)
                if on_done is not None:
                    on_done(out_path)
            except Exception as exc:
                sys.stderr.write(f"[runviz-media WARN] failed writing media item: {exc!r}\n")
            finally:
                mq.task_done()

    def image(
        self,
        name: str,
        img_or_fn: Any,
        *,
        step: int | None = None,
        caption: str = "",
        format: str = "webp",
        quality: int = 92,
        lossless: bool = False,
        rel_dir: str = "media",
        out_path: str | Path | None = None,
        on_done: Callable[[Path], Any] | None = None,
    ) -> Path:
        """Async off-main-thread image render/encode/save + `_media` JSONL logging.

        Accepts a `PIL.Image`, `np.ndarray`, `torch.Tensor` (detached/moved off GPU without
        blocking), OR a zero-arg pure-CPU callable `fn() -> PIL.Image | np.ndarray` so heavy
        rasterization and WebP encoding run completely off the training thread.
        """
        s = self.step if step is None else int(step)
        ext = str(format).strip().lower().lstrip(".")
        if ext == "jpg":
            ext = "jpeg"
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name).strip()) or "image"
        if out_path is not None:
            dst = Path(out_path)
            try:
                rel_s = dst.resolve().relative_to(self.dir.resolve()).as_posix()
            except Exception:
                rel_s = str(dst)
        else:
            rel_s = f"{rel_dir.strip('/')}/{safe_name}/step-{s:08d}.{ext}"
            dst = self.dir / rel_s

        payload = img_or_fn
        # Detach GPU tensor onto CPU before handing to background thread so GPU storage frees immediately.
        if (not callable(payload)) and hasattr(payload, "detach") and hasattr(payload, "cpu"):
            payload = payload.detach().to(device="cpu", non_blocking=True)

        mq = self._ensure_media_worker()
        mq.put((name, payload, dst, rel_s, s, caption, ext, int(quality), bool(lossless), on_done))
        return dst

    def flush_media(self, timeout: float = 30.0) -> bool:
        """Wait for all queued off-thread image renders/writes to complete."""
        mq = self._media_q
        if mq is None:
            return True
        deadline = time.monotonic() + max(0.1, float(timeout))
        while mq.unfinished_tasks > 0:
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.02)
        return True

    def finish(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._media_q is not None:
            self._media_q.put(None)
            if self._media_thread is not None and self._media_thread.is_alive():
                self._media_thread.join(timeout=30.0)
        if self._hist_client is not None:
            self._hist_client.close()
        self._q.put_nowait(None)
        if self._thread.is_alive():
            self._thread.join(timeout=10.0)

    def __enter__(self) -> "Run":
        return self

    def __exit__(self, *_: Any) -> None:
        self.finish()


def _match_layer_filter(
    name: str,
    flt: str | list[str] | Callable[[str], bool] | None,
) -> bool:
    if flt is None:
        return True
    if callable(flt):
        return bool(flt(name))
    pats = [flt] if isinstance(flt, str) else list(flt)
    for p in pats:
        if "*" in p or "?" in p:
            if fnmatch.fnmatch(name, p):
                return True
        elif p in name:
            return True
    return False


def init(
    dir: str | Path,
    config: dict[str, Any] | None = None,
    *,
    resume_from: str | Path | None = None,
    compress: bool = False,
    hist_ring_bytes: int = 32 * 1024 * 1024,
    hist_jsonl: str | Path | None = None,
) -> Run:
    return Run(
        dir,
        config=config,
        resume_from=resume_from,
        compress=compress,
        hist_ring_bytes=hist_ring_bytes,
        hist_jsonl=hist_jsonl,
    )

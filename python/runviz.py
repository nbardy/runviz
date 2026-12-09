"""Minimal zero-dependency non-blocking telemetry logger for `runviz`.

All file I/O (and optional gzip compression) runs on a background writer thread so
`run.log(...)` never blocks the training loop (~2 us main-thread cost).

Usage:
    import runviz
    run = runviz.init("runs/exp1", config={"lr": 0.02}, resume_from="runs/exp0")
    run.log({"loss": 0.81, "bpk": 7.82}, step=step)
    run.media("sheet", "contact_sheet.webp", step=step)
    run.finish()
"""

from __future__ import annotations

import atexit
import gzip
import json
import os
from pathlib import Path
import platform
import queue
import socket
import subprocess
import threading
import time
from typing import Any


def _cmd_out(cmd: list[str], timeout: float = 2.0) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return r.stdout.strip() if r.returncode == 0 else ""
    except Exception:
        return ""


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


class Run:
    def __init__(
        self,
        dir: str | Path,
        config: dict[str, Any] | None = None,
        *,
        resume_from: str | Path | None = None,
        compress: bool = False,
    ):
        self.dir = Path(dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.t0 = time.monotonic()
        self.t_prev = self.t0
        self.step = 0
        self._closed = False
        self._compress = bool(compress)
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

    def finish(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._q.put_nowait(None)
        if self._thread.is_alive():
            self._thread.join(timeout=10.0)

    def __enter__(self) -> "Run":
        return self

    def __exit__(self, *_: Any) -> None:
        self.finish()


def init(
    dir: str | Path,
    config: dict[str, Any] | None = None,
    *,
    resume_from: str | Path | None = None,
    compress: bool = False,
) -> Run:
    return Run(dir, config=config, resume_from=resume_from, compress=compress)

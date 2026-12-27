# `runviz`

🔥 Blazing fast, headless telemetry & distribution viz library for agent-driven ML research.

Reduce your context usage for ML research by 100x. Standard logs are verbose and hard to scan, while browser-based dashboards force agents through unwieldy UI automation. `runviz` combines zero-overhead file-backed logging (`log.jsonl`, `histograms.jsonl`, `spectra.jsonl`) with lean `.toon` configs to render publication-grade lossless WebP charts directly for agents and humans to read.

![runviz multi-panel ML telemetry dashboard](docs/hero_dashboard.webp)

## Key Capabilities

- **Single Rust binary (~35–50 ms per 9-panel 1800×1200 lossless WebP):** `tiny-skia`, `fontdue`, and `serde_json` only (zero Python/venv runtime, no GPU required). Direct in-process `libwebp` lossless encoding + glyph caching delivers crisp monospace typography with zero chroma blur.
- **Non-blocking Python & Rust logging:** `python/runviz.py` and Rust `runviz::Run` (`init`, `log`, `hist`, `spec`, `media`, `finish`) run hardware probing, JSON serialization, optional gzip compression, and disk flushes off the training thread. Automatically stamps `step`, `wall_s`, `dt_s`, and `clock_s`.
- **Zero-stall tensor histograms (`run.hist` → `runviz hist`):** CUDA side-stream → pinned host RAM → POSIX `mmap` ring buffer (`RVHIST01`) consumed by `runviz ingest-hist` (with automatic vectorized NumPy fallback on Linux GPU VMs without the Rust binary). Supports `histmap`, `ridgeline`, scale-grouped `layerhist`, `diffmap` ($\Delta p_t$ + $W_1/\sigma_0$ EMD), and `tail` (log-CCDF vs. Gaussian & $\mathrm{ReLU}(\mathcal{N})^2$), with odd-stride anti-aliasing, exact `symlog` Jacobian PDF, and distribution-aware health flags (`SATURATED`, `DEAD`, `OUTLIER`, `SPIKE`, `SHIFT`, `DRIFT`, `NAN`, `INF`).
- **Eigenvalue & SVD spectrum tracking (`run.spec` → `runviz spec`):** Non-blocking singular-value and activation-covariance eigenvalue logging (`spectra.jsonl`) rendered as log-log `scree` plots and 2D `specmap` heatmaps with effective rank, stable rank, Marchenko–Pastur-safe `ILL_COND`, `RANK_DROP`, and `SPEC_EXPLODE` diagnostics.
- **Multi-arm comparison & research primitives:** `line` (raw-under-smooth + dual Y-axis `y | y2`), `scatter` (`x:y:color`), `hist`, `bar`, `heatmap`, `gallery` strips, `--delta-vs <ref>`, `--mask-zero`, `--y-clip <lo:hi>`, `--prune-empty`, vectorized live equations (`ema`, `roll`, `rate`, `diff`, `cum`, `log`, `+ - * / ^`), automatic `resume_from` lineage stitching **and in-file spot-restart deduplication** (last-write-wins + cumulative `wall_s` unwrap + vertical seam markers), `runviz zoom`, and `<250`-token `runviz summary` digests.

## Install

```bash
cargo build --release
ln -sf "$(pwd)/target/release/runviz" ~/.local/bin/runviz
```

## 1. Non-Blocking Logging (Python stdlib or Rust)

```python
import runviz

run = runviz.init("runs/exp2", config={"lr": 0.02}, resume_from="runs/exp1", compress=False)

# Scalar metrics (queued off main thread; auto-stamps wall_s, dt_s, clock_s)
run.log({"loss": 0.81, "bpk": 7.82}, step=step)

# Zero-stall layer activation & weight histograms (CUDA side-stream -> mmap ring -> Rust or NumPy fallback)
run.hist("act/pre0_ffn", hidden_states, step=step)
run.hist_model(model, step=step, weights=True)
hooks = run.attach_activation_hooks(model, every_n_steps=200)

# Weight singular-value / activation covariance-eigenvalue spectra
run.spec("w/core0.wqkv", block.wqkv.weight, step=step, kind="svd", top_k=64)
run.spec("act/h_final", h_final, step=step, kind="cov_eig", top_k=64)

# Visual artifacts & clean flush
run.media("sheet", "contact_sheet.webp", step=step)
# Or render/encode/save off the main training thread (PIL.Image, ndarray, Tensor, or callable):
run.image("sheet", lambda: render_contact_sheet(), step=step, format="webp", quality=92)
run.flush_hist()
run.finish()
```

## 2. Lean `.toon` Render Config (`dash.toon`)

```yaml
title: KnotAR v5.4 Master Pretrain
size: 1600x960
x: step
smooth: ema:0.85
panels[6]{id,kind,title,y,y2,yrange,y2range,scale}:
  bpk,line,Bits/Knot,val_bpk,,5:16,,lin
  parts,line,NLL Parts,"val_bpk_xy,val_bpk_h,val_bpk_ctrl",,,,lin
  sharp,line,Sharpness,val_xy_tol2*100,"val_h_tol2*100,val_line_acc*100",0:100,0:100,lin
  grad,line,Grad & LR,gnorm,lr_muon_core,,,lin|log
  speed,line,Slope (dbpk/step),"rate(ema(val_bpk,0.9),step)",,,,symlog
  dist,hist,Logit Max Dist,logit_max_abs,,,,lin
```

Supported panel kinds: `line`, `scatter`, `hist`, `bar`, `heatmap`.

## 3. CLI Reference

### Scalar Dashboards, Multi-Arm Overlays & Inspection (`render`, `rank`, `zoom`, `summary`, `gallery`)

```bash
# Render multi-panel WebP + sidecar dash.toon manifest (auto-stitches resume_from & dedups in-file spot restarts)
runviz render runs/exp2 -c dash.toon -o dash.webp

# Quick ad-hoc panels without a config file (supports line:, scatter:, hist:, bar:, heatmap:)
runviz render runs/exp2 -p "Loss=loss | lr" -p "bar:Per-Loop RMS=loop0,loop1,loop2" -o quick.webp

# Multi-arm overlay with reference deltas, zero-sentinel masking, percentile Y clipping & empty-panel pruning
runviz render runs/base runs/v54 --overlay --labels base,v54 \
  --delta-vs base --mask-zero --y-clip 1:99 --prune-empty -c dash.toon -o compare.webp

# Overlay on cumulative USD or wall time
runviz render runs/a runs/b --overlay -c dash.toon --x "wall_s/3600*8.76" -o usd.webp

# Filter & rank runs via named .toon Run Sets (or --where predicates), then auto-overlay top K
runviz rank -s sets.toon --set clean_v2_top20
runviz render -s sets.toon --set clean_v2_top20 --top 5 -c dash.toon -o top5.webp

# 1-line microscope: zoom, switch scale, or add live equations to any panel by ID
runviz zoom dash.toon sharp --x-range 2000:10000 --smooth off -o sharp_zoom.webp
runviz zoom dash.toon grad --scale log --add "gnorm_core" --x wall_s -o grad_zoom.webp

# Compact <250-token numeric digest + slopes + anomaly flags
runviz summary runs/exp2 --x step --metrics val_bpk,loss,resid_rms_out

# Side-by-side visual progression strip across checkpoints
runviz gallery runs/exp2 --media sheet -o progression.webp
```

### Tensor Histograms Over Time (`hist`, `ingest-hist`)

```bash
# 2D density evolution + p5/p25/p50/p75/p95 quantile ribbons + exact red overflow pills + resume seams
runviz hist runs/exp2 --mode histmap -o layer_histmap.webp

# Waterfall ridgelines on exact-Jacobian symlog scale with collision-free ticks
runviz hist runs/exp2 --mode ridgeline --scale symlog -o layer_ridge.webp

# Scale-grouped latest-step snapshot (Weights core / Weights emb / ReLU² + amber zero% / Linear / Logits)
runviz hist runs/exp2 --mode layerhist -o layer_snapshot.webp

# Diverging Δp_t = p_t - p_0 drift map ranked by normalized Wasserstein-1 EMD (W1/σ0)
runviz hist runs/exp2 --mode diffmap --sort drift --top 12 -o drift_top12.webp

# Log-CCDF survival tail audit vs. analytical Gaussian & ReLU(N)² reference envelopes
runviz hist runs/exp2 --mode tail --sort crest --top 12 -o tail_ccdf.webp

# Compact CLI table (layer, RMS, mean, W1/σ, zero%, kurt, crest, health flags)
runviz hist runs/exp2 --sort drift --summary
```

Useful `runviz hist` options:
- `--mode histmap|ridgeline|layerhist|diffmap|tail`
- `--scale lin|symlog`
- `--sort name|drift|kurt|crest|rms_delta` and `--top N`
- `--layers "act/*,*ffn*"` (comma-separated glob/substring filter)
- `--step N` (snapshot step for `layerhist`, defaults to latest)
- `--no-group-scale` (disable automatic 5-group scale splitting in `layerhist`)
- `--summary [--json]`

### Eigenvalue & SVD Spectra (`spec`)

```bash
# Log-log scree curves with k^-1 power-law guide, eff_rank, stable_rank, and conditioning flags
runviz spec runs/exp2 --mode scree -o spec_scree.webp

# 2D spectral evolution heatmap over training steps
runviz spec runs/exp2 --mode specmap -o spec_map.webp

# Compact CLI spectrum summary (s_max, eff_rank, stable_rank, cond, power-law alpha, flags)
runviz spec runs/exp2 --summary
```

## Health Flag Calibration (`hist` & `spec`)

- **ReLU² activations (`*ffn*`, `*relu*`):** `SPIKE` when excess kurtosis `> 120` or crest `> 35` (avoids false alarms on healthy sparse rectified tails).
- **Logit layers (`*logit*`):** `SATURATED` when `|mean|/std > 4.5` or `max_abs > 28` (compatible with soft-capped `30 * tanh(z/30)`).
- **Linear / residual layers:** `OUTLIER` (`kurt > 10` or `crest > 8`), `SPIKE` (`kurt > 25` or `crest > 15`).
- **Drift & shift:** `DRIFT` when normalized Wasserstein-1 EMD `W1/σ0 > 0.35`, `SHIFT` when `|Δmean|/σ0 > 0.5`.
- **Spectra (`spec`):** Marchenko–Pastur-safe `ILL_COND` (`s[0]/s[n/2] > 20.0`), `RANK_DROP`, `SPEC_EXPLODE`.

# `runviz`

🔥 Blazing fast, headless viz library for agent-driven ML research.

Reduce your context usage for ML research by 100x. Standard logs are full of verbose information, and dense images are a far more efficient way to use context. Typical ML tools are browser-based and require your agents to do unwieldy computer use to render charts and link to accounts.

Instead, you can use lightweight file-backed logging and lean `.toon` token-efficient configs to render visualizations directly for your agents to read.

![runviz multi-panel ML telemetry dashboard](docs/hero_dashboard.webp)

- **1.1 MB single Rust binary (~35 to 50 ms per 9-panel 1800x1200 lossless WebP):** `tiny-skia`, `fontdue`, and `serde_json` only (zero Python/venv runtime, no GPU required). Direct in-process `libwebp` lossless graph encoding + glyph caching + direct pixel gridlines deliver pixel-perfect text with zero chroma blur.
- **Readable dense multi-panel typography:** high-contrast monospace labels, 2-pass bidirectional badge de-overlapping, 2-line legend wrapping, automatic common-prefix/suffix stripping, `alias=expr` labels, and automatic compact run keys with deterministic 4-hex IDs + top key banner for `--overlay` comparisons.
- **Non-blocking file-backed logging:** Python stdlib `runviz.py` and Rust `runviz::Run` (`init`, `log`, `media`, `finish`) run all hardware probing, JSON serialization, optional gzip compression, and batched disk flushes on a dedicated background thread so `run.log()` never blocks training. Automatically stamps `step`, `wall_s`, `dt_s`, and `clock_s`.
- **Lean `.toon` render configs & manifests:** ~50% fewer tokens than JSON (`.json` also accepted).
- **Composable research primitives:** `line` (raw-under-smooth + dual Y-axis `y | y2`), `scatter` (`x:y:color`), `hist` (`mean`/`p95` markers), `gallery` strips, vectorized live X/Y equations (`ema`, `roll`, `rate`, `diff`, `cum`, `log`, `+ - * / ^`), `runviz zoom <manifest> <panel_id>`, and compact `<250`-token `runviz summary` digests.

## Install

```bash
cargo build --release
ln -sf "$(pwd)/target/release/runviz" ~/.local/bin/runviz
```

## 1. Non-Blocking File-Backed Logging (Python stdlib or Rust)

```python
import runviz

run = runviz.init("runs/exp2", config={"lr": 0.02}, resume_from="runs/exp1", compress=False)
run.log({"loss": 0.81, "bpk": 7.82}, step=step)   # queued off main thread; auto-stamps wall_s, dt_s, clock_s
run.hist("act/pre0_ffn", hidden_states, step=step) # async CUDA->pinned CPU->mmap ring->Rust histogram
run.hist_model(model, step=step, weights=True)     # async snapshot of all layer weights
hooks = run.attach_activation_hooks(model, every_n_steps=100)
run.media("sheet", "contact_sheet.webp", step=step)
run.finish()
```

## 2. Lean `.toon` Render Config (`dash.toon`)

```yaml
title: KnotAR v3_base_relu2_k12
size: 1600x960
x: epoch
smooth: ema:0.85
panels[6]{id,kind,title,y,y2,yrange,y2range,scale}:
  bpk,line,Bits/Knot,bpk,,5:14,,lin
  parts,line,NLL Parts,"loss_xy,loss_h,loss_ctrl",,,,lin
  sharp,line,Sharpness,xy_mae_bins,"xy_acc_tol2*100,h_acc_tol2*100",0:40,0:100,lin
  grad,line,Grad & LR,gnorm,lr_muon_pre,,,lin|log
  speed,line,Slope (dbpk/ep),"rate(ema(bpk,0.9),epoch)",,,,symlog
  dist,hist,Logit Max Dist,logit_max_abs,,,,lin
```

## 3. CLI (`render`, `rank`, `zoom`, `summary`, `gallery`)

```bash
# Render ultra-dense WebP + sidecar dash.toon manifest (auto-follows resume_from lineage with cumulative counter unwrap)
runviz render runs/exp2 -c dash.toon -o dash.webp

# Filter & rank runs via named .toon Run Sets (or ad-hoc --where predicates), then auto-overlay top K
runviz rank -s sets.toon --set clean_v2_top20
runviz render -s sets.toon --set clean_v2_top20 --top 5 -c dash.toon -o top5.webp

# Overlay multiple runs on cumulative USD or wall time (auto-generates compact run keys + short hash IDs, or pass --labels)
runviz render runs/a runs/b --overlay -c dash.toon --x "wall_s/3600*8.76" -o usd.webp

# 1-line microscope: zoom, switch to log scale, or add live equations to any panel by ID
runviz zoom dash.toon sharp --x-range 2.0:3.0 --smooth off -o sharp_zoom.webp
runviz zoom dash.toon grad --scale log --add "gnorm_core" --x wall_s -o grad_zoom.webp

# Compact <250-token numeric digest + slopes + anomaly flags
runviz summary runs/exp2 --x epoch --metrics bpk,loss,logit_max_abs

# Side-by-side visual progression strip across checkpoints
runviz gallery runs/exp2 --media sheet -o progression.webp

# Layer activation & weight distributions over time (mmap-ring -> Rust histograms.jsonl)
runviz hist runs/exp2 --mode histmap -o layer_histmap.webp                  # 2D PDF + quantile ribbons + overflow callouts
runviz hist runs/exp2 --mode ridgeline --scale symlog -o layer_ridge.webp   # exact Jacobian symlog PDF + collision-free ticks
runviz hist runs/exp2 --mode layerhist -o layer_snapshot.webp               # scale-grouped snapshot matrix + calibrated flags
runviz hist runs/exp2 --mode diffmap --sort drift --top 12 -o drift.webp    # Δp_t = p_t - p_0 + W1/σ0 EMD ranking
runviz hist runs/exp2 --mode tail --sort crest --top 12 -o tail_ccdf.webp   # log-CCDF survival vs Gaussian & ReLU² theory
runviz hist runs/exp2 --sort drift --summary                                # compact RMS / W1/σ / zero% / kurt / crest table

# Singular-value / covariance-eigenvalue spectra over time (run.spec -> spectra.jsonl)
runviz spec runs/exp2 --mode scree -o spec_scree.webp                       # log-log scree curves + k^-1 guide
runviz spec runs/exp2 --mode specmap -o spec_map.webp                       # 2D spectrum evolution + eff_rank / stable_rank
runviz spec runs/exp2 --summary
```

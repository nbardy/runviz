# `runviz` — Headless ML Research Visualization Tools

**Reduce your context usage for ML research by 100×.** Standard training logs are full of verbose noise — dense images are a far more efficient way for multimodal agents to read runs. Typical ML dashboards are browser-based and force agents into slow, unwieldy computer use and account logins.

Instead, `runviz` gives you lightweight file-backed logging and lean `.toon` token-efficient configs to render ultra-dense WebP visualizations directly for your agents to read.

- **1.1 MB single Rust binary** (`tiny-skia`, `fontdue`, `serde_json` — zero Python/venv runtime, no GPU needed, ~120–500 ms per chart)
- **Zero-daemon file-backed logging** (Python stdlib `runviz.py` + Rust `runviz::Run`): `init`, `log`, `media`, `finish` — auto-captures GPU/hardware, git SHA, `wall_s`, `dt_s`, and `clock_s`
- **Lean `.toon` render configs & manifests:** ~50% fewer tokens than JSON (JSON also accepted)
- **Built for ML research:** `line` (raw-under-smooth + dual Y-axis `y | y2`), `scatter` (`x:y:color`), `hist` (with `μ`/`p95` markers), `gallery` strips, vectorized live X/Y equations (`ema`, `roll`, `rate`, `diff`, `cum`, `log`, `+ - * / ^`), `runviz zoom <manifest> <panel_id>`, and compact `<250`-token `runviz summary` digests

## Install

```bash
cargo build --release
ln -sf "$(pwd)/target/release/runviz" ~/.local/bin/runviz
```

## 1. File-Backed Logging (Python stdlib or Rust)

```python
import runviz

run = runviz.init("runs/exp2", config={"lr": 0.02}, resume_from="runs/exp1")
run.log({"loss": 0.81, "bpk": 7.82}, step=step)   # auto-stamps wall_s, dt_s, clock_s + GPU in meta.json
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

## 3. CLI (`render`, `zoom`, `summary`, `gallery`)

```bash
# Render ultra-dense WebP + sidecar dash.toon manifest (auto-follows resume_from lineage!)
runviz render runs/exp2 -c dash.toon -o dash.webp

# Overlay multiple runs on cumulative USD or wall time
runviz render runs/a runs/b --overlay -c dash.toon --x "wall_s/3600*8.76" -o usd.webp

# 1-line microscope: zoom, switch to log scale, or add live equations to any panel by ID
runviz zoom dash.toon sharp --x-range 2.0:3.0 --smooth off -o sharp_zoom.webp
runviz zoom dash.toon grad --scale log --add "gnorm_core" --x wall_s -o grad_zoom.webp

# Compact <250-token numeric digest + slopes + anomaly flags
runviz summary runs/exp2 --x epoch --metrics bpk,loss,logit_max_abs

# Side-by-side visual progression strip across checkpoints
runviz gallery runs/exp2 --media sheet -o progression.webp
```

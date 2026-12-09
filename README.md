# `hwb` — Minimal Headless W&B for Agents

Zero-daemon Rust + Python telemetry toolkit (`tiny-skia`, `fontdue`, `serde_json` — 3 crates).
Ultra-dense WebP charts (`line` + dual Y-axis, `scatter`, `hist`), lean **TOON** render specs, `hwb zoom <manifest> <panel_id>`, vectorized X/Y equations, compact numeric digests, and `gallery` strips.

## 1. Logging (Python stdlib or Rust)
```python
import hwb
run = hwb.init("runs/exp2", config={"lr": 0.02}, resume_from="runs/exp1")
run.log({"loss": 0.81, "bpk": 7.82}, step=step)   # auto-stamps wall_s, dt_s, clock_s + GPU in meta.json
run.media("sheet", "contact_sheet.webp", step=step)
run.finish()
```

## 2. Lean TOON Render Spec (`dash.toon`)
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
hwb render runs/exp2 -c dash.toon -o dash.webp                          # auto-follows resume_from + writes dash.toon manifest
hwb render runs/a runs/b --overlay -c dash.toon --x "wall_s/3600*8.76" -o usd.webp
hwb zoom dash.toon sharp --x-range 2.0:3.0 --smooth off -o sharp.webp   # 1-line panel microscope
hwb summary runs/exp2 --x epoch --metrics bpk,loss,logit_max_abs
hwb gallery runs/exp2 --media sheet -o progression.webp
```

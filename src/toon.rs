//! Lean TOON (Token-Oriented Object Notation) & JSON render spec parser/writer.
//!
//! Example `.toon`:
//! ```text
//! title: KnotAR v3_base_relu2_k12
//! size: 1600x960
//! x: epoch
//! smooth: ema:0.85
//! panels[4]{id,kind,title,y,y2,yrange,y2range,scale}:
//!   bpk,line,Bits/Knot,bpk,,5:14,,lin
//!   sharp,line,Sharpness,xy_mae_bins,"xy_acc_tol2*100,h_acc_tol2*100",0:40,0:100,lin
//!   grad,line,Grad & LR,gnorm,lr_muon_pre,,,lin|log
//!   dist,hist,Logit Max,logit_max_abs,,,,lin
//! ```

use std::fs;
use std::path::Path;

use crate::render::{PanelKind, PanelSpec, SmoothMode, YScale};

#[derive(Clone, Debug)]
pub struct RenderSpec {
    pub title: Option<String>,
    pub width: u32,
    pub height: u32,
    pub cols: Option<usize>,
    pub x: String,
    pub x_range: Option<(f64, f64)>,
    pub smooth: SmoothMode,
    pub runs: Vec<String>,
    pub labels: Vec<String>,
    pub overlay: bool,
    pub delta_vs: Option<String>,
    pub mask_zero: bool,
    pub y_clip: Option<(f64, f64)>,
    pub panels: Vec<PanelSpec>,
}

impl Default for RenderSpec {
    fn default() -> Self {
        Self {
            title: None,
            width: 1600,
            height: 960,
            cols: None,
            x: "step".into(),
            x_range: None,
            smooth: SmoothMode::Off,
            runs: Vec::new(),
            labels: Vec::new(),
            overlay: false,
            delta_vs: None,
            mask_zero: false,
            y_clip: None,
            panels: Vec::new(),
        }
    }
}

impl RenderSpec {
    pub fn load(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("failed to read spec {}: {e}", path.display()))?;
        let trimmed = text.trim_start();
        if trimmed.starts_with('{') {
            Self::parse_json(&text)
        } else {
            Self::parse_toon(&text)
        }
    }

    pub fn parse_toon(text: &str) -> Result<Self, String> {
        let mut spec = RenderSpec::default();
        let mut table_cols: Option<Vec<String>> = None;

        for raw_line in text.lines() {
            let line = raw_line.trim_end();
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            // Indented row inside `panels[N]{...}:`
            if line.starts_with(' ') || line.starts_with('\t') {
                if let Some(cols) = table_cols.as_ref() {
                    let fields = parse_csv_row(trimmed);
                    spec.panels.push(panel_from_fields(cols, &fields)?);
                    continue;
                }
            }
            table_cols = None;

            // Table header: `panels[N]{id,kind,title,y,y2,yrange,y2range,scale}:`
            if trimmed.starts_with("panels") && trimmed.ends_with(':') {
                let lb = trimmed.find('{').ok_or("missing '{' in panels header")?;
                let rb = trimmed.find('}').ok_or("missing '}' in panels header")?;
                let cols: Vec<String> = trimmed[lb + 1..rb]
                    .split(',')
                    .map(|s| s.trim().to_ascii_lowercase())
                    .collect();
                table_cols = Some(cols);
                continue;
            }

            let Some((k, v)) = trimmed.split_once(':') else {
                return Err(format!("invalid TOON line: '{trimmed}'"));
            };
            let key = k.trim().to_ascii_lowercase();
            let val = unquote(v.trim());
            if val.is_empty() {
                continue;
            }
            match key.as_str() {
                "title" => spec.title = Some(val),
                "size" => {
                    let (w, h) = parse_size(&val)?;
                    spec.width = w;
                    spec.height = h;
                }
                "cols" => spec.cols = Some(val.parse().map_err(|_| format!("bad cols '{val}'"))?),
                "x" => spec.x = val,
                "x_range" | "xrange" => spec.x_range = Some(parse_range(&val)?),
                "smooth" => spec.smooth = SmoothMode::parse(&val)?,
                "runs" => spec.runs = parse_csv_row(&val),
                "labels" => spec.labels = parse_csv_row(&val),
                "overlay" => spec.overlay = matches!(val.as_str(), "true" | "1" | "yes"),
                "delta_vs" | "deltavs" => spec.delta_vs = Some(val),
                "mask_zero" | "maskzero" | "drop_zero" => {
                    spec.mask_zero = matches!(val.as_str(), "true" | "1" | "yes");
                }
                "y_clip" | "yclip" => spec.y_clip = Some(parse_range(&val)?),
                _ => {}
            }
        }
        Ok(spec)
    }

    fn parse_json(text: &str) -> Result<Self, String> {
        let v: serde_json::Value =
            serde_json::from_str(text).map_err(|e| format!("invalid JSON spec: {e}"))?;
        let mut spec = RenderSpec::default();
        if let Some(s) = v.get("title").and_then(|x| x.as_str()) { spec.title = Some(s.into()); }
        if let Some(s) = v.get("size").and_then(|x| x.as_str()) {
            let (w, h) = parse_size(s)?;
            spec.width = w;
            spec.height = h;
        }
        if let Some(n) = v.get("cols").and_then(|x| x.as_u64()) { spec.cols = Some(n as usize); }
        if let Some(s) = v.get("x").and_then(|x| x.as_str()) { spec.x = s.into(); }
        if let Some(s) = v.get("x_range").and_then(|x| x.as_str()) { spec.x_range = Some(parse_range(s)?); }
        if let Some(s) = v.get("smooth").and_then(|x| x.as_str()) { spec.smooth = SmoothMode::parse(s)?; }
        if let Some(b) = v.get("overlay").and_then(|x| x.as_bool()) { spec.overlay = b; }
        if let Some(arr) = v.get("runs").and_then(|x| x.as_array()) {
            spec.runs = arr.iter().filter_map(|x| x.as_str().map(String::from)).collect();
        }
        if let Some(arr) = v.get("labels").and_then(|x| x.as_array()) {
            spec.labels = arr.iter().filter_map(|x| x.as_str().map(String::from)).collect();
        }
        if let Some(s) = v.get("delta_vs").and_then(|x| x.as_str()) {
            spec.delta_vs = Some(s.into());
        }
        if let Some(b) = v.get("mask_zero").and_then(|x| x.as_bool()) {
            spec.mask_zero = b;
        }
        if let Some(s) = v.get("y_clip").and_then(|x| x.as_str()) {
            spec.y_clip = Some(parse_range(s)?);
        }
        if let Some(arr) = v.get("panels").and_then(|x| x.as_array()) {
            let cols = ["id", "kind", "title", "y", "y2", "yrange", "y2range", "scale"]
                .iter()
                .map(|s| s.to_string())
                .collect::<Vec<_>>();
            for item in arr {
                let fields: Vec<String> = cols
                    .iter()
                    .map(|k| item.get(k).and_then(|x| x.as_str()).unwrap_or("").to_string())
                    .collect();
                spec.panels.push(panel_from_fields(&cols, &fields)?);
            }
        }
        Ok(spec)
    }

    pub fn to_toon(&self) -> String {
        let mut out = String::new();
        if let Some(t) = &self.title {
            out.push_str(&format!("title: {}\n", quote_if_needed(t)));
        }
        out.push_str(&format!("size: {}x{}\n", self.width, self.height));
        if let Some(c) = self.cols {
            out.push_str(&format!("cols: {c}\n"));
        }
        out.push_str(&format!("x: {}\n", quote_if_needed(&self.x)));
        if let Some((lo, hi)) = self.x_range {
            out.push_str(&format!("x_range: {lo}:{hi}\n"));
        }
        out.push_str(&format!("smooth: {}\n", self.smooth.to_str()));
        if !self.runs.is_empty() {
            let joined = self.runs.iter().map(|r| quote_if_needed(r)).collect::<Vec<_>>().join(",");
            out.push_str(&format!("runs: {joined}\n"));
        }
        if !self.labels.is_empty() {
            let joined = self.labels.iter().map(|r| quote_if_needed(r)).collect::<Vec<_>>().join(",");
            out.push_str(&format!("labels: {joined}\n"));
        }
        if self.overlay {
            out.push_str("overlay: true\n");
        }
        if let Some(dv) = &self.delta_vs {
            out.push_str(&format!("delta_vs: {}\n", quote_if_needed(dv)));
        }
        if self.mask_zero {
            out.push_str("mask_zero: true\n");
        }
        if let Some((lo, hi)) = self.y_clip {
            out.push_str(&format!("y_clip: {lo}:{hi}\n"));
        }
        out.push_str(&format!(
            "panels[{}]{{id,kind,title,y,y2,yrange,y2range,scale}}:\n",
            self.panels.len()
        ));
        for p in &self.panels {
            let y_s = p.y_exprs.join(",");
            let y2_s = p.y2_exprs.join(",");
            let yr = p.y_range.map(|(a, b)| format!("{a}:{b}")).unwrap_or_default();
            let y2r = p.y2_range.map(|(a, b)| format!("{a}:{b}")).unwrap_or_default();
            let sc = if p.y2_exprs.is_empty() || p.y_scale == p.y2_scale {
                p.y_scale.to_str().to_string()
            } else {
                format!("{}|{}", p.y_scale.to_str(), p.y2_scale.to_str())
            };
            out.push_str(&format!(
                "  {},{},{},{},{},{},{},{}\n",
                quote_if_needed(&p.id),
                p.kind.to_str(),
                quote_if_needed(&p.title),
                quote_if_needed(&y_s),
                quote_if_needed(&y2_s),
                yr,
                y2r,
                sc,
            ));
        }
        out
    }
}

fn panel_from_fields(cols: &[String], fields: &[String]) -> Result<PanelSpec, String> {
    let get = |name: &str| -> String {
        cols.iter()
            .position(|c| c == name)
            .and_then(|i| fields.get(i))
            .map(|s| s.trim().to_string())
            .unwrap_or_default()
    };
    let id = get("id");
    let kind_s = get("kind");
    let kind = if kind_s.is_empty() {
        PanelKind::Line
    } else {
        PanelKind::parse(&kind_s)?
    };
    let y_raw = get("y");
    let y2_raw = get("y2");
    let y_exprs = crate::render::split_top_level_commas(&y_raw);
    let y2_exprs = crate::render::split_top_level_commas(&y2_raw);
    if y_exprs.is_empty() {
        return Err(format!("panel '{id}' has empty 'y' expression"));
    }
    let title_raw = get("title");
    let title = if title_raw.is_empty() {
        y_exprs.join(" / ")
    } else {
        title_raw
    };
    let yr_s = get("yrange");
    let y2r_s = get("y2range");
    let y_range = if yr_s.is_empty() { None } else { Some(parse_range(&yr_s)?) };
    let y2_range = if y2r_s.is_empty() { None } else { Some(parse_range(&y2r_s)?) };
    let sc_s = get("scale");
    let (y_scale, y2_scale) = parse_dual_scale(&sc_s, YScale::Linear)?;

    Ok(PanelSpec {
        id: if id.is_empty() { title.clone() } else { id },
        kind,
        title,
        y_exprs,
        y2_exprs,
        y_scale,
        y2_scale,
        y_range,
        y2_range,
    })
}

pub fn parse_dual_scale(s: &str, default: YScale) -> Result<(YScale, YScale), String> {
    let t = s.trim();
    if t.is_empty() {
        return Ok((default, default));
    }
    if let Some((a, b)) = t.split_once('|') {
        Ok((YScale::parse(a)?, YScale::parse(b)?))
    } else {
        let sc = YScale::parse(t)?;
        Ok((sc, sc))
    }
}

pub fn parse_range(s: &str) -> Result<(f64, f64), String> {
    let (a, b) = s
        .split_once(':')
        .ok_or_else(|| format!("expected min:max range, got '{s}'"))?;
    let lo = a.trim().parse::<f64>().map_err(|_| format!("bad range min in '{s}'"))?;
    let hi = b.trim().parse::<f64>().map_err(|_| format!("bad range max in '{s}'"))?;
    Ok((lo, hi))
}

pub fn parse_size(s: &str) -> Result<(u32, u32), String> {
    let (a, b) = s
        .split_once('x')
        .ok_or_else(|| format!("expected WxH size, got '{s}'"))?;
    let w = a.trim().parse::<u32>().map_err(|_| format!("bad width in '{s}'"))?;
    let h = b.trim().parse::<u32>().map_err(|_| format!("bad height in '{s}'"))?;
    Ok((w, h))
}

fn parse_csv_row(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_q = false;
    let mut depth = 0i32;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' => {
                if in_q && chars.peek() == Some(&'"') {
                    cur.push('"');
                    chars.next();
                } else {
                    in_q = !in_q;
                }
            }
            '(' if !in_q => {
                depth += 1;
                cur.push(c);
            }
            ')' if !in_q => {
                depth = (depth - 1).max(0);
                cur.push(c);
            }
            ',' if !in_q && depth == 0 => {
                out.push(cur.trim().to_string());
                cur.clear();
            }
            _ => cur.push(c),
        }
    }
    out.push(cur.trim().to_string());
    out
}

pub fn unquote(s: &str) -> String {
    if s.len() >= 2 && ((s.starts_with('"') && s.ends_with('"')) || (s.starts_with('\'') && s.ends_with('\''))) {
        s[1..s.len() - 1].to_string()
    } else {
        s.to_string()
    }
}

fn quote_if_needed(s: &str) -> String {
    if s.contains(',') || s.contains('"') || s.contains('\n') {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn toon_roundtrip_dual_axis_and_equations() {
        let src = "\
title: KnotAR v3
size: 1600x960
x: epoch
smooth: ema:0.85
panels[3]{id,kind,title,y,y2,yrange,y2range,scale}:
  bpk,line,Bits/Knot,bpk,,5:14,,lin
  sharp,line,Sharpness,xy_mae_bins,\"xy_acc_tol2*100,h_acc_tol2*100\",0:40,0:100,lin|lin
  grad,line,Grad & LR,gnorm,lr_muon_pre,,,lin|log
";
        let s1 = RenderSpec::parse_toon(src).unwrap();
        assert_eq!(s1.panels.len(), 3);
        assert_eq!(s1.panels[1].y2_exprs, vec!["xy_acc_tol2*100", "h_acc_tol2*100"]);
        assert_eq!(s1.panels[2].y2_scale, YScale::Log);
        let emitted = s1.to_toon();
        let s2 = RenderSpec::parse_toon(&emitted).unwrap();
        assert_eq!(s2.panels.len(), 3);
        assert_eq!(s2.panels[1].y2_range, Some((0.0, 100.0)));
        assert_eq!(s2.panels[2].y2_scale, YScale::Log);
    }

    #[test]
    fn toon_roundtrip_ext_fields_and_new_kinds() {
        let src = "\
title: Deep 24-arm
labels: A1,A2,ctrl
delta_vs: ctrl
mask_zero: true
y_clip: 2:98
panels[2]{id,kind,title,y,y2,yrange,y2range,scale}:
  val_b,bar,Val Rank,val_loss,,,,lin
  blk_h,heatmap,Layer Delta,\"layer_0_delta,layer_1_delta,layer_2_delta\",,,,lin
";
        let s1 = RenderSpec::parse_toon(src).unwrap();
        assert_eq!(s1.labels, vec!["A1", "A2", "ctrl"]);
        assert_eq!(s1.delta_vs.as_deref(), Some("ctrl"));
        assert!(s1.mask_zero);
        assert_eq!(s1.y_clip, Some((2.0, 98.0)));
        assert_eq!(s1.panels[0].kind, PanelKind::Bar);
        assert_eq!(s1.panels[1].kind, PanelKind::Heatmap);
        assert_eq!(s1.panels[1].y_exprs.len(), 3);
        let s2 = RenderSpec::parse_toon(&s1.to_toon()).unwrap();
        assert_eq!(s2.labels, s1.labels);
        assert_eq!(s2.delta_vs, s1.delta_vs);
        assert_eq!(s2.mask_zero, s1.mask_zero);
        assert_eq!(s2.y_clip, s1.y_clip);
        assert_eq!(s2.panels[0].kind, PanelKind::Bar);
        assert_eq!(s2.panels[1].kind, PanelKind::Heatmap);
    }

    #[test]
    fn csv_row_respects_paren_depth() {
        let row = parse_csv_row("p0,line,Rate,rate(loss,step),,,lin");
        assert_eq!(row.len(), 7);
        assert_eq!(row[3], "rate(loss,step)");
    }
}

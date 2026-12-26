//! `runviz` — Headless ML Research Visualization Tools: `render`, `rank`, `zoom`, `summary`, `gallery`, `hist`, `spec`, `ingest-hist`.

mod data;
mod expr;
mod hist;
mod hist_render;
mod render;
mod sets;
mod spec;
mod summary;
mod toon;
mod webp_fast;

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;
use std::time::Instant;

use data::Table;
use hist::{filter_layers, load_histograms, order_layers, print_hist_summary, run_ingest_hist, HistSort};
use hist_render::{render_histograms, HistMode, HistRenderOpts};
use render::{prune_empty_panels, render_gallery, render_spec, PanelSpec, SmoothMode, YScale};
use spec::{filter_spec_layers, load_spectra, print_spec_summary, render_spectra, SpecMode, SpecRenderOpts};
use sets::{print_rank_table, select_runs, RunSetFile};
use summary::run_summary;
use toon::{parse_dual_scale, parse_range, parse_size, RenderSpec};

#[derive(Default)]
struct SetFilter {
    sets_file: Option<PathBuf>,
    set_name: Option<String>,
    where_preds: Vec<String>,
    rank_by: Option<String>,
    top: Option<usize>,
}

impl SetFilter {
    fn is_active(&self) -> bool {
        self.sets_file.is_some() || self.set_name.is_some() || !self.where_preds.is_empty()
    }

    fn try_parse(&mut self, args: &[String], i: &mut usize) -> Result<bool, String> {
        match args[*i].as_str() {
            "-s" | "--sets" => { *i += 1; self.sets_file = Some(PathBuf::from(req(args, *i, "--sets")?)); }
            "--set" => { *i += 1; self.set_name = Some(req(args, *i, "--set")?.into()); }
            "--where" | "-w" => { *i += 1; self.where_preds.push(req(args, *i, "--where")?.into()); }
            "--by" | "--rank-by" => { *i += 1; self.rank_by = Some(req(args, *i, "--by")?.into()); }
            "--top" => { *i += 1; self.top = Some(req(args, *i, "--top")?.parse().map_err(|_| "bad --top")?); }
            _ => return Ok(false),
        }
        Ok(true)
    }
}

enum Cmd {
    Render {
        inputs: Vec<PathBuf>,
        config: Option<PathBuf>,
        overlay: Option<bool>,
        out: PathBuf,
        x_expr: Option<String>,
        x_range: Option<(f64, f64)>,
        y_scale: YScale,
        smooth: Option<SmoothMode>,
        panels_raw: Vec<String>,
        size: Option<(u32, u32)>,
        cols: Option<usize>,
        title: Option<String>,
        labels: Vec<String>,
        prune_empty: bool,
        delta_vs: Option<String>,
        mask_zero: bool,
        y_clip: Option<(f64, f64)>,
        filter: SetFilter,
    },
    Rank {
        runs_dir: Option<PathBuf>,
        filter: SetFilter,
        json: bool,
    },
    Zoom {
        manifest: PathBuf,
        panel_id: String,
        out: PathBuf,
        x_expr: Option<String>,
        x_range: Option<(f64, f64)>,
        y_range: Option<(f64, f64)>,
        y2_range: Option<(f64, f64)>,
        scale: Option<String>,
        smooth: Option<SmoothMode>,
        add_y: Vec<String>,
        add_y2: Vec<String>,
        size: Option<(u32, u32)>,
        delta_vs: Option<String>,
        mask_zero: Option<bool>,
        y_clip: Option<(f64, f64)>,
    },
    Summary {
        inputs: Vec<PathBuf>,
        x_expr: String,
        metrics: Vec<String>,
        json: bool,
    },
    Gallery {
        inputs: Vec<PathBuf>,
        media_name: Option<String>,
        labels: Vec<String>,
        cols: Option<usize>,
        tile_w: Option<u32>,
        out: PathBuf,
    },
    IngestHist {
        ring_path: PathBuf,
        out_jsonl: PathBuf,
        parent_pid: Option<u32>,
    },
    Hist {
        input: PathBuf,
        out: PathBuf,
        mode: HistMode,
        symlog: bool,
        group_scale: bool,
        sort: HistSort,
        top: Option<usize>,
        layers: Vec<String>,
        step: Option<i64>,
        size: Option<(u32, u32)>,
        cols: Option<usize>,
        title: Option<String>,
        summary: bool,
        json: bool,
    },
    Spec {
        input: PathBuf,
        out: PathBuf,
        mode: SpecMode,
        layers: Vec<String>,
        size: Option<(u32, u32)>,
        cols: Option<usize>,
        title: Option<String>,
        summary: bool,
        json: bool,
    },
}

fn usage() -> ! {
    eprintln!(
        "\
runviz — minimal headless agent telemetry (Rust)

USAGE:
  runviz render <run_or_jsonl>... [-c spec.toon|json] -o <out.webp|png> [OPTIONS]
      --overlay             Overlay inputs as separate runs (default: stitch + auto-follow resume_from)
      --x <expr>            X-axis column or equation (step, epoch, wall_s, dt_s, clock_s, 'wall_s/3600*8.76')
      --x-range <min:max>   Zoom X window
      --y-scale <mode>      Default Y scale: lin | log | symlog
      --smooth <mode>       off | ema:<alpha> | roll:<win>  (raw drawn underneath at 22% alpha)
      -p, --panel <spec>    Repeatable: '[line:|scatter:|hist:][Title=][lo:hi][log:]e1,e2 | [lo:hi][log:]e3'
      --size <WxH>          Canvas pixels (default 1600x960)   --cols <N>   --title <text>
      --labels <a,b,c>      Optional short run keys for --overlay (otherwise auto-deduced + short hash ID)
      --prune-empty         Drop missing series/panels and auto-reflow grid rows & canvas height
      --delta-vs <ref>      Plot arm(x) - ref(x) interpolated at matching X (ref = label or 0-based index)
      --mask-zero           Treat exact 0.0 values as missing/NaN (cleans wrapped-bridge 0.0 sentinels)
      --y-clip <lo:hi>      Percentile auto-envelope for Y bounds (e.g. 0:92 or 2:98) with clip badge
      -s, --sets <file>     Named run-sets .toon file (with --set <name>, --where <pred>, --by <expr>, --top <N>)

  runviz rank [runs_dir] [-s sets.toon --set <name>] [--where <pred>] [--by max(col)] [--top N] [--json]

  runviz zoom <dash.toon> <panel_id> -o <zoom.webp> [--x-range a:b] [--y-range a:b] [--y2-range a:b]
           [--scale lin|log] [--x <expr>] [--smooth <mode>] [--add <expr>] [--add-y2 <expr>] [--size WxH]

  runviz summary <run_or_jsonl>... [--x <expr>] [--metrics m1,m2] [--json]
  runviz gallery <img_or_run>... [--media <name>] [--labels 'Ep 1|Ep 2'] -o <strip.webp>

  runviz hist <run_dir_or_hist_jsonl> -o <out.webp> [OPTIONS]
      --mode <m>            histmap (default) | ridgeline | layerhist | diffmap | tail
      --scale <s|l>         lin (default) | symlog (exact Jacobian PDF + collision-free ticks)
      --no-group-scale      Disable automatic scale grouping in --mode layerhist
      --sort <k>            Order layers: name (default) | drift | kurt | crest | rms_delta
      --top <N>             Limit to top N layers after --sort
      --layers <p1,p2>      Glob or substring filter on layer names (e.g. 'act/*,*attn*')
      --step <N>            Target step for --mode layerhist (defaults to latest step)
      --size <WxH>          Canvas pixels (default 1800xAuto)   --cols <N>   --title <text>
      --summary [--json]    Print compact health/W1-drift/quantile/crest summary table

  runviz spec <run_dir_or_spectra_jsonl> -o <out.webp> [OPTIONS]
      --mode <m>            scree (default, log-log singular/eigenvalues) | specmap (2D over time)
      --layers <p1,p2>      Glob or substring filter on layer names
      --size <WxH>          --cols <N>   --title <text>   --summary [--json]

  runviz ingest-hist <ring_file> <out_histograms.jsonl> [--parent-pid <PID>]
      Background POSIX mmap ring-buffer consumer (auto-spawned by Python run.hist())"
    );
    process::exit(2);
}

fn req<'a>(args: &'a [String], i: usize, flag: &str) -> Result<&'a str, String> {
    args.get(i).map(|s| s.as_str()).ok_or_else(|| format!("missing value for {flag}"))
}

fn parse_args() -> Result<Cmd, String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help") { usage(); }
    match args[0].as_str() {
        "render" | "plot" => parse_render(&args[1..]),
        "rank" | "top" | "ls" => parse_rank(&args[1..]),
        "zoom" => parse_zoom(&args[1..]),
        "summary" => parse_summary(&args[1..]),
        "gallery" => parse_gallery(&args[1..]),
        "hist" | "histmap" | "dist" => parse_hist(&args[1..]),
        "spec" | "spectrum" | "svd" | "eig" => parse_spec(&args[1..]),
        "ingest-hist" => parse_ingest_hist(&args[1..]),
        other => Err(format!("unknown subcommand '{other}' (use render, rank, zoom, summary, gallery, hist, spec, or ingest-hist)")),
    }
}

fn parse_render(args: &[String]) -> Result<Cmd, String> {
    let (mut inputs, mut panels_raw, mut labels) = (Vec::new(), Vec::new(), Vec::new());
    let (mut config, mut overlay, mut x_expr, mut x_range, mut smooth, mut size, mut cols, mut title) =
        (None, None, None, None, None, None, None, None);
    let mut filter = SetFilter::default();
    let mut y_scale = YScale::Linear;
    let mut prune_empty = false;
    let (mut delta_vs, mut mask_zero, mut y_clip) = (None, false, None);
    let mut out = PathBuf::from("telemetry.webp");
    let mut i = 0;
    while i < args.len() {
        if filter.try_parse(args, &mut i)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "-c" | "--config" => { i += 1; config = Some(PathBuf::from(req(args, i, "--config")?)); }
            "--overlay" | "--compare" => overlay = Some(true),
            "--stitch" => overlay = Some(false),
            "-o" | "--out" => { i += 1; out = PathBuf::from(req(args, i, "--out")?); }
            "--x" => { i += 1; x_expr = Some(req(args, i, "--x")?.into()); }
            "--x-range" => { i += 1; x_range = Some(parse_range(req(args, i, "--x-range")?)?); }
            "--y-scale" => { i += 1; y_scale = YScale::parse(req(args, i, "--y-scale")?)?; }
            "--smooth" => { i += 1; smooth = Some(SmoothMode::parse(req(args, i, "--smooth")?)?); }
            "-p" | "--panel" => { i += 1; panels_raw.push(req(args, i, "--panel")?.into()); }
            "--size" => { i += 1; size = Some(parse_size(req(args, i, "--size")?)?); }
            "--cols" => { i += 1; cols = Some(req(args, i, "--cols")?.parse().map_err(|_| "bad --cols")?); }
            "--title" => { i += 1; title = Some(req(args, i, "--title")?.into()); }
            "--labels" => {
                i += 1;
                labels = req(args, i, "--labels")?
                    .split([',', '|'])
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
            }
            "--prune-empty" => prune_empty = true,
            "--delta-vs" => { i += 1; delta_vs = Some(req(args, i, "--delta-vs")?.into()); }
            "--mask-zero" | "--drop-zero" => mask_zero = true,
            "--y-clip" => { i += 1; y_clip = Some(parse_range(req(args, i, "--y-clip")?)?); }
            "-h" | "--help" => usage(),
            f if f.starts_with('-') => return Err(format!("unknown flag '{f}'")),
            p => inputs.push(PathBuf::from(p)),
        }
        i += 1;
    }
    Ok(Cmd::Render {
        inputs, config, overlay, out, x_expr, x_range, y_scale, smooth, panels_raw, size, cols, title, labels,
        prune_empty, delta_vs, mask_zero, y_clip, filter,
    })
}

fn parse_rank(args: &[String]) -> Result<Cmd, String> {
    let mut runs_dir = None;
    let mut filter = SetFilter::default();
    let mut json = false;
    let mut i = 0;
    while i < args.len() {
        if filter.try_parse(args, &mut i)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--json" => json = true,
            "-h" | "--help" => usage(),
            f if f.starts_with('-') => return Err(format!("unknown flag '{f}'")),
            p => runs_dir = Some(PathBuf::from(p)),
        }
        i += 1;
    }
    Ok(Cmd::Rank { runs_dir, filter, json })
}

fn parse_zoom(args: &[String]) -> Result<Cmd, String> {
    if args.len() < 2 { return Err("zoom requires <manifest.toon> <panel_id>".into()); }
    let manifest = PathBuf::from(&args[0]);
    let panel_id = args[1].clone();
    let mut out = PathBuf::from(format!("zoom_{panel_id}.webp"));
    let (mut x_expr, mut x_range, mut y_range, mut y2_range, mut scale, mut smooth, mut size) =
        (None, None, None, None, None, None, None);
    let (mut delta_vs, mut mask_zero, mut y_clip) = (None, None, None);
    let (mut add_y, mut add_y2) = (Vec::new(), Vec::new());
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--out" => { i += 1; out = PathBuf::from(req(args, i, "--out")?); }
            "--x" => { i += 1; x_expr = Some(req(args, i, "--x")?.into()); }
            "--x-range" => { i += 1; x_range = Some(parse_range(req(args, i, "--x-range")?)?); }
            "--y-range" => { i += 1; y_range = Some(parse_range(req(args, i, "--y-range")?)?); }
            "--y2-range" => { i += 1; y2_range = Some(parse_range(req(args, i, "--y2-range")?)?); }
            "--scale" | "--y-scale" => { i += 1; scale = Some(req(args, i, "--scale")?.into()); }
            "--smooth" => { i += 1; smooth = Some(SmoothMode::parse(req(args, i, "--smooth")?)?); }
            "--add" => { i += 1; add_y.push(req(args, i, "--add")?.into()); }
            "--add-y2" => { i += 1; add_y2.push(req(args, i, "--add-y2")?.into()); }
            "--size" => { i += 1; size = Some(parse_size(req(args, i, "--size")?)?); }
            "--delta-vs" => { i += 1; delta_vs = Some(req(args, i, "--delta-vs")?.into()); }
            "--mask-zero" | "--drop-zero" => mask_zero = Some(true),
            "--no-mask-zero" => mask_zero = Some(false),
            "--y-clip" => { i += 1; y_clip = Some(parse_range(req(args, i, "--y-clip")?)?); }
            "-h" | "--help" => usage(),
            f => return Err(format!("unknown zoom flag '{f}'")),
        }
        i += 1;
    }
    Ok(Cmd::Zoom {
        manifest, panel_id, out, x_expr, x_range, y_range, y2_range, scale, smooth, add_y, add_y2, size,
        delta_vs, mask_zero, y_clip,
    })
}

fn parse_summary(args: &[String]) -> Result<Cmd, String> {
    let (mut inputs, mut metrics) = (Vec::new(), Vec::new());
    let mut x_expr = "step".to_string();
    let mut json = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--x" => { i += 1; x_expr = req(args, i, "--x")?.into(); }
            "-m" | "--metrics" => {
                i += 1;
                metrics.extend(req(args, i, "--metrics")?.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()));
            }
            "--json" => json = true,
            "-h" | "--help" => usage(),
            f if f.starts_with('-') => return Err(format!("unknown flag '{f}'")),
            p => inputs.push(PathBuf::from(p)),
        }
        i += 1;
    }
    if inputs.is_empty() { return Err("summary requires at least one run/jsonl".into()); }
    Ok(Cmd::Summary { inputs, x_expr, metrics, json })
}

fn parse_gallery(args: &[String]) -> Result<Cmd, String> {
    let (mut inputs, mut labels) = (Vec::new(), Vec::new());
    let (mut media_name, mut cols, mut tile_w) = (None, None, None);
    let mut out = PathBuf::from("gallery.webp");
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--out" => { i += 1; out = PathBuf::from(req(args, i, "--out")?); }
            "--media" => { i += 1; media_name = Some(req(args, i, "--media")?.into()); }
            "--labels" => { i += 1; labels = req(args, i, "--labels")?.split('|').map(|s| s.trim().into()).collect(); }
            "--cols" => { i += 1; cols = Some(req(args, i, "--cols")?.parse().map_err(|_| "bad --cols")?); }
            "--tile-width" => { i += 1; tile_w = Some(req(args, i, "--tile-width")?.parse().map_err(|_| "bad --tile-width")?); }
            "-h" | "--help" => usage(),
            f if f.starts_with('-') => return Err(format!("unknown flag '{f}'")),
            p => inputs.push(PathBuf::from(p)),
        }
        i += 1;
    }
    if inputs.is_empty() { return Err("gallery requires at least one image or run dir".into()); }
    Ok(Cmd::Gallery { inputs, media_name, labels, cols, tile_w, out })
}

fn parse_ingest_hist(args: &[String]) -> Result<Cmd, String> {
    let mut pos = Vec::new();
    let mut parent_pid = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--parent-pid" => {
                i += 1;
                parent_pid = Some(req(args, i, "--parent-pid")?.parse().map_err(|_| "bad --parent-pid")?);
            }
            "-h" | "--help" => usage(),
            f if f.starts_with('-') => return Err(format!("unknown ingest-hist flag '{f}'")),
            p => pos.push(PathBuf::from(p)),
        }
        i += 1;
    }
    if pos.len() < 2 {
        return Err("ingest-hist requires <ring_file> <out_histograms.jsonl>".into());
    }
    Ok(Cmd::IngestHist {
        ring_path: pos[0].clone(),
        out_jsonl: pos[1].clone(),
        parent_pid,
    })
}

fn parse_hist(args: &[String]) -> Result<Cmd, String> {
    let mut input: Option<PathBuf> = None;
    let mut out = PathBuf::from("histograms.webp");
    let mut mode = HistMode::Histmap;
    let mut symlog = false;
    let mut group_scale = true;
    let mut sort = HistSort::Name;
    let mut top = None;
    let mut layers = Vec::new();
    let (mut step, mut size, mut cols, mut title) = (None, None, None, None);
    let (mut summary, mut json) = (false, false);
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--out" => { i += 1; out = PathBuf::from(req(args, i, "--out")?); }
            "--mode" | "-m" => { i += 1; mode = HistMode::parse(req(args, i, "--mode")?)?; }
            "--scale" => {
                i += 1;
                match req(args, i, "--scale")?.trim().to_ascii_lowercase().as_str() {
                    "lin" | "linear" => symlog = false,
                    "symlog" | "log" => symlog = true,
                    other => return Err(format!("invalid --scale '{other}' (use lin or symlog)")),
                }
            }
            "--group-scale" => group_scale = true,
            "--no-group-scale" => group_scale = false,
            "--sort" => { i += 1; sort = HistSort::parse(req(args, i, "--sort")?)?; }
            "--top" => { i += 1; top = Some(req(args, i, "--top")?.parse().map_err(|_| "bad --top")?); }
            "--layers" | "--layer" | "-l" => {
                i += 1;
                layers.extend(
                    req(args, i, "--layers")?
                        .split(',')
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty()),
                );
            }
            "--step" => { i += 1; step = Some(req(args, i, "--step")?.parse().map_err(|_| "bad --step")?); }
            "--size" => { i += 1; size = Some(parse_size(req(args, i, "--size")?)?); }
            "--cols" => { i += 1; cols = Some(req(args, i, "--cols")?.parse().map_err(|_| "bad --cols")?); }
            "--title" => { i += 1; title = Some(req(args, i, "--title")?.into()); }
            "--summary" => summary = true,
            "--json" => { summary = true; json = true; }
            "-h" | "--help" => usage(),
            f if f.starts_with('-') => return Err(format!("unknown hist flag '{f}'")),
            p => input = Some(PathBuf::from(p)),
        }
        i += 1;
    }
    let input = input.ok_or("hist requires <run_dir_or_hist_jsonl>")?;
    Ok(Cmd::Hist { input, out, mode, symlog, group_scale, sort, top, layers, step, size, cols, title, summary, json })
}

fn parse_spec(args: &[String]) -> Result<Cmd, String> {
    let mut input: Option<PathBuf> = None;
    let mut out = PathBuf::from("spectra.webp");
    let mut mode = SpecMode::Scree;
    let mut layers = Vec::new();
    let (mut size, mut cols, mut title) = (None, None, None);
    let (mut summary, mut json) = (false, false);
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--out" => { i += 1; out = PathBuf::from(req(args, i, "--out")?); }
            "--mode" | "-m" => { i += 1; mode = SpecMode::parse(req(args, i, "--mode")?)?; }
            "--layers" | "--layer" | "-l" => {
                i += 1;
                layers.extend(
                    req(args, i, "--layers")?
                        .split(',')
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty()),
                );
            }
            "--size" => { i += 1; size = Some(parse_size(req(args, i, "--size")?)?); }
            "--cols" => { i += 1; cols = Some(req(args, i, "--cols")?.parse().map_err(|_| "bad --cols")?); }
            "--title" => { i += 1; title = Some(req(args, i, "--title")?.into()); }
            "--summary" => summary = true,
            "--json" => { summary = true; json = true; }
            "-h" | "--help" => usage(),
            f if f.starts_with('-') => return Err(format!("unknown spec flag '{f}'")),
            p => input = Some(PathBuf::from(p)),
        }
        i += 1;
    }
    let input = input.ok_or("spec requires <run_dir_or_spectra_jsonl>")?;
    Ok(Cmd::Spec { input, out, mode, layers, size, cols, title, summary, json })
}

fn sidecar_toon_path(out: &Path) -> PathBuf {
    let mut p = out.to_path_buf();
    p.set_extension("toon");
    p
}

fn load_tables(paths: &[PathBuf], overlay: bool) -> Result<Vec<Table>, String> {
    let loaded: Vec<Table> = paths.iter().map(|p| Table::load_path(p)).collect::<Result<Vec<_>, _>>()?;
    if overlay { Ok(loaded) } else { Ok(vec![Table::stitch(loaded)?]) }
}

fn resolve_run_set(runs_dir: Option<PathBuf>, f: SetFilter) -> Result<(Vec<sets::RunEntry>, String), String> {
    let mut base_dir = runs_dir;
    let mut where_preds = f.where_preds;
    let mut final_rank = f.rank_by;
    let mut final_top = f.top;
    if let Some(sf) = f.sets_file {
        let parsed = RunSetFile::load(&sf)?;
        if base_dir.is_none() {
            base_dir = parsed.runs_dir;
        }
        if let Some(sname) = f.set_name {
            let sp = parsed.sets.get(&sname).ok_or_else(|| {
                let avail: Vec<&str> = parsed.sets.keys().map(String::as_str).collect();
                format!("run set '{sname}' not found in {} (available: {})", sf.display(), avail.join(", "))
            })?;
            let mut merged = sp.where_preds.clone();
            merged.extend(where_preds);
            where_preds = merged;
            if final_rank.is_none() { final_rank = sp.rank_by.clone(); }
            if final_top.is_none() { final_top = sp.top; }
        }
    } else if f.set_name.is_some() {
        return Err("--set requires -s/--sets <sets.toon>".into());
    }
    let dir = base_dir.ok_or("missing runs directory (pass <runs_dir> or set runs_dir: in sets.toon)")?;
    select_runs(&dir, &where_preds, final_rank.as_deref(), final_top)
}

fn dispatch(cmd: Cmd) -> Result<(), String> {
    let t0 = Instant::now();
    match cmd {
        Cmd::Rank { runs_dir, filter, json } => {
            let (entries, rank_expr) = resolve_run_set(runs_dir, filter)?;
            print_rank_table(&entries, &rank_expr, json)
        }
        Cmd::Render {
            inputs, config, overlay, out, x_expr, x_range, y_scale, smooth, panels_raw, size, cols, title, labels,
            prune_empty, delta_vs, mask_zero, y_clip, filter,
        } => {
            let mut spec = match config {
                Some(cp) => RenderSpec::load(&cp)?,
                None => RenderSpec::default(),
            };
            if let Some(o) = overlay { spec.overlay = o; }
            if let Some(x) = x_expr { spec.x = x; }
            if let Some(xr) = x_range { spec.x_range = Some(xr); }
            if let Some(sm) = smooth { spec.smooth = sm; }
            if let Some((w, h)) = size { spec.width = w; spec.height = h; }
            if let Some(c) = cols { spec.cols = Some(c); }
            if let Some(t) = title { spec.title = Some(t); }
            if let Some(dv) = delta_vs { spec.delta_vs = Some(dv); }
            if mask_zero { spec.mask_zero = true; }
            if let Some(yc) = y_clip { spec.y_clip = Some(yc); }
            if !labels.is_empty() { spec.labels = labels.clone(); }

            let mut tables: Vec<Table> = if filter.is_active() {
                let rd = if inputs.len() == 1 && inputs[0].is_dir() { Some(inputs[0].clone()) } else { None };
                let (entries, _) = resolve_run_set(rd, filter)?;
                if entries.is_empty() {
                    return Err("run set matched 0 runs".into());
                }
                if overlay.is_none() && entries.len() > 1 {
                    spec.overlay = true;
                }
                spec.runs = entries
                    .iter()
                    .map(|e| fs::canonicalize(&e.path).unwrap_or_else(|_| e.path.clone()).display().to_string())
                    .collect();
                if spec.overlay {
                    entries.into_iter().map(|e| e.table).collect()
                } else {
                    vec![Table::stitch(entries.into_iter().map(|e| e.table).collect())?]
                }
            } else {
                let run_paths: Vec<PathBuf> = if !inputs.is_empty() {
                    spec.runs = inputs.iter().map(|p| fs::canonicalize(p).unwrap_or_else(|_| p.clone()).display().to_string()).collect();
                    inputs
                } else if !spec.runs.is_empty() {
                    spec.runs.iter().map(PathBuf::from).collect()
                } else {
                    return Err("render requires at least one run dir, jsonl input, or --sets/--where".into());
                };
                load_tables(&run_paths, spec.overlay)?
            };
            for (i, lbl) in spec.labels.iter().enumerate() {
                if let Some(t) = tables.get_mut(i) {
                    t.name = lbl.clone();
                }
            }
            if spec.x == "step" && !tables[0].cols.contains_key("step") {
                spec.x = "_idx".into();
            }
            if !panels_raw.is_empty() {
                let start = spec.panels.len();
                for (i, raw) in panels_raw.iter().enumerate() {
                    spec.panels.push(PanelSpec::parse_cli(raw, start + i, y_scale)?);
                }
            } else if spec.panels.is_empty() {
                for (i, m) in tables[0].auto_metrics(&spec.x, 12).into_iter().enumerate() {
                    spec.panels.push(PanelSpec::parse_cli(&m, i, y_scale)?);
                }
            }

            if prune_empty {
                let rep = prune_empty_panels(&tables, &mut spec)?;
                if rep.dropped_panels > 0 || rep.dropped_series > 0 {
                    eprintln!(
                        "[runviz] pruned {} empty panel(s), {} missing series ({} -> {} panels, height {} -> {})",
                        rep.dropped_panels,
                        rep.dropped_series,
                        rep.orig_panels,
                        rep.kept_panels,
                        rep.orig_height,
                        rep.new_height,
                    );
                }
            }

            render_spec(&tables, &spec, &out)?;
            let manifest_path = sidecar_toon_path(&out);
            fs::write(&manifest_path, spec.to_toon()).map_err(|e| format!("write manifest: {e}"))?;
            let kb = fs::metadata(&out).map(|m| m.len() as f64 / 1024.0).unwrap_or(0.0);
            eprintln!(
                "[runviz] rendered {} panels ({} rows) -> {} ({:.1} KiB, manifest {}) in {:.1}ms",
                spec.panels.len(),
                tables.iter().map(|t| t.len).sum::<usize>(),
                out.display(),
                kb,
                manifest_path.display(),
                t0.elapsed().as_secs_f64() * 1000.0,
            );
            Ok(())
        }
        Cmd::Zoom {
            manifest, panel_id, out, x_expr, x_range, y_range, y2_range, scale, smooth, add_y, add_y2, size,
            delta_vs, mask_zero, y_clip,
        } => {
            let mut spec = RenderSpec::load(&manifest)?;
            let mut panel = spec
                .panels
                .iter()
                .find(|p| p.id == panel_id)
                .cloned()
                .ok_or_else(|| {
                    let ids = spec.panels.iter().map(|p| p.id.as_str()).collect::<Vec<_>>().join(", ");
                    format!("panel '{panel_id}' not found in {} (available: {ids})", manifest.display())
                })?;
            if let Some(x) = x_expr { spec.x = x; }
            if let Some(xr) = x_range { spec.x_range = Some(xr); }
            if let Some(yr) = y_range { panel.y_range = Some(yr); }
            if let Some(y2r) = y2_range { panel.y2_range = Some(y2r); }
            if let Some(sc) = scale {
                let (s1, s2) = parse_dual_scale(&sc, panel.y_scale)?;
                panel.y_scale = s1;
                panel.y2_scale = s2;
            }
            if let Some(sm) = smooth { spec.smooth = sm; }
            if let Some(dv) = delta_vs { spec.delta_vs = Some(dv); }
            if let Some(mz) = mask_zero { spec.mask_zero = mz; }
            if let Some(yc) = y_clip { spec.y_clip = Some(yc); }
            panel.y_exprs.extend(add_y);
            panel.y2_exprs.extend(add_y2);

            let (w, h) = size.unwrap_or((1000, 480));
            spec.width = w;
            spec.height = h;
            spec.cols = Some(1);
            spec.title = Some(format!("zoom [{}] {}", panel.id, panel.title));
            spec.panels = vec![panel];

            let run_paths: Vec<PathBuf> = spec.runs.iter().map(PathBuf::from).collect();
            let mut tables = load_tables(&run_paths, spec.overlay)?;
            for (i, lbl) in spec.labels.iter().enumerate() {
                if let Some(t) = tables.get_mut(i) {
                    t.name = lbl.clone();
                }
            }
            render_spec(&tables, &spec, &out)?;
            let kb = fs::metadata(&out).map(|m| m.len() as f64 / 1024.0).unwrap_or(0.0);
            eprintln!("[runviz] zoomed [{}] -> {} ({:.1} KiB) in {:.1}ms", panel_id, out.display(), kb, t0.elapsed().as_secs_f64() * 1000.0);
            Ok(())
        }
        Cmd::Summary { inputs, x_expr, metrics, json } => {
            let tables = load_tables(&inputs, false)?;
            let table = &tables[0];
            let x_final = if x_expr == "step" && !table.cols.contains_key("step") { "_idx".into() } else { x_expr };
            run_summary(table, &x_final, &metrics, json)
        }
        Cmd::Gallery { inputs, media_name, labels, cols, tile_w, out } => {
            let (img_paths, img_labels) = if let Some(mname) = media_name {
                let tables = load_tables(&inputs, false)?;
                let mut ps = Vec::new();
                let mut ls = Vec::new();
                for m in tables[0].media.iter().filter(|m| m.name == mname) {
                    ps.push(m.path.clone());
                    ls.push(if m.caption.is_empty() { format!("step {}", m.step) } else { format!("step {} · {}", m.step, m.caption) });
                }
                if ps.is_empty() { return Err(format!("no logged media named '{mname}'")); }
                (ps, if labels.is_empty() { ls } else { labels })
            } else {
                (inputs, labels)
            };
            render_gallery(&img_paths, &img_labels, cols, tile_w, &out)?;
            let kb = fs::metadata(&out).map(|m| m.len() as f64 / 1024.0).unwrap_or(0.0);
            eprintln!("[runviz] gallery ({} imgs) -> {} ({:.1} KiB) in {:.1}ms", img_paths.len(), out.display(), kb, t0.elapsed().as_secs_f64() * 1000.0);
            Ok(())
        }
        Cmd::IngestHist { ring_path, out_jsonl, parent_pid } => {
            run_ingest_hist(&ring_path, &out_jsonl, parent_pid)
        }
        Cmd::Hist { input, out, mode, symlog, group_scale, sort, top, layers, step, size, cols, title, summary, json } => {
            let all = load_histograms(&input)?;
            let selected = filter_layers(&all, &layers);
            if selected.is_empty() {
                return Err(format!(
                    "no layers matched {:?} (available: {} layers)",
                    layers,
                    all.len()
                ));
            }
            let ordered = order_layers(&selected, sort, top);
            if summary {
                return print_hist_summary(&ordered, json);
            }
            let (width, height) = match size {
                Some((w, h)) => (w, Some(h)),
                None => (1800, None),
            };
            let opts = HistRenderOpts { mode, symlog, group_scale, step, width, height, cols, title };
            render_histograms(&ordered, &opts, &out)?;
            let kb = fs::metadata(&out).map(|m| m.len() as f64 / 1024.0).unwrap_or(0.0);
            let total_recs: usize = ordered.iter().map(|(_, v)| v.len()).sum();
            eprintln!(
                "[runviz] hist ({:?}, {} layers, {} snapshots) -> {} ({:.1} KiB) in {:.1}ms",
                mode,
                ordered.len(),
                total_recs,
                out.display(),
                kb,
                t0.elapsed().as_secs_f64() * 1000.0,
            );
            Ok(())
        }
        Cmd::Spec { input, out, mode, layers, size, cols, title, summary, json } => {
            let all = load_spectra(&input)?;
            let selected = filter_spec_layers(&all, &layers);
            if selected.is_empty() {
                return Err(format!(
                    "no spectrum layers matched {:?} (available: {} layers)",
                    layers,
                    all.len()
                ));
            }
            if summary {
                return print_spec_summary(&selected, json);
            }
            let (width, height) = match size {
                Some((w, h)) => (w, Some(h)),
                None => (1800, None),
            };
            let opts = SpecRenderOpts { mode, width, height, cols, title };
            render_spectra(&selected, &opts, &out)?;
            let kb = fs::metadata(&out).map(|m| m.len() as f64 / 1024.0).unwrap_or(0.0);
            let total_recs: usize = selected.iter().map(|(_, v)| v.len()).sum();
            eprintln!(
                "[runviz] spec ({:?}, {} layers, {} snapshots) -> {} ({:.1} KiB) in {:.1}ms",
                mode,
                selected.len(),
                total_recs,
                out.display(),
                kb,
                t0.elapsed().as_secs_f64() * 1000.0,
            );
            Ok(())
        }
    }
}

fn main() {
    if let Err(err) = parse_args().and_then(dispatch) {
        eprintln!("runviz error: {err}");
        process::exit(1);
    }
}

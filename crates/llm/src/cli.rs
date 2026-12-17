//! Native zero-Python `cozy-llama` executor binary.
//!
//! Modes:
//! 1. **Engine executor-api IPC seam**: `cozy-llama --connect <ENDPOINT> --root <dir>` (or `--socket <path> --root <dir>`, or `--listen <path> --root <dir>`)
//! 2. **Standalone generation & benchmark**: `cozy-llama --generate (--store <dir> [--header <sha256>] | --gguf <path>) [--mmproj <path>] --prompt "..." --max-tokens 64 --temperature 0.0`
//! 3. **CPU metadata inspection**: `cozy-llama --inspect-store <dir> --header <sha256>`
//! 4. **Runtime self-check**: `cozy-llama --self-check [--require-gpu] [--json]`

#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use clap::Parser;
use crate::allocator::{AccountingBackend, AllocatorBridge};
use crate::engine::EngineConfig;
use crate::loader::{open_checkpoint_by_id, GgufMetadataPlan};
use crate::mmproj::{checkpoint_has_bundled_mmproj, checkpoint_has_vision_encoder};
use crate::server::ExecutorServer;
use tensorfs::store::{Checkpoint, Store};

#[derive(Debug, Parser)]
#[command(
    name = "cozy-llama",
    version,
    about = "Zero-Python Rust varena-backed llama.cpp executor (text, libmtmd vision, hidden-state extraction)"
)]
struct Cli {
    /// Connect to an Engine/Calcifer `executor-api` listener endpoint (Unix domain socket on
    /// Linux/macOS, Windows Named Pipe on Windows). `--socket` is accepted as an alias.
    #[arg(long = "connect", alias = "socket", value_name = "ENDPOINT", conflicts_with = "listen")]
    connect: Option<PathBuf>,

    /// Bind a standalone cross-platform `executor-api` IPC listener at `<PATH>` (Unix domain
    /// socket on Linux/macOS, Windows Named Pipe on Windows) for standalone testing.
    #[arg(long = "listen", value_name = "PATH", conflicts_with = "connect")]
    listen: Option<PathBuf>,

    /// Serve multiple sequential/concurrent clients on `--listen` while keeping loaded models and
    /// the GPU CUDA context warm across client disconnects and model switches.
    #[arg(long = "multi-client", requires = "listen")]
    multi_client: bool,

    /// Maximum number of constructions kept loaded simultaneously in VRAM (LRU eviction before
    /// loading a replacement; defaults to 1 when `--multi-client` is enabled and no
    /// `--max-vram-bytes` / `COZY_LLAMA_MAX_VRAM_BYTES` budget is configured).
    #[arg(long = "max-loaded")]
    max_loaded: Option<usize>,

    /// Maximum cumulative resident VRAM footprint (in bytes) for multi-TE/PE LRU residency
    /// (also configurable via `COZY_LLAMA_MAX_VRAM_BYTES`). When set > 0, `cozy-llama` keeps
    /// multiple distinct models warm simultaneously and evicts only the oldest LRU weight set(s)
    /// needed until `sum(resident) + incoming_bytes <= max_vram_bytes` (still respecting
    /// `--max-loaded` when explicitly set > 0).
    #[arg(long = "max-vram-bytes", value_name = "BYTES")]
    max_vram_bytes: Option<u64>,

    /// Optional idle shutdown timeout in seconds for `--multi-client` when 0 clients are connected.
    #[arg(long = "idle-timeout-secs", requires = "multi_client")]
    idle_timeout_secs: Option<u64>,

    /// Executor working root directory.
    #[arg(long, default_value = ".")]
    root: PathBuf,

    /// Inspect a TensorFS store checkpoint and print its in-memory GGUF plan JSON (no GPU needed).
    #[arg(long)]
    inspect_store: Option<PathBuf>,

    /// Run standalone text generation / parity benchmark (requires `--features llama`).
    #[arg(long)]
    generate: bool,

    /// TensorFS store directory for `--generate` (zero `.gguf` files on disk).
    #[arg(long)]
    store: Option<PathBuf>,

    /// Checkpoint header digest (`sha256:<hex>` or `<hex>`) for `--inspect-store` or `--generate --store`.
    #[arg(long)]
    header: Option<String>,

    /// Named TensorFS model ref (`org/name`) for `--generate --store` when `--header` is omitted.
    #[arg(long)]
    model_ref: Option<String>,

    /// Raw `.gguf` model file path for `--generate` (A/B parity comparison vs stock `llama-cli`).
    #[arg(long)]
    gguf: Option<PathBuf>,

    /// Optional `mmproj` GGUF vision projector file for `libmtmd` multimodal conditioning.
    #[arg(long)]
    mmproj: Option<PathBuf>,

    /// Optional component name inside the checkpoint (defaults to the first component).
    #[arg(long)]
    component: Option<String>,

    /// Prompt string for `--generate`.
    #[arg(long)]
    prompt: Option<String>,

    /// Read prompt text from a UTF-8 file for `--generate`.
    #[arg(long)]
    prompt_file: Option<PathBuf>,

    /// Maximum tokens to generate.
    #[arg(long, default_value_t = 64)]
    max_tokens: u32,

    /// Sampling temperature (`0.0` = deterministic greedy decoding).
    #[arg(long, default_value_t = 0.0)]
    temperature: f32,

    /// Nucleus sampling threshold (`top_p`, ignored when `temperature == 0.0`).
    #[arg(long, default_value_t = 1.0)]
    top_p: f32,

    /// Optional top-k sampling cutoff (`0` / omitted = disabled).
    #[arg(long)]
    top_k: Option<i32>,

    /// Optional presence penalty wired into `llama_sampler_init_penalties` (e.g. `1.5`).
    #[arg(long)]
    presence_penalty: Option<f32>,

    /// Optional 1-based transformer layer cap (`max_layer`): prunes trailing layers `>= max_layer`.
    #[arg(long)]
    max_layer: Option<usize>,

    /// Omit `output.weight` / `output.bias` (`lm_head`) at load time (hidden-state extraction).
    #[arg(long)]
    skip_lm_head: bool,

    /// RNG seed for stochastic sampling (`temperature > 0.0`).
    #[arg(long, default_value_t = 0)]
    seed: u32,

    /// Stop sequence (repeatable).
    #[arg(long)]
    stop: Vec<String>,

    /// Context window length (`n_ctx`).
    #[arg(long, default_value_t = 4096)]
    n_ctx: u32,

    /// Logical batch size (`n_batch`) for chunked prefill.
    #[arg(long, default_value_t = 512)]
    n_batch: u32,

    /// Physical micro-batch size (`n_ubatch`).
    #[arg(long, default_value_t = 512)]
    n_ubatch: u32,

    /// GPU layers to offload (`-1` = all layers when built with `--features cuda` or `--features metal`, `0` = CPU).
    #[arg(long)]
    n_gpu_layers: Option<i32>,

    /// CUDA device ordinal.
    #[arg(long, default_value_t = 0)]
    device: i32,

    /// CPU thread count (`0` = libllama default).
    #[arg(long, default_value_t = 0)]
    n_threads: i32,

    /// Optional allocator budget cap in MiB (for constrained VRAM / co-residency tests).
    #[arg(long)]
    budget_mb: Option<u64>,

    /// Optional TensorFS store directory passed by Engine (replaces `TENSORFS_HOME`, `cr-365`).
    #[arg(long = "tensorfs-store", value_name = "DIR")]
    tensorfs_store: Option<PathBuf>,

    /// Optional comma-separated operator-declared local origins passed by Engine
    /// (replaces `TENSORFS_LOCAL_ORIGINS`, `cl-1379`).
    #[arg(long = "local-origins", value_name = "ORIGINS")]
    local_origins: Option<String>,

    /// Disable `VarenaBackend` in `--generate` even when compiled with `--features cuda`
    /// (for A/B comparison against stock `cudaMalloc`).
    #[arg(long)]
    no_varena: bool,

    /// Verify this binary was built with `--features llama` + `libmtmd` and can load its shared
    /// libraries (safe on CPU-only CI runners without `libcuda.so.1` or GPU hardware unless
    /// `--require-gpu` is also passed).
    #[arg(long)]
    self_check: bool,

    /// With `--self-check`, also verify the GPU backend reports at least one usable device.
    #[arg(long, requires = "self_check")]
    require_gpu: bool,

    /// Print structured JSON summary (text, tokens, timings, varena stats) to stdout.
    #[arg(long)]
    json: bool,
}

pub fn run() -> ExitCode {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_ansi(false)
        .init();

    let cli = Cli::parse();

    if cli.self_check {
        match crate::ffi::self_check(cli.require_gpu) {
            Ok(report) => {
                if cli.json {
                    println!(
                        "{}",
                        serde_json::to_string(&report).expect("serialize self-check report")
                    );
                } else {
                    let devices = report
                        .cuda_devices
                        .map(|n| format!(" cuda_devices={n}"))
                        .unwrap_or_default();
                    println!(
                        "cozy-llama {} self-check ok (llama={} mtmd={} backend={} tensor_overhead={}{})",
                        report.version,
                        report.llama,
                        report.mtmd,
                        report.backend,
                        report.tensor_overhead,
                        devices
                    );
                }
                return ExitCode::SUCCESS;
            }
            Err(err) => {
                eprintln!("self-check failed: {err}");
                return ExitCode::FAILURE;
            }
        }
    }

    if cli.generate {
        match run_generate(&cli) {
            Ok(()) => return ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("generate failed: {err}");
                return ExitCode::FAILURE;
            }
        }
    }

    if let Some(store_dir) = &cli.inspect_store {
        match inspect_checkpoint(
            store_dir,
            cli.header.as_deref(),
            cli.model_ref.as_deref(),
            cli.component.as_deref(),
        ) {
            Ok(()) => return ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("inspect failed: {err}");
                return ExitCode::FAILURE;
            }
        }
    }

    if cli.connect.is_none() && cli.listen.is_none() {
        eprintln!(
            "error: provide --connect/--socket <endpoint> (Engine executor-api seam), --listen <path>, --self-check, --generate (--store <dir> | --gguf <path>) --prompt \"...\", or --inspect-store <dir> --header <sha256>"
        );
        return ExitCode::from(2);
    }

    let config = engine_config_from_cli(&cli);
    let budget_bytes = cli.budget_mb.map(|mb| mb.saturating_mul(1024 * 1024));
    let mut server = if cli.no_varena {
        let bridge = AllocatorBridge::new(Arc::new(AccountingBackend::new()), budget_bytes);
        ExecutorServer::new_with_config(cli.root.clone(), bridge, config)
    } else {
        let srv = ExecutorServer::with_live_runtime(cli.root.clone(), config);
        if budget_bytes.is_some() {
            srv.allocator().set_budget(budget_bytes);
        }
        srv
    };

    // `cozy-llama` operates strictly on local TensorFS stores (`tensorfs` without `net` feature);
    // accept `--tensorfs-store` and `--local-origins` from the launcher cleanly.
    let _ = (&cli.tensorfs_store, &cli.local_origins);

    let (max_loaded, max_vram_bytes) = resolve_cli_residency_limits(
        cli.max_loaded,
        cli.max_vram_bytes,
        None,
        cli.multi_client,
    );
    server.set_max_loaded_constructions(max_loaded);
    server.set_max_vram_bytes(max_vram_bytes);

    let (serve_res, shutdown_res) = if let Some(endpoint) = &cli.connect {
        let s = server.serve_connect(endpoint);
        let d = server.shutdown();
        (s, d)
    } else if let Some(listen_path) = &cli.listen {
        if cli.multi_client {
            let idle = cli.idle_timeout_secs.map(std::time::Duration::from_secs);
            server.serve_listen_multi_at(listen_path, idle)
        } else {
            let s = server.serve_listen(listen_path);
            let d = server.shutdown();
            (s, d)
        }
    } else {
        unreachable!("checked above")
    };
    if let Err(err) = serve_res {
        eprintln!("executor seam error: {err}");
        return ExitCode::FAILURE;
    }
    if let Err(err) = shutdown_res {
        eprintln!("executor shutdown error: {err}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn resolve_cli_residency_limits(
    cli_max_loaded: Option<usize>,
    cli_max_vram_bytes: Option<u64>,
    env_max_vram_bytes: Option<&str>,
    multi_client: bool,
) -> (Option<usize>, Option<u64>) {
    let max_vram_bytes = match cli_max_vram_bytes {
        Some(0) => None,
        Some(bytes) => Some(bytes),
        None => crate::server::parse_max_vram_bytes_env(env_max_vram_bytes),
    };
    let max_loaded = match cli_max_loaded {
        Some(0) => None,
        Some(n) => Some(n),
        None => (multi_client && max_vram_bytes.is_none()).then_some(1),
    };
    (max_loaded, max_vram_bytes)
}

fn engine_config_from_cli(cli: &Cli) -> EngineConfig {
    let default_gpu_layers = EngineConfig::default().n_gpu_layers;
    EngineConfig {
        n_ctx: cli.n_ctx,
        n_batch: cli.n_batch,
        n_ubatch: cli.n_ubatch,
        n_gpu_layers: cli.n_gpu_layers.unwrap_or(default_gpu_layers),
        main_gpu: cli.device,
        n_threads: cli.n_threads,
        mmproj_path: cli.mmproj.clone(),
        max_layer: cli.max_layer,
        skip_lm_head: cli.skip_lm_head,
        ..EngineConfig::default()
    }
}

fn resolve_store_checkpoint(
    store_dir: &PathBuf,
    header_id: Option<&str>,
    model_ref: Option<&str>,
) -> Result<(Checkpoint, String), String> {
    let store = Store::open(store_dir).map_err(|e| format!("open store: {e}"))?;
    if let Some(hdr) = header_id {
        let ck = open_checkpoint_by_id(&store, hdr)?;
        return Ok((ck, hdr.to_owned()));
    }
    if let Some(name) = model_ref {
        let model = store
            .get_ref(name)
            .map_err(|e| format!("read ref `{name}`: {e}"))?
            .ok_or_else(|| format!("model ref `{name}` not found in {}", store_dir.display()))?;
        let root = latest_model_root(&model)
            .ok_or_else(|| format!("model ref `{name}` has no checkpoint roots"))?;
        let ck = store
            .checkpoint(root)
            .map_err(|e| format!("open checkpoint {}: {e}", root.id()))?;
        return Ok((ck, root.id()));
    }
    let refs = store
        .refs_best_effort()
        .map_err(|e| format!("list store refs (or pass --header <sha256>): {e}"))?;
    let mut roots = Vec::new();
    for model in &refs {
        if let Some(root) = latest_model_root(model) {
            roots.push((model.name.clone(), root.clone()));
        }
    }
    match roots.as_slice() {
        [(_name, root)] => {
            let ck = store
                .checkpoint(root)
                .map_err(|e| format!("open checkpoint {}: {e}", root.id()))?;
            Ok((ck, root.id()))
        }
        [] => Err(format!(
            "no model refs found in {}; pass --header <sha256>",
            store_dir.display()
        )),
        many => {
            let names: Vec<String> = many
                .iter()
                .map(|(n, r)| format!("{n} ({})", r.id()))
                .collect();
            Err(format!(
                "multiple refs in {} ({}); pass --model-ref <org/name> or --header <sha256>",
                store_dir.display(),
                names.join(", ")
            ))
        }
    }
}

fn latest_model_root(model: &tensorfs::format::Model) -> Option<&tensorfs::format::ObjectRef> {
    if let Some(rel) = model.releases.last()
        && let Some(obj) = rel.lanes.values().next()
    {
        return Some(obj);
    }
    model.checkpoints.last()
}

fn inspect_checkpoint(
    store_dir: &PathBuf,
    header_id: Option<&str>,
    model_ref: Option<&str>,
    component: Option<&str>,
) -> Result<(), String> {
    let (ck, resolved_id) = resolve_store_checkpoint(store_dir, header_id, model_ref)?;
    let plan = GgufMetadataPlan::from_checkpoint(&ck, component).map_err(|e| e.to_string())?;
    let summary = serde_json::json!({
        "header": resolved_id,
        "version": plan.version,
        "kv_count": plan.kv.len(),
        "tensor_count": plan.tensors.len(),
        "total_weight_bytes": plan.total_weight_bytes(),
        "alignment": plan.alignment().map_err(|e| e.to_string())?,
        "has_vision_encoder": checkpoint_has_vision_encoder(&ck, component)
            || checkpoint_has_bundled_mmproj(&ck, component),
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?
    );
    Ok(())
}

#[cfg(not(feature = "llama"))]
fn run_generate(_cli: &Cli) -> Result<(), String> {
    Err("cozy-llama was compiled without `--features llama`; rebuild with `--features cuda,llama` (or `--features llama` for CPU)".into())
}

#[cfg(feature = "llama")]
fn run_generate(cli: &Cli) -> Result<(), String> {
    use std::io::Write as _;
    use std::sync::Arc;
    use std::time::Instant;

    use crate::allocator::{AccountingBackend, AllocatorBridge};
    use crate::engine::live::LlamaEngine;
    use crate::engine::peak_host_rss_bytes;
    use crate::server::GenerationRequest;

    if cli.store.is_none() && cli.gguf.is_none() {
        return Err("--generate requires either --store <dir> or --gguf <path>".into());
    }
    if cli.store.is_some() && cli.gguf.is_some() {
        return Err("--store and --gguf are mutually exclusive".into());
    }

    let prompt = match (&cli.prompt, &cli.prompt_file) {
        (Some(p), None) => p.clone(),
        (None, Some(path)) => std::fs::read_to_string(path)
            .map_err(|e| format!("read prompt file {}: {e}", path.display()))?,
        (Some(_), Some(_)) => return Err("provide only one of --prompt or --prompt-file".into()),
        (None, None) => return Err("--generate requires --prompt \"...\" or --prompt-file <path>".into()),
    };

    if cli.max_tokens == 0 {
        return Err("--max-tokens must be >= 1".into());
    }
    if !cli.temperature.is_finite() || cli.temperature < 0.0 {
        return Err("--temperature must be finite and >= 0.0".into());
    }
    if !cli.top_p.is_finite() || cli.top_p <= 0.0 || cli.top_p > 1.0 {
        return Err("--top-p must be in (0.0, 1.0]".into());
    }
    if let Some(k) = cli.top_k
        && k < 0
    {
        return Err("--top-k must be >= 0".into());
    }
    if let Some(p) = cli.presence_penalty
        && !p.is_finite()
    {
        return Err("--presence-penalty must be finite".into());
    }

    let mut config = engine_config_from_cli(cli);
    let budget_bytes = cli.budget_mb.map(|mb| mb.saturating_mul(1024 * 1024));

    #[cfg(feature = "cuda")]
    let mut installed_varena: Option<(i32, Arc<crate::allocator::VarenaBackend>)> = None;

    let t_init = Instant::now();
    let allocator: Arc<AllocatorBridge> = {
        #[cfg(feature = "cuda")]
        if !cli.no_varena && config.n_gpu_layers != 0 {
            let varena = Arc::new(
                crate::allocator::VarenaBackend::open_device_auto(config.main_gpu)
                    .map_err(|e| format!("open varena on device {}: {e}", config.main_gpu))?,
            );
            let bridge = AllocatorBridge::new(varena.clone(), budget_bytes);
            // MUST install external allocator BEFORE `llama_backend_init()` / model load.
            bridge.install_on_ggml_cuda(config.main_gpu);
            crate::engine::live::init_backend();
            installed_varena = Some((config.main_gpu, varena));
            bridge
        } else {
            crate::engine::live::init_backend();
            AllocatorBridge::new(Arc::new(AccountingBackend::new()), budget_bytes)
        }
        #[cfg(not(feature = "cuda"))]
        {
            crate::engine::live::init_backend();
            AllocatorBridge::new(Arc::new(AccountingBackend::new()), budget_bytes)
        }
    };
    let process_init_ms = t_init.elapsed().as_secs_f64() * 1000.0;

    let t_load = Instant::now();
    let (mut engine, source_label) = if let Some(store_dir) = &cli.store {
        let t_plan = Instant::now();
        let (ck, resolved_id) =
            resolve_store_checkpoint(store_dir, cli.header.as_deref(), cli.model_ref.as_deref())?;
        let plan = GgufMetadataPlan::from_checkpoint_with_options(
            &ck,
            cli.component.as_deref(),
            &crate::loader::LoadPlanOptions {
                max_layer: config.max_layer,
                skip_lm_head: config.skip_lm_head,
            },
        )
        .map_err(|e| format!("metadata plan: {e}"))?;
        let metadata_plan_ms = t_plan.elapsed().as_secs_f64() * 1000.0;
        if config.mmproj_path.is_none() {
            if checkpoint_has_vision_encoder(&ck, cli.component.as_deref()) {
                let res = crate::mmproj::ensure_cached_mmproj(
                    &ck,
                    cli.component.as_deref(),
                    &cli.root,
                )
                .map_err(|e| format!("synthesize mmproj: {e}"))?;
                if crate::vision::MtmdVisionContext::is_available() {
                    config.mmproj_path = Some(res.path);
                } else {
                    tracing::warn!(
                        path = %res.path.display(),
                        "auto-synthesized mmproj skipped because cozy-llama was compiled without libmtmd"
                    );
                }
            } else if checkpoint_has_bundled_mmproj(&ck, cli.component.as_deref()) {
                let res = crate::mmproj::ensure_cached_bundled_mmproj(
                    &ck,
                    cli.component.as_deref(),
                    &cli.root,
                )
                .map_err(|e| format!("materialize bundled mmproj: {e}"))?;
                if crate::vision::MtmdVisionContext::is_available() {
                    config.mmproj_path = Some(res.path);
                } else {
                    tracing::warn!(
                        path = %res.path.display(),
                        "bundled mmproj skipped because cozy-llama was compiled without libmtmd"
                    );
                }
            }
        }
        let mut eng = LlamaEngine::load_from_checkpoint(
            &ck,
            &plan,
            &config,
            Some(allocator.clone()),
        )
        .map_err(|e| e.to_string())?;
        eng.set_metadata_plan_ms(metadata_plan_ms);
        (eng, format!("tensorfs:{resolved_id}"))
    } else {
        let gguf_path = cli.gguf.as_ref().expect("checked above");
        let eng = LlamaEngine::load_from_gguf_file(gguf_path, &config, Some(allocator.clone()))
            .map_err(|e| e.to_string())?;
        (eng, format!("gguf:{}", gguf_path.display()))
    };
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let load_timings = engine.load_timings().clone();

    let req = GenerationRequest {
        prompt,
        max_tokens: cli.max_tokens,
        temperature: cli.temperature,
        top_p: cli.top_p,
        top_k: cli.top_k,
        presence_penalty: cli.presence_penalty,
        seed: cli.seed,
        stop: cli.stop.clone(),
        multimodal: None,
        n_ctx: None,
        schema: None,
        grammar: None,
    };

    let emit_json = cli.json;
    let mut stdout = std::io::stdout().lock();
    let output = engine
        .generate(&req, None, |delta| {
            if !emit_json {
                stdout.write_all(delta.as_bytes())?;
                stdout.flush()?;
            }
            Ok(())
        })
        .map_err(|e| e.to_string())?;
    if !emit_json {
        let _ = writeln!(stdout);
    }

    let snap_before_free = allocator.snapshot();
    let filled_bytes = engine.filled_bytes();
    let model_size_bytes = engine.model_size_bytes();
    let model_desc = engine.model_desc().to_owned();

    #[cfg(feature = "cuda")]
    let varena_live = installed_varena
        .as_ref()
        .and_then(|(dev, v)| v.telemetry_json(*dev));
    #[cfg(not(feature = "cuda"))]
    let varena_live: Option<serde_json::Value> = None;

    // Strict teardown: drop engine (llama_free(ctx) -> llama_model_free(model)) BEFORE uninstall.
    drop(engine);

    let snap_after_free = allocator.snapshot();

    #[cfg(feature = "cuda")]
    let varena_after_teardown = installed_varena
        .as_ref()
        .and_then(|(dev, v)| v.telemetry_json(*dev));
    #[cfg(not(feature = "cuda"))]
    let varena_after_teardown: Option<serde_json::Value> = None;

    #[cfg(feature = "cuda")]
    if let Some((dev, _varena)) = installed_varena {
        let active = allocator.active_allocations_on(dev);
        if active != 0 {
            return Err(format!(
                "teardown leak detected on device {dev}: {active} active allocation(s) remain after freeing context and model"
            ));
        }
        allocator
            .uninstall_from_ggml_cuda(dev)
            .map_err(|e| format!("uninstall varena allocator on device {dev}: {e}"))?;
    }

    let varena_working_peak_bytes = varena_live
        .as_ref()
        .and_then(|v| v.pointer("/stats/working_peak"))
        .and_then(serde_json::Value::as_u64);
    let llama_device_total_bytes = output
        .stats
        .memory_breakdown
        .as_ref()
        .map(crate::ffi::MemoryBreakdown::device_total_bytes);
    let peak_vram_bytes = snap_before_free
        .peak_bytes
        .max(varena_working_peak_bytes.unwrap_or(0))
        .max(llama_device_total_bytes.unwrap_or(0));
    let peak_host_rss = peak_host_rss_bytes();

    if emit_json {
        let summary = serde_json::json!({
            "source": source_label,
            "model_desc": model_desc,
            "filled_bytes": filled_bytes,
            "model_size_bytes": model_size_bytes,
            "load_ms": load_ms,
            "text": output.text,
            "tokens": output.tokens,
            "stats": output.stats,
            "timings": {
                "process_init_ms": process_init_ms,
                "metadata_plan_ms": load_timings.metadata_plan_ms,
                "disk_to_host_ms": load_timings.disk_to_host_ms,
                "host_to_device_ms": load_timings.host_to_device_ms,
                "model_load_ms": load_timings.model_load_ms,
                "context_init_ms": load_timings.context_init_ms,
                "total_load_ms": load_ms,
                "weight_bytes_loaded": load_timings.weight_bytes_loaded,
                "load_gbps": load_timings.load_gbps,
                "ttft_ms": output.stats.ttft_ms,
                "prefill_ms": output.stats.prefill_ms,
                "prefill_tok_per_s": output.stats.prompt_tok_per_s,
                "decode_ms": output.stats.decode_ms,
                "decode_tok_per_s": output.stats.decode_tok_per_s,
                "total_generate_ms": output.stats.total_ms,
            },
            "memory": {
                "peak_vram_bytes": peak_vram_bytes,
                "varena_working_peak_bytes": varena_working_peak_bytes,
                "llama_breakdown": output.stats.memory_breakdown,
                "total_bytes_allocated": snap_after_free.total_bytes_allocated,
                "alloc_count": snap_after_free.total_allocations,
                "free_count": snap_after_free.total_frees,
                "active_allocations_on_exit": snap_after_free.active_allocations,
                "leaked_bytes_on_exit": snap_after_free.live_bytes,
                "mismatched_frees": snap_after_free.mismatched_frees,
                "peak_host_rss_bytes": peak_host_rss,
            },
            "allocator_peak": snap_before_free,
            "allocator_after_teardown": snap_after_free,
            "varena": varena_live,
            "varena_after_teardown": varena_after_teardown,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?
        );
    } else {
        eprintln!(
            "[cozy-llama] source={source_label} init_ms={process_init_ms:.1} load_ms={load_ms:.1} (model={:.1}ms ctx={:.1}ms {:.2} GB/s) prompt_tok={} ({:.1} tok/s) gen_tok={} decode_steps={} ({:.1} tok/s) ttft_ms={:.1} finish={} peak_vram_mb={:.1} active_after_free={}",
            load_timings.model_load_ms,
            load_timings.context_init_ms,
            load_timings.load_gbps,
            output.stats.prompt_tokens,
            output.stats.prompt_tok_per_s,
            output.stats.generated_tokens,
            output.stats.decode_steps,
            output.stats.decode_tok_per_s,
            output.stats.ttft_ms,
            output.stats.finish_reason,
            (peak_vram_bytes as f64) / (1024.0 * 1024.0),
            snap_after_free.active_allocations,
        );
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * 1024 * 1024;

    #[test]
    fn cli_residency_limits_preserve_backward_compatible_defaults_and_vram_budget() {
        // Multi-client with no explicit flags keeps backward-compatible `--max-loaded 1`.
        assert_eq!(
            resolve_cli_residency_limits(None, None, None, true),
            (Some(1), None)
        );
        // Single-client without flags has no residency cap.
        assert_eq!(
            resolve_cli_residency_limits(None, None, None, false),
            (None, None)
        );
        // Multi-client with `--max-vram-bytes` lifts the implicit count=1 cap so multi-TE LRU works.
        assert_eq!(
            resolve_cli_residency_limits(None, Some(68 * GIB), None, true),
            (None, Some(68 * GIB))
        );
        // Dedicated TE GPU spawn: both `--max-loaded 8` and `--max-vram-bytes 68GiB` apply.
        assert_eq!(
            resolve_cli_residency_limits(Some(8), Some(68 * GIB), None, true),
            (Some(8), Some(68 * GIB))
        );
        // Explicit `--max-loaded 1` still enforces strict single-model cap even with VRAM budget.
        assert_eq!(
            resolve_cli_residency_limits(Some(1), Some(68 * GIB), None, true),
            (Some(1), Some(68 * GIB))
        );
        // Environment variable `COZY_LLAMA_MAX_VRAM_BYTES` applies when CLI flag is omitted.
        let env_str = (68 * GIB).to_string();
        assert_eq!(
            resolve_cli_residency_limits(None, None, Some(&env_str), true),
            (None, Some(68 * GIB))
        );
        // Explicit `--max-vram-bytes 0` disables env override and restores `--multi-client` default 1.
        assert_eq!(
            resolve_cli_residency_limits(None, Some(0), Some(&env_str), true),
            (Some(1), None)
        );
        // Explicit `--max-loaded 0` means unlimited count.
        assert_eq!(
            resolve_cli_residency_limits(Some(0), None, None, true),
            (None, None)
        );
    }

    #[test]
    fn clap_parses_max_vram_bytes_flag() {
        let cli = Cli::try_parse_from([
            "cozy-llama",
            "--listen",
            "/tmp/test.sock",
            "--multi-client",
            "--max-loaded",
            "8",
            "--max-vram-bytes",
            "73014444032",
        ])
        .expect("clap must parse --max-vram-bytes");
        assert!(cli.multi_client);
        assert_eq!(cli.max_loaded, Some(8));
        assert_eq!(cli.max_vram_bytes, Some(73_014_444_032));
    }

    #[test]
    fn clap_parses_self_check_flags_and_rejects_stub_build() {
        let cli = Cli::try_parse_from(["cozy-llama", "--self-check"]).expect("parse --self-check");
        assert!(cli.self_check);
        assert!(!cli.require_gpu);

        let cli_gpu = Cli::try_parse_from(["cozy-llama", "--self-check", "--require-gpu", "--json"])
            .expect("parse --self-check --require-gpu --json");
        assert!(cli_gpu.self_check);
        assert!(cli_gpu.require_gpu);
        assert!(cli_gpu.json);

        #[cfg(not(feature = "llama"))]
        {
            let err = crate::ffi::self_check(false)
                .expect_err("stub build without --features llama must fail self-check");
            assert!(err.contains("--features llama"), "unexpected error: {err}");
        }
    }
}

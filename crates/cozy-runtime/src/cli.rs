//! CLI entrypoint for `cozy-runtime`, shared by both the standalone `cozy-runtime` binary
//! and the unified multi-call `cozy __cozy_runtime` subcommand (`#4429`).

use std::ffi::OsString;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use strassen::internal::kernels::{
    KernelRegistry, SmArch, TARGET_BUNDLE_FOOTPRINT_MAX_MIB, TARGET_BUNDLE_FOOTPRINT_MIN_MIB,
};
use strassen::DenoiseGeometry;

use crate::plugin_host::inspect_checkpoint;
use crate::llm_client::LlmClientConfig;
use crate::server::{DEFAULT_VRAM_BUDGET_BYTES, ServerConfig, serve_connect, serve_listen};

/// Hidden multi-call subcommand intercepted by `cozy` before normal CLI parsing (`#4429`).
pub const MULTI_CALL_SUBCOMMAND: &str = "__cozy_runtime";

/// Hidden multi-call subcommand for process-isolated `.wasm` custom-GPU-kernel workers (`#4591`).
///
/// Runs a single isolated child OS process with its own dedicated CUDA/Metal context, zero shared
/// VRAM address space with `cozy-runtime` or `cozy-llama`, communicating over `executor-api` IPC.
pub const WASM_GPU_WORKER_SUBCOMMAND: &str = "__cozy_wasm_gpu_worker";

#[derive(Debug, Parser)]
#[command(
    name = "cozy-runtime",
    version,
    about = "Persistent zero-Python Rust executor-api GPU worker (TensorFS + varena VMM + per-block cuGraphLaunch)"
)]
struct Cli {
    /// Connect to a Calcifer/Engine `executor-api` listener endpoint (Unix domain socket on
    /// Linux/macOS, Windows Named Pipe on Windows) and run the persistent worker loop.
    #[arg(long = "connect", value_name = "ENDPOINT", conflicts_with = "socket")]
    connect: Option<PathBuf>,

    /// Bind a standalone `executor-api` IPC listener at `<PATH>` (Unix domain socket on
    /// Linux/macOS, Windows Named Pipe on Windows) for standalone testing.
    #[arg(
        long = "socket",
        aliases = ["listen", "serve-socket"],
        value_name = "PATH",
        conflicts_with = "connect"
    )]
    socket: Option<PathBuf>,

    /// Retired legacy multi-lane daemon flag (Option B uses `N` permanent per-GPU workers; `cl-1443`).
    #[arg(long = "daemon", hide = true)]
    daemon: bool,

    /// Optional comma-separated GPU devices owned by the node daemon (e.g. `cuda:0,cuda:1`).
    #[arg(long = "devices", value_name = "DEVICES")]
    devices: Option<String>,

    /// Run as a process-isolated `.wasm` custom-GPU-kernel worker with a dedicated CUDA/Metal
    /// context and zero shared daemon / LLM sidecar state (`#4591`).
    #[arg(long = "isolated-custom-gpu-worker", hide = true)]
    isolated_custom_gpu_worker: bool,

    /// Optional executor working root directory (for Engine spawn parity).
    #[arg(long = "root", value_name = "DIR")]
    root: Option<PathBuf>,

    /// Optional explicit path to the precompiled Strassen CUDA kernel sidecar (`libstrassen_kernels_sm*.so`).
    #[arg(long = "sidecar", value_name = "PATH")]
    sidecar: Option<PathBuf>,

    /// Optional explicit path to the precompiled Apple Silicon Metal shader library
    /// (`strassen_kernels_apple.metallib`, replaces `STRASSEN_METALLIB_PATH`, `cl-1379`).
    #[arg(long = "metallib", value_name = "PATH")]
    metallib: Option<PathBuf>,

    /// Optional explicit `cozy-llama` binary path resolved by Engine (replaces `COZY_NATIVE_LLM_BIN`, `cl-1379`).
    #[arg(long = "llm-bin", value_name = "PATH")]
    llm_bin: Option<PathBuf>,

    /// Optional executor home directory passed by Engine (replaces `COZY_HOME`, `cl-1380`).
    #[arg(long = "home", value_name = "DIR")]
    home: Option<PathBuf>,

    /// Optional persistent kernel cache directory passed by Engine (replaces `COZY_KERNEL_CACHE`, `cr-365`).
    #[arg(long = "kernel-cache", value_name = "DIR")]
    kernel_cache: Option<PathBuf>,

    /// Optional TensorFS store directory passed by Engine (replaces `TENSORFS_HOME`, `cr-365`).
    #[arg(long = "tensorfs-store", value_name = "DIR")]
    tensorfs_store: Option<PathBuf>,

    /// Optional comma-separated operator-declared local origins passed by Engine
    /// (replaces `TENSORFS_LOCAL_ORIGINS`, `cl-1379`).
    #[arg(long = "local-origins", value_name = "ORIGINS")]
    local_origins: Option<String>,

    /// Optional `cozy-llama` IPC endpoint (Unix domain socket or Windows Named Pipe) for Qwen3-VL /
    /// Mistral / Qwen3 hidden-state extraction (`minimax-h3`, `flux-2`).
    #[arg(long = "llm-socket", value_name = "ENDPOINT")]
    llm_socket: Option<PathBuf>,

    /// Optional precomputed hidden-state `.safetensors` override for deterministic offline parity.
    #[arg(long = "precomputed-hidden-states", value_name = "PATH")]
    precomputed_hidden_states: Option<PathBuf>,

    /// Optional `.wasm` package component path to host inside `wasmtime`.
    #[arg(long = "wasm", value_name = "PATH")]
    wasm: Option<PathBuf>,

    /// Optional expected SHA-256 hex digest for `--wasm`.
    #[arg(long = "wasm-sha256", value_name = "SHA256")]
    wasm_sha256: Option<String>,

    /// Probe a staged Strassen CUDA kernel sidecar shared library and verify its
    /// `kernel_table()` export matches `SIDECAR_ABI_VERSION`, `struct_size`, and
    /// `SIDECAR_SCHEMA_HASH` (fail-closed).
    #[arg(long = "check-sidecar-abi", value_name = "PATH", hide = true)]
    check_sidecar_abi: Option<PathBuf>,

    /// Print the compiled-in content-addressed kernel sidecar pins report as JSON (`cr-404`).
    #[arg(long = "print-kernel-pins", hide = true)]
    print_kernel_pins: bool,

    /// Print every package this runtime serves as one `cozy.describe/1` JSON line, read from static
    /// declarations only (`cr-426`).
    #[arg(long = "describe", hide = true)]
    describe: bool,

    /// Print the native CUDA kernel inventory for `--arch` (reused from `cozy-runtime/kernels/csrc/`).
    #[arg(long)]
    kernels: bool,

    /// Inspect a `.cozytensors` header file or model folder offline and verify its VMM streaming plan.
    #[arg(long = "inspect-plan", value_name = "PATH")]
    inspect_plan: Option<PathBuf>,

    /// Target NVIDIA SM architecture (`sm80`, `sm86`, `sm89`, `sm90`, `sm100`, `sm103`, `sm120`, `sm121`).
    /// When omitted, live CUDA workers auto-detect the GPU's SM capability at runtime; offline
    /// `--kernels` and `--inspect-plan` modes default to `sm120`.
    #[arg(long)]
    arch: Option<String>,

    /// Optional hard GPU VRAM cap in GiB. When omitted, live CUDA workers leave `varena`
    /// uncapped (honoring any `Start.gpu_memory_limit` / `Start.display_limit`) and query the
    /// GPU's actual total VRAM; offline `--inspect-plan` defaults to 6.0 GiB.
    #[arg(long = "vram-gib")]
    vram_gib: Option<f64>,

    /// Output image/video width in pixels (default: 1024).
    #[arg(long, default_value_t = 1024)]
    width: u32,

    /// Output image/video height in pixels (default: 1024).
    #[arg(long, default_value_t = 1024)]
    height: u32,

    /// Output frame count (1 for image models; >1 for video DiTs).
    #[arg(long, default_value_t = 1)]
    frames: u32,

    /// Prompt token count for `--inspect-plan` (default: 512).
    #[arg(long = "text-tokens", default_value_t = 512)]
    text_tokens: u32,

    /// Denoising step count for `--inspect-plan` (default: 28).
    #[arg(long, default_value_t = 28)]
    steps: usize,

    /// Use Turbo / distilled schedule for `--inspect-plan`.
    #[arg(long)]
    turbo: bool,

    /// Optional transport challenge expected in `executor-api` `Hello`.
    #[arg(long = "challenge", default_value = "")]
    challenge: String,

    /// Optional monotonic worker incarnation assigned by `Engine::NodeScheduler` for Option B
    /// stale-message fencing across per-GPU worker respawns (must be `>= 1`).
    #[arg(long = "worker-incarnation", value_name = "INCARNATION")]
    worker_incarnation: Option<u64>,

    /// Dev-only explicit CLI override permitting unpinned local kernel sidecars (`cl-1446`;
    /// still enforces ABI version, `SIDECAR_SCHEMA_HASH`, embedded `built_sm`/`built_os`, and
    /// required slots).
    #[arg(long = "allow-unpinned-kernels", hide = true)]
    allow_unpinned_kernels: bool,

    /// Enable strict live `StepVerifier` qualification mode for all invocations served by this
    /// worker (fails on any plan drift or verifier build failure instead of `ObserveOnly`).
    #[arg(long = "verify-plan")]
    verify_plan: bool,

    /// Emit machine-readable JSON output.
    #[arg(long)]
    json: bool,
}

/// Run the `cozy-runtime` CLI entrypoint with arguments after the executable/subcommand name.
pub fn run_from_args(args: impl IntoIterator<Item = OsString>) -> ExitCode {
    run_entry("cozy-runtime", args, false)
}

/// Run the process-isolated `.wasm` custom-GPU-kernel worker entrypoint (`cozy __cozy_wasm_gpu_worker`, `#4591`).
pub fn run_wasm_gpu_worker_from_args(args: impl IntoIterator<Item = OsString>) -> ExitCode {
    run_entry("cozy-wasm-gpu-worker", args, true)
}

fn run_entry(
    program_name: &str,
    args: impl IntoIterator<Item = OsString>,
    force_isolated_custom_gpu_worker: bool,
) -> ExitCode {
    let _ = tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .try_init();

    let argv = std::iter::once(OsString::from(program_name)).chain(args);
    let mut cli = match Cli::try_parse_from(argv) {
        Ok(cli) => cli,
        Err(err) => {
            let _ = err.print();
            let code = u8::try_from(err.exit_code()).unwrap_or(2);
            return ExitCode::from(code);
        }
    };
    if force_isolated_custom_gpu_worker {
        cli.isolated_custom_gpu_worker = true;
    }

    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("{program_name}: {err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(feature = "cuda")]
fn run_check_sidecar_abi(
    path: &std::path::Path,
    expected_arch: Option<SmArch>,
    json: bool,
) -> strassen::Result<()> {
    let expected = strassen::internal::kernels::SIDECAR_ABI_VERSION;
    let info = strassen::internal::kernels::probe_sidecar_abi(path, expected_arch)?;
    let schema_hash = format!("0x{:016x}", info.schema_hash);
    let built_sm = info.built_sm.as_str();
    if json {
        let payload = serde_json::json!({
            "path": path,
            "abi_version": info.abi_version,
            "expected_abi_version": expected,
            "schema_hash": schema_hash,
            "built_sm": built_sm,
            "sha256": info.sha256,
            "status": "ok",
        });
        println!("{}", serde_json::to_string(&payload)?);
    } else {
        println!(
            "abi_version={} schema_hash={schema_hash} built_sm={built_sm} sha256={}",
            info.abi_version, info.sha256
        );
    }
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn run_check_sidecar_abi(
    path: &std::path::Path,
    _expected_arch: Option<SmArch>,
    _json: bool,
) -> strassen::Result<()> {
    Err(strassen::Error::Unsupported(format!(
        "CUDA sidecar ABI probe for {} requires cozy-runtime compiled with --features cuda",
        path.display()
    )))
}

fn apply_worker_incarnation(worker_incarnation: Option<u64>) -> strassen::Result<()> {
    if let Some(incarnation) = worker_incarnation {
        if incarnation == 0 {
            return Err(strassen::Error::Config(
                "--worker-incarnation must be >= 1, got 0".into(),
            ));
        }
        crate::worker_state::set_process_worker_incarnation(incarnation);
    }
    Ok(())
}

fn validate_allow_unpinned_kernels_cli(
    requested: bool,
    build_allowed: bool,
) -> strassen::Result<()> {
    if requested && !build_allowed {
        return Err(strassen::Error::Config(
            "--allow-unpinned-kernels is only available in dev builds (debug or `--features dev-unpinned-kernels`)"
                .into(),
        ));
    }
    Ok(())
}

fn run(cli: Cli) -> strassen::Result<()> {
    if cli.worker_incarnation == Some(0) {
        return Err(strassen::Error::Config(
            "--worker-incarnation must be >= 1, got 0".into(),
        ));
    }
    if cli.print_kernel_pins {
        let report = strassen::internal::kernels::pins::current_pins_report();
        println!("{}", serde_json::to_string(&report)?);
        return Ok(());
    }
    if cli.describe {
        println!(
            "{}",
            crate::describe::document(&crate::plugin_host::PluginRegistry::default_builtin())
        );
        return Ok(());
    }
    if let Some(sidecar_path) = cli.check_sidecar_abi {
        let expected_arch = cli.arch.as_deref().map(SmArch::parse).transpose()?;
        return run_check_sidecar_abi(&sidecar_path, expected_arch, cli.json);
    }
    validate_allow_unpinned_kernels_cli(
        cli.allow_unpinned_kernels,
        strassen::internal::kernels::pins::allow_unpinned_kernels_build_allowed(),
    )?;
    if cli.allow_unpinned_kernels {
        strassen::internal::kernels::pins::set_allow_unpinned_kernels(true);
        tracing::warn!(
            "--allow-unpinned-kernels active: allowing unpinned local kernel sidecars (ABI/schema_hash/SM checks remain enforced)"
        );
    }
    let explicit_arch = cli.arch.as_deref().map(SmArch::parse).transpose()?;
    let arch = explicit_arch.unwrap_or(SmArch::Sm120);
    let explicit_vram_bytes = match cli.vram_gib {
        Some(v) => {
            if !v.is_finite() || v <= 0.0 {
                return Err(strassen::Error::Config(format!(
                    "--vram-gib must be a positive finite number, got {v}"
                )));
            }
            Some((v * 1024.0 * 1024.0 * 1024.0) as u64)
        }
        None => None,
    };
    let inspect_vram_gib = cli.vram_gib.unwrap_or(6.0);
    let vram_bytes = explicit_vram_bytes.unwrap_or(DEFAULT_VRAM_BUDGET_BYTES);

    if cli.kernels {
        let reg = KernelRegistry::native_inventory();
        let supported: Vec<_> = reg
            .descriptors()
            .iter()
            .filter(|k| k.supports_arch(arch))
            .collect();
        if cli.json {
            let payload = serde_json::json!({
                "target_arch": arch,
                "sidecar_filename": arch.sidecar_filename(),
                "total_kernels": reg.descriptors().len(),
                "supported_on_arch": supported.len(),
                "estimated_sidecar_mib": reg.estimated_sidecar_mib(arch),
                "target_bundle_mib": [TARGET_BUNDLE_FOOTPRINT_MIN_MIB, TARGET_BUNDLE_FOOTPRINT_MAX_MIB],
                "kernels": supported,
            });
            println!("{}", serde_json::to_string_pretty(&payload)?);
        } else {
            println!(
                "cozy-runtime kernel sidecar inventory for sm_{} ({}, {} / {} kernels, est. {} MiB):",
                arch.sm_code(),
                arch.sidecar_filename(),
                supported.len(),
                reg.descriptors().len(),
                reg.estimated_sidecar_mib(arch),
            );
            for k in supported {
                println!(
                    "  - {:<24} [{:?}] {}",
                    k.id,
                    k.category,
                    k.csrc_files.join(", ")
                );
            }
        }
        return Ok(());
    }

    if let Some(path) = cli.inspect_plan {
        let geom = DenoiseGeometry::new(
            cli.width,
            cli.height,
            cli.frames.max(1),
            1,
            cli.text_tokens,
            0,
        );
        let report = inspect_checkpoint(&path, vram_bytes, geom, cli.steps, cli.turbo, arch)?;
        if cli.json {
            println!("{}", serde_json::to_string_pretty(&report)?);
        } else {
            let gib = 1024.0 * 1024.0 * 1024.0;
            println!(
                "Model: {:?} ({}) | component={} | lane={:?} | arch=sm_{}",
                report.family,
                report.variant,
                report.component,
                report.dominant_lane,
                report.target_arch.sm_code(),
            );
            println!(
                "Weights: {} tensors | {:.2} GiB stored ({:.2} GiB logical) | {} blocks (max {:.1} MiB)",
                report.total_tensors,
                report.total_stored_bytes as f64 / gib,
                report.total_logical_bytes as f64 / gib,
                report.block_count,
                report.max_block_bytes as f64 / (1024.0 * 1024.0),
            );
            println!(
                "Schedule ({:.2} GiB cap): mode={:?} | max_concurrent_blocks={} | peak={:.2} GiB | verified={}",
                inspect_vram_gib,
                report.schedule_summary.mode,
                report.schedule_summary.max_concurrent_blocks,
                report.verification.peak_total_vram_bytes as f64 / gib,
                report.verification.zero_budget_overflow
                    && report.verification.zero_use_before_ready,
            );
        }
        return Ok(());
    }

    if cli.daemon {
        return Err(strassen::Error::Config(
            "--daemon multi-lane mode was retired in favor of Option B per-GPU pure-executor workers (cl-1443); omit --daemon".into(),
        ));
    }

    if let Some(raw_origins) = cli.local_origins.as_deref() {
        let origins: Vec<&str> = raw_origins
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if !origins.is_empty() {
            tensorfs::fetch::declare_local(origins).map_err(|e| {
                strassen::Error::Config(format!("invalid --local-origins: {}", e.detail))
            })?;
        }
    }
    let _ = &cli.tensorfs_store;

    let env_llm = LlmClientConfig::from_env();
    let llm_client = if cli.isolated_custom_gpu_worker {
        // Isolated custom-GPU-kernel workers own a dedicated GPU context and never spawn or share
        // a companion `cozy-llama` daemon.
        LlmClientConfig {
            endpoint: None,
            precomputed_safetensors: None,
            allow_synthetic_fallback: false,
            auto_spawn: false,
            shared_daemon: false,
            companion_bin: None,
            companion_root: None,
            ..LlmClientConfig::default()
        }
    } else {
        LlmClientConfig {
            endpoint: cli.llm_socket.or(env_llm.endpoint),
            precomputed_safetensors: cli
                .precomputed_hidden_states
                .or(env_llm.precomputed_safetensors),
            allow_synthetic_fallback: false,
            auto_spawn: env_llm.auto_spawn,
            companion_bin: cli.llm_bin.or(env_llm.companion_bin),
            companion_root: cli.root.clone().or(cli.home.clone()).or(env_llm.companion_root),
            ..env_llm
        }
    };

    let sidecar_override = cli.sidecar.or(cli.metallib);

    if let Some(endpoint) = cli.connect {
        apply_worker_incarnation(cli.worker_incarnation)?;
        let cfg = ServerConfig {
            default_vram_bytes: vram_bytes,
            explicit_vram_cap_bytes: explicit_vram_bytes,
            target_arch: arch,
            target_arch_explicit: explicit_arch.is_some(),
            transport_challenge: cli.challenge,
            root: cli.root,
            kernel_cache: cli.kernel_cache,
            sidecar_path: sidecar_override,
            host_ram_budget_bytes: None,
            llm_client,
            wasm_module: cli.wasm,
            wasm_sha256: cli.wasm_sha256,
            isolated_custom_gpu_kernel_worker: cli.isolated_custom_gpu_worker,
            verify_plan: cli.verify_plan,
            ..ServerConfig::default()
        };
        return serve_connect(&endpoint, cfg);
    }

    if let Some(socket) = cli.socket {
        apply_worker_incarnation(cli.worker_incarnation)?;
        let cfg = ServerConfig {
            default_vram_bytes: vram_bytes,
            explicit_vram_cap_bytes: explicit_vram_bytes,
            target_arch: arch,
            target_arch_explicit: explicit_arch.is_some(),
            transport_challenge: cli.challenge,
            root: cli.root,
            kernel_cache: cli.kernel_cache,
            sidecar_path: sidecar_override,
            host_ram_budget_bytes: None,
            llm_client,
            wasm_module: cli.wasm,
            wasm_sha256: cli.wasm_sha256,
            isolated_custom_gpu_kernel_worker: cli.isolated_custom_gpu_worker,
            verify_plan: cli.verify_plan,
            ..ServerConfig::default()
        };
        return serve_listen(&socket, cfg);
    }

    Err(strassen::Error::Config(
        "specify one of `--connect <ENDPOINT>`, `--socket/--listen <PATH>`, `--kernels [--arch <SM>]`, or `--inspect-plan <PATH>`"
            .into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wasm_gpu_worker_rejects_daemon_mode() {
        let cli = Cli::try_parse_from([
            "cozy-wasm-gpu-worker",
            "--isolated-custom-gpu-worker",
            "--socket",
            "/tmp/test.sock",
            "--daemon",
        ])
        .expect("parse args");
        assert!(cli.isolated_custom_gpu_worker);
        assert!(cli.daemon);
        let err = run(cli).expect_err("retired --daemon mode must fail loudly");
        assert!(err.to_string().contains("--daemon"));
    }

    #[test]
    fn print_kernel_pins_flag_parses_and_legacy_abi_version_flag_is_removed() {
        let cli = Cli::try_parse_from(["cozy-runtime", "--print-kernel-pins"])
            .expect("parse --print-kernel-pins");
        assert!(cli.print_kernel_pins);
        run(cli).expect("--print-kernel-pins succeeds");

        assert!(
            Cli::try_parse_from(["cozy-runtime", "--sidecar-abi-version"]).is_err(),
            "obsolete --sidecar-abi-version must be removed"
        );
    }

    #[test]
    fn describe_flag_parses_and_runs_without_a_device() {
        let cli = Cli::try_parse_from(["cozy-runtime", "--describe"]).expect("parse --describe");
        assert!(cli.describe);
        run(cli).expect("--describe succeeds on a CPU-only host");
    }

    #[test]
    fn worker_incarnation_flag_parses_applies_and_rejects_zero() {
        let _guard = crate::worker_state::lock_process_worker_incarnation_for_test();
        let cli = Cli::try_parse_from([
            "cozy-runtime",
            "--worker-incarnation",
            "9",
            "--socket",
            "/tmp/test-worker-inc.sock",
        ])
        .expect("parse --worker-incarnation");
        assert_eq!(cli.worker_incarnation, Some(9));
        apply_worker_incarnation(cli.worker_incarnation).expect("apply valid incarnation");
        assert_eq!(
            crate::worker_state::WorkerState::new(&[0]).worker_incarnation(),
            9
        );

        let zero_cli = Cli::try_parse_from([
            "cozy-runtime",
            "--worker-incarnation",
            "0",
            "--socket",
            "/tmp/test-worker-inc.sock",
        ])
        .expect("parse --worker-incarnation 0");
        let err = run(zero_cli).expect_err("--worker-incarnation 0 must be rejected");
        assert!(err.to_string().contains("--worker-incarnation"));
    }

    #[test]
    fn allow_unpinned_kernels_cli_refused_on_non_dev_builds() {
        validate_allow_unpinned_kernels_cli(false, false).unwrap();
        validate_allow_unpinned_kernels_cli(false, true).unwrap();
        validate_allow_unpinned_kernels_cli(true, true).unwrap();

        let err = validate_allow_unpinned_kernels_cli(true, false)
            .expect_err("non-dev build must refuse --allow-unpinned-kernels");
        assert!(err.to_string().contains("--allow-unpinned-kernels"));
        assert!(err.to_string().contains("dev builds"));
    }
}

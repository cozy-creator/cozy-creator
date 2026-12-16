//! Native Rust executor discovery and dispatch policy (`xs-235`).
//!
//! Locates installed native `cozy-runtime` (Strassen diffusion/video DiT) and `cozy-llama`/`cozy-llm`
//! (libllama) binaries. Legacy Python executor / `uv` / PyTorch execution is retired; setting
//! `COZY_EXECUTOR_BACKEND=python` or `COZY_STRASSEN_ONLY=0`/`false` fails loudly with
//! `legacy_python_executor_retired`.

use std::{
    env::{self, VarError},
    ffi::OsString,
    fs,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        RwLock,
    },
};

use serde::{Deserialize, Serialize};

/// Environment variable overriding executor backend selection (`auto` | `strassen`; `python` is retired).
pub(crate) const ENV_BACKEND: &str = "COZY_EXECUTOR_BACKEND";
/// Legacy environment variable for Strassen-only mode (`1`/`true` accepted as no-op; `0`/`false` is retired).
pub(crate) const ENV_STRASSEN_ONLY: &str = "COZY_STRASSEN_ONLY";
/// Environment variable overriding the native `cozy-runtime` binary path.
pub(crate) const ENV_RUNTIME_BIN: &str = "COZY_NATIVE_RUNTIME_BIN";
/// Environment variable overriding the native `cozy-llm` binary path.
pub(crate) const ENV_LLM_BIN: &str = "COZY_NATIVE_LLM_BIN";

/// All environment variables read by native executor discovery (registered as known in `config`).
pub(crate) const KNOWN_ENV_NAMES: &[&str] = &[
    ENV_BACKEND,
    ENV_STRASSEN_ONLY,
    ENV_RUNTIME_BIN,
    ENV_LLM_BIN,
];

/// Binary filename for `cozy-runtime` on the current target OS.
#[cfg(windows)]
pub(crate) const RUNTIME_BIN_NAME: &str = "cozy-runtime.exe";
/// Binary filename for `cozy-runtime` on the current target OS.
#[cfg(not(windows))]
pub(crate) const RUNTIME_BIN_NAME: &str = "cozy-runtime";

/// Hidden multi-call subcommand intercepted by the unified `cozy` binary (`#4429`).
pub(crate) const RUNTIME_SUBCOMMAND: &str = "__cozy_runtime";
/// Hidden multi-call subcommand for process-isolated custom-GPU-kernel `.wasm` workers (`#4591`).
pub(crate) const WASM_GPU_WORKER_SUBCOMMAND: &str = "__cozy_wasm_gpu_worker";
/// Hidden CLI flag enabling isolated custom-GPU-kernel mode on standalone `cozy-runtime` (`#4591`).
pub(crate) const ISOLATED_CUSTOM_GPU_WORKER_FLAG: &str = "--isolated-custom-gpu-worker";

static MULTI_CALL_RUNTIME_ENABLED: AtomicBool = AtomicBool::new(false);
static MANUAL_RUNTIME_OVERRIDE: RwLock<Option<PathBuf>> = RwLock::new(None);

/// Opt this process into the unified multi-call `cozy __cozy_runtime` dispatch (`#4429`).
///
/// Called exclusively by the `cozy` binary entrypoint (`crates/cozy/src/main.rs`) after handling
/// hidden subcommands, so `cargo test -p engine` or other non-`cozy` binaries never accidentally
/// spawn themselves with `__cozy_runtime`.
pub fn enable_multi_call_runtime() {
    MULTI_CALL_RUNTIME_ENABLED.store(true, Ordering::Release);
}

/// Whether this process is running inside the unified multi-call `cozy` binary (`#4429`).
pub(crate) fn is_multi_call_runtime_enabled() -> bool {
    MULTI_CALL_RUNTIME_ENABLED.load(Ordering::Acquire)
}

/// Register or clear the explicit standalone `cozy-runtime` binary path installed by
/// `cozy machine update --strassen` (`#4429`).
///
/// When set in a unified multi-call `cozy` process, this explicit hot-swap override takes
/// precedence over `cozy __cozy_runtime` (while `COZY_NATIVE_RUNTIME_BIN` still wins over both).
pub(crate) fn set_manual_runtime_override(path: Option<PathBuf>) {
    match MANUAL_RUNTIME_OVERRIDE.write() {
        Ok(mut guard) => *guard = path,
        Err(poisoned) => *poisoned.into_inner() = path,
    }
}

pub(crate) fn manual_runtime_override() -> Option<PathBuf> {
    match MANUAL_RUNTIME_OVERRIDE.read() {
        Ok(guard) => guard.clone(),
        Err(poisoned) => poisoned.into_inner().clone(),
    }
}

/// Primary binary filename for the native libllama executor (`cozy-llama`) on the current target OS.
#[cfg(windows)]
pub(crate) const LLM_BIN_NAME: &str = "cozy-llama.exe";
/// Primary binary filename for the native libllama executor (`cozy-llama`) on the current target OS.
#[cfg(not(windows))]
pub(crate) const LLM_BIN_NAME: &str = "cozy-llama";

/// Compatibility alias binary filename (`cozy-llm`) on the current target OS.
#[cfg(windows)]
pub(crate) const LLM_COMPAT_BIN_NAME: &str = "cozy-llm.exe";
/// Compatibility alias binary filename (`cozy-llm`) on the current target OS.
#[cfg(not(windows))]
pub(crate) const LLM_COMPAT_BIN_NAME: &str = "cozy-llm";

/// Ordered candidate binary filenames for [`NativeFamily::Llm`] (`cozy-llama` preferred,
/// `cozy-llm` compatibility alias fallback).
pub(crate) const LLM_BIN_CANDIDATES: &[&str] = &[LLM_BIN_NAME, LLM_COMPAT_BIN_NAME];

/// Configured executor backend dispatch mode (`COZY_EXECUTOR_BACKEND`).
///
/// Legacy Python execution has been retired; `strassen` (and `auto` / empty) are accepted as
/// no-ops so live baked pods continue booting cleanly.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ExecutorBackend {
    /// Native Strassen/libllama Rust executors.
    #[default]
    Strassen,
}

impl ExecutorBackend {
    /// Parse `COZY_EXECUTOR_BACKEND` (empty/`auto`/`strassen` -> `Strassen`; `python` -> loud refusal).
    pub(crate) fn parse(raw: &str) -> Result<Self, NativeRefusal> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" | "strassen" => Ok(Self::Strassen),
            "python" => Err(NativeRefusal {
                code: "legacy_python_executor_retired",
                detail: format!(
                    "{ENV_BACKEND}=python is retired: cozy-creator runs native Strassen (`cozy-runtime`) and `cozy-llama` executors only"
                ),
            }),
            other => Err(NativeRefusal {
                code: "native_executor_config_invalid",
                detail: format!(
                    "{ENV_BACKEND}={other:?} is invalid; expected `strassen` or `auto` (`python` is retired)"
                ),
            }),
        }
    }
}

/// Which native Rust executor family can serve a package.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NativeFamily {
    /// Diffusion / video DiT model family served by `cozy-runtime` (Strassen).
    Strassen,
    /// Text / chat LLM family served by `cozy-llm` (libllama).
    Llm,
}

/// Resolved `cozy-runtime` launch target: either the unified `cozy` binary invoked via its hidden
/// `cozy __cozy_runtime` multi-call subcommand (`#4429`), or an explicit standalone `cozy-runtime`
/// binary (`COZY_NATIVE_RUNTIME_BIN`, manual `--strassen` hot-swap override, or legacy sibling /
/// `~/.cozy/bin/cozy-runtime` fallback when multi-call is disabled).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ResolvedRuntime {
    pub binary: PathBuf,
    pub multi_call: bool,
}

impl ResolvedRuntime {
    pub(crate) fn standalone(binary: PathBuf) -> Self {
        Self {
            binary,
            multi_call: false,
        }
    }

    pub(crate) fn multi_call(binary: PathBuf) -> Self {
        Self {
            binary,
            multi_call: true,
        }
    }

    pub(crate) fn into_strassen_executor(self) -> NativeExecutor {
        if self.multi_call {
            NativeExecutor::StrassenMultiCall(self.binary)
        } else {
            NativeExecutor::Strassen(self.binary)
        }
    }
}

fn is_false(value: &bool) -> bool {
    !*value
}

/// Concrete native Rust executor binary selected for a generation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "binary", rename_all = "snake_case")]
pub(crate) enum NativeExecutor {
    /// Standalone native Strassen worker (`cozy-runtime`).
    Strassen(PathBuf),
    /// Unified multi-call `cozy` binary invoked as `cozy __cozy_runtime` (`#4429`).
    StrassenMultiCall(PathBuf),
    /// Sandboxed `.wasm` package executed inside `cozy-runtime`'s `wasmtime` host.
    ///
    /// - When `uses_custom_gpu_kernels` is `false` (pure-Strassen `.wasm`), runs in-process over
    ///   Strassen's shared CUDA/Metal context via the multi-lane `cozy-runtime` node daemon
    ///   (0 extra VRAM overhead).
    /// - When `uses_custom_gpu_kernels` is `true` (`.wasm` bundling custom `.fatbin`/`.ptx`/
    ///   `.metallib` GPU kernels), spawns an isolated child OS process (`cozy __cozy_wasm_gpu_worker`)
    ///   with its own dedicated CUDA/Metal context and hard `SIGKILL` execution watchdog (`#4591`).
    StrassenWasm {
        binary: PathBuf,
        multi_call: bool,
        wasm_module: PathBuf,
        wasm_sha256: String,
        #[serde(default, skip_serializing_if = "is_false")]
        uses_custom_gpu_kernels: bool,
    },
    /// Native libllama worker (`cozy-llm`).
    Llm(PathBuf),
}

impl NativeExecutor {
    /// Path to the native executor binary.
    pub(crate) fn binary(&self) -> &Path {
        match self {
            Self::Strassen(path)
            | Self::StrassenMultiCall(path)
            | Self::Llm(path)
            | Self::StrassenWasm { binary: path, .. } => path.as_path(),
        }
    }

    /// When this executor hosts a sandboxed `.wasm` module, returns `(wasm_module_path, sha256)`.
    pub(crate) fn wasm_module(&self) -> Option<(&Path, &str)> {
        match self {
            Self::StrassenWasm {
                wasm_module,
                wasm_sha256,
                ..
            } => Some((wasm_module.as_path(), wasm_sha256.as_str())),
            Self::Strassen(_) | Self::StrassenMultiCall(_) | Self::Llm(_) => None,
        }
    }

    /// Whether this executor hosts a sandboxed `.wasm` plugin.
    pub(crate) fn is_wasm(&self) -> bool {
        matches!(self, Self::StrassenWasm { .. })
    }

    /// Whether this executor hosts a `.wasm` package declaring custom GPU kernels that MUST run in
    /// its own isolated child OS process (`cozy __cozy_wasm_gpu_worker`) with a dedicated
    /// CUDA/Metal context (`#4591`).
    pub(crate) fn uses_custom_gpu_kernels(&self) -> bool {
        matches!(
            self,
            Self::StrassenWasm {
                uses_custom_gpu_kernels: true,
                ..
            }
        )
    }

    /// Whether this executor invokes the unified `cozy` binary via `cozy __cozy_runtime` or
    /// `cozy __cozy_wasm_gpu_worker`.
    pub(crate) fn is_multi_call(&self) -> bool {
        matches!(
            self,
            Self::StrassenMultiCall(_)
                | Self::StrassenWasm {
                    multi_call: true,
                    ..
                }
        )
    }

    /// Stable machine-readable identifier for this executor kind.
    pub(crate) fn kind_str(&self) -> &'static str {
        match self {
            Self::Strassen(_) | Self::StrassenMultiCall(_) => "cozy-runtime",
            Self::StrassenWasm {
                uses_custom_gpu_kernels: true,
                ..
            } => "cozy-wasm-gpu-worker",
            Self::StrassenWasm {
                uses_custom_gpu_kernels: false,
                ..
            } => "cozy-runtime-wasm",
            Self::Llm(_) => "cozy-llm",
        }
    }

    /// Whether this native executor binary natively handles multi-GPU groups without requiring
    /// a `Hello::multi_lane > 0` node-daemon capability negotiation.
    ///
    /// Native Strassen (`cozy-runtime`) negotiates multi-lane capability via `Hello`; until
    /// `Hello::parallel_capabilities` advertises wired multi-rank execution, Engine keeps
    /// constructed Strassen models single-GPU (`degree = 1`).
    pub(crate) fn supports_multi_gpu_group(&self) -> bool {
        match self {
            Self::Strassen(_) | Self::StrassenMultiCall(_) | Self::StrassenWasm { .. } => false,
            Self::Llm(_) => true,
        }
    }

    /// CLI arguments to dial Engine's listening `executor-api` IPC endpoint.
    ///
    /// - Standalone `cozy-runtime` dials with `--connect <endpoint>`.
    /// - Unified multi-call `cozy` dials with `__cozy_runtime --connect <endpoint>`.
    /// - Isolated custom-GPU-kernel `.wasm` worker dials with
    ///   `__cozy_wasm_gpu_worker --connect <endpoint>` (multi-call) or
    ///   `--isolated-custom-gpu-worker --connect <endpoint>` (standalone).
    /// - `cozy-llm` dials with `--socket <endpoint> --root <root>`.
    pub(crate) fn spawn_args(&self, socket: &Path, root: &Path) -> Vec<OsString> {
        match self {
            Self::Strassen(_) => {
                vec![OsString::from("--connect"), socket.as_os_str().to_os_string()]
            }
            Self::StrassenMultiCall(_) => vec![
                OsString::from(RUNTIME_SUBCOMMAND),
                OsString::from("--connect"),
                socket.as_os_str().to_os_string(),
            ],
            Self::StrassenWasm {
                multi_call,
                uses_custom_gpu_kernels: true,
                ..
            } => {
                if *multi_call {
                    vec![
                        OsString::from(WASM_GPU_WORKER_SUBCOMMAND),
                        OsString::from("--connect"),
                        socket.as_os_str().to_os_string(),
                    ]
                } else {
                    vec![
                        OsString::from(ISOLATED_CUSTOM_GPU_WORKER_FLAG),
                        OsString::from("--connect"),
                        socket.as_os_str().to_os_string(),
                    ]
                }
            }
            Self::StrassenWasm {
                multi_call,
                uses_custom_gpu_kernels: false,
                ..
            } => {
                let mut args = Vec::with_capacity(if *multi_call { 3 } else { 2 });
                if *multi_call {
                    args.push(OsString::from(RUNTIME_SUBCOMMAND));
                }
                args.push(OsString::from("--connect"));
                args.push(socket.as_os_str().to_os_string());
                args
            }
            Self::Llm(_) => vec![
                OsString::from("--socket"),
                socket.as_os_str().to_os_string(),
                OsString::from("--root"),
                root.as_os_str().to_os_string(),
            ],
        }
    }
}

/// Structured refusal when native execution is unavailable or misconfigured.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct NativeRefusal {
    pub code: &'static str,
    pub detail: String,
}

impl std::fmt::Display for NativeRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.detail)
    }
}

impl std::error::Error for NativeRefusal {}

/// Snapshot of native executor policy and discovered binaries.
#[derive(Clone, Debug)]
pub(crate) struct NativeDiscovery {
    pub backend: Result<ExecutorBackend, NativeRefusal>,
    pub strassen_only: Result<(), NativeRefusal>,
    pub runtime_bin: Result<Option<ResolvedRuntime>, NativeRefusal>,
    pub llm_bin: Result<Option<PathBuf>, NativeRefusal>,
}

impl NativeDiscovery {
    /// Discover installed native binaries and backend policy from the current process environment.
    pub(crate) fn from_env() -> Self {
        let backend = parse_backend_env(env::var(ENV_BACKEND));
        let strassen_only = parse_strassen_only_env(env::var(ENV_STRASSEN_ONLY));
        let current_exe = current_executable();
        let exe_dir = current_exe
            .as_deref()
            .and_then(Path::parent)
            .map(Path::to_path_buf);
        let home_dir = home_directory();
        let cozy_home = cozy_home_directory();
        let multi_call_enabled = is_multi_call_runtime_enabled();
        let manual_override = if multi_call_enabled {
            manual_runtime_override()
        } else {
            None
        };

        let runtime_bin = locate_runtime_with_policy_and_cozy_home(
            env::var(ENV_RUNTIME_BIN),
            exe_dir.as_deref(),
            if multi_call_enabled {
                current_exe.as_deref()
            } else {
                None
            },
            manual_override.as_deref(),
            home_dir.as_deref(),
            cozy_home.as_deref(),
        );
        let llm_bin = locate_binary_candidates_with_cozy_home(
            env::var(ENV_LLM_BIN),
            exe_dir.as_deref(),
            home_dir.as_deref(),
            cozy_home.as_deref(),
            LLM_BIN_CANDIDATES,
            ENV_LLM_BIN,
        );

        Self {
            backend,
            strassen_only,
            runtime_bin,
            llm_bin,
        }
    }

    /// Select the `cozy-runtime` binary for hosting a sandboxed `.wasm` plugin package.
    pub(crate) fn select_runtime_for_wasm(&self, package: &str) -> Result<ResolvedRuntime, NativeRefusal> {
        let _backend = self.backend.clone()?;
        self.strassen_only.clone()?;
        match self.runtime_bin.clone()? {
            Some(resolved) => Ok(resolved),
            None => Err(missing_binary_refusal(
                RUNTIME_BIN_NAME,
                ENV_RUNTIME_BIN,
                package,
                "Wasm plugin execution",
            )),
        }
    }

    /// Select the native Rust executor binary for `package` (e.g. `"cozy-creator/flux-2"`).
    pub(crate) fn select(&self, package: &str) -> Result<NativeExecutor, NativeRefusal> {
        let _backend = self.backend.clone()?;
        self.strassen_only.clone()?;

        let runtime_bin = self.runtime_bin.clone()?;
        let llm_bin = self.llm_bin.clone()?;

        match classify_package(package) {
            Some(NativeFamily::Llm) => match llm_bin {
                Some(path) => Ok(NativeExecutor::Llm(path)),
                None => Err(missing_binary_refusal(
                    LLM_BIN_NAME,
                    ENV_LLM_BIN,
                    package,
                    "Strassen native execution",
                )),
            },
            Some(NativeFamily::Strassen) | None => match runtime_bin {
                Some(resolved) => Ok(resolved.into_strassen_executor()),
                None => Err(missing_binary_refusal(
                    RUNTIME_BIN_NAME,
                    ENV_RUNTIME_BIN,
                    package,
                    "Strassen native execution",
                )),
            },
        }
    }
}

/// Validate retired/invalid executor environment variables eagerly at process startup.
pub(crate) fn validate_env() -> Result<(), NativeRefusal> {
    parse_backend_env(env::var(ENV_BACKEND))?;
    parse_strassen_only_env(env::var(ENV_STRASSEN_ONLY))?;
    Ok(())
}

/// Parse `COZY_EXECUTOR_BACKEND` from `env::var`, refusing retired `python` and invalid values.
pub(crate) fn parse_backend_env(raw: Result<String, VarError>) -> Result<ExecutorBackend, NativeRefusal> {
    match raw {
        Ok(val) => ExecutorBackend::parse(&val),
        Err(VarError::NotPresent) => Ok(ExecutorBackend::Strassen),
        Err(VarError::NotUnicode(_)) => Err(NativeRefusal {
            code: "native_executor_config_invalid",
            detail: format!("{ENV_BACKEND} is not valid UTF-8"),
        }),
    }
}

/// Parse `COZY_STRASSEN_ONLY` strictly: unset/`""`/`"1"|"true"|"yes"|"on"` are accepted as no-ops;
/// `"0"|"false"|"no"|"off"` fail loudly with `legacy_python_executor_retired`; anything else or
/// non-UTF-8 fails with `native_executor_config_invalid`.
pub(crate) fn parse_strassen_only_env(raw: Result<String, VarError>) -> Result<(), NativeRefusal> {
    match raw {
        Err(VarError::NotPresent) => Ok(()),
        Err(VarError::NotUnicode(_)) => Err(NativeRefusal {
            code: "native_executor_config_invalid",
            detail: format!("{ENV_STRASSEN_ONLY} is not valid UTF-8"),
        }),
        Ok(val) => match val.trim().to_ascii_lowercase().as_str() {
            "" | "1" | "true" | "yes" | "on" => Ok(()),
            "0" | "false" | "no" | "off" => Err(NativeRefusal {
                code: "legacy_python_executor_retired",
                detail: format!(
                    "{ENV_STRASSEN_ONLY}={val:?} is retired: legacy Python execution has been removed; cozy-creator always runs Strassen native executors"
                ),
            }),
            other => Err(NativeRefusal {
                code: "native_executor_config_invalid",
                detail: format!(
                    "{ENV_STRASSEN_ONLY}={other:?} is invalid; expected `1`/`true` (no-op) or unset (`0`/`false` is retired)"
                ),
            }),
        },
    }
}

/// Advertised `StatusFrame::executor_backend` value (always `"strassen"` after full cutover).
pub(crate) fn status_executor_backend() -> &'static str {
    "strassen"
}

/// Classify a package name (`org/name` or bare `name`) into a natively supported Rust executor family.
///
/// Uses strict separator-bounded matching and excludes utility suffixes (`-tools`, `-utils`) so
/// unrelated or helper Python packages (for example `"cozy-creator/minimax-h3-tools"`,
/// `"acme/llm-eval"`, `"acme/pullman"`, or `"acme/sdxlator"`) never misroute to native binaries.
pub(crate) fn classify_package(package: &str) -> Option<NativeFamily> {
    let bare = package
        .rsplit('/')
        .next()
        .unwrap_or(package)
        .split(['@', ':'])
        .next()
        .unwrap_or_default();
    let normalized = normalize_slug(bare);
    if normalized.is_empty() {
        return None;
    }

    // Companion utility / tooling packages stay on Python even when they share a model prefix.
    if normalized.ends_with("-tools") || normalized.ends_with("-utils") {
        return None;
    }

    // Native Strassen diffusion / video DiT / vision families (`crates/models/*` + `cozy-runtime`).
    const STRASSEN_PREFIXES: &[&str] = &[
        "flux-2",
        "flux2",
        "flux-3-klein",
        "flux3-klein",
        "flux-3",
        "hunyuan-image-3",
        "hunyuan-image3",
        "sdxl",
        "stable-diffusion-xl",
        "qwen-image-2",
        "qwen-image2",
        "minimax-h3",
        "minimax-h3-image",
        "minimaxh3",
        "p-h3-image",
        "ph3-image",
        "orbit",
        "ltx-2-5",
        "ltx2-5",
        "ltx25",
        "krea-2",
        "krea2",
        "moss-image",
        "relayvsr",
        "relay-vsr",
        "upscale-models",
        "upscale-dat2",
        "birefnet",
        "anima",
        "hidream-o1",
        "kandinsky-6",
        "kandinsky6",
        "hy-nomas",
        "hynomas",
        "ideogram-4-6",
        "ideogram46",
    ];
    if STRASSEN_PREFIXES
        .iter()
        .any(|prefix| matches_prefix_boundary(&normalized, prefix))
    {
        return Some(NativeFamily::Strassen);
    }

    // Native libllama LLM families (`cozy-llm`): exact `"llm"` or known native LLM slugs/prefixes
    // (`qwen3`, `qwen3.5`, `qwen3.6`, `qwen-3*`, `qwen4`, `qwen-4*`, `cozy-llm*`, `cozy-llama*`).
    const LLM_PREFIXES: &[&str] = &["qwen3", "qwen-3", "qwen4", "qwen-4", "cozy-llm", "cozy-llama"];
    if normalized == "llm"
        || LLM_PREFIXES
            .iter()
            .any(|prefix| matches_prefix_boundary(&normalized, prefix))
    {
        return Some(NativeFamily::Llm);
    }

    None
}

fn normalize_slug(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.trim().chars().map(|c| c.to_ascii_lowercase()) {
        let ch = if matches!(ch, '_' | '.') { '-' } else { ch };
        if ch == '-' && out.ends_with('-') {
            continue;
        }
        out.push(ch);
    }
    out.trim_matches('-').to_owned()
}

fn matches_prefix_boundary(slug: &str, prefix: &str) -> bool {
    slug == prefix
        || slug
            .strip_prefix(prefix)
            .is_some_and(|rest| rest.starts_with('-'))
}

fn missing_binary_refusal(
    bin_name: &str,
    override_env: &str,
    package: &str,
    reason: &str,
) -> NativeRefusal {
    let checked = if bin_name == RUNTIME_BIN_NAME {
        format!(
            "checked {override_env}, manual --strassen override, unified multi-call \
             ({RUNTIME_SUBCOMMAND}), sibling of current executable, and ~/.cozy/bin/{bin_name}"
        )
    } else {
        format!(
            "checked {override_env}, sibling of current executable, and ~/.cozy/bin/{bin_name}"
        )
    };
    NativeRefusal {
        code: "native_executor_missing",
        detail: format!(
            "{reason} requires native `{bin_name}` for `{package}`, but no executable was found \
             ({checked})"
        ),
    }
}

/// Locate the `cozy-runtime` executable to spawn in priority order (`#4429`):
///
/// When `multi_call_exe` is `Some` (unified `cozy` binary):
/// 1. Explicit `COZY_NATIVE_RUNTIME_BIN` env var (validated loudly; never silently falls back),
/// 2. Explicit manual `--strassen` hot-swap override (`manual_override`), if executable,
/// 3. Unified multi-call `cozy __cozy_runtime` (`multi_call_exe`) — beats any stale standalone
///    sibling or `~/.cozy/bin/cozy-runtime` left over from earlier installs,
/// 4. Standalone sibling / `~/.cozy/bin/cozy-runtime` only if `multi_call_exe` is unavailable.
///
/// When `multi_call_exe` is `None` (`cargo test -p engine` or standalone engine builds):
/// 1. Explicit `COZY_NATIVE_RUNTIME_BIN` env var (validated loudly),
/// 2. Standalone sibling `cozy-runtime` next to the current executable,
/// 3. Standalone `~/.cozy/bin/cozy-runtime`.
#[cfg(test)]
pub(crate) fn locate_runtime_with_policy(
    override_env_val: Result<String, VarError>,
    exe_dir: Option<&Path>,
    multi_call_exe: Option<&Path>,
    manual_override: Option<&Path>,
    home_dir: Option<&Path>,
) -> Result<Option<ResolvedRuntime>, NativeRefusal> {
    locate_runtime_with_policy_and_cozy_home(
        override_env_val,
        exe_dir,
        multi_call_exe,
        manual_override,
        home_dir,
        None,
    )
}

fn locate_runtime_with_policy_and_cozy_home(
    override_env_val: Result<String, VarError>,
    exe_dir: Option<&Path>,
    multi_call_exe: Option<&Path>,
    manual_override: Option<&Path>,
    home_dir: Option<&Path>,
    cozy_home: Option<&Path>,
) -> Result<Option<ResolvedRuntime>, NativeRefusal> {
    if let Some(explicit) = validate_explicit_override(override_env_val, ENV_RUNTIME_BIN)? {
        return Ok(Some(ResolvedRuntime::standalone(explicit)));
    }

    if let Some(exe) = multi_call_exe {
        if let Some(override_path) = manual_override {
            if is_executable_file(override_path) {
                if let Ok(canonical) = fs::canonicalize(override_path) {
                    return Ok(Some(ResolvedRuntime::standalone(canonical)));
                }
            }
        }
        if is_executable_file(exe) {
            if let Ok(canonical) = fs::canonicalize(exe) {
                return Ok(Some(ResolvedRuntime::multi_call(canonical)));
            }
        }
    }

    if let Some(standalone) = locate_binary_candidates_with_cozy_home(
        Err(VarError::NotPresent),
        exe_dir,
        home_dir,
        cozy_home,
        &[RUNTIME_BIN_NAME],
        ENV_RUNTIME_BIN,
    )? {
        return Ok(Some(ResolvedRuntime::standalone(standalone)));
    }

    Ok(None)
}

fn current_executable() -> Option<PathBuf> {
    platform::exe::launch()
        .map(|launch| launch.path.clone())
        .filter(|path| is_executable_file(path))
        .or_else(|| env::current_exe().ok().filter(|path| is_executable_file(path)))
}

/// Locate and canonicalize a native executor binary in priority order:
/// 1. Explicit override env var (`COZY_NATIVE_RUNTIME_BIN` / `COZY_NATIVE_LLM_BIN`) — when set,
///    invalid/empty/non-UTF-8/missing/non-file/non-executable values fail loudly with
///    `native_executor_config_invalid` (never silently falling back to Python),
/// 2. Sibling of the current executable,
/// 3. `~/.cozy/bin/<bin_name>`.
#[cfg(test)]
pub(crate) fn locate_binary(
    override_env_val: Result<String, VarError>,
    exe_dir: Option<&Path>,
    home_dir: Option<&Path>,
    bin_name: &str,
    override_env: &str,
) -> Result<Option<PathBuf>, NativeRefusal> {
    locate_binary_candidates(
        override_env_val,
        exe_dir,
        home_dir,
        &[bin_name],
        override_env,
    )
}

fn validate_explicit_override(
    override_env_val: Result<String, VarError>,
    override_env: &str,
) -> Result<Option<PathBuf>, NativeRefusal> {
    match override_env_val {
        Err(VarError::NotPresent) => Ok(None),
        Err(VarError::NotUnicode(_)) => Err(NativeRefusal {
            code: "native_executor_config_invalid",
            detail: format!("{override_env} is not valid UTF-8"),
        }),
        Ok(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Err(NativeRefusal {
                    code: "native_executor_config_invalid",
                    detail: format!("{override_env} is set but empty"),
                });
            }
            let explicit = Path::new(trimmed);
            let metadata = fs::metadata(explicit).map_err(|err| NativeRefusal {
                code: "native_executor_config_invalid",
                detail: format!(
                    "{override_env} points to {}, which is not accessible: {err}",
                    explicit.display()
                ),
            })?;
            if !metadata.is_file() {
                return Err(NativeRefusal {
                    code: "native_executor_config_invalid",
                    detail: format!(
                        "{override_env} points to {}, which is not a regular file",
                        explicit.display()
                    ),
                });
            }
            if !is_executable_file(explicit) {
                return Err(NativeRefusal {
                    code: "native_executor_config_invalid",
                    detail: format!(
                        "{override_env} points to {}, which is not executable",
                        explicit.display()
                    ),
                });
            }
            let canonical = fs::canonicalize(explicit).map_err(|err| NativeRefusal {
                code: "native_executor_config_invalid",
                detail: format!(
                    "{override_env} points to {}, which could not be canonicalized: {err}",
                    explicit.display()
                ),
            })?;
            Ok(Some(canonical))
        }
    }
}

/// Locate and canonicalize the first matching native executor binary among `bin_names` in priority
/// order (explicit override env var, sibling of current executable checking `bin_names` in order,
/// then `~/.cozy/bin/` checking `bin_names` in order).
#[cfg(test)]
pub(crate) fn locate_binary_candidates(
    override_env_val: Result<String, VarError>,
    exe_dir: Option<&Path>,
    home_dir: Option<&Path>,
    bin_names: &[&str],
    override_env: &str,
) -> Result<Option<PathBuf>, NativeRefusal> {
    locate_binary_candidates_with_cozy_home(
        override_env_val,
        exe_dir,
        home_dir,
        None,
        bin_names,
        override_env,
    )
}

fn locate_binary_candidates_with_cozy_home(
    override_env_val: Result<String, VarError>,
    exe_dir: Option<&Path>,
    home_dir: Option<&Path>,
    cozy_home: Option<&Path>,
    bin_names: &[&str],
    override_env: &str,
) -> Result<Option<PathBuf>, NativeRefusal> {
    if let Some(canonical) = validate_explicit_override(override_env_val, override_env)? {
        return Ok(Some(canonical));
    }

    if let Some(dir) = exe_dir {
        for &bin_name in bin_names {
            let sibling = dir.join(bin_name);
            if is_executable_file(&sibling) {
                if let Ok(canonical) = fs::canonicalize(&sibling) {
                    return Ok(Some(canonical));
                }
            }
        }
    }

    let mut search_roots: Vec<PathBuf> = Vec::new();
    if let Some(root) = cozy_home {
        search_roots.push(root.to_path_buf());
    }
    if let Some(home) = home_dir {
        let default_cozy = home.join(".cozy");
        if !search_roots.contains(&default_cozy) {
            search_roots.push(default_cozy);
        }
    }
    let version_dir = format!("v{}", env!("CARGO_PKG_VERSION"));
    for root in search_roots {
        let sidecars_dir = root.join("sidecars").join(&version_dir);
        for &bin_name in bin_names {
            let installed = sidecars_dir.join(bin_name);
            if is_executable_file(&installed) {
                if let Ok(canonical) = fs::canonicalize(&installed) {
                    return Ok(Some(canonical));
                }
            }
        }
    }

    Ok(None)
}

fn cozy_home_directory() -> Option<PathBuf> {
    env::var_os("COZY_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

fn home_directory() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        env::var_os("USERPROFILE")
            .or_else(|| env::var_os("HOME"))
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    }
    #[cfg(not(windows))]
    {
        env::var_os("HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    }
}

/// True when `path` exists, is a regular file, and carries execute permission on Unix.
pub(crate) fn is_executable_file(path: &Path) -> bool {
    let Ok(metadata) = fs::metadata(path) else {
        return false;
    };
    if !metadata.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        metadata.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn make_fake_exec(path: &Path) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, b"#!/bin/sh\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
        }
    }

    #[test]
    fn spawn_args_matches_strassen_and_llm_cli_contracts() {
        let socket = Path::new("/tmp/cozy-test/executor.sock");
        let root = Path::new("/tmp/cozy-test/exec-root");

        let strassen = NativeExecutor::Strassen(PathBuf::from("/usr/local/bin/cozy-runtime"));
        assert!(!strassen.is_multi_call());
        assert_eq!(
            strassen.spawn_args(socket, root),
            vec![
                OsString::from("--connect"),
                OsString::from("/tmp/cozy-test/executor.sock"),
            ]
        );

        let unified = NativeExecutor::StrassenMultiCall(PathBuf::from("/usr/local/bin/cozy"));
        assert!(unified.is_multi_call());
        assert_eq!(unified.kind_str(), "cozy-runtime");
        assert_eq!(
            unified.spawn_args(socket, root),
            vec![
                OsString::from(RUNTIME_SUBCOMMAND),
                OsString::from("--connect"),
                OsString::from("/tmp/cozy-test/executor.sock"),
            ]
        );

        let wasm_standalone = NativeExecutor::StrassenWasm {
            binary: PathBuf::from("/usr/local/bin/cozy-runtime"),
            multi_call: false,
            wasm_module: PathBuf::from("/tmp/module.wasm"),
            wasm_sha256: "a".repeat(64),
            uses_custom_gpu_kernels: false,
        };
        assert!(!wasm_standalone.is_multi_call());
        assert!(!wasm_standalone.uses_custom_gpu_kernels());
        assert_eq!(wasm_standalone.kind_str(), "cozy-runtime-wasm");
        assert_eq!(
            wasm_standalone.spawn_args(socket, root),
            vec![
                OsString::from("--connect"),
                OsString::from("/tmp/cozy-test/executor.sock"),
            ]
        );

        let wasm_unified = NativeExecutor::StrassenWasm {
            binary: PathBuf::from("/usr/local/bin/cozy"),
            multi_call: true,
            wasm_module: PathBuf::from("/tmp/module.wasm"),
            wasm_sha256: "a".repeat(64),
            uses_custom_gpu_kernels: false,
        };
        assert!(wasm_unified.is_multi_call());
        assert!(!wasm_unified.uses_custom_gpu_kernels());
        assert_eq!(
            wasm_unified.spawn_args(socket, root),
            vec![
                OsString::from(RUNTIME_SUBCOMMAND),
                OsString::from("--connect"),
                OsString::from("/tmp/cozy-test/executor.sock"),
            ]
        );

        let wasm_custom_unified = NativeExecutor::StrassenWasm {
            binary: PathBuf::from("/usr/local/bin/cozy"),
            multi_call: true,
            wasm_module: PathBuf::from("/tmp/custom.wasm"),
            wasm_sha256: "b".repeat(64),
            uses_custom_gpu_kernels: true,
        };
        assert!(wasm_custom_unified.uses_custom_gpu_kernels());
        assert_eq!(wasm_custom_unified.kind_str(), "cozy-wasm-gpu-worker");
        assert_eq!(
            wasm_custom_unified.spawn_args(socket, root),
            vec![
                OsString::from(WASM_GPU_WORKER_SUBCOMMAND),
                OsString::from("--connect"),
                OsString::from("/tmp/cozy-test/executor.sock"),
            ]
        );

        let wasm_custom_standalone = NativeExecutor::StrassenWasm {
            binary: PathBuf::from("/usr/local/bin/cozy-runtime"),
            multi_call: false,
            wasm_module: PathBuf::from("/tmp/custom.wasm"),
            wasm_sha256: "b".repeat(64),
            uses_custom_gpu_kernels: true,
        };
        assert!(wasm_custom_standalone.uses_custom_gpu_kernels());
        assert_eq!(
            wasm_custom_standalone.spawn_args(socket, root),
            vec![
                OsString::from(ISOLATED_CUSTOM_GPU_WORKER_FLAG),
                OsString::from("--connect"),
                OsString::from("/tmp/cozy-test/executor.sock"),
            ]
        );

        let llm = NativeExecutor::Llm(PathBuf::from("/usr/local/bin/cozy-llm"));
        assert!(!llm.is_multi_call());
        assert_eq!(
            llm.spawn_args(socket, root),
            vec![
                OsString::from("--socket"),
                OsString::from("/tmp/cozy-test/executor.sock"),
                OsString::from("--root"),
                OsString::from("/tmp/cozy-test/exec-root"),
            ]
        );
    }

    #[test]
    fn classify_package_matches_flagship_strassen_and_llm_with_boundaries() {
        for pkg in [
            "cozy-creator/flux-2",
            "cozy/flux-2-dev",
            "cozy/flux2",
            "cozy-creator/flux-3-klein",
            "cozy-creator/flux.3-klein",
            "cozy/flux3-klein",
            "cozy-creator/flux-3",
            "cozy/sdxl",
            "cozy/sdxl-turbo",
            "cozy-creator/qwen-image-2",
            "cozy-creator/qwen_image_2",
            "cozy-creator/minimax-h3",
            "cozy-creator/minimax-h3-image",
            "cozy-creator/minimax_h3_image",
            "prunaai/p-h3-image",
            "prunaai/p_h3_image@0.2.1",
            "cozy/ph3-image",
            "cozy-creator/orbit",
            "cozy/orbit-loop",
            "cozy-creator/ltx-2.5",
            "cozy-creator/ltx-2-5",
            "ltx-2.5@1.0.0",
            "cozy-creator/krea-2",
            "cozy-creator/krea-2-turbo",
            "cozy/krea2",
            "cozy-creator/moss-image",
            "cozy-creator/moss_image",
            "cozy-creator/relayvsr",
            "cozy-creator/relay-vsr",
            "cozy-creator/upscale-models",
            "cozy-creator/upscale_models",
            "cozy-creator/upscale-dat2",
            "cozy-creator/upscale_dat2",
            "cozy-creator/birefnet",
            "cozy/birefnet-hr",
            "_/kandinsky-6",
            "cozy-creator/kandinsky-6",
            "cozy/kandinsky6",
            "kandinsky-6.0@0.1.0",
            "_/ideogram-4-6",
            "cozy-creator/ideogram-4-6",
            "cozy-creator/ideogram-4.6",
            "cozy/ideogram46",
            "ideogram-4-6@0.1.0",
        ] {
            assert_eq!(
                classify_package(pkg),
                Some(NativeFamily::Strassen),
                "expected Strassen for {pkg}"
            );
        }

        // Explicitly confirm `qwen-image-2` routes to Strassen and NOT Llm.
        assert_ne!(
            classify_package("cozy-creator/qwen-image-2"),
            Some(NativeFamily::Llm)
        );

        for pkg in [
            "cozy-creator/qwen3",
            "cozy-creator/qwen3-8b",
            "cozy-creator/qwen3.5",
            "cozy-creator/qwen3.6",
            "cozy/qwen-3-32b",
            "qwen4",
            "_/qwen4",
            "cozy-creator/qwen4",
            "cozy-creator/qwen4-35b-a3b",
            "cozy/qwen-4",
            "cozy-creator/llm",
            "cozy/cozy-llm",
            "cozy/cozy-llama",
        ] {
            assert_eq!(
                classify_package(pkg),
                Some(NativeFamily::Llm),
                "expected Llm for {pkg}"
            );
        }

        // Negative tests: helper/tools/eval/unported packages & innocent words must never match.
        for pkg in [
            "cozy-creator/minimax-h3-tools",
            "cozy-creator/p-h3-image-tools",
            "cozy-creator/flux-2-utils",
            "cozy-creator/flux-3-tools",
            "cozy-creator/krea-2-utils",
            "cozy-creator/moss-tools",
            "cozy-creator/moss-image-utils",
            "cozy-creator/relayvsr-utils",
            "cozy-creator/orbit-tools",
            "cozy-creator/birefnet-utils",
            "cozy-creator/upscale-models-tools",
            "acme/ph3-images",
            "acme/krea2000",
            "acme/mossy",
            "acme/relayvsring",
            "acme/orbital",
            "acme/upscaler",
            "acme/birefnetting",
            "acme/llm-eval",
            "acme/chat-llm",
            "acme/pullman",
            "acme/animal",
            "acme/allman-style",
            "acme/sdxlator",
            "acme/flux-1",
            "acme/qwen-image-1",
            "acme/qwen2",
            "acme/ltx-1.0",
            "acme/custom-audio",
            "",
        ] {
            assert_eq!(
                classify_package(pkg),
                None,
                "expected None for unported/innocent package {pkg}"
            );
        }
    }

    #[test]
    fn env_parsing_strictly_validates_backend_and_strassen_only() {
        assert_eq!(
            parse_backend_env(Err(VarError::NotPresent)).unwrap(),
            ExecutorBackend::Strassen
        );
        assert_eq!(
            parse_backend_env(Ok("".into())).unwrap(),
            ExecutorBackend::Strassen
        );
        assert_eq!(
            parse_backend_env(Ok("AUTO".into())).unwrap(),
            ExecutorBackend::Strassen
        );
        assert_eq!(
            parse_backend_env(Ok("strassen".into())).unwrap(),
            ExecutorBackend::Strassen
        );
        assert_eq!(
            parse_backend_env(Ok("python".into())).unwrap_err().code,
            "legacy_python_executor_retired"
        );
        assert_eq!(
            parse_backend_env(Ok("PYTHON".into())).unwrap_err().code,
            "legacy_python_executor_retired"
        );
        assert_eq!(
            parse_backend_env(Ok("bogus".into())).unwrap_err().code,
            "native_executor_config_invalid"
        );
        assert_eq!(
            parse_backend_env(Err(VarError::NotUnicode(OsString::from("bad"))))
                .unwrap_err()
                .code,
            "native_executor_config_invalid"
        );

        assert!(parse_strassen_only_env(Err(VarError::NotPresent)).is_ok());
        for accepted in ["", "1", "true", "TRUE", "yes", "on", " 1 "] {
            assert!(
                parse_strassen_only_env(Ok(accepted.into())).is_ok(),
                "expected no-op acceptance for COZY_STRASSEN_ONLY={accepted:?}"
            );
        }
        for retired in ["0", "false", "FALSE", "no", "off", "  off "] {
            assert_eq!(
                parse_strassen_only_env(Ok(retired.into()))
                    .unwrap_err()
                    .code,
                "legacy_python_executor_retired",
                "expected loud refusal for COZY_STRASSEN_ONLY={retired:?}"
            );
        }
        for invalid in ["2", "maybe", "strassen", "enabled"] {
            assert_eq!(
                parse_strassen_only_env(Ok(invalid.into()))
                    .unwrap_err()
                    .code,
                "native_executor_config_invalid",
                "expected refusal for COZY_STRASSEN_ONLY={invalid:?}"
            );
        }
        assert_eq!(
            parse_strassen_only_env(Err(VarError::NotUnicode(OsString::from("bad"))))
                .unwrap_err()
                .code,
            "native_executor_config_invalid"
        );
        assert_eq!(classify_package("cozy-creator/anima"), Some(NativeFamily::Strassen));
        assert_eq!(classify_package("anima"), Some(NativeFamily::Strassen));
    }

    #[test]
    fn locate_binary_validates_overrides_loudly_and_canonicalizes_paths() {
        let dir = tempfile::tempdir().unwrap();
        let override_bin = dir.path().join("override").join(RUNTIME_BIN_NAME);
        let exe_dir = dir.path().join("exe");
        let sibling_bin = exe_dir.join(RUNTIME_BIN_NAME);
        let home_dir = dir.path().join("home");
        let home_bin = home_dir
            .join(".cozy")
            .join("sidecars")
            .join(format!("v{}", env!("CARGO_PKG_VERSION")))
            .join(RUNTIME_BIN_NAME);

        // Nothing installed -> Ok(None).
        assert_eq!(
            locate_binary(
                Err(VarError::NotPresent),
                Some(&exe_dir),
                Some(&home_dir),
                RUNTIME_BIN_NAME,
                ENV_RUNTIME_BIN
            )
            .unwrap(),
            None
        );

        // Only ~/.cozy/bin present -> canonicalized ~/.cozy/bin.
        make_fake_exec(&home_bin);
        let home_canon = fs::canonicalize(&home_bin).unwrap();
        assert_eq!(
            locate_binary(
                Err(VarError::NotPresent),
                Some(&exe_dir),
                Some(&home_dir),
                RUNTIME_BIN_NAME,
                ENV_RUNTIME_BIN
            )
            .unwrap(),
            Some(home_canon)
        );

        // Sibling of current exe takes precedence over ~/.cozy/bin and is canonicalized.
        make_fake_exec(&sibling_bin);
        let sibling_canon = fs::canonicalize(&sibling_bin).unwrap();
        assert_eq!(
            locate_binary(
                Err(VarError::NotPresent),
                Some(&exe_dir),
                Some(&home_dir),
                RUNTIME_BIN_NAME,
                ENV_RUNTIME_BIN
            )
            .unwrap(),
            Some(sibling_canon)
        );

        // Explicit override takes precedence and canonicalizes non-normalized paths (`..`).
        make_fake_exec(&override_bin);
        let override_canon = fs::canonicalize(&override_bin).unwrap();
        let unnormalized = dir
            .path()
            .join("override")
            .join(".")
            .join("..")
            .join("override")
            .join(RUNTIME_BIN_NAME);
        let found = locate_binary(
            Ok(unnormalized.to_string_lossy().into_owned()),
            Some(&exe_dir),
            Some(&home_dir),
            RUNTIME_BIN_NAME,
            ENV_RUNTIME_BIN,
        )
        .unwrap()
        .unwrap();
        assert!(found.is_absolute());
        assert_eq!(found, override_canon);

        // Explicit override errors fail loudly (never silently fall back to sibling or Python).
        assert_eq!(
            locate_binary(
                Ok("   ".into()),
                Some(&exe_dir),
                Some(&home_dir),
                RUNTIME_BIN_NAME,
                ENV_RUNTIME_BIN
            )
            .unwrap_err()
            .code,
            "native_executor_config_invalid"
        );
        assert_eq!(
            locate_binary(
                Err(VarError::NotUnicode(OsString::from("bad"))),
                Some(&exe_dir),
                Some(&home_dir),
                RUNTIME_BIN_NAME,
                ENV_RUNTIME_BIN
            )
            .unwrap_err()
            .code,
            "native_executor_config_invalid"
        );
        let missing = dir.path().join("does-not-exist");
        assert_eq!(
            locate_binary(
                Ok(missing.to_string_lossy().into_owned()),
                Some(&exe_dir),
                Some(&home_dir),
                RUNTIME_BIN_NAME,
                ENV_RUNTIME_BIN
            )
            .unwrap_err()
            .code,
            "native_executor_config_invalid"
        );
        // Directory override must be refused loudly.
        assert_eq!(
            locate_binary(
                Ok(exe_dir.to_string_lossy().into_owned()),
                Some(&exe_dir),
                Some(&home_dir),
                RUNTIME_BIN_NAME,
                ENV_RUNTIME_BIN
            )
            .unwrap_err()
            .code,
            "native_executor_config_invalid"
        );
        // Non-executable regular file override must be refused loudly on Unix.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let non_exec = dir.path().join("not-executable");
            fs::write(&non_exec, b"hello").unwrap();
            fs::set_permissions(&non_exec, fs::Permissions::from_mode(0o644)).unwrap();
            assert_eq!(
                locate_binary(
                    Ok(non_exec.to_string_lossy().into_owned()),
                    Some(&exe_dir),
                    Some(&home_dir),
                    RUNTIME_BIN_NAME,
                    ENV_RUNTIME_BIN
                )
                .unwrap_err()
                .code,
                "native_executor_config_invalid"
            );
        }
    }

    #[test]
    fn llm_binary_discovery_prefers_cozy_llama_and_falls_back_to_cozy_llm() {
        let dir = tempfile::tempdir().unwrap();
        let exe_dir = dir.path().join("exe");
        let home_dir = dir.path().join("home");
        let exe_llama = exe_dir.join(LLM_BIN_NAME);
        let exe_llm = exe_dir.join(LLM_COMPAT_BIN_NAME);
        let sidecars = home_dir
            .join(".cozy")
            .join("sidecars")
            .join(format!("v{}", env!("CARGO_PKG_VERSION")));
        let home_llama = sidecars.join(LLM_BIN_NAME);
        let home_llm = sidecars.join(LLM_COMPAT_BIN_NAME);

        // 1. Neither installed -> None.
        assert_eq!(
            locate_binary_candidates(
                Err(VarError::NotPresent),
                Some(&exe_dir),
                Some(&home_dir),
                LLM_BIN_CANDIDATES,
                ENV_LLM_BIN
            )
            .unwrap(),
            None
        );

        // 2. Only compat alias `cozy-llm` in ~/.cozy/bin -> falls back to `cozy-llm`.
        make_fake_exec(&home_llm);
        let home_llm_canon = fs::canonicalize(&home_llm).unwrap();
        assert_eq!(
            locate_binary_candidates(
                Err(VarError::NotPresent),
                Some(&exe_dir),
                Some(&home_dir),
                LLM_BIN_CANDIDATES,
                ENV_LLM_BIN
            )
            .unwrap(),
            Some(home_llm_canon)
        );

        // 3. Adding primary `cozy-llama` in ~/.cozy/bin wins over compat alias `cozy-llm`.
        make_fake_exec(&home_llama);
        let home_llama_canon = fs::canonicalize(&home_llama).unwrap();
        assert_eq!(
            locate_binary_candidates(
                Err(VarError::NotPresent),
                Some(&exe_dir),
                Some(&home_dir),
                LLM_BIN_CANDIDATES,
                ENV_LLM_BIN
            )
            .unwrap(),
            Some(home_llama_canon)
        );

        // 4. Sibling `cozy-llm` in exe_dir falls back cleanly when `cozy-llama` is absent there.
        make_fake_exec(&exe_llm);
        let exe_llm_canon = fs::canonicalize(&exe_llm).unwrap();
        assert_eq!(
            locate_binary_candidates(
                Err(VarError::NotPresent),
                Some(&exe_dir),
                Some(&home_dir),
                LLM_BIN_CANDIDATES,
                ENV_LLM_BIN
            )
            .unwrap(),
            Some(exe_llm_canon)
        );

        // 5. Sibling `cozy-llama` in exe_dir takes precedence over sibling `cozy-llm`.
        make_fake_exec(&exe_llama);
        let exe_llama_canon = fs::canonicalize(&exe_llama).unwrap();
        assert_eq!(
            locate_binary_candidates(
                Err(VarError::NotPresent),
                Some(&exe_dir),
                Some(&home_dir),
                LLM_BIN_CANDIDATES,
                ENV_LLM_BIN
            )
            .unwrap(),
            Some(exe_llama_canon)
        );
    }

    #[test]
    fn status_executor_backend_always_reports_strassen() {
        assert_eq!(status_executor_backend(), "strassen");
    }

    #[test]
    fn locate_runtime_prefers_unified_multi_call_over_stale_standalone_and_honors_explicit_overrides()
    {
        let dir = tempfile::tempdir().unwrap();
        let exe_dir = dir.path().join("exe");
        let fake_cozy = exe_dir.join("cozy");
        let sibling_rt = exe_dir.join(RUNTIME_BIN_NAME);
        let home_dir = dir.path().join("home");
        let home_rt = home_dir
            .join(".cozy")
            .join("sidecars")
            .join(format!("v{}", env!("CARGO_PKG_VERSION")))
            .join(RUNTIME_BIN_NAME);
        let hotswap_rt = dir.path().join("hotswap").join(RUNTIME_BIN_NAME);
        let override_rt = dir.path().join("override").join(RUNTIME_BIN_NAME);
        let socket = Path::new("/tmp/cozy-test/executor.sock");
        let root = Path::new("/tmp/cozy-test/exec-root");

        // 1. Neither standalone binary nor unified current_exe -> Ok(None).
        assert_eq!(
            locate_runtime_with_policy(
                Err(VarError::NotPresent),
                Some(&exe_dir),
                None,
                None,
                Some(&home_dir),
            )
            .unwrap(),
            None
        );

        // 2. Fresh unified install (only `cozy` exists, no standalone `cozy-runtime`) ->
        //    non-cozy callers (multi_call_exe = None) return Ok(None), while unified `cozy`
        //    resolves directly to `(current_exe, ["__cozy_runtime"])`.
        make_fake_exec(&fake_cozy);
        assert_eq!(
            locate_runtime_with_policy(
                Err(VarError::NotPresent),
                Some(&exe_dir),
                None,
                None,
                Some(&home_dir),
            )
            .unwrap(),
            None
        );
        let cozy_canon = fs::canonicalize(&fake_cozy).unwrap();
        let resolved = locate_runtime_with_policy(
            Err(VarError::NotPresent),
            Some(&exe_dir),
            Some(&fake_cozy),
            None,
            Some(&home_dir),
        )
        .unwrap()
        .expect("must resolve to unified multi-call cozy binary");
        assert_eq!(resolved, ResolvedRuntime::multi_call(cozy_canon.clone()));
        let exec = resolved.into_strassen_executor();
        assert_eq!(exec, NativeExecutor::StrassenMultiCall(cozy_canon.clone()));
        assert_eq!(exec.binary(), cozy_canon.as_path());
        assert_eq!(
            exec.spawn_args(socket, root),
            vec![
                OsString::from(RUNTIME_SUBCOMMAND),
                OsString::from("--connect"),
                OsString::from("/tmp/cozy-test/executor.sock"),
            ]
        );

        // 3. Explicit invalid `COZY_NATIVE_RUNTIME_BIN` fails loudly (NEVER falls back to self or
        //    manual hot-swap override).
        make_fake_exec(&hotswap_rt);
        let hotswap_rt_canon = fs::canonicalize(&hotswap_rt).unwrap();
        assert_eq!(
            locate_runtime_with_policy(
                Ok(dir.path().join("missing-runtime").to_string_lossy().into_owned()),
                Some(&exe_dir),
                Some(&fake_cozy),
                Some(&hotswap_rt),
                Some(&home_dir),
            )
            .unwrap_err()
            .code,
            "native_executor_config_invalid"
        );
        assert_eq!(
            locate_runtime_with_policy(
                Ok("   ".into()),
                Some(&exe_dir),
                Some(&fake_cozy),
                Some(&hotswap_rt),
                Some(&home_dir),
            )
            .unwrap_err()
            .code,
            "native_executor_config_invalid"
        );

        // 4. Upgrade safety (#4429 Phase 3): a stale standalone `~/.cozy/bin/cozy-runtime` OR
        //    stale sibling `cozy-runtime` MUST NOT shadow unified `cozy __cozy_runtime`!
        make_fake_exec(&home_rt);
        let home_rt_canon = fs::canonicalize(&home_rt).unwrap();
        assert_eq!(
            locate_runtime_with_policy(
                Err(VarError::NotPresent),
                Some(&exe_dir),
                Some(&fake_cozy),
                None,
                Some(&home_dir),
            )
            .unwrap(),
            Some(ResolvedRuntime::multi_call(cozy_canon.clone())),
            "stale ~/.cozy/bin/cozy-runtime must not shadow unified cozy __cozy_runtime"
        );

        // In standalone mode (multi_call_exe = None, e.g. `cargo test -p engine`), `~/.cozy/bin`
        // still works as before.
        assert_eq!(
            locate_runtime_with_policy(
                Err(VarError::NotPresent),
                Some(&exe_dir),
                None,
                None,
                Some(&home_dir),
            )
            .unwrap(),
            Some(ResolvedRuntime::standalone(home_rt_canon))
        );

        make_fake_exec(&sibling_rt);
        let sibling_rt_canon = fs::canonicalize(&sibling_rt).unwrap();
        assert_eq!(
            locate_runtime_with_policy(
                Err(VarError::NotPresent),
                Some(&exe_dir),
                Some(&fake_cozy),
                None,
                Some(&home_dir),
            )
            .unwrap(),
            Some(ResolvedRuntime::multi_call(cozy_canon.clone())),
            "stale sibling cozy-runtime must not shadow unified cozy __cozy_runtime"
        );
        assert_eq!(
            locate_runtime_with_policy(
                Err(VarError::NotPresent),
                Some(&exe_dir),
                None,
                None,
                Some(&home_dir),
            )
            .unwrap(),
            Some(ResolvedRuntime::standalone(sibling_rt_canon)),
            "standalone mode still prefers sibling cozy-runtime over ~/.cozy/bin"
        );

        // 5. Explicit manual `--strassen` hot-swap override beats unified `cozy __cozy_runtime`,
        //    and falls through cleanly to unified `cozy __cozy_runtime` if the override file was
        //    later removed from disk.
        assert_eq!(
            locate_runtime_with_policy(
                Err(VarError::NotPresent),
                Some(&exe_dir),
                Some(&fake_cozy),
                Some(&hotswap_rt),
                Some(&home_dir),
            )
            .unwrap(),
            Some(ResolvedRuntime::standalone(hotswap_rt_canon))
        );
        let deleted_hotswap = dir.path().join("hotswap").join("deleted-cozy-runtime");
        assert_eq!(
            locate_runtime_with_policy(
                Err(VarError::NotPresent),
                Some(&exe_dir),
                Some(&fake_cozy),
                Some(&deleted_hotswap),
                Some(&home_dir),
            )
            .unwrap(),
            Some(ResolvedRuntime::multi_call(cozy_canon))
        );

        // 6. Explicit `COZY_NATIVE_RUNTIME_BIN` takes top precedence over manual `--strassen`
        //    hot-swap override, unified `cozy __cozy_runtime`, sibling, and `~/.cozy/bin`.
        make_fake_exec(&override_rt);
        let override_rt_canon = fs::canonicalize(&override_rt).unwrap();
        let resolved_override = locate_runtime_with_policy(
            Ok(override_rt.to_string_lossy().into_owned()),
            Some(&exe_dir),
            Some(&fake_cozy),
            Some(&hotswap_rt),
            Some(&home_dir),
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            resolved_override,
            ResolvedRuntime::standalone(override_rt_canon.clone())
        );
        let exec_override = resolved_override.into_strassen_executor();
        assert_eq!(exec_override, NativeExecutor::Strassen(override_rt_canon));
        assert_eq!(
            exec_override.spawn_args(socket, root),
            vec![
                OsString::from("--connect"),
                OsString::from("/tmp/cozy-test/executor.sock"),
            ]
        );

        // 7. Serde round-trip requires explicit `multi_call` on `StrassenWasm`.
        let unified_json = serde_json::to_string(&exec).unwrap();
        let decoded_unified: NativeExecutor = serde_json::from_str(&unified_json).unwrap();
        assert_eq!(decoded_unified, exec);

        let legacy_wasm_json = r#"{"kind":"strassen_wasm","binary":{"binary":"/opt/cozy-runtime","wasm_module":"/tmp/m.wasm","wasm_sha256":"abcd"}}"#;
        assert!(
            serde_json::from_str::<NativeExecutor>(legacy_wasm_json).is_err(),
            "StrassenWasm JSON missing multi_call must be rejected"
        );
        let wasm_exec = NativeExecutor::StrassenWasm {
            binary: PathBuf::from("/opt/cozy-runtime"),
            multi_call: false,
            wasm_module: PathBuf::from("/tmp/m.wasm"),
            wasm_sha256: "abcd".into(),
            uses_custom_gpu_kernels: false,
        };
        let reencoded = serde_json::to_string(&wasm_exec).unwrap();
        assert!(
            reencoded.contains("\"multi_call\":false"),
            "StrassenWasm must serialize multi_call explicitly"
        );
        assert_eq!(
            serde_json::from_str::<NativeExecutor>(&reencoded).unwrap(),
            wasm_exec
        );
        assert!(
            !reencoded.contains("uses_custom_gpu_kernels"),
            "pure-Strassen StrassenWasm should omit false uses_custom_gpu_kernels for schema stability"
        );
    }

    #[test]
    fn discovery_always_selects_native_or_refuses_loudly() {
        let rt = PathBuf::from("/opt/cozy/bin/cozy-runtime");
        let cozy = PathBuf::from("/opt/cozy/bin/cozy");
        let llm = PathBuf::from("/opt/cozy/bin/cozy-llm");

        // 1. Both native binaries installed -> routes diffusion/custom to Strassen and LLMs to cozy-llm.
        let both = NativeDiscovery {
            backend: Ok(ExecutorBackend::Strassen),
            strassen_only: Ok(()),
            runtime_bin: Ok(Some(ResolvedRuntime::standalone(rt.clone()))),
            llm_bin: Ok(Some(llm.clone())),
        };
        assert_eq!(
            both.select("cozy-creator/flux-2").unwrap(),
            NativeExecutor::Strassen(rt.clone())
        );
        assert_eq!(
            both.select("cozy-creator/anima").unwrap(),
            NativeExecutor::Strassen(rt.clone())
        );
        assert_eq!(
            both.select("cozy-creator/ltx-2.5").unwrap(),
            NativeExecutor::Strassen(rt.clone())
        );
        assert_eq!(
            both.select("cozy-creator/qwen3").unwrap(),
            NativeExecutor::Llm(llm.clone())
        );
        assert_eq!(
            both.select("cozy-creator/llm").unwrap(),
            NativeExecutor::Llm(llm.clone())
        );
        assert_eq!(
            both.select("acme/custom-dit").unwrap(),
            NativeExecutor::Strassen(rt.clone())
        );

        // 1b. Unified multi-call fallback -> routes diffusion/custom to `StrassenMultiCall`.
        let unified = NativeDiscovery {
            backend: Ok(ExecutorBackend::Strassen),
            strassen_only: Ok(()),
            runtime_bin: Ok(Some(ResolvedRuntime::multi_call(cozy.clone()))),
            llm_bin: Ok(Some(llm.clone())),
        };
        assert_eq!(
            unified.select("cozy-creator/flux-2").unwrap(),
            NativeExecutor::StrassenMultiCall(cozy.clone())
        );
        assert_eq!(
            unified.select_runtime_for_wasm("acme/plugin").unwrap(),
            ResolvedRuntime::multi_call(cozy)
        );

        // 2. Missing native binaries refuse loudly (never fall back to Python/uv).
        let missing = NativeDiscovery {
            backend: Ok(ExecutorBackend::Strassen),
            strassen_only: Ok(()),
            runtime_bin: Ok(None),
            llm_bin: Ok(None),
        };
        assert_eq!(
            missing.select("cozy-creator/flux-2").unwrap_err().code,
            "native_executor_missing"
        );
        assert_eq!(
            missing.select("cozy-creator/qwen3").unwrap_err().code,
            "native_executor_missing"
        );

        // 3. Invalid explicit override MUST refuse loudly.
        let bad_override = NativeDiscovery {
            backend: Ok(ExecutorBackend::Strassen),
            strassen_only: Ok(()),
            runtime_bin: Err(NativeRefusal {
                code: "native_executor_config_invalid",
                detail: "bad override".into(),
            }),
            llm_bin: Ok(None),
        };
        assert_eq!(
            bad_override.select("cozy-creator/flux-2").unwrap_err().code,
            "native_executor_config_invalid"
        );

        // 4. Retired COZY_EXECUTOR_BACKEND=python fails loudly.
        let retired_backend = NativeDiscovery {
            backend: parse_backend_env(Ok("python".into())),
            strassen_only: Ok(()),
            runtime_bin: Ok(Some(ResolvedRuntime::standalone(rt.clone()))),
            llm_bin: Ok(Some(llm.clone())),
        };
        assert_eq!(
            retired_backend.select("cozy-creator/flux-2").unwrap_err().code,
            "legacy_python_executor_retired"
        );

        // 5. Retired COZY_STRASSEN_ONLY=0 fails loudly.
        let retired_flag = NativeDiscovery {
            backend: Ok(ExecutorBackend::Strassen),
            strassen_only: parse_strassen_only_env(Ok("0".into())),
            runtime_bin: Ok(Some(ResolvedRuntime::standalone(rt))),
            llm_bin: Ok(Some(llm)),
        };
        assert_eq!(
            retired_flag.select("cozy-creator/flux-2").unwrap_err().code,
            "legacy_python_executor_retired"
        );

        // 6. Invalid COZY_STRASSEN_ONLY value refuses loudly.
        let bad_flag = NativeDiscovery {
            backend: Ok(ExecutorBackend::Strassen),
            strassen_only: parse_strassen_only_env(Ok("maybe".into())),
            runtime_bin: Ok(None),
            llm_bin: Ok(None),
        };
        assert_eq!(
            bad_flag.select("cozy/flux-2").unwrap_err().code,
            "native_executor_config_invalid"
        );
    }

    #[test]
    fn native_catalog_and_ipc_protocol_lifecycle_without_uv() {
        use crate::{catalog::Catalog, published::publish_native_generation};
        use executor_api::{
            Binding, Command, Frame, Hello, Invoke, Json, Load, LoadFacts, Metrics, Outcome,
            PrepareRequest, Release, SEALED_ENV_NAMES, Start, read_frame, write_frame,
        };
        use platform::ipc::{LocalListener, LocalStream};
        use serde_json::json;

        let dir = tempfile::tempdir().unwrap();

        // 1. Zero-uv native generation publish + Catalog::resolve (no `env/` dir created).
        let generations_root = dir.path().join("generations");
        fs::create_dir_all(&generations_root).unwrap();
        let fake_runtime = dir.path().join(RUNTIME_BIN_NAME);
        make_fake_exec(&fake_runtime);
        let identity = "0123456789abcdef0123456789abcdef";
        let interface = json!({
            "application": "flux_2.app:app",
            "entrypoints": [{
                "name": "generate",
                "models": []
            }]
        });
        let native = NativeExecutor::Strassen(fs::canonicalize(&fake_runtime).unwrap());
        publish_native_generation(
            &generations_root,
            identity,
            "cozy-creator/flux-2",
            "0.1.0",
            &interface,
            "sha256:native-test",
            &native,
        )
        .expect("publish native generation with zero uv");

        assert!(
            !generations_root.join(identity).join("env").exists(),
            "native generation must not create a Python venv directory"
        );
        let catalog = Catalog::new(&generations_root).unwrap();
        let held = catalog
            .resolve(identity)
            .expect("Catalog::resolve must accept native generation without python");
        assert!(held.record.is_native());
        assert_eq!(held.record.native_executor.as_ref(), Some(&native));
        assert!(held.record.python.as_os_str().is_empty());

        // Catalog::resolve must reject a native generation whose binary is missing or non-executable.
        let missing_identity = "fedcba9876543210fedcba9876543210";
        let missing_native = NativeExecutor::Strassen(dir.path().join("absent-cozy-runtime"));
        publish_native_generation(
            &generations_root,
            missing_identity,
            "cozy-creator/flux-2",
            "0.1.0",
            &interface,
            "sha256:native-missing",
            &missing_native,
        )
        .unwrap();
        assert!(catalog.resolve(missing_identity).is_err());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let non_exec = dir.path().join("non-exec-runtime");
            fs::write(&non_exec, b"plain text").unwrap();
            fs::set_permissions(&non_exec, fs::Permissions::from_mode(0o644)).unwrap();
            let non_exec_id = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
            publish_native_generation(
                &generations_root,
                non_exec_id,
                "cozy-creator/flux-2",
                "0.1.0",
                &interface,
                "sha256:native-nonexec",
                &NativeExecutor::Strassen(non_exec),
            )
            .unwrap();
            assert!(
                catalog.resolve(non_exec_id).is_err(),
                "Catalog::resolve must reject non-executable native binary"
            );
        }

        // 2. Deterministic in-process `platform::ipc` executor-api round-trip
        //    (Hello -> Start -> Load -> PrepareRequest -> Invoke -> warm Load reuse -> Release -> EOF).
        let sock_dir = dir.path().join("ipc");
        fs::create_dir_all(&sock_dir).unwrap();
        let sock_path = crate::device_executor::socket_path(&sock_dir, "executor").unwrap();
        let listener = LocalListener::bind(&sock_path).unwrap();

        let worker_sock = sock_path.clone();
        let worker = std::thread::spawn(move || {
            let mut stream = LocalStream::connect(&worker_sock).unwrap();
            let mut loaded = std::collections::BTreeSet::new();
            while let Some(raw) = read_frame(&mut stream).unwrap() {
                let cmd = Command::decode(&raw).unwrap();
                let reply = match cmd {
                    Command::Hello => {
                        let sealed: BTreeMap<String, String> = SEALED_ENV_NAMES
                            .iter()
                            .map(|&name| (name.to_owned(), String::new()))
                            .collect();
                        Some(Frame {
                            reply: "hello".into(),
                            ok: true,
                            hello: Hello {
                                pid: std::process::id(),
                                ppid: std::process::id(),
                                pgid: std::process::id(),
                                runtime_version: format!("cozy-runtime/{}", env!("CARGO_PKG_VERSION")),
                                tensorfs_version: tensorfs::VERSION.to_owned(),
                                sealed,
                                previews: 1,
                                releases: 1,
                                ..Default::default()
                            },
                            ..Default::default()
                        })
                    }
                    Command::Start(_) => Some(Frame {
                        reply: "start".into(),
                        ok: true,
                        quiescent: true,
                        ..Default::default()
                    }),
                    Command::Load(load) => {
                        let reused = !loaded.insert(load.construction);
                        Some(Frame {
                            reply: "load".into(),
                            ok: true,
                            reused,
                            quiescent: true,
                            facts: Some(LoadFacts::default()),
                            ..Default::default()
                        })
                    }
                    Command::PrepareRequest(prep) => Some(Frame {
                        reply: "prepare_request".into(),
                        ok: true,
                        request_id: prep.request_id,
                        ..Default::default()
                    }),
                    Command::Invoke(invoke) => Some(Frame {
                        reply: "invoke".into(),
                        ok: true,
                        request_id: invoke.request_id,
                        quiescent: true,
                        outcome: Some(Outcome {
                            terminal: "succeeded".into(),
                            origin: "runtime".into(),
                            code: String::new(),
                            message: String::new(),
                            traceback: String::new(),
                        }),
                        metrics: Some(Metrics::default()),
                        ..Default::default()
                    }),
                    Command::Release(release) => {
                        for c in release.constructions {
                            loaded.remove(&c);
                        }
                        None
                    }
                    _ => None,
                };
                if let Some(frame) = reply {
                    write_frame(&mut stream, &frame).unwrap();
                }
            }
        });

        let own = platform::process::Birth::own()
            .and_then(|birth| platform::process::Exact::open(&birth))
            .unwrap()
            .unwrap();
        let mut host = listener.accept_unless(&own).unwrap().expect("worker connected");

        let mut exchange = |cmd: &Command| -> Frame {
            write_frame(&mut host, cmd).unwrap();
            let raw = read_frame(&mut host).unwrap().expect("reply frame");
            serde_json::from_slice(&raw).unwrap()
        };

        let hello = exchange(&Command::Hello);
        assert!(hello.ok);
        assert!(hello.hello.runtime_version.starts_with("cozy-runtime/"));
        assert!(!api::release::on_runtime_minor(&hello.hello.runtime_version));

        let start = exchange(&Command::Start(Start {
            devices: String::new(),
            application: held.record.application.clone(),
            package_interface: PathBuf::new(),
            import_only: false,
            call_interfaces: vec![],
            constructions: vec![],
            memo: None,
            gpu_memory_limit: Some(6 * 1024 * 1024 * 1024),
            shared: false,
            display_limit: vec![],
            display_pace: None,
            dev: false,
            wasm_module: None,
            wasm_sha256: None,
        }));
        assert!(start.ok && start.quiescent);

        let load_cmd = Command::Load(Box::new(Load {
            construction: "c-1".into(),
            tensorfs: None,
            actor: String::new(),
            devices: String::new(),
            models: vec![Binding {
                model_class: "Flux2Transformer2DModel".into(),
                snapshot: "synthetic".into(),
                ..Default::default()
            }],
            attention_pin: String::new(),
        }));
        let load1 = exchange(&load_cmd);
        assert!(load1.ok && !load1.reused);

        let prep = exchange(&Command::PrepareRequest(PrepareRequest {
            request_id: "req-1".into(),
            construction: "c-1".into(),
            entrypoint: "generate".into(),
            payload: Json(json!({ "width": 512, "height": 512, "steps": 4 })),
            attention_kernel: String::new(),
            bits: 8,
            input_metadata: BTreeMap::new(),
        }));
        assert!(prep.ok && prep.request_id == "req-1");

        let invoke = exchange(&Command::Invoke(Box::new(Invoke {
            tensorfs: None,
            max_output_bytes: 16 << 20,
            request_id: "req-1".into(),
            construction: "c-1".into(),
            entrypoint: "generate".into(),
            spool: dir.path().to_path_buf(),
            deadline_s: None,
            attention_kernel: String::new(),
            attention_capture: String::new(),
            bits: 8,
            inputs: BTreeMap::new(),
            trees: BTreeMap::new(),
            sources: BTreeMap::new(),
            unbound: BTreeMap::new(),
            weights: BTreeMap::new(),
            destination: String::new(),
            actor: String::new(),
            operation: String::new(),
            family: String::new(),
            display_limit: vec![],
            scratch: None,
            store: None,
            target_devices: Vec::new(),
        })));
        assert!(invoke.ok && invoke.quiescent);

        let load2 = exchange(&load_cmd);
        assert!(load2.ok && load2.reused);

        write_frame(
            &mut host,
            &Command::Release(Release {
                constructions: vec!["c-1".into()],
            }),
        )
        .unwrap();
        let _ = host.shutdown(std::net::Shutdown::Both);
        drop(host);
        worker.join().unwrap();
    }

    fn align_chunk(offset: u64) -> u64 {
        let align = tensorfs::format::layout::ALIGN;
        (offset + align - 1) & !(align - 1)
    }

    /// Minimal structurally valid 1-double + 1-single `Flux2Transformer2DModel` `.cozytensors`
    /// header (29 tensors, CPU-only, zero GPU weights needed on disk).
    fn synthetic_flux2_cozytensors() -> Vec<u8> {
        use tensorfs::format::{
            Body, ClassRef, Component, Config, Dtype, Header, Location, Metadata, ObjectRef, Tensor,
        };

        let d: u64 = 256;
        let h: u64 = 128;
        let ff: u64 = d * 3;
        let in_ch: u64 = 128;
        let joint: u64 = 256;
        let t_dim: u64 = 256;

        let specs: Vec<(&str, Vec<u64>)> = vec![
            ("context_embedder.weight", vec![d, joint]),
            ("double_stream_modulation_img.linear.weight", vec![6 * d, d]),
            ("double_stream_modulation_txt.linear.weight", vec![6 * d, d]),
            ("single_stream_modulation.linear.weight", vec![3 * d, d]),
            ("time_guidance_embed.timestep_embedder.linear_1.weight", vec![d, t_dim]),
            ("time_guidance_embed.timestep_embedder.linear_2.weight", vec![d, d]),
            ("x_embedder.weight", vec![d, in_ch]),
            ("norm_out.linear.weight", vec![2 * d, d]),
            ("proj_out.weight", vec![in_ch, d]),
            // Double block 0
            ("transformer_blocks.0.attn.add_k_proj.weight", vec![d, d]),
            ("transformer_blocks.0.attn.add_q_proj.weight", vec![d, d]),
            ("transformer_blocks.0.attn.add_v_proj.weight", vec![d, d]),
            ("transformer_blocks.0.attn.norm_added_k.weight", vec![h]),
            ("transformer_blocks.0.attn.norm_added_q.weight", vec![h]),
            ("transformer_blocks.0.attn.norm_k.weight", vec![h]),
            ("transformer_blocks.0.attn.norm_q.weight", vec![h]),
            ("transformer_blocks.0.attn.to_add_out.weight", vec![d, d]),
            ("transformer_blocks.0.attn.to_k.weight", vec![d, d]),
            ("transformer_blocks.0.attn.to_out.0.weight", vec![d, d]),
            ("transformer_blocks.0.attn.to_q.weight", vec![d, d]),
            ("transformer_blocks.0.attn.to_v.weight", vec![d, d]),
            ("transformer_blocks.0.ff.linear_in.weight", vec![2 * ff, d]),
            ("transformer_blocks.0.ff.linear_out.weight", vec![d, ff]),
            ("transformer_blocks.0.ff_context.linear_in.weight", vec![2 * ff, d]),
            ("transformer_blocks.0.ff_context.linear_out.weight", vec![d, ff]),
            // Single block 0
            ("single_transformer_blocks.0.attn.norm_k.weight", vec![h]),
            ("single_transformer_blocks.0.attn.norm_q.weight", vec![h]),
            ("single_transformer_blocks.0.attn.to_out.weight", vec![d, d + ff]),
            ("single_transformer_blocks.0.attn.to_qkv_mlp_proj.weight", vec![3 * d + 2 * ff, d]),
        ];

        let mut cursor = 0u64;
        let mut tensors = Vec::with_capacity(specs.len());
        for (key, shape) in specs {
            cursor = align_chunk(cursor);
            let dtype = Dtype::BF16;
            let len = dtype.byte_len(&shape).unwrap();
            tensors.push(Tensor {
                key: key.to_owned(),
                dtype,
                shape,
                body: Body::Data(Location {
                    chunk: 0,
                    offset: cursor,
                    length: len,
                }),
            });
            cursor += len;
        }
        cursor = align_chunk(cursor);
        let chunk = ObjectRef {
            sha256: "0".repeat(64),
            length: cursor,
        };
        let comp = Component {
            name: "transformer".into(),
            class: ClassRef::new("diffusers", "0.36.0", "Flux2Transformer2DModel"),
            config: Config::new(),
            tensors,
            assets: BTreeMap::new(),
            config_file: None,
        };
        let header = Header::new(vec![chunk], None, vec![comp], Metadata::new()).unwrap();
        header.to_cbor().unwrap()
    }

    /// Locate a pre-built `cozy-runtime` binary from `COZY_NATIVE_RUNTIME_BIN` or the sibling
    /// Cargo target profile directory (never shells out to `cargo build` inside a unit test).
    fn find_prebuilt_cozy_runtime() -> PathBuf {
        if let Ok(explicit) = env::var(ENV_RUNTIME_BIN) {
            let trimmed = explicit.trim();
            if !trimmed.is_empty() && is_executable_file(Path::new(trimmed)) {
                return fs::canonicalize(trimmed).expect("canonicalize COZY_NATIVE_RUNTIME_BIN");
            }
        }
        let current = env::current_exe().expect("current_exe");
        if let Some(profile_dir) = current.parent().and_then(Path::parent) {
            let candidate = profile_dir.join(RUNTIME_BIN_NAME);
            if is_executable_file(&candidate) {
                return fs::canonicalize(&candidate).expect("canonicalize sibling cozy-runtime");
            }
        }
        panic!(
            "pre-built `{RUNTIME_BIN_NAME}` binary not found; build it first (`cargo build -p cozy-runtime --bin cozy-runtime`) \
             or set `{ENV_RUNTIME_BIN}` before running this `--ignored` integration test"
        );
    }

    /// End-to-end test spawning the REAL `cozy-runtime` binary via `DeviceExecutor::spawn_owned`.
    /// Run explicitly after building `cozy-runtime`:
    /// `cargo build --locked -p cozy-runtime --bin cozy-runtime && cargo test --locked -p engine -- --ignored real_cozy_runtime`
    #[test]
    #[ignore = "requires pre-built cozy-runtime binary; run with --ignored after `cargo build -p cozy-runtime --bin cozy-runtime`"]
    fn real_cozy_runtime_zero_uv_ipc_lifecycle_and_native_catalog() {
        use crate::{
            catalog::Catalog,
            child_launcher::ChildLauncher,
            device_executor::{
                Baseline, Binding, Command, DeviceExecutor, ExecutorConfig, Invoke, Load,
                PrepareRequest, Start,
            },
            launch_identity::Seal,
            published::publish_native_generation,
        };
        use executor_api::{Json, Release};
        use serde_json::json;

        let runtime_bin = find_prebuilt_cozy_runtime();
        let dir = tempfile::tempdir().unwrap();

        let generations_root = dir.path().join("generations");
        fs::create_dir_all(&generations_root).unwrap();
        let identity = "0123456789abcdef0123456789abcdef";
        let interface = json!({
            "application": "flux_2.app:app",
            "entrypoints": [{
                "name": "generate",
                "models": []
            }]
        });
        let native = NativeExecutor::Strassen(runtime_bin);
        publish_native_generation(
            &generations_root,
            identity,
            "cozy-creator/flux-2",
            "0.1.0",
            &interface,
            "sha256:native-test",
            &native,
        )
        .expect("publish native generation with zero uv");

        let catalog = Catalog::new(&generations_root).unwrap();
        let held = catalog
            .resolve(identity)
            .expect("Catalog::resolve must accept native generation without python");

        let seal_root = dir.path().join("seal");
        let exec_root = dir.path().join("exec");
        let socket = crate::device_executor::socket_path(&exec_root, "executor").unwrap();
        let spool = dir.path().join("spool");
        fs::create_dir_all(&spool).unwrap();

        let header_path = dir.path().join("flux2.cozytensors");
        fs::write(&header_path, synthetic_flux2_cozytensors()).unwrap();

        let seal = Seal::prepare(&seal_root, "testinc01", identity, "").unwrap();
        let config = ExecutorConfig {
            native,
            root: exec_root,
            socket,
            environment: BTreeMap::new(),
            seal,
            generation_hold: Some(held.retention()),
            cgroup_namespace: None,
            ephemeral_logs: false,
        };
        let launcher = ChildLauncher::new().unwrap();
        let mut saw_birth = false;
        let mut executor = DeviceExecutor::spawn_owned(config, &launcher, |birth, _| {
            assert!(birth.pid > 0);
            saw_birth = true;
            Ok(())
        })
        .expect("spawn real cozy-runtime and complete Hello + SEALED_ENV_NAMES verification");
        assert!(saw_birth);
        assert!(executor.hello.runtime_version.starts_with("cozy-runtime/"));
        assert_eq!(executor.hello.releases, 1);
        assert_eq!(executor.hello.previews, 1);

        // Start
        let start = executor
            .command(
                &Command::Start(Start {
                    devices: String::new(),
                    application: held.record.application.clone(),
                    package_interface: PathBuf::new(),
                    import_only: false,
                    call_interfaces: vec![],
                    constructions: vec![],
                    memo: None,
                    gpu_memory_limit: Some(6 * 1024 * 1024 * 1024),
                    shared: false,
                    display_limit: vec![],
                    display_pace: None,
                    dev: false,
                    wasm_module: None,
                    wasm_sha256: None,
                }),
                &mut Baseline,
            )
            .expect("Start command");
        assert!(start.ok && start.quiescent);

        // Load
        let load_cmd = Command::Load(Box::new(Load {
            construction: "c-native-1".into(),
            tensorfs: None,
            actor: String::new(),
            devices: String::new(),
            models: vec![Binding {
                model_class: "Flux2Transformer2DModel".into(),
                snapshot: header_path.to_string_lossy().into_owned(),
                ..Default::default()
            }],
            attention_pin: String::new(),
        }));
        let load = executor.command(&load_cmd, &mut Baseline).expect("Load command");
        assert!(load.ok && !load.reused && load.quiescent && load.facts.is_some());

        // PrepareRequest
        let prep = executor
            .command(
                &Command::PrepareRequest(PrepareRequest {
                    request_id: "req-native-1".into(),
                    construction: "c-native-1".into(),
                    entrypoint: "generate".into(),
                    payload: Json(json!({ "width": 512, "height": 512, "steps": 4 })),
                    attention_kernel: String::new(),
                    bits: 8,
                    input_metadata: BTreeMap::new(),
                }),
                &mut Baseline,
            )
            .expect("PrepareRequest command");
        assert!(prep.ok && prep.request_id == "req-native-1");

        // Invoke
        let invoke = executor
            .command(
                &Command::Invoke(Box::new(Invoke {
                    tensorfs: None,
                    max_output_bytes: 16 << 20,
                    request_id: "req-native-1".into(),
                    construction: "c-native-1".into(),
                    entrypoint: "generate".into(),
                    spool,
                    deadline_s: None,
                    attention_kernel: String::new(),
                    attention_capture: String::new(),
                    bits: 8,
                    inputs: BTreeMap::new(),
                    trees: BTreeMap::new(),
                    sources: BTreeMap::new(),
                    unbound: BTreeMap::new(),
                    weights: BTreeMap::new(),
                    destination: String::new(),
                    actor: String::new(),
                    operation: String::new(),
                    family: String::new(),
                    display_limit: vec![],
                    scratch: None,
                    store: None,
                    target_devices: Vec::new(),
                })),
                &mut Baseline,
            )
            .expect("Invoke command");
        assert!(invoke.ok && invoke.quiescent && invoke.request_id == "req-native-1");
        let outcome = invoke.outcome.expect("Invoke must return typed Outcome");
        assert_eq!(outcome.terminal, "refused");
        assert_eq!(outcome.code, "cuda_kernels_unavailable");
        assert!(invoke.metrics.is_some());

        // Persistent warm reuse across Load calls
        let warm_load = executor
            .command(&load_cmd, &mut Baseline)
            .expect("warm Load command");
        assert!(warm_load.ok && warm_load.reused);

        // Release + clean Shutdown
        assert!(executor.line().send(&Command::Release(Release {
            constructions: vec!["c-native-1".into()],
        })));
        let _ended = executor.terminate().expect("clean native executor shutdown");
    }

    #[test]
    fn promote_native_parent_entrypoint_models_binds_gpu_child_slots_for_moss_and_minimax_h3() {
        use crate::published::{promote_native_parent_entrypoint_models, publish_native_generation};

        // 1. Real `_/moss-image/generate@0.14.0` shape: CPU parent calling `text_to_image` + `edit` + `depth`.
        let moss_interface = serde_json::json!({
            "format": "cozy.package.interface/1",
            "application": "moss_image:app",
            "entrypoints": [
                {
                    "name": "generate",
                    "accelerator": false,
                    "models": [],
                    "calls": [
                        {
                            "package": "_/moss-image",
                            "function": "edit",
                            "models": [{ "path": "edit.models.model", "class": "MossEdit", "default": "chinoll/moss-image-edit@0.1.0" }]
                        },
                        {
                            "package": "_/moss-image",
                            "function": "text_to_image",
                            "models": [
                                { "path": "text_to_image.models.model", "class": "MossImage", "default": "openmoss-team/moss-image@0.1.0" },
                                { "path": "text_to_image.models.text_encoder", "class": "MossTE", "default": "pottokao/moss-image-text-encoder-heretic@0.1.0" }
                            ]
                        }
                    ]
                },
                {
                    "name": "text_to_image",
                    "internal": true,
                    "models": [
                        {
                            "path": "text_to_image.models.model",
                            "class": "MossImage",
                            "default": "openmoss-team/moss-image@0.1.0",
                            "components": ["transformer", "vae"],
                            "encoded_leaves": "accept"
                        },
                        {
                            "path": "text_to_image.models.text_encoder",
                            "class": "MossTE",
                            "default": "pottokao/moss-image-text-encoder-heretic@0.1.0",
                            "components": ["text_encoder"]
                        }
                    ]
                },
                {
                    "name": "edit",
                    "internal": true,
                    "models": [
                        {
                            "path": "edit.models.model",
                            "class": "MossEdit",
                            "default": "chinoll/moss-image-edit@0.1.0",
                            "components": ["transformer", "vae"]
                        }
                    ]
                }
            ]
        });
        let promoted_moss = promote_native_parent_entrypoint_models("_/moss-image", &moss_interface);
        let gen = api::interface::entrypoint(&promoted_moss, "generate").unwrap();
        assert!(!api::interface::cpu(gen), "promoted native parent must run on GPU");
        let gen_models = api::interface::models(gen);
        assert_eq!(gen_models.len(), 3);
        // Primary `text_to_image` slots come first and stay eager (not on_demand).
        assert_eq!(gen_models[0]["path"], "generate.models.model");
        assert_eq!(gen_models[0]["source_path"], "text_to_image.models.model");
        assert_eq!(gen_models[0]["default"], "openmoss-team/moss-image@0.1.0");
        assert_ne!(gen_models[0]["on_demand"], true);
        assert_eq!(gen_models[1]["path"], "generate.models.text_encoder");
        assert_ne!(gen_models[1]["on_demand"], true);
        // Secondary `edit` slot is disambiguated and marked `on_demand: true` so plain T2I doesn't download it.
        assert_eq!(gen_models[2]["path"], "generate.models.edit_model");
        assert_eq!(gen_models[2]["default"], "chinoll/moss-image-edit@0.1.0");
        assert_eq!(gen_models[2]["on_demand"], true);

        // 2. Real `_/minimax-h3/upscale@0.17.0` + `generate` shape: CPU parents calling
        //    `regenerate_shot` (same package) + `_/seedvr2/upscale` (external package ignored!).
        let h3_interface = serde_json::json!({
            "format": "cozy.package.interface/1",
            "application": "h3:app",
            "entrypoints": [
                {
                    "name": "upscale",
                    "accelerator": false,
                    "models": [],
                    "calls": [
                        {
                            "package": "_/seedvr2",
                            "function": "upscale",
                            "models": [{ "path": "upscale.models.model", "class": "SeedVR2", "default": "numz/seedvr2@0.1.0" }]
                        },
                        {
                            "package": "_/minimax-h3",
                            "function": "regenerate_shot",
                            "models": []
                        }
                    ]
                },
                {
                    "name": "generate",
                    "accelerator": false,
                    "models": [],
                    "calls": [
                        { "package": "_/minimax-h3", "function": "ref2va_segment", "models": [] },
                        { "package": "_/minimax-h3", "function": "fl2va_segment", "models": [] },
                        { "package": "_/minimax-h3", "function": "regenerate_shot", "models": [] }
                    ]
                },
                {
                    "name": "fl2va_segment",
                    "internal": true,
                    "models": [
                        { "path": "fl2va_segment.models.base_model", "class": "H3TurboBase", "default": "minimaxai/minimax-h3@0.1.0", "components": ["transformer", "text_encoder", "vae", "audio_vae"] }
                    ]
                },
                {
                    "name": "ref2va_segment",
                    "internal": true,
                    "models": [
                        { "path": "ref2va_segment.models.base_model", "class": "H3TurboBase", "default": "minimaxai/minimax-h3@0.1.0", "components": ["transformer_ref", "text_encoder", "vae", "audio_vae"] }
                    ]
                },
                {
                    "name": "regenerate_shot",
                    "internal": true,
                    "models": [
                        { "path": "regenerate_shot.models.base_model", "class": "H3TurboBase", "default": "minimaxai/minimax-h3@0.1.0", "components": ["transformer", "text_encoder", "vae", "audio_vae"] },
                        { "path": "regenerate_shot.models.regenerate_lora", "class": "H3RegenerateLoRA", "default": "efficient-large-model/open-h3-regenerate-2k@0.1.0", "components": ["fl2va_regenerate"] },
                        { "path": "regenerate_shot.models.latent_upscaler", "class": "H3LatentUpscaler", "default": "lbh-123-ai/h3-latent-upscaler@0.1.0", "components": ["upscaler"] }
                    ]
                }
            ]
        });

        // Verify `publish_native_generation` applies promotion automatically for Strassen.
        let dir = tempfile::tempdir().unwrap();
        let fake_bin = dir.path().join("cozy-runtime");
        make_fake_exec(&fake_bin);
        let gen_id = "0123456789abcdef0123456789abcdef";
        publish_native_generation(
            dir.path(),
            gen_id,
            "_/minimax-h3",
            "0.17.0",
            &h3_interface,
            "sha256:test",
            &NativeExecutor::Strassen(fake_bin),
        )
        .unwrap();
        let catalog = crate::catalog::Catalog::new(dir.path()).unwrap();
        let held = catalog.resolve(gen_id).unwrap();
        let up = api::interface::entrypoint(&held.record.interface, "upscale").unwrap();
        assert!(!api::interface::cpu(up));
        let up_models = api::interface::models(up);
        assert_eq!(up_models.len(), 3, "upscale must promote all 3 regenerate_shot slots and ignore cross-package seedvr2");
        assert_eq!(up_models[0]["path"], "upscale.models.base_model");
        assert_eq!(up_models[1]["path"], "upscale.models.regenerate_lora");
        assert_eq!(up_models[2]["path"], "upscale.models.latent_upscaler");
        assert!(up_models.iter().all(|m| m["on_demand"] != true));

        let gen_h3 = api::interface::entrypoint(&held.record.interface, "generate").unwrap();
        assert!(!api::interface::cpu(gen_h3));
        let gen_h3_models = api::interface::models(gen_h3);
        assert_eq!(gen_h3_models.len(), 3, "base_model deduplicated; regenerate_lora & latent_upscaler added on_demand");
        assert_eq!(gen_h3_models[0]["path"], "generate.models.base_model");
        assert_ne!(gen_h3_models[0]["on_demand"], true);
        assert_eq!(gen_h3_models[1]["path"], "generate.models.regenerate_lora");
        assert_eq!(gen_h3_models[1]["on_demand"], true);
        assert_eq!(gen_h3_models[2]["path"], "generate.models.latent_upscaler");
        assert_eq!(gen_h3_models[2]["on_demand"], true);
    }

    #[test]
    fn promote_native_parent_merges_gpu_children_when_parent_declares_optional_slots_and_cycles() {
        use crate::published::promote_native_parent_entrypoint_models;

        // 1. Real embedded `_/moss-image` builtin: `generate` and `image` are `accelerator: false`
        //    and already declare 6 `weights: true` slots (`edit_lora`, `pose`, `depth`, `canny`,
        //    `lineart`, `sketch`) while `model` + `text_encoder` live in `text_to_image`.
        let moss_builtin = api::builtins::find_by_application("moss_image:app")
            .expect("moss-image builtin present");
        let promoted_moss =
            promote_native_parent_entrypoint_models("_/moss-image", &moss_builtin.interface_value());

        for parent_ep in ["generate", "image"] {
            let ep = api::interface::entrypoint(&promoted_moss, parent_ep).unwrap();
            assert!(
                !api::interface::cpu(ep),
                "moss-image/{parent_ep} must be scheduled on GPU after promotion"
            );
            let models = api::interface::models(ep);
            // All 6 parent `weights: true` slots + 3 `on_demand` face_identity companion slots
            // preserved verbatim + 2 promoted constructed slots (`model`, `text_encoder`).
            assert_eq!(models.len(), 11, "moss-image/{parent_ep} models: {models:?}");
            for slot in ["face_detector", "face_embedder", "face_swapper"] {
                let found = models
                    .iter()
                    .find(|m| m["path"] == format!("{parent_ep}.models.{slot}"))
                    .unwrap_or_else(|| panic!("face_identity slot {slot} missing on {parent_ep}"));
                assert_eq!(found["on_demand"], true, "face slot {slot} must be on_demand");
            }
            for slot in ["edit_lora", "pose", "depth", "canny", "lineart", "sketch"] {
                let found = models
                    .iter()
                    .find(|m| m["path"] == format!("{parent_ep}.models.{slot}"))
                    .unwrap_or_else(|| panic!("parent slot {slot} missing on {parent_ep}"));
                assert_eq!(found["weights"], true, "parent slot {slot} must stay weights: true");
            }
            let main_model = models
                .iter()
                .find(|m| m["path"] == format!("{parent_ep}.models.model"))
                .expect("promoted primary model slot present");
            assert!(crate::gpu_service::constructed(main_model));
            assert_ne!(main_model["on_demand"], true);
            assert_eq!(main_model["source_path"], "text_to_image.models.model");

            let te = models
                .iter()
                .find(|m| m["path"] == format!("{parent_ep}.models.text_encoder"))
                .expect("promoted text_encoder slot present");
            assert!(crate::gpu_service::constructed(te));
            assert_ne!(te["on_demand"], true);
            assert_eq!(te["source_path"], "text_to_image.models.text_encoder");
        }
        // `quantize` stays CPU and untouched; `image_to_image` keeps its own 2 GPU slots untouched.
        assert!(api::interface::cpu(
            api::interface::entrypoint(&promoted_moss, "quantize").unwrap()
        ));
        assert_eq!(
            api::interface::models(
                api::interface::entrypoint(&promoted_moss, "image_to_image").unwrap()
            )
            .len(),
            2
        );

        // 2. Real embedded `_/minimax-h3` builtin: `edit` is `accelerator: false` with 5 parent
        //    LoRA `weights: true` slots and `calls: [fl2va_segment(needs="false"), ref2va_segment(needs="true")]`.
        let h3_builtin =
            api::builtins::find_by_application("h3:app").expect("minimax-h3 builtin present");
        let promoted_h3 =
            promote_native_parent_entrypoint_models("_/minimax-h3", &h3_builtin.interface_value());
        let h3_edit = api::interface::entrypoint(&promoted_h3, "edit").unwrap();
        assert!(!api::interface::cpu(h3_edit), "minimax-h3/edit must be promoted to GPU");
        let edit_models = api::interface::models(h3_edit);
        for parent_slot in [
            "character_swap",
            "head_swap",
            "style_transfer",
            "vfx_edit",
            "motion_transfer",
        ] {
            assert!(
                edit_models
                    .iter()
                    .any(|m| m["path"] == format!("edit.models.{parent_slot}") && m["weights"] == true),
                "minimax-h3/edit must preserve parent slot {parent_slot}"
            );
        }
        // `ref2va_segment` (needs="true") must be promoted ahead of `fl2va_segment` (needs="false").
        let edit_base = edit_models
            .iter()
            .find(|m| m["path"] == "edit.models.base_model")
            .expect("edit must promote base_model");
        assert_eq!(edit_base["source_path"], "ref2va_segment.models.base_model");
        assert_ne!(edit_base["on_demand"], true);
        assert!(api::interface::cpu(
            api::interface::entrypoint(&promoted_h3, "quantize").unwrap()
        ));

        // 3. Transitive cycle protection + parent slot name collision (no clobber!).
        let cyclic = serde_json::json!({
            "format": "cozy.package.interface/1",
            "application": "cyclic:app",
            "entrypoints": [
                {
                    "name": "parent",
                    "accelerator": false,
                    "models": [
                        { "path": "parent.models.model", "class": "Model", "default": "org/parent-lora@0.1.0", "weights": true }
                    ],
                    "calls": [
                        { "package": "cyclic", "function": "mid_cpu" }
                    ]
                },
                {
                    "name": "mid_cpu",
                    "accelerator": false,
                    "internal": true,
                    "models": [],
                    "calls": [
                        { "package": "cyclic", "function": "parent" },
                        { "package": "cyclic", "function": "leaf_gpu" }
                    ]
                },
                {
                    "name": "leaf_gpu",
                    "internal": true,
                    "models": [
                        { "path": "leaf_gpu.models.model", "class": "LeafDit", "default": "org/leaf-dit@0.1.0" },
                        { "path": "leaf_gpu.models.text_encoder", "class": "LeafTe", "default": "org/leaf-te@0.1.0" }
                    ]
                }
            ]
        });
        let promoted_cyclic = promote_native_parent_entrypoint_models("_/cyclic", &cyclic);
        let parent = api::interface::entrypoint(&promoted_cyclic, "parent").unwrap();
        assert!(!api::interface::cpu(parent));
        let p_models = api::interface::models(parent);
        assert_eq!(p_models.len(), 3);
        // Existing parent `model` slot MUST remain intact (not clobbered).
        assert_eq!(p_models[0]["path"], "parent.models.model");
        assert_eq!(p_models[0]["default"], "org/parent-lora@0.1.0");
        assert_eq!(p_models[0]["weights"], true);
        // Child `model` slot disambiguated to `leaf_gpu_model`, `text_encoder` promoted directly.
        assert_eq!(p_models[1]["path"], "parent.models.leaf_gpu_model");
        assert_eq!(p_models[1]["default"], "org/leaf-dit@0.1.0");
        assert_eq!(p_models[2]["path"], "parent.models.text_encoder");
    }

    #[test]
    fn native_strassen_caps_multi_gpu_group_degree_to_one_on_multi_gpu_host() {
        use crate::published::publish_native_generation;

        let dir = tempfile::tempdir().unwrap();
        let store = std::sync::Arc::new(tensorfs::store::Store::open(dir.path().join("store")).unwrap());
        let gpu_cfg: crate::gpu_service::GpuConfig =
            serde_json::from_value(serde_json::json!({ "devices": "0,1" })).unwrap();
        let pool = crate::gpu_service::Pool::new(&dir.path().join("pool"), gpu_cfg, store)
            .expect("2-GPU pool init");

        let fake_runtime = dir.path().join("cozy-runtime");
        let fake_llm = dir.path().join("cozy-llama");
        make_fake_exec(&fake_runtime);
        make_fake_exec(&fake_llm);

        // Publish real `_/minimax-h3` under `NativeExecutor::Strassen`.
        // Static JSON `sequence_parallel.degrees` claims are removed and ignored; Engine keeps
        // constructed models single-GPU (`degree = 1`, `widths = [1]`) until `Hello::parallel_capabilities`
        // advertises real multi-rank execution.
        let h3_builtin =
            api::builtins::find_by_application("h3:app").expect("minimax-h3 builtin present");
        let gens_dir = dir.path().join("gens");
        let h3_gen_id = "11111111111111111111111111111111";
        publish_native_generation(
            &gens_dir,
            h3_gen_id,
            "_/minimax-h3",
            "0.17.0",
            &h3_builtin.interface_value(),
            "sha256:h3",
            &NativeExecutor::Strassen(fake_runtime.clone()),
        )
        .unwrap();
        let catalog = crate::catalog::Catalog::new(&gens_dir).unwrap();
        let h3_held = catalog.resolve(h3_gen_id).unwrap();
        let upscale_entry =
            api::interface::entrypoint(&h3_held.record.interface, "upscale").unwrap();

        // On a 2-GPU host, constructed models schedule strictly single-GPU (`[1]`):
        assert_eq!(h3_held.record.groups(2), vec![1]);
        assert_eq!(pool.degree_for(upscale_entry, Some(&h3_held.record), 0), 1);
        assert_eq!(pool.degree_for(upscale_entry, Some(&h3_held.record), 2), 1);
        assert_eq!(pool.widths(upscale_entry, &h3_held.record, 0), vec![1]);

        // Also verify `_/ltx-2.5/generate` schedules strictly single-GPU (`[1]`).
        let ltx_builtin =
            api::builtins::find_by_application("ltx_2_5:app").expect("ltx-2.5 builtin present");
        let ltx_gen_id = "22222222222222222222222222222222";
        publish_native_generation(
            &gens_dir,
            ltx_gen_id,
            "_/ltx-2.5",
            "0.1.0",
            &ltx_builtin.interface_value(),
            "sha256:ltx",
            &NativeExecutor::Strassen(fake_runtime),
        )
        .unwrap();
        let ltx_held = catalog.resolve(ltx_gen_id).unwrap();
        let ltx_gen_entry =
            api::interface::entrypoint(&ltx_held.record.interface, "generate").unwrap();
        assert_eq!(ltx_held.record.groups(2), vec![1]);
        assert_eq!(pool.degree_for(ltx_gen_entry, Some(&ltx_held.record), 0), 1);
        assert_eq!(pool.widths(ltx_gen_entry, &ltx_held.record, 0), vec![1]);

        // Even non-Strassen records stay single-GPU without runtime-advertised capabilities,
        // while `NativeExecutor::Llm` preserves `supports_multi_gpu_group() == true`.
        let mut multi_gpu_record = h3_held.record.clone();
        multi_gpu_record.native_executor = None;
        assert_eq!(pool.degree_for(upscale_entry, Some(&multi_gpu_record), 0), 1);
        assert_eq!(pool.widths(upscale_entry, &multi_gpu_record, 0), vec![1]);
        multi_gpu_record.native_executor = Some(NativeExecutor::Llm(fake_llm));
        assert!(multi_gpu_record.supports_multi_gpu_group());
        assert_eq!(pool.degree_for(upscale_entry, Some(&multi_gpu_record), 0), 1);
    }
}

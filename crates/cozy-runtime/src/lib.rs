//! Persistent zero-Python Rust `executor-api` GPU worker (`crates/cozy-runtime`,
//! package & binary `cozy-runtime`).
//!
//! Architecture boundary (Owner decision 2026-12-07):
//! - `crates/strassen` is the pure-Rust `libtorch`-replacement library (tensors, ops, per-SM
//!   sidecar CUDA kernels, `cuGraph`, NCCL Ulysses, `varena`).
//! - `crates/models/*` (`flux-2`, `flux-3-klein`, `minimax-h3`, `ltx-2-5`, `qwen-image-2`,
//!   `krea-2`, `moss-image`, `relayvsr`, `sdxl`, `birefnet`) depend only on
//!   `strassen`.
//! - `crates/cozy-runtime` is the thin persistent `executor-api` worker process that wires
//!   `executor-api`, `strassen`, and all Tier-1 + Tier-2 model crates together for Engine serving.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod cli;
pub mod child_dispatch;
mod describe;
pub mod gpu_residency;
pub mod host_binding;
pub mod lora_slots;
pub(crate) mod model_need;
pub mod plugin_host;
pub mod quantize;
pub mod server;
pub mod stage_memo;
pub mod ulysses_runtime;
pub mod warm_cache;
pub mod worker_state;

pub use child_dispatch::{
    DEFAULT_IPC_MAX_IN_FLIGHT_CHILDREN, GpuReleaseResponse, IpcChildDispatcher,
    IpcGpuReleasePermit, SERVING_ENVELOPE_MARKER, parse_gpu_reacquire_answer,
    parse_gpu_release_answer,
};
pub use cli::{
    MULTI_CALL_SUBCOMMAND, WASM_GPU_WORKER_SUBCOMMAND, run_from_args,
    run_wasm_gpu_worker_from_args,
};
pub use plugin_host::{PluginHost, PluginHostError, PluginRegistry};

/// Idempotently register all built-in native LLM [`strassen_model::LlmArchSpec`]s (`qwen-lm`, `gemma-lm`)
/// and checkpoint prompt asset loaders (`minimax-h3`) into `strassen-model`'s process-wide
/// [`strassen_model::LlmArchRegistry`] (`cr-470`).
pub fn ensure_builtin_llm_architectures_registered() {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        qwen_lm::register_global_architectures();
        gemma_lm::register_global_architectures();
        minimax_h3::register_global_llm_prompt_loaders();
    });
}

/// Publish the runtime's verified `#[entrypoint]` `OperationDescriptor::schema_hash` values into
/// [`api::builtins`] so built-in package manifests and `Engine::calls` validate typed child calls
/// (`Request::spawn`) against the single generated schema hash (`GEMINI-NEXT-11` §4 #6).
pub fn builtin_schema_hashes() -> Vec<(String, String, String)> {
    describe::schema_hashes(&plugin_host::PluginRegistry::default_builtin())
}

/// Why the built-in `package` refuses a request, asked as its worker asks it, without weights and without the request's files. What
/// only the worker knows, the model's variant and its blocks, is left out: it chooses defaults, and no package refuses by it. One that
/// panics says nothing: its worker says it.
pub fn refuses(package: &str, function: &str, attention_kernel: &str, request: &serde_json::Value) -> Option<String> {
    static HOST: std::sync::OnceLock<plugin_host::PluginHost> = std::sync::OnceLock::new();
    let interface = api::builtins::find(package)?.interface_value();
    let ask = || {
        let host = HOST.get_or_init(plugin_host::PluginHost::default_builtin);
        if function == api::interface::RECIPES || !host.registry().contains(package) {
            return None;
        }
        let mut request = request.clone();
        server::ExecutorSession::apply_attention_kernel_pin(&mut request, attention_kernel);
        let output_schema = server::ExecutorSession::resolve_output_schema_for(Some(&interface), function);
        let meta = host_binding::PrepareMeta {
            application: api::interface::application(&interface).unwrap_or_default(),
            variant_name: "",
            block_count: 0,
            residency_mode: None,
            output_schema: Some(&output_schema),
            encode_only: false,
        };
        host.prepare_request(package, function, &request, &meta).err()
    };
    unless_it_panics(ask)
}

thread_local!(static ASKING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });

/// What `ask` says; nothing if it panics, on this thread or on one it waits for. A panic names its place.
fn unless_it_panics(ask: impl FnOnce() -> Option<String>) -> Option<String> {
    static HOOK: std::sync::Once = std::sync::Once::new();
    HOOK.call_once(|| {
        let others = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |panic| match ASKING.get() {
            true => tracing::warn!("a package panicked as it was asked about a request, at {}", panic.location().map(ToString::to_string).unwrap_or_default()),
            false => others(panic),
        }));
    });
    ASKING.set(true);
    let said = std::panic::catch_unwind(std::panic::AssertUnwindSafe(ask));
    ASKING.set(false);
    said.ok().flatten()
}

#[cfg(test)]
mod asked_first {
    use serde_json::{Value, json};

    use super::{host_binding::PrepareMeta, plugin_host::PluginHost, refuses, server::ExecutorSession, unless_it_panics};

    #[test]
    fn ltx_says_before_a_download_what_its_worker_says() {
        let of = |seconds: f64, resolution: &str| refuses("ltx-2.5", "generate", "", &json!({"prompt": "Rain on a tin roof.", "duration_s": seconds, "resolution": resolution}));
        let why = of(20.0, "1080p").expect("20 s at 1080p aren't offered");
        assert_eq!(why, "invalid model input: LTX 2.5 makes videos of up to 12 seconds at 1080p, and of up to 20 at 720p and 540p");
        assert_eq!([of(12.0, "1080p"), of(20.0, "720p")], [None, None]);
        assert_eq!(refuses("acme/widget", "generate", "", &json!({})), None, "nobody asks a package that isn't built in");
    }

    /// The worker also knows the model's variant and blocks. Whatever they are, a package refuses the same requests in the same words.
    #[test]
    fn every_built_in_refuses_the_same_with_and_without_what_only_its_worker_knows() {
        let host = PluginHost::default_builtin();
        let requests = [
            json!({}), json!({"prompt": "A heron by a pond."}), json!({"prompt": "A heron by a pond.", "steps": 500}), json!({"prompt": "A heron by a pond.", "guidance": 99.0}),
            json!({"prompt": "A heron by a pond.", "duration_s": 500.0}), json!({"prompt": "A heron by a pond.", "resolution": "9p"}), json!({"nonsense": 1}),
        ];
        let mut asked = 0;
        for builtin in api::builtins::all() {
            let interface = builtin.interface_value();
            for function in builtin.spec.entrypoints.iter().map(|function| function.name).filter(|name| *name != api::interface::RECIPES) {
                if !host.registry().contains(builtin.package) {
                    continue;
                }
                let output = ExecutorSession::resolve_output_schema_for(Some(&interface), function);
                for request in &requests {
                    let early = refuses(builtin.package, function, "", request);
                    for (variant_name, block_count) in [(builtin.package, 0), ("distilled", 48), ("base", 36), ("ref2va-turbo", 50)] {
                        let application = api::interface::application(&interface).unwrap_or_default();
                        let meta = PrepareMeta { application, variant_name, block_count, residency_mode: Some(Value::from("resident")), output_schema: Some(&output), encode_only: false };
                        let late = host.prepare_request(builtin.package, function, request, &meta).err();
                        assert_eq!(early, late, "{}/{function} as {variant_name}: {request}", builtin.package);
                    }
                    asked += 1;
                }
            }
        }
        assert!(asked > 100, "{asked}");
    }

    #[test]
    fn a_package_that_panics_says_nothing_and_can_be_asked_again() {
        assert_eq!(unless_it_panics(|| panic!("on this thread")), None);
        assert_eq!(unless_it_panics(|| std::thread::scope(|threads| threads.spawn(|| -> Option<String> { panic!("on another") }).join().unwrap())), None);
        assert_eq!(unless_it_panics(|| Some("no".into())), Some("no".into()));
    }
}

/// Parse optional `"profile"` (`exact | quality | fast | aggressive`) and
/// `"attention_backend"` (or alias `"attention_kernel"`) from a JSON request payload, falling back
/// to `default_profile` when `"profile"` is omitted, null, or blank.
///
/// Fails loudly on retired backend names (`flash-attn3-fp8`, `sageattention-fp16pv`,
/// `flashinfer-bf16-fp8`) and unknown profile/backend strings.
pub fn parse_inference_profile_and_attention_with_default(
    obj: &serde_json::Map<String, serde_json::Value>,
    default_profile: strassen::adapter::InferenceProfile,
) -> std::result::Result<
    (
        strassen::adapter::InferenceProfile,
        Option<strassen::adapter::AttentionBackend>,
    ),
    String,
> {
    let profile = pinned_profile(obj)?.unwrap_or(default_profile);

    let attention_backend = match obj
        .get("attention_backend")
        .or_else(|| obj.get("attention_kernel"))
        .filter(|v| !v.is_null())
    {
        None => None,
        Some(serde_json::Value::String(s)) if s.trim().is_empty() => None,
        Some(serde_json::Value::String(s)) => {
            Some(strassen::adapter::AttentionBackend::parse(s).map_err(|e| e.to_string())?)
        }
        Some(_) => {
            return Err("`attention_backend` must be a string".to_owned());
        }
    };

    Ok((profile, attention_backend))
}

/// The profile a request pins, if it does.
pub fn pinned_profile(
    obj: &serde_json::Map<String, serde_json::Value>,
) -> std::result::Result<Option<strassen::adapter::InferenceProfile>, String> {
    match obj.get("profile").filter(|v| !v.is_null()) {
        None => Ok(None),
        Some(serde_json::Value::String(s)) if s.trim().is_empty() => Ok(None),
        Some(serde_json::Value::String(s)) => {
            strassen::adapter::InferenceProfile::parse(s).map(Some).map_err(|e| e.to_string())
        }
        Some(_) => Err("`profile` must be a string (exact | quality | fast | aggressive)".to_owned()),
    }
}

/// Parse optional `"profile"` (`exact | quality [default] | fast | aggressive`) and
/// `"attention_backend"` (or alias `"attention_kernel"`) from a JSON request payload.
///
/// Defaults strictly to lossless [`strassen::adapter::InferenceProfile::Quality`] with no
/// explicit backend override (used by image models).
pub fn parse_inference_profile_and_attention(
    obj: &serde_json::Map<String, serde_json::Value>,
) -> std::result::Result<
    (
        strassen::adapter::InferenceProfile,
        Option<strassen::adapter::AttentionBackend>,
    ),
    String,
> {
    parse_inference_profile_and_attention_with_default(
        obj,
        strassen::adapter::InferenceProfile::Quality,
    )
}

/// Resolve an image-model [`strassen::adapter::AttentionPolicy`] (with block-0 16-bit guard)
/// from `(profile, explicit_backend, arch, quant_lane)`, validating arch compatibility loudly.
///
/// Owner decision (2026-12-17): on consumer `ArchClass::MmaSync` (`sm_80/86/89/120/121`) with a
/// quantized weight lane (`Int8ConvRot` / `Fp8Rowwise` / `Fp8Tensorwise` / `Nvfp4` / `SvdqNvfp4` /
/// `W4A8ConvRot`), default `InferenceProfile::Quality` routes dense attention (`head_dim ∈ {64, 128, 256}`,
/// `seq_len >= 2048`, block `0` exact 16-bit) to `AttentionBackend::Int8Mma`. `--lane bf16` /
/// `Fp16`, `InferenceProfile::Exact`, and datacenter `ArchClass::Wgmma` / `ArchClass::Tcgen05`
/// remain exact 16-bit cuDNN.
pub fn resolve_image_attention_policy_for_lane(
    profile: strassen::adapter::InferenceProfile,
    explicit_backend: Option<strassen::adapter::AttentionBackend>,
    arch: strassen::SmArch,
    quant_lane: strassen::QuantLane,
) -> strassen::Result<strassen::adapter::AttentionPolicy> {
    let policy = strassen::adapter::AttentionPolicy::from_table_for_lane(
        strassen::adapter::ModelWorkload::ImageDit,
        profile,
        arch,
        quant_lane,
    );
    match explicit_backend {
        Some(backend) => policy.with_validated_backend(backend, arch),
        None => Ok(policy),
    }
}

/// Resolve an image-model [`strassen::adapter::AttentionPolicy`] (with block-0 16-bit guard)
/// for an unquantized BF16 lane (`QuantLane::Bf16`, lossless under `InferenceProfile::Quality`).
pub fn resolve_image_attention_policy(
    profile: strassen::adapter::InferenceProfile,
    explicit_backend: Option<strassen::adapter::AttentionBackend>,
    arch: strassen::SmArch,
) -> strassen::Result<strassen::adapter::AttentionPolicy> {
    resolve_image_attention_policy_for_lane(
        profile,
        explicit_backend,
        arch,
        strassen::QuantLane::Bf16,
    )
}

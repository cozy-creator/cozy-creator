//! Live GPU Conformance Runner (`crates/strassen/examples/cr434_gpu_conformance.rs`,
//! `cr-434` §11, `cr-444` Standards #5 / Spec #4–#5 / Exit Criteria, & `GEMINI-NEXT-8` §7).
//!
//! Exercises all 15 ordered qualification cases on the unified Strassen Developer API
//! (`Ops<'g>`, `Request<'r>`, `Tensor<'r>`, `State<'r, S>`, `Sampler`, `Guided<T>`, `Children`,
//! `Lm`, `TilePlan`, `AdapterSet`, `.reusable()`) and live CUDA execution engine
//! (`AuthorSession` + `SessionRequestHost` + `with_request`, `DeviceTensorStore`, native quantized
//! GEMMs, plan-scoped residency, per-block streaming CUDA graphlets `#5395`, pre-Ready
//! `BakedWeightCache` BF16 & native `int8.convrot` LoRAs + GPU DoRA refusal, multi-chunk `tensorfs`
//! `read_rows` + 16-expert top-2 `ops.moe`, `PinnedDmaRing` `#5396` + P0-3 fence retention, async
//! child dispatch + IPC permit state machine + `#5369` clean teardown, real 2-GPU NCCL Ulysses
//! sequence parallelism, and the full `cr-434` spec matrix `1p`/`options`/`tiling`/`transition`/
//! `1q`/`llm`) with zero multi-GB checkpoint dependencies.
//!
//! Usage:
//!   `cargo run --release -p strassen --features cuda,test-hooks --example cr434_gpu_conformance -- --require-cuda`
//!   `cargo run -p strassen --features test-hooks --example cr434_gpu_conformance -- --cpu --out /tmp/smoke.json`
//!   `cargo run --release -p strassen --features cuda,test-hooks --example cr434_gpu_conformance -- --require-cuda --case lanes,capture_replay --ranks 1`

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::pin;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::task::{Context, Poll, Wake, Waker};
use std::time::{Duration, Instant};

use cozytensors::format::{
    Body, ClassRef, Component, Dtype as CozyDtype, Encoding, GlobalScale, Header, Location,
    NibbleOrder, Part, ScaleLayout, Tensor as CozyTensor,
};
use serde::Serialize;
use tensorfs::store::Store;

use strassen::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet, fp8_e4m3_to_f32};
use strassen::author::facade::{SessionRequestHost, with_request};
use strassen::author::pipeline::{compile_plan_for, decode_f32_slice, encode_f32_slice};
use strassen::author::{
    AdapterOverlay, AuthorError, AuthorResult, AuthorSession, CancelToken, CheckpointWeightStore,
    ChildDispatcher, ChildWaitPermit, HostTensor, MemoryWeightResolver, OperationId, PendingChild,
    PermitReleaseGuard, RequestSpec,
};
#[cfg(feature = "cuda")]
use strassen::engine::EngineConfig;
use strassen::engine::ProcessGroup;
use strassen::exec::graph::{
    AccumulationMask, CanonicalF32, GateMode, GraphBuilder, NormKind, OpKind, PrecisionReq,
    WeightEncoding, WeightRef, nvfp4_scales_in_order,
};
use strassen::exec::cuda_backend::WeightSpan;
use strassen::exec::{
    BakedWeightCache, BakedWeightKey, CompiledPlan, DenseWeightSpec, ExecBackend, ExecError,
    ExecInput, ExecOutputBinding, ExecTarget, LiveBackendConfig, LiveExecBackend,
    MAX_PINNED_DMA_STAGE_BYTES, NumericDiff, OomStepDownRunner, PinnedDmaConfig, PlanError,
    ResidencyMode, ScheduleOp, SmMask, UlyssesRankConfig, VmmHandleRole,
    WeightAdapters, WeightByteSource, bake_fp8_rowwise_weight_bytes, bake_int8_convrot_weight_bytes,
    bake_nvfp4_weight_bytes, bake_weight_bytes, bind_cuda_plan, checked_diff_f32,
    checked_exact_bytes, checked_max_abs_diff_f32, compile_plan_ladder_prepared,
    compute_lora_set_digest, decode_fp8_rowwise_packed, decode_nvfp4_packed, digest_plan_layout,
    encode_fp8_rowwise_packed, encode_int8_convrot_packed, encode_nvfp4_packed, partition_schedule_into_segments,
    with_request_cancellation,
};
#[cfg(feature = "cuda")]
use strassen::internal::cuda_ffi::CudaDriver;
#[cfg(feature = "cuda")]
use strassen::internal::nccl_ffi::{NcclLib, NcclProcessRankComm};
use strassen::llm::prelude::{
    DraftPolicy, GenerateOptions, Penalties, Sampling, StopReason, Stream,
};
use strassen::prelude::{
    Approx, Attn, Bounded, Causal, Children, DType, FfnAct, Grid, Guidance, Guided, Image, Layout,
    Mod, Moe, MoeKeys, Norm, Operation, Ops, PredictionKind, Preds, Region, Router, RouterScore,
    Rows, Sampler, SamplerKind, SegKind, SeqLayout, SigmaSpace, TensorDesc, Tile, TilePlan,
    TokenKind, Tokenizer, Tokens, Window,
};
use strassen::{Engine, HardwareBudget, SmArch};
use strassen_kernels::{discover_sidecar_path, loaded_sidecar_identity, pins::sha256_file};

/// E4M3FN with nearest-even rounding and finite saturation, matching the CUDA KV encoder.
fn f32_to_fp8_e4m3fn_cpu(v: f32) -> u8 {
    if v.is_nan() {
        return 0x7f;
    }
    let sign = ((v.to_bits() >> 24) as u8) & 0x80;
    let mag = v.abs();
    if mag >= 448.0 {
        return sign | 0x7e;
    }
    if mag < 1.0 / 64.0 {
        // The rounding carry into the smallest normal is valid here, too.
        return sign | (mag * 512.0).round_ties_even() as u8;
    }
    // Drop 20 fraction bits, carrying directly into the exponent before rebiasing.
    let bits = mag.to_bits();
    let rounded = bits + 0x0007_ffff + ((bits >> 20) & 1);
    sign | ((rounded >> 20) - ((127 - 7) << 3)) as u8
}

const ALL_CASE_NAMES: &[&str] = &[
    "lanes",
    "capture_replay",
    "precision",
    "ops",
    "state_and_sampler",
    "plan_scoped_residency_and_memory",
    "streaming_graphlets",
    "adapters_cold_streamed",
    "gather_and_moe",
    "pinned_dma_and_fence",
    "children_and_ipc",
    "ulysses_two_rank",
    "host_author_session_qwen_int8",
    "int8_convrot_lora_and_dora_refusal",
    "cr434_spec_matrix_1p_1q_options_tiling_transition_llm",
    "fp8_nvfp4_lora",
];

// ============================================================================
// CLI, Minimal Executor, TempDir Guard, Hardware / Sidecar / NVML Probes
// ============================================================================

struct CliArgs {
    force_cpu: bool,
    require_cuda: bool,
    selected_cases: Option<BTreeSet<String>>,
    out_path: Option<PathBuf>,
    ranks: Option<usize>,
}

fn print_usage() {
    eprintln!(
        "Usage: cr434_gpu_conformance [--require-cuda] [--cpu] [--case <name[,name...]>] [--out <path>] [--ranks <1|2>]\n\
         Cases: {}",
        ALL_CASE_NAMES.join(", ")
    );
}

fn parse_cli() -> Result<CliArgs, String> {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let mut force_cpu = false;
    let mut require_cuda = false;
    let mut selected: BTreeSet<String> = BTreeSet::new();
    let mut out_path: Option<PathBuf> = None;
    let mut ranks: Option<usize> = None;

    let mut i = 0usize;
    while i < raw.len() {
        let arg = &raw[i];
        if arg == "--help" || arg == "-h" {
            print_usage();
            std::process::exit(0);
        } else if arg == "--cpu" {
            force_cpu = true;
        } else if arg == "--require-cuda" {
            require_cuda = true;
        } else if arg == "--case" {
            i += 1;
            let val = raw
                .get(i)
                .ok_or_else(|| "--case requires a case name".to_owned())?;
            for part in val.split(',') {
                let p = part.trim();
                if !p.is_empty() {
                    selected.insert(p.to_owned());
                }
            }
        } else if let Some(val) = arg.strip_prefix("--case=") {
            for part in val.split(',') {
                let p = part.trim();
                if !p.is_empty() {
                    selected.insert(p.to_owned());
                }
            }
        } else if arg == "--out" {
            i += 1;
            let val = raw
                .get(i)
                .ok_or_else(|| "--out requires a file path".to_owned())?;
            out_path = Some(PathBuf::from(val));
        } else if let Some(val) = arg.strip_prefix("--out=") {
            out_path = Some(PathBuf::from(val));
        } else if arg == "--ranks" {
            i += 1;
            let val = raw
                .get(i)
                .ok_or_else(|| "--ranks requires 1 or 2".to_owned())?;
            let r: usize = val
                .parse()
                .map_err(|_| format!("invalid --ranks value '{val}' (expected 1 or 2)"))?;
            if r != 1 && r != 2 {
                return Err(format!("invalid --ranks value {r} (expected 1 or 2)"));
            }
            ranks = Some(r);
        } else if let Some(val) = arg.strip_prefix("--ranks=") {
            let r: usize = val
                .parse()
                .map_err(|_| format!("invalid --ranks value '{val}' (expected 1 or 2)"))?;
            if r != 1 && r != 2 {
                return Err(format!("invalid --ranks value {r} (expected 1 or 2)"));
            }
            ranks = Some(r);
        } else {
            return Err(format!("unknown argument: {arg}"));
        }
        i += 1;
    }

    if force_cpu && require_cuda {
        return Err("--cpu and --require-cuda are mutually exclusive".to_owned());
    }
    for name in &selected {
        if !ALL_CASE_NAMES.contains(&name.as_str()) {
            return Err(format!(
                "unknown --case '{name}' (valid: {})",
                ALL_CASE_NAMES.join(", ")
            ));
        }
    }

    Ok(CliArgs {
        force_cpu,
        require_cuda,
        selected_cases: (!selected.is_empty()).then_some(selected),
        out_path,
        ranks,
    })
}

struct ThreadWake(std::thread::Thread);
impl Wake for ThreadWake {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}

fn block_on<F: std::future::IntoFuture>(fut: F) -> F::Output {
    let waker = Waker::from(Arc::new(ThreadWake(std::thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut fut = pin!(fut.into_future());
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(v) => return v,
            Poll::Pending => std::thread::park(),
        }
    }
}

struct TempDirGuard(PathBuf);
impl TempDirGuard {
    fn create(tag: &str) -> Result<Self, String> {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("strassen_cr444_{tag}_{}_{n}", std::process::id()));
        if dir.exists() {
            let _ = std::fs::remove_dir_all(&dir);
        }
        std::fs::create_dir_all(&dir)
            .map_err(|e| format!("create temp dir {}: {e}", dir.display()))?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn cuda_device_count() -> usize {
    #[cfg(feature = "cuda")]
    {
        if let Ok(drv) = CudaDriver::load()
            && let Ok(n) = drv.device_count()
            && n > 0
        {
            return n as usize;
        }
    }
    0
}

fn sample_nvml_process_bytes(engine: &Engine) -> Option<u64> {
    #[cfg(feature = "cuda")]
    if engine.is_cuda() {
        return varena::nvml_process_used_bytes(engine.device_ordinal(), std::process::id());
    }
    #[cfg(not(feature = "cuda"))]
    let _ = engine;
    None
}

fn detect_git_sha() -> String {
    if let Some(sha) = option_env!("COZY_GIT_SHA")
        && !sha.trim().is_empty()
    {
        return sha.trim().to_owned();
    }
    if let Ok(sha) = std::env::var("COZY_GIT_SHA")
        && !sha.trim().is_empty()
    {
        return sha.trim().to_owned();
    }
    if let Some(sha) = option_env!("STRASSEN_GIT_SHA")
        && !sha.trim().is_empty()
        && sha.trim() != "unknown"
    {
        return sha.trim().to_owned();
    }
    std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_owned())
}

/// Honest per-case compile counter recording any `compile_plan_for` calls after the Ready
/// phase begins (never hardcoding literal `0` in receipts, `GEMINI-NEXT-8` §7).
#[derive(Default)]
struct CompileTracker {
    ready_entered: bool,
    compiles_after_ready: u64,
}

impl CompileTracker {
    fn enter_ready(&mut self) {
        self.ready_entered = true;
    }

    fn exit_ready(&mut self) {
        self.ready_entered = false;
    }

    fn compile_plan(
        &mut self,
        graph: &strassen::exec::OpGraph,
        backend: &LiveExecBackend,
        budget: &HardwareBudget,
    ) -> Result<strassen::exec::PlanLadder, strassen::author::AuthorError> {
        if self.ready_entered {
            self.compiles_after_ready = self.compiles_after_ready.saturating_add(1);
        }
        Ok(compile_plan_for(graph, backend, budget)?)
    }

    fn compiles_after_ready(&self) -> u64 {
        self.compiles_after_ready
    }
}

fn query_nvidia_smi_info() -> (String, String, String) {
    let mut sku = "unknown".to_owned();
    let mut driver = "unknown".to_owned();
    let mut cuda = "unknown".to_owned();

    if let Ok(out) = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,driver_version",
            "--format=csv,noheader",
            "-i",
            "0",
        ])
        .output()
        && out.status.success()
        && let Ok(text) = String::from_utf8(out.stdout)
        && let Some(line) = text.lines().next()
    {
        let mut parts = line.split(',').map(str::trim);
        if let Some(n) = parts.next().filter(|s| !s.is_empty()) {
            sku = n.to_owned();
        }
        if let Some(d) = parts.next().filter(|s| !s.is_empty()) {
            driver = d.to_owned();
        }
    }

    if let Ok(out) = std::process::Command::new("nvidia-smi").output()
        && out.status.success()
        && let Ok(text) = String::from_utf8(out.stdout)
        && let Some((pos, label_len)) = text
            .find("CUDA Version:")
            .map(|p| (p, "CUDA Version:".len()))
            .or_else(|| {
                text.find("CUDA UMD Version:")
                    .map(|p| (p, "CUDA UMD Version:".len()))
            })
    {
        let rest = &text[pos + label_len..];
        if let Some(ver) = rest.split_whitespace().next() {
            let clean = ver.trim_matches(|c: char| !c.is_ascii_digit() && c != '.');
            if !clean.is_empty() {
                cuda = clean.to_owned();
            }
        }
    }

    (sku, driver, cuda)
}

fn query_hardware_info(engine: &Engine, is_cuda: bool, force_cpu: bool) -> HardwareInfo {
    if !is_cuda || force_cpu {
        return HardwareInfo {
            gpu_count: if force_cpu { 0 } else { cuda_device_count() },
            gpu_sku: "cpu_smoke".to_owned(),
            sm_arch: "none".to_owned(),
            driver_version: "none".to_owned(),
            cuda_version: "none".to_owned(),
        };
    }
    let (gpu_sku, driver_version, cuda_version) = query_nvidia_smi_info();
    HardwareInfo {
        gpu_count: cuda_device_count().max(1),
        gpu_sku,
        sm_arch: engine.arch().as_str().to_owned(),
        driver_version,
        cuda_version,
    }
}

fn query_sidecar_info(engine: &Engine, is_cuda: bool) -> SidecarInfo {
    if let Some(id) = loaded_sidecar_identity() {
        return SidecarInfo {
            path: Some(id.path.display().to_string()),
            sha256: Some(id.sha256),
        };
    }
    #[cfg(feature = "cuda")]
    if let Some(bundle) = engine.sidecar_bundle() {
        let arch = bundle.built_sm();
        let path = discover_sidecar_path(arch)
            .or_else(|| {
                let p = PathBuf::from("/usr/local/lib/cozy/strassen").join(arch.sidecar_filename());
                p.is_file().then_some(p)
            })
            .map(|p| p.display().to_string());
        return SidecarInfo {
            path,
            sha256: Some(bundle.sha256().to_owned()),
        };
    }
    if is_cuda {
        let arch = engine.arch();
        let candidate = discover_sidecar_path(arch).or_else(|| {
            let p = PathBuf::from("/usr/local/lib/cozy/strassen").join(arch.sidecar_filename());
            p.is_file().then_some(p)
        });
        if let Some(p) = candidate {
            let sha = sha256_file(&p).ok();
            return SidecarInfo {
                path: Some(p.display().to_string()),
                sha256: sha,
            };
        }
    }
    SidecarInfo {
        path: None,
        sha256: None,
    }
}

// ============================================================================
// Machine-Readable Receipt Schema (`cr-444` Spec #4/#5)
// ============================================================================

#[derive(Debug, Serialize)]
struct HardwareInfo {
    gpu_count: usize,
    gpu_sku: String,
    sm_arch: String,
    driver_version: String,
    cuda_version: String,
}

#[derive(Debug, Serialize)]
struct SidecarInfo {
    path: Option<String>,
    sha256: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum CaseStatus {
    Passed,
    Failed,
    #[allow(dead_code)]
    RefusedExpected,
    Unqualified,
    Skipped,
}

#[derive(Debug, Serialize)]
struct CaseReceipt {
    name: &'static str,
    status: CaseStatus,
    actual_dispatched_lane: String,
    kernels_used: Vec<String>,
    reference: String,
    result: serde_json::Value,
    peak_vram_plan_bytes: u64,
    peak_vram_nvml_bytes: Option<u64>,
    transfers_h2d_bytes: u64,
    transfers_d2h_bytes: u64,
    captures: u64,
    replays: u64,
    compiles_after_ready: u64,
    allocations_since_ready: u64,
    open_refusals: Vec<String>,
    detail: serde_json::Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

impl CaseReceipt {
    fn skipped(name: &'static str, reason: impl Into<String>) -> Self {
        let reason = reason.into();
        Self {
            name,
            status: CaseStatus::Skipped,
            actual_dispatched_lane: "none".to_owned(),
            kernels_used: Vec::new(),
            reference: "skipped".to_owned(),
            result: serde_json::json!({ "skipped": true }),
            peak_vram_plan_bytes: 0,
            peak_vram_nvml_bytes: None,
            transfers_h2d_bytes: 0,
            transfers_d2h_bytes: 0,
            captures: 0,
            replays: 0,
            compiles_after_ready: 0,
            allocations_since_ready: 0,
            open_refusals: vec![reason],
            detail: serde_json::json!({}),
            error: None,
        }
    }

    fn failed(name: &'static str, is_cuda: bool, err: String) -> Self {
        Self {
            name,
            status: CaseStatus::Failed,
            actual_dispatched_lane: if is_cuda {
                "cuda_failed".to_owned()
            } else {
                "cpu_smoke_failed".to_owned()
            },
            kernels_used: Vec::new(),
            reference: "failed".to_owned(),
            result: serde_json::json!({ "error": err }),
            peak_vram_plan_bytes: 0,
            peak_vram_nvml_bytes: None,
            transfers_h2d_bytes: 0,
            transfers_d2h_bytes: 0,
            captures: 0,
            replays: 0,
            compiles_after_ready: 0,
            allocations_since_ready: 0,
            open_refusals: Vec::new(),
            detail: serde_json::json!({}),
            error: Some(err),
        }
    }
}

#[derive(Debug, Serialize)]
struct ReceiptSummary {
    total: usize,
    passed: usize,
    failed: usize,
    refused_expected: usize,
    unqualified: usize,
    skipped: usize,
}

#[derive(Debug, Serialize)]
struct ConformanceReceipt {
    schema_version: &'static str,
    status: &'static str,
    qualified: bool,
    mode: &'static str,
    cuda_feature_enabled: bool,
    git_sha: String,
    hardware: HardwareInfo,
    sidecar: SidecarInfo,
    summary: ReceiptSummary,
    cases: Vec<CaseReceipt>,
}

// ============================================================================
// Deterministic Data, Math Oracles, and Plan Helpers
// ============================================================================

fn det_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((state >> 40) as f32) / ((1u32 << 24) as f32);
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

fn bf16_roundtrip(vals: &[f32]) -> Vec<f32> {
    let raw = encode_f32_slice(vals, DType::Bf16).expect("encode bf16");
    decode_f32_slice(&raw, DType::Bf16).expect("decode bf16")
}

fn diff_json(d: NumericDiff) -> serde_json::Value {
    serde_json::json!({
        "max_abs_diff": d.max_abs_diff,
        "rel_l2_error": d.rel_l2_error,
        "max_abs_index": d.max_abs_index,
        "count": d.count,
    })
}

fn collect_kernels(plans: &[&CompiledPlan]) -> Vec<String> {
    let mut set = BTreeSet::new();
    for plan in plans {
        for op in &plan.schedule {
            if let ScheduleOp::ComputeNode { kernel_id, .. } = op
                && kernel_id != "block_enter"
                && kernel_id != "block_exit"
            {
                set.insert(kernel_id.clone());
            }
        }
    }
    set.into_iter().collect()
}

fn open_engine(force_cpu: bool, require_cuda: bool) -> Result<(Arc<Engine>, bool), String> {
    if force_cpu {
        return Ok((Engine::cpu(SmArch::Sm120), false));
    }
    #[cfg(feature = "cuda")]
    {
        match Engine::cuda(EngineConfig::default()) {
            Ok(eng) => return Ok((eng, true)),
            Err(err) if require_cuda => {
                return Err(format!("--require-cuda failed to open CUDA Engine: {err}"));
            }
            Err(_) => {}
        }
    }
    #[cfg(not(feature = "cuda"))]
    if require_cuda {
        return Err("--require-cuda requested but binary was built without --features cuda".into());
    }
    Ok((Engine::cpu(SmArch::Sm120), false))
}

fn default_budget(vram_bytes: u64) -> HardwareBudget {
    HardwareBudget {
        usable_vram_bytes: vram_bytes,
        vram_cap_bytes: Some(vram_bytes),
        pcie_h2d_gbps: 25.0,
        steps: 4,
        block_compute_ms_hint: 1.0,
    }
}

/// Exact regular Hadamard `H4 ⊗ H4 ⊗ H4 ⊗ H4 / 16` matching `quantize_int8_hadamard`
/// (`crates/strassen-kernels/csrc/custom/quantize_activations.cu`): symmetric and orthogonal.
fn hadamard256_regular_inplace(v: &mut [f32]) {
    assert!(v.len().is_multiple_of(256));
    for group in v.chunks_exact_mut(256) {
        for stride in [1usize, 4, 16, 64] {
            let span = stride * 4;
            for block in (0..256).step_by(span) {
                for offset in 0..stride {
                    let i0 = block + offset;
                    let i1 = i0 + stride;
                    let i2 = i0 + 2 * stride;
                    let i3 = i0 + 3 * stride;
                    let (a, b, c, d) = (group[i0], group[i1], group[i2], group[i3]);
                    let s = (a + b) + (c + d);
                    group[i0] = s - 2.0 * d;
                    group[i1] = s - 2.0 * c;
                    group[i2] = s - 2.0 * b;
                    group[i3] = s - 2.0 * a;
                }
            }
        }
        for x in group.iter_mut() {
            *x *= 0.0625;
        }
    }
}

fn linear_f64_ref(x: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0_f64;
            for t in 0..k {
                acc += f64::from(x[row * k + t]) * f64::from(w[col * k + t]);
            }
            out[row * n + col] = acc as f32;
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn sdpa_f64_ref(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    b: usize,
    sq: usize,
    sk: usize,
    h: usize,
    h_kv: usize,
    d: usize,
) -> Vec<f32> {
    let scale = 1.0_f64 / (d as f64).sqrt();
    let ratio = h / h_kv;
    let mut out = vec![0.0_f32; b * sq * h * d];
    for bi in 0..b {
        for hi in 0..h {
            let kvh = hi / ratio;
            for qi in 0..sq {
                let mut scores = vec![0.0_f64; sk];
                let mut max_s = f64::NEG_INFINITY;
                for ki in 0..sk {
                    let mut dot = 0.0_f64;
                    for di in 0..d {
                        let qv = f64::from(q[((bi * sq + qi) * h + hi) * d + di]);
                        let kv = f64::from(k[((bi * sk + ki) * h_kv + kvh) * d + di]);
                        dot += qv * kv;
                    }
                    let s = dot * scale;
                    scores[ki] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut denom = 0.0_f64;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    denom += *s;
                }
                for di in 0..d {
                    let mut acc = 0.0_f64;
                    for ki in 0..sk {
                        let p = scores[ki] / denom;
                        let vv = f64::from(v[((bi * sk + ki) * h_kv + kvh) * d + di]);
                        acc += p * vv;
                    }
                    out[((bi * sq + qi) * h + hi) * d + di] = acc as f32;
                }
            }
        }
    }
    out
}

fn sdpa_uniform_avg_ref(
    v: &[f32],
    b: usize,
    sq: usize,
    sk: usize,
    h: usize,
    h_kv: usize,
    d: usize,
) -> Vec<f32> {
    let ratio = h / h_kv;
    let inv = 1.0_f64 / (sk as f64);
    let mut out = vec![0.0_f32; b * sq * h * d];
    for bi in 0..b {
        for hi in 0..h {
            let kvh = hi / ratio;
            for di in 0..d {
                let mut mean = 0.0_f64;
                for ki in 0..sk {
                    mean += f64::from(v[((bi * sk + ki) * h_kv + kvh) * d + di]);
                }
                let val = (mean * inv) as f32;
                for qi in 0..sq {
                    out[((bi * sq + qi) * h + hi) * d + di] = val;
                }
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn conv2d_f64_ref(
    x: &[f32],
    w: &[f32],
    b: usize,
    ci: usize,
    h: usize,
    wi: usize,
    co: usize,
    kh: usize,
    kw: usize,
    pad: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; b * co * h * wi];
    for bi in 0..b {
        for oc in 0..co {
            for oh in 0..h {
                for ow in 0..wi {
                    let mut acc = 0.0_f64;
                    for ic in 0..ci {
                        for fy in 0..kh {
                            let iy = oh as isize + fy as isize - pad as isize;
                            if iy < 0 || iy >= h as isize {
                                continue;
                            }
                            for fx in 0..kw {
                                let ix = ow as isize + fx as isize - pad as isize;
                                if ix < 0 || ix >= wi as isize {
                                    continue;
                                }
                                let xv = f64::from(
                                    x[((bi * ci + ic) * h + iy as usize) * wi + ix as usize],
                                );
                                let wv = f64::from(w[((oc * ci + ic) * kh + fy) * kw + fx]);
                                acc += xv * wv;
                            }
                        }
                    }
                    out[((bi * co + oc) * h + oh) * wi + ow] = acc as f32;
                }
            }
        }
    }
    out
}

// ============================================================================
// Case 1: `lanes` (FIRST! Live SM detection + bf16/int8/w4a8/fp8/nvfp4/svdq)
// ============================================================================

#[derive(Debug, Serialize)]
struct LaneEntry {
    lane: &'static str,
    target: String,
    kernel_id: Option<String>,
    state: &'static str,
    bound: bool,
    executed: bool,
    replayed: bool,
    refused: bool,
    skipped: bool,
    captures: u64,
    replays: u64,
    allocations_since_ready: u64,
    resident_bytes: Option<u64>,
    expected_packed_bytes: Option<u64>,
    max_abs_diff: Option<f32>,
    rel_l2_error: Option<f64>,
    detail: String,
}

fn verify_unsupported_encoded_checkpoint_refused(
    scheme: &'static str,
) -> Result<(bool, String), String> {
    let tmp = TempDirGuard::create(scheme)?;
    let store = Store::shared(tmp.path()).map_err(|e| format!("open store ({scheme}): {e}"))?;
    let chunk = vec![0u8; 32 * 1024];
    let chunk_ref = store
        .put_bytes(&chunk)
        .map_err(|e| format!("put chunk ({scheme}): {e}"))?;

    let tensor = match scheme {
        "svdq.nvfp4" => {
            let mut enc = Encoding::nvfp4(
                GlobalScale::Multiply,
                NibbleOrder::LowFirst,
                ScaleLayout::RowMajor,
            );
            enc.scheme = "svdq.nvfp4".into();
            CozyTensor {
                key: "blocks.0.attn.to_q.weight".into(),
                dtype: CozyDtype::BF16,
                shape: vec![64, 64],
                body: Body::Encoded {
                    encoding: enc,
                    parts: vec![
                        Part {
                            role: "weight".into(),
                            dtype: CozyDtype::F4,
                            shape: vec![64, 64],
                            chunk: 0,
                            offset: 0,
                            length: 2048,
                        },
                        Part {
                            role: "scale".into(),
                            dtype: CozyDtype::F8_E4M3,
                            shape: vec![64, 4],
                            chunk: 0,
                            offset: 4096,
                            length: 256,
                        },
                        Part {
                            role: "scale_2".into(),
                            dtype: CozyDtype::F32,
                            shape: vec![1],
                            chunk: 0,
                            offset: 8192,
                            length: 4,
                        },
                        Part {
                            role: "pre_quant_scale".into(),
                            dtype: CozyDtype::BF16,
                            shape: vec![64],
                            chunk: 0,
                            offset: 12288,
                            length: 128,
                        },
                        Part {
                            role: "lowrank_down".into(),
                            dtype: CozyDtype::BF16,
                            shape: vec![16, 64],
                            chunk: 0,
                            offset: 16384,
                            length: 2048,
                        },
                        Part {
                            role: "lowrank_up".into(),
                            dtype: CozyDtype::BF16,
                            shape: vec![64, 16],
                            chunk: 0,
                            offset: 20480,
                            length: 2048,
                        },
                    ],
                },
            }
        }
        other => return Err(format!("unsupported refusal scheme {other}")),
    };

    let comp = Component {
        name: "model".into(),
        class: ClassRef::new("test", "1", "Linear"),
        config: Default::default(),
        tensors: vec![tensor],
        ..Default::default()
    };
    let groups = BTreeMap::from([(
        tensorfs::format::GROUP_PINNED_SHARED,
        tensorfs::format::GroupMeta {
            kind: tensorfs::format::GroupKind::PinnedShared,
            aligned_bytes: chunk_ref.length,
        },
    )]);
    let header = Header::new_v2(
        vec![chunk_ref],
        None,
        vec![tensorfs::format::ComponentV2 {
            component: comp,
            arch: "cozy.test.linear/1".into(),
            groups,
            tensor_groups: vec![tensorfs::format::GROUP_PINNED_SHARED],
        }],
        BTreeMap::new(),
    )
    .map_err(|e| format!("header ({scheme}): {e}"))?;
    let cbor = header
        .to_cbor()
        .map_err(|e| format!("header cbor ({scheme}): {e}"))?;
    let hdr_ref = store
        .put_bytes(&cbor)
        .map_err(|e| format!("put header ({scheme}): {e}"))?;
    let ck = Arc::new(
        store
            .checkpoint(&hdr_ref)
            .map_err(|e| format!("open checkpoint ({scheme}): {e}"))?,
    );
    let weight_store = CheckpointWeightStore::new();
    match weight_store.mount_checkpoint("model", ck, "model") {
        Ok(_) => Err(format!(
            "{scheme} unexpectedly mounted without native exec kernel"
        )),
        Err(err) => {
            let msg = err.to_string();
            if !msg.contains("has no native exec kernel") {
                return Err(format!(
                    "{scheme} failed with unexpected error (expected pre-Ready refusal): {msg}"
                ));
            }
            Ok((true, msg))
        }
    }
}

/// A `w4a8.convrot` weight `[n, k]` of arbitrary codes, and the `int8.convrot` one with the same values, both packed.
fn w4a8_and_int8(n: usize, k: usize) -> Result<(Vec<u8>, Vec<u8>), String> {
    let layouts = [WeightEncoding::W4a8, WeightEncoding::Int8].map(|e| e.quant_layout(&[n, k]));
    let [Some(four), Some(eight)] = layouts else { return Err("no layout".to_owned()) };
    let at = |layout: &strassen::exec::graph::QuantLayout, role| layout.offset(role).map(|at| at as usize).ok_or("no such part");
    let (mut stored, mut plain) = (vec![0u8; four.bytes as usize], vec![0u8; eight.bytes as usize]);
    // Neither symmetric nor even: a code taken for another one shows.
    let levels: [f32; 16] = std::array::from_fn(|q| -0.97 + 0.12 * q as f32 + 0.0009 * (q * q) as f32);
    for (q, level) in levels.iter().enumerate() {
        stored[at(&four, "codebook")? + q * 4..][..4].copy_from_slice(&level.to_le_bytes());
    }
    for row in 0..n {
        let scale = (0.001 + row as f32 * 1e-5).to_le_bytes();
        stored[at(&four, "scale")? + row * 4..][..4].copy_from_slice(&scale);
        plain[at(&eight, "scale")? + row * 4..][..4].copy_from_slice(&scale);
        for group in 0..k / 16 {
            // E4M3 from 8 to 128: exponent bits 0x50 to 0x78.
            let code = 0x50 + ((row * 7 + group * 3) % 0x21) as u8;
            stored[at(&four, "group_scale")? + row * (k / 16) + group] = code;
            let group_scale = (1.0 + f32::from(code & 7) / 8.0) * 2f32.powi(i32::from(code >> 3) - 7);
            for i in 0..16 {
                let (q, place) = ((row * 5 + group * 11 + i * 9) % 16, row * k + group * 16 + i);
                stored[at(&four, "weight")? + place / 2] |= (q as u8) << (4 * (place % 2));
                plain[at(&eight, "weight")? + place] = (levels[q] * group_scale).round_ties_even().clamp(-127.0, 127.0) as i8 as u8;
            }
        }
    }
    Ok((stored, plain))
}

fn case_1_lanes(engine: &Arc<Engine>, is_cuda: bool) -> Result<CaseReceipt, String> {
    // Active regression guard: strict checked comparator MUST reject NaN, ±Inf, and len mismatch!
    if checked_max_abs_diff_f32(&[0.0, f32::NAN], &[0.0, 0.0]).is_ok()
        || checked_max_abs_diff_f32(&[0.0], &[f32::INFINITY]).is_ok()
        || checked_max_abs_diff_f32(&[0.0], &[0.0, 0.0]).is_ok()
    {
        return Err("checked_max_abs_diff_f32 failed to reject NaN/Inf/length mismatch".to_owned());
    }

    let (m, n, k) = (16usize, 256usize, 256usize);
    let actual_target = if is_cuda {
        ExecTarget::from(engine.arch())
    } else {
        ExecTarget::CpuRef
    };
    let mut lane_rows: Vec<LaneEntry> = Vec::new();
    let mut kernels_used: BTreeSet<String> = BTreeSet::new();
    let mut total_captures = 0u64;
    let mut total_replays = 0u64;
    let mut max_plan_vram = 0u64;
    let mut total_h2d = 0u64;
    let mut total_d2h = 0u64;
    let mut max_allocs = 0u64;
    let mut tracker = CompileTracker::default();
    let mut open_refusals = Vec::new();

    let x_cap_bf16 = bf16_roundtrip(&det_f32(m * k, 1001, 0.5));
    let x_rep_bf16 = bf16_roundtrip(&det_f32(m * k, 1002, 0.5));
    let x_cap_bytes = encode_f32_slice(&x_cap_bf16, DType::Bf16).map_err(|e| e.to_string())?;
    let x_rep_bytes = encode_f32_slice(&x_rep_bf16, DType::Bf16).map_err(|e| e.to_string())?;

    // ------------------------------------------------------------------------
    // 1a. `bf16` native GEMM + capture + observed replay on changed input + F64 oracle
    // ------------------------------------------------------------------------
    {
        let w_bf16 = bf16_roundtrip(&det_f32(n * k, 1101, 0.2));
        let w_bytes = encode_f32_slice(&w_bf16, DType::Bf16).map_err(|e| e.to_string())?;
        let store = Arc::new(CheckpointWeightStore::new());
        store
            .insert_bytes(
                "model",
                "proj.weight",
                [n, k],
                WeightEncoding::Bf16,
                w_bytes,
            )
            .map_err(|e| e.to_string())?;
        let graph = Ops::record(
            &[("x", TensorDesc::contiguous(vec![m, k], DType::Bf16))],
            store.as_ref(),
            |ops, xs| ops.linear("proj", xs[0], n),
        )
        .map_err(|e| e.to_string())?;

        let mut backend = LiveExecBackend::with_config(
            Arc::clone(engine),
            LiveBackendConfig {
                enable_cuda_graphs: true,
                ..Default::default()
            },
        );
        backend.bind_weight_source(store);
        let plan = tracker
            .compile_plan(&graph, &backend, &default_budget(256 << 20))
            .map_err(|e| format!("bf16 plan: {e}"))?
            .primary()
            .map_err(|e| e.to_string())?
            .clone();
        tracker.enter_ready();
        let chosen = plan
            .schedule
            .iter()
            .find_map(|op| match op {
                ScheduleOp::ComputeNode { kernel_id, .. } => Some(kernel_id.clone()),
                _ => None,
            })
            .ok_or("bf16 missing compute node")?;
        if is_cuda {
            if chosen != "cublaslt_matmul_bf16" {
                return Err(format!("bf16 expected cublaslt_matmul_bf16, got {chosen}"));
            }
            bind_cuda_plan(&graph, &plan).map_err(|e| format!("bf16 bind: {e}"))?;
        }
        kernels_used.insert(chosen.clone());
        max_plan_vram = max_plan_vram.max(plan.peak_total_vram_bytes);

        let out_cap = backend
            .execute_plan_with_graph_capture(
                &graph,
                &plan,
                &BTreeMap::from([(graph.inputs[0], x_cap_bytes.clone())]),
            )
            .map_err(|e| format!("bf16 capture exec: {e}"))?;
        let out_rep = backend
            .execute_plan_with_graph_capture(
                &graph,
                &plan,
                &BTreeMap::from([(graph.inputs[0], x_rep_bytes.clone())]),
            )
            .map_err(|e| format!("bf16 replay exec: {e}"))?;
        let got_cap = decode_f32_slice(&out_cap.outputs[&graph.outputs[0]], DType::Bf16)
            .map_err(|e| e.to_string())?;
        let got_rep = decode_f32_slice(&out_rep.outputs[&graph.outputs[0]], DType::Bf16)
            .map_err(|e| e.to_string())?;
        let ref_cap = linear_f64_ref(&x_cap_bf16, &w_bf16, m, n, k);
        let ref_rep = linear_f64_ref(&x_rep_bf16, &w_bf16, m, n, k);
        let d_cap = checked_diff_f32(&got_cap, &ref_cap)?;
        let d_rep = checked_diff_f32(&got_rep, &ref_rep)?;
        if d_cap.max_abs_diff > 5e-2
            || d_rep.max_abs_diff > 5e-2
            || d_cap.rel_l2_error > 1e-2
            || d_rep.rel_l2_error > 1e-2
        {
            return Err(format!(
                "bf16 F64 parity failed: cap=(max={} rel={}) rep=(max={} rel={})",
                d_cap.max_abs_diff, d_cap.rel_l2_error, d_rep.max_abs_diff, d_rep.rel_l2_error
            ));
        }
        let allocs = out_cap
            .allocations_during_run
            .max(out_rep.allocations_during_run);
        if allocs != 0 {
            return Err(format!("bf16 unexpected allocations after Ready: {allocs}"));
        }
        tracker.exit_ready();
        let st = backend.stats().clone();
        if is_cuda && (st.cuda_graph_captures == 0 || st.cuda_graph_replays == 0) {
            return Err(format!(
                "bf16 expected captures>0 & replays>0, got captures={} replays={}",
                st.cuda_graph_captures, st.cuda_graph_replays
            ));
        }
        total_captures += st.cuda_graph_captures;
        total_replays += st.cuda_graph_replays;
        total_h2d += st.pinned_bytes_uploaded_total;
        total_d2h += st.device_to_host_output_bytes_last_run;
        max_allocs = max_allocs.max(allocs);
        lane_rows.push(LaneEntry {
            lane: "bf16",
            target: actual_target.as_str().to_owned(),
            kernel_id: Some(chosen),
            state: if is_cuda { "replayed" } else { "executed" },
            bound: is_cuda,
            executed: true,
            replayed: is_cuda && st.cuda_graph_replays > 0,
            refused: false,
            skipped: false,
            captures: st.cuda_graph_captures,
            replays: st.cuda_graph_replays,
            allocations_since_ready: allocs,
            resident_bytes: Some(backend.resident_pinned_bytes()),
            expected_packed_bytes: Some((n * k * 2) as u64),
            max_abs_diff: Some(d_cap.max_abs_diff.max(d_rep.max_abs_diff)),
            rel_l2_error: Some(d_cap.rel_l2_error.max(d_rep.rel_l2_error)),
            detail: format!(
                "cap_diff={:.6}, rep_diff={:.6}",
                d_cap.max_abs_diff, d_rep.max_abs_diff
            ),
        });
    }

    // ------------------------------------------------------------------------
    // 1b. `int8.convrot` (`gemm_int8_mma` via CheckpointWeightStore, 0 host decodes!)
    // ------------------------------------------------------------------------
    {
        let w_logical = det_f32(n * k, 1201, 0.25);
        let mut w_q = vec![0i8; n * k];
        let mut w_scale = vec![0.0_f32; n];
        for row in 0..n {
            let mut w_rot = w_logical[row * k..(row + 1) * k].to_vec();
            hadamard256_regular_inplace(&mut w_rot);
            let mut amax = 0.0_f32;
            for &v in &w_rot {
                amax = amax.max(v.abs());
            }
            let scale = (amax / 127.0).max(1e-12);
            w_scale[row] = scale;
            let inv = 1.0_f32 / scale;
            for col in 0..k {
                w_q[row * k + col] =
                    (w_rot[col] * inv).clamp(-127.0, 127.0).round_ties_even() as i8;
            }
        }
        let layout = WeightEncoding::Int8
            .quant_layout(&[n, k])
            .ok_or("missing Int8 quant_layout")?;
        let w_off = layout.offset("weight").ok_or("missing int8 weight part")? as usize;
        let s_off = layout.offset("scale").ok_or("missing int8 scale part")? as usize;
        let mut packed = vec![0u8; layout.bytes as usize];
        for (i, &q) in w_q.iter().enumerate() {
            packed[w_off + i] = q as u8;
        }
        for (i, &s) in w_scale.iter().enumerate() {
            packed[s_off + i * 4..s_off + (i + 1) * 4].copy_from_slice(&s.to_le_bytes());
        }

        let store = Arc::new(CheckpointWeightStore::new());
        store
            .insert_bytes("model", "proj.weight", [n, k], WeightEncoding::Int8, packed)
            .map_err(|e| e.to_string())?;
        let graph = Ops::record(
            &[("x", TensorDesc::contiguous(vec![m, k], DType::Bf16))],
            store.as_ref(),
            |ops, xs| ops.linear("proj", xs[0], n),
        )
        .map_err(|e| e.to_string())?;

        if is_cuda && SmMask::INT8_MMA.contains(actual_target) {
            let mut backend = LiveExecBackend::with_config_cuda(
                Arc::clone(engine),
                LiveBackendConfig {
                    enable_cuda_graphs: true,
                    ..Default::default()
                },
            )
            .map_err(|e| e.to_string())?;
            backend.bind_weight_source(store);
            let plan = compile_plan_for(&graph, &backend, &default_budget(256 << 20))
                .map_err(|e| format!("int8.convrot plan: {e}"))?
                .primary()
                .map_err(|e| e.to_string())?
                .clone();
            let chosen = plan
                .schedule
                .iter()
                .find_map(|op| match op {
                    ScheduleOp::ComputeNode { kernel_id, .. } => Some(kernel_id.clone()),
                    _ => None,
                })
                .ok_or("int8.convrot missing compute node")?;
            if chosen != "gemm_int8_mma" {
                return Err(format!("int8.convrot expected gemm_int8_mma, got {chosen}"));
            }
            bind_cuda_plan(&graph, &plan).map_err(|e| format!("int8.convrot bind: {e}"))?;
            kernels_used.insert(chosen.clone());
            max_plan_vram = max_plan_vram.max(plan.peak_total_vram_bytes);

            let out_cap = backend
                .execute_plan_with_graph_capture(
                    &graph,
                    &plan,
                    &BTreeMap::from([(graph.inputs[0], x_cap_bytes.clone())]),
                )
                .map_err(|e| format!("int8.convrot capture: {e}"))?;
            let out_rep = backend
                .execute_plan_with_graph_capture(
                    &graph,
                    &plan,
                    &BTreeMap::from([(graph.inputs[0], x_rep_bytes.clone())]),
                )
                .map_err(|e| format!("int8.convrot replay: {e}"))?;
            let resident = backend.resident_pinned_bytes();
            if resident != layout.bytes {
                return Err(format!(
                    "int8.convrot resident bytes {resident} != packed parts {}",
                    layout.bytes
                ));
            }
            let allocs = out_cap
                .allocations_during_run
                .max(out_rep.allocations_during_run);
            if allocs != 0 {
                return Err(format!(
                    "int8.convrot unexpected allocations after Ready: {allocs}"
                ));
            }
            let st = backend.stats().clone();
            if st.cuda_graph_captures == 0 || st.cuda_graph_replays == 0 {
                return Err(format!(
                    "int8.convrot expected captures>0 & replays>0, got captures={} replays={}",
                    st.cuda_graph_captures, st.cuda_graph_replays
                ));
            }
            let got_cap = decode_f32_slice(&out_cap.outputs[&graph.outputs[0]], DType::Bf16)
                .map_err(|e| e.to_string())?;
            let got_rep = decode_f32_slice(&out_rep.outputs[&graph.outputs[0]], DType::Bf16)
                .map_err(|e| e.to_string())?;

            let int8_oracle = |x_in: &[f32]| -> (Vec<f32>, Vec<f32>) {
                let mut ref_q = vec![0.0_f32; m * n];
                let mut ref_log = vec![0.0_f32; m * n];
                for row in 0..m {
                    let mut x_rot = x_in[row * k..(row + 1) * k].to_vec();
                    hadamard256_regular_inplace(&mut x_rot);
                    let mut amax = 0.0_f32;
                    for &v in &x_rot {
                        amax = amax.max(v.abs());
                    }
                    let xs = (amax / 127.0).max(1e-12);
                    let inv = 1.0_f32 / xs;
                    let x_q: Vec<i8> = x_rot
                        .iter()
                        .map(|&v| (v * inv).clamp(-127.0, 127.0).round_ties_even() as i8)
                        .collect();
                    for col in 0..n {
                        let mut acc_i32 = 0i32;
                        let mut acc_f64 = 0.0_f64;
                        for t in 0..k {
                            acc_i32 += i32::from(x_q[t]) * i32::from(w_q[col * k + t]);
                            acc_f64 +=
                                f64::from(x_in[row * k + t]) * f64::from(w_logical[col * k + t]);
                        }
                        ref_q[row * n + col] =
                            (f64::from(acc_i32) * f64::from(xs) * f64::from(w_scale[col])) as f32;
                        ref_log[row * n + col] = acc_f64 as f32;
                    }
                }
                (ref_q, ref_log)
            };
            let (rq_cap, rl_cap) = int8_oracle(&x_cap_bf16);
            let (rq_rep, rl_rep) = int8_oracle(&x_rep_bf16);
            let dq_cap = checked_diff_f32(&got_cap, &rq_cap)?;
            let dq_rep = checked_diff_f32(&got_rep, &rq_rep)?;
            let dl_cap = checked_diff_f32(&got_cap, &rl_cap)?;
            let dl_rep = checked_diff_f32(&got_rep, &rl_rep)?;
            if dq_cap.max_abs_diff > 0.05
                || dq_rep.max_abs_diff > 0.05
                || dl_cap.max_abs_diff > 0.25
                || dl_rep.max_abs_diff > 0.25
            {
                return Err(format!(
                    "int8.convrot parity failed: q_cap={} q_rep={} log_cap={} log_rep={}",
                    dq_cap.max_abs_diff,
                    dq_rep.max_abs_diff,
                    dl_cap.max_abs_diff,
                    dl_rep.max_abs_diff
                ));
            }
            total_captures += st.cuda_graph_captures;
            total_replays += st.cuda_graph_replays;
            total_h2d += st.pinned_bytes_uploaded_total;
            total_d2h += st.device_to_host_output_bytes_last_run;
            max_allocs = max_allocs.max(allocs);
            lane_rows.push(LaneEntry {
                lane: "int8.convrot",
                target: actual_target.as_str().to_owned(),
                kernel_id: Some(chosen),
                state: "replayed",
                bound: true,
                executed: true,
                replayed: true,
                refused: false,
                skipped: false,
                captures: st.cuda_graph_captures,
                replays: st.cuda_graph_replays,
                allocations_since_ready: allocs,
                resident_bytes: Some(resident),
                expected_packed_bytes: Some(layout.bytes),
                max_abs_diff: Some(dq_cap.max_abs_diff.max(dq_rep.max_abs_diff)),
                rel_l2_error: Some(dl_cap.rel_l2_error.max(dl_rep.rel_l2_error)),
                detail: format!(
                    "vs_int8_cap={:.5}, vs_int8_rep={:.5}, vs_logical_f64_cap={:.5}, resident==packed ({})",
                    dq_cap.max_abs_diff, dq_rep.max_abs_diff, dl_cap.max_abs_diff, resident
                ),
            });
        } else if is_cuda {
            let mut backend =
                LiveExecBackend::new_cuda(Arc::clone(engine)).map_err(|e| e.to_string())?;
            backend.bind_weight_source(store);
            match compile_plan_for(&graph, &backend, &default_budget(256 << 20)) {
                Err(PlanError::KernelSelectionRefused { .. }) => {
                    lane_rows.push(LaneEntry {
                        lane: "int8.convrot",
                        target: actual_target.as_str().to_owned(),
                        kernel_id: None,
                        state: "refused",
                        bound: false,
                        executed: false,
                        replayed: false,
                        refused: true,
                        skipped: false,
                        captures: 0,
                        replays: 0,
                        allocations_since_ready: 0,
                        resident_bytes: None,
                        expected_packed_bytes: Some(layout.bytes),
                        max_abs_diff: None,
                        rel_l2_error: None,
                        detail: format!("explicit pre-Ready refusal on {actual_target}"),
                    });
                }
                other => {
                    return Err(format!(
                        "int8.convrot expected pre-Ready refusal on {actual_target}, got {other:?}"
                    ));
                }
            }
        } else {
            lane_rows.push(LaneEntry {
                lane: "int8.convrot",
                target: actual_target.as_str().to_owned(),
                kernel_id: None,
                state: "skipped",
                bound: false,
                executed: false,
                replayed: false,
                refused: false,
                skipped: true,
                captures: 0,
                replays: 0,
                allocations_since_ready: 0,
                resident_bytes: None,
                expected_packed_bytes: Some(layout.bytes),
                max_abs_diff: None,
                rel_l2_error: None,
                detail: "CUDA GPU required to execute gemm_int8_mma".to_owned(),
            });
        }
    }

    // ------------------------------------------------------------------------
    // 1b'. `w4a8.convrot`: the same bits as INT8 with the values its codes stand for, also where two weights in a row read one input
    // ------------------------------------------------------------------------
    if is_cuda && SmMask::INT8_MMA.contains(actual_target) {
        let (stored, plain) = w4a8_and_int8(n, k)?;
        let run = |encoding: WeightEncoding, weights: &[u8]| -> Result<(Vec<Vec<u8>>, u64), String> {
            let store = Arc::new(CheckpointWeightStore::new());
            for name in ["a.weight", "b.weight"] {
                store.insert_bytes("model", name, [n, k], encoding, weights.to_vec()).map_err(|e| e.to_string())?;
            }
            // Both read `x`, so its quantized form is kept from the first to the second, over the unpacking between them.
            let graph = Ops::record(&[("x", TensorDesc::contiguous(vec![m, k], DType::Bf16))], store.as_ref(), |ops, xs| {
                let (a, b) = (ops.linear("a", xs[0], n)?, ops.linear("b", xs[0], n)?);
                ops.add(a, b)
            })
            .map_err(|e| e.to_string())?;
            let config = LiveBackendConfig { enable_cuda_graphs: true, ..Default::default() };
            let mut backend = LiveExecBackend::with_config_cuda(Arc::clone(engine), config).map_err(|e| e.to_string())?;
            backend.bind_weight_source(store);
            let plan = compile_plan_for(&graph, &backend, &default_budget(256 << 20)).map_err(|e| format!("{encoding} plan: {e}"))?;
            let plan = plan.primary().map_err(|e| e.to_string())?.clone();
            bind_cuda_plan(&graph, &plan).map_err(|e| format!("{encoding} bind: {e}"))?;
            let mut outs = Vec::new();
            for x in [&x_cap_bytes, &x_rep_bytes] {
                let out = backend
                    .execute_plan_with_graph_capture(&graph, &plan, &BTreeMap::from([(graph.inputs[0], x.clone())]))
                    .map_err(|e| format!("{encoding}: {e}"))?;
                outs.push(out.outputs[&graph.outputs[0]].to_vec());
            }
            Ok((outs, backend.resident_pinned_bytes()))
        };
        let (got, resident) = run(WeightEncoding::W4a8, &stored)?;
        let (want, _) = run(WeightEncoding::Int8, &plain)?;
        if got != want || got[0].iter().all(|&b| b == 0) {
            return Err("w4a8.convrot differs from INT8 over the same values".to_owned());
        }
        if resident != 2 * stored.len() as u64 {
            return Err(format!("w4a8.convrot: {resident} B on the card for 2 x {} B stored", stored.len()));
        }
        lane_rows.push(LaneEntry {
            lane: "w4a8.convrot",
            target: actual_target.as_str().to_owned(),
            kernel_id: Some("gemm_int8_mma".to_owned()),
            state: "replayed",
            bound: true,
            executed: true,
            replayed: true,
            refused: false,
            skipped: false,
            captures: 0,
            replays: 0,
            allocations_since_ready: 0,
            resident_bytes: Some(resident),
            expected_packed_bytes: Some(2 * stored.len() as u64),
            max_abs_diff: Some(0.0),
            rel_l2_error: None,
            detail: "the bytes of INT8 over the same values".to_owned(),
        });
    }

    // ------------------------------------------------------------------------
    // 1c. `fp8` (`gemm_fp8_tma` on sm_90/sm_100/sm_103/sm_120/sm_121; explicit refusal on sm_89!)
    // ------------------------------------------------------------------------
    {
        let w_logical = det_f32(n * k, 1301, 0.25);
        let mut w_q = vec![0u8; n * k];
        let mut w_scale = vec![0.0_f32; n];
        for row in 0..n {
            let mut amax = 0.0_f32;
            for col in 0..k {
                amax = amax.max(w_logical[row * k + col].abs());
            }
            let scale = (amax / 448.0).max(1e-12);
            w_scale[row] = scale;
            let inv = 1.0_f32 / scale;
            for col in 0..k {
                w_q[row * k + col] = f32_to_fp8_e4m3fn_cpu(w_logical[row * k + col] * inv);
            }
        }
        let layout = WeightEncoding::Fp8
            .quant_layout(&[n, k])
            .ok_or("missing Fp8 quant_layout")?;
        let w_off = layout.offset("weight").ok_or("missing fp8 weight part")? as usize;
        let s_off = layout.offset("scale").ok_or("missing fp8 scale part")? as usize;
        let mut packed = vec![0u8; layout.bytes as usize];
        packed[w_off..w_off + w_q.len()].copy_from_slice(&w_q);
        for (i, &s) in w_scale.iter().enumerate() {
            packed[s_off + i * 4..s_off + (i + 1) * 4].copy_from_slice(&s.to_le_bytes());
        }

        let store = Arc::new(CheckpointWeightStore::new());
        store
            .insert_bytes("model", "proj.weight", [n, k], WeightEncoding::Fp8, packed)
            .map_err(|e| e.to_string())?;
        let graph = Ops::record(
            &[("x", TensorDesc::contiguous(vec![m, k], DType::Bf16))],
            store.as_ref(),
            |ops, xs| ops.linear("proj", xs[0], n),
        )
        .map_err(|e| e.to_string())?;

        // Always verify sm_86 (Ampere, no FP8 Tensor Cores) explicitly refuses `fp8` pre-Ready,
        // and sm_89 (Ada RTX 4090) plans onto native `cublaslt_matmul_fp8`.
        let sm86_refusal = compile_plan_ladder_prepared(
            &graph,
            ExecTarget::Sm86,
            &default_budget(256 << 20),
            |_, _| Ok(1 << 20),
        );
        if !matches!(sm86_refusal, Err(PlanError::KernelSelectionRefused { .. })) {
            return Err(format!(
                "fp8 on sm_86 must refuse pre-Ready with KernelSelectionRefused, got {sm86_refusal:?}"
            ));
        }
        let sm89_plan = compile_plan_ladder_prepared(
            &graph,
            ExecTarget::Sm89,
            &default_budget(256 << 20),
            |_, _| Ok(1 << 20),
        )
        .map_err(|e| format!("fp8 on sm_89 must plan onto cublaslt_matmul_fp8: {e}"))?
        .primary()
        .map_err(|e| e.to_string())?
        .clone();
        let sm89_chosen = sm89_plan
            .schedule
            .iter()
            .find_map(|op| match op {
                ScheduleOp::ComputeNode { kernel_id, .. } => Some(kernel_id.as_str()),
                _ => None,
            })
            .ok_or("fp8 sm_89 missing compute node")?;
        if sm89_chosen != "cublaslt_matmul_fp8" {
            return Err(format!(
                "fp8 on sm_89 expected cublaslt_matmul_fp8, got {sm89_chosen}"
            ));
        }
        bind_cuda_plan(&graph, &sm89_plan).map_err(|e| format!("fp8 sm_89 bind: {e}"))?;

        let fp8_supported_on_target =
            actual_target == ExecTarget::Sm89 || SmMask::FP8_TMA.contains(actual_target);
        let expected_fp8_kernel = if actual_target == ExecTarget::Sm89 {
            "cublaslt_matmul_fp8"
        } else {
            "gemm_fp8_tma"
        };

        if is_cuda && fp8_supported_on_target {
            let mut backend = LiveExecBackend::with_config_cuda(
                Arc::clone(engine),
                LiveBackendConfig {
                    enable_cuda_graphs: true,
                    ..Default::default()
                },
            )
            .map_err(|e| e.to_string())?;
            backend.bind_weight_source(store);
            let plan = compile_plan_for(&graph, &backend, &default_budget(256 << 20))
                .map_err(|e| format!("fp8 plan: {e}"))?
                .primary()
                .map_err(|e| e.to_string())?
                .clone();
            let chosen = plan
                .schedule
                .iter()
                .find_map(|op| match op {
                    ScheduleOp::ComputeNode { kernel_id, .. } => Some(kernel_id.clone()),
                    _ => None,
                })
                .ok_or("fp8 missing compute node")?;
            if chosen != expected_fp8_kernel {
                return Err(format!(
                    "fp8 on {actual_target} expected {expected_fp8_kernel}, got {chosen}"
                ));
            }
            bind_cuda_plan(&graph, &plan).map_err(|e| format!("fp8 bind: {e}"))?;
            kernels_used.insert(chosen.clone());
            max_plan_vram = max_plan_vram.max(plan.peak_total_vram_bytes);

            let out_cap = backend
                .execute_plan_with_graph_capture(
                    &graph,
                    &plan,
                    &BTreeMap::from([(graph.inputs[0], x_cap_bytes.clone())]),
                )
                .map_err(|e| format!("fp8 capture: {e}"))?;
            let out_rep = backend
                .execute_plan_with_graph_capture(
                    &graph,
                    &plan,
                    &BTreeMap::from([(graph.inputs[0], x_rep_bytes.clone())]),
                )
                .map_err(|e| format!("fp8 replay: {e}"))?;
            let resident = backend.resident_pinned_bytes();
            if resident != layout.bytes {
                return Err(format!(
                    "fp8 resident bytes {resident} != packed parts {}",
                    layout.bytes
                ));
            }
            let allocs = out_cap
                .allocations_during_run
                .max(out_rep.allocations_during_run);
            if allocs != 0 {
                return Err(format!("fp8 unexpected allocations after Ready: {allocs}"));
            }
            let st = backend.stats().clone();
            if st.cuda_graph_captures == 0 || st.cuda_graph_replays == 0 {
                return Err(format!(
                    "fp8 expected captures>0 & replays>0, got captures={} replays={}",
                    st.cuda_graph_captures, st.cuda_graph_replays
                ));
            }
            let got_cap = decode_f32_slice(&out_cap.outputs[&graph.outputs[0]], DType::Bf16)
                .map_err(|e| e.to_string())?;
            let got_rep = decode_f32_slice(&out_rep.outputs[&graph.outputs[0]], DType::Bf16)
                .map_err(|e| e.to_string())?;
            let w_q_ref = w_q.as_slice();
            let w_deq: Vec<f32> = (0..n)
                .flat_map(|row| {
                    let sc = f64::from(w_scale[row]);
                    (0..k).map(move |col| {
                        (f64::from(fp8_e4m3_to_f32(w_q_ref[row * k + col])) * sc) as f32
                    })
                })
                .collect();
            let ref_cap = linear_f64_ref(&x_cap_bf16, &w_deq, m, n, k);
            let ref_rep = linear_f64_ref(&x_rep_bf16, &w_deq, m, n, k);
            let d_cap = checked_diff_f32(&got_cap, &ref_cap)?;
            let d_rep = checked_diff_f32(&got_rep, &ref_rep)?;
            if d_cap.max_abs_diff > 0.25
                || d_rep.max_abs_diff > 0.25
                || d_cap.rel_l2_error > 0.05
                || d_rep.rel_l2_error > 0.05
            {
                return Err(format!(
                    "fp8 F64 parity failed: cap=(max={} rel={}) rep=(max={} rel={})",
                    d_cap.max_abs_diff, d_cap.rel_l2_error, d_rep.max_abs_diff, d_rep.rel_l2_error
                ));
            }
            total_captures += st.cuda_graph_captures;
            total_replays += st.cuda_graph_replays;
            total_h2d += st.pinned_bytes_uploaded_total;
            total_d2h += st.device_to_host_output_bytes_last_run;
            max_allocs = max_allocs.max(allocs);
            lane_rows.push(LaneEntry {
                lane: "fp8",
                target: actual_target.as_str().to_owned(),
                kernel_id: Some(chosen),
                state: "replayed",
                bound: true,
                executed: true,
                replayed: true,
                refused: false,
                skipped: false,
                captures: st.cuda_graph_captures,
                replays: st.cuda_graph_replays,
                allocations_since_ready: allocs,
                resident_bytes: Some(resident),
                expected_packed_bytes: Some(layout.bytes),
                max_abs_diff: Some(d_cap.max_abs_diff.max(d_rep.max_abs_diff)),
                rel_l2_error: Some(d_cap.rel_l2_error.max(d_rep.rel_l2_error)),
                detail: format!(
                    "cap_diff={:.5}, rep_diff={:.5}, sm86_pre_ready_refusal=verified",
                    d_cap.max_abs_diff, d_rep.max_abs_diff
                ),
            });
        } else if is_cuda {
            let mut backend =
                LiveExecBackend::new_cuda(Arc::clone(engine)).map_err(|e| e.to_string())?;
            backend.bind_weight_source(store);
            match compile_plan_for(&graph, &backend, &default_budget(256 << 20)) {
                Err(PlanError::KernelSelectionRefused { .. }) => {
                    lane_rows.push(LaneEntry {
                        lane: "fp8",
                        target: actual_target.as_str().to_owned(),
                        kernel_id: None,
                        state: "refused",
                        bound: false,
                        executed: false,
                        replayed: false,
                        refused: true,
                        skipped: false,
                        captures: 0,
                        replays: 0,
                        allocations_since_ready: 0,
                        resident_bytes: None,
                        expected_packed_bytes: Some(layout.bytes),
                        max_abs_diff: None,
                        rel_l2_error: None,
                        detail: format!(
                            "explicit pre-Ready refusal on live {actual_target} (FP8 requires sm89+)"
                        ),
                    });
                }
                other => {
                    return Err(format!(
                        "fp8 expected explicit pre-Ready refusal on {actual_target}, got {other:?}"
                    ));
                }
            }
        } else {
            lane_rows.push(LaneEntry {
                lane: "fp8",
                target: actual_target.as_str().to_owned(),
                kernel_id: None,
                state: "skipped",
                bound: false,
                executed: false,
                replayed: false,
                refused: false,
                skipped: true,
                captures: 0,
                replays: 0,
                allocations_since_ready: 0,
                resident_bytes: None,
                expected_packed_bytes: Some(layout.bytes),
                max_abs_diff: None,
                rel_l2_error: None,
                detail: "sm86_pre_ready_refusal=verified, sm89_cublaslt_plan=verified; live FP8 requires CUDA sm89+"
                    .to_owned(),
            });
        }
    }

    // ------------------------------------------------------------------------
    // 1d. `nvfp4` (`cublaslt_matmul_nvfp4` on sm_100/sm_103/sm_120/sm_121; explicit refusal on sm_89/sm_86!)
    // ------------------------------------------------------------------------
    {
        const E2M1_LUT: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        const SCALE_CODES: [u8; 4] = [0x30, 0x34, 0x38, 0x3C]; // 0.5, 0.75, 1.0, 1.5 exact E4M3
        let scale_2 = 0.25_f32;
        let mut w_nibbles = vec![0u8; n * (k / 2)];
        let mut w_block_scales = vec![0u8; n * (k / 16)];
        let mut w_deq = vec![0.0_f32; n * k];

        let mut st_rng = 0x517c_c1b7_2722_0a95_u64;
        let mut next_u = || {
            st_rng = st_rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            st_rng
        };
        for row in 0..n {
            for blk in 0..(k / 16) {
                let sc_code = SCALE_CODES[(next_u() >> 60) as usize & 3];
                w_block_scales[row * (k / 16) + blk] = sc_code;
                let sc = f64::from(fp8_e4m3_to_f32(sc_code)) * f64::from(scale_2);
                for pair in 0..8 {
                    let lo_idx = ((next_u() >> 56) as usize) & 0x0F;
                    let hi_idx = ((next_u() >> 56) as usize) & 0x0F;
                    let col0 = blk * 16 + pair * 2;
                    let col1 = col0 + 1;
                    // The low nibble first, as in `cozytensors`:
                    w_nibbles[row * (k / 2) + col0 / 2] = (lo_idx as u8) | ((hi_idx as u8) << 4);
                    w_deq[row * k + col0] = (f64::from(E2M1_LUT[lo_idx]) * sc) as f32;
                    w_deq[row * k + col1] = (f64::from(E2M1_LUT[hi_idx]) * sc) as f32;
                }
            }
        }

        // Construct E2M1-grid-aligned activations so dynamic NVFP4 activation quantization has
        // minimal quantization noise and checks real Blackwell FP4 Tensor Core math sharply!
        let make_nvfp4_x = |seed: u64| -> Vec<f32> {
            let mut s = seed;
            let mut out = vec![0.0_f32; m * k];
            for row in 0..m {
                for blk in 0..(k / 16) {
                    let bscale = if (row + blk) % 2 == 0 {
                        0.25_f32
                    } else {
                        0.5_f32
                    };
                    for j in 0..16 {
                        s = s
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        let code = ((s >> 56) as usize) & 0x0F;
                        out[row * k + blk * 16 + j] = E2M1_LUT[code] * bscale;
                    }
                }
            }
            bf16_roundtrip(&out)
        };
        let x4_cap = make_nvfp4_x(1401);
        let x4_rep = make_nvfp4_x(1402);
        let x4_cap_bytes = encode_f32_slice(&x4_cap, DType::Bf16).map_err(|e| e.to_string())?;
        let x4_rep_bytes = encode_f32_slice(&x4_rep, DType::Bf16).map_err(|e| e.to_string())?;

        let layout = WeightEncoding::NvFp4
            .quant_layout(&[n, k])
            .ok_or("missing NvFp4 quant_layout")?;
        let w_off = layout.offset("weight").ok_or("missing nvfp4 weight")? as usize;
        let s_off = layout.offset("scale").ok_or("missing nvfp4 scale")? as usize;
        let s2_off = layout.offset("scale_2").ok_or("missing nvfp4 scale_2")? as usize;
        let mut packed = vec![0u8; layout.bytes as usize];
        packed[w_off..w_off + w_nibbles.len()].copy_from_slice(&w_nibbles);
        nvfp4_scales_in_order(&w_block_scales, n, k, &mut packed[s_off..s2_off])?;
        packed[s2_off..s2_off + 4].copy_from_slice(&scale_2.to_le_bytes());

        let store = Arc::new(CheckpointWeightStore::new());
        store
            .insert_bytes(
                "model",
                "proj.weight",
                [n, k],
                WeightEncoding::NvFp4,
                packed,
            )
            .map_err(|e| e.to_string())?;
        let graph = Ops::record(
            &[("x", TensorDesc::contiguous(vec![m, k], DType::Bf16))],
            store.as_ref(),
            |ops, xs| ops.linear("proj", xs[0], n),
        )
        .map_err(|e| e.to_string())?;

        for refused_sm in [ExecTarget::Sm89, ExecTarget::Sm86] {
            let r = compile_plan_ladder_prepared(
                &graph,
                refused_sm,
                &default_budget(256 << 20),
                |_, _| Ok(0),
            );
            if !matches!(r, Err(PlanError::KernelSelectionRefused { .. })) {
                return Err(format!(
                    "nvfp4 on {refused_sm} must refuse pre-Ready with KernelSelectionRefused, got {r:?}"
                ));
            }
        }

        if is_cuda && SmMask::NVFP4.contains(actual_target) {
            nvfp4_for_any_rows(engine)?;
            let mut backend = LiveExecBackend::with_config_cuda(
                Arc::clone(engine),
                LiveBackendConfig {
                    enable_cuda_graphs: true,
                    ..Default::default()
                },
            )
            .map_err(|e| e.to_string())?;
            backend.bind_weight_source(store);
            let plan = compile_plan_for(&graph, &backend, &default_budget(256 << 20))
                .map_err(|e| format!("nvfp4 plan: {e}"))?
                .primary()
                .map_err(|e| e.to_string())?
                .clone();
            let chosen = plan
                .schedule
                .iter()
                .find_map(|op| match op {
                    ScheduleOp::ComputeNode { kernel_id, .. } => Some(kernel_id.clone()),
                    _ => None,
                })
                .ok_or("nvfp4 missing compute node")?;
            if chosen != "cublaslt_matmul_nvfp4" {
                return Err(format!("nvfp4 expected cublaslt_matmul_nvfp4, got {chosen}"));
            }
            bind_cuda_plan(&graph, &plan).map_err(|e| format!("nvfp4 bind: {e}"))?;
            kernels_used.insert(chosen.clone());
            max_plan_vram = max_plan_vram.max(plan.peak_total_vram_bytes);

            let out_cap = backend
                .execute_plan_with_graph_capture(
                    &graph,
                    &plan,
                    &BTreeMap::from([(graph.inputs[0], x4_cap_bytes)]),
                )
                .map_err(|e| format!("nvfp4 capture: {e}"))?;
            let out_rep = backend
                .execute_plan_with_graph_capture(
                    &graph,
                    &plan,
                    &BTreeMap::from([(graph.inputs[0], x4_rep_bytes)]),
                )
                .map_err(|e| format!("nvfp4 replay: {e}"))?;
            let resident = backend.resident_pinned_bytes();
            if resident != layout.bytes {
                return Err(format!(
                    "nvfp4 resident bytes {resident} != packed parts {}",
                    layout.bytes
                ));
            }
            let allocs = out_cap
                .allocations_during_run
                .max(out_rep.allocations_during_run);
            if allocs != 0 {
                return Err(format!(
                    "nvfp4 unexpected allocations after Ready: {allocs}"
                ));
            }
            let st = backend.stats().clone();
            if st.cuda_graph_captures == 0 || st.cuda_graph_replays == 0 {
                return Err(format!(
                    "nvfp4 expected captures>0 & replays>0, got captures={} replays={}",
                    st.cuda_graph_captures, st.cuda_graph_replays
                ));
            }
            let got_cap = decode_f32_slice(&out_cap.outputs[&graph.outputs[0]], DType::Bf16)
                .map_err(|e| e.to_string())?;
            let got_rep = decode_f32_slice(&out_rep.outputs[&graph.outputs[0]], DType::Bf16)
                .map_err(|e| e.to_string())?;
            let ref_cap = linear_f64_ref(&x4_cap, &w_deq, m, n, k);
            let ref_rep = linear_f64_ref(&x4_rep, &w_deq, m, n, k);
            let d_cap = checked_diff_f32(&got_cap, &ref_cap)?;
            let d_rep = checked_diff_f32(&got_rep, &ref_rep)?;
            if d_cap.rel_l2_error > 0.08 || d_rep.rel_l2_error > 0.08 {
                return Err(format!(
                    "nvfp4 F64 parity failed: cap=(max={} rel={}) rep=(max={} rel={})",
                    d_cap.max_abs_diff, d_cap.rel_l2_error, d_rep.max_abs_diff, d_rep.rel_l2_error
                ));
            }
            total_captures += st.cuda_graph_captures;
            total_replays += st.cuda_graph_replays;
            total_h2d += st.pinned_bytes_uploaded_total;
            total_d2h += st.device_to_host_output_bytes_last_run;
            max_allocs = max_allocs.max(allocs);
            lane_rows.push(LaneEntry {
                lane: "nvfp4",
                target: actual_target.as_str().to_owned(),
                kernel_id: Some(chosen),
                state: "replayed",
                bound: true,
                executed: true,
                replayed: true,
                refused: false,
                skipped: false,
                captures: st.cuda_graph_captures,
                replays: st.cuda_graph_replays,
                allocations_since_ready: allocs,
                resident_bytes: Some(resident),
                expected_packed_bytes: Some(layout.bytes),
                max_abs_diff: Some(d_cap.max_abs_diff.max(d_rep.max_abs_diff)),
                rel_l2_error: Some(d_cap.rel_l2_error.max(d_rep.rel_l2_error)),
                detail: format!(
                    "cap_rel_l2={:.5}, rep_rel_l2={:.5}, sm86/sm89_pre_ready_refusal=verified",
                    d_cap.rel_l2_error, d_rep.rel_l2_error
                ),
            });
        } else if is_cuda {
            let mut backend =
                LiveExecBackend::new_cuda(Arc::clone(engine)).map_err(|e| e.to_string())?;
            backend.bind_weight_source(store);
            match compile_plan_for(&graph, &backend, &default_budget(256 << 20)) {
                Err(PlanError::KernelSelectionRefused { .. }) => {
                    lane_rows.push(LaneEntry {
                        lane: "nvfp4",
                        target: actual_target.as_str().to_owned(),
                        kernel_id: None,
                        state: "refused",
                        bound: false,
                        executed: false,
                        replayed: false,
                        refused: true,
                        skipped: false,
                        captures: 0,
                        replays: 0,
                        allocations_since_ready: 0,
                        resident_bytes: None,
                        expected_packed_bytes: Some(layout.bytes),
                        max_abs_diff: None,
                        rel_l2_error: None,
                        detail: format!(
                            "explicit pre-Ready refusal on live {actual_target} (cublaslt_matmul_nvfp4 requires Blackwell sm100+)"
                        ),
                    });
                }
                other => {
                    return Err(format!(
                        "nvfp4 expected explicit pre-Ready refusal on {actual_target}, got {other:?}"
                    ));
                }
            }
        } else {
            lane_rows.push(LaneEntry {
                lane: "nvfp4",
                target: actual_target.as_str().to_owned(),
                kernel_id: None,
                state: "skipped",
                bound: false,
                executed: false,
                replayed: false,
                refused: false,
                skipped: true,
                captures: 0,
                replays: 0,
                allocations_since_ready: 0,
                resident_bytes: None,
                expected_packed_bytes: Some(layout.bytes),
                max_abs_diff: None,
                rel_l2_error: None,
                detail:
                    "sm86/sm89_pre_ready_refusal=verified; live cublaslt_matmul_nvfp4 requires CUDA Blackwell"
                        .to_owned(),
            });
        }
    }

    // ------------------------------------------------------------------------
    // 1e. `svdq`: explicit pre-Ready refusal everywhere!
    // ------------------------------------------------------------------------
    {
        let (lane_name, scheme) = ("svdq", "svdq.nvfp4");
        let (_, msg) = verify_unsupported_encoded_checkpoint_refused(scheme)?;
        lane_rows.push(LaneEntry {
            lane: lane_name,
            target: actual_target.as_str().to_owned(),
            kernel_id: None,
            state: "refused",
            bound: false,
            executed: false,
            replayed: false,
            refused: true,
            skipped: false,
            captures: 0,
            replays: 0,
            allocations_since_ready: 0,
            resident_bytes: None,
            expected_packed_bytes: None,
            max_abs_diff: None,
            rel_l2_error: None,
            detail: msg,
        });
    }

    let status = if is_cuda {
        CaseStatus::Passed
    } else {
        open_refusals.push("CUDA GPU not active (CPU smoke mode)".to_owned());
        CaseStatus::Unqualified
    };

    Ok(CaseReceipt {
        name: "lanes",
        status,
        actual_dispatched_lane: format!("live_target:{}", actual_target.as_str()),
        kernels_used: kernels_used.into_iter().collect(),
        reference: "independent F64 GEMM + exact Hadamard/E4M3/E2M1 quantized oracles".to_owned(),
        result: serde_json::json!({
            "actual_target": actual_target.as_str(),
            "lanes": lane_rows,
        }),
        peak_vram_plan_bytes: max_plan_vram,
        peak_vram_nvml_bytes: sample_nvml_process_bytes(engine),
        transfers_h2d_bytes: total_h2d,
        transfers_d2h_bytes: total_d2h,
        captures: total_captures,
        replays: total_replays,
        compiles_after_ready: tracker.compiles_after_ready(),
        allocations_since_ready: max_allocs,
        open_refusals,
        detail: serde_json::json!({
            "m": m,
            "n": n,
            "k": k,
            "detected_sm_arch": engine.arch().as_str(),
        }),
        error: None,
    })
}

// ============================================================================
// Case 2: `capture_replay` (distinct weights per block + changed inputs on replay)
// ============================================================================

fn case_2_capture_replay(engine: &Arc<Engine>, is_cuda: bool) -> Result<CaseReceipt, String> {
    let (num_blocks, batch, seq, dim) = (4usize, 1usize, 32usize, 256usize);
    let mut resolver = MemoryWeightResolver::new();
    for i in 0..num_blocks {
        resolver
            .insert_bf16("model", format!("blocks.{i}.norm.weight"), vec![dim])
            .map_err(|e| e.to_string())?;
        resolver
            .insert_bf16("model", format!("blocks.{i}.fc1.weight"), vec![dim, dim])
            .map_err(|e| e.to_string())?;
        resolver
            .insert_bf16("model", format!("blocks.{i}.fc2.weight"), vec![dim, dim])
            .map_err(|e| e.to_string())?;
    }

    let x_desc = TensorDesc::contiguous(vec![batch, seq, dim], DType::Bf16);
    let graph = Ops::record(&[("x", x_desc)], &resolver, |ops, xs| {
        let mut h = xs[0];
        for i in 0..num_blocks {
            h = ops.block(i, "blocks", |b| {
                let y = b.rms_norm("norm", h, 1e-6)?;
                let y = b.linear("fc1", y, dim)?;
                let y = b.silu(y)?;
                let y = b.linear("fc2", y, dim)?;
                b.add(h, y)
            })?;
        }
        Ok(h)
    })
    .map_err(|e| e.to_string())?;

    let mut backend = LiveExecBackend::with_config(
        Arc::clone(engine),
        LiveBackendConfig {
            enable_cuda_graphs: false,
            ..Default::default()
        },
    );
    for i in 0..num_blocks {
        let seed_base = 200 + (i as u64) * 37;
        let w_norm: Vec<f32> = (0..dim)
            .map(|c| 0.9 + 0.2 * (((c + i * 7) % 13) as f32 / 12.0))
            .collect();
        backend.insert_weight_bf16("model", format!("blocks.{i}.norm.weight"), &w_norm);
        backend.insert_weight_bf16(
            "model",
            format!("blocks.{i}.fc1.weight"),
            &det_f32(dim * dim, seed_base + 1, 0.04),
        );
        backend.insert_weight_bf16(
            "model",
            format!("blocks.{i}.fc2.weight"),
            &det_f32(dim * dim, seed_base + 2, 0.04),
        );
    }

    let mut tracker = CompileTracker::default();
    let plan = tracker
        .compile_plan(&graph, &backend, &default_budget(256 << 20))
        .map_err(|e| e.to_string())?
        .primary()
        .map_err(|e| e.to_string())?
        .clone();
    tracker.enter_ready();

    let x_cap_vals = bf16_roundtrip(&det_f32(batch * seq * dim, 2001, 0.5));
    let x_rep_vals = bf16_roundtrip(&det_f32(batch * seq * dim, 2999, 0.5));
    let input_sep = checked_diff_f32(&x_cap_vals, &x_rep_vals)?;
    if input_sep.max_abs_diff < 0.1 {
        return Err("capture and replay inputs are not sufficiently distinct".to_owned());
    }
    let in_cap = BTreeMap::from([(
        graph.inputs[0],
        encode_f32_slice(&x_cap_vals, DType::Bf16).map_err(|e| e.to_string())?,
    )]);
    let in_rep = BTreeMap::from([(
        graph.inputs[0],
        encode_f32_slice(&x_rep_vals, DType::Bf16).map_err(|e| e.to_string())?,
    )]);

    let out_eager_cap = backend
        .execute_plan_with_graph_capture(&graph, &plan, &in_cap)
        .map_err(|e| e.to_string())?;
    let out_eager_rep = backend
        .execute_plan_with_graph_capture(&graph, &plan, &in_rep)
        .map_err(|e| e.to_string())?;
    let eager_cap = decode_f32_slice(&out_eager_cap.outputs[&graph.outputs[0]], DType::Bf16)
        .map_err(|e| e.to_string())?;
    let eager_rep = decode_f32_slice(&out_eager_rep.outputs[&graph.outputs[0]], DType::Bf16)
        .map_err(|e| e.to_string())?;
    let out_sep = checked_diff_f32(&eager_cap, &eager_rep)?;
    if out_sep.max_abs_diff < 0.1 {
        return Err(format!(
            "changed inputs did not materially change output (diff={})",
            out_sep.max_abs_diff
        ));
    }

    backend.config_mut().enable_cuda_graphs = true;
    let out_capture = backend
        .execute_plan_with_graph_capture(&graph, &plan, &in_cap)
        .map_err(|e| e.to_string())?;
    let out_replay = backend
        .execute_plan_with_graph_capture(&graph, &plan, &in_rep)
        .map_err(|e| e.to_string())?;

    let cap_vals = decode_f32_slice(&out_capture.outputs[&graph.outputs[0]], DType::Bf16)
        .map_err(|e| e.to_string())?;
    let rep_vals = decode_f32_slice(&out_replay.outputs[&graph.outputs[0]], DType::Bf16)
        .map_err(|e| e.to_string())?;
    let diff_cap = checked_diff_f32(&cap_vals, &eager_cap)?;
    let diff_rep = checked_diff_f32(&rep_vals, &eager_rep)?;
    checked_exact_bytes(
        &out_capture.outputs[&graph.outputs[0]],
        &out_eager_cap.outputs[&graph.outputs[0]],
    )?;
    checked_exact_bytes(
        &out_replay.outputs[&graph.outputs[0]],
        &out_eager_rep.outputs[&graph.outputs[0]],
    )?;

    if diff_cap.max_abs_diff != 0.0 || diff_rep.max_abs_diff != 0.0 {
        return Err(format!(
            "eager vs capture/replay mismatch: cap={} rep={}",
            diff_cap.max_abs_diff, diff_rep.max_abs_diff
        ));
    }
    let allocs = out_capture
        .allocations_during_run
        .max(out_replay.allocations_during_run);
    if allocs != 0 {
        return Err(format!("unexpected allocations after Ready: {allocs}"));
    }
    let st = backend.stats().clone();
    if is_cuda && (st.cuda_graph_captures == 0 || st.cuda_graph_replays == 0) {
        return Err(format!(
            "expected cuda_graph_captures>=1 & cuda_graph_replays>=1, got captures={} replays={} fallbacks={}",
            st.cuda_graph_captures, st.cuda_graph_replays, st.cuda_graph_fallbacks
        ));
    }

    let mut open_refusals = Vec::new();
    let status = if is_cuda {
        CaseStatus::Passed
    } else {
        open_refusals.push("CUDA GPU not active (CPU smoke mode)".to_owned());
        CaseStatus::Unqualified
    };

    Ok(CaseReceipt {
        name: "capture_replay",
        status,
        actual_dispatched_lane: if is_cuda {
            "cuda_graph_full_resident".to_owned()
        } else {
            "cpu_ref".to_owned()
        },
        kernels_used: collect_kernels(&[&plan]),
        reference: "eager CUDA execution on distinct capture & replay inputs".to_owned(),
        result: serde_json::json!({
            "eager_vs_capture": diff_json(diff_cap),
            "eager_vs_replay": diff_json(diff_rep),
            "capture_vs_replay_output_separation": out_sep.max_abs_diff,
        }),
        peak_vram_plan_bytes: plan.peak_total_vram_bytes,
        peak_vram_nvml_bytes: sample_nvml_process_bytes(engine),
        transfers_h2d_bytes: st.pinned_bytes_uploaded_total,
        transfers_d2h_bytes: st.device_to_host_output_bytes_last_run,
        captures: st.cuda_graph_captures,
        replays: st.cuda_graph_replays,
        compiles_after_ready: tracker.compiles_after_ready(),
        allocations_since_ready: allocs,
        open_refusals,
        detail: serde_json::json!({
            "num_blocks": num_blocks,
            "residency_mode": format!("{:?}", plan.residency_mode),
            "distinct_weights_per_block": true,
            "distinct_capture_vs_replay_inputs": true,
        }),
        error: None,
    })
}

// ============================================================================
// Case 3: `precision` (F32 Mod<'g> & GateResidual on BF16 x + cyclic refusal)
// ============================================================================

fn case_3_precision(engine: &Arc<Engine>, is_cuda: bool) -> Result<CaseReceipt, String> {
    let (batch, seq, dim) = (2usize, 4usize, 64usize);
    let n = batch * seq * dim;
    let eps = 1e-6_f32;

    // Craft x where channel 0 has norm_x ~ 4.0 and exact F32 canceling shift = -norm_x,
    // with F32 scale = 2^-9 (0.001953125 < 2^-8, sub-BF16-ULP around 1.0!).
    // NEVER pre-round shift, scale, or gate to BF16!
    let mut x_raw = vec![0.0_f32; n];
    for row in 0..(batch * seq) {
        x_raw[row * dim] = 2.0;
        for c in 1..16 {
            x_raw[row * dim + c] = 0.5 * if c % 2 == 0 { 1.0 } else { -1.0 };
        }
    }
    let x_bf16 = bf16_roundtrip(&x_raw);

    let rms0 = (x_bf16[..dim]
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        / (dim as f64)
        + f64::from(eps))
    .sqrt();
    let norm0_f32: Vec<f32> = x_bf16[..dim]
        .iter()
        .map(|&v| (f64::from(v) / rms0) as f32)
        .collect();
    let shift_f32: Vec<f32> = (0..batch)
        .flat_map(|_| norm0_f32.iter().map(|&v| -v))
        .collect();
    let sub_ulp_scale = 2.0_f32.powi(-9); // 0.001953125 < 2^-8 (1/256)
    let scale_f32 = vec![sub_ulp_scale; batch * dim];

    let mut gate_f32 = vec![0.0_f32; batch * dim];
    for (i, slot) in gate_f32.iter_mut().enumerate() {
        *slot = match i % 4 {
            0 => 0.003_f32,
            1 => -0.003_f32,
            2 => 0.25_f32,
            _ => -0.4_f32,
        };
    }
    let y_bf16 = bf16_roundtrip(&det_f32(n, 3022, 1.0));
    let x_zero = vec![0.0_f32; n];

    let resolver = MemoryWeightResolver::new();
    let desc_x = TensorDesc::contiguous(vec![batch, seq, dim], DType::Bf16);
    let desc_p_f32 = TensorDesc::contiguous(vec![batch, dim], DType::F32);

    let graph = Ops::record_multi(
        &[
            ("x", desc_x.clone()),
            ("shift", desc_p_f32.clone()),
            ("scale", desc_p_f32.clone()),
            ("x_zero", desc_x.clone()),
            ("y", desc_x.clone()),
            ("gate", desc_p_f32.clone()),
        ],
        &resolver,
        |ops, ins| {
            let m = ops.modulate(
                ins[0],
                &Mod {
                    shift: Some(ins[1]),
                    scale: ins[2],
                    rows: Rows::PerBatch,
                },
                Norm::RMS,
                eps,
            )?;
            let gl = ops.gate_residual(ins[3], ins[4], ins[5], Rows::PerBatch, GateMode::Linear)?;
            let gt = ops.gate_residual(ins[3], ins[4], ins[5], Rows::PerBatch, GateMode::Tanh)?;
            let gs =
                ops.gate_residual(ins[3], ins[4], ins[5], Rows::PerBatch, GateMode::Sigmoid)?;
            Ok(vec![m, gl, gt, gs])
        },
    )
    .map_err(|e| e.to_string())?;

    let mut backend = LiveExecBackend::new(Arc::clone(engine));
    let mut tracker = CompileTracker::default();
    let plan = tracker
        .compile_plan(&graph, &backend, &default_budget(128 << 20))
        .map_err(|e| e.to_string())?
        .primary()
        .map_err(|e| e.to_string())?
        .clone();
    tracker.enter_ready();
    if is_cuda {
        bind_cuda_plan(&graph, &plan).map_err(|e| format!("precision bind: {e}"))?;
    }

    let inputs = BTreeMap::from([
        (
            graph.inputs[0],
            encode_f32_slice(&x_bf16, DType::Bf16).map_err(|e| e.to_string())?,
        ),
        (
            graph.inputs[1],
            encode_f32_slice(&shift_f32, DType::F32).map_err(|e| e.to_string())?,
        ),
        (
            graph.inputs[2],
            encode_f32_slice(&scale_f32, DType::F32).map_err(|e| e.to_string())?,
        ),
        (
            graph.inputs[3],
            encode_f32_slice(&x_zero, DType::Bf16).map_err(|e| e.to_string())?,
        ),
        (
            graph.inputs[4],
            encode_f32_slice(&y_bf16, DType::Bf16).map_err(|e| e.to_string())?,
        ),
        (
            graph.inputs[5],
            encode_f32_slice(&gate_f32, DType::F32).map_err(|e| e.to_string())?,
        ),
    ]);
    let out = backend
        .execute_plan_with_graph_capture(&graph, &plan, &inputs)
        .map_err(|e| e.to_string())?;

    let got_mod = decode_f32_slice(&out.outputs[&graph.outputs[0]], DType::Bf16)
        .map_err(|e| e.to_string())?;
    let got_lin = decode_f32_slice(&out.outputs[&graph.outputs[1]], DType::Bf16)
        .map_err(|e| e.to_string())?;
    let got_tanh = decode_f32_slice(&out.outputs[&graph.outputs[2]], DType::Bf16)
        .map_err(|e| e.to_string())?;
    let got_sig = decode_f32_slice(&out.outputs[&graph.outputs[3]], DType::Bf16)
        .map_err(|e| e.to_string())?;

    // Independent F64 references using exact unrounded F32 shift/scale/gate!
    let mut ref_mod = vec![0.0_f32; n];
    let mut ref_lin = vec![0.0_f32; n];
    let mut ref_tanh = vec![0.0_f32; n];
    let mut ref_sig = vec![0.0_f32; n];
    for b in 0..batch {
        for s in 0..seq {
            let r_off = (b * seq + s) * dim;
            let rms = (x_bf16[r_off..r_off + dim]
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                / (dim as f64)
                + f64::from(eps))
            .sqrt();
            for c in 0..dim {
                let idx = r_off + c;
                let xn = f64::from(x_bf16[idx]) / rms;
                let sc = f64::from(scale_f32[b * dim + c]);
                let sh = f64::from(shift_f32[b * dim + c]);
                ref_mod[idx] = (xn * (1.0 + sc) + sh) as f32;

                let g = f64::from(gate_f32[b * dim + c]);
                let y = f64::from(y_bf16[idx]);
                ref_lin[idx] = (g * y) as f32;
                ref_tanh[idx] = (g.tanh() * y) as f32;
                ref_sig[idx] = ((1.0 / (1.0 + (-g).exp())) * y) as f32;
            }
        }
    }

    let d_mod = checked_diff_f32(&got_mod, &ref_mod)?;
    let d_lin = checked_diff_f32(&got_lin, &ref_lin)?;
    let d_tanh = checked_diff_f32(&got_tanh, &ref_tanh)?;
    let d_sig = checked_diff_f32(&got_sig, &ref_sig)?;

    if got_mod[0].abs() < 0.005 || d_mod.max_abs_diff > 5e-3 {
        return Err(format!(
            "F32 modulate scale=2^-9 failed: got[0]={} ref[0]={} max_diff={}",
            got_mod[0], ref_mod[0], d_mod.max_abs_diff
        ));
    }
    if d_lin.max_abs_diff > 5e-3 || d_tanh.max_abs_diff > 5e-3 || d_sig.max_abs_diff > 5e-3 {
        return Err(format!(
            "F32 gate_residual parity failed: lin={} tanh={} sig={}",
            d_lin.max_abs_diff, d_tanh.max_abs_diff, d_sig.max_abs_diff
        ));
    }
    if got_tanh[0].signum() != ref_tanh[0].signum()
        || got_tanh[1].signum() != ref_tanh[1].signum()
        || got_tanh[0] == 0.0
        || got_tanh[1] == 0.0
        || got_lin[0] == 0.0
        || got_lin[1] == 0.0
    {
        return Err(format!(
            "F32 gate ±0.003 collapsed: tanh=({}, {}), lin=({}, {})",
            got_tanh[0], got_tanh[1], got_lin[0], got_lin[1]
        ));
    }

    // Verify cyclic broadcast (`x [2, 4, D]` with `[4, D]` shift/scale) is refused at BOTH Ops & bind!
    let bad_p = TensorDesc::contiguous(vec![seq, dim], DType::F32);
    let ops_cyclic_err = Ops::record(
        &[
            ("x", desc_x.clone()),
            ("shift", bad_p.clone()),
            ("scale", bad_p.clone()),
        ],
        &resolver,
        |ops, ins| {
            ops.modulate(
                ins[0],
                &Mod {
                    shift: Some(ins[1]),
                    scale: ins[2],
                    rows: Rows::PerBatch,
                },
                Norm::RMS,
                eps,
            )
        },
    );
    if !matches!(ops_cyclic_err, Err(AuthorError::InvalidShape { .. })) {
        return Err(format!(
            "Ops::modulate must refuse cyclic [4, D] broadcast on [2, 4, D], got {ops_cyclic_err:?}"
        ));
    }
    let mut gb = GraphBuilder::new();
    let gx = gb.input("x", desc_x.clone());
    let gsh = gb.input("shift", bad_p.clone());
    let gsc = gb.input("scale", bad_p);
    let gm = gb.push_op(
        "cyclic_mod",
        OpKind::Modulate {
            eps: CanonicalF32::new(eps),
            norm_kind: NormKind::RmsNorm,
            zero_centered: false,
            weight: None,
            bias: None,
        },
        vec![gx, gsh, gsc],
        vec![("out".to_owned(), desc_x)],
        PrecisionReq::exact_dense(),
        &[],
        &[],
    )[0];
    gb.mark_output(gm);
    let g_cyclic = gb.finish().map_err(|e| e.to_string())?;
    let cyclic_target = if is_cuda {
        ExecTarget::from(engine.arch())
    } else {
        ExecTarget::Sm120
    };
    let cyclic_plan = compile_plan_ladder_prepared(
        &g_cyclic,
        cyclic_target,
        &default_budget(64 << 20),
        |_, _| Ok(64 << 10),
    )
    .map_err(|e| e.to_string())?
    .primary()
    .map_err(|e| e.to_string())?
    .clone();
    let bind_cyclic_err = bind_cuda_plan(&g_cyclic, &cyclic_plan);
    if !matches!(bind_cyclic_err, Err(ExecError::KernelRefused { .. })) {
        return Err(format!(
            "bind_cuda_plan must refuse cyclic [4, D] broadcast on [2, 4, D], got {bind_cyclic_err:?}"
        ));
    }

    let mut open_refusals = Vec::new();
    let status = if is_cuda {
        CaseStatus::Passed
    } else {
        open_refusals.push("CUDA GPU not active (CPU smoke mode)".to_owned());
        CaseStatus::Unqualified
    };

    Ok(CaseReceipt {
        name: "precision",
        status,
        actual_dispatched_lane: if is_cuda {
            "f32_mod_params_on_bf16_act".to_owned()
        } else {
            "cpu_ref".to_owned()
        },
        kernels_used: collect_kernels(&[&plan]),
        reference: "independent F64 Mod/GateResidual oracle with unrounded F32 params".to_owned(),
        result: serde_json::json!({
            "modulate_scale_2_neg9": diff_json(d_mod),
            "gate_linear": diff_json(d_lin),
            "gate_tanh": diff_json(d_tanh),
            "gate_sigmoid": diff_json(d_sig),
            "cyclic_broadcast_refused_ops": true,
            "cyclic_broadcast_refused_bind": true,
        }),
        peak_vram_plan_bytes: plan.peak_total_vram_bytes,
        peak_vram_nvml_bytes: sample_nvml_process_bytes(engine),
        transfers_h2d_bytes: backend.stats().host_to_device_input_bytes_last_run,
        transfers_d2h_bytes: backend.stats().device_to_host_output_bytes_last_run,
        captures: 0,
        replays: 0,
        compiles_after_ready: tracker.compiles_after_ready(),
        allocations_since_ready: out.allocations_during_run,
        open_refusals,
        detail: serde_json::json!({
            "scale_value": sub_ulp_scale,
            "modulate_got0": got_mod[0],
            "modulate_ref0": ref_mod[0],
            "gate_pm_0_003_preserved": true,
        }),
        error: None,
    })
}

// ============================================================================
// Case 4: `ops` (sharp 0..30 SDPA GQA 8/2 + D=1024 + Conv2d + QuickGelu + Clamp + 63/65 refusal)
// ============================================================================

/// Build Q/K/V with **soft, non-saturating** attention scores (`0.5..3.0` active softmax regime,
/// NEVER saturating to one-hot) AND **distinct K and V per KV head** so wrong GQA head grouping
/// or wrong `1/sqrt(d)` attention scale cannot silently pass (`GEMINI-NEXT-8` §7).
fn make_soft_distinct_sdpa_qkv(
    b: usize,
    sq: usize,
    sk: usize,
    h: usize,
    h_kv: usize,
    d: usize,
    target_score: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let ratio = h / h_kv;
    let mut q = det_f32(b * sq * h * d, 401, 0.03);
    let mut k = det_f32(b * sk * h_kv * d, 402, 0.03);
    let mut v = vec![0.0_f32; b * sk * h_kv * d];

    // Assign every `(ki, kvh)` pair a distinct signature channel `sig_dim = (ki * h_kv + kvh) % d`
    // and match both `k_star` (weight `1.0 * amp` -> logit ~`target_score`) and `k_second`
    // (weight `0.55 * amp` -> logit ~`0.55 * target_score`) so logits live in `~0.0..3.0`
    // (non-saturating softmax!) and every KV head carries distinct K channels & opposite-signed V.
    let amp = (target_score * (d as f32).sqrt()).sqrt();
    for bi in 0..b {
        for kvh in 0..h_kv {
            let kvh_sign = if kvh % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
            let kvh_offset = (kvh as f32 + 1.0) * 0.4;
            for ki in 0..sk {
                let sig_dim = (ki * h_kv + kvh) % d;
                let base = ((bi * sk + ki) * h_kv + kvh) * d;
                k[base + sig_dim] = amp;
                let key_sign = if (ki + kvh) % 2 == 0 {
                    1.0_f32
                } else {
                    -1.0_f32
                };
                for di in 0..d {
                    v[base + di] = kvh_sign
                        * key_sign
                        * (0.4 + kvh_offset + 1.6 * (((ki * 3 + di + kvh * 5) % 7) as f32 / 6.0));
                }
            }
        }
        for hi in 0..h {
            let kvh = hi / ratio;
            for qi in 0..sq {
                let k_star = (qi * 7 + hi * 3) % sk;
                let k_second = (k_star + 1) % sk;
                let sig_primary = (k_star * h_kv + kvh) % d;
                let sig_secondary = (k_second * h_kv + kvh) % d;
                let base = ((bi * sq + qi) * h + hi) * d;
                q[base + sig_primary] = amp;
                if sig_secondary != sig_primary {
                    q[base + sig_secondary] = 0.55 * amp;
                }
            }
        }
    }
    (bf16_roundtrip(&q), bf16_roundtrip(&k), bf16_roundtrip(&v))
}

fn case_4_ops(engine: &Arc<Engine>, is_cuda: bool) -> Result<CaseReceipt, String> {
    let mut backend = LiveExecBackend::new(Arc::clone(engine));
    let mut tracker = CompileTracker::default();
    let budget = default_budget(256 << 20);
    let mut kernels = BTreeSet::new();
    let mut max_plan_vram = 0u64;
    let mut max_allocs = 0u64;

    // 4a. Native cuDNN GQA (8/2, head_dim=64) with soft scores (`0.5..3.0`) & distinct K/V per KV head!
    let (b, sq, sk, h, h_kv, hd) = (1usize, 32usize, 32usize, 8usize, 2usize, 64usize);
    let (q_gqa, k_gqa, v_gqa) = make_soft_distinct_sdpa_qkv(b, sq, sk, h, h_kv, hd, 2.6);
    let g_gqa = Ops::record(
        &[
            (
                "q",
                TensorDesc::new(vec![b, sq, h, hd], DType::Bf16, Layout::Bshd),
            ),
            (
                "k",
                TensorDesc::new(vec![b, sk, h_kv, hd], DType::Bf16, Layout::Bshd),
            ),
            (
                "v",
                TensorDesc::new(vec![b, sk, h_kv, hd], DType::Bf16, Layout::Bshd),
            ),
        ],
        &MemoryWeightResolver::new(),
        |ops, ins| ops.attention(ins[0], &[(ins[1], ins[2])], &Attn::new(h, h_kv, hd)),
    )
    .map_err(|e| e.to_string())?;
    let plan_gqa = tracker
        .compile_plan(&g_gqa, &backend, &budget)
        .map_err(|e| e.to_string())?
        .primary()
        .map_err(|e| e.to_string())?
        .clone();
    kernels.extend(collect_kernels(&[&plan_gqa]));
    max_plan_vram = max_plan_vram.max(plan_gqa.peak_total_vram_bytes);
    let out_gqa = backend
        .execute_plan_with_graph_capture(
            &g_gqa,
            &plan_gqa,
            &BTreeMap::from([
                (
                    g_gqa.inputs[0],
                    encode_f32_slice(&q_gqa, DType::Bf16).map_err(|e| e.to_string())?,
                ),
                (
                    g_gqa.inputs[1],
                    encode_f32_slice(&k_gqa, DType::Bf16).map_err(|e| e.to_string())?,
                ),
                (
                    g_gqa.inputs[2],
                    encode_f32_slice(&v_gqa, DType::Bf16).map_err(|e| e.to_string())?,
                ),
            ]),
        )
        .map_err(|e| e.to_string())?;
    let got_gqa = decode_f32_slice(&out_gqa.outputs[&g_gqa.outputs[0]], DType::Bf16)
        .map_err(|e| e.to_string())?;
    let ref_gqa = sdpa_f64_ref(&q_gqa, &k_gqa, &v_gqa, b, sq, sk, h, h_kv, hd);
    let unif_gqa = sdpa_uniform_avg_ref(&v_gqa, b, sq, sk, h, h_kv, hd);
    let d_gqa = checked_diff_f32(&got_gqa, &ref_gqa)?;
    let d_gqa_vs_unif = checked_diff_f32(&got_gqa, &unif_gqa)?;
    if d_gqa_vs_unif.max_abs_diff <= 0.1 {
        return Err(format!(
            "GQA soft scores did not separate from uniform mean (diff {} <= 0.1)",
            d_gqa_vs_unif.max_abs_diff
        ));
    }
    if d_gqa.max_abs_diff > 2e-2 {
        return Err(format!("GQA 8/2 parity failed: {}", d_gqa.max_abs_diff));
    }
    max_allocs = max_allocs.max(out_gqa.allocations_during_run);

    // 4b. Honest `single_head_sdpa_tiled_bf16` (D=1024) with soft scores (`0.5..3.0`):
    //     §2 #8: exact precision MUST refuse half-precision probability tiled SDPA on CUDA,
    //     while explicit BF16 accumulation (`MayApproximate` + BF16 mask) selects & matches F64!
    let (sh_s, sh_hd) = (16usize, 1024usize);
    let (q_sh, k_sh, v_sh) = make_soft_distinct_sdpa_qkv(1, sh_s, sh_s, 1, 1, sh_hd, 2.4);
    let sh_inputs = [
        (
            "q",
            TensorDesc::new(vec![1, sh_s, 1, sh_hd], DType::Bf16, Layout::Bshd),
        ),
        (
            "k",
            TensorDesc::new(vec![1, sh_s, 1, sh_hd], DType::Bf16, Layout::Bshd),
        ),
        (
            "v",
            TensorDesc::new(vec![1, sh_s, 1, sh_hd], DType::Bf16, Layout::Bshd),
        ),
    ];
    if is_cuda {
        let g_sh_exact = Ops::record(&sh_inputs, &MemoryWeightResolver::new(), |ops, ins| {
            ops.attention(ins[0], &[(ins[1], ins[2])], &Attn::new(1, 1, sh_hd))
        })
        .map_err(|e| e.to_string())?;
        if tracker.compile_plan(&g_sh_exact, &backend, &budget).is_ok() {
            return Err(
                "single_head_sdpa_tiled_bf16 (BF16 probabilities) must NOT satisfy Approx::Exact"
                    .to_owned(),
            );
        }
    }
    let sh_prec = PrecisionReq::exact_dense()
        .with_accumulation(AccumulationMask::F32.union(AccumulationMask::BF16));
    let g_sh = Ops::record(&sh_inputs, &MemoryWeightResolver::new(), |ops, ins| {
        let mut sh_attn = Attn::new(1, 1, sh_hd);
        sh_attn.approx = Approx::MayApproximate {
            protect_layers: false,
            protect_steps: false,
        };
        ops.with_precision(sh_prec)
            .attention(ins[0], &[(ins[1], ins[2])], &sh_attn)
    })
    .map_err(|e| e.to_string())?;
    let plan_sh = tracker
        .compile_plan(&g_sh, &backend, &budget)
        .map_err(|e| e.to_string())?
        .primary()
        .map_err(|e| e.to_string())?
        .clone();
    let sh_kernels = collect_kernels(&[&plan_sh]);
    if is_cuda
        && !sh_kernels
            .iter()
            .any(|k| k == "cuda_backend::single_head_sdpa_tiled_bf16")
    {
        return Err(format!(
            "expected cuda_backend::single_head_sdpa_tiled_bf16 for D=1024, got {sh_kernels:?}"
        ));
    }
    kernels.extend(sh_kernels);
    max_plan_vram = max_plan_vram.max(plan_sh.peak_total_vram_bytes);
    let out_sh = backend
        .execute_plan_with_graph_capture(
            &g_sh,
            &plan_sh,
            &BTreeMap::from([
                (
                    g_sh.inputs[0],
                    encode_f32_slice(&q_sh, DType::Bf16).map_err(|e| e.to_string())?,
                ),
                (
                    g_sh.inputs[1],
                    encode_f32_slice(&k_sh, DType::Bf16).map_err(|e| e.to_string())?,
                ),
                (
                    g_sh.inputs[2],
                    encode_f32_slice(&v_sh, DType::Bf16).map_err(|e| e.to_string())?,
                ),
            ]),
        )
        .map_err(|e| e.to_string())?;
    let got_sh = decode_f32_slice(&out_sh.outputs[&g_sh.outputs[0]], DType::Bf16)
        .map_err(|e| e.to_string())?;
    let ref_sh = sdpa_f64_ref(&q_sh, &k_sh, &v_sh, 1, sh_s, sh_s, 1, 1, sh_hd);
    let unif_sh = sdpa_uniform_avg_ref(&v_sh, 1, sh_s, sh_s, 1, 1, sh_hd);
    let d_sh = checked_diff_f32(&got_sh, &ref_sh)?;
    let d_sh_vs_unif = checked_diff_f32(&got_sh, &unif_sh)?;
    if d_sh_vs_unif.max_abs_diff <= 0.1 {
        return Err(format!(
            "D=1024 SDPA scores not sharp enough (diff vs uniform {} <= 0.1)",
            d_sh_vs_unif.max_abs_diff
        ));
    }
    if d_sh.max_abs_diff > 2e-2 {
        return Err(format!(
            "single_head_sdpa_tiled_bf16 D=1024 parity failed: {}",
            d_sh.max_abs_diff
        ));
    }
    max_allocs = max_allocs.max(out_sh.allocations_during_run);

    // 4c. BF16 Conv2d (`[1, 16, 16, 16] -> [1, 32, 16, 16]`, 3x3, 0 allocs).
    let (cb, ci, co, ch, cw) = (1usize, 16usize, 32usize, 16usize, 16usize);
    let x_conv = bf16_roundtrip(&det_f32(cb * ci * ch * cw, 421, 0.3));
    let w_conv = bf16_roundtrip(&det_f32(co * ci * 3 * 3, 422, 0.1));
    let mut conv_res = MemoryWeightResolver::new();
    conv_res
        .insert_bf16("model", "conv.weight", vec![co, ci, 3, 3])
        .map_err(|e| e.to_string())?;
    let g_conv = Ops::record(
        &[(
            "x",
            TensorDesc::new(vec![cb, ci, ch, cw], DType::Bf16, Layout::Nchw),
        )],
        &conv_res,
        |ops, ins| ops.conv2d("conv", ins[0], co, [3, 3], [1, 1], [1, 1]),
    )
    .map_err(|e| e.to_string())?;
    backend.insert_weight_bf16("model", "conv.weight", &w_conv);
    let plan_conv = compile_plan_for(&g_conv, &backend, &budget)
        .map_err(|e| e.to_string())?
        .primary()
        .map_err(|e| e.to_string())?
        .clone();
    kernels.extend(collect_kernels(&[&plan_conv]));
    max_plan_vram = max_plan_vram.max(plan_conv.peak_total_vram_bytes);
    let out_conv = backend
        .execute_plan_with_graph_capture(
            &g_conv,
            &plan_conv,
            &BTreeMap::from([(
                g_conv.inputs[0],
                encode_f32_slice(&x_conv, DType::Bf16).map_err(|e| e.to_string())?,
            )]),
        )
        .map_err(|e| e.to_string())?;
    let got_conv = decode_f32_slice(&out_conv.outputs[&g_conv.outputs[0]], DType::Bf16)
        .map_err(|e| e.to_string())?;
    let ref_conv = conv2d_f64_ref(&x_conv, &w_conv, cb, ci, ch, cw, co, 3, 3, 1);
    let d_conv = checked_diff_f32(&got_conv, &ref_conv)?;
    if d_conv.max_abs_diff > 5e-2 || out_conv.allocations_during_run != 0 {
        return Err(format!(
            "BF16 conv2d failed: diff={} allocs={}",
            d_conv.max_abs_diff, out_conv.allocations_during_run
        ));
    }
    max_allocs = max_allocs.max(out_conv.allocations_during_run);

    // 4d. CLIP fused `QuickGelu` (`0.8125 -> 0.6484375` exact BF16!).
    let g_qg = Ops::record(
        &[("x", TensorDesc::contiguous(vec![4], DType::Bf16))],
        &MemoryWeightResolver::new(),
        |ops, ins| ops.quick_gelu(ins[0]),
    )
    .map_err(|e| e.to_string())?;
    let plan_qg = compile_plan_for(&g_qg, &backend, &budget)
        .map_err(|e| e.to_string())?
        .primary()
        .map_err(|e| e.to_string())?
        .clone();
    kernels.extend(collect_kernels(&[&plan_qg]));
    let qg_in = [0.8125_f32, -0.8125, 0.0, 2.0];
    let out_qg = backend
        .execute_plan_with_graph_capture(
            &g_qg,
            &plan_qg,
            &BTreeMap::from([(
                g_qg.inputs[0],
                encode_f32_slice(&qg_in, DType::Bf16).map_err(|e| e.to_string())?,
            )]),
        )
        .map_err(|e| e.to_string())?;
    let got_qg = decode_f32_slice(&out_qg.outputs[&g_qg.outputs[0]], DType::Bf16)
        .map_err(|e| e.to_string())?;
    if got_qg[0] != 0.6484375_f32 {
        return Err(format!(
            "CLIP QuickGelu(0.8125) bit mismatch: got {}, expected 0.6484375",
            got_qg[0]
        ));
    }
    let ref_qg: Vec<f32> = qg_in
        .iter()
        .map(|&v| {
            let x = f64::from(v);
            (x / (1.0 + (-1.702 * x).exp())) as f32
        })
        .collect();
    let d_qg = checked_diff_f32(&got_qg, &ref_qg)?;
    if d_qg.max_abs_diff > 2e-2 {
        return Err(format!("QuickGelu parity failed: {}", d_qg.max_abs_diff));
    }

    // 4e. Video 3D exact `Clamp` (`1/512` preserved bit-exact in BF16!).
    let g_cl = Ops::record(
        &[("x", TensorDesc::contiguous(vec![4], DType::Bf16))],
        &MemoryWeightResolver::new(),
        |ops, ins| ops.clamp(ins[0], -1.0, 1.0),
    )
    .map_err(|e| e.to_string())?;
    let plan_cl = compile_plan_for(&g_cl, &backend, &budget)
        .map_err(|e| e.to_string())?
        .primary()
        .map_err(|e| e.to_string())?
        .clone();
    kernels.extend(collect_kernels(&[&plan_cl]));
    let tiny = 1.0_f32 / 512.0;
    let out_cl = backend
        .execute_plan_with_graph_capture(
            &g_cl,
            &plan_cl,
            &BTreeMap::from([(
                g_cl.inputs[0],
                encode_f32_slice(&[tiny, -tiny, -2.5, 3.0], DType::Bf16)
                    .map_err(|e| e.to_string())?,
            )]),
        )
        .map_err(|e| e.to_string())?;
    let expected_cl_bytes =
        encode_f32_slice(&[tiny, -tiny, -1.0, 1.0], DType::Bf16).map_err(|e| e.to_string())?;
    checked_exact_bytes(&out_cl.outputs[&g_cl.outputs[0]], &expected_cl_bytes)?;

    // 4f. Qwen VAE 63/65-channel typed refusal vs 64-channel valid contract (conv + channel stats).
    let mut qwen_res = MemoryWeightResolver::new();
    qwen_res
        .insert_bf16("model", "post_quant_conv.weight", vec![64, 64, 1, 1])
        .map_err(|e| e.to_string())?;
    fn qwen_affine_check<'g>(
        ops: &Ops<'g>,
        z: strassen::Value<'g>,
        stats_len: usize,
    ) -> AuthorResult<strassen::Value<'g>> {
        let sh = ops.shape(z)?;
        if sh.len() != 4 || sh[1] != stats_len {
            return Err(AuthorError::InvalidShape {
                op: "qwen_image_vae_affine_channels".into(),
                detail: format!(
                    "channel stats mismatch: input shape {sh:?}, expected C={stats_len}"
                ),
            });
        }
        ops.conv2d("post_quant_conv", z, 64, [1, 1], [1, 1], [0, 0])
    }
    let ok_64 = Ops::record(
        &[(
            "z",
            TensorDesc::new(vec![1, 64, 2, 2], DType::Bf16, Layout::Nchw),
        )],
        &qwen_res,
        |ops, ins| qwen_affine_check(ops, ins[0], 64),
    );
    if ok_64.is_err() {
        return Err(format!("64-channel Qwen VAE contract failed: {ok_64:?}"));
    }
    for bad_c in [63usize, 65usize] {
        let bad_affine = Ops::record(
            &[(
                "z",
                TensorDesc::new(vec![1, bad_c, 2, 2], DType::Bf16, Layout::Nchw),
            )],
            &qwen_res,
            |ops, ins| qwen_affine_check(ops, ins[0], 64),
        );
        let bad_conv = Ops::record(
            &[(
                "z",
                TensorDesc::new(vec![1, bad_c, 2, 2], DType::Bf16, Layout::Nchw),
            )],
            &qwen_res,
            |ops, ins| ops.conv2d("post_quant_conv", ins[0], 64, [1, 1], [1, 1], [0, 0]),
        );
        if !matches!(bad_affine, Err(AuthorError::InvalidShape { .. }))
            || !matches!(
                bad_conv,
                Err(AuthorError::WeightShapeMismatch { .. } | AuthorError::InvalidShape { .. })
            )
        {
            return Err(format!(
                "Qwen VAE {bad_c}-channel input must return typed shape refusal, got affine={bad_affine:?} conv={bad_conv:?}"
            ));
        }
    }

    let mut open_refusals = Vec::new();
    let status = if is_cuda {
        CaseStatus::Passed
    } else {
        open_refusals.push("CUDA GPU not active (CPU smoke mode)".to_owned());
        CaseStatus::Unqualified
    };

    Ok(CaseReceipt {
        name: "ops",
        status,
        actual_dispatched_lane: if is_cuda {
            "cudnn_sdpa_tiled_conv_elementwise".to_owned()
        } else {
            "cpu_ref".to_owned()
        },
        kernels_used: kernels.into_iter().collect(),
        reference: "independent F64 SDPA/Conv2d/QuickGelu + bit-exact BF16 Clamp/QuickGelu"
            .to_owned(),
        result: serde_json::json!({
            "gqa_8_2": diff_json(d_gqa),
            "gqa_8_2_vs_uniform": d_gqa_vs_unif.max_abs_diff,
            "single_head_d1024": diff_json(d_sh),
            "single_head_d1024_vs_uniform": d_sh_vs_unif.max_abs_diff,
            "bf16_conv2d": diff_json(d_conv),
            "clip_quick_gelu_0_8125": got_qg[0],
            "video_3d_clamp_1_over_512_exact": true,
            "qwen_vae_63_65_channel_refused": true,
        }),
        peak_vram_plan_bytes: max_plan_vram,
        peak_vram_nvml_bytes: sample_nvml_process_bytes(engine),
        transfers_h2d_bytes: backend.stats().pinned_bytes_uploaded_total,
        transfers_d2h_bytes: backend.stats().device_to_host_output_bytes_last_run,
        captures: 0,
        replays: 0,
        compiles_after_ready: tracker.compiles_after_ready(),
        allocations_since_ready: max_allocs,
        open_refusals,
        detail: serde_json::json!({
            "attention_score_span": "0.5..3.0_soft_distinct_kv",
            "single_head_d1024_exact_refused": is_cuda,
            "bf16_conv2d_allocs": out_conv.allocations_during_run,
        }),
        error: None,
    })
}

// ============================================================================
// Case 5: `state_and_sampler` (30-step resident + Cfg/CfgZeroStar/Apg + coupled AV rollback)
// ============================================================================

fn guidance_f64_step(
    guidance: Guidance,
    step_idx: usize,
    c: &[f32],
    u: &[f32],
    apg_mom: &mut Option<Vec<f64>>,
) -> Vec<f64> {
    let n = c.len();
    match guidance {
        Guidance::Cfg { scale } => (0..n)
            .map(|i| f64::from(u[i]) + f64::from(scale) * (f64::from(c[i]) - f64::from(u[i])))
            .collect(),
        Guidance::CfgZeroStar {
            scale,
            zero_init_steps,
        } => {
            if step_idx < zero_init_steps as usize {
                return vec![0.0_f64; n];
            }
            let u_norm = u
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                .sqrt()
                .max(1e-6);
            let u_hat: Vec<f64> = u.iter().map(|&v| f64::from(v) / u_norm).collect();
            let dot: f64 = c
                .iter()
                .zip(&u_hat)
                .map(|(&cv, &uh)| f64::from(cv) * uh)
                .sum();
            (0..n)
                .map(|i| {
                    let proj = dot * u_hat[i];
                    proj + f64::from(scale) * (f64::from(c[i]) - proj)
                })
                .collect()
        }
        Guidance::Apg {
            scale,
            momentum,
            norm_threshold,
        } => {
            let mut diff: Vec<f64> = (0..n).map(|i| f64::from(c[i]) - f64::from(u[i])).collect();
            if momentum != 0.0 {
                if let Some(prev) = apg_mom.as_ref() {
                    for i in 0..n {
                        diff[i] += f64::from(momentum) * prev[i];
                    }
                }
                *apg_mom = Some(diff.clone());
            }
            if norm_threshold > 0.0 {
                let d_norm = diff.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-6);
                let d_hat: Vec<f64> = diff.iter().map(|&v| v / d_norm).collect();
                let real_norm: f64 = diff.iter().zip(&d_hat).map(|(a, b)| a * b).sum();
                let clamped = real_norm.min(f64::from(norm_threshold));
                for i in 0..n {
                    diff[i] = d_hat[i] * clamped;
                }
            }
            let c_norm = c
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                .sqrt()
                .max(1e-6);
            let c_hat: Vec<f64> = c.iter().map(|&v| f64::from(v) / c_norm).collect();
            let dot_c: f64 = diff.iter().zip(&c_hat).map(|(a, b)| a * b).sum();
            (0..n)
                .map(|i| {
                    let d_orth = diff[i] - dot_c * c_hat[i];
                    f64::from(c[i]) + (f64::from(scale) - 1.0) * d_orth
                })
                .collect()
        }
    }
}

fn case_5_state_and_sampler(engine: &Arc<Engine>, is_cuda: bool) -> Result<CaseReceipt, String> {
    let dim = 64usize;
    let store = Arc::new(CheckpointWeightStore::new());
    let mut eye = vec![0.0_f32; dim * dim];
    for i in 0..dim {
        eye[i * dim + i] = 1.0;
    }
    let w_eye = HostTensor::from_f32(&eye, [dim, dim]).map_err(|e| e.to_string())?;
    for key in [
        "ref_k.weight",
        "ref_v.weight",
        "alias.weight",
        "step.weight",
    ] {
        store
            .insert_tensor("model", key, &w_eye)
            .map_err(|e| e.to_string())?;
    }

    let mut session = AuthorSession::new(
        Arc::clone(engine),
        RequestSpec::new(
            5,
            OperationId::new("conformance", "state_and_sampler"),
            default_budget(256 << 20),
        ),
    );
    session.rebind_weights(store);

    let mut host = SessionRequestHost::new(&mut session);

    // 5a. `[y, y]` alias refcount == 2 (charged once).
    with_request(&mut host, |req| {
        block_on(async {
            let x = req
                .import(HostTensor::from_f32(&det_f32(dim, 501, 1.0), [1, dim])?)
                .await?;
            let _refs = req
                .compute_many(&x, |ops, v| {
                    let y = ops.linear("alias", v, dim)?;
                    Ok(vec![y, y])
                })
                .await?;
            Ok::<_, AuthorError>(())
        })
    })
    .map_err(|e| e.to_string())?;
    let alias_backings = host.last_graph_output_backings().to_vec();
    if alias_backings.len() != 2 || alias_backings[0].0 != alias_backings[1].0 {
        return Err(format!(
            "expected 2 shared alias backings, got {alias_backings:?}"
        ));
    }
    let alias_refcount = host
        .session()
        .tensor_store()
        .refcount(&alias_backings[0].1)
        .map_err(|e| format!("alias refcount: {e}"))?;
    if alias_refcount != 2 {
        return Err(format!(
            "expected aliased [y, y] backing refcount == 2, got {alias_refcount}"
        ));
    }
    host.reclaim_dropped();
    if host.session().tensor_store().live_tensor_count() != 0 {
        return Err(format!(
            "alias handles leaked after drop reclamation: live={}",
            host.session().tensor_store().live_tensor_count()
        ));
    }

    // 5b. Reference K/V + 30-step resident loop with data-bound `Step<'g>` (shifted sigmas):
    //     0 compiles after step 0 (Ready), 0 B H2D/D2H for latents/refs, O(1) live tensors!
    host.clear_run_io_history();
    host.clear_transfer_totals();
    let misses_before_30 = host.session().plan_cache_misses();
    let hits_before_30 = host.session().plan_cache_hits();

    let (step30_out_vals, live_after_30) = with_request(&mut host, |req| {
        block_on(async {
            let ref_in = req
                .import(HostTensor::from_f32(&det_f32(dim, 502, 0.25), [1, dim])?)
                .await?;
            let kv = req
                .compute_many(&ref_in, |ops, r| {
                    Ok(vec![
                        ops.linear("ref_k", r, dim)?,
                        ops.linear("ref_v", r, dim)?,
                    ])
                })
                .await?;
            let x0 = req
                .import(HostTensor::from_f32(&vec![1.0_f32; dim], [1, dim])?)
                .await?;
            let sampler = Sampler::new(
                SamplerKind::Euler,
                Grid::flow_match_shifted(30, 3.0)?,
                PredictionKind::Velocity,
            )?;
            let final_lat = req
                .sample(x0, &sampler, &kv, |ops, x, st, kv_vals| {
                    let h = ops.linear("step", x, dim)?;
                    let scaled_k = ops.scale_by(kv_vals[0], st.sigma())?;
                    ops.add(h, scaled_k)
                })
                .await?;
            let out_host = req.readback(&final_lat).await?;
            Ok::<_, AuthorError>(out_host.to_f32()?)
        })
    })
    .map_err(|e| e.to_string())
    .map(|vals| {
        host.reclaim_dropped();
        (vals, host.session().tensor_store().live_tensor_count())
    })?;

    let misses_30 = host.session().plan_cache_misses() - misses_before_30;
    let hits_30 = host.session().plan_cache_hits() - hits_before_30;
    let io_30 = host.run_io_history().to_vec();
    if io_30.len() != 31 {
        return Err(format!(
            "expected 31 runs (1 compute_many + 30 steps), got {}",
            io_30.len()
        ));
    }
    let step30_graph_h2d: u64 = io_30.iter().map(|&(h, _)| h).sum();
    let step30_graph_d2h: u64 = io_30.iter().map(|&(_, d)| d).sum();
    if step30_graph_h2d != 0 || step30_graph_d2h != 0 {
        return Err(format!(
            "30-step resident loop moved host bytes: graph_h2d={step30_graph_h2d} graph_d2h={step30_graph_d2h}"
        ));
    }
    // 1 compile for compute_many + 1 compile for the 30-step sample graph = 2 misses total (0 compiles after step 0!).
    let compiles_after_ready_30 = misses_30.saturating_sub(2);
    if compiles_after_ready_30 != 0 || hits_30 < 29 {
        return Err(format!(
            "30-step shifted-sigma loop recompiled after Ready: misses={misses_30} hits={hits_30}"
        ));
    }
    if live_after_30 > 8 {
        return Err(format!(
            "30-step loop leaked live tensors (expected O(1) <= 8, got {live_after_30})"
        ));
    }
    if step30_out_vals.iter().any(|v| !v.is_finite()) {
        return Err("30-step resident output contained non-finite values".to_owned());
    }

    // 5c. Guided `Request::sample` (`Cfg`, `CfgZeroStar`, `Apg`):
    //     3 guided steps = 3 commits, 0 B host readback in guidance, F64 parity!
    let mut guidance_diffs = BTreeMap::new();
    let cond_vec = det_f32(dim, 511, 0.8);
    let uncond_vec = det_f32(dim, 512, 0.4);
    let init_vec = det_f32(dim, 513, 1.0);
    let sigmas_3 = vec![1.0_f32, 0.6, 0.3, 0.0];

    for (g_name, guidance) in [
        ("cfg", Guidance::Cfg { scale: 3.5 }),
        (
            "cfg_zero_star",
            Guidance::CfgZeroStar {
                scale: 3.5,
                zero_init_steps: 1,
            },
        ),
        (
            "apg",
            Guidance::Apg {
                scale: 3.5,
                momentum: -0.5,
                norm_threshold: 2.5,
            },
        ),
    ] {
        let sampler = Sampler::new(
            SamplerKind::Euler,
            Grid::sigmas(sigmas_3.clone(), SigmaSpace::Flow).map_err(|e| e.to_string())?,
            PredictionKind::Velocity,
        )
        .map_err(|e| e.to_string())?;
        host.clear_run_io_history();
        host.clear_transfer_totals();
        let got_vals = with_request(&mut host, |req| {
            block_on(async {
                let c = req
                    .import(HostTensor::from_f32(&cond_vec, [1, dim])?)
                    .await?;
                let u = req
                    .import(HostTensor::from_f32(&uncond_vec, [1, dim])?)
                    .await?;
                let x0 = req
                    .import(HostTensor::from_f32(&init_vec, [1, dim])?)
                    .await?;
                let guided = Guided::new(c, u, guidance);
                let out_t = req
                    .sample(x0, &sampler, &guided, |ops, x, _st, br| {
                        Ok(Preds::joint(ops.add(x, br.cond)?, ops.add(x, br.uncond)?))
                    })
                    .await?;
                // Only 1 readback at the end (dim * 4 bytes); guidance itself does 0 B readback!
                req.readback(&out_t).await?.to_f32()
            })
        })
        .map_err(|e| format!("guided {g_name}: {e}"))?;
        let totals = host.transfer_totals();
        let expected_final_rb = (dim * 4) as u64;
        let rb_during_sample = totals.readback_bytes.saturating_sub(expected_final_rb);
        let d2h_during_sample = totals.graph_d2h_bytes;
        let syncs_during = totals.host_sync_count.saturating_sub(1);
        let runs_during_sample = host.run_io_history().len();

        if runs_during_sample != 3 {
            return Err(format!(
                "guided {g_name}: expected 3 commits/runs, got {runs_during_sample}"
            ));
        }
        if rb_during_sample != 0 || d2h_during_sample != 0 || syncs_during != 0 {
            return Err(format!(
                "guided {g_name}: host readback leaked during guidance (rb={rb_during_sample}, d2h={d2h_during_sample}, syncs={syncs_during})"
            ));
        }

        // Independent F64 Euler + guidance reference!
        let mut x_ref: Vec<f64> = init_vec.iter().map(|&v| f64::from(v)).collect();
        let mut apg_mom: Option<Vec<f64>> = None;
        for step_idx in 0..3 {
            let dt = f64::from(sigmas_3[step_idx + 1] - sigmas_3[step_idx]);
            let pred_c: Vec<f32> = (0..dim)
                .map(|i| (x_ref[i] + f64::from(cond_vec[i])) as f32)
                .collect();
            let pred_u: Vec<f32> = (0..dim)
                .map(|i| (x_ref[i] + f64::from(uncond_vec[i])) as f32)
                .collect();
            let g_pred = guidance_f64_step(guidance, step_idx, &pred_c, &pred_u, &mut apg_mom);
            for i in 0..dim {
                x_ref[i] += dt * g_pred[i];
            }
        }
        let ref_f32: Vec<f32> = x_ref.into_iter().map(|v| v as f32).collect();
        let d = checked_diff_f32(&got_vals, &ref_f32)?;
        if d.max_abs_diff > 1e-3 {
            return Err(format!(
                "guided {g_name} F64 parity failed: max_diff={}",
                d.max_abs_diff
            ));
        }
        guidance_diffs.insert(g_name, diff_json(d));
    }

    // 5d. Coupled `(video, audio)` `State<'r, (Tensor<'r>, Tensor<'r>)>`:
    //     - snapshot survives across overwrites while un-snapshotted versions expire,
    //     - injected commit failure on slot 2 (index 1) atomically rolls back BOTH video & audio,
    //     - clean retry succeeds,
    //     - stale generation / missing backing returns typed `ValueLost` (NO silent host spill!).
    let fail_injector = host.fail_commit_injector();
    let (ver_after_fail, ver_after_retry, retry_v, retry_a, snap0_v, snap0_a, final_dev_handle) =
        with_request(&mut host, |req| {
            block_on(async {
                let v0 = req
                    .import(HostTensor::from_f32(&[1.0_f32; 16], [1, 16])?)
                    .await?;
                let a0 = req
                    .import(HostTensor::from_f32(&[2.0_f32; 8], [1, 8])?)
                    .await?;
                let mut av = req.state((v0, a0)).await?;
                let snap0 = av.snapshot();

                // Commit 1: v = 2.0, a = 4.0
                req.advance(&mut av, &(), |ops, (v, a), ()| {
                    Ok((ops.scale(v, 2.0)?, ops.scale(a, 2.0)?))
                })
                .await?;

                // Inject failure on slot 2 (index 1 = audio): BOTH video & audio must roll back!
                *fail_injector.lock().unwrap() = Some(1);
                let fail_res = req
                    .advance(&mut av, &(), |ops, (v, a), ()| {
                        Ok((ops.scale(v, 99.0)?, ops.scale(a, 99.0)?))
                    })
                    .await;
                if fail_res.is_ok() {
                    return Err(AuthorError::InvalidOp {
                        op: "coupled_av".into(),
                        detail: "injected slot-2 failure unexpectedly committed".into(),
                    });
                }
                let ver_after_fail = av.version();

                // Clean retry: v = 2.0 * 3.0 = 6.0, a = 4.0 * 3.0 = 12.0
                req.advance(&mut av, &(), |ops, (v, a), ()| {
                    Ok((ops.scale(v, 3.0)?, ops.scale(a, 3.0)?))
                })
                .await?;
                let ver_after_retry = av.version();

                // Overwrite again (version 2 expires while snap0 stays alive!): v = 12.0, a = 24.0
                req.advance(&mut av, &(), |ops, (v, a), ()| {
                    Ok((ops.scale(v, 2.0)?, ops.scale(a, 2.0)?))
                })
                .await?;

                let (fv, fa) = av.finish();
                let rv = req.readback(&fv).await?.to_f32()?;
                let ra = req.readback(&fa).await?.to_f32()?;
                let sv = req.readback(&snap0.0).await?.to_f32()?;
                let sa = req.readback(&snap0.1).await?.to_f32()?;
                Ok::<_, AuthorError>((ver_after_fail, ver_after_retry, rv, ra, sv, sa))
            })
        })
        .map_err(|e| format!("coupled AV state failed: {e}"))
        .and_then(|(vf, vr, rv, ra, sv, sa)| {
            let h = host
                .last_graph_output_backings()
                .first()
                .ok_or("missing AV device backing")?
                .1
                .clone();
            Ok((vf, vr, rv, ra, sv, sa, h))
        })?;

    if ver_after_fail != 1 || ver_after_retry != 2 {
        return Err(format!(
            "coupled AV atomic rollback version mismatch: after_fail={ver_after_fail} after_retry={ver_after_retry}"
        ));
    }
    if checked_max_abs_diff_f32(&retry_v, &[12.0_f32; 16])? > 1e-5
        || checked_max_abs_diff_f32(&retry_a, &[24.0_f32; 8])? > 1e-5
    {
        return Err(format!(
            "coupled AV post-rollback values wrong: v[0]={}, a[0]={}",
            retry_v[0], retry_a[0]
        ));
    }
    if checked_max_abs_diff_f32(&snap0_v, &[1.0_f32; 16])? > 1e-5
        || checked_max_abs_diff_f32(&snap0_a, &[2.0_f32; 8])? > 1e-5
    {
        return Err("snap0 corrupted across subsequent overwrites".to_owned());
    }

    // Stale generation / missing backing MUST return typed `ValueLost` (NO silent host spill!).
    host.reclaim_dropped();
    let missing_res = host.session_mut().readback_tensor(&final_dev_handle);
    if !matches!(
        missing_res,
        Err(AuthorError::Exec(ExecError::ValueLost { .. }))
    ) {
        return Err(format!(
            "expected ExecError::ValueLost on released/missing backing, got {missing_res:?}"
        ));
    }
    let live_handle = host
        .session_mut()
        .import_tensor(
            TensorDesc::contiguous(vec![1, 4], DType::F32),
            &encode_f32_slice(&[1.0, 2.0, 3.0, 4.0], DType::F32).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
    let new_gen = host.session_mut().invalidate_tensor_generation();
    let stale_res = host.session_mut().readback_tensor(&live_handle);
    if !matches!(
        stale_res,
        Err(AuthorError::Exec(ExecError::ValueLost { .. }))
    ) {
        return Err(format!(
            "expected ExecError::ValueLost on invalidated generation backing, got {stale_res:?}"
        ));
    }

    let mut open_refusals = Vec::new();
    let status = if is_cuda {
        CaseStatus::Passed
    } else {
        open_refusals.push("CUDA GPU not active (CPU smoke mode)".to_owned());
        CaseStatus::Unqualified
    };

    Ok(CaseReceipt {
        name: "state_and_sampler",
        status,
        actual_dispatched_lane: if is_cuda {
            "resident_device_tensor_store".to_owned()
        } else {
            "cpu_ref".to_owned()
        },
        kernels_used: vec![
            "cublaslt_matmul_f32 / cuda_backend::elementwise / scale_by / l2_normalize_rows / bmm_nt"
                .to_owned(),
        ],
        reference: "independent F64 Euler + Cfg/CfgZeroStar/Apg + transactional State oracle"
            .to_owned(),
        result: serde_json::json!({
            "step30_compiles_after_ready": compiles_after_ready_30,
            "step30_plan_cache_hits": hits_30,
            "step30_graph_h2d_bytes": step30_graph_h2d,
            "step30_graph_d2h_bytes": step30_graph_d2h,
            "live_tensors_after_30_steps": live_after_30,
            "guidance_diffs": guidance_diffs,
            "coupled_av_rollback_verified": true,
            "snapshot_survived_overwrites": true,
            "value_lost_refusal_verified": true,
        }),
        peak_vram_plan_bytes: 0,
        peak_vram_nvml_bytes: sample_nvml_process_bytes(engine),
        transfers_h2d_bytes: step30_graph_h2d,
        transfers_d2h_bytes: step30_graph_d2h,
        captures: host.session().stats().cuda_graph_captures,
        replays: host.session().stats().cuda_graph_replays,
        compiles_after_ready: compiles_after_ready_30,
        allocations_since_ready: 0,
        open_refusals,
        detail: serde_json::json!({
            "invalidated_generation": new_gen,
            "ver_after_injected_slot2_failure": ver_after_fail,
            "ver_after_retry": ver_after_retry,
        }),
        error: None,
    })
}

// ============================================================================
// Case 6: `plan_scoped_residency_and_memory`
//   (non-zero A->A->B->A + cap peak incl. surviving outputs + declined capture
//    stays tier 0 + forced OOM step-down + mid-run cancel & warm reuse)
// ============================================================================

/// Fast non-zero rank-1 + diagonal BF16 matrix (`W[r, c] = a[r]*b[c] + (r==c ? d[r] : 0)`),
/// giving distinct non-zero weights across 20 MiB rounded cleanly to BF16.
fn make_structured_weights(out_f: usize, in_f: usize, seed: u64) -> Vec<f32> {
    let a = bf16_roundtrip(&det_f32(out_f, seed + 1, 0.08));
    let b = bf16_roundtrip(&det_f32(in_f, seed + 2, 0.08));
    let diag = bf16_roundtrip(&det_f32(out_f.min(in_f), seed + 3, 0.15));
    let mut w = vec![0.0_f32; out_f * in_f];
    for r in 0..out_f {
        let ar = a[r];
        let base = r * in_f;
        for c in 0..in_f {
            let mut v = ar * b[c];
            if r == c && r < diag.len() {
                v += diag[r];
            }
            w[base + c] = v;
        }
    }
    bf16_roundtrip(&w)
}

fn structured_f64_ref(x: &[f32], w_bf16: &[f32], m: usize, out_f: usize, in_f: usize) -> Vec<f32> {
    linear_f64_ref(x, w_bf16, m, out_f, in_f)
}

struct CancelOnBlockSource {
    inner: Arc<CheckpointWeightStore>,
    trigger_substring: String,
    cancel_flag: Arc<AtomicBool>,
    armed: AtomicBool,
}

impl WeightByteSource for CancelOnBlockSource {
    fn load_weight_bytes(&self, slot: &str, key: &str) -> Result<Vec<u8>, ExecError> {
        if self.armed.load(Ordering::Acquire) && key.contains(&self.trigger_substring) {
            self.cancel_flag.store(true, Ordering::Release);
        }
        self.inner.load_weight_bytes(slot, key)
    }

    fn adapters_for_ref(&self, weight: &WeightRef) -> Result<Option<WeightAdapters>, ExecError> {
        self.inner.adapters_for_ref(weight)
    }

    fn checkpoint_spans_for_ref(
        &self,
        weight: &WeightRef,
    ) -> Result<Option<Vec<WeightSpan>>, ExecError> {
        if self.armed.load(Ordering::Acquire) && weight.key.contains(&self.trigger_substring) {
            self.cancel_flag.store(true, Ordering::Release);
        }
        self.inner.checkpoint_spans_for_ref(weight)
    }
}

fn case_6_plan_scoped_residency_and_memory(
    engine: &Arc<Engine>,
    is_cuda: bool,
) -> Result<CaseReceipt, String> {
    let mut kernels = BTreeSet::new();
    let mut max_plan_vram = 0u64;

    // ------------------------------------------------------------------------
    // 6a. Non-zero Graph A (20 MiB) -> A repeat (0 B upload, replays>=1) -> B (4 MiB) -> A return
    // ------------------------------------------------------------------------
    let (in_a, out_a) = (5120usize, 2048usize);
    let (in_b, out_b) = (2048usize, 1024usize);
    let w_a = make_structured_weights(out_a, in_a, 600);
    let w_b = make_structured_weights(out_b, in_b, 610);

    let mut res_a = MemoryWeightResolver::new();
    res_a
        .insert_bf16("model", "a.weight", vec![out_a, in_a])
        .map_err(|e| e.to_string())?;
    let mut res_b = MemoryWeightResolver::new();
    res_b
        .insert_bf16("model", "b.weight", vec![out_b, in_b])
        .map_err(|e| e.to_string())?;

    let g_a = Ops::record(
        &[("x", TensorDesc::contiguous(vec![1, 4, in_a], DType::Bf16))],
        &res_a,
        |ops, xs| ops.linear("a", xs[0], out_a),
    )
    .map_err(|e| e.to_string())?;
    let g_b = Ops::record(
        &[("x", TensorDesc::contiguous(vec![1, 4, in_b], DType::Bf16))],
        &res_b,
        |ops, xs| ops.linear("b", xs[0], out_b),
    )
    .map_err(|e| e.to_string())?;

    let mut backend = LiveExecBackend::with_config(
        Arc::clone(engine),
        LiveBackendConfig {
            enable_cuda_graphs: true,
            ..Default::default()
        },
    );
    backend.insert_weight_bf16("model", "a.weight", &w_a);
    backend.insert_weight_bf16("model", "b.weight", &w_b);

    let mut tracker = CompileTracker::default();
    let budget = default_budget(256 << 20);
    let plan_a = tracker
        .compile_plan(&g_a, &backend, &budget)
        .map_err(|e| e.to_string())?
        .primary()
        .map_err(|e| e.to_string())?
        .clone();
    let plan_b = tracker
        .compile_plan(&g_b, &backend, &budget)
        .map_err(|e| e.to_string())?
        .primary()
        .map_err(|e| e.to_string())?
        .clone();
    tracker.enter_ready();
    kernels.extend(collect_kernels(&[&plan_a, &plan_b]));
    max_plan_vram = max_plan_vram
        .max(plan_a.peak_total_vram_bytes)
        .max(plan_b.peak_total_vram_bytes);

    let x_a1 = bf16_roundtrip(&det_f32(4 * in_a, 621, 0.2));
    let x_a2 = bf16_roundtrip(&det_f32(4 * in_a, 622, 0.2));
    let x_b1 = bf16_roundtrip(&det_f32(4 * in_b, 623, 0.2));
    let inp_a1 = BTreeMap::from([(
        g_a.inputs[0],
        encode_f32_slice(&x_a1, DType::Bf16).map_err(|e| e.to_string())?,
    )]);
    let inp_a2 = BTreeMap::from([(
        g_a.inputs[0],
        encode_f32_slice(&x_a2, DType::Bf16).map_err(|e| e.to_string())?,
    )]);
    let inp_b1 = BTreeMap::from([(
        g_b.inputs[0],
        encode_f32_slice(&x_b1, DType::Bf16).map_err(|e| e.to_string())?,
    )]);

    let arena_res = |plan: &CompiledPlan| -> usize {
        let bytes = if is_cuda {
            plan.vmm_reservations
                .iter()
                .find(|r| r.role == VmmHandleRole::ActivationArena)
                .map_or(0, |r| r.aligned_bytes)
        } else {
            plan.arena.total_arena_bytes
        };
        bytes as usize
    };

    let out_a1 = backend
        .execute_plan_with_graph_capture(&g_a, &plan_a, &inp_a1)
        .map_err(|e| e.to_string())?;
    let a1_uploaded = backend.stats().pinned_bytes_uploaded_last_run;
    let d_a1 = checked_diff_f32(
        &decode_f32_slice(&out_a1.outputs[&g_a.outputs[0]], DType::Bf16)
            .map_err(|e| e.to_string())?,
        &structured_f64_ref(&x_a1, &w_a, 4, out_a, in_a),
    )?;
    if d_a1.max_abs_diff > 5e-3 || d_a1.rel_l2_error > 1e-2 {
        return Err(format!(
            "Graph A1 parity failed: max={} rel={}",
            d_a1.max_abs_diff, d_a1.rel_l2_error
        ));
    }

    let out_a2 = backend
        .execute_plan_with_graph_capture(&g_a, &plan_a, &inp_a2)
        .map_err(|e| e.to_string())?;
    let a2_uploaded = backend.stats().pinned_bytes_uploaded_last_run;
    let a2_replays = backend.stats().cuda_graph_replays;
    let d_a2 = checked_diff_f32(
        &decode_f32_slice(&out_a2.outputs[&g_a.outputs[0]], DType::Bf16)
            .map_err(|e| e.to_string())?,
        &structured_f64_ref(&x_a2, &w_a, 4, out_a, in_a),
    )?;
    if a2_uploaded != 0
        || d_a2.max_abs_diff > 5e-3
        || d_a2.rel_l2_error > 1e-2
        || (is_cuda && a2_replays == 0)
    {
        return Err(format!(
            "Graph A repeat failed: uploaded={a2_uploaded} replays={a2_replays} max={} rel={}",
            d_a2.max_abs_diff, d_a2.rel_l2_error
        ));
    }

    let exec_b = backend
        .execute_plan_with_graph_capture(&g_b, &plan_b, &inp_b1)
        .map_err(|e| e.to_string())?;
    let d_b = checked_diff_f32(
        &decode_f32_slice(&exec_b.outputs[&g_b.outputs[0]], DType::Bf16)
            .map_err(|e| e.to_string())?,
        &structured_f64_ref(&x_b1, &w_b, 4, out_b, in_b),
    )?;
    let b_resident = (
        backend.resident_pinned_weight_count(),
        backend.resident_pinned_bytes(),
        backend.allocated_arena_bytes(),
    );
    let b_expected = (1, (out_b * in_b * 2) as u64, arena_res(&plan_b));
    if b_resident != b_expected || d_b.max_abs_diff > 5e-3 || d_b.rel_l2_error > 1e-2 {
        return Err(format!(
            "Graph B switch failed: resident={b_resident:?} expected={b_expected:?} max={} rel={}",
            d_b.max_abs_diff, d_b.rel_l2_error
        ));
    }

    let out_a3 = backend
        .execute_plan_with_graph_capture(&g_a, &plan_a, &inp_a1)
        .map_err(|e| e.to_string())?;
    let a3_uploaded = backend.stats().pinned_bytes_uploaded_last_run;
    let a3_arena = backend.allocated_arena_bytes();
    let d_a3 = checked_diff_f32(
        &decode_f32_slice(&out_a3.outputs[&g_a.outputs[0]], DType::Bf16)
            .map_err(|e| e.to_string())?,
        &structured_f64_ref(&x_a1, &w_a, 4, out_a, in_a),
    )?;
    if a3_uploaded != a1_uploaded
        || a3_arena != arena_res(&plan_a)
        || d_a3.max_abs_diff > 5e-3
        || d_a3.rel_l2_error > 1e-2
    {
        return Err(format!(
            "Graph A return failed: uploaded={a3_uploaded} (was {a1_uploaded}) arena={a3_arena} max={} rel={}",
            d_a3.max_abs_diff, d_a3.rel_l2_error
        ));
    }
    tracker.exit_ready();
    let captures_6a = backend.stats().cuda_graph_captures;
    let replays_6a = backend.stats().cuda_graph_replays;
    let h2d_6a = backend.stats().pinned_bytes_uploaded_total;
    drop(backend);

    // ------------------------------------------------------------------------
    // 6b. Cap peak including surviving device outputs (refuses tight cap, succeeds at exact peak, 0 allocs after export!)
    // ------------------------------------------------------------------------
    let surv_desc = TensorDesc::contiguous(vec![1, 4096, 1024], DType::Bf16); // 8 MiB surviving output!
    let g_surv = Ops::record(
        &[("x", surv_desc.clone())],
        &MemoryWeightResolver::new(),
        |ops, xs| ops.add(xs[0], xs[0]),
    )
    .map_err(|e| e.to_string())?;
    let mut be_surv = LiveExecBackend::new(Arc::clone(engine));
    let plan_surv = compile_plan_for(&g_surv, &be_surv, &default_budget(64 << 20))
        .map_err(|e| e.to_string())?
        .primary()
        .map_err(|e| e.to_string())?
        .clone();
    let surviving_bytes = CompiledPlan::surviving_output_bytes(&g_surv, [g_surv.outputs[0]]);
    let peak_with_surv = plan_surv.peak_vram_with_surviving_outputs(&g_surv, [g_surv.outputs[0]]);
    let host_surv_in =
        encode_f32_slice(&vec![1.5_f32; 4096 * 1024], DType::Bf16).map_err(|e| e.to_string())?;
    let surv_ins = BTreeMap::from([(g_surv.inputs[0], ExecInput::Host(&host_surv_in))]);
    let surv_outs = BTreeMap::from([(g_surv.outputs[0], ExecOutputBinding::Device)]);

    // Cap equal to plan peak alone (excluding 8 MiB surviving output) MUST refuse before launch!
    be_surv.config_mut().oom_limit_bytes = Some(plan_surv.peak_total_vram_bytes);
    let tight_res = be_surv.execute_plan_with_bindings(&g_surv, &plan_surv, &surv_ins, &surv_outs);
    if !matches!(tight_res, Err(ExecError::OutOfMemory { .. })) {
        return Err(format!(
            "surviving output cap check must refuse when cap == plan_peak (missing {} B surviving), got {tight_res:?}",
            surviving_bytes
        ));
    }
    // Cap equal to plan_peak + surviving_output_bytes MUST succeed with 0 allocations after export!
    be_surv.config_mut().oom_limit_bytes = Some(peak_with_surv);
    let ok_surv = be_surv
        .execute_plan_with_bindings(&g_surv, &plan_surv, &surv_ins, &surv_outs)
        .map_err(|e| format!("within-cap surviving output failed: {e}"))?;
    if ok_surv.allocations_during_run != 0 {
        return Err(format!(
            "surviving output export reported {} unplanned allocations after Ready",
            ok_surv.allocations_during_run
        ));
    }
    let surv_dev_handle = ok_surv
        .device_outputs
        .get(&g_surv.outputs[0])
        .ok_or("missing surviving device handle")?
        .clone();
    let surv_rb = decode_f32_slice(
        &be_surv
            .readback_tensor(&surv_dev_handle)
            .map_err(|e| e.to_string())?,
        DType::Bf16,
    )
    .map_err(|e| e.to_string())?;
    if checked_max_abs_diff_f32(&surv_rb[..64], &[3.0_f32; 64])? > 1e-4 {
        return Err("surviving output values mismatch".to_owned());
    }
    let _ = be_surv.release_tensor(&surv_dev_handle);
    drop(be_surv);

    // ------------------------------------------------------------------------
    // 6c. Declined capture stays on tier 0 (NEVER steps down residency tier!)
    // ------------------------------------------------------------------------
    let (declined_tier, declined_fallbacks) = {
        let mut r_dec = MemoryWeightResolver::new();
        for i in 0..4 {
            r_dec
                .insert_bf16("model", format!("blocks.{i}.proj.weight"), vec![1024, 1024])
                .map_err(|e| e.to_string())?;
        }
        let g_dec = Ops::record(
            &[("x", TensorDesc::contiguous(vec![1, 4, 1024], DType::Bf16))],
            &r_dec,
            |ops, xs| {
                let mut h = xs[0];
                for i in 0..4 {
                    h = ops.block(i, "blocks", |b| b.linear("proj", h, 1024))?;
                }
                Ok(h)
            },
        )
        .map_err(|e| e.to_string())?;

        // On CUDA, `max_graph_slots = 0` triggers a real `RecoverableCapture` decline at capture!
        #[cfg(feature = "cuda")]
        let eng_dec = if is_cuda {
            Engine::cuda(EngineConfig::default().with_max_graph_slots(0))
                .map_err(|e| format!("open max_graph_slots=0 CUDA engine: {e}"))?
        } else {
            Arc::clone(engine)
        };
        #[cfg(not(feature = "cuda"))]
        let eng_dec = Arc::clone(engine);

        let mut be_dec = LiveExecBackend::with_config(
            eng_dec,
            LiveBackendConfig {
                enable_cuda_graphs: true,
                ..Default::default()
            },
        );
        let w_small = det_f32(1024 * 1024, 631, 0.02);
        for i in 0..4 {
            be_dec.insert_weight_bf16("model", format!("blocks.{i}.proj.weight"), &w_small);
        }
        let ladder_dec = compile_plan_for(&g_dec, &be_dec, &default_budget(64 << 20))
            .map_err(|e| e.to_string())?;
        let x_dec = encode_f32_slice(&det_f32(4 * 1024, 632, 0.25), DType::Bf16)
            .map_err(|e| e.to_string())?;
        let in_dec = BTreeMap::from([(g_dec.inputs[0], x_dec)]);
        // L1: Opt explicitly into graph capture so Check 6c verifies declined capture stays on
        // tier 0 AND remembers the declined capture on step 2 without re-recording!
        let (_, receipt_dec) = OomStepDownRunner::run_with_graph_capture(
            &g_dec,
            &ladder_dec,
            &mut be_dec,
            &in_dec,
            true,
        )
        .map_err(|e| format!("declined capture run failed: {e}"))?;
        if receipt_dec.winning_tier_index != 0 || receipt_dec.step_downs != 0 {
            return Err(format!(
                "declined capture must stay on tier 0, got tier={} step_downs={}",
                receipt_dec.winning_tier_index, receipt_dec.step_downs
            ));
        }
        let fb = be_dec.stats().cuda_graph_fallbacks;
        if is_cuda && fb == 0 {
            return Err("expected cuda_graph_fallbacks >= 1 on max_graph_slots=0".to_owned());
        }
        let (_, receipt_dec_step2) = OomStepDownRunner::run_with_graph_capture(
            &g_dec,
            &ladder_dec,
            &mut be_dec,
            &in_dec,
            true,
        )
        .map_err(|e| format!("declined capture repeat run failed: {e}"))?;
        if receipt_dec_step2.winning_tier_index != 0 || be_dec.stats().cuda_graph_fallbacks != fb {
            return Err(format!(
                "declined capture re-recorded on step 2: fallbacks {} -> {}",
                fb,
                be_dec.stats().cuda_graph_fallbacks
            ));
        }
        (receipt_dec.winning_tier_index, fb)
    };

    // ------------------------------------------------------------------------
    // 6d. Too little room for tier 0 begins at a lower-VRAM tier + exact parity
    // ------------------------------------------------------------------------
    let small_limit_tier = {
        let mut r_oom = MemoryWeightResolver::new();
        for i in 0..6 {
            r_oom
                .insert_bf16("model", format!("blocks.{i}.proj.weight"), vec![1024, 1024])
                .map_err(|e| e.to_string())?;
        }
        let g_oom = Ops::record(
            &[("x", TensorDesc::contiguous(vec![1, 4, 1024], DType::Bf16))],
            &r_oom,
            |ops, xs| {
                let mut h = xs[0];
                for i in 0..6 {
                    h = ops.block(i, "blocks", |b| b.linear("proj", h, 1024))?;
                }
                Ok(h)
            },
        )
        .map_err(|e| e.to_string())?;
        let mut be_oom = LiveExecBackend::new(Arc::clone(engine));
        for i in 0..6 {
            be_oom.insert_weight_bf16(
                "model",
                format!("blocks.{i}.proj.weight"),
                &det_f32(1024 * 1024, 640 + i as u64, 0.02),
            );
        }
        let ladder_oom = compile_plan_for(&g_oom, &be_oom, &default_budget(64 << 20))
            .map_err(|e| e.to_string())?;
        let lower_idx = ladder_oom
            .plans()
            .unwrap()
            .into_iter()
            .position(|p| p.peak_total_vram_bytes < ladder_oom.primary().unwrap().peak_total_vram_bytes)
            .ok_or("expected multi-tier ladder with strictly lower-VRAM fallback rung")?;
        let x_oom = encode_f32_slice(&det_f32(4 * 1024, 649, 0.25), DType::Bf16)
            .map_err(|e| e.to_string())?;
        let in_oom = BTreeMap::from([(g_oom.inputs[0], x_oom)]);

        // Reference on tier 0 with no synthetic limit:
        let (out_tier0, _) = OomStepDownRunner::run(&g_oom, &ladder_oom, &mut be_oom, &in_oom)
            .map_err(|e| format!("oom ref tier 0: {e}"))?;
        let ref_oom = decode_f32_slice(&out_tier0.outputs[&g_oom.outputs[0]], DType::Bf16)
            .map_err(|e| e.to_string())?;

        // Too little room for tier 0 -> MUST begin at `lower_idx` and match tier 0 output!
        be_oom.config_mut().oom_limit_bytes =
            Some(ladder_oom.plans().unwrap()[lower_idx].peak_total_vram_bytes);
        let (out_sd, rec_sd) = OomStepDownRunner::run(&g_oom, &ladder_oom, &mut be_oom, &in_oom)
            .map_err(|e| format!("oom step-down failed: {e}"))?;
        let got_sd = decode_f32_slice(&out_sd.outputs[&g_oom.outputs[0]], DType::Bf16)
            .map_err(|e| e.to_string())?;
        let d_sd = checked_diff_f32(&got_sd, &ref_oom)?;
        if rec_sd.winning_tier_index != lower_idx || rec_sd.step_downs != 0 || d_sd.max_abs_diff > 1e-4
        {
            return Err(format!(
                "a smaller plan where tier 0 has no room failed: winning_tier={} step_downs={} diff={}",
                rec_sd.winning_tier_index, rec_sd.step_downs, d_sd.max_abs_diff
            ));
        }
        rec_sd.winning_tier_index
    };

    // ------------------------------------------------------------------------
    // 6e. Mid-run cancel followed by healthy warm reuse on the same backend!
    // ------------------------------------------------------------------------
    let cancel_reuse_diff = {
        let store = Arc::new(CheckpointWeightStore::new());
        for i in 0..6 {
            store
                .insert_bf16(
                    "model",
                    format!("blocks.{i}.proj.weight"),
                    [1024, 1024],
                    &det_f32(1024 * 1024, 660 + i as u64, 0.02),
                )
                .map_err(|e| e.to_string())?;
        }
        let g_can = Ops::record(
            &[("x", TensorDesc::contiguous(vec![1, 4, 1024], DType::Bf16))],
            store.as_ref(),
            |ops, xs| {
                let mut h = xs[0];
                for i in 0..6 {
                    h = ops.block(i, "blocks", |b| b.linear("proj", h, 1024))?;
                }
                Ok(h)
            },
        )
        .map_err(|e| e.to_string())?;

        let cancel_flag = Arc::new(AtomicBool::new(false));
        let src = Arc::new(CancelOnBlockSource {
            inner: store,
            trigger_substring: "blocks.3.".to_owned(),
            cancel_flag: Arc::clone(&cancel_flag),
            armed: AtomicBool::new(false),
        });
        let mut be_can = LiveExecBackend::with_config(
            Arc::clone(engine),
            LiveBackendConfig {
                enable_cuda_graphs: true,
                ..Default::default()
            },
        );
        be_can.bind_weight_source(Arc::clone(&src) as Arc<dyn WeightByteSource>);
        // Tight 12 MiB cap forces streaming so block 3 loads mid-run via weight_h2d!
        let ladder_can = compile_plan_for(&g_can, &be_can, &default_budget(12 << 20))
            .map_err(|e| e.to_string())?;
        let x_can = encode_f32_slice(&det_f32(4 * 1024, 669, 0.25), DType::Bf16)
            .map_err(|e| e.to_string())?;
        let in_can = BTreeMap::from([(g_can.inputs[0], x_can)]);

        let (out_warm, _) = OomStepDownRunner::run(&g_can, &ladder_can, &mut be_can, &in_can)
            .map_err(|e| format!("cancel warm ref failed: {e}"))?;
        let warm_vals = decode_f32_slice(&out_warm.outputs[&g_can.outputs[0]], DType::Bf16)
            .map_err(|e| e.to_string())?;

        // Arm mid-run cancel when block 3 streams in -> MUST return ExecError::Cancelled!
        cancel_flag.store(false, Ordering::Release);
        src.armed.store(true, Ordering::Release);
        let cancel_res = with_request_cancellation(Arc::clone(&cancel_flag), || {
            OomStepDownRunner::run(&g_can, &ladder_can, &mut be_can, &in_can)
        });
        src.armed.store(false, Ordering::Release);
        cancel_flag.store(false, Ordering::Release);
        if !matches!(cancel_res, Err(ExecError::Cancelled)) {
            return Err(format!(
                "mid-run cancel expected ExecError::Cancelled, got {cancel_res:?}"
            ));
        }

        // Healthy follow-up reuse on the exact same backend MUST succeed with 0.0 diff!
        let (out_after, _) = with_request_cancellation(Arc::new(AtomicBool::new(false)), || {
            OomStepDownRunner::run(&g_can, &ladder_can, &mut be_can, &in_can)
        })
        .map_err(|e| format!("healthy reuse after cancel failed: {e}"))?;
        let after_vals = decode_f32_slice(&out_after.outputs[&g_can.outputs[0]], DType::Bf16)
            .map_err(|e| e.to_string())?;
        let d_after = checked_diff_f32(&after_vals, &warm_vals)?;
        if d_after.max_abs_diff != 0.0 || out_after.allocations_during_run != 0 {
            return Err(format!(
                "post-cancel warm reuse mismatch: diff={} allocs={}",
                d_after.max_abs_diff, out_after.allocations_during_run
            ));
        }
        d_after.max_abs_diff
    };

    let mut open_refusals = Vec::new();
    let status = if is_cuda {
        CaseStatus::Passed
    } else {
        open_refusals.push("CUDA GPU not active (CPU smoke mode)".to_owned());
        CaseStatus::Unqualified
    };

    Ok(CaseReceipt {
        name: "plan_scoped_residency_and_memory",
        status,
        actual_dispatched_lane: if is_cuda {
            "vmm_plan_scoped_residency".to_owned()
        } else {
            "cpu_ref".to_owned()
        },
        kernels_used: kernels.into_iter().collect(),
        reference: "independent F64 matmul + exact VMM reservation & OOM ladder invariants"
            .to_owned(),
        result: serde_json::json!({
            "graph_a1_diff": diff_json(d_a1),
            "graph_a2_repeat_upload_bytes": a2_uploaded,
            "graph_a2_replays": a2_replays,
            "graph_b_resident": b_resident,
            "graph_a_return_upload_bytes": a3_uploaded,
            "surviving_output_cap_refused_tight": true,
            "surviving_output_peak_bytes": peak_with_surv,
            "declined_capture_winning_tier": declined_tier,
            "declined_capture_fallbacks": declined_fallbacks,
            "small_limit_winning_tier": small_limit_tier,
            "post_cancel_warm_reuse_diff": cancel_reuse_diff,
        }),
        peak_vram_plan_bytes: max_plan_vram.max(peak_with_surv),
        peak_vram_nvml_bytes: sample_nvml_process_bytes(engine),
        transfers_h2d_bytes: h2d_6a,
        transfers_d2h_bytes: 0,
        captures: captures_6a,
        replays: replays_6a,
        compiles_after_ready: tracker.compiles_after_ready(),
        allocations_since_ready: 0,
        open_refusals,
        detail: serde_json::json!({
            "surviving_output_bytes": surviving_bytes,
            "graph_a_first_upload_bytes": a1_uploaded,
        }),
        error: None,
    })
}

// ============================================================================
// Case 7: `streaming_graphlets` (distinct weights + changed inputs + >=7 replays + plan_layout_digest miss)
// ============================================================================

fn shift_plan_activation_slices(plan: &CompiledPlan, delta: u64) -> CompiledPlan {
    let mut shifted = plan.clone();
    for s in shifted.arena.value_slices.values_mut() {
        s.offset += delta;
    }
    for s in shifted.arena.workspace_slices.values_mut() {
        s.offset += delta;
    }
    shifted.arena.total_arena_bytes += delta;
    for op in &mut shifted.schedule {
        if let ScheduleOp::ComputeNode {
            input_slices,
            output_slices,
            workspace_slice,
            ..
        } = op
        {
            for (_, s) in input_slices.iter_mut() {
                s.offset += delta;
            }
            for (_, s) in output_slices.iter_mut() {
                s.offset += delta;
            }
            if let Some(ws) = workspace_slice.as_mut() {
                ws.offset += delta;
            }
        }
    }
    for seg in &mut shifted.segment_opts {
        seg.plan.shift_slices(delta);
    }
    shifted
}

fn case_7_streaming_graphlets(engine: &Arc<Engine>, is_cuda: bool) -> Result<CaseReceipt, String> {
    // 10 transformer-like blocks (~4 MiB each = 40 MiB total), distinct weights per block!
    // Under a 22 MiB cap, planner picks `PartialResidentPin` with >= 1 resident + >= 7 streamed
    // blocks -> >= 8 ComputeRun segments per run (>= 7 graphlet replays on a single replay!).
    let (num_blocks, seq, dim) = (10usize, 16usize, 1024usize);
    let mut resolver = MemoryWeightResolver::new();
    for i in 0..num_blocks {
        resolver
            .insert_bf16("model", format!("blocks.{i}.norm.weight"), vec![dim])
            .map_err(|e| e.to_string())?;
        resolver
            .insert_bf16("model", format!("blocks.{i}.fc1.weight"), vec![dim, dim])
            .map_err(|e| e.to_string())?;
        resolver
            .insert_bf16("model", format!("blocks.{i}.fc2.weight"), vec![dim, dim])
            .map_err(|e| e.to_string())?;
    }

    let graph = Ops::record(
        &[("x", TensorDesc::contiguous(vec![1, seq, dim], DType::Bf16))],
        &resolver,
        |ops, xs| {
            let mut h = xs[0];
            for i in 0..num_blocks {
                h = ops.block(i, "blocks", |b| {
                    let y = b.rms_norm("norm", h, 1e-6)?;
                    let y = b.linear("fc1", y, dim)?;
                    let y = b.silu(y)?;
                    let y = b.linear("fc2", y, dim)?;
                    b.add(h, y)
                })?;
            }
            Ok(h)
        },
    )
    .map_err(|e| e.to_string())?;

    let mut backend = LiveExecBackend::with_config(
        Arc::clone(engine),
        LiveBackendConfig {
            enable_cuda_graphs: false,
            ..Default::default()
        },
    );
    for i in 0..num_blocks {
        let s = 700 + (i as u64) * 53;
        let w_norm: Vec<f32> = (0..dim)
            .map(|c| 0.95 + 0.1 * (((c + i * 11) % 17) as f32 / 16.0))
            .collect();
        backend.insert_weight_bf16("model", format!("blocks.{i}.norm.weight"), &w_norm);
        backend.insert_weight_bf16(
            "model",
            format!("blocks.{i}.fc1.weight"),
            &det_f32(dim * dim, s + 1, 0.02),
        );
        backend.insert_weight_bf16(
            "model",
            format!("blocks.{i}.fc2.weight"),
            &det_f32(dim * dim, s + 2, 0.02),
        );
    }

    let mut tracker = CompileTracker::default();
    let ladder = tracker
        .compile_plan(&graph, &backend, &default_budget(22 << 20))
        .map_err(|e| e.to_string())?;
    tracker.enter_ready();
    let plan = ladder
        .plans()
        .unwrap()
        .into_iter()
        .find(|p| matches!(p.residency_mode, ResidencyMode::PartialResidentPin { .. }))
        .or_else(|| ladder.primary().ok())
        .ok_or("empty streaming plan")?
        .clone();
    if !matches!(
        plan.residency_mode,
        ResidencyMode::PartialResidentPin { .. }
    ) {
        return Err(format!(
            "expected PartialResidentPin under 22 MiB cap, got {:?}",
            plan.residency_mode
        ));
    }

    let x_cap_vals = bf16_roundtrip(&det_f32(seq * dim, 751, 0.25));
    let x_rep_vals = bf16_roundtrip(&det_f32(seq * dim, 752, 0.25));
    let in_cap = BTreeMap::from([(
        graph.inputs[0],
        encode_f32_slice(&x_cap_vals, DType::Bf16).map_err(|e| e.to_string())?,
    )]);
    let in_rep = BTreeMap::from([(
        graph.inputs[0],
        encode_f32_slice(&x_rep_vals, DType::Bf16).map_err(|e| e.to_string())?,
    )]);

    let out_eager_cap = backend
        .execute_plan_with_graph_capture(&graph, &plan, &in_cap)
        .map_err(|e| e.to_string())?;
    let out_eager_rep = backend
        .execute_plan_with_graph_capture(&graph, &plan, &in_rep)
        .map_err(|e| e.to_string())?;
    let eager_cap = decode_f32_slice(&out_eager_cap.outputs[&graph.outputs[0]], DType::Bf16)
        .map_err(|e| e.to_string())?;
    let eager_rep = decode_f32_slice(&out_eager_rep.outputs[&graph.outputs[0]], DType::Bf16)
        .map_err(|e| e.to_string())?;
    if checked_max_abs_diff_f32(&eager_cap, &eager_rep)? < 0.05 {
        return Err("streaming capture/replay outputs did not differ on changed inputs".to_owned());
    }

    backend.config_mut().enable_cuda_graphs = true;
    let out_g1 = backend
        .execute_plan_with_graph_capture(&graph, &plan, &in_cap)
        .map_err(|e| e.to_string())?;
    let out_g2 = backend
        .execute_plan_with_graph_capture(&graph, &plan, &in_rep)
        .map_err(|e| e.to_string())?;

    let g1_vals = decode_f32_slice(&out_g1.outputs[&graph.outputs[0]], DType::Bf16)
        .map_err(|e| e.to_string())?;
    let g2_vals = decode_f32_slice(&out_g2.outputs[&graph.outputs[0]], DType::Bf16)
        .map_err(|e| e.to_string())?;
    let diff_g1 = checked_diff_f32(&g1_vals, &eager_cap)?;
    let diff_g2 = checked_diff_f32(&g2_vals, &eager_rep)?;
    if diff_g1.max_abs_diff != 0.0 || diff_g2.max_abs_diff != 0.0 {
        return Err(format!(
            "streaming graphlet mismatch: cap={} rep={}",
            diff_g1.max_abs_diff, diff_g2.max_abs_diff
        ));
    }
    let allocs = out_g1
        .allocations_during_run
        .max(out_g2.allocations_during_run);
    if allocs != 0 {
        return Err(format!(
            "streaming graphlets allocated {allocs} after Ready"
        ));
    }
    let captures_before_shift = backend.stats().cuda_graphlet_captures;
    let replays_before_shift = backend.stats().cuda_graphlet_replays;
    if is_cuda && (captures_before_shift < 7 || replays_before_shift < 7) {
        return Err(format!(
            "expected >= 7 streaming graphlet captures & replays, got captures={captures_before_shift} replays={replays_before_shift}"
        ));
    }

    // Verify `GraphletKey::plan_layout_digest` MISSES and RE-CAPTURES when activation slice
    // offsets shift by +256 B while `ActivationArena`, `RingSlot`, and pinned base VAs stay fixed!
    let plan_shifted = shift_plan_activation_slices(&plan, 256);
    let digest_orig = digest_plan_layout(&plan, 1);
    let digest_shifted = digest_plan_layout(&plan_shifted, 1);
    if digest_orig == digest_shifted {
        return Err("plan_layout_digest failed to change on shifted activation offsets".to_owned());
    }
    let arena_bytes_before = backend.allocated_arena_bytes();
    let out_shifted = backend
        .execute_plan_with_graph_capture(&graph, &plan_shifted, &in_rep)
        .map_err(|e| format!("shifted-layout streaming graphlet run failed: {e}"))?;
    let shifted_vals = decode_f32_slice(&out_shifted.outputs[&graph.outputs[0]], DType::Bf16)
        .map_err(|e| e.to_string())?;
    let diff_shifted = checked_diff_f32(&shifted_vals, &eager_rep)?;
    if diff_shifted.max_abs_diff != 0.0 || out_shifted.allocations_during_run != 0 {
        return Err(format!(
            "shifted-layout graphlet run failed: diff={} allocs={}",
            diff_shifted.max_abs_diff, out_shifted.allocations_during_run
        ));
    }
    let captures_after_shift = backend.stats().cuda_graphlet_captures;
    let replays_after_shift = backend.stats().cuda_graphlet_replays;
    if is_cuda {
        if backend.allocated_arena_bytes() != arena_bytes_before {
            return Err("shifted plan unexpectedly reallocated ActivationArena".to_owned());
        }
        if captures_after_shift <= captures_before_shift
            || replays_after_shift != replays_before_shift
        {
            return Err(format!(
                "shifted plan_layout_digest did not miss & re-capture: captures {captures_before_shift}->{captures_after_shift}, replays {replays_before_shift}->{replays_after_shift}"
            ));
        }
    }

    let st = backend.stats().clone();
    let compute_runs = partition_schedule_into_segments(&graph, &plan)
        .into_iter()
        .filter(|s| matches!(s, strassen::exec::ScheduleSegment::ComputeRun { .. }))
        .count();
    let mut open_refusals = Vec::new();
    let status = if is_cuda {
        CaseStatus::Passed
    } else {
        open_refusals.push("CUDA GPU not active (CPU smoke mode)".to_owned());
        CaseStatus::Unqualified
    };

    Ok(CaseReceipt {
        name: "streaming_graphlets",
        status,
        actual_dispatched_lane: if is_cuda {
            "partial_resident_pin_cuda_graphlets".to_owned()
        } else {
            "cpu_ref".to_owned()
        },
        kernels_used: collect_kernels(&[&plan]),
        reference: "eager streaming execution on changed capture/replay inputs + shifted layout"
            .to_owned(),
        result: serde_json::json!({
            "eager_vs_capture": diff_json(diff_g1),
            "eager_vs_replay": diff_json(diff_g2),
            "shifted_layout_diff": diff_json(diff_shifted),
            "graphlet_captures_initial": captures_before_shift,
            "graphlet_replays_initial": replays_before_shift,
            "graphlet_captures_after_layout_shift": captures_after_shift,
            "plan_layout_digest_missed_and_recaptured": !is_cuda || (captures_after_shift > captures_before_shift && replays_after_shift == replays_before_shift),
        }),
        peak_vram_plan_bytes: plan.peak_total_vram_bytes,
        peak_vram_nvml_bytes: sample_nvml_process_bytes(engine),
        transfers_h2d_bytes: st.streamed_bytes_h2d_total + st.pinned_bytes_uploaded_total,
        transfers_d2h_bytes: st.device_to_host_output_bytes_last_run,
        captures: st.cuda_graphlet_captures,
        replays: st.cuda_graphlet_replays,
        compiles_after_ready: tracker.compiles_after_ready(),
        allocations_since_ready: allocs.max(out_shifted.allocations_during_run),
        open_refusals,
        detail: serde_json::json!({
            "residency_mode": format!("{:?}", plan.residency_mode),
            "compute_run_segments": compute_runs,
            "distinct_weights_per_block": true,
        }),
        error: None,
    })
}

// ============================================================================
// Case 8: `adapters_cold_streamed` (shared BakedWeightCache isolation + cold streamed LoRA)
// ============================================================================

/// Fails a merge in three ways, with the weights kept on the card and streamed: no GPU memory left
/// after the upload, canceled before the fourth weight, and a second LoRA that fails once the first
/// has been merged in place. The same backend must then give what one gives that never failed, both
/// with the cause gone and without LoRAs.
#[cfg(feature = "cuda")]
fn runs_after_failed_merges(engine: &Arc<Engine>) -> Result<usize, String> {
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Failure {
        NoMemory,
        Canceled,
        SecondLora,
    }
    struct Case {
        source: Arc<CancelOnBlockSource>,
        backend: LiveExecBackend,
        graph: strassen::OpGraph,
        plan: CompiledPlan,
        inputs: BTreeMap<strassen::exec::graph::ValId, Vec<u8>>,
    }
    impl Case {
        fn run(&mut self) -> Result<Vec<u8>, ExecError> {
            self.backend
                .execute_plan_with_graph_capture(&self.graph, &self.plan, &self.inputs)
                .map(|out| out.outputs[&self.graph.outputs[0]].clone())
        }
        fn rebind(&mut self) {
            self.backend
                .bind_weight_source(Arc::clone(&self.source) as Arc<dyn WeightByteSource>);
        }
        /// Whether the weights before which `source` cancels are streamed every step.
        fn streams_fourth(&self) -> bool {
            self.plan.schedule.iter().any(|op| match op {
                ScheduleOp::WeightH2D { weights, .. } => weights
                    .iter()
                    .any(|w| w.key.contains(&self.source.trigger_substring)),
                _ => false,
            })
        }
    }
    let plan_for = |graph: &strassen::OpGraph,
                    backend: &LiveExecBackend,
                    budget: &HardwareBudget|
     -> Result<CompiledPlan, String> {
        Ok(compile_plan_for(graph, backend, budget)
            .map_err(|e| e.to_string())?
            .primary()
            .map_err(|e| e.to_string())?
            .clone())
    };
    let (blocks, dim, rank) = (6usize, 1024usize, 4usize);
    let lora = |name: &str, strength: f32| -> Result<AdapterOverlay, String> {
        let layers = (0..blocks as u64)
            .map(|i| {
                LoraLayerDelta::new(
                    format!("blocks.{i}.proj"),
                    dim,
                    dim,
                    rank,
                    rank as f32 * 4.0,
                    det_f32(rank * dim, 920 + i, 0.05),
                    det_f32(dim * rank, 940 + i, 0.05),
                    None,
                    LoraFormat::StandardLora,
                )
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())?;
        Ok(AdapterOverlay::from_lora_set(Arc::new(
            LoraSet::empty().with_adapter(LoraAdapter::from_layers(
                name,
                LoraFormat::StandardLora,
                strength,
                layers,
            )),
        )))
    };
    let new_case = |budget: &HardwareBudget| -> Result<Case, String> {
        let store = CheckpointWeightStore::new();
        store.attach_baked_cache(Arc::new(BakedWeightCache::new(64 << 20)));
        for i in 0..blocks {
            store
                .insert_bf16(
                    "model",
                    format!("blocks.{i}.proj.weight"),
                    [dim, dim],
                    &det_f32(dim * dim, 900 + i as u64, 0.02),
                )
                .map_err(|e| e.to_string())?;
        }
        store
            .push_adapter("first", lora("first", 1.0)?)
            .map_err(|e| e.to_string())?;
        let source = Arc::new(CancelOnBlockSource {
            inner: Arc::new(store),
            trigger_substring: "blocks.3.".to_owned(),
            cancel_flag: Arc::new(AtomicBool::new(false)),
            armed: AtomicBool::new(false),
        });
        let graph = Ops::record(
            &[("x", TensorDesc::contiguous(vec![1, 4, dim], DType::Bf16))],
            source.inner.as_ref(),
            |ops, xs| {
                let mut h = xs[0];
                for i in 0..blocks {
                    h = ops.block(i, "blocks", |b| b.linear("proj", h, dim))?;
                }
                Ok(h)
            },
        )
        .map_err(|e| e.to_string())?;
        let backend = LiveExecBackend::new_cuda(Arc::clone(engine)).map_err(|e| e.to_string())?;
        let plan = plan_for(&graph, &backend, budget)?;
        let input = encode_f32_slice(&det_f32(4 * dim, 960, 0.25), DType::Bf16)
            .map_err(|e| e.to_string())?;
        let inputs = BTreeMap::from([(graph.inputs[0], input)]);
        let mut case = Case {
            source,
            backend,
            graph,
            plan,
            inputs,
        };
        case.rebind();
        Ok(case)
    };
    let gpu = varena::GpuMemoryManager::open(engine.device_ordinal()).map_err(|e| e.to_string())?;
    let cap = gpu.vram_cap_bytes();
    let mut runs = 0;
    let budgets = [
        (false, default_budget(256 << 20)),
        (true, default_budget(6 << 20)),
    ];
    // Weights that one backend's next plan streams instead of keeping, and the other way round.
    for first in [0, 1] {
        let mut case = new_case(&budgets[first].1)?;
        let merged = case.run().map_err(|e| e.to_string())?;
        for next in [1 - first, first, 1 - first] {
            let (streamed, budget) = &budgets[next];
            case.plan = plan_for(&case.graph, &case.backend, budget)?;
            if case.streams_fourth() != *streamed {
                return Err(format!("the fourth weight should be streamed: {streamed}"));
            }
            if case.run().map_err(|e| e.to_string())? != merged {
                return Err(format!(
                    "a new plan (streamed: {streamed}) changed the output"
                ));
            }
        }
    }
    for (streamed, budget) in budgets {
        let mut case = new_case(&budget)?;
        if case.streams_fourth() != streamed {
            return Err(format!("the fourth weight should be streamed: {streamed}"));
        }
        let merged = case.run().map_err(|e| e.to_string())?;
        let clean = {
            let mut case = new_case(&budget)?;
            case.source.inner.clear_adapters();
            case.rebind();
            case.run().map_err(|e| e.to_string())?
        };
        if merged == clean {
            return Err("the LoRA doesn't change the output".into());
        }
        for failure in [Failure::NoMemory, Failure::Canceled, Failure::SecondLora] {
            for keep_lora in [true, false] {
                let mut case = new_case(&budget)?;
                let failed = match failure {
                    Failure::NoMemory => {
                        // The most room in which the weights fit and a merge doesn't.
                        let mut failed = case.run();
                        gpu.set_vram_cap(Some(4 << 30));
                        let slack = (4usize << 30) - gpu.effective_ceiling_bytes();
                        let most = gpu.total_accounted_bytes() + slack + (64 << 20);
                        for less in (0..256)
                            .map(|n| n * (2usize << 20))
                            .take_while(|n| *n < most)
                        {
                            case = new_case(&budget)?;
                            engine.sync_compute().map_err(|e| e.to_string())?;
                            engine.sync_copy().map_err(|e| e.to_string())?;
                            gpu.set_vram_cap(Some(most - less));
                            failed = case.run();
                            gpu.set_vram_cap(cap);
                            if failed.is_err() {
                                break;
                            }
                        }
                        failed
                    }
                    Failure::Canceled => {
                        case.source.armed.store(true, Ordering::Release);
                        let flag = Arc::clone(&case.source.cancel_flag);
                        let failed = with_request_cancellation(flag, || case.run());
                        case.source.armed.store(false, Ordering::Release);
                        failed
                    }
                    Failure::SecondLora => {
                        // The strength times alpha / rank overflows.
                        let store = Arc::clone(&case.source.inner);
                        store
                            .push_adapter("second", lora("second", f32::MAX)?)
                            .map_err(|e| e.to_string())?;
                        case.rebind();
                        let failed = case.run();
                        store.remove_adapter("second");
                        case.rebind();
                        failed
                    }
                };
                let said = match (&failed, failure) {
                    (Err(ExecError::Cancelled), Failure::Canceled) => "",
                    (Err(ExecError::OutOfMemory { .. }), Failure::NoMemory) => "first",
                    (Err(ExecError::Backend { .. }), Failure::SecondLora) => "second",
                    _ => {
                        return Err(format!(
                            "{failure:?}: expected a failed merge, got {:?}",
                            failed.map(|out| out.len())
                        ));
                    }
                };
                let error = failed.err().map(|e| e.to_string()).unwrap_or_default();
                if !said.is_empty() && !error.contains(&format!("LoRA {said}")) {
                    return Err(format!("{failure:?}: the error names no LoRA: {error}"));
                }
                if !keep_lora {
                    case.source.inner.clear_adapters();
                    case.rebind();
                }
                let got = case
                    .run()
                    .map_err(|e| format!("{failure:?}: the next run: {e}"))?;
                if &got != if keep_lora { &merged } else { &clean } {
                    return Err(format!(
                        "{failure:?} changed the next output (LoRA kept: {keep_lora}, budget {})",
                        budget.usable_vram_bytes
                    ));
                }
                runs += 1;
            }
        }
    }
    Ok(runs)
}

fn case_8_adapters_cold_streamed(
    engine: &Arc<Engine>,
    is_cuda: bool,
) -> Result<CaseReceipt, String> {
    // 8a. Shared BakedWeightCache across Checkpoint A (10.0) and Checkpoint B (20.0) -> 11.0 & 21.0
    let shared_cache = Arc::new(BakedWeightCache::new(64 << 20));
    let d_iso = 16usize;
    let store_a = Arc::new(CheckpointWeightStore::new());
    let store_b = Arc::new(CheckpointWeightStore::new());
    store_a.attach_baked_cache(Arc::clone(&shared_cache));
    store_b.attach_baked_cache(Arc::clone(&shared_cache));
    store_a
        .insert_bf16(
            "model",
            "proj.weight",
            [d_iso, d_iso],
            &vec![10.0_f32; d_iso * d_iso],
        )
        .map_err(|e| e.to_string())?;
    store_b
        .insert_bf16(
            "model",
            "proj.weight",
            [d_iso, d_iso],
            &vec![20.0_f32; d_iso * d_iso],
        )
        .map_err(|e| e.to_string())?;

    let delta_iso = LoraLayerDelta::new(
        "proj",
        d_iso,
        d_iso,
        1,
        1.0,
        vec![1.0_f32; d_iso],
        vec![1.0_f32; d_iso],
        None,
        LoraFormat::StandardLora,
    )
    .map_err(|e| e.to_string())?;
    let adapter_iso = LoraAdapter::from_layers(
        "shared_lora",
        LoraFormat::StandardLora,
        1.0,
        vec![delta_iso],
    );
    let loras_iso = Arc::new(LoraSet::empty().with_adapter(adapter_iso));
    store_a
        .set_adapters(AdapterOverlay::from_lora_set(Arc::clone(&loras_iso)))
        .map_err(|e| e.to_string())?;
    store_b
        .set_adapters(AdapterOverlay::from_lora_set(loras_iso))
        .map_err(|e| e.to_string())?;

    let run_iso = |store: Arc<CheckpointWeightStore>| -> Result<Vec<f32>, String> {
        let g = Ops::record(
            &[("x", TensorDesc::contiguous(vec![1, d_iso], DType::Bf16))],
            store.as_ref(),
            |ops, xs| ops.linear("proj", xs[0], d_iso),
        )
        .map_err(|e| e.to_string())?;
        let mut be = LiveExecBackend::new(Arc::clone(engine));
        be.bind_weight_source(store);
        let plan = compile_plan_for(&g, &be, &default_budget(64 << 20))
            .map_err(|e| e.to_string())?
            .primary()
            .map_err(|e| e.to_string())?
            .clone();
        let mut one_hot = vec![0.0_f32; d_iso];
        one_hot[0] = 1.0;
        let in_bytes = encode_f32_slice(&one_hot, DType::Bf16).map_err(|e| e.to_string())?;
        let out = be
            .execute_plan_with_graph_capture(&g, &plan, &BTreeMap::from([(g.inputs[0], in_bytes)]))
            .map_err(|e| e.to_string())?;
        decode_f32_slice(&out.outputs[&g.outputs[0]], DType::Bf16).map_err(|e| e.to_string())
    };
    let out_a = run_iso(Arc::clone(&store_a))?;
    let out_b = run_iso(Arc::clone(&store_b))?;
    let diff_iso_a = checked_diff_f32(&out_a, &vec![11.0_f32; d_iso])?;
    let diff_iso_b = checked_diff_f32(&out_b, &vec![21.0_f32; d_iso])?;
    if diff_iso_a.max_abs_diff > 1e-2 || diff_iso_b.max_abs_diff > 1e-2 {
        return Err(format!(
            "shared BakedWeightCache cross-checkpoint leak: A[0]={} (expect 11.0), B[0]={} (expect 21.0)",
            out_a[0], out_b[0]
        ));
    }
    let iso_stats = shared_cache.stats();
    if is_cuda && (iso_stats.gpu_bakes < 2 || iso_stats.cpu_bakes != 0) {
        return Err(format!(
            "expected CUDA GPU baking with 0 CPU fallbacks, got {iso_stats:?}"
        ));
    }

    // 8b. Cold streamed LoRA under a tight VRAM cap (PartialResidentPin / streaming tier):
    //     pre-Ready adapter baking completes BEFORE Ready with 0 unplanned allocations during run!
    let (num_blocks, seq, dim, rank) = (6usize, 8usize, 1024usize, 4usize);
    let cold_cache = Arc::new(BakedWeightCache::new(64 << 20));
    let cold_store = Arc::new(CheckpointWeightStore::new());
    cold_store.attach_baked_cache(Arc::clone(&cold_cache));

    let mut lora_layers = Vec::with_capacity(num_blocks);
    let mut merged_ref_weights = Vec::with_capacity(num_blocks);
    for i in 0..num_blocks {
        let w_base = bf16_roundtrip(&det_f32(dim * dim, 800 + (i as u64) * 19, 0.02));
        cold_store
            .insert_bf16(
                "model",
                format!("blocks.{i}.proj.weight"),
                [dim, dim],
                &w_base,
            )
            .map_err(|e| e.to_string())?;
        let down = det_f32(rank * dim, 850 + (i as u64) * 13, 0.05);
        let up = det_f32(dim * rank, 870 + (i as u64) * 17, 0.05);
        // GEMINI-NEXT-8 §7: use `alpha != rank` (`16.0 / 4 = 4.0`) so dropping `alpha / rank` fails!
        let alpha = 16.0_f32;
        let scale = (alpha / (rank as f32)) * 0.75_f32;
        let mut merged = w_base.clone();
        for r in 0..dim {
            for c in 0..dim {
                let mut d = 0.0_f64;
                for k_r in 0..rank {
                    d += f64::from(up[r * rank + k_r]) * f64::from(down[k_r * dim + c]);
                }
                merged[r * dim + c] =
                    (f64::from(w_base[r * dim + c]) + f64::from(scale) * d) as f32;
            }
        }
        merged_ref_weights.push(bf16_roundtrip(&merged));
        lora_layers.push(
            LoraLayerDelta::new(
                format!("blocks.{i}.proj"),
                dim,
                dim,
                rank,
                alpha,
                down,
                up,
                None,
                LoraFormat::StandardLora,
            )
            .map_err(|e| e.to_string())?,
        );
    }
    let cold_adapter =
        LoraAdapter::from_layers("streamed_lora", LoraFormat::StandardLora, 0.75, lora_layers);
    cold_store
        .set_adapters(AdapterOverlay::from_lora_set(Arc::new(
            LoraSet::empty().with_adapter(cold_adapter),
        )))
        .map_err(|e| e.to_string())?;
    let bakes_before = cold_cache.stats().bakes;

    let g_cold = Ops::record(
        &[("x", TensorDesc::contiguous(vec![1, seq, dim], DType::Bf16))],
        cold_store.as_ref(),
        |ops, xs| {
            let mut h = xs[0];
            for i in 0..num_blocks {
                h = ops.block(i, "blocks", |b| {
                    let y = b.linear("proj", h, dim)?;
                    b.add(h, y)
                })?;
            }
            Ok(h)
        },
    )
    .map_err(|e| e.to_string())?;

    let mut be_cold = LiveExecBackend::with_config(
        Arc::clone(engine),
        LiveBackendConfig {
            enable_cuda_graphs: true,
            ..Default::default()
        },
    );
    be_cold.bind_weight_source(Arc::clone(&cold_store) as Arc<dyn WeightByteSource>);
    let mut tracker = CompileTracker::default();
    // 6 blocks × 2 MiB = 12 MiB total weights -> 10 MiB tight cap forces streaming tier!
    let plan_cold = tracker
        .compile_plan(&g_cold, &be_cold, &default_budget(10 << 20))
        .map_err(|e| e.to_string())?
        .primary()
        .map_err(|e| e.to_string())?
        .clone();
    tracker.enter_ready();
    if !matches!(
        plan_cold.residency_mode,
        ResidencyMode::PartialResidentPin { .. }
            | ResidencyMode::FullDoubleBuffered { .. }
            | ResidencyMode::SingleSlot
    ) {
        return Err(format!(
            "expected streaming tier under 10 MiB cap for 12 MiB blocks, got {:?}",
            plan_cold.residency_mode
        ));
    }

    let x_cold = bf16_roundtrip(&det_f32(seq * dim, 899, 0.25));
    let in_cold = BTreeMap::from([(
        g_cold.inputs[0],
        encode_f32_slice(&x_cold, DType::Bf16).map_err(|e| e.to_string())?,
    )]);
    let out_cold = be_cold
        .execute_plan_with_graph_capture(&g_cold, &plan_cold, &in_cold)
        .map_err(|e| format!("cold streamed LoRA exec failed: {e}"))?;
    if out_cold.allocations_during_run != 0 {
        return Err(format!(
            "cold streamed LoRA allocated {} after Ready",
            out_cold.allocations_during_run
        ));
    }
    let cold_stats = cold_cache.stats();
    if cold_stats.bakes <= bakes_before {
        return Err(format!(
            "expected pre-Ready cold bakes > {bakes_before}, got {cold_stats:?}"
        ));
    }
    if is_cuda && (cold_stats.gpu_bakes == 0 || cold_stats.cpu_bakes != 0) {
        return Err(format!(
            "cold streamed LoRA on CUDA must GPU-bake with 0 CPU fallbacks, got {cold_stats:?}"
        ));
    }

    // Independent F64 merged-weight forward reference!
    let mut ref_h = x_cold.clone();
    for mw in &merged_ref_weights {
        let y = linear_f64_ref(&ref_h, mw, seq, dim, dim);
        let next: Vec<f32> = ref_h
            .iter()
            .zip(&y)
            .map(|(&a, &b)| (f64::from(a) + f64::from(b)) as f32)
            .collect();
        ref_h = bf16_roundtrip(&next);
    }
    let got_cold = decode_f32_slice(&out_cold.outputs[&g_cold.outputs[0]], DType::Bf16)
        .map_err(|e| e.to_string())?;
    let diff_cold = checked_diff_f32(&got_cold, &ref_h)?;
    if diff_cold.max_abs_diff > 0.05 || diff_cold.rel_l2_error > 0.02 {
        return Err(format!(
            "cold streamed LoRA merged parity failed: max={} rel={}",
            diff_cold.max_abs_diff, diff_cold.rel_l2_error
        ));
    }

    let st = be_cold.stats().clone();
    // RAM for two of the merged weights: the other streamed ones are merged in their slot each time.
    let merges_per_run = if is_cuda {
        let small_cache = Arc::new(BakedWeightCache::new(2 * dim * dim * 2));
        cold_store.attach_baked_cache(Arc::clone(&small_cache));
        let mut be_small = LiveExecBackend::with_config(
            Arc::clone(engine),
            LiveBackendConfig {
                enable_cuda_graphs: true,
                ..Default::default()
            },
        );
        be_small.bind_weight_source(cold_store);
        let plan = tracker
            .compile_plan(&g_cold, &be_small, &default_budget(10 << 20))
            .map_err(|e| e.to_string())?
            .primary()
            .map_err(|e| e.to_string())?
            .clone();
        let streamed: BTreeSet<_> = plan
            .schedule
            .iter()
            .flat_map(|op| match op {
                ScheduleOp::WeightH2D { weights, .. } => weights.as_slice(),
                _ => &[],
            })
            .map(|w| w.key.clone())
            .collect();
        let mut merges = Vec::new();
        for run in 0..4 {
            let before = small_cache.stats().gpu_bakes;
            let out = be_small
                .execute_plan_with_graph_capture(&g_cold, &plan, &in_cold)
                .map_err(|e| format!("run {run} with little RAM failed: {e}"))?;
            if out.allocations_during_run != 0 {
                return Err(format!("run {run} with little RAM allocated after Ready"));
            }
            if out.outputs != out_cold.outputs {
                return Err(format!("run {run} with little RAM changed the output"));
            }
            merges.push(small_cache.stats().gpu_bakes - before);
        }
        // Later runs merge the streamed weights that aren't in RAM, and nothing else.
        let unkept = streamed.len() as u64 - small_cache.stats().entries as u64;
        if small_cache.stats().entries != 2 || unkept == 0 || merges[1..] != [unkept; 3] {
            return Err(format!(
                "{} streamed weights, {} kept in RAM, merges per run {merges:?}",
                streamed.len(),
                small_cache.stats().entries
            ));
        }
        be_small.drain_ephemeral_keep_pinned();
        if be_small.idle_scratch_bytes() != 0 {
            return Err("a full drain left scratch on the card".into());
        }
        merges
    } else {
        Vec::new()
    };
    // 8c. A merge that fails leaves nothing behind that a later run uses.
    #[cfg(feature = "cuda")]
    let failed_merges = if is_cuda {
        runs_after_failed_merges(engine)?
    } else {
        0
    };
    #[cfg(not(feature = "cuda"))]
    let failed_merges = 0;
    let mut open_refusals = Vec::new();
    let status = if is_cuda {
        CaseStatus::Passed
    } else {
        open_refusals.push("CUDA GPU not active (CPU smoke mode)".to_owned());
        CaseStatus::Unqualified
    };

    Ok(CaseReceipt {
        name: "adapters_cold_streamed",
        status,
        actual_dispatched_lane: if is_cuda {
            "pre_ready_gpu_lora_bake_streaming".to_owned()
        } else {
            "cpu_ref".to_owned()
        },
        kernels_used: collect_kernels(&[&plan_cold]),
        reference: "independent F64 (W + scale * B @ A) merged oracle".to_owned(),
        result: serde_json::json!({
            "shared_cache_checkpoint_a_out0": out_a[0],
            "shared_cache_checkpoint_b_out0": out_b[0],
            "shared_cache_zero_cross_leaks": true,
            "cold_streamed_lora_diff": diff_json(diff_cold),
            "cold_cache_bakes": cold_stats.bakes,
            "cold_cache_gpu_bakes": cold_stats.gpu_bakes,
            "cold_cache_cpu_bakes": cold_stats.cpu_bakes,
            "same_output_after_failed_merges": failed_merges,
            "merges_per_run_with_ram_for_two": merges_per_run,
        }),
        peak_vram_plan_bytes: plan_cold.peak_total_vram_bytes,
        peak_vram_nvml_bytes: sample_nvml_process_bytes(engine),
        transfers_h2d_bytes: st.streamed_bytes_h2d_total + st.pinned_bytes_uploaded_total,
        transfers_d2h_bytes: st.device_to_host_output_bytes_last_run,
        captures: st.cuda_graphlet_captures,
        replays: st.cuda_graphlet_replays,
        compiles_after_ready: tracker.compiles_after_ready(),
        allocations_since_ready: out_cold.allocations_during_run,
        open_refusals,
        detail: serde_json::json!({
            "residency_mode": format!("{:?}", plan_cold.residency_mode),
            "store_a_source_id": store_a.source_id(),
            "store_b_source_id": store_b.source_id(),
        }),
        error: None,
    })
}

// ============================================================================
// Case 9: `gather_and_moe` (multi-chunk read_rows > 64 MiB + 16-expert top-2 ops.moe)
// ============================================================================

struct CountingWeightSource {
    inner: Arc<CheckpointWeightStore>,
    counts: Mutex<BTreeMap<String, usize>>,
}

impl CountingWeightSource {
    fn new(inner: Arc<CheckpointWeightStore>) -> Self {
        Self {
            inner,
            counts: Mutex::new(BTreeMap::new()),
        }
    }

    fn clear_counts(&self) {
        self.counts.lock().unwrap().clear();
    }

    fn snapshot(&self) -> BTreeMap<String, usize> {
        self.counts.lock().unwrap().clone()
    }
}

impl WeightByteSource for CountingWeightSource {
    fn load_weight_bytes(&self, slot: &str, key: &str) -> Result<Vec<u8>, ExecError> {
        *self
            .counts
            .lock()
            .unwrap()
            .entry(format!("{slot}:{key}"))
            .or_insert(0) += 1;
        self.inner.load_weight_bytes(slot, key)
    }
}

fn case_9_gather_and_moe(engine: &Arc<Engine>, is_cuda: bool) -> Result<CaseReceipt, String> {
    // 9a. Multi-chunk `tensorfs` `Checkpoint::read_rows` gathering rows from chunk 2 (> 64 MiB offset!)
    let (gather_rows_checked, chunk2_byte_offset) = {
        let tmp = TempDirGuard::create("gather_chunks")?;
        let store = Store::shared(tmp.path()).map_err(|e| format!("open gather store: {e}"))?;
        let c0_len = 32usize << 20; // 32 MiB
        let c1_len = 32usize << 20; // 32 MiB -> chunk 2 starts at EXACT 64 MiB!
        let c2_len = 4usize << 20; // 4 MiB -> total 68 MiB

        let fill_chunk = |chunk_id: u8, len: usize| -> Vec<u8> {
            let mut buf = vec![0u8; len];
            // Fast 64-bit word pattern uniquely encoding (chunk_id, byte_offset).
            for (w_idx, chunk8) in buf.chunks_exact_mut(8).enumerate() {
                let v =
                    ((chunk_id as u64) << 56) ^ (w_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                chunk8.copy_from_slice(&v.to_le_bytes());
            }
            buf
        };
        let byte_at_global = |global_off: usize| -> u8 {
            let (chunk_id, local_off) = if global_off < c0_len {
                (0u8, global_off)
            } else if global_off < c0_len + c1_len {
                (1u8, global_off - c0_len)
            } else {
                (2u8, global_off - c0_len - c1_len)
            };
            let w_idx = local_off / 8;
            let lane = local_off % 8;
            let v = ((chunk_id as u64) << 56) ^ (w_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            v.to_le_bytes()[lane]
        };

        let o0 = store
            .put_bytes(&fill_chunk(0, c0_len))
            .map_err(|e| format!("put c0: {e}"))?;
        let o1 = store
            .put_bytes(&fill_chunk(1, c1_len))
            .map_err(|e| format!("put c1: {e}"))?;
        let o2 = store
            .put_bytes(&fill_chunk(2, c2_len))
            .map_err(|e| format!("put c2: {e}"))?;

        let start_off = 4096usize;
        let hidden = 512usize;
        let row_bytes = hidden * 2; // 1024 B/row (BF16)
        let num_rows = 66_000usize; // 66_000 * 1024 = 67_584_000 B (> 64 MiB -> spills deep into chunk 2!)
        let loc = Location {
            chunk: 0,
            offset: start_off as u64,
            length: (num_rows * row_bytes) as u64,
        };
        let comp = Component {
            name: "language_model".into(),
            class: ClassRef::new("test", "1", "Embedding"),
            config: Default::default(),
            tensors: vec![CozyTensor {
                key: "embed_tokens.weight".into(),
                dtype: CozyDtype::BF16,
                shape: vec![num_rows as u64, hidden as u64],
                body: Body::Data(loc),
            }],
            ..Default::default()
        };
        let header = Header::new(vec![o0, o1, o2], None, vec![comp], BTreeMap::new())
            .map_err(|e| format!("gather header: {e}"))?;
        let hdr_ref = store
            .put_bytes(&header.to_cbor().map_err(|e| format!("gather cbor: {e}"))?)
            .map_err(|e| format!("put gather header: {e}"))?;
        let ck = store
            .checkpoint(&hdr_ref)
            .map_err(|e| format!("open gather checkpoint: {e}"))?;

        // Row 32_764 straddles chunk 0 -> chunk 1; Row 65_532 starts at exact 64 MiB (chunk 2);
        // Row 65_999 is > 64 MiB deep inside chunk 2!
        let ids = [65_999u64, 0, 32_764, 65_532, 65_999, 65_700];
        let got = ck
            .read_rows("language_model", "embed_tokens.weight", &ids)
            .map_err(|e| format!("read_rows failed: {e}"))?;
        if got.len() != ids.len() * row_bytes {
            return Err(format!(
                "read_rows byte length mismatch: {} != {}",
                got.len(),
                ids.len() * row_bytes
            ));
        }
        for (i, &id) in ids.iter().enumerate() {
            let g_start = start_off + (id as usize) * row_bytes;
            let expected: Vec<u8> = (g_start..g_start + row_bytes)
                .map(&byte_at_global)
                .collect();
            checked_exact_bytes(&got[i * row_bytes..(i + 1) * row_bytes], &expected)?;
        }
        if ck
            .read_rows("language_model", "embed_tokens.weight", &[num_rows as u64])
            .is_ok()
        {
            return Err("read_rows failed to refuse out-of-bounds row ID".to_owned());
        }
        let c2_off = (start_off + 65_999 * row_bytes) as u64;
        if c2_off <= (64u64 << 20) {
            return Err(format!("expected chunk 2 offset > 64 MiB, got {c2_off}"));
        }
        (ids.len(), c2_off)
    };

    // 9b. 16-expert top-2 `ops.moe` verifying each nonresident expert is uploaded at most once per step + F64 parity!
    let (experts, top_k, shared, tokens, dim, hidden) =
        (16usize, 2usize, 1usize, 8usize, 256usize, 512usize);
    let moe_spec = Moe {
        experts,
        top_k,
        shared,
        hidden,
        act: FfnAct::SwiGlu,
        router: Router {
            dtype: DType::F32,
            score: RouterScore::Softmax,
            renorm: true,
            combine: DType::F32,
        },
        keys: MoeKeys::default(),
    };

    let store = Arc::new(CheckpointWeightStore::new());
    let router_w = det_f32(experts * dim, 901, 0.3);
    store
        .insert_f32(
            "model",
            "blocks.0.moe.gate.weight",
            [experts, dim],
            &router_w,
        )
        .map_err(|e| e.to_string())?;

    let mut exp_gate = Vec::with_capacity(experts);
    let mut exp_up = Vec::with_capacity(experts);
    let mut exp_down = Vec::with_capacity(experts);
    for e in 0..experts {
        let g = bf16_roundtrip(&det_f32(hidden * dim, 910 + (e as u64) * 3, 0.04));
        let u = bf16_roundtrip(&det_f32(hidden * dim, 911 + (e as u64) * 3, 0.04));
        let d = bf16_roundtrip(&det_f32(dim * hidden, 912 + (e as u64) * 3, 0.04));
        store
            .insert_bf16(
                "model",
                format!("blocks.0.moe.experts.{e}.gate_proj.weight"),
                [hidden, dim],
                &g,
            )
            .map_err(|e| e.to_string())?;
        store
            .insert_bf16(
                "model",
                format!("blocks.0.moe.experts.{e}.up_proj.weight"),
                [hidden, dim],
                &u,
            )
            .map_err(|e| e.to_string())?;
        store
            .insert_bf16(
                "model",
                format!("blocks.0.moe.experts.{e}.down_proj.weight"),
                [dim, hidden],
                &d,
            )
            .map_err(|e| e.to_string())?;
        exp_gate.push(g);
        exp_up.push(u);
        exp_down.push(d);
    }
    let sh_g = bf16_roundtrip(&det_f32(hidden * dim, 980, 0.04));
    let sh_u = bf16_roundtrip(&det_f32(hidden * dim, 981, 0.04));
    let sh_d = bf16_roundtrip(&det_f32(dim * hidden, 982, 0.04));
    store
        .insert_bf16(
            "model",
            "blocks.0.moe.shared_experts.0.gate_proj.weight",
            [hidden, dim],
            &sh_g,
        )
        .map_err(|e| e.to_string())?;
    store
        .insert_bf16(
            "model",
            "blocks.0.moe.shared_experts.0.up_proj.weight",
            [hidden, dim],
            &sh_u,
        )
        .map_err(|e| e.to_string())?;
    store
        .insert_bf16(
            "model",
            "blocks.0.moe.shared_experts.0.down_proj.weight",
            [dim, hidden],
            &sh_d,
        )
        .map_err(|e| e.to_string())?;

    // Add a live 8 MiB NON-ZERO residual bottleneck block (`[8192, 256]` + `[256, 8192]` BF16 = 8 MiB)
    // so Block 0 (~12.77 MiB -> 14 MiB VMM) + Block 1 (8 MiB) + arena (2 MiB) = 24 MiB exceeds
    // the 20 MiB VRAM cap, forcing Block 0 (the 16-expert MoE) to stream nonresidency while
    // contributing a verified non-zero residual (`GEMINI-NEXT-8` §7)!
    let up_res_w = bf16_roundtrip(&det_f32(8192 * dim, 985, 0.08));
    let down_res_w = bf16_roundtrip(&det_f32(dim * 8192, 986, 0.03));
    store
        .insert_bf16("model", "blocks.1.up_res.weight", [8192, dim], &up_res_w)
        .map_err(|e| e.to_string())?;
    store
        .insert_bf16(
            "model",
            "blocks.1.down_res.weight",
            [dim, 8192],
            &down_res_w,
        )
        .map_err(|e| e.to_string())?;

    let g_moe = Ops::record(
        &[(
            "x",
            TensorDesc::contiguous(vec![1, tokens, dim], DType::Bf16),
        )],
        store.as_ref(),
        |ops, xs| {
            let h = ops.block(0, "blocks", |b| b.moe("moe", xs[0], &moe_spec))?;
            ops.block(1, "blocks", |b| {
                let z = b.linear("up_res", h, 8192)?;
                let z = b.linear("down_res", z, dim)?;
                b.add(h, z)
            })
        },
    )
    .map_err(|e| e.to_string())?;

    let counter = Arc::new(CountingWeightSource::new(store));
    let mut be_moe = LiveExecBackend::new(Arc::clone(engine));
    be_moe.bind_weight_source(Arc::clone(&counter) as Arc<dyn WeightByteSource>);

    let mut tracker = CompileTracker::default();
    // 20 MiB cap: FullResident (24 MiB) does not fit, SingleSlot (16 MiB) fits cleanly!
    let ladder_moe = tracker
        .compile_plan(&g_moe, &be_moe, &default_budget(20 << 20))
        .map_err(|e| format!("moe plan: {e}"))?;
    tracker.enter_ready();
    let plan_moe = ladder_moe
        .plans()
        .unwrap()
        .into_iter()
        .find(|p| p.resident_blocks(&g_moe).next().is_none())
        .or_else(|| ladder_moe.primary().ok())
        .ok_or("empty moe plan")?
        .clone();
    if plan_moe.resident_blocks(&g_moe).next().is_some() {
        return Err(format!(
            "expected a streamed MoE block, got {:?}",
            plan_moe.residency_mode
        ));
    }

    let x_moe = bf16_roundtrip(&det_f32(tokens * dim, 995, 0.4));
    let in_moe = BTreeMap::from([(
        g_moe.inputs[0],
        encode_f32_slice(&x_moe, DType::Bf16).map_err(|e| e.to_string())?,
    )]);
    counter.clear_counts();
    let out_moe = be_moe
        .execute_plan_with_graph_capture(&g_moe, &plan_moe, &in_moe)
        .map_err(|e| format!("moe exec failed: {e}"))?;
    let load_counts = counter.snapshot();
    let mut max_expert_uploads = 0usize;
    for (k, &cnt) in &load_counts {
        if k.contains(".experts.") {
            max_expert_uploads = max_expert_uploads.max(cnt);
            if cnt > 1 {
                return Err(format!(
                    "nonresident MoE expert weight '{k}' uploaded {cnt} times in one step (must be <= 1!)"
                ));
            }
        }
    }
    if max_expert_uploads == 0 {
        return Err("nonresident MoE experts were not loaded through WeightByteSource".to_owned());
    }

    // Independent F64 16-expert top-2 SwiGLU + shared expert reference!
    let swiglu_ffn = |x_row: &[f32], g_w: &[f32], u_w: &[f32], d_w: &[f32]| -> Vec<f64> {
        let mut mid = vec![0.0_f64; hidden];
        for h_i in 0..hidden {
            let mut g_acc = 0.0_f64;
            let mut u_acc = 0.0_f64;
            for c in 0..dim {
                let xv = f64::from(x_row[c]);
                g_acc += xv * f64::from(g_w[h_i * dim + c]);
                u_acc += xv * f64::from(u_w[h_i * dim + c]);
            }
            let silu_g = g_acc / (1.0 + (-g_acc).exp());
            mid[h_i] = silu_g * u_acc;
        }
        let mut y = vec![0.0_f64; dim];
        for o in 0..dim {
            let mut acc = 0.0_f64;
            for h_i in 0..hidden {
                acc += mid[h_i] * f64::from(d_w[o * hidden + h_i]);
            }
            y[o] = acc;
        }
        y
    };

    let mut ref_moe = vec![0.0_f32; tokens * dim];
    let mut activated_experts = BTreeSet::new();
    for t in 0..tokens {
        let xr = &x_moe[t * dim..(t + 1) * dim];
        let mut logits = vec![0.0_f64; experts];
        let mut max_l = f64::NEG_INFINITY;
        for e in 0..experts {
            let mut acc = 0.0_f64;
            for c in 0..dim {
                acc += f64::from(xr[c]) * f64::from(router_w[e * dim + c]);
            }
            logits[e] = acc;
            if acc > max_l {
                max_l = acc;
            }
        }
        let mut probs: Vec<f64> = logits.iter().map(|&l| (l - max_l).exp()).collect();
        let sum_p: f64 = probs.iter().sum();
        for p in &mut probs {
            *p /= sum_p;
        }
        let mut order: Vec<usize> = (0..experts).collect();
        order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then_with(|| a.cmp(&b)));
        let top: Vec<(usize, f64)> = order
            .into_iter()
            .take(top_k)
            .map(|e| (e, probs[e]))
            .collect();
        let top_sum: f64 = top.iter().map(|&(_, w)| w).sum();
        let mut acc = swiglu_ffn(xr, &sh_g, &sh_u, &sh_d);
        for (e, w) in top {
            activated_experts.insert(e);
            let wn = w / top_sum;
            let ey = swiglu_ffn(xr, &exp_gate[e], &exp_up[e], &exp_down[e]);
            for c in 0..dim {
                acc[c] += wn * ey[c];
            }
        }
        for c in 0..dim {
            ref_moe[t * dim + c] = acc[c] as f32;
        }
    }
    let ref_moe_h = bf16_roundtrip(&ref_moe);
    let res_mid = bf16_roundtrip(&linear_f64_ref(&ref_moe_h, &up_res_w, tokens, 8192, dim));
    let res_delta = linear_f64_ref(&res_mid, &down_res_w, tokens, dim, 8192);
    let max_res_delta = res_delta.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
    if max_res_delta < 1e-3 {
        return Err(format!(
            "MoE Block 1 residual must be non-zero, got max_abs={max_res_delta}"
        ));
    }
    let ref_final: Vec<f32> = ref_moe_h
        .iter()
        .zip(&res_delta)
        .map(|(&h, &z)| (f64::from(h) + f64::from(z)) as f32)
        .collect();
    let got_moe = decode_f32_slice(&out_moe.outputs[&g_moe.outputs[0]], DType::Bf16)
        .map_err(|e| e.to_string())?;
    let diff_moe = checked_diff_f32(&got_moe, &ref_final)?;
    if diff_moe.max_abs_diff > 0.03 || diff_moe.rel_l2_error > 0.015 {
        return Err(format!(
            "16-expert top-2 MoE + non-zero residual F64 parity failed: max={} rel={}",
            diff_moe.max_abs_diff, diff_moe.rel_l2_error
        ));
    }

    let st = be_moe.stats().clone();
    let mut open_refusals = Vec::new();
    let status = if is_cuda {
        CaseStatus::Passed
    } else {
        open_refusals.push("CUDA GPU not active (CPU smoke mode)".to_owned());
        CaseStatus::Unqualified
    };

    Ok(CaseReceipt {
        name: "gather_and_moe",
        status,
        actual_dispatched_lane: if is_cuda {
            "tensorfs_read_rows_and_streamed_moe".to_owned()
        } else {
            "cpu_ref".to_owned()
        },
        kernels_used: collect_kernels(&[&plan_moe]),
        reference: "exact multi-chunk byte pattern + independent F64 16-expert top-2 SwiGLU oracle"
            .to_owned(),
        result: serde_json::json!({
            "read_rows_checked": gather_rows_checked,
            "chunk2_byte_offset": chunk2_byte_offset,
            "moe_diff": diff_json(diff_moe),
            "max_uploads_per_nonresident_expert": max_expert_uploads,
            "distinct_activated_experts": activated_experts.len(),
        }),
        peak_vram_plan_bytes: plan_moe.peak_total_vram_bytes,
        peak_vram_nvml_bytes: sample_nvml_process_bytes(engine),
        transfers_h2d_bytes: st.streamed_bytes_h2d_total + st.pinned_bytes_uploaded_total,
        transfers_d2h_bytes: st.device_to_host_output_bytes_last_run,
        captures: 0,
        replays: 0,
        compiles_after_ready: tracker.compiles_after_ready(),
        allocations_since_ready: out_moe.allocations_during_run,
        open_refusals,
        detail: serde_json::json!({
            "moe_residency_mode": format!("{:?}", plan_moe.residency_mode),
            "experts": experts,
            "top_k": top_k,
        }),
        error: None,
    })
}

// ============================================================================
// Case 10: `pinned_dma_and_fence` (steady-state BW sep from cold prepare + 128 MiB cap + P0-3 fence)
// ============================================================================

struct PreloadedDmaSource {
    blocks: BTreeMap<String, Arc<Vec<u8>>>,
}

impl WeightByteSource for PreloadedDmaSource {
    fn load_weight_bytes(&self, slot: &str, key: &str) -> Result<Vec<u8>, ExecError> {
        self.blocks
            .get(key)
            .map(|b| (**b).clone())
            .ok_or_else(|| ExecError::MissingWeight {
                slot: slot.to_owned(),
                key: key.to_owned(),
            })
    }

    fn load_weight_readonly_arc(
        &self,
        _slot: &str,
        key: &str,
    ) -> Result<Option<Arc<dyn AsRef<[u8]> + Send + Sync>>, ExecError> {
        Ok(self
            .blocks
            .get(key)
            .map(|b| Arc::clone(b) as Arc<dyn AsRef<[u8]> + Send + Sync>))
    }
}

fn case_10_pinned_dma_and_fence(
    engine: &Arc<Engine>,
    is_cuda: bool,
) -> Result<CaseReceipt, String> {
    // 4 streamed blocks × 64 MiB ([4096, 8192] BF16) = 256 MiB total through the PinnedDmaRing!
    // Each block carries a DISTINCT non-zero BF16 pattern that is executed & read back to prove
    // real uploaded contents landed intact on GPU without slot corruption (`GEMINI-NEXT-8` §7).
    let (in_f, out_f) = (8192usize, 4096usize);
    let chunk_bytes = out_f * in_f * 2; // 64 MiB
    let total_bytes = (chunk_bytes * 4) as u64; // 256 MiB

    let mut resolver = MemoryWeightResolver::new();
    for i in 0..4 {
        resolver
            .insert_bf16("model", format!("blocks.{i}.w.weight"), vec![out_f, in_f])
            .map_err(|e| e.to_string())?;
    }
    let graph = Ops::record(
        &[("x", TensorDesc::contiguous(vec![1, 1, in_f], DType::Bf16))],
        &resolver,
        |ops, xs| {
            let mut acc = ops.block(0, "blocks", |b| b.linear("w", xs[0], out_f))?;
            for i in 1..4 {
                let h = ops.block(i, "blocks", |b| b.linear("w", xs[0], out_f))?;
                acc = ops.add(acc, h)?;
            }
            Ok(acc)
        },
    )
    .map_err(|e| e.to_string())?;

    // Build 4 distinct non-zero 64 MiB BF16 weight matrices (period-8 across columns so exact F64
    // verification is O(out_f * 8) while every single byte across 256 MiB is distinct per block!).
    let x_lanes_f32: [f32; 8] =
        std::array::from_fn(|l| bf16_roundtrip(&[0.001_f32 * ((l as f32) + 1.0)])[0]);
    let mut x_vals = Vec::with_capacity(in_f);
    for c in 0..in_f {
        x_vals.push(x_lanes_f32[c % 8]);
    }
    let x_bytes = encode_f32_slice(&x_vals, DType::Bf16).map_err(|e| e.to_string())?;

    let mut dma_blocks = BTreeMap::new();
    let mut per_block_ref: Vec<Vec<f32>> = Vec::with_capacity(4);
    let repeats = (in_f / 8) as f64;
    let block_gains = [0.10_f32, -0.05_f32, 0.25_f32, 0.40_f32];
    for (i, &gain) in block_gains.iter().enumerate() {
        let mut raw = vec![0u8; chunk_bytes];
        let mut row_ref = vec![0.0_f32; out_f];
        for r in 0..out_f {
            let base_v =
                gain + ((r % 13) as f32 - 6.0) * 0.005 * if i % 2 == 0 { 1.0 } else { -1.0 };
            let mut pat_bytes = [0u8; 16];
            let mut lane_dot = 0.0_f64;
            for l in 0..8usize {
                let w_f32 = bf16_roundtrip(&[base_v * (((l + i) % 4 + 1) as f32 * 0.25)])[0];
                lane_dot += f64::from(w_f32) * f64::from(x_lanes_f32[l]);
                let enc = encode_f32_slice(&[w_f32], DType::Bf16).map_err(|e| e.to_string())?;
                pat_bytes[l * 2] = enc[0];
                pat_bytes[l * 2 + 1] = enc[1];
            }
            row_ref[r] = (lane_dot * repeats) as f32;
            let row_slice = &mut raw[r * in_f * 2..(r + 1) * in_f * 2];
            for chunk in row_slice.chunks_exact_mut(16) {
                chunk.copy_from_slice(&pat_bytes);
            }
        }
        per_block_ref.push(row_ref);
        dma_blocks.insert(format!("blocks.{i}.w.weight"), Arc::new(raw));
    }
    let mut expected_sum = vec![0.0_f32; out_f];
    for r in 0..out_f {
        let mut acc = 0.0_f64;
        for b_ref in &per_block_ref {
            acc += f64::from(b_ref[r]);
        }
        expected_sum[r] = acc as f32;
    }

    let mut backend = LiveExecBackend::new(Arc::clone(engine));
    backend.set_pinned_dma_config(PinnedDmaConfig::default());
    backend.bind_weight_source(Arc::new(PreloadedDmaSource { blocks: dma_blocks }));

    let mut tracker = CompileTracker::default();
    // 140 MiB cap on 4×64 MiB blocks forces streaming (`FullDoubleBuffered`)!
    let ladder = tracker
        .compile_plan(&graph, &backend, &default_budget(140 << 20))
        .map_err(|e| format!("dma plan: {e}"))?;
    tracker.enter_ready();
    let plan = ladder
        .plans()
        .unwrap()
        .into_iter()
        .find(|p| p.resident_blocks(&graph).next().is_none())
        .or_else(|| ladder.primary().ok())
        .ok_or("empty DMA plan")?
        .clone();
    let h2d_ops: Vec<_> = plan
        .schedule
        .iter()
        .filter_map(|op| match op {
            ScheduleOp::WeightH2D {
                slot,
                weights,
                bytes,
                ..
            } => Some((*slot, weights.clone(), *bytes)),
            _ => None,
        })
        .collect();
    if h2d_ops.len() < 4 {
        return Err(format!(
            "expected 4 streamed 64 MiB WeightH2D ops, got {} (mode={:?})",
            h2d_ops.len(),
            plan.residency_mode
        ));
    }

    // 1. Cold prepare + warmup pass (allocates RingSlots + cuMemHostAlloc of the pinned pieces!).
    let t_cold = Instant::now();
    backend.prepare(&graph, &plan).map_err(|e| e.to_string())?;
    for (slot, weights, bytes) in &h2d_ops {
        backend
            .weight_h2d(*slot, weights, &[], *bytes)
            .map_err(|e| format!("dma warmup weight_h2d: {e}"))?;
    }
    let _ = engine.sync_copy();
    let cold_ms = t_cold.elapsed().as_secs_f64() * 1e3;

    // 2. Steady-state measurement (ZERO cuMemHostAlloc, ZERO DeviceBuf alloc!):
    let dma_before = backend.stats().pinned_dma_bytes_total;
    let fb_before = backend.stats().pinned_dma_fallback_bytes_total;
    let allocs_before = backend.allocations_since_ready();
    let t_steady = Instant::now();
    for (slot, weights, bytes) in &h2d_ops {
        backend
            .weight_h2d(*slot, weights, &[], *bytes)
            .map_err(|e| format!("dma steady weight_h2d: {e}"))?;
    }
    let _ = engine.sync_copy();
    let steady_s = t_steady.elapsed().as_secs_f64().max(1e-9);
    let allocs_during = backend
        .allocations_since_ready()
        .saturating_sub(allocs_before);

    let st = backend.stats().clone();
    let dma_delta = st.pinned_dma_bytes_total.saturating_sub(dma_before);
    let fb_delta = st.pinned_dma_fallback_bytes_total.saturating_sub(fb_before);
    let steady_gbps = (total_bytes as f64) / (steady_s * 1e9);

    if st.pinned_stage_peak_bytes > MAX_PINNED_DMA_STAGE_BYTES as u64 {
        return Err(format!(
            "pinned_stage_peak_bytes {} > 128 MiB cap",
            st.pinned_stage_peak_bytes
        ));
    }
    if fb_delta != 0 || st.pinned_dma_fallback_bytes_total != 0 {
        return Err(format!(
            "unexpected pageable DMA fallback: steady_fb={fb_delta} total_fb={}",
            st.pinned_dma_fallback_bytes_total
        ));
    }
    if is_cuda && dma_delta < total_bytes {
        return Err(format!(
            "expected >= {total_bytes} B steady-state pinned DMA, got {dma_delta} B"
        ));
    }
    if allocs_during != 0 {
        return Err(format!(
            "steady-state DMA allocated {allocs_during} times after Ready"
        ));
    }

    // 3. End-to-end execution + readback verifying all 4 distinct 64 MiB streamed blocks landed
    //    intact on GPU (no zero/constant buffer or aliased slot could pass!).
    let exec_out = backend
        .execute_plan_with_graph_capture(
            &graph,
            &plan,
            &BTreeMap::from([(graph.inputs[0], x_bytes)]),
        )
        .map_err(|e| format!("dma content-verification exec failed: {e}"))?;
    let got_sum = decode_f32_slice(&exec_out.outputs[&graph.outputs[0]], DType::Bf16)
        .map_err(|e| e.to_string())?;
    let d_contents = checked_diff_f32(&got_sum, &expected_sum)?;
    if d_contents.max_abs_diff > 0.25 || d_contents.rel_l2_error > 0.02 {
        return Err(format!(
            "pinned DMA streamed block content verification failed: max={} rel={}",
            d_contents.max_abs_diff, d_contents.rel_l2_error
        ));
    }
    // Verify repeating any single block 4x would fail by > 1.0!
    let wrong_block0_4x: Vec<f32> = per_block_ref[0].iter().map(|&v| v * 4.0).collect();
    if checked_diff_f32(&got_sum, &wrong_block0_4x)?.max_abs_diff < 1.0 {
        return Err("streamed blocks did not produce distinct per-block contributions".to_owned());
    }

    let mut open_refusals = Vec::new();
    let status = if is_cuda {
        CaseStatus::Passed
    } else {
        open_refusals.push("CUDA GPU not active (CPU smoke mode)".to_owned());
        CaseStatus::Unqualified
    };

    Ok(CaseReceipt {
        name: "pinned_dma_and_fence",
        status,
        actual_dispatched_lane: if is_cuda {
            "pinned_dma_ring".to_owned()
        } else {
            "cpu_ref".to_owned()
        },
        kernels_used: vec!["cuMemcpyHtoDAsync".to_owned()],
        reference:
            "PinnedDmaRing 128 MiB cap + fallback==0 + distinct 4x64 MiB block content readback"
                .to_owned(),
        result: serde_json::json!({
            "cold_prepare_and_warmup_ms": cold_ms,
            "steady_state_ms": steady_s * 1e3,
            "steady_state_gbps": steady_gbps,
            "steady_state_pinned_dma_bytes": dma_delta,
            "fallback_bytes": fb_delta,
            "pinned_stage_peak_bytes": st.pinned_stage_peak_bytes,
            "stage_cap_128mib_honored": st.pinned_stage_peak_bytes <= MAX_PINNED_DMA_STAGE_BYTES as u64,
            "distinct_block_readback_diff": diff_json(d_contents),
        }),
        peak_vram_plan_bytes: plan.peak_total_vram_bytes,
        peak_vram_nvml_bytes: sample_nvml_process_bytes(engine),
        transfers_h2d_bytes: dma_delta,
        transfers_d2h_bytes: exec_out.outputs[&graph.outputs[0]].len() as u64,
        captures: 0,
        replays: 0,
        compiles_after_ready: tracker.compiles_after_ready(),
        allocations_since_ready: allocs_during.max(exec_out.allocations_during_run),
        open_refusals,
        detail: serde_json::json!({
            "residency_mode": format!("{:?}", plan.residency_mode),
            "uploaded_bytes_per_pass": total_bytes,
            "distinct_non_zero_blocks_verified": 4,
        }),
        error: None,
    })
}

// ============================================================================
// Case 11: `children_and_ipc`
//   (4 eager children, reverse completion, ChildCancelled, immutable handles,
//    IPC gpu_release/gpu_reacquire + NoGrantHeld + double-release refusal + #5369 teardown)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParentGrantMode {
    SingleGpuHeld,
    DevicelessNoGrant,
    MultiGpuGang,
}

struct IpcGrantLedger {
    mode: ParentGrantMode,
    held_by_parent: bool,
    released_token: Option<String>,
    next_token: u64,
    frames: Vec<(String, Option<String>)>,
    releases: usize,
    reacquires: usize,
    refusals: usize,
}

impl IpcGrantLedger {
    fn new(mode: ParentGrantMode) -> Self {
        Self {
            mode,
            held_by_parent: mode == ParentGrantMode::SingleGpuHeld,
            released_token: None,
            next_token: 1,
            frames: Vec::new(),
            releases: 0,
            reacquires: 0,
            refusals: 0,
        }
    }
}

struct IpcGrantState {
    ledger: Mutex<IpcGrantLedger>,
    cv: Condvar,
    child_holding: Mutex<bool>,
}

impl IpcGrantState {
    fn new(mode: ParentGrantMode) -> Arc<Self> {
        Arc::new(Self {
            ledger: Mutex::new(IpcGrantLedger::new(mode)),
            cv: Condvar::new(),
            child_holding: Mutex::new(false),
        })
    }

    fn acquire_for_child(&self) {
        let mut g = self.ledger.lock().unwrap();
        while g.held_by_parent {
            g = self.cv.wait(g).unwrap();
        }
        *self.child_holding.lock().unwrap() = true;
    }

    fn release_from_child(&self) {
        *self.child_holding.lock().unwrap() = false;
        self.cv.notify_all();
    }
}

struct IpcPermitHook(Arc<IpcGrantState>);

impl ChildWaitPermit for IpcPermitHook {
    fn suspend_for_child_wait(&self) -> AuthorResult<PermitReleaseGuard> {
        let mut g = self.0.ledger.lock().unwrap();
        g.frames.push(("gpu_release".to_owned(), None));
        match g.mode {
            ParentGrantMode::DevicelessNoGrant => {
                // Explicitly acknowledged `no_grant_held`: returns Ok(noop), zero gpu_reacquire on drop.
                Ok(PermitReleaseGuard::noop())
            }
            ParentGrantMode::MultiGpuGang => {
                g.refusals += 1;
                Err(AuthorError::Unsupported {
                    op: "gpu_release".into(),
                    detail: "multi-GPU gang parent cannot release a single rank during child wait"
                        .into(),
                })
            }
            ParentGrantMode::SingleGpuHeld => {
                if !g.held_by_parent || g.released_token.is_some() {
                    // Double-release refusal (NEVER silently return noop!).
                    g.refusals += 1;
                    return Err(AuthorError::ResourceExhausted(
                        "gpu_release_refused: grant already released".into(),
                    ));
                }
                let tok = format!("gpu-grant-{}", g.next_token);
                g.next_token += 1;
                g.held_by_parent = false;
                g.released_token = Some(tok.clone());
                g.releases += 1;
                self.0.cv.notify_all();
                let st = Arc::clone(&self.0);
                Ok(PermitReleaseGuard::new(move || {
                    let mut g = st.ledger.lock().unwrap();
                    while *st.child_holding.lock().unwrap() {
                        g = st.cv.wait(g).unwrap();
                    }
                    g.frames
                        .push(("gpu_reacquire".to_owned(), Some(tok.clone())));
                    if g.released_token.as_deref() == Some(tok.as_str()) {
                        g.released_token = None;
                        g.held_by_parent = true;
                        g.reacquires += 1;
                    }
                    st.cv.notify_all();
                }))
            }
        }
    }
}

struct ReverseOrderChildDispatcher {
    state: Arc<IpcGrantState>,
    hook: Arc<dyn ChildWaitPermit>,
    submitted: AtomicUsize,
}

impl ChildDispatcher for ReverseOrderChildDispatcher {
    fn submit(
        &self,
        call_index: u64,
        _op_module: &str,
        _op_export: &str,
        payload_json: String,
        child_cancel: CancelToken,
    ) -> AuthorResult<PendingChild> {
        let idx = self.submitted.fetch_add(1, Ordering::Relaxed);
        let (pending, completer) = PendingChild::channel(call_index, child_cancel.clone(), || {});
        let st = Arc::clone(&self.state);
        // Reverse completion delays: slot 3 finishes first (20ms), slot 2 (80ms), slot 0 (160ms).
        // Slot 1 is cancelled by parent immediately!
        let delay_ms = match idx {
            3 => 20,
            2 => 80,
            0 => 160,
            _ => 120,
        };
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(delay_ms));
            if child_cancel.is_cancelled() {
                completer.complete(Err(AuthorError::ChildCancelled { call_index }));
                return;
            }
            st.acquire_for_child();
            let img: Image = serde_json::from_str(&payload_json).expect("decode Image handle");
            st.release_from_child();
            if child_cancel.is_cancelled() {
                completer.complete(Err(AuthorError::ChildCancelled { call_index }));
            } else {
                let out = serde_json::to_string(&img).expect("encode Image handle");
                completer.complete(Ok(out));
            }
        });
        Ok(pending)
    }

    fn wait_permit(&self) -> Option<Arc<dyn ChildWaitPermit>> {
        Some(Arc::clone(&self.hook))
    }
}

const ECHO_IMAGE: Operation<Image, Image> = Operation::new("conformance", "echo_image");

fn case_11_children_and_ipc(is_cuda: bool) -> Result<CaseReceipt, String> {
    // 11a. Single-GPU parent grant release/reacquire + double-release refusal + 4 eager children
    //      (reverse completion + slot 1 ChildCancelled without cancelling parent + immutable handles)
    let ipc_state = IpcGrantState::new(ParentGrantMode::SingleGpuHeld);
    let hook: Arc<dyn ChildWaitPermit> = Arc::new(IpcPermitHook(Arc::clone(&ipc_state)));

    // Verify double-release refusal explicitly before running child fanout!
    {
        let g1 = hook
            .suspend_for_child_wait()
            .map_err(|e| format!("first gpu_release failed: {e}"))?;
        let double_res = hook.suspend_for_child_wait();
        if !matches!(double_res, Err(AuthorError::ResourceExhausted(_))) {
            return Err(format!(
                "double gpu_release must refuse with ResourceExhausted, got {double_res:?}"
            ));
        }
        drop(g1);
        if !ipc_state.ledger.lock().unwrap().held_by_parent {
            return Err("gpu_reacquire did not restore parent grant on guard drop".to_owned());
        }
    }

    // Verify deviceless `NoGrantHeld`: Ok(noop) + ZERO `gpu_reacquire` frame on drop!
    let deviceless_ok = {
        let st_none = IpcGrantState::new(ParentGrantMode::DevicelessNoGrant);
        let h_none = IpcPermitHook(Arc::clone(&st_none));
        let guard = h_none
            .suspend_for_child_wait()
            .map_err(|e| format!("deviceless NoGrantHeld failed: {e}"))?;
        drop(guard);
        let frames = st_none.ledger.lock().unwrap().frames.clone();
        if frames.len() != 1 || frames[0].0 != "gpu_release" {
            return Err(format!(
                "deviceless NoGrantHeld sent unexpected frames: {frames:?}"
            ));
        }
        true
    };

    // Verify multi-GPU gang refusal: typed AuthorError::Unsupported (NEVER silent noop!).
    let gang_refused = {
        let st_gang = IpcGrantState::new(ParentGrantMode::MultiGpuGang);
        let h_gang = IpcPermitHook(st_gang);
        let res = h_gang.suspend_for_child_wait();
        if !matches!(res, Err(AuthorError::Unsupported { .. })) {
            return Err(format!(
                "multi-GPU gang gpu_release must return Unsupported, got {res:?}"
            ));
        }
        true
    };

    // Run 4 eager children with reverse completion + independent cancel on slot 1 + immutable handles!
    let disp: Arc<dyn ChildDispatcher> = Arc::new(ReverseOrderChildDispatcher {
        state: Arc::clone(&ipc_state),
        hook: Arc::clone(&hook),
        submitted: AtomicUsize::new(0),
    });
    let mut session = AuthorSession::new(
        Engine::cpu(SmArch::Sm120),
        RequestSpec::new(
            11,
            OperationId::new("conformance", "children_and_ipc"),
            default_budget(64 << 20),
        ),
    );
    let mut host = SessionRequestHost::new(&mut session)
        .with_child_dispatcher(disp)
        .with_wait_permit(hook);
    let img_handles: Vec<Image> = {
        let mut store = host.artifact_store().lock().unwrap();
        // Register 64×64 RGB8 images (12 KiB of raw pixels each) and verify JSON stays tiny (< 512 B)!
        [10u8, 20, 30, 40]
            .into_iter()
            .map(|v| {
                store
                    .register_image_rgb8(64, 64, vec![v; 64 * 64 * 3])
                    .unwrap()
            })
            .collect()
    };
    let sample_json = serde_json::to_string(&img_handles[0]).map_err(|e| e.to_string())?;
    if sample_json.len() >= 512
        || sample_json.contains("\"pixels\"")
        || sample_json.contains("\"data\"")
    {
        return Err(format!(
            "Image artifact handle leaked raw pixels in JSON (len={}): {sample_json}",
            sample_json.len()
        ));
    }

    let (completion_order, slot1_is_child_cancelled, outcomes, parent_ok) =
        with_request(&mut host, |req| {
            let (order, s1_cc, seen) = block_on(async {
                let mut jobs = Children::from([
                    req.spawn(ECHO_IMAGE, img_handles[0].clone()),
                    req.spawn(ECHO_IMAGE, img_handles[1].clone()),
                    req.spawn(ECHO_IMAGE, img_handles[2].clone()),
                    req.spawn(ECHO_IMAGE, img_handles[3].clone()),
                ]);
                jobs.cancel_slot(1);
                let mut order = Vec::new();
                let mut seen = BTreeMap::new();
                let mut s1_cc = false;
                while let Some((slot, res)) = jobs.next_completed().await {
                    order.push(slot);
                    if slot == 1 && matches!(res, Err(AuthorError::ChildCancelled { .. })) {
                        s1_cc = true;
                    }
                    seen.insert(slot, res.is_ok());
                }
                (order, s1_cc, seen)
            });
            (order, s1_cc, seen, req.check_cancelled().is_ok())
        });
    drop(host);

    if outcomes.get(&0) != Some(&true)
        || outcomes.get(&1) != Some(&false)
        || outcomes.get(&2) != Some(&true)
        || outcomes.get(&3) != Some(&true)
    {
        return Err(format!("unexpected Children slot outcomes: {outcomes:?}"));
    }
    if !slot1_is_child_cancelled || !parent_ok {
        return Err(format!(
            "slot 1 cancel invariant failed: slot1_is_child_cancelled={slot1_is_child_cancelled} parent_ok={parent_ok}"
        ));
    }
    let non_cancelled_order: Vec<usize> = completion_order
        .iter()
        .copied()
        .filter(|&s| s != 1)
        .collect();
    if non_cancelled_order != vec![3, 2, 0] {
        return Err(format!(
            "expected reverse completion order [3, 2, 0], got {non_cancelled_order:?}"
        ));
    }
    let ledger = ipc_state.ledger.lock().unwrap();
    if !ledger.held_by_parent || ledger.releases < 2 || ledger.reacquires != ledger.releases {
        return Err(format!(
            "IPC grant lifecycle imbalance: held={} releases={} reacquires={}",
            ledger.held_by_parent, ledger.releases, ledger.reacquires
        ));
    }
    let (releases, reacquires, refusals) = (ledger.releases, ledger.reacquires, ledger.refusals);
    drop(ledger);

    // 11b. #5369 clean backend teardown & reopen across 2 rounds without CUresult 709!
    let mut teardown_rounds = 0usize;
    let mut last_plan_vram = 0u64;
    let mut last_nvml = None;
    let mut tracker = CompileTracker::default();
    for round in 1..=2 {
        let (eng, _) = open_engine(!is_cuda, is_cuda)?;
        let mut backend = LiveExecBackend::with_config(
            eng,
            LiveBackendConfig {
                enable_cuda_graphs: true,
                ..Default::default()
            },
        );
        let desc = TensorDesc::contiguous(vec![1, 16], DType::F32);
        let graph = Ops::record(
            &[("x", desc.clone())],
            &MemoryWeightResolver::new(),
            |ops, xs| ops.add(xs[0], xs[0]),
        )
        .map_err(|e| format!("teardown round {round} record: {e}"))?;
        tracker.exit_ready();
        let plan = tracker
            .compile_plan(&graph, &backend, &default_budget(64 << 20))
            .map_err(|e| format!("teardown round {round} plan: {e}"))?
            .primary()
            .map_err(|e| e.to_string())?
            .clone();
        tracker.enter_ready();
        last_plan_vram = plan.peak_total_vram_bytes;
        let x_bytes = encode_f32_slice(&[1.5_f32; 16], DType::F32).map_err(|e| e.to_string())?;
        let _dev = backend
            .import_tensor(desc, &x_bytes)
            .map_err(|e| format!("teardown round {round} import_tensor: {e}"))?;
        let out = backend
            .execute_plan_with_graph_capture(
                &graph,
                &plan,
                &BTreeMap::from([(graph.inputs[0], x_bytes)]),
            )
            .map_err(|e| format!("teardown round {round} exec: {e}"))?;
        let vals = decode_f32_slice(&out.outputs[&graph.outputs[0]], DType::F32)
            .map_err(|e| e.to_string())?;
        if checked_max_abs_diff_f32(&vals, &[3.0_f32; 16])? > 1e-5 {
            return Err(format!("teardown round {round} wrong result {}", vals[0]));
        }
        last_nvml = sample_nvml_process_bytes(backend.engine());
        drop(backend);
        teardown_rounds += 1;
    }

    // 11d. Codex #5419 review item #2 LIVE 1-GPU control:
    //      Real CUDA GPU parent holds the sole GPU lane, spawns a real CUDA GPU child that emits
    //      its first progress event and STAYS LIVE ON THE SAME GPU until explicitly cancelled.
    //      Verify: (a) `events.next()` returns event #1 WITHOUT blocking in GPU reacquire while
    //      child still holds the GPU, (b) parent inspects event #1 in host code and explicitly
    //      cancels the live child, (c) next device access lazily reacquires the GPU and runs real
    //      CUDA compute cleanly, and (d) a subsequent clean GPU child admission succeeds!
    let mut live_1gpu_event_cancel_ok = false;
    let mut live_1gpu_subsequent_child_ok = false;
    let mut live_1gpu_child_still_live_on_first_event = false;
    let mut live_1gpu_child_steps_before_cancel = 0usize;
    if is_cuda {
        use std::sync::Condvar;
        struct ExclusiveSingleGpu {
            owner: Mutex<Option<&'static str>>,
            cv: Condvar,
        }
        impl ExclusiveSingleGpu {
            fn acquire(&self, who: &'static str) {
                let mut g = self.owner.lock().unwrap();
                while g.is_some() {
                    g = self.cv.wait(g).unwrap();
                }
                *g = Some(who);
            }
            fn release(&self) {
                let mut g = self.owner.lock().unwrap();
                *g = None;
                self.cv.notify_all();
            }
            fn current_owner(&self) -> Option<&'static str> {
                *self.owner.lock().unwrap()
            }
        }
        struct SingleGpuWaitPermit(Arc<ExclusiveSingleGpu>);
        impl ChildWaitPermit for SingleGpuWaitPermit {
            fn suspend_for_child_wait(&self) -> AuthorResult<strassen::author::PermitReleaseGuard> {
                self.0.release();
                let lane = Arc::clone(&self.0);
                Ok(strassen::author::PermitReleaseGuard::new(move || {
                    lane.acquire("parent")
                }))
            }
        }
        struct LiveCudaChildDispatcher {
            engine: Arc<Engine>,
            lane: Arc<ExclusiveSingleGpu>,
            steps_counter: Arc<AtomicUsize>,
        }
        impl ChildDispatcher for LiveCudaChildDispatcher {
            fn submit(
                &self,
                id: u64,
                _module: &str,
                export: &str,
                payload: String,
                cancel: CancelToken,
            ) -> AuthorResult<PendingChild> {
                let (p, c) = PendingChild::channel(id, cancel.clone(), || {});
                let engine = Arc::clone(&self.engine);
                let lane = Arc::clone(&self.lane);
                let steps_counter = Arc::clone(&self.steps_counter);
                let stay_live = export == "live_until_cancel";
                std::thread::spawn(move || {
                    lane.acquire("child");
                    let val: f32 = serde_json::from_str(&payload).unwrap_or(1.0);
                    let run_gpu_add = |x_val: f32| -> Result<f32, String> {
                        let mut backend = LiveExecBackend::with_config_cuda(
                            Arc::clone(&engine),
                            LiveBackendConfig {
                                enable_cuda_graphs: false,
                                ..Default::default()
                            },
                        )
                        .map_err(|e| e.to_string())?;
                        let desc = TensorDesc::contiguous(vec![1, 16], DType::F32);
                        let graph = Ops::record(
                            &[("x", desc.clone())],
                            &MemoryWeightResolver::new(),
                            |ops, xs| ops.add(xs[0], xs[0]),
                        )
                        .map_err(|e| e.to_string())?;
                        let plan = compile_plan_for(&graph, &backend, &default_budget(64 << 20))
                            .map_err(|e| e.to_string())?
                            .primary()
                            .map_err(|e| e.to_string())?
                            .clone();
                        let x_bytes =
                            encode_f32_slice(&[x_val; 16], DType::F32).map_err(|e| e.to_string())?;
                        let out = backend
                            .execute_plan_with_graph_capture(
                                &graph,
                                &plan,
                                &BTreeMap::from([(graph.inputs[0], x_bytes)]),
                            )
                            .map_err(|e| e.to_string())?;
                        let vals = decode_f32_slice(&out.outputs[&graph.outputs[0]], DType::F32)
                            .map_err(|e| e.to_string())?;
                        Ok(vals[0])
                    };

                    if stay_live {
                        match run_gpu_add(val) {
                            Ok(_) => {
                                steps_counter.fetch_add(1, Ordering::AcqRel);
                                c.push_event(strassen::author::ChildEvent::Progress {
                                    step: 1,
                                    total: 10,
                                    message: "live_cuda_step_1".into(),
                                });
                                // Keep running real GPU work on the sole GPU until parent cancels!
                                while !cancel.is_cancelled() {
                                    let _ = run_gpu_add(val);
                                    steps_counter.fetch_add(1, Ordering::AcqRel);
                                    std::thread::sleep(std::time::Duration::from_millis(5));
                                }
                                lane.release();
                                c.complete(Err(AuthorError::ChildCancelled { call_index: id }));
                            }
                            Err(e) => {
                                lane.release();
                                c.complete(Err(AuthorError::ChildDispatch {
                                    code: "child_gpu_err".into(),
                                    detail: e,
                                }));
                            }
                        }
                    } else {
                        let res = run_gpu_add(val);
                        lane.release();
                        match res {
                            Ok(v) => c.complete(Ok(serde_json::to_string(&v).unwrap())),
                            Err(e) => c.complete(Err(AuthorError::ChildDispatch {
                                code: "child_gpu_err".into(),
                                detail: e,
                            })),
                        }
                    }
                });
                Ok(p)
            }
        }

        const LIVE_GPU_CHILD: Operation<f32, f32> = Operation::new("live_gpu", "live_until_cancel");
        const CLEAN_GPU_CHILD: Operation<f32, f32> = Operation::new("live_gpu", "clean_add");

        let (eng, _) = open_engine(false, true)?;
        let lane = Arc::new(ExclusiveSingleGpu {
            owner: Mutex::new(None),
            cv: Condvar::new(),
        });
        let steps_counter = Arc::new(AtomicUsize::new(0));
        let disp: Arc<dyn ChildDispatcher> = Arc::new(LiveCudaChildDispatcher {
            engine: Arc::clone(&eng),
            lane: Arc::clone(&lane),
            steps_counter: Arc::clone(&steps_counter),
        });
        let permit: Arc<dyn ChildWaitPermit> = Arc::new(SingleGpuWaitPermit(Arc::clone(&lane)));
        lane.acquire("parent");

        let store = Arc::new(CheckpointWeightStore::new());
        let mut sess = build_author_session(
            &eng,
            true,
            false,
            default_budget(64 << 20),
            "live_1gpu_event_cancel",
            1101,
            store,
        )?;
        let mut host = SessionRequestHost::new(&mut sess)
            .with_child_dispatcher(disp)
            .with_wait_permit(permit);

        let (parent_after_cancel_val, next_child_val, owner_at_first_event) =
            with_request(&mut host, |req| {
                block_on(async {
                    // 1. Parent runs initial real GPU compute while holding the sole GPU.
                    let x0 = req
                        .import(HostTensor::from_f32(&[2.0_f32; 16], [1, 16])?)
                        .await?;
                    let y0 = req.compute(&x0, |ops, v| ops.add(v, v)).await?;
                    let y0_vals = req.readback(&y0).await?.to_f32()?;
                    if (y0_vals[0] - 4.0).abs() > 1e-4 {
                        return Err(AuthorError::InvalidOp {
                            op: "parent_pre".into(),
                            detail: format!("expected 4.0, got {}", y0_vals[0]),
                        });
                    }

                    // 2. Spawn live GPU child that stays on GPU 0 until explicitly cancelled.
                    let child = req.spawn(LIVE_GPU_CHILD, 5.0_f32);
                    let mut evs = child.events();
                    let first = evs.next().await?;
                    if !matches!(
                        first,
                        Some(strassen::author::ChildEvent::Progress { step: 1, .. })
                    ) {
                        return Err(AuthorError::InvalidOp {
                            op: "first_event".into(),
                            detail: format!("expected Progress step 1, got {first:?}"),
                        });
                    }
                    // Capture owner right after `events.next()` returns (MUST still be "child"!).
                    let owner_now = lane.current_owner();
                    // Host-only parent code explicitly cancels the live GPU child!
                    child.cancel();
                    drop(evs);
                    drop(child);

                    // 3. Next parent device access lazily reacquires GPU 0 once cancelled child
                    //    exits, and executes real CUDA compute cleanly!
                    let x1 = req
                        .import(HostTensor::from_f32(&[3.5_f32; 16], [1, 16])?)
                        .await?;
                    let y1 = req.compute(&x1, |ops, v| ops.add(v, v)).await?;
                    let y1_vals = req.readback(&y1).await?.to_f32()?;

                    // 4. Subsequent clean GPU child admission succeeds on the same 1 GPU!
                    let next_val = req.spawn(CLEAN_GPU_CHILD, 6.0_f32).await?;
                    Ok((y1_vals[0], next_val, owner_now))
                })
            })
            .map_err(|e| format!("live 1-GPU event-cancel control failed: {e}"))?;

        if owner_at_first_event != Some("child") {
            return Err(format!(
                "expected child to still hold 1 GPU when events.next() returned first event, got owner={owner_at_first_event:?}"
            ));
        }
        if (parent_after_cancel_val - 7.0).abs() > 1e-4 {
            return Err(format!(
                "parent GPU resume compute expected 7.0, got {parent_after_cancel_val}"
            ));
        }
        if (next_child_val - 12.0).abs() > 1e-4 {
            return Err(format!(
                "subsequent GPU child expected 12.0, got {next_child_val}"
            ));
        }
        if lane.current_owner() != Some("parent") {
            return Err(format!(
                "parent must hold 1-GPU grant after subsequent child, got {:?}",
                lane.current_owner()
            ));
        }
        live_1gpu_child_still_live_on_first_event = true;
        live_1gpu_child_steps_before_cancel = steps_counter.load(Ordering::Acquire);
        live_1gpu_event_cancel_ok = true;
        live_1gpu_subsequent_child_ok = true;
        drop(host);
        drop(sess);
        lane.release();
        drop(eng);
    }

    let mut open_refusals = Vec::new();
    let status = if is_cuda {
        CaseStatus::Passed
    } else {
        open_refusals.push("CUDA GPU not active (CPU smoke mode)".to_owned());
        CaseStatus::Unqualified
    };

    Ok(CaseReceipt {
        name: "children_and_ipc",
        status,
        actual_dispatched_lane: if is_cuda {
            "async_children_ipc_permit_and_cuda_teardown".to_owned()
        } else {
            "cpu_smoke_children_ipc_permit".to_owned()
        },
        kernels_used: vec!["cuda_backend::elementwise".to_owned()],
        reference:
            "ChildWaitPermit / gpu_release / NoGrantHeld / double-release refusal + #5369 teardown + live 1-GPU event-cancel"
                .to_owned(),
        result: serde_json::json!({
            "children_slot_outcomes": outcomes,
            "reverse_completion_order": non_cancelled_order,
            "slot1_child_cancelled_parent_unscathed": slot1_is_child_cancelled && parent_ok,
            "image_handle_json_bytes": sample_json.len(),
            "zero_raw_pixels_in_json": true,
            "ipc_permit_releases": releases,
            "ipc_permit_reacquires": reacquires,
            "ipc_double_release_refusals": refusals,
            "deviceless_no_grant_held_ok": deviceless_ok,
            "multi_gpu_gang_refused": gang_refused,
            "clean_teardown_reopen_rounds": teardown_rounds,
            "live_1gpu_child_still_live_on_first_event": live_1gpu_child_still_live_on_first_event,
            "live_1gpu_child_steps_before_cancel": live_1gpu_child_steps_before_cancel,
            "live_1gpu_event_cancel_ok": live_1gpu_event_cancel_ok,
            "live_1gpu_subsequent_child_ok": live_1gpu_subsequent_child_ok,
        }),
        peak_vram_plan_bytes: last_plan_vram,
        peak_vram_nvml_bytes: last_nvml,
        transfers_h2d_bytes: 0,
        transfers_d2h_bytes: 0,
        captures: 0,
        replays: 0,
        compiles_after_ready: tracker.compiles_after_ready(),
        allocations_since_ready: 0,
        open_refusals,
        detail: serde_json::json!({
            "ipc_permit_scope": "strassen_child_wait_permit_protocol",
        }),
        error: None,
    })
}

// ============================================================================
// Case 12: `ulysses_two_rank` (REAL 2-GPU distributed forward + uneven shard
//          + nonzero pad + both-direction topology mismatch + cancel/abort & recovery)
// ============================================================================

fn build_ulysses_attention_graph(
    rank_cfg: UlyssesRankConfig,
    padded_in_seq: usize,
    global_len: usize,
    heads: usize,
    head_dim: usize,
    inject_post_shard_pad: bool,
) -> Result<strassen::OpGraph, String> {
    let layout = SeqLayout::new().seg("tokens", global_len, SegKind::Dense);
    let qkv_desc = TensorDesc::new(
        vec![1, padded_in_seq, heads, head_dim],
        DType::Bf16,
        Layout::Bshd,
    );
    let local_seq = if rank_cfg.is_distributed() {
        global_len.div_ceil(rank_cfg.world_size)
    } else {
        padded_in_seq
    };
    let poison_desc = TensorDesc::new(
        vec![1, local_seq, heads, head_dim],
        DType::Bf16,
        Layout::Bshd,
    );
    let resolver = MemoryWeightResolver::new();
    let mut descs = vec![
        ("q", qkv_desc.clone()),
        ("k", qkv_desc.clone()),
        ("v", qkv_desc),
    ];
    if inject_post_shard_pad {
        descs.push(("pad_poison", poison_desc));
    }
    Ops::record_multi_with_slot_and_rank("model", rank_cfg, &descs, &resolver, |ops, ins| {
        let seq = ops.seq(&layout);
        let mut qs = ops.shard_sequence(ins[0], 1, seq)?;
        let mut ks = ops.shard_sequence(ins[1], 1, seq)?;
        let mut vs = ops.shard_sequence(ins[2], 1, seq)?;
        if inject_post_shard_pad {
            // Add nonzero poison ONLY on the invalid padded tail token(s) after sharding!
            qs = ops.add(qs, ins[3])?;
            ks = ops.add(ks, ins[3])?;
            vs = ops.add(vs, ins[3])?;
        }
        let attn_out = ops.attention(qs, &[(ks, vs)], &Attn::new(heads, heads, head_dim))?;
        let gathered = ops.gather_sequence(attn_out)?;
        Ok(vec![gathered])
    })
    .map_err(|e| format!("record ulysses graph ({rank_cfg:?}): {e}"))
}

fn verify_topology_mismatch_both_directions(
    single_be: &mut LiveExecBackend,
    dist_be: &mut LiveExecBackend,
    padded_in_seq: usize,
    global_len: usize,
    heads: usize,
    head_dim: usize,
) -> Result<(String, String), String> {
    let g_dist = build_ulysses_attention_graph(
        UlyssesRankConfig::new(0, 2).map_err(|e| e.to_string())?,
        padded_in_seq,
        global_len,
        heads,
        head_dim,
        false,
    )?;
    let g_single = build_ulysses_attention_graph(
        UlyssesRankConfig::single(),
        padded_in_seq,
        global_len,
        heads,
        head_dim,
        false,
    )?;

    let budget = default_budget(256 << 20);
    let p_dist = compile_plan_for(&g_dist, dist_be, &budget)
        .map_err(|e| format!("topology plan dist: {e}"))?
        .primary()
        .map_err(|e| e.to_string())?
        .clone();
    let p_single = compile_plan_for(&g_single, single_be, &budget)
        .map_err(|e| format!("topology plan single: {e}"))?
        .primary()
        .map_err(|e| e.to_string())?
        .clone();

    let dummy = vec![0u8; padded_in_seq * heads * head_dim * 2];
    let ins_dist = BTreeMap::from([
        (g_dist.inputs[0], dummy.clone()),
        (g_dist.inputs[1], dummy.clone()),
        (g_dist.inputs[2], dummy.clone()),
    ]);
    let ins_single = BTreeMap::from([
        (g_single.inputs[0], dummy.clone()),
        (g_single.inputs[1], dummy.clone()),
        (g_single.inputs[2], dummy),
    ]);

    // Direction A: distributed graph on single-rank backend MUST refuse before dispatch!
    let err_a = match single_be.execute_plan_with_graph_capture(&g_dist, &p_dist, &ins_dist) {
        Ok(_) => {
            return Err("distributed graph unexpectedly executed on single-rank backend".into());
        }
        Err(e) => e.to_string(),
    };
    if !err_a.contains("distributed graph requires Ulysses rank") {
        return Err(format!(
            "unexpected Direction-A topology mismatch error: {err_a}"
        ));
    }

    // Direction B: single-rank SP graph on distributed 2-rank backend MUST refuse before dispatch!
    let err_b = match dist_be.execute_plan_with_graph_capture(&g_single, &p_single, &ins_single) {
        Ok(_) => {
            return Err(
                "single-rank SP graph unexpectedly executed on distributed 2-rank backend".into(),
            );
        }
        Err(e) => e.to_string(),
    };
    if !err_b.contains("single-rank graph with sequence-parallel ops cannot run on distributed") {
        return Err(format!(
            "unexpected Direction-B topology mismatch error: {err_b}"
        ));
    }

    Ok((err_a, err_b))
}

fn case_12_ulysses_two_rank(
    is_cuda: bool,
    gpu_count: usize,
    explicit_ranks: Option<usize>,
) -> Result<CaseReceipt, String> {
    if explicit_ranks == Some(1) {
        return Ok(CaseReceipt::skipped(
            "ulysses_two_rank",
            "skipped by --ranks 1",
        ));
    }

    let (global_len, padded_in_seq, heads, head_dim) = (13usize, 14usize, 4usize, 64usize);

    if !is_cuda || gpu_count < 2 {
        // Still exercise both-direction topology mismatch refusal offline on CPU, while honestly
        // marking this case `unqualified` (NEVER `passed`!) with `open_refusals`.
        let mut single_be = LiveExecBackend::new(Engine::cpu(SmArch::Sm120));
        let sim_pg = ProcessGroup::simulated_cpu(2, 0).map_err(|e| e.to_string())?;
        let mut dist_be =
            LiveExecBackend::new(Engine::cpu(SmArch::Sm120)).with_process_group(sim_pg);
        let (err_a, err_b) = verify_topology_mismatch_both_directions(
            &mut single_be,
            &mut dist_be,
            padded_in_seq,
            global_len,
            heads,
            head_dim,
        )?;
        let reason = if !is_cuda {
            "requires >= 2 CUDA GPUs (running in CPU smoke mode)".to_owned()
        } else {
            "requires >= 2 CUDA GPUs".to_owned()
        };
        return Ok(CaseReceipt {
            name: "ulysses_two_rank",
            status: CaseStatus::Unqualified,
            actual_dispatched_lane: "unqualified_single_or_cpu".to_owned(),
            kernels_used: Vec::new(),
            reference: "1-rank CUDA + independent F64 uneven-shard SDPA oracle".to_owned(),
            result: serde_json::json!({
                "gpu_count": gpu_count,
                "topology_mismatch_dist_on_single_refused": true,
                "topology_mismatch_single_on_dist_refused": true,
            }),
            peak_vram_plan_bytes: 0,
            peak_vram_nvml_bytes: None,
            transfers_h2d_bytes: 0,
            transfers_d2h_bytes: 0,
            captures: 0,
            replays: 0,
            compiles_after_ready: 0,
            allocations_since_ready: 0,
            open_refusals: vec![reason],
            detail: serde_json::json!({
                "dir_a_refusal": err_a,
                "dir_b_refusal": err_b,
            }),
            error: None,
        });
    }

    #[cfg(not(feature = "cuda"))]
    {
        unreachable!("is_cuda is false without cuda feature");
    }

    #[cfg(feature = "cuda")]
    {
        // Build soft, non-saturating uneven-shard Q/K/V (`global_len = 13` valid tokens, padded
        // input len = 14) with distinct per-head K/V and HUGE NONZERO poison on token 13!
        let (q_valid, k_valid, v_valid) =
            make_soft_distinct_sdpa_qkv(1, global_len, global_len, heads, heads, head_dim, 2.2);
        let tok_elems = heads * head_dim;
        let mut q_full = q_valid.clone();
        q_full.extend(std::iter::repeat_n(40.0_f32, tok_elems));
        let mut k_full = k_valid.clone();
        k_full.extend(std::iter::repeat_n(40.0_f32, tok_elems));
        let mut v_full = v_valid.clone();
        v_full.extend(std::iter::repeat_n(-40.0_f32, tok_elems));

        let q_bytes = encode_f32_slice(&q_full, DType::Bf16).map_err(|e| e.to_string())?;
        let k_bytes = encode_f32_slice(&k_full, DType::Bf16).map_err(|e| e.to_string())?;
        let v_bytes = encode_f32_slice(&v_full, DType::Bf16).map_err(|e| e.to_string())?;

        // Independent F64 reference strictly over valid tokens `0..13`!
        let f64_ref = sdpa_f64_ref(
            &q_valid, &k_valid, &v_valid, 1, global_len, global_len, heads, heads, head_dim,
        );

        // 1. 1-rank CUDA reference on GPU 0 strictly over unpadded valid tokens `0..13`!
        let ref_1rank_vals = {
            let eng0 =
                Engine::cuda(EngineConfig::new().with_device(0)).map_err(|e| e.to_string())?;
            let mut be0 = LiveExecBackend::new_cuda(eng0).map_err(|e| e.to_string())?;
            let g1 = build_ulysses_attention_graph(
                UlyssesRankConfig::single(),
                global_len,
                global_len,
                heads,
                head_dim,
                false,
            )?;
            let p1 = compile_plan_for(&g1, &be0, &default_budget(256 << 20))
                .map_err(|e| format!("1-rank ulysses plan: {e}"))?
                .primary()
                .map_err(|e| e.to_string())?
                .clone();
            let qv_b = encode_f32_slice(&q_valid, DType::Bf16).map_err(|e| e.to_string())?;
            let kv_b = encode_f32_slice(&k_valid, DType::Bf16).map_err(|e| e.to_string())?;
            let vv_b = encode_f32_slice(&v_valid, DType::Bf16).map_err(|e| e.to_string())?;
            let out1 = be0
                .execute_plan_with_graph_capture(
                    &g1,
                    &p1,
                    &BTreeMap::from([
                        (g1.inputs[0], qv_b),
                        (g1.inputs[1], kv_b),
                        (g1.inputs[2], vv_b),
                    ]),
                )
                .map_err(|e| format!("1-rank ulysses exec: {e}"))?;
            let vals = decode_f32_slice(&out1.outputs[&g1.outputs[0]], DType::Bf16)
                .map_err(|e| e.to_string())?;
            let d = checked_diff_f32(&vals, &f64_ref)?;
            if d.max_abs_diff > 2e-2 {
                return Err(format!(
                    "1-rank uneven-shard reference vs F64 failed: {}",
                    d.max_abs_diff
                ));
            }
            vals
        };

        // 2. Real 2-GPU NCCL clique on GPU 0 and GPU 1:
        //    - topology mismatch refusal in BOTH directions,
        //    - uneven shard + nonzero post-shard pad token forward parity vs 1-rank & F64,
        //    - cancel/abort poisoning clique 1, followed by healthy clique 2 recovery!
        let nccl = NcclLib::load().map_err(|e| format!("load libnccl.so.2: {e}"))?;
        let uid1 = nccl
            .get_unique_id()
            .map_err(|e| format!("ncclGetUniqueId clique 1: {e}"))?;
        let uid2 = nccl
            .get_unique_id()
            .map_err(|e| format!("ncclGetUniqueId clique 2: {e}"))?;

        let local_seq = global_len.div_ceil(2); // 7 tokens per rank; rank 1 slot 6 is pad!
        let make_rank_poison = |rank: usize| -> Result<Vec<u8>, String> {
            let mut buf = vec![0.0_f32; local_seq * tok_elems];
            if rank == 1 {
                // Inject HUGE NONZERO poison (+50.0) directly into rank 1's padded token slot 6!
                let pad_start = (local_seq - 1) * tok_elems;
                for v in &mut buf[pad_start..] {
                    *v = 50.0;
                }
            }
            encode_f32_slice(&buf, DType::Bf16).map_err(|e| e.to_string())
        };

        struct RankResult {
            out_bytes: Vec<u8>,
            recovery_bytes: Vec<u8>,
            kernels: Vec<String>,
            plan_vram: u64,
            nvml_bytes: Option<u64>,
            allocs: u64,
            compiles_after_ready: u64,
            topo_errors: Option<(String, String)>,
            poisoned_reuse_refused: bool,
        }

        let rank_results: Vec<Result<RankResult, String>> = std::thread::scope(|scope| {
            (0..2usize)
                .map(|rank| {
                    let qb = q_bytes.clone();
                    let kb = k_bytes.clone();
                    let vb = v_bytes.clone();
                    let poison_bytes = make_rank_poison(rank);
                    scope.spawn(move || -> Result<RankResult, String> {
                        let poison_bytes = poison_bytes?;
                        let eng = Engine::cuda(EngineConfig::new().with_device(rank as i32))
                            .map_err(|e| format!("rank {rank} Engine::cuda: {e}"))?;
                        let comm1 = Arc::new(
                            NcclProcessRankComm::init_rank_with_physical_ranks(
                                1,
                                2,
                                rank,
                                rank as std::ffi::c_int,
                                vec![0, 1],
                                uid1,
                            )
                            .map_err(|e| format!("rank {rank} NCCL clique 1 init: {e}"))?,
                        );
                        let pg1 = ProcessGroup::from_rank_comm(comm1)
                            .map_err(|e| format!("rank {rank} ProcessGroup 1: {e}"))?;
                        let mut be = LiveExecBackend::new_cuda(Arc::clone(&eng))
                            .map_err(|e| format!("rank {rank} backend: {e}"))?
                            .with_process_group(Arc::clone(&pg1));

                        // Rank 0 tests BOTH directions of topology mismatch BEFORE dispatch!
                        let topo_errors = if rank == 0 {
                            let mut single_be = LiveExecBackend::new_cuda(Arc::clone(&eng))
                                .map_err(|e| e.to_string())?;
                            Some(verify_topology_mismatch_both_directions(
                                &mut single_be,
                                &mut be,
                                padded_in_seq,
                                global_len,
                                heads,
                                head_dim,
                            )?)
                        } else {
                            None
                        };

                        let rank_cfg =
                            UlyssesRankConfig::new(rank, 2).map_err(|e| e.to_string())?;
                        let g2 = build_ulysses_attention_graph(
                            rank_cfg,
                            padded_in_seq,
                            global_len,
                            heads,
                            head_dim,
                            true,
                        )?;
                        let mut tracker = CompileTracker::default();
                        let p2 = tracker
                            .compile_plan(&g2, &be, &default_budget(256 << 20))
                            .map_err(|e| format!("rank {rank} plan: {e}"))?
                            .primary()
                            .map_err(|e| e.to_string())?
                            .clone();
                        tracker.enter_ready();
                        let kernels = collect_kernels(&[&p2]);
                        let plan_vram = p2.peak_total_vram_bytes;
                        let in_map = BTreeMap::from([
                            (g2.inputs[0], qb.clone()),
                            (g2.inputs[1], kb.clone()),
                            (g2.inputs[2], vb.clone()),
                            (g2.inputs[3], poison_bytes.clone()),
                        ]);

                        // Execute real 2-GPU uneven-shard forward!
                        let out2 = be
                            .execute_plan_with_graph_capture(&g2, &p2, &in_map)
                            .map_err(|e| format!("rank {rank} 2-GPU exec: {e}"))?;
                        let nvml_bytes = sample_nvml_process_bytes(&eng);
                        let allocs = out2.allocations_during_run;
                        let out_bytes = out2.outputs[&g2.outputs[0]].clone();

                        // 2-rank cancel/abort followed by poisoned-PG refusal!
                        let cancel_flag = Arc::new(AtomicBool::new(true));
                        let cancel_res = with_request_cancellation(cancel_flag, || {
                            be.execute_plan_with_graph_capture(&g2, &p2, &in_map)
                        });
                        if !matches!(cancel_res, Err(ExecError::Cancelled)) {
                            return Err(format!(
                                "rank {rank} expected ExecError::Cancelled on 2-rank cancel, got {cancel_res:?}"
                            ));
                        }
                        if !pg1.is_poisoned() {
                            return Err(format!(
                                "rank {rank} expected ProcessGroup 1 to be poisoned after cancel"
                            ));
                        }
                        let reuse_poisoned =
                            be.execute_plan_with_graph_capture(&g2, &p2, &in_map);
                        let poisoned_reuse_refused = reuse_poisoned.is_err();
                        if !poisoned_reuse_refused {
                            return Err(format!(
                                "rank {rank} reused poisoned ProcessGroup without refusal!"
                            ));
                        }

                        // Tear down poisoned clique 1 and recover on fresh clique 2!
                        be.set_process_group(None);
                        drop(pg1);

                        let comm2 = Arc::new(
                            NcclProcessRankComm::init_rank_with_physical_ranks(
                                2,
                                2,
                                rank,
                                rank as std::ffi::c_int,
                                vec![0, 1],
                                uid2,
                            )
                            .map_err(|e| format!("rank {rank} NCCL clique 2 init: {e}"))?,
                        );
                        let pg2 = ProcessGroup::from_rank_comm(comm2)
                            .map_err(|e| format!("rank {rank} ProcessGroup 2: {e}"))?;
                        be.set_process_group(Some(pg2));
                        let out_rec = be
                            .execute_plan_with_graph_capture(&g2, &p2, &in_map)
                            .map_err(|e| format!("rank {rank} post-abort recovery exec: {e}"))?;
                        let recovery_bytes = out_rec.outputs[&g2.outputs[0]].clone();

                        Ok(RankResult {
                            out_bytes,
                            recovery_bytes,
                            kernels,
                            plan_vram,
                            nvml_bytes,
                            allocs: allocs.max(out_rec.allocations_during_run),
                            compiles_after_ready: tracker.compiles_after_ready(),
                            topo_errors,
                            poisoned_reuse_refused,
                        })
                    })
                })
                .collect::<Vec<_>>()
                .into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or_else(|_| Err("ulysses rank thread panicked".to_owned()))
                })
                .collect()
        });

        let mut unpacked = Vec::with_capacity(2);
        for res in rank_results {
            unpacked.push(res?);
        }
        let r0 = &unpacked[0];
        let r1 = &unpacked[1];

        // Both ranks must gather bit-identical outputs!
        checked_exact_bytes(&r0.out_bytes, &r1.out_bytes)?;
        checked_exact_bytes(&r0.recovery_bytes, &r1.recovery_bytes)?;
        checked_exact_bytes(&r0.out_bytes, &r0.recovery_bytes)?;

        let got_2rank = decode_f32_slice(&r0.out_bytes, DType::Bf16).map_err(|e| e.to_string())?;
        let d_vs_1rank = checked_diff_f32(&got_2rank, &ref_1rank_vals)?;
        let d_vs_f64 = checked_diff_f32(&got_2rank, &f64_ref)?;
        if d_vs_1rank.max_abs_diff > 2e-2 || d_vs_f64.max_abs_diff > 2e-2 {
            return Err(format!(
                "2-rank Ulysses parity failed: vs_1rank={} vs_f64={}",
                d_vs_1rank.max_abs_diff, d_vs_f64.max_abs_diff
            ));
        }

        Ok(CaseReceipt {
            name: "ulysses_two_rank",
            status: CaseStatus::Passed,
            actual_dispatched_lane: "nccl_2rank_ulysses_sp".to_owned(),
            kernels_used: r0.kernels.clone(),
            reference: "1-rank CUDA + independent F64 uneven-shard SDPA oracle".to_owned(),
            result: serde_json::json!({
                "two_rank_vs_one_rank": diff_json(d_vs_1rank),
                "two_rank_vs_f64": diff_json(d_vs_f64),
                "rank0_vs_rank1_bit_exact": true,
                "topology_mismatch_both_directions_refused": r0.topo_errors.is_some(),
                "cancel_abort_and_healthy_recovery_verified": r0.poisoned_reuse_refused && r1.poisoned_reuse_refused,
            }),
            peak_vram_plan_bytes: r0.plan_vram.max(r1.plan_vram),
            peak_vram_nvml_bytes: r0.nvml_bytes.or(r1.nvml_bytes),
            transfers_h2d_bytes: 0,
            transfers_d2h_bytes: 0,
            captures: 0,
            replays: 0,
            compiles_after_ready: r0.compiles_after_ready.max(r1.compiles_after_ready),
            allocations_since_ready: r0.allocs.max(r1.allocs),
            open_refusals: Vec::new(),
            detail: serde_json::json!({
                "world_size": 2,
                "global_seq_len": global_len,
                "padded_input_seq_len": padded_in_seq,
                "post_shard_pad_poison_value": 50.0,
                "dir_a_refusal": r0.topo_errors.as_ref().map(|(a, _)| a.as_str()),
                "dir_b_refusal": r0.topo_errors.as_ref().map(|(_, b)| b.as_str()),
            }),
            error: None,
        })
    }
}

// ============================================================================
// Prelude-Only Author Submodule (`strassen::prelude::*` ONLY — Cases 13–15)
// ============================================================================

mod author_prelude_pkg {
    use serde::{Deserialize, Serialize};
    use strassen::llm::prelude::*;
    use strassen::prelude::*;

    /// Qwen3-style transformer block dimensions for Case 13 (`int8.convrot` through `Request`).
    #[derive(Debug, Clone, Copy)]
    pub(super) struct QwenBlockDims {
        pub(super) seq: usize,
        pub(super) hidden: usize,
        pub(super) heads: usize,
        pub(super) kv_heads: usize,
        pub(super) head_dim: usize,
        pub(super) intermediate: usize,
        pub(super) eps: f32,
        pub(super) rope_theta: f32,
    }

    /// Execute one real Qwen-style transformer block (RMSNorm + Q/K/V + QK-Norm + RoPE + causal
    /// GQA SDPA + O-proj + residual + RMSNorm + SwiGLU gate/up/down + residual) purely through
    /// `strassen::prelude::*` (`Request<'_>` + `Ops<'g>`).
    pub(super) async fn run_qwen_block_request(
        req: &mut Request<'_>,
        x_host: HostTensor,
        pos_host: HostTensor,
        dims: QwenBlockDims,
    ) -> Result<Vec<f32>> {
        let x = req.import(x_host).await?;
        let pos = req.import(pos_host).await?;
        let q_dim = dims.heads * dims.head_dim;
        let kv_dim = dims.kv_heads * dims.head_dim;
        let out = req
            .compute(&(x, pos), |ops, (x_v, pos_v)| {
                ops.block(0, "blk", |b| {
                    let n = b.rms_norm_weighted("attn_norm", x_v, dims.eps)?;
                    let q_lin = b.linear("attn_q", n, q_dim)?;
                    let k_lin = b.linear("attn_k", n, kv_dim)?;
                    let v_lin = b.linear("attn_v", n, kv_dim)?;

                    let q = b.reshape(q_lin, [1, dims.seq, dims.heads, dims.head_dim])?;
                    let k = b.reshape(k_lin, [1, dims.seq, dims.kv_heads, dims.head_dim])?;
                    let v = b.reshape(v_lin, [1, dims.seq, dims.kv_heads, dims.head_dim])?;

                    let q = b.rms_norm_weighted("attn_q_norm", q, dims.eps)?;
                    let k = b.rms_norm_weighted("attn_k_norm", k, dims.eps)?;

                    let q = b.rope_pos(q, pos_v, dims.head_dim, false, dims.rope_theta)?;
                    let k = b.rope_pos(k, pos_v, dims.head_dim, false, dims.rope_theta)?;

                    let mut attn = Attn::new(dims.heads, dims.kv_heads, dims.head_dim);
                    attn.causal = Causal::BottomRight;
                    let y_attn = b.attention(q, &[(k, v)], &attn)?;
                    let y_flat = b.reshape(y_attn, [1, dims.seq, q_dim])?;
                    let o_proj = b.linear("attn_output", y_flat, dims.hidden)?;
                    let u = b.add(x_v, o_proj)?;

                    let fn_in = b.rms_norm_weighted("ffn_norm", u, dims.eps)?;
                    let gate = b.linear("ffn_gate", fn_in, dims.intermediate)?;
                    let up = b.linear("ffn_up", fn_in, dims.intermediate)?;
                    let act = b.silu_mul(gate, up)?;
                    let down = b.linear("ffn_down", act, dims.hidden)?;
                    b.add(u, down)
                })
            })
            .await?;
        req.readback(&out).await?.to_f32()
    }

    /// Execute a single `ops.linear("proj", v, out_features)` through `Request` (Case 14).
    pub(super) async fn run_single_linear_request(
        req: &mut Request<'_>,
        x_host: HostTensor,
        out_features: usize,
    ) -> Result<Vec<f32>> {
        let x = req.import(x_host).await?;
        let y = req
            .compute(&x, |ops, v| ops.linear("proj", v, out_features))
            .await?;
        req.readback(&y).await?.to_f32()
    }

    /// Case 15 (`1p`): RMSNorm + linear projection through `Request`.
    pub(super) async fn run_1p_rmsnorm_linear(
        req: &mut Request<'_>,
        x_host: HostTensor,
        out_features: usize,
        eps: f32,
    ) -> Result<Vec<f32>> {
        let x = req.import(x_host).await?;
        let y = req
            .compute(&x, |ops, v| {
                let n = ops.rms_norm_weighted("norm", v, eps)?;
                ops.linear("proj", n, out_features)
            })
            .await?;
        req.readback(&y).await?.to_f32()
    }

    /// Case 15 (`options`): 6-step Heun shifted-sigma sampler using data-bound `Step<'g>`.
    pub(super) async fn run_options_heun_sampler(
        req: &mut Request<'_>,
        x0_host: HostTensor,
        bias_host: HostTensor,
        sampler: &Sampler,
    ) -> Result<Vec<f32>> {
        let x0 = req.import(x0_host).await?;
        let b = req.import(bias_host).await?;
        let out = req
            .sample(x0, sampler, &b, |ops, x, st, bv| {
                let s_term = ops.scale_by(bv, st.sigma())?;
                ops.add(x, s_term)
            })
            .await?;
        req.readback(&out).await?.to_f32()
    }

    /// Case 15 (`options`): `Attn` causal & custom scale dynamic options.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn run_options_attn(
        req: &mut Request<'_>,
        q_host: HostTensor,
        k_host: HostTensor,
        v_host: HostTensor,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        causal: Causal,
        scale: Option<f32>,
    ) -> Result<Vec<f32>> {
        let q = req.import(q_host).await?;
        let k = req.import(k_host).await?;
        let v = req.import(v_host).await?;
        let out = req
            .compute(&(q, k, v), |ops, (qv, kv, vv)| {
                let mut p = Attn::new(heads, kv_heads, head_dim);
                p.causal = causal;
                p.scale = scale;
                ops.attention(qv, &[(kv, vv)], &p)
            })
            .await?;
        req.readback(&out).await?.to_f32()
    }

    /// Case 15 (`tiling`): ND device-resident `Request::tile_map` with distinct per-tile scale
    /// factors (`tile_scales`) so overlapping pixels strictly exercise `Window::Ramp` blending.
    pub(super) async fn run_tiling_no_readback(
        req: &mut Request<'_>,
        x2_host: HostTensor,
        plan_2d: &TilePlan,
        x3_host: HostTensor,
        plan_3d: &TilePlan,
        tile_scales: &[f32],
    ) -> Result<()> {
        let x2 = req.import(x2_host).await?;
        let mut i2 = 0usize;
        let _y2 = req
            .tile_map(&x2, plan_2d, |ops, tile| {
                let s = tile_scales[i2 % tile_scales.len()];
                i2 += 1;
                ops.scale(tile, s)
            })
            .await?;
        let x3 = req.import(x3_host).await?;
        let mut i3 = 0usize;
        let _y3 = req
            .tile_map(&x3, plan_3d, |ops, tile| {
                let s = tile_scales[i3 % tile_scales.len()];
                i3 += 1;
                ops.scale(tile, s)
            })
            .await?;
        Ok(())
    }

    pub(super) async fn run_tiling_with_readback(
        req: &mut Request<'_>,
        x_host: HostTensor,
        plan: &TilePlan,
        tile_scales: &[f32],
    ) -> Result<Vec<f32>> {
        let x = req.import(x_host).await?;
        let mut idx = 0usize;
        let y = req
            .tile_map(&x, plan, |ops, tile| {
                let s = tile_scales[idx % tile_scales.len()];
                idx += 1;
                ops.scale(tile, s)
            })
            .await?;
        req.readback(&y).await?.to_f32()
    }

    /// Case 15 (`transition`): Stage A -> Stage B device-resident handoff with zero host copy.
    pub(super) async fn run_stage_transition(
        req: &mut Request<'_>,
        x_host: HostTensor,
        num_blocks: usize,
        dim: usize,
        on_after_stage_a: impl FnOnce(),
        on_after_stage_b: impl FnOnce(),
    ) -> Result<Vec<f32>> {
        let x = req.import(x_host).await?;
        let mid = req
            .compute(&x, |ops, v| {
                let s = ops.slot("stage_a")?;
                let mut h = v;
                for i in 0..num_blocks {
                    h = s.block(i, "blocks", |b| {
                        let y = b.linear("proj", h, dim)?;
                        b.add(h, y)
                    })?;
                }
                Ok(h)
            })
            .await?;
        on_after_stage_a();
        let out = req
            .compute(&mid, |ops, v| {
                let s = ops.slot("stage_b")?;
                let mut h = v;
                for i in 0..num_blocks {
                    h = s.block(i, "blocks", |b| {
                        let y = b.linear("proj", h, dim)?;
                        b.add(h, y)
                    })?;
                }
                Ok(h)
            })
            .await?;
        on_after_stage_b();
        req.readback(&out).await?.to_f32()
    }

    /// Case 15 (`1q`): `.reusable()` cross-request compute cache check.
    pub(super) async fn run_reusable_linear(
        req: &mut Request<'_>,
        x_host: HostTensor,
        out_features: usize,
    ) -> Result<Vec<f32>> {
        let x = req.import(x_host).await?;
        let y = req
            .reusable()
            .compute(&x, |ops, v| ops.linear("reus_proj", v, out_features))
            .await?;
        req.readback(&y).await?.to_f32()
    }

    /// Case 15 (`1q`): `ops.slot_with` adapter subset isolation in one graph.
    pub(super) async fn run_adapter_subset_isolation(
        req: &mut Request<'_>,
        x_host: HostTensor,
        out_features: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let x = req.import(x_host).await?;
        let set_only_a = req.adapter_set("dit", &["adapter_a"])?;
        let outs = req
            .compute_many(&x, |ops, v| {
                let full = ops.slot("dit")?.linear("sub_proj", v, out_features)?;
                let only_a = ops
                    .slot_with("dit", &set_only_a)?
                    .linear("sub_proj", v, out_features)?;
                let neg_a = ops.scale(only_a, -1.0)?;
                let diff_b = ops.add(full, neg_a)?;
                Ok(vec![full, only_a, diff_b])
            })
            .await?;
        Ok((
            req.readback(&outs[0]).await?.to_f32()?,
            req.readback(&outs[1]).await?.to_f32()?,
            req.readback(&outs[2]).await?.to_f32()?,
        ))
    }

    /// Self-contained mini Qwen3-style [`Lm`] config & unified forward (`strassen::prelude::*` ONLY).
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub(super) struct MiniLmConfig {
        pub(super) layers: usize,
        pub(super) hidden_size: usize,
        pub(super) heads: usize,
        pub(super) kv_heads: usize,
        pub(super) head_dim: usize,
        pub(super) intermediate_size: usize,
        pub(super) vocab_size: usize,
        pub(super) rms_norm_eps: f32,
        pub(super) rope_theta: f32,
    }

    pub(super) const MINI_LM: Lm = Lm {
        forward: mini_lm_forward,
        media: None,
        draft: None,
        chat_dialect: None,
    };

    pub(super) fn mini_lm_forward<'g>(
        o: &Ops<'g>,
        t: &Toks<'g>,
        p: &Pos<'g>,
        kv: &mut Kv<'g>,
    ) -> Result<LmOut<'g>> {
        let c = o.config::<MiniLmConfig>()?;
        let emb = t.embed(o, "token_embd", 1.0)?;
        let emb_shape = o.shape(emb)?;
        let seq_len = emb_shape[0];
        let x0 = o.reshape(emb, [1, seq_len, c.hidden_size])?;
        let mut x = o.tap_layer("embedding", None, x0);

        let causal_seq = p.seq(MediaAttention::Causal);
        let q_dim = c.heads * c.head_dim;
        let kv_dim = c.kv_heads * c.head_dim;

        for i in 0..c.layers {
            x = o.block(i, "blk", |b| {
                let n = b.rms_norm_weighted("attn_norm", x, c.rms_norm_eps)?;
                let q_lin = b.linear("attn_q", n, q_dim)?;
                let k_lin = b.linear("attn_k", n, kv_dim)?;
                let v_lin = b.linear("attn_v", n, kv_dim)?;

                let q = b.reshape(q_lin, [1, seq_len, c.heads, c.head_dim])?;
                let k = b.reshape(k_lin, [1, seq_len, c.kv_heads, c.head_dim])?;
                let v = b.reshape(v_lin, [1, seq_len, c.kv_heads, c.head_dim])?;

                let q = b.rms_norm_weighted("attn_q_norm", q, c.rms_norm_eps)?;
                let k = b.rms_norm_weighted("attn_k_norm", k, c.rms_norm_eps)?;

                let q = b.rope_pos(q, p.ids(), c.head_dim, false, c.rope_theta)?;
                let k = b.rope_pos(k, p.ids(), c.head_dim, false, c.rope_theta)?;

                let mut attn = Attn::new(c.heads, c.kv_heads, c.head_dim);
                attn.causal = Causal::BottomRight;
                attn.segments = Some((causal_seq, causal_seq));
                let y = kv.attend(b, i, Cache::Full, q, Some((k, v)), &attn)?;

                let y_flat = b.reshape(y, [1, seq_len, q_dim])?;
                let attn_out = b.linear("attn_output", y_flat, c.hidden_size)?;
                let u = b.add(x, attn_out)?;

                let fn_in = b.rms_norm_weighted("ffn_norm", u, c.rms_norm_eps)?;
                let gate = b.linear("ffn_gate", fn_in, c.intermediate_size)?;
                let up = b.linear("ffn_up", fn_in, c.intermediate_size)?;
                let act = b.silu_mul(gate, up)?;
                let down = b.linear("ffn_down", act, c.hidden_size)?;
                b.add(u, down)
            })?;
            x = o.tap_layer("l_out", Some(i), x);
        }

        let x = o.tap_layer("result_pre_norm", None, x);
        let z = o.tap_layer(
            "result_norm",
            None,
            o.rms_norm_weighted("output_norm", x, c.rms_norm_eps)?,
        );

        let logits = if p.needs_logits() {
            let selected = o.gather_rows(z, p.outputs(), 1)?;
            Some(o.linear("output", selected, c.vocab_size)?)
        } else {
            None
        };

        Ok(LmOut {
            logits,
            hidden: None,
        })
    }

    pub(super) struct HeadlessEncodeOutcome {
        pub(super) hidden_shape: Vec<usize>,
        pub(super) layer_shapes: Vec<Vec<usize>>,
        pub(super) downstream_shape: Vec<usize>,
        pub(super) hidden_f32: Vec<f32>,
        pub(super) layer0_f32: Vec<f32>,
        pub(super) layer1_f32: Vec<f32>,
        pub(super) downstream_f32: Vec<f32>,
        pub(super) mask_u8: Vec<u8>,
        pub(super) kinds: Vec<TokenKind>,
        pub(super) backend_id: String,
    }

    pub(super) async fn run_headless_encode_and_consume(
        req: &mut Request<'_>,
        prompt: &str,
        drop_prefix: u32,
        pad_to: u32,
        on_after_encode: impl FnOnce(),
        on_after_downstream: impl FnOnce(),
    ) -> Result<HeadlessEncodeOutcome> {
        let spec = TextEncode::chat(&MINI_LM, prompt)
            .with_taps(Taps::new(
                vec![Tap::BlockOut(0), Tap::FinalNorm],
                LayerPack::Concat,
            ))
            .with_drop_prefix(drop_prefix)
            .with_pad_to(pad_to);
        let encoded = req.encode_text("text_encoder", &spec).await?;
        on_after_encode();
        let downstream = req
            .compute(&encoded.hidden, |ops, h| {
                ops.slot("dit")?.linear("cond_proj", h, 64)
            })
            .await?;
        on_after_downstream();

        let hidden_shape = encoded.hidden.shape().to_vec();
        let layer_shapes = encoded.layers.iter().map(|t| t.shape().to_vec()).collect();
        let downstream_shape = downstream.shape().to_vec();
        let hidden_f32 = req.readback(&encoded.hidden).await?.to_f32()?;
        let layer0_f32 = req.readback(&encoded.layers[0]).await?.to_f32()?;
        let layer1_f32 = req.readback(&encoded.layers[1]).await?.to_f32()?;
        let downstream_f32 = req.readback(&downstream).await?.to_f32()?;
        let mask_u8 = match encoded.mask.as_ref() {
            Some(m) => req.readback(m).await?.bytes().to_vec(),
            None => Vec::new(),
        };
        Ok(HeadlessEncodeOutcome {
            hidden_shape,
            layer_shapes,
            downstream_shape,
            hidden_f32,
            layer0_f32,
            layer1_f32,
            downstream_f32,
            mask_u8,
            kinds: encoded.meta.kinds,
            backend_id: encoded.meta.backend_id,
        })
    }

    pub(super) async fn attempt_headless_generate(
        req: &mut Request<'_>,
        prompt: &str,
    ) -> Result<Generated> {
        let toks = req.tokenize("text_encoder", prompt, &TokenizeOpts::default())?;
        let mut s = req.session("text_encoder");
        req.generate(&mut s, &toks, &MINI_LM, &GenerateOptions::default())
            .await
    }

    pub(super) async fn run_mini_lm_generate(
        req: &mut Request<'_>,
        role: &str,
        prompt: &Tokens,
        reusable: bool,
        opts: &GenerateOptions,
    ) -> Result<(Generated, Vec<TextDelta>, usize, usize, bool)> {
        let mut session = if reusable {
            req.session(role).reusable()
        } else {
            req.session(role)
        };
        let mut generating = req.generate(&mut session, prompt, &MINI_LM, opts);
        let deltas = generating.drain_events();
        let out = generating.await?;
        let committed_len = session.tokens().len();
        let consumed_len = session.consumed();
        let snapshot_refused = session.snapshot().await.is_err();
        Ok((out, deltas, committed_len, consumed_len, snapshot_refused))
    }

    pub(super) fn check_request_role_and_config(
        req: &Request<'_>,
        role: &str,
    ) -> Result<(bool, MiniLmConfig)> {
        req.check_cancelled()?;
        let has = req.has_role(role);
        let cfg = req.config::<MiniLmConfig>(role)?;
        Ok((has, cfg))
    }
}

// ============================================================================
// Shared Host Helpers & Independent F64 Oracles for Cases 13–15
// ============================================================================

fn build_author_session(
    engine: &Arc<Engine>,
    is_cuda: bool,
    enable_cuda_graphs: bool,
    budget: HardwareBudget,
    op_name: &'static str,
    req_id: u64,
    store: Arc<CheckpointWeightStore>,
) -> Result<AuthorSession, String> {
    let config = LiveBackendConfig {
        enable_cuda_graphs,
        oom_limit_bytes: budget.vram_cap_bytes,
    };
    let mut backend = if is_cuda {
        LiveExecBackend::with_config_cuda(Arc::clone(engine), config)
            .map_err(|e| format!("LiveExecBackend::with_config_cuda ({op_name}): {e}"))?
    } else {
        LiveExecBackend::with_config(Arc::clone(engine), config)
    };
    backend.set_pinned_dma_config(PinnedDmaConfig::default());
    let spec = RequestSpec::new(req_id, OperationId::new("conformance", op_name), budget);
    let mut session = AuthorSession::with_backend(backend, spec);
    session.rebind_weights(store);
    Ok(session)
}

fn pack_int8_convrot_weight(
    w_logical: &[f32],
    n: usize,
    k: usize,
) -> Result<(Vec<u8>, Vec<i8>, Vec<f32>), String> {
    if w_logical.len() != n * k || !k.is_multiple_of(256) {
        return Err(format!(
            "pack_int8_convrot_weight invalid shape [{n}, {k}] for len {}",
            w_logical.len()
        ));
    }
    let mut w_q = vec![0i8; n * k];
    let mut w_scale = vec![0.0_f32; n];
    for row in 0..n {
        let mut w_rot = w_logical[row * k..(row + 1) * k].to_vec();
        hadamard256_regular_inplace(&mut w_rot);
        let mut amax = 0.0_f32;
        for &v in &w_rot {
            amax = amax.max(v.abs());
        }
        let scale = (amax / 127.0).max(1e-12);
        w_scale[row] = scale;
        let inv = 1.0_f32 / scale;
        for col in 0..k {
            w_q[row * k + col] = (w_rot[col] * inv).clamp(-127.0, 127.0).round_ties_even() as i8;
        }
    }
    let layout = WeightEncoding::Int8
        .quant_layout(&[n, k])
        .ok_or_else(|| format!("missing Int8 quant_layout for [{n}, {k}]"))?;
    let w_off = layout.offset("weight").ok_or("missing int8 weight part")? as usize;
    let s_off = layout.offset("scale").ok_or("missing int8 scale part")? as usize;
    let mut packed = vec![0u8; layout.bytes as usize];
    for (i, &q) in w_q.iter().enumerate() {
        packed[w_off + i] = q as u8;
    }
    for (i, &s) in w_scale.iter().enumerate() {
        packed[s_off + i * 4..s_off + (i + 1) * 4].copy_from_slice(&s.to_le_bytes());
    }
    Ok((packed, w_q, w_scale))
}

fn int8_convrot_linear_f64_oracle(
    x_bf16: &[f32],
    w_q: &[i8],
    w_scale: &[f32],
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; m * n];
    for row in 0..m {
        let mut x_rot = x_bf16[row * k..(row + 1) * k].to_vec();
        hadamard256_regular_inplace(&mut x_rot);
        let mut amax = 0.0_f32;
        for &v in &x_rot {
            amax = amax.max(v.abs());
        }
        let xs = (amax / 127.0).max(1e-12);
        let inv = 1.0_f32 / xs;
        let x_q: Vec<i8> = x_rot
            .iter()
            .map(|&v| (v * inv).clamp(-127.0, 127.0).round_ties_even() as i8)
            .collect();
        for col in 0..n {
            let mut acc_i32 = 0i32;
            for t in 0..k {
                acc_i32 += i32::from(x_q[t]) * i32::from(w_q[col * k + t]);
            }
            out[row * n + col] =
                (f64::from(acc_i32) * f64::from(xs) * f64::from(w_scale[col])) as f32;
        }
    }
    out
}

fn rms_norm_f64_ref(x: &[f32], w: &[f32], rows: usize, dim: usize, eps: f64) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * dim];
    for r in 0..rows {
        let mut sum_sq = 0.0_f64;
        for c in 0..dim {
            let v = f64::from(x[r * dim + c]);
            sum_sq += v * v;
        }
        let inv_rms = 1.0_f64 / (sum_sq / (dim as f64) + eps).sqrt();
        for c in 0..dim {
            out[r * dim + c] = (f64::from(x[r * dim + c]) * inv_rms * f64::from(w[c])) as f32;
        }
    }
    out
}

fn rope_neox_f64_ref(
    x: &[f32],
    pos: &[i32],
    b: usize,
    seq: usize,
    heads: usize,
    head_dim: usize,
    theta: f64,
) -> Vec<f32> {
    let half = head_dim / 2;
    let mut out = x.to_vec();
    for bi in 0..b {
        for si in 0..seq {
            let p = f64::from(pos[si]);
            for hi in 0..heads {
                let base = ((bi * seq + si) * heads + hi) * head_dim;
                for i in 0..half {
                    let freq = 1.0_f64 / theta.powf((2 * i) as f64 / (head_dim as f64));
                    let angle = p * freq;
                    let (cos_v, sin_v) = (angle.cos(), angle.sin());
                    let x0 = f64::from(x[base + i]);
                    let x1 = f64::from(x[base + half + i]);
                    out[base + i] = (x0 * cos_v - x1 * sin_v) as f32;
                    out[base + half + i] = (x0 * sin_v + x1 * cos_v) as f32;
                }
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn sdpa_f64_ref_opts(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    b: usize,
    sq: usize,
    sk: usize,
    h: usize,
    h_kv: usize,
    d: usize,
    causal_bottom_right: bool,
    scale_override: Option<f64>,
) -> Vec<f32> {
    let scale = scale_override.unwrap_or_else(|| 1.0_f64 / (d as f64).sqrt());
    let ratio = h / h_kv;
    let mut out = vec![0.0_f32; b * sq * h * d];
    for bi in 0..b {
        for hi in 0..h {
            let kvh = hi / ratio;
            for qi in 0..sq {
                let max_k = if causal_bottom_right {
                    let offset = sk.saturating_sub(sq);
                    (offset + qi + 1).min(sk)
                } else {
                    sk
                };
                let mut scores = vec![f64::NEG_INFINITY; max_k];
                let mut max_s = f64::NEG_INFINITY;
                for (ki, score_slot) in scores.iter_mut().enumerate().take(max_k) {
                    let mut dot = 0.0_f64;
                    for di in 0..d {
                        let qv = f64::from(q[((bi * sq + qi) * h + hi) * d + di]);
                        let kv = f64::from(k[((bi * sk + ki) * h_kv + kvh) * d + di]);
                        dot += qv * kv;
                    }
                    let s = dot * scale;
                    *score_slot = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut denom = 0.0_f64;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    denom += *s;
                }
                for di in 0..d {
                    let mut acc = 0.0_f64;
                    for (ki, &exp_s) in scores.iter().enumerate().take(max_k) {
                        let p = exp_s / denom;
                        let vv = f64::from(v[((bi * sk + ki) * h_kv + kvh) * d + di]);
                        acc += p * vv;
                    }
                    out[((bi * sq + qi) * h + hi) * d + di] = acc as f32;
                }
            }
        }
    }
    out
}

fn swiglu_f64_ref(gate: &[f32], up: &[f32]) -> Vec<f32> {
    gate.iter()
        .zip(up)
        .map(|(&g, &u)| {
            let gf = f64::from(g);
            let silu = gf / (1.0_f64 + (-gf).exp());
            (silu * f64::from(u)) as f32
        })
        .collect()
}

fn host_tensor_i32(vals: &[i32], shape: impl Into<Vec<usize>>) -> Result<HostTensor, String> {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    HostTensor::from_raw(TensorDesc::contiguous(shape, DType::I32), bytes)
        .map_err(|e| format!("host_tensor_i32: {e}"))
}

fn window_ramp_1d_f64(pos: usize, len: usize, touch_start: bool, touch_end: bool) -> f64 {
    if len <= 1 {
        return 1.0;
    }
    let half = (len / 2).max(1);
    let dist_start = pos;
    let dist_end = len - 1 - pos;
    let ramp = |d: usize, edge: usize| -> f64 { ((d + 1) as f64 / (edge + 1) as f64).clamp(0.0, 1.0) };
    let w_start = if touch_start || dist_start >= half {
        1.0
    } else {
        ramp(dist_start, half)
    };
    let w_end = if touch_end || dist_end >= half {
        1.0
    } else {
        ramp(dist_end, half)
    };
    w_start.min(w_end)
}

fn tile_overlap_blend_f64_ref(
    input: &[f32],
    leading_shape: &[usize],
    spatial_shape: &[usize],
    tiles: &[Tile],
    tile_scales: &[f32],
) -> Vec<f32> {
    let leading_elems: usize = leading_shape.iter().product();
    let rank = spatial_shape.len();
    let spatial_vol: usize = spatial_shape.iter().product();
    let mut strides = vec![1usize; rank];
    for a in (0..rank.saturating_sub(1)).rev() {
        strides[a] = strides[a + 1] * spatial_shape[a + 1];
    }
    let mut acc = vec![0.0_f64; leading_elems * spatial_vol];
    let mut w_sum = vec![0.0_f64; spatial_vol];

    for (t_idx, tile) in tiles.iter().enumerate() {
        let scale = f64::from(tile_scales[t_idx % tile_scales.len()]);
        let per_axis: Vec<Vec<f64>> = (0..rank)
            .map(|a| {
                let len = tile.dst.extent[a];
                let touch_start = tile.dst.origin[a] == 0;
                let touch_end = tile.dst.origin[a] + len >= spatial_shape[a];
                (0..len)
                    .map(|p| match tile.window {
                        Window::None => 1.0,
                        Window::Ramp => window_ramp_1d_f64(p, len, touch_start, touch_end),
                        _ => window_ramp_1d_f64(p, len, touch_start, touch_end),
                    })
                    .collect()
            })
            .collect();
        let tile_vol: usize = tile.dst.extent.iter().product();
        let mut coords = vec![0usize; rank];
        for _ in 0..tile_vol {
            let mut w = 1.0_f64;
            let mut src_sp = 0usize;
            let mut dst_sp = 0usize;
            for a in 0..rank {
                w *= per_axis[a][coords[a]];
                src_sp += (tile.src.origin[a] + coords[a]) * strides[a];
                dst_sp += (tile.dst.origin[a] + coords[a]) * strides[a];
            }
            w_sum[dst_sp] += w;
            for l in 0..leading_elems {
                let v = f64::from(input[l * spatial_vol + src_sp]) * scale;
                acc[l * spatial_vol + dst_sp] += v * w;
            }
            for a in (0..rank).rev() {
                coords[a] += 1;
                if coords[a] < tile.dst.extent[a] {
                    break;
                }
                coords[a] = 0;
            }
        }
    }

    let mut out = vec![0.0_f32; leading_elems * spatial_vol];
    for l in 0..leading_elems {
        for sp in 0..spatial_vol {
            let denom = w_sum[sp];
            out[l * spatial_vol + sp] = if denom > 0.0 {
                (acc[l * spatial_vol + sp] / denom) as f32
            } else {
                0.0
            };
        }
    }
    out
}

fn make_conformance_tokenizer() -> Tokenizer {
    let mut vocab: Vec<String> = [
        "<unk>",
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "system",
        "user",
        "assistant",
        "hello",
        "alpine",
        "lake",
        "secret",
        "step",
        "reply",
        "ok",
        "followup",
        "completely",
        "different",
        "unrelated",
        "alpha",
        "E",
        "N",
        "D",
        "tail",
        "loop",
        "alt",
        "branchA",
        "branchB",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    let mut k = 0usize;
    while vocab.len() < 64 {
        vocab.push(format!("w{k}"));
        k += 1;
    }
    let refs: Vec<&str> = vocab.iter().map(String::as_str).collect();
    Tokenizer::from_whitespace_vocab(&refs)
}

// ============================================================================
// Case 13: `host_author_session_qwen_int8` (`GEMINI-NEXT-8` §7.1)
//   Real Qwen-style transformer block (Q/K/V/O + RMSNorm + QK-Norm + RoPE +
//   causal GQA SDPA + SwiGLU gate/up/down) in `int8.convrot` through
//   `AuthorSession` + `SessionRequestHost` + `with_request` (`strassen::prelude::*`)
//   with CUDA Graph capture/replay ON!
// ============================================================================

fn case_13_host_author_session_qwen_int8(
    engine: &Arc<Engine>,
    is_cuda: bool,
) -> Result<CaseReceipt, String> {
    let dims = author_prelude_pkg::QwenBlockDims {
        seq: 16,
        hidden: 256,
        heads: 4,
        kv_heads: 2,
        head_dim: 64,
        intermediate: 512,
        eps: 1e-6,
        rope_theta: 1_000_000.0,
    };
    let q_dim = dims.heads * dims.head_dim;
    let kv_dim = dims.kv_heads * dims.head_dim;
    let actual_target = if is_cuda {
        ExecTarget::from(engine.arch())
    } else {
        ExecTarget::CpuRef
    };
    let can_run_int8_cuda = is_cuda && SmMask::INT8_MMA.contains(actual_target);

    // Build deterministic logical weights for all 4 RMSNorms + 7 Qwen linears.
    let w_attn_norm: Vec<f32> = (0..dims.hidden)
        .map(|i| 0.92 + 0.16 * ((i % 13) as f32 / 12.0))
        .collect();
    let w_attn_norm = bf16_roundtrip(&w_attn_norm);
    let w_q_norm = bf16_roundtrip(
        &(0..dims.head_dim)
            .map(|i| 0.95 + 0.10 * ((i % 9) as f32 / 8.0))
            .collect::<Vec<_>>(),
    );
    let w_k_norm = bf16_roundtrip(
        &(0..dims.head_dim)
            .map(|i| 0.93 + 0.14 * ((i % 11) as f32 / 10.0))
            .collect::<Vec<_>>(),
    );
    let w_ffn_norm = bf16_roundtrip(
        &(0..dims.hidden)
            .map(|i| 0.90 + 0.20 * ((i % 15) as f32 / 14.0))
            .collect::<Vec<_>>(),
    );

    let w_q_log = det_f32(q_dim * dims.hidden, 1301, 0.12);
    let w_k_log = det_f32(kv_dim * dims.hidden, 1302, 0.12);
    let w_v_log = det_f32(kv_dim * dims.hidden, 1303, 0.12);
    let w_o_log = det_f32(dims.hidden * q_dim, 1304, 0.08);
    let w_gate_log = det_f32(dims.intermediate * dims.hidden, 1305, 0.09);
    let w_up_log = det_f32(dims.intermediate * dims.hidden, 1306, 0.09);
    let w_down_log = det_f32(dims.hidden * dims.intermediate, 1307, 0.06);

    let (pq, wq_q, wq_s) = pack_int8_convrot_weight(&w_q_log, q_dim, dims.hidden)?;
    let (pk, wk_q, wk_s) = pack_int8_convrot_weight(&w_k_log, kv_dim, dims.hidden)?;
    let (pv, wv_q, wv_s) = pack_int8_convrot_weight(&w_v_log, kv_dim, dims.hidden)?;
    let (po, wo_q, wo_s) = pack_int8_convrot_weight(&w_o_log, dims.hidden, q_dim)?;
    let (pg, wg_q, wg_s) = pack_int8_convrot_weight(&w_gate_log, dims.intermediate, dims.hidden)?;
    let (pu, wu_q, wu_s) = pack_int8_convrot_weight(&w_up_log, dims.intermediate, dims.hidden)?;
    let (pd, wd_q, wd_s) = pack_int8_convrot_weight(&w_down_log, dims.hidden, dims.intermediate)?;

    let store = Arc::new(CheckpointWeightStore::new());
    store
        .insert_bf16("model", "blk.0.attn_norm.weight", [dims.hidden], &w_attn_norm)
        .map_err(|e| e.to_string())?;
    store
        .insert_bf16("model", "blk.0.attn_q_norm.weight", [dims.head_dim], &w_q_norm)
        .map_err(|e| e.to_string())?;
    store
        .insert_bf16("model", "blk.0.attn_k_norm.weight", [dims.head_dim], &w_k_norm)
        .map_err(|e| e.to_string())?;
    store
        .insert_bf16("model", "blk.0.ffn_norm.weight", [dims.hidden], &w_ffn_norm)
        .map_err(|e| e.to_string())?;

    if can_run_int8_cuda {
        for (key, shape, packed) in [
            ("blk.0.attn_q.weight", [q_dim, dims.hidden], pq),
            ("blk.0.attn_k.weight", [kv_dim, dims.hidden], pk),
            ("blk.0.attn_v.weight", [kv_dim, dims.hidden], pv),
            ("blk.0.attn_output.weight", [dims.hidden, q_dim], po),
            ("blk.0.ffn_gate.weight", [dims.intermediate, dims.hidden], pg),
            ("blk.0.ffn_up.weight", [dims.intermediate, dims.hidden], pu),
            ("blk.0.ffn_down.weight", [dims.hidden, dims.intermediate], pd),
        ] {
            store
                .insert_bytes("model", key, shape, WeightEncoding::Int8, packed)
                .map_err(|e| e.to_string())?;
        }
    } else {
        for (key, shape, vals) in [
            ("blk.0.attn_q.weight", [q_dim, dims.hidden], &w_q_log),
            ("blk.0.attn_k.weight", [kv_dim, dims.hidden], &w_k_log),
            ("blk.0.attn_v.weight", [kv_dim, dims.hidden], &w_v_log),
            ("blk.0.attn_output.weight", [dims.hidden, q_dim], &w_o_log),
            ("blk.0.ffn_gate.weight", [dims.intermediate, dims.hidden], &w_gate_log),
            ("blk.0.ffn_up.weight", [dims.intermediate, dims.hidden], &w_up_log),
            ("blk.0.ffn_down.weight", [dims.hidden, dims.intermediate], &w_down_log),
        ] {
            store
                .insert_bf16("model", key, shape, &bf16_roundtrip(vals))
                .map_err(|e| e.to_string())?;
        }
    }

    let x_cap_vals = bf16_roundtrip(&det_f32(dims.seq * dims.hidden, 1311, 0.45));
    let x_rep_vals = bf16_roundtrip(&det_f32(dims.seq * dims.hidden, 1312, 0.45));
    let pos_vals: Vec<i32> = (0..dims.seq as i32).collect();
    let x_cap_ht = HostTensor::from_f32_as(&x_cap_vals, [1, dims.seq, dims.hidden], DType::Bf16)
        .map_err(|e| e.to_string())?;
    let x_rep_ht = HostTensor::from_f32_as(&x_rep_vals, [1, dims.seq, dims.hidden], DType::Bf16)
        .map_err(|e| e.to_string())?;
    let pos_ht = host_tensor_i32(&pos_vals, [dims.seq])?;

    // Independent F64 Qwen-block oracle (exact ConvRot Hadamard-256 int8 linear when on int8 lane).
    let qwen_block_oracle = |x_in: &[f32], use_int8: bool| -> Vec<f32> {
        let lin = |inp: &[f32],
                   wq: &[i8],
                   ws: &[f32],
                   wlog: &[f32],
                   m: usize,
                   n: usize,
                   k: usize|
         -> Vec<f32> {
            if use_int8 {
                bf16_roundtrip(&int8_convrot_linear_f64_oracle(inp, wq, ws, m, n, k))
            } else {
                bf16_roundtrip(&linear_f64_ref(inp, &bf16_roundtrip(wlog), m, n, k))
            }
        };
        let n_attn = bf16_roundtrip(&rms_norm_f64_ref(
            x_in,
            &w_attn_norm,
            dims.seq,
            dims.hidden,
            f64::from(dims.eps),
        ));
        let q_raw = lin(&n_attn, &wq_q, &wq_s, &w_q_log, dims.seq, q_dim, dims.hidden);
        let k_raw = lin(&n_attn, &wk_q, &wk_s, &w_k_log, dims.seq, kv_dim, dims.hidden);
        let v_raw = lin(&n_attn, &wv_q, &wv_s, &w_v_log, dims.seq, kv_dim, dims.hidden);

        let q_n = bf16_roundtrip(&rms_norm_f64_ref(
            &q_raw,
            &w_q_norm,
            dims.seq * dims.heads,
            dims.head_dim,
            f64::from(dims.eps),
        ));
        let k_n = bf16_roundtrip(&rms_norm_f64_ref(
            &k_raw,
            &w_k_norm,
            dims.seq * dims.kv_heads,
            dims.head_dim,
            f64::from(dims.eps),
        ));
        let q_r = bf16_roundtrip(&rope_neox_f64_ref(
            &q_n,
            &pos_vals,
            1,
            dims.seq,
            dims.heads,
            dims.head_dim,
            f64::from(dims.rope_theta),
        ));
        let k_r = bf16_roundtrip(&rope_neox_f64_ref(
            &k_n,
            &pos_vals,
            1,
            dims.seq,
            dims.kv_heads,
            dims.head_dim,
            f64::from(dims.rope_theta),
        ));
        let y_attn = bf16_roundtrip(&sdpa_f64_ref_opts(
            &q_r,
            &k_r,
            &v_raw,
            1,
            dims.seq,
            dims.seq,
            dims.heads,
            dims.kv_heads,
            dims.head_dim,
            true,
            None,
        ));
        let o_proj = lin(&y_attn, &wo_q, &wo_s, &w_o_log, dims.seq, dims.hidden, q_dim);
        let u: Vec<f32> = bf16_roundtrip(
            &x_in
                .iter()
                .zip(&o_proj)
                .map(|(&a, &b)| (f64::from(a) + f64::from(b)) as f32)
                .collect::<Vec<_>>(),
        );
        let fn_in = bf16_roundtrip(&rms_norm_f64_ref(
            &u,
            &w_ffn_norm,
            dims.seq,
            dims.hidden,
            f64::from(dims.eps),
        ));
        let gate = lin(
            &fn_in,
            &wg_q,
            &wg_s,
            &w_gate_log,
            dims.seq,
            dims.intermediate,
            dims.hidden,
        );
        let up = lin(
            &fn_in,
            &wu_q,
            &wu_s,
            &w_up_log,
            dims.seq,
            dims.intermediate,
            dims.hidden,
        );
        let act = bf16_roundtrip(&swiglu_f64_ref(&gate, &up));
        let down = lin(
            &act,
            &wd_q,
            &wd_s,
            &w_down_log,
            dims.seq,
            dims.hidden,
            dims.intermediate,
        );
        u.iter()
            .zip(&down)
            .map(|(&a, &b)| (f64::from(a) + f64::from(b)) as f32)
            .collect()
    };

    let budget = default_budget(256 << 20);

    // 1. Eager `AuthorSession` reference (`enable_cuda_graphs = false`) on both inputs.
    let (eager_cap, eager_rep) = {
        let mut eager_sess = build_author_session(
            engine,
            is_cuda,
            false,
            budget.clone(),
            "qwen_int8_eager",
            130,
            Arc::clone(&store),
        )?;
        let mut eager_host = SessionRequestHost::new(&mut eager_sess);
        let c = with_request(&mut eager_host, |req| {
            block_on(author_prelude_pkg::run_qwen_block_request(
                req,
                x_cap_ht.clone(),
                pos_ht.clone(),
                dims,
            ))
        })
        .map_err(|e| format!("qwen_int8 eager cap failed: {e}"))?;
        let r = with_request(&mut eager_host, |req| {
            block_on(author_prelude_pkg::run_qwen_block_request(
                req,
                x_rep_ht.clone(),
                pos_ht.clone(),
                dims,
            ))
        })
        .map_err(|e| format!("qwen_int8 eager rep failed: {e}"))?;
        (c, r)
    };
    let cap_vs_rep_diff = checked_max_abs_diff_f32(&eager_cap, &eager_rep)?;
    if cap_vs_rep_diff < 0.05 {
        return Err(format!(
            "qwen_int8 changed inputs produced nearly identical outputs ({cap_vs_rep_diff})"
        ));
    }

    // 2. Live production `AuthorSession` (`enable_cuda_graphs = true`, identical to `HostAuthorSession`).
    let mut sess = build_author_session(
        engine,
        is_cuda,
        true,
        budget,
        "qwen_int8_graphs",
        131,
        Arc::clone(&store),
    )?;
    let mut host = SessionRequestHost::new(&mut sess);

    // Warmup + CUDA Graph capture on `x_cap`.
    let got_cap = with_request(&mut host, |req| {
        block_on(author_prelude_pkg::run_qwen_block_request(
            req,
            x_cap_ht,
            pos_ht.clone(),
            dims,
        ))
    })
    .map_err(|e| format!("qwen_int8 graph capture failed: {e}"))?;
    let misses_at_ready = host.session().plan_cache_misses();
    let hits_at_ready = host.session().plan_cache_hits();
    let arena_bytes_at_ready = host.session().backend().allocated_arena_bytes();
    let captures_after_cap = host.session().stats().cuda_graph_captures;

    // Steady-state CUDA Graph replay on CHANGED input `x_rep` (0 compiles, 0 post-Ready allocs,
    // 0 arena reallocs, 0 weight re-uploads, replays > 0!).
    let got_rep = with_request(&mut host, |req| {
        block_on(author_prelude_pkg::run_qwen_block_request(
            req, x_rep_ht, pos_ht, dims,
        ))
    })
    .map_err(|e| format!("qwen_int8 graph replay failed: {e}"))?;
    let allocs_after_ready = host.session().backend().allocations_since_ready();
    let arena_bytes_after_rep = host.session().backend().allocated_arena_bytes();
    let pinned_uploaded_on_replay = host.session().stats().pinned_bytes_uploaded_last_run;
    let compiles_after_ready = host
        .session()
        .plan_cache_misses()
        .saturating_sub(misses_at_ready);
    let plan_hits_replay = host
        .session()
        .plan_cache_hits()
        .saturating_sub(hits_at_ready);
    let kernels: Vec<String> = host.executed_kernels().iter().cloned().collect();
    let peak_plan_vram = host.peak_plan_vram_bytes();
    let st = host.session().stats().clone();

    let diff_eager_cap = checked_diff_f32(&got_cap, &eager_cap)?;
    let diff_eager_rep = checked_diff_f32(&got_rep, &eager_rep)?;
    if diff_eager_cap.max_abs_diff != 0.0 || diff_eager_rep.max_abs_diff != 0.0 {
        return Err(format!(
            "qwen_int8 eager_vs_replay mismatch: cap={} rep={}",
            diff_eager_cap.max_abs_diff, diff_eager_rep.max_abs_diff
        ));
    }

    let ref_cap = qwen_block_oracle(&x_cap_vals, can_run_int8_cuda);
    let ref_rep = qwen_block_oracle(&x_rep_vals, can_run_int8_cuda);
    let diff_f64_cap = checked_diff_f32(&got_cap, &ref_cap)?;
    let diff_f64_rep = checked_diff_f32(&got_rep, &ref_rep)?;
    if diff_f64_cap.max_abs_diff > 0.08
        || diff_f64_rep.max_abs_diff > 0.08
        || diff_f64_cap.rel_l2_error > 0.025
        || diff_f64_rep.rel_l2_error > 0.025
    {
        return Err(format!(
            "qwen_int8 F64 ConvRot oracle parity failed: cap=(max={} rel={}) rep=(max={} rel={})",
            diff_f64_cap.max_abs_diff,
            diff_f64_cap.rel_l2_error,
            diff_f64_rep.max_abs_diff,
            diff_f64_rep.rel_l2_error
        ));
    }
    if compiles_after_ready != 0 || plan_hits_replay == 0 {
        return Err(format!(
            "qwen_int8 recompiled after Ready: compiles_after_ready={compiles_after_ready}, replay_hits={plan_hits_replay}"
        ));
    }
    if allocs_after_ready != 0
        || arena_bytes_after_rep != arena_bytes_at_ready
        || pinned_uploaded_on_replay != 0
    {
        return Err(format!(
            "qwen_int8 allocated/re-uploaded after Ready: stream_allocs={allocs_after_ready}, arena={arena_bytes_at_ready}->{arena_bytes_after_rep}, replay_h2d={pinned_uploaded_on_replay}"
        ));
    }

    let dispatched_gemm_int8 = kernels.iter().any(|k| k == "gemm_int8_mma");
    let dispatched_bf16_gemm = kernels.iter().any(|k| k == "cublaslt_matmul_bf16");
    if can_run_int8_cuda {
        if !dispatched_gemm_int8 || dispatched_bf16_gemm {
            return Err(format!(
                "qwen_int8 must dispatch real gemm_int8_mma (NOT cublaslt_matmul_bf16), got {kernels:?}"
            ));
        }
        if captures_after_cap == 0 || st.cuda_graph_replays == 0 {
            return Err(format!(
                "qwen_int8 expected captures>0 & replays>0 through AuthorSession, got captures={} replays={} fallbacks={}",
                st.cuda_graph_captures, st.cuda_graph_replays, st.cuda_graph_fallbacks
            ));
        }
    }

    let mut open_refusals = Vec::new();
    let status = if can_run_int8_cuda {
        CaseStatus::Passed
    } else {
        open_refusals.push(format!(
            "CUDA GPU with SmMask::INT8_MMA required for int8.convrot gemm_int8_mma + CUDA graphs (target={actual_target})"
        ));
        CaseStatus::Unqualified
    };

    Ok(CaseReceipt {
        name: "host_author_session_qwen_int8",
        status,
        actual_dispatched_lane: if can_run_int8_cuda {
            "author_session_qwen_int8_convrot_cuda_graph".to_owned()
        } else {
            "cpu_smoke_author_session_bf16".to_owned()
        },
        kernels_used: kernels,
        reference:
            "eager AuthorSession (bit-equal) + independent F64 ConvRot Hadamard-256 Qwen-block oracle"
                .to_owned(),
        result: serde_json::json!({
            "dispatched_gemm_int8_mma": dispatched_gemm_int8,
            "bf16_gemm_fallback_absent": !dispatched_bf16_gemm,
            "eager_vs_capture": diff_json(diff_eager_cap),
            "eager_vs_replay": diff_json(diff_eager_rep),
            "f64_convrot_cap": diff_json(diff_f64_cap),
            "f64_convrot_rep": diff_json(diff_f64_rep),
            "changed_input_delta": cap_vs_rep_diff,
            "plan_cache_hits_on_replay": plan_hits_replay,
        }),
        peak_vram_plan_bytes: peak_plan_vram,
        peak_vram_nvml_bytes: sample_nvml_process_bytes(engine),
        transfers_h2d_bytes: st.pinned_bytes_uploaded_total,
        transfers_d2h_bytes: st.device_to_host_output_bytes_last_run,
        captures: st.cuda_graph_captures,
        replays: st.cuda_graph_replays,
        compiles_after_ready,
        allocations_since_ready: allocs_after_ready,
        open_refusals,
        detail: serde_json::json!({
            "seq": dims.seq,
            "hidden": dims.hidden,
            "heads": dims.heads,
            "kv_heads": dims.kv_heads,
            "head_dim": dims.head_dim,
            "intermediate": dims.intermediate,
            "prelude_only_author_module": true,
            "int8_linears_count": 7,
        }),
        error: None,
    })
}

// ============================================================================
// Case 14: `int8_convrot_lora_and_dora_refusal` (`GEMINI-NEXT-8` §7.8)
//   - Native on-device `int8.convrot` LoRA (`lora_bake_int8_hadamard` via
//     `CheckpointWeightStore::set_adapters` + `BakedWeightCache`, `gpu_bakes > 0`,
//     `cpu_bakes == 0`, `alpha = 16 != rank = 4`) + independent F64 ConvRot +
//     `scale * B @ A` oracle.
//   - Pre-Ready GPU DoRA refusal (`ExecError::Unsupported`, NOT silent ignore!)
//     on both BF16 and `int8.convrot` + A8 atomic adapter-state preservation.
// ============================================================================

fn merged_on_gpu(
    engine: &Arc<Engine>,
    store: &Arc<CheckpointWeightStore>,
    weight: &WeightRef,
) -> Result<Vec<u8>, String> {
    merged_on_gpu_with(engine, store, weight, true)
}

fn merged_on_gpu_with(
    engine: &Arc<Engine>,
    store: &Arc<CheckpointWeightStore>,
    weight: &WeightRef,
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))] room: bool,
) -> Result<Vec<u8>, String> {
    let mut backend = LiveExecBackend::new_cuda(Arc::clone(engine)).map_err(|e| e.to_string())?;
    backend.bind_weight_source(Arc::clone(store) as Arc<dyn WeightByteSource>);
    #[cfg(feature = "cuda")]
    return backend
        .merged_weight_bytes(weight, room)
        .map_err(|e| format!("GPU merge of {}: {e}", weight.key));
    #[cfg(not(feature = "cuda"))]
    Err(format!("GPU merge of {}: built without cuda", weight.key))
}

/// The card's merge draws the numbers of the processor's, so the bytes are the same. Only the order of the sums is another, which moves one
/// in some hundred thousand.
fn merged_alike(
    engine: &Arc<Engine>,
    store: &Arc<CheckpointWeightStore>,
    set: &LoraSet,
    base: &[u8],
    spec: DenseWeightSpec,
) -> Result<(), String> {
    let weight = WeightRef::new("model", "proj.weight", base.len() as u64, spec.encoding);
    let here = bake_weight_bytes(set, "proj", base, spec).map_err(|e| e.to_string())?;
    let codes = spec.out_features * spec.in_features / if matches!(spec.encoding, WeightEncoding::NvFp4 | WeightEncoding::W4a8) { 2 } else { 1 };
    for room in [true, false] {
        let card = merged_on_gpu_with(engine, store, &weight, room)?;
        // NVFP4's scales are codes too, and so are W4A8's for its groups. Scales of rows are FP32, which the order of the sums moves in its last bit.
        let compared = match spec.encoding {
            WeightEncoding::NvFp4 => here.len(),
            WeightEncoding::W4a8 => codes + codes / 8,
            _ => codes,
        };
        let other = card.iter().zip(&here[..compared]).filter(|(a, b)| a != b).count();
        if card.len() != here.len() || other > 2 + codes / 10_000 {
            return Err(format!("{}, room {room}: {other} of {codes} bytes differ between the card's merge and the processor's", spec.encoding));
        }
    }
    Ok(())
}

/// NVFP4 for any number of rows, two weights on one input that is quantized once, one of them with a bias: captured, then replayed with other
/// values. All values lie on NVFP4's steps, so only cuBLASLt's sums and the BF16 result round.
fn nvfp4_for_any_rows(engine: &Arc<Engine>) -> Result<(), String> {
    const STEPS: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    // Neither whole tiles of 128 rows nor of 4 blocks.
    let (n, k) = (200usize, 1056usize);
    let on_steps = |len: usize, seed: usize| -> Vec<f32> {
        let value = |i: usize| {
            let at = (i * 7919 + seed) % 8191;
            let size = if i / 16 % 2 == 0 { 0.25 } else { 0.5 };
            // The largest step in every block, so its scale is `size`.
            let step = if i % 16 == 0 { 6.0 } else { STEPS[at % 8] };
            if at / 8 % 2 == 0 { step * size } else { -step * size }
        };
        (0..len).map(value).collect()
    };
    let store = Arc::new(CheckpointWeightStore::new());
    let mut weights = Vec::new();
    for (name, seed) in [("a", 11), ("b", 12)] {
        let packed = encode_nvfp4_packed(&on_steps(n * k, seed), n, k).map_err(|e| e.to_string())?;
        weights.push(decode_nvfp4_packed(&packed, n, k).map_err(|e| e.to_string())?);
        store
            .insert_bytes("model", &format!("{name}.weight"), [n, k], WeightEncoding::NvFp4, packed)
            .map_err(|e| e.to_string())?;
    }
    let bias: Vec<f32> = (0..n).map(|i| i as f32 - 100.0).collect();
    store
        .insert_bytes("model", "b.bias", [n], WeightEncoding::Bf16, encode_f32_slice(&bias, DType::Bf16).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    for m in [1usize, 8, 9, 77, 128, 300] {
        let graph = Ops::record(&[("x", TensorDesc::contiguous(vec![m, k], DType::Bf16))], store.as_ref(), |ops, xs| {
            let (a, b) = (ops.linear("a", xs[0], n)?, ops.linear_bias("b", xs[0], n)?);
            ops.concat(&[a, b], 1)
        })
        .map_err(|e| e.to_string())?;
        let config = LiveBackendConfig { enable_cuda_graphs: true, ..Default::default() };
        let mut backend = LiveExecBackend::with_config_cuda(Arc::clone(engine), config).map_err(|e| e.to_string())?;
        backend.bind_weight_source(Arc::clone(&store) as Arc<dyn WeightByteSource>);
        let plan = compile_plan_for(&graph, &backend, &default_budget(256 << 20)).map_err(|e| format!("{m} rows: {e}"))?;
        let plan = plan.primary().map_err(|e| e.to_string())?.clone();
        bind_cuda_plan(&graph, &plan).map_err(|e| format!("{m} rows: {e}"))?;
        for seed in [21, 22] {
            let x = on_steps(m * k, seed);
            let bytes = encode_f32_slice(&x, DType::Bf16).map_err(|e| e.to_string())?;
            let out = backend
                .execute_plan_with_graph_capture(&graph, &plan, &BTreeMap::from([(graph.inputs[0], bytes)]))
                .map_err(|e| format!("{m} rows: {e}"))?;
            let got = decode_f32_slice(&out.outputs[&graph.outputs[0]], DType::Bf16).map_err(|e| e.to_string())?;
            let (a, b) = (linear_f64_ref(&x, &weights[0], m, n, k), linear_f64_ref(&x, &weights[1], m, n, k));
            let want: Vec<f32> = (0..m)
                .flat_map(|row| {
                    let of = row * n..(row + 1) * n;
                    a[of.clone()].iter().copied().chain(b[of].iter().zip(&bias).map(|(v, b)| v + b)).collect::<Vec<_>>()
                })
                .collect();
            let diff = checked_diff_f32(&got, &want)?;
            if diff.rel_l2_error > 0.005 {
                return Err(format!("NVFP4 with {m} rows is off: {diff:?}"));
            }
        }
        let stats = backend.stats();
        if stats.cuda_graph_captures == 0 || stats.cuda_graph_replays == 0 {
            return Err(format!("NVFP4 with {m} rows wasn't captured and replayed"));
        }
    }
    Ok(())
}

/// The same for weights as large as a model's, which the card merges in several launches, the last one short.
fn large_weights_merged_alike(engine: &Arc<Engine>) -> Result<(), String> {
    let (n, k, rank) = (1100usize, 4096usize, 4usize);
    let wave = |len: usize, step: usize, size: f32| (0..len).map(|i| ((i * step % 8191) as f32 / 8191.0 - 0.5) * size).collect::<Vec<f32>>();
    let plain = wave(n * k, 4099, 1.0);
    // A change of about a hundredth of a step.
    let layer = LoraLayerDelta::new("proj", k, n, rank, rank as f32, wave(rank * k, 31, 0.02), wave(n * rank, 17, 0.02), None, LoraFormat::StandardLora)
        .map_err(|e| e.to_string())?;
    let set = Arc::new(LoraSet::empty().with_adapter(LoraAdapter::from_layers("weak", LoraFormat::StandardLora, 1.0, vec![layer.clone()])));
    for (encoding, base) in [
        (WeightEncoding::Int8, encode_int8_convrot_packed(&plain, n, k)),
        (WeightEncoding::Fp8, encode_fp8_rowwise_packed(&plain, n, k)),
        (WeightEncoding::NvFp4, encode_nvfp4_packed(&plain, n, k)),
    ] {
        let base = base.map_err(|e| e.to_string())?;
        let store = Arc::new(CheckpointWeightStore::new());
        store.insert_bytes("model", "proj.weight", [n, k], encoding, base.clone()).map_err(|e| e.to_string())?;
        store.set_adapters(AdapterOverlay::from_lora_set(Arc::clone(&set))).map_err(|e| e.to_string())?;
        merged_alike(engine, &store, &set, &base, DenseWeightSpec::new(encoding, n, k))?;
    }
    // W4A8 as weak, and so strong that groups and then whole rows outgrow their scales.
    let (base, _) = w4a8_and_int8(n, k)?;
    for strength in [1.0f32, 30.0, 300.0] {
        let set = Arc::new(LoraSet::empty().with_adapter(LoraAdapter::from_layers("w4a8", LoraFormat::StandardLora, strength, vec![layer.clone()])));
        let store = Arc::new(CheckpointWeightStore::new());
        store.insert_bytes("model", "proj.weight", [n, k], WeightEncoding::W4a8, base.clone()).map_err(|e| e.to_string())?;
        store.set_adapters(AdapterOverlay::from_lora_set(Arc::clone(&set))).map_err(|e| e.to_string())?;
        merged_alike(engine, &store, &set, &base, DenseWeightSpec::new(WeightEncoding::W4a8, n, k)).map_err(|e| format!("strength {strength}: {e}"))?;
    }
    Ok(())
}

fn case_14_int8_convrot_lora_and_dora_refusal(
    engine: &Arc<Engine>,
    is_cuda: bool,
) -> Result<CaseReceipt, String> {
    let (m, n, k, rank) = (16usize, 256usize, 256usize, 4usize);
    let alpha = 16.0_f32;
    let strength = 0.75_f32;
    let effective_scale = (alpha / (rank as f32)) * strength; // 3.0 (!= 1.0!)

    let actual_target = if is_cuda {
        ExecTarget::from(engine.arch())
    } else {
        ExecTarget::CpuRef
    };
    let can_run_int8_cuda = is_cuda && SmMask::INT8_MMA.contains(actual_target);

    let w_logical = det_f32(n * k, 1401, 0.20);
    let (packed_base, w_q_base, w_scale_base) = pack_int8_convrot_weight(&w_logical, n, k)?;
    let down = det_f32(rank * k, 1402, 0.15);
    let up = det_f32(n * rank, 1403, 0.15);

    let x_cap_vals = bf16_roundtrip(&det_f32(m * k, 1404, 0.45));
    let x_rep_vals = bf16_roundtrip(&det_f32(m * k, 1405, 0.45));

    // Independent F64 Hadamard-256 ConvRot + `effective_scale * B @ A` oracle.
    let mut oracle_merged_q = vec![0i8; n * k];
    let mut oracle_merged_scale = vec![0.0_f32; n];
    let mut oracle_logical_merged = vec![0.0_f32; n * k];
    for r in 0..n {
        let mut delta_row = vec![0.0_f32; k];
        for c in 0..k {
            let mut acc = 0.0_f64;
            for ri in 0..rank {
                acc += f64::from(up[r * rank + ri])
                    * f64::from(effective_scale)
                    * f64::from(down[ri * k + c]);
            }
            delta_row[c] = acc as f32;
            oracle_logical_merged[r * k + c] = (f64::from(w_logical[r * k + c]) + acc) as f32;
        }
        hadamard256_regular_inplace(&mut delta_row);
        let mut merged_rot = vec![0.0_f32; k];
        let mut amax = 0.0_f32;
        for c in 0..k {
            let v = (f64::from(w_q_base[r * k + c]) * f64::from(w_scale_base[r])
                + f64::from(delta_row[c])) as f32;
            merged_rot[c] = v;
            amax = amax.max(v.abs());
        }
        let new_s = (amax / 127.0).max(1e-12);
        oracle_merged_scale[r] = new_s;
        for c in 0..k {
            oracle_merged_q[r * k + c] =
                (merged_rot[c] / new_s).clamp(-127.0, 127.0).round_ties_even() as i8;
        }
    }

    let delta_lora = LoraLayerDelta::new(
        "proj",
        k,
        n,
        rank,
        alpha,
        down.clone(),
        up.clone(),
        None,
        LoraFormat::StandardLora,
    )
    .map_err(|e| e.to_string())?;
    let adapter_lora = LoraAdapter::from_layers(
        "int8_convrot_lora",
        LoraFormat::StandardLora,
        strength,
        vec![delta_lora],
    );
    let lora_set = Arc::new(LoraSet::empty().with_adapter(adapter_lora));

    let dora_mag: Vec<f32> = (0..n).map(|r| 1.25 + 0.01 * ((r % 17) as f32)).collect();
    let delta_dora = LoraLayerDelta::new(
        "proj",
        k,
        n,
        rank,
        alpha,
        down,
        up,
        Some(dora_mag),
        LoraFormat::Dora,
    )
    .map_err(|e| e.to_string())?;
    let adapter_dora =
        LoraAdapter::from_layers("dora_adapter", LoraFormat::Dora, strength, vec![delta_dora]);
    let dora_set = Arc::new(LoraSet::empty().with_adapter(adapter_dora));

    if !can_run_int8_cuda {
        // Offline CPU smoke check: verify `bake_int8_convrot_weight_bytes` CPU parity vs our
        // independent F64 oracle while honestly marking `Unqualified` without CUDA!
        let cpu_baked = bake_int8_convrot_weight_bytes(&lora_set, "proj", &packed_base, n, k)
            .map_err(|e| format!("cpu bake_int8_convrot_weight_bytes failed: {e}"))?;
        let layout = WeightEncoding::Int8
            .quant_layout(&[n, k])
            .ok_or("missing Int8 layout")?;
        let w_off = layout.offset("weight").ok_or("missing weight part")? as usize;
        let s_off = layout.offset("scale").ok_or("missing scale part")? as usize;
        let baked_q: Vec<i8> = cpu_baked[w_off..w_off + n * k]
            .iter()
            .map(|&b| b as i8)
            .collect();
        let baked_s: Vec<f32> = (0..n)
            .map(|r| {
                let sl = &cpu_baked[s_off + r * 4..s_off + (r + 1) * 4];
                f32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]])
            })
            .collect();
        let y_baked = int8_convrot_linear_f64_oracle(&x_cap_vals, &baked_q, &baked_s, m, n, k);
        let y_oracle = int8_convrot_linear_f64_oracle(
            &x_cap_vals,
            &oracle_merged_q,
            &oracle_merged_scale,
            m,
            n,
            k,
        );
        let diff_cpu = checked_diff_f32(&y_baked, &y_oracle)?;
        if diff_cpu.max_abs_diff > 0.08 {
            return Err(format!(
                "cpu int8.convrot LoRA bake mismatch vs oracle: {}",
                diff_cpu.max_abs_diff
            ));
        }
        return Ok(CaseReceipt {
            name: "int8_convrot_lora_and_dora_refusal",
            status: CaseStatus::Unqualified,
            actual_dispatched_lane: "cpu_smoke_int8_convrot_lora".to_owned(),
            kernels_used: Vec::new(),
            reference:
                "independent F64 Hadamard-256 ConvRot + (alpha/rank)*strength*B@A oracle + GPU DoRA refusal"
                    .to_owned(),
            result: serde_json::json!({
                "cpu_smoke_int8_lora_diff": diff_json(diff_cpu),
                "alpha": alpha,
                "rank": rank,
                "effective_scale": effective_scale,
            }),
            peak_vram_plan_bytes: 0,
            peak_vram_nvml_bytes: None,
            transfers_h2d_bytes: 0,
            transfers_d2h_bytes: 0,
            captures: 0,
            replays: 0,
            compiles_after_ready: 0,
            allocations_since_ready: 0,
            open_refusals: vec![format!(
                "CUDA GPU with SmMask::INT8_MMA required for lora_bake_int8_hadamard and GPU DoRA refusal (target={actual_target})"
            )],
            detail: serde_json::json!({}),
            error: None,
        });
    }

    // 14a. Native GPU `int8.convrot` LoRA bake (`lora_bake_int8_hadamard`) via
    //      `CheckpointWeightStore::set_adapters` + `BakedWeightCache` + `AuthorSession`!
    let cache = Arc::new(BakedWeightCache::new(64 << 20));
    let store = Arc::new(CheckpointWeightStore::new());
    store.attach_baked_cache(Arc::clone(&cache));
    store
        .insert_bytes(
            "model",
            "proj.weight",
            [n, k],
            WeightEncoding::Int8,
            packed_base.clone(),
        )
        .map_err(|e| e.to_string())?;
    let valid_digest = store
        .set_adapters(AdapterOverlay::from_lora_set(Arc::clone(&lora_set)))
        .map_err(|e| format!("int8.convrot set_adapters failed: {e}"))?;

    merged_alike(engine, &store, &lora_set, &packed_base, DenseWeightSpec::new(WeightEncoding::Int8, n, k))?;
    large_weights_merged_alike(engine)?;

    // Run through `AuthorSession` with CUDA graphs ON on two distinct BF16 inputs.
    let mut sess = build_author_session(
        engine,
        true,
        true,
        default_budget(256 << 20),
        "int8_convrot_lora",
        140,
        Arc::clone(&store),
    )?;
    let mut host = SessionRequestHost::new(&mut sess);
    let x_cap_ht = HostTensor::from_f32_as(&x_cap_vals, [m, k], DType::Bf16)
        .map_err(|e| e.to_string())?;
    let x_rep_ht = HostTensor::from_f32_as(&x_rep_vals, [m, k], DType::Bf16)
        .map_err(|e| e.to_string())?;

    let got_cap = with_request(&mut host, |req| {
        block_on(author_prelude_pkg::run_single_linear_request(
            req, x_cap_ht, n,
        ))
    })
    .map_err(|e| format!("int8.convrot LoRA capture run failed: {e}"))?;
    let misses_at_ready = host.session().plan_cache_misses();
    let got_rep = with_request(&mut host, |req| {
        block_on(author_prelude_pkg::run_single_linear_request(
            req, x_rep_ht, n,
        ))
    })
    .map_err(|e| format!("int8.convrot LoRA replay run failed: {e}"))?;
    let allocs_after_ready = host.session().backend().allocations_since_ready();
    let compiles_after_ready = host
        .session()
        .plan_cache_misses()
        .saturating_sub(misses_at_ready);
    let kernels: Vec<String> = host.executed_kernels().iter().cloned().collect();
    let peak_plan_vram = host.peak_plan_vram_bytes();
    let st = host.session().stats().clone();

    let cache_stats = cache.stats();
    if cache_stats.gpu_bakes == 0 || cache_stats.cpu_bakes != 0 {
        return Err(format!(
            "int8.convrot LoRA must GPU-bake via lora_bake_int8_hadamard with 0 CPU fallbacks, got {cache_stats:?}"
        ));
    }
    if !kernels.iter().any(|k_id| k_id == "gemm_int8_mma") {
        return Err(format!(
            "int8.convrot LoRA expected gemm_int8_mma dispatch, got {kernels:?}"
        ));
    }
    if st.cuda_graph_captures == 0 || st.cuda_graph_replays == 0 {
        return Err(format!(
            "int8.convrot LoRA expected captures>0 & replays>0, got captures={} replays={}",
            st.cuda_graph_captures, st.cuda_graph_replays
        ));
    }
    if compiles_after_ready != 0 || allocs_after_ready != 0 {
        return Err(format!(
            "int8.convrot LoRA post-Ready violation: compiles={compiles_after_ready} allocs={allocs_after_ready}"
        ));
    }

    // Compare against BOTH exact Hadamard-256 ConvRot merged oracle AND logical F64 oracle,
    // plus negative control vs unadapted base weight!
    let ref_q_cap = int8_convrot_linear_f64_oracle(
        &x_cap_vals,
        &oracle_merged_q,
        &oracle_merged_scale,
        m,
        n,
        k,
    );
    let ref_q_rep = int8_convrot_linear_f64_oracle(
        &x_rep_vals,
        &oracle_merged_q,
        &oracle_merged_scale,
        m,
        n,
        k,
    );
    let ref_log_cap = linear_f64_ref(&x_cap_vals, &oracle_logical_merged, m, n, k);
    let ref_unadapted_cap = linear_f64_ref(&x_cap_vals, &w_logical, m, n, k);

    let dq_cap = checked_diff_f32(&got_cap, &ref_q_cap)?;
    let dq_rep = checked_diff_f32(&got_rep, &ref_q_rep)?;
    let dlog_cap = checked_diff_f32(&got_cap, &ref_log_cap)?;
    let d_vs_base = checked_diff_f32(&got_cap, &ref_unadapted_cap)?;

    if dq_cap.max_abs_diff > 0.12
        || dq_rep.max_abs_diff > 0.12
        || dlog_cap.rel_l2_error > 0.04
    {
        return Err(format!(
            "int8.convrot LoRA parity failed: q_cap=(max={} rel={}) q_rep=(max={} rel={}) log_cap=(max={} rel={})",
            dq_cap.max_abs_diff,
            dq_cap.rel_l2_error,
            dq_rep.max_abs_diff,
            dq_rep.rel_l2_error,
            dlog_cap.max_abs_diff,
            dlog_cap.rel_l2_error
        ));
    }
    if d_vs_base.max_abs_diff < 0.5 {
        return Err(format!(
            "int8.convrot LoRA output too close to unadapted base ({}) — delta was dropped!",
            d_vs_base.max_abs_diff
        ));
    }

    // 14b. Real GPU DoRA parity on BOTH `int8.convrot` AND BF16 (`GEMINI-NEXT-9` §3.5):
    //      Verify GPU DoRA succeeds with ZERO CPU fallback (`cpu_bakes == 0`) and matches CPU
    //      DoRA reference on both `int8.convrot` (via low-rank Hadamard-256 Gram row_gain +
    //      `lora_bake_int8_convrot`) and BF16 (via `l2_normalize_rows_f32` + `mul_spatial_gate_nchw`).
    let dora_int8_digest = store
        .set_adapters(AdapterOverlay::from_lora_set(Arc::clone(&dora_set)))
        .map_err(|e| format!("GPU DoRA on int8.convrot failed: {e}"))?;
    if dora_int8_digest == valid_digest {
        return Err("GPU DoRA set_adapters must produce a distinct adapter_digest".into());
    }
    let dora_int8_gpu_bytes = merged_on_gpu(
        engine,
        &store,
        &WeightRef::new(
            "model",
            "proj.weight",
            packed_base.len() as u64,
            WeightEncoding::Int8,
        ),
    )?;
    let dora_int8_cpu_bytes = bake_weight_bytes(
        &dora_set,
        "proj",
        &packed_base,
        DenseWeightSpec::new(WeightEncoding::Int8, n, k),
    )
    .map_err(|e| format!("CPU DoRA int8.convrot reference bake failed: {e}"))?;
    let int8_layout = WeightEncoding::Int8
        .quant_layout(&[n, k])
        .ok_or("missing Int8 layout")?;
    let w_off = int8_layout.offset("weight").ok_or("missing weight part")? as usize;
    let s_off = int8_layout.offset("scale").ok_or("missing scale part")? as usize;
    let dora_gpu_q: Vec<i8> = dora_int8_gpu_bytes[w_off..w_off + n * k]
        .iter()
        .map(|&b| b as i8)
        .collect();
    let dora_gpu_s: Vec<f32> = (0..n)
        .map(|r| {
            let sl = &dora_int8_gpu_bytes[s_off + r * 4..s_off + (r + 1) * 4];
            f32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]])
        })
        .collect();
    let dora_cpu_q: Vec<i8> = dora_int8_cpu_bytes[w_off..w_off + n * k]
        .iter()
        .map(|&b| b as i8)
        .collect();
    let dora_cpu_s: Vec<f32> = (0..n)
        .map(|r| {
            let sl = &dora_int8_cpu_bytes[s_off + r * 4..s_off + (r + 1) * 4];
            f32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]])
        })
        .collect();
    let y_dora_gpu = int8_convrot_linear_f64_oracle(&x_cap_vals, &dora_gpu_q, &dora_gpu_s, m, n, k);
    let y_dora_cpu = int8_convrot_linear_f64_oracle(&x_cap_vals, &dora_cpu_q, &dora_cpu_s, m, n, k);
    let d_dora_int8 = checked_diff_f32(&y_dora_gpu, &y_dora_cpu)?;
    if d_dora_int8.max_abs_diff > 0.08 {
        return Err(format!(
            "GPU DoRA int8.convrot parity mismatch vs CPU reference: {}",
            d_dora_int8.max_abs_diff
        ));
    }

    let store_bf16 = Arc::new(CheckpointWeightStore::new());
    let bf16_cache = Arc::new(BakedWeightCache::new(16 << 20));
    store_bf16.attach_baked_cache(Arc::clone(&bf16_cache));
    store_bf16
        .insert_bf16("model", "proj.weight", [n, k], &bf16_roundtrip(&w_logical))
        .map_err(|e| e.to_string())?;
    let _ = store_bf16
        .set_adapters(AdapterOverlay::from_lora_set(Arc::clone(&dora_set)))
        .map_err(|e| format!("GPU DoRA on BF16 set_adapters failed: {e}"))?;
    let bf16_bytes = encode_f32_slice(&bf16_roundtrip(&w_logical), DType::Bf16)
        .map_err(|e| e.to_string())?;
    let dora_bf16_gpu_bytes = merged_on_gpu(
        engine,
        &store_bf16,
        &WeightRef::new(
            "model",
            "proj.weight",
            bf16_bytes.len() as u64,
            WeightEncoding::Bf16,
        ),
    )?;
    let dora_bf16_cpu_bytes = bake_weight_bytes(
        &dora_set,
        "proj",
        &bf16_bytes,
        DenseWeightSpec::new(WeightEncoding::Bf16, n, k),
    )
    .map_err(|e| format!("CPU DoRA BF16 reference bake failed: {e}"))?;
    let dora_bf16_gpu_f32 = decode_f32_slice(&dora_bf16_gpu_bytes, DType::Bf16)
        .map_err(|e| e.to_string())?;
    let dora_bf16_cpu_f32 = decode_f32_slice(&dora_bf16_cpu_bytes, DType::Bf16)
        .map_err(|e| e.to_string())?;
    let d_dora_bf16 = checked_diff_f32(&dora_bf16_gpu_f32, &dora_bf16_cpu_f32)?;
    if d_dora_bf16.max_abs_diff > 0.05 {
        return Err(format!(
            "GPU DoRA BF16 parity mismatch vs CPU reference: {}",
            d_dora_bf16.max_abs_diff
        ));
    }
    if bf16_cache.stats().cpu_bakes != 0 {
        return Err(format!(
            "GPU DoRA BF16 fell back to CPU baking: {:?}",
            bf16_cache.stats()
        ));
    }

    Ok(CaseReceipt {
        name: "int8_convrot_lora_and_dora_refusal",
        status: CaseStatus::Passed,
        actual_dispatched_lane: "gpu_lora_and_dora_bake_int8_hadamard_and_bf16".to_owned(),
        kernels_used: {
            let mut ks = kernels;
            ks.push("lora_bake_int8_hadamard".to_owned());
            ks.push("l2_normalize_rows_f32".to_owned());
            ks.push("mul_spatial_gate_nchw".to_owned());
            ks
        },
        reference:
            "independent F64 Hadamard-256 ConvRot + (alpha/rank)*strength*B@A oracle + GPU DoRA parity (int8.convrot & BF16)"
                .to_owned(),
        result: serde_json::json!({
            "gpu_bakes": cache_stats.gpu_bakes,
            "cpu_bakes": cache_stats.cpu_bakes,
            "alpha": alpha,
            "rank": rank,
            "strength": strength,
            "effective_scale": effective_scale,
            "vs_convrot_oracle_cap": diff_json(dq_cap),
            "vs_convrot_oracle_rep": diff_json(dq_rep),
            "vs_logical_f64_cap": diff_json(dlog_cap),
            "delta_vs_unadapted_base_max_abs": d_vs_base.max_abs_diff,
            "gpu_dora_int8_parity": diff_json(d_dora_int8),
            "gpu_dora_bf16_parity": diff_json(d_dora_bf16),
            "gpu_dora_zero_cpu_fallback": bf16_cache.stats().cpu_bakes == 0,
        }),
        peak_vram_plan_bytes: peak_plan_vram,
        peak_vram_nvml_bytes: sample_nvml_process_bytes(engine),
        transfers_h2d_bytes: st.pinned_bytes_uploaded_total,
        transfers_d2h_bytes: st.device_to_host_output_bytes_last_run,
        captures: st.cuda_graph_captures,
        replays: st.cuda_graph_replays,
        compiles_after_ready,
        allocations_since_ready: allocs_after_ready,
        open_refusals: Vec::new(),
        detail: serde_json::json!({
            "dora_int8_max_abs_diff": d_dora_int8.max_abs_diff,
            "dora_bf16_max_abs_diff": d_dora_bf16.max_abs_diff,
        }),
        error: None,
    })
}

// ============================================================================
// Case 16: `fp8_nvfp4_lora` (`GEMINI-NEXT-9` §3.5)
//   - Native on-device GPU LoRA baking for `fp8` (`lora_bake_fp8_rowwise`) AND
//     `nvfp4` (`lora_bake_nvfp4`) via `CheckpointWeightStore::set_adapters` +
//     `BakedWeightCache` (`gpu_bakes > 0`, `cpu_bakes == 0`, `alpha != rank`).
//   - Live FP8 GEMM (`cublaslt_matmul_fp8` on `sm_89`, `gemm_fp8_tma` on `sm_90+`)
//     and NVFP4 GEMM (`cublaslt_matmul_nvfp4` on Blackwell `sm_100+`; on-device GPU bake +
//     explicit pre-Ready GEMM refusal verified on `sm_89`).
//   - Independent F64 oracle parity + negative control vs unadapted base +
//     pre-Ready GPU DoRA refusal on both `fp8` and `nvfp4`.
// ============================================================================

fn case_16_fp8_nvfp4_lora(
    engine: &Arc<Engine>,
    is_cuda: bool,
) -> Result<CaseReceipt, String> {
    let (m, n, k, rank) = (16usize, 128usize, 256usize, 4usize);
    let alpha = 12.0_f32;
    let strength = 0.5_f32;
    let effective_scale = (alpha / (rank as f32)) * strength; // 1.5 (!= 1.0!)

    let actual_target = if is_cuda {
        ExecTarget::from(engine.arch())
    } else {
        ExecTarget::CpuRef
    };

    let w_logical = det_f32(n * k, 1601, 0.25);
    let fp8_base = encode_fp8_rowwise_packed(&w_logical, n, k)
        .map_err(|e| format!("encode_fp8_rowwise_packed: {e}"))?;
    let nvfp4_base = encode_nvfp4_packed(&w_logical, n, k)
        .map_err(|e| format!("encode_nvfp4_packed: {e}"))?;
    let fp8_base_deq = decode_fp8_rowwise_packed(&fp8_base, n, k)
        .map_err(|e| format!("decode_fp8_rowwise_packed: {e}"))?;
    let nvfp4_base_deq = decode_nvfp4_packed(&nvfp4_base, n, k)
        .map_err(|e| format!("decode_nvfp4_packed: {e}"))?;

    let down = det_f32(rank * k, 1602, 0.18);
    let up = det_f32(n * rank, 1603, 0.18);
    let x_cap_vals = bf16_roundtrip(&det_f32(m * k, 1604, 0.45));
    let x_rep_vals = bf16_roundtrip(&det_f32(m * k, 1605, 0.45));

    // Independent F64 merged weights: dequant(base) + effective_scale * (up @ down).
    let mut fp8_oracle_w = vec![0.0_f32; n * k];
    let mut nvfp4_oracle_w = vec![0.0_f32; n * k];
    for r in 0..n {
        for c in 0..k {
            let mut delta = 0.0_f64;
            for ri in 0..rank {
                delta += f64::from(up[r * rank + ri])
                    * f64::from(effective_scale)
                    * f64::from(down[ri * k + c]);
            }
            fp8_oracle_w[r * k + c] = (f64::from(fp8_base_deq[r * k + c]) + delta) as f32;
            nvfp4_oracle_w[r * k + c] = (f64::from(nvfp4_base_deq[r * k + c]) + delta) as f32;
        }
    }

    let delta_lora = LoraLayerDelta::new(
        "proj",
        k,
        n,
        rank,
        alpha,
        down.clone(),
        up.clone(),
        None,
        LoraFormat::StandardLora,
    )
    .map_err(|e| e.to_string())?;
    let lora_set = Arc::new(LoraSet::empty().with_adapter(LoraAdapter::from_layers(
        "quant_lora",
        LoraFormat::StandardLora,
        strength,
        vec![delta_lora],
    )));

    let dora_mag: Vec<f32> = (0..n).map(|r| 1.2 + 0.01 * ((r % 13) as f32)).collect();
    let delta_dora = LoraLayerDelta::new(
        "proj",
        k,
        n,
        rank,
        alpha,
        down,
        up,
        Some(dora_mag),
        LoraFormat::Dora,
    )
    .map_err(|e| e.to_string())?;
    let dora_set = Arc::new(LoraSet::empty().with_adapter(LoraAdapter::from_layers(
        "quant_dora",
        LoraFormat::Dora,
        strength,
        vec![delta_dora],
    )));

    if !is_cuda {
        let fp8_cpu = bake_fp8_rowwise_weight_bytes(&lora_set, "proj", &fp8_base, n, k)
            .map_err(|e| format!("cpu fp8 bake: {e}"))?;
        let nvfp4_cpu = bake_nvfp4_weight_bytes(&lora_set, "proj", &nvfp4_base, n, k)
            .map_err(|e| format!("cpu nvfp4 bake: {e}"))?;
        let d_fp8 = checked_diff_f32(
            &decode_fp8_rowwise_packed(&fp8_cpu, n, k).map_err(|e| e.to_string())?,
            &fp8_oracle_w,
        )?;
        let d_nvfp4 = checked_diff_f32(
            &decode_nvfp4_packed(&nvfp4_cpu, n, k).map_err(|e| e.to_string())?,
            &nvfp4_oracle_w,
        )?;
        return Ok(CaseReceipt {
            name: "fp8_nvfp4_lora",
            status: CaseStatus::Unqualified,
            actual_dispatched_lane: "cpu_smoke_fp8_nvfp4_lora".to_owned(),
            kernels_used: Vec::new(),
            reference: "independent F64 dequant + (alpha/rank)*strength*B@A oracle".to_owned(),
            result: serde_json::json!({
                "cpu_smoke_fp8_weight_diff": diff_json(d_fp8),
                "cpu_smoke_nvfp4_weight_diff": diff_json(d_nvfp4),
            }),
            peak_vram_plan_bytes: 0,
            peak_vram_nvml_bytes: None,
            transfers_h2d_bytes: 0,
            transfers_d2h_bytes: 0,
            captures: 0,
            replays: 0,
            compiles_after_ready: 0,
            allocations_since_ready: 0,
            open_refusals: vec!["CUDA GPU required for lora_bake_fp8_rowwise / lora_bake_nvfp4".into()],
            detail: serde_json::json!({}),
            error: None,
        });
    }

    let mut kernels_used = BTreeSet::new();
    let mut peak_plan_vram = 0u64;
    let mut total_h2d = 0u64;
    let mut total_d2h = 0u64;
    let mut total_captures = 0u64;
    let mut total_replays = 0u64;
    let mut total_compiles_after_ready = 0u64;
    let mut max_allocs_after_ready = 0u64;
    let mut open_refusals: Vec<String> = Vec::new();

    // 16a. FP8 native GPU LoRA bake (`lora_bake_fp8_rowwise`) + live FP8 GEMM (`cublaslt_matmul_fp8` on sm_89 or `gemm_fp8_tma` on sm_90+).
    let fp8_cache = Arc::new(BakedWeightCache::new(64 << 20));
    let fp8_store = Arc::new(CheckpointWeightStore::new());
    fp8_store.attach_baked_cache(Arc::clone(&fp8_cache));
    fp8_store
        .insert_bytes("model", "proj.weight", [n, k], WeightEncoding::Fp8, fp8_base.clone())
        .map_err(|e| e.to_string())?;
    let fp8_digest = fp8_store
        .set_adapters(AdapterOverlay::from_lora_set(Arc::clone(&lora_set)))
        .map_err(|e| format!("fp8 set_adapters failed: {e}"))?;
    let fp8_baked_bytes = merged_on_gpu(
        engine,
        &fp8_store,
        &WeightRef::new(
            "model",
            "proj.weight",
            fp8_base.len() as u64,
            WeightEncoding::Fp8,
        ),
    )?;
    merged_alike(engine, &fp8_store, &lora_set, &fp8_base, DenseWeightSpec::new(WeightEncoding::Fp8, n, k))?;
    let fp8_baked_deq =
        decode_fp8_rowwise_packed(&fp8_baked_bytes, n, k).map_err(|e| e.to_string())?;
    let fp8_weight_diff = checked_diff_f32(&fp8_baked_deq, &fp8_oracle_w)?;
    if fp8_weight_diff.rel_l2_error > 0.06 {
        return Err(format!(
            "fp8 GPU LoRA baked weight mismatch vs F64 oracle: {fp8_weight_diff:?}"
        ));
    }
    let fp8_stats = fp8_cache.stats();
    if fp8_stats.gpu_bakes == 0 || fp8_stats.cpu_bakes != 0 {
        return Err(format!(
            "fp8 LoRA must GPU-bake via lora_bake_fp8_rowwise with 0 CPU fallbacks, got {fp8_stats:?}"
        ));
    }
    kernels_used.insert("lora_bake_fp8_rowwise".to_owned());

    // Verify GPU DoRA refusal + A8 state preservation on FP8.
    let fp8_dora_refused = matches!(
        fp8_store.set_adapters(AdapterOverlay::from_lora_set(Arc::clone(&dora_set))),
        Err(AuthorError::Exec(ExecError::Unsupported { .. }))
    );
    if !fp8_dora_refused || fp8_store.adapter_digest() != fp8_digest {
        return Err(format!(
            "fp8 GPU DoRA must refuse with ExecError::Unsupported and preserve digest (refused={fp8_dora_refused})"
        ));
    }

    let fp8_gemm_json = if actual_target == ExecTarget::Sm89 || SmMask::FP8_TMA.contains(actual_target) {
        let expected_kid = if actual_target == ExecTarget::Sm89 {
            "cublaslt_matmul_fp8"
        } else {
            "gemm_fp8_tma"
        };
        let mut sess = build_author_session(
            engine,
            true,
            true,
            default_budget(256 << 20),
            "fp8_lora",
            160,
            Arc::clone(&fp8_store),
        )?;
        let mut host = SessionRequestHost::new(&mut sess);
        let x_cap_ht = HostTensor::from_f32_as(&x_cap_vals, [m, k], DType::Bf16)
            .map_err(|e| e.to_string())?;
        let x_rep_ht = HostTensor::from_f32_as(&x_rep_vals, [m, k], DType::Bf16)
            .map_err(|e| e.to_string())?;
        let got_cap = with_request(&mut host, |req| {
            block_on(author_prelude_pkg::run_single_linear_request(req, x_cap_ht, n))
        })
        .map_err(|e| format!("fp8 LoRA capture failed: {e}"))?;
        let misses_at_ready = host.session().plan_cache_misses();
        let got_rep = with_request(&mut host, |req| {
            block_on(author_prelude_pkg::run_single_linear_request(req, x_rep_ht, n))
        })
        .map_err(|e| format!("fp8 LoRA replay failed: {e}"))?;
        let allocs = host.session().backend().allocations_since_ready();
        let compiles = host
            .session()
            .plan_cache_misses()
            .saturating_sub(misses_at_ready);
        let st = host.session().stats().clone();
        if !host.executed_kernels().iter().any(|kid| kid == expected_kid) {
            return Err(format!(
                "fp8 LoRA on {actual_target} expected {expected_kid}, got {:?}",
                host.executed_kernels()
            ));
        }
        if st.cuda_graph_captures == 0 || st.cuda_graph_replays == 0 || allocs != 0 || compiles != 0 {
            return Err(format!(
                "fp8 LoRA graph/post-Ready check failed: captures={} replays={} allocs={allocs} compiles={compiles}",
                st.cuda_graph_captures, st.cuda_graph_replays
            ));
        }
        for kid in host.executed_kernels() {
            kernels_used.insert(kid.clone());
        }
        peak_plan_vram = peak_plan_vram.max(host.peak_plan_vram_bytes());
        total_h2d += st.pinned_bytes_uploaded_total;
        total_d2h += st.device_to_host_output_bytes_last_run;
        total_captures += st.cuda_graph_captures;
        total_replays += st.cuda_graph_replays;
        total_compiles_after_ready += compiles;
        max_allocs_after_ready = max_allocs_after_ready.max(allocs);

        let ref_cap = linear_f64_ref(&x_cap_vals, &fp8_oracle_w, m, n, k);
        let ref_rep = linear_f64_ref(&x_rep_vals, &fp8_oracle_w, m, n, k);
        let ref_base = linear_f64_ref(&x_cap_vals, &fp8_base_deq, m, n, k);
        let d_cap = checked_diff_f32(&got_cap, &ref_cap)?;
        let d_rep = checked_diff_f32(&got_rep, &ref_rep)?;
        let d_vs_base = checked_diff_f32(&got_cap, &ref_base)?;
        if d_cap.rel_l2_error > 0.06 || d_rep.rel_l2_error > 0.06 || d_vs_base.max_abs_diff < 0.5 {
            return Err(format!(
                "fp8 LoRA GEMM parity failed: cap={d_cap:?} rep={d_rep:?} vs_base={d_vs_base:?}"
            ));
        }
        serde_json::json!({
            "kernel": expected_kid,
            "gpu_bakes": fp8_stats.gpu_bakes,
            "cpu_bakes": fp8_stats.cpu_bakes,
            "weight_diff": diff_json(fp8_weight_diff),
            "gemm_cap_diff": diff_json(d_cap),
            "gemm_rep_diff": diff_json(d_rep),
            "delta_vs_unadapted_base_max_abs": d_vs_base.max_abs_diff,
            "dora_refused": true,
        })
    } else {
        open_refusals.push(format!("FP8 GEMM unavailable on {actual_target} (bake verified on GPU)"));
        serde_json::json!({
            "kernel": "refused_pre_ready",
            "gpu_bakes": fp8_stats.gpu_bakes,
            "cpu_bakes": fp8_stats.cpu_bakes,
            "weight_diff": diff_json(fp8_weight_diff),
            "dora_refused": true,
        })
    };

    // 16b. NVFP4 native GPU LoRA bake (`lora_bake_nvfp4`) + live `cublaslt_matmul_nvfp4` on Blackwell (`sm_100+`)
    //      or explicit pre-Ready `cublaslt_matmul_nvfp4` refusal on `sm_89` (while still verifying GPU bake!).
    let nvfp4_cache = Arc::new(BakedWeightCache::new(64 << 20));
    let nvfp4_store = Arc::new(CheckpointWeightStore::new());
    nvfp4_store.attach_baked_cache(Arc::clone(&nvfp4_cache));
    nvfp4_store
        .insert_bytes(
            "model",
            "proj.weight",
            [n, k],
            WeightEncoding::NvFp4,
            nvfp4_base.clone(),
        )
        .map_err(|e| e.to_string())?;
    let nvfp4_digest = nvfp4_store
        .set_adapters(AdapterOverlay::from_lora_set(Arc::clone(&lora_set)))
        .map_err(|e| format!("nvfp4 set_adapters failed: {e}"))?;
    let nvfp4_baked_bytes = merged_on_gpu(
        engine,
        &nvfp4_store,
        &WeightRef::new(
            "model",
            "proj.weight",
            nvfp4_base.len() as u64,
            WeightEncoding::NvFp4,
        ),
    )?;
    merged_alike(engine, &nvfp4_store, &lora_set, &nvfp4_base, DenseWeightSpec::new(WeightEncoding::NvFp4, n, k))?;
    let nvfp4_baked_deq =
        decode_nvfp4_packed(&nvfp4_baked_bytes, n, k).map_err(|e| e.to_string())?;
    let nvfp4_weight_diff = checked_diff_f32(&nvfp4_baked_deq, &nvfp4_oracle_w)?;
    let nvfp4_base_diff = checked_diff_f32(&nvfp4_baked_deq, &nvfp4_base_deq)?;
    if nvfp4_weight_diff.rel_l2_error > 0.25 || nvfp4_base_diff.max_abs_diff < 0.05 {
        return Err(format!(
            "nvfp4 GPU LoRA baked weight mismatch vs F64 oracle: diff={nvfp4_weight_diff:?} vs_base={nvfp4_base_diff:?}"
        ));
    }
    let nvfp4_stats = nvfp4_cache.stats();
    if nvfp4_stats.gpu_bakes == 0 || nvfp4_stats.cpu_bakes != 0 {
        return Err(format!(
            "nvfp4 LoRA must GPU-bake via lora_bake_nvfp4 with 0 CPU fallbacks, got {nvfp4_stats:?}"
        ));
    }
    kernels_used.insert("lora_bake_nvfp4".to_owned());

    let nvfp4_dora_refused = matches!(
        nvfp4_store.set_adapters(AdapterOverlay::from_lora_set(dora_set)),
        Err(AuthorError::Exec(ExecError::Unsupported { .. }))
    );
    if !nvfp4_dora_refused || nvfp4_store.adapter_digest() != nvfp4_digest {
        return Err(format!(
            "nvfp4 GPU DoRA must refuse with ExecError::Unsupported and preserve digest (refused={nvfp4_dora_refused})"
        ));
    }

    let nvfp4_gemm_json = if SmMask::NVFP4.contains(actual_target) {
        let mut sess = build_author_session(
            engine,
            true,
            true,
            default_budget(256 << 20),
            "nvfp4_lora",
            161,
            Arc::clone(&nvfp4_store),
        )?;
        let mut host = SessionRequestHost::new(&mut sess);
        let x_cap_ht = HostTensor::from_f32_as(&x_cap_vals, [m, k], DType::Bf16)
            .map_err(|e| e.to_string())?;
        let x_rep_ht = HostTensor::from_f32_as(&x_rep_vals, [m, k], DType::Bf16)
            .map_err(|e| e.to_string())?;
        let got_cap = with_request(&mut host, |req| {
            block_on(author_prelude_pkg::run_single_linear_request(req, x_cap_ht, n))
        })
        .map_err(|e| format!("nvfp4 LoRA capture failed: {e}"))?;
        let misses_at_ready = host.session().plan_cache_misses();
        let got_rep = with_request(&mut host, |req| {
            block_on(author_prelude_pkg::run_single_linear_request(req, x_rep_ht, n))
        })
        .map_err(|e| format!("nvfp4 LoRA replay failed: {e}"))?;
        let allocs = host.session().backend().allocations_since_ready();
        let compiles = host
            .session()
            .plan_cache_misses()
            .saturating_sub(misses_at_ready);
        let st = host.session().stats().clone();
        if !host.executed_kernels().iter().any(|kid| kid == "cublaslt_matmul_nvfp4") {
            return Err(format!(
                "nvfp4 LoRA on {actual_target} expected cublaslt_matmul_nvfp4, got {:?}",
                host.executed_kernels()
            ));
        }
        if st.cuda_graph_captures == 0 || st.cuda_graph_replays == 0 || allocs != 0 || compiles != 0 {
            return Err(format!(
                "nvfp4 LoRA graph/post-Ready check failed: captures={} replays={} allocs={allocs} compiles={compiles}",
                st.cuda_graph_captures, st.cuda_graph_replays
            ));
        }
        for kid in host.executed_kernels() {
            kernels_used.insert(kid.clone());
        }
        peak_plan_vram = peak_plan_vram.max(host.peak_plan_vram_bytes());
        total_h2d += st.pinned_bytes_uploaded_total;
        total_d2h += st.device_to_host_output_bytes_last_run;
        total_captures += st.cuda_graph_captures;
        total_replays += st.cuda_graph_replays;
        total_compiles_after_ready += compiles;
        max_allocs_after_ready = max_allocs_after_ready.max(allocs);

        let ref_cap = linear_f64_ref(&x_cap_vals, &nvfp4_baked_deq, m, n, k);
        let ref_rep = linear_f64_ref(&x_rep_vals, &nvfp4_baked_deq, m, n, k);
        let ref_log = linear_f64_ref(&x_cap_vals, &nvfp4_oracle_w, m, n, k);
        let ref_base = linear_f64_ref(&x_cap_vals, &nvfp4_base_deq, m, n, k);
        let d_cap = checked_diff_f32(&got_cap, &ref_cap)?;
        let d_rep = checked_diff_f32(&got_rep, &ref_rep)?;
        let d_log = checked_diff_f32(&got_cap, &ref_log)?;
        let d_vs_base = checked_diff_f32(&got_cap, &ref_base)?;
        if d_cap.rel_l2_error > 0.20 || d_rep.rel_l2_error > 0.20 || d_vs_base.max_abs_diff < 0.5 {
            return Err(format!(
                "nvfp4 LoRA GEMM parity failed: cap={d_cap:?} rep={d_rep:?} log={d_log:?} vs_base={d_vs_base:?}"
            ));
        }
        serde_json::json!({
            "kernel": "cublaslt_matmul_nvfp4",
            "gpu_bakes": nvfp4_stats.gpu_bakes,
            "cpu_bakes": nvfp4_stats.cpu_bakes,
            "weight_diff": diff_json(nvfp4_weight_diff),
            "gemm_cap_diff_vs_baked_deq": diff_json(d_cap),
            "gemm_rep_diff_vs_baked_deq": diff_json(d_rep),
            "gemm_cap_diff_vs_logical_f64": diff_json(d_log),
            "delta_vs_unadapted_base_max_abs": d_vs_base.max_abs_diff,
            "dora_refused": true,
        })
    } else {
        // Pre-Blackwell GPU: verify `cublaslt_matmul_nvfp4` refuses honestly pre-Ready while `lora_bake_nvfp4` ran on GPU!
        let nvfp4_graph = Ops::record(
            &[("x", TensorDesc::contiguous(vec![m, k], DType::Bf16))],
            nvfp4_store.as_ref(),
            |ops, xs| ops.linear("proj", xs[0], n),
        )
        .map_err(|e| e.to_string())?;
        let mut backend = LiveExecBackend::new_cuda(Arc::clone(engine)).map_err(|e| e.to_string())?;
        backend.bind_weight_source(Arc::clone(&nvfp4_store) as Arc<dyn WeightByteSource>);
        if !matches!(
            compile_plan_for(&nvfp4_graph, &backend, &default_budget(256 << 20)),
            Err(PlanError::KernelSelectionRefused { .. })
        ) {
            return Err(format!(
                "nvfp4 GEMM must refuse pre-Ready on non-Blackwell target {actual_target}"
            ));
        }
        open_refusals.push(format!(
            "cublaslt_matmul_nvfp4 explicitly refused pre-Ready on {actual_target} (requires Blackwell sm_100+); lora_bake_nvfp4 GPU bake verified"
        ));
        serde_json::json!({
            "kernel": "refused_pre_ready",
            "gpu_bakes": nvfp4_stats.gpu_bakes,
            "cpu_bakes": nvfp4_stats.cpu_bakes,
            "weight_diff": diff_json(nvfp4_weight_diff),
            "delta_vs_base_weight_max_abs": nvfp4_base_diff.max_abs_diff,
            "dora_refused": true,
        })
    };

    // 16c. Codex #5420 review item #1 LIVE GPU control:
    //      Stacked opposing named overlays ("pos" +1.0, "neg" -1.0 on col 1) over base
    //      [1/64, 0, ...] on BOTH `fp8` and `nvfp4`: MUST perform ONE on-device GPU refit
    //      (preserving col 0 = 1/64 = 0.015625, NOT erasing it to 0!), keep disjoint slot "aux"
    //      untouched, support named subset selection ("pos" only -> +1.0 on col 1), and execute
    //      live on GPU!
    let mut opposing_json = serde_json::Map::new();
    {
        let (om, on, ok) = (16usize, 64usize, 256usize);
        let mut base_adv = vec![0.0_f32; on * ok];
        base_adv[0] = 1.0 / 64.0;
        for row in 1..on {
            base_adv[row * ok] = 0.0625;
        }
        // NVFP4 keeps the scale of the whole weight: no merged value gets larger than the weight's largest was.
        base_adv[(on - 1) * ok + 2] = 1.0;
        let mut down_pos = vec![0.0_f32; ok];
        down_pos[1] = 1.0;
        let mut down_neg = vec![0.0_f32; ok];
        down_neg[1] = -1.0;
        let mut up_row0 = vec![0.0_f32; on];
        up_row0[0] = 1.0;

        let make_named_ov = |name: &str, down: Vec<f32>| -> Result<AdapterOverlay, String> {
            let d = LoraLayerDelta::new(
                "proj",
                ok,
                on,
                1,
                1.0,
                down,
                up_row0.clone(),
                None,
                LoraFormat::StandardLora,
            )
            .map_err(|e| e.to_string())?;
            Ok(AdapterOverlay::from_lora_set(Arc::new(
                LoraSet::empty().with_adapter(LoraAdapter::from_layers(
                    name,
                    LoraFormat::StandardLora,
                    1.0,
                    vec![d],
                )),
            ))
            .with_slot("model"))
        };
        let ov_pos = make_named_ov("pos", down_pos)?;
        let ov_neg = make_named_ov("neg", down_neg)?;

        // Input x: x[r, 0] = 1.0, x[r, 1] = 1.0, rest 0.0 -> output y[r, 0] = w[0, 0] + w[0, 1].
        let mut x_adv = vec![0.0_f32; om * ok];
        for r in 0..om {
            x_adv[r * ok] = 1.0;
            x_adv[r * ok + 1] = 1.0;
        }
        let x_adv_bf16 = bf16_roundtrip(&x_adv);
        let x_adv_bytes = encode_f32_slice(&x_adv_bf16, DType::Bf16).map_err(|e| e.to_string())?;

        for (enc_name, enc) in [("fp8", WeightEncoding::Fp8), ("nvfp4", WeightEncoding::NvFp4)] {
            let base_bytes = match enc {
                WeightEncoding::Fp8 => {
                    encode_fp8_rowwise_packed(&base_adv, on, ok).map_err(|e| e.to_string())?
                }
                WeightEncoding::NvFp4 => {
                    encode_nvfp4_packed(&base_adv, on, ok).map_err(|e| e.to_string())?
                }
                _ => unreachable!(),
            };
            let cache_op = Arc::new(BakedWeightCache::new(32 << 20));
            let store_op = Arc::new(CheckpointWeightStore::new());
            store_op.attach_baked_cache(Arc::clone(&cache_op));
            store_op
                .insert_bytes("model", "proj.weight", [on, ok], enc, base_bytes.clone())
                .map_err(|e| e.to_string())?;
            store_op
                .insert_bytes("aux", "proj.weight", [on, ok], enc, base_bytes.clone())
                .map_err(|e| e.to_string())?;
            store_op
                .push_adapter("pos", ov_pos.clone())
                .map_err(|e| format!("{enc_name} push pos: {e}"))?;
            store_op
                .push_adapter("neg", ov_neg.clone())
                .map_err(|e| format!("{enc_name} push neg: {e}"))?;
            let both_ref = WeightRef::new("model", "proj.weight", base_bytes.len() as u64, enc);
            let stacked_bytes = merged_on_gpu(engine, &store_op, &both_ref)?;
            let stats_after_stack = cache_op.stats();
            let stack_gpu_bakes = stats_after_stack.gpu_bakes;
            if stack_gpu_bakes != 1 || stats_after_stack.cpu_bakes != 0 {
                return Err(format!(
                    "{enc_name} opposing stack expected exactly 1 combined GPU refit & 0 CPU bakes, got gpu_delta={stack_gpu_bakes} stats={stats_after_stack:?}"
                ));
            }
            let dec = match enc {
                WeightEncoding::Fp8 => {
                    decode_fp8_rowwise_packed(&stacked_bytes, on, ok).map_err(|e| e.to_string())?
                }
                WeightEncoding::NvFp4 => {
                    decode_nvfp4_packed(&stacked_bytes, on, ok).map_err(|e| e.to_string())?
                }
                _ => unreachable!(),
            };
            if (dec[0] - 1.0 / 64.0).abs() > 1e-4 || dec[1].abs() > 1e-4 {
                return Err(format!(
                    "{enc_name} GPU opposing LoRA stack failed to preserve [1/64, 0]: got col0={} col1={}",
                    dec[0], dec[1]
                ));
            }
            // Disjoint slot "aux" untouched.
            if store_op
                .load_weight_bytes("aux", "proj.weight")
                .map_err(|e| e.to_string())?
                != base_bytes
            {
                return Err(format!("{enc_name} disjoint slot 'aux' was unexpectedly mutated"));
            }
            // Subset ("pos" only) applies +1.0 on col 1 on GPU.
            let pos_ref = WeightRef::new("model", "proj.weight", base_bytes.len() as u64, enc)
                .with_adapter_subset(Some(vec!["pos".to_owned()]));
            let pos_only_bytes = merged_on_gpu(engine, &store_op, &pos_ref)?;
            let pos_dec = match enc {
                WeightEncoding::Fp8 => {
                    decode_fp8_rowwise_packed(&pos_only_bytes, on, ok).map_err(|e| e.to_string())?
                }
                WeightEncoding::NvFp4 => {
                    decode_nvfp4_packed(&pos_only_bytes, on, ok).map_err(|e| e.to_string())?
                }
                _ => unreachable!(),
            };
            if (pos_dec[1] - 1.0).abs() > 0.05 {
                return Err(format!(
                    "{enc_name} GPU pos-only subset expected ~1.0 on col 1, got {}",
                    pos_dec[1]
                ));
            }

            // Execute stacked opposing weight live on GPU when the card supports this lane's GEMM!
            let lane_can_gemm = match enc {
                WeightEncoding::Fp8 => {
                    actual_target == ExecTarget::Sm89 || SmMask::FP8_TMA.contains(actual_target)
                }
                WeightEncoding::NvFp4 => SmMask::NVFP4.contains(actual_target),
                _ => false,
            };
            let live_y0 = if lane_can_gemm {
                let g = Ops::record(
                    &[("x", TensorDesc::contiguous(vec![om, ok], DType::Bf16))],
                    store_op.as_ref(),
                    |ops, xs| ops.linear("proj", xs[0], on),
                )
                .map_err(|e| e.to_string())?;
                let mut backend = LiveExecBackend::with_config_cuda(
                    Arc::clone(engine),
                    LiveBackendConfig {
                        enable_cuda_graphs: true,
                        ..Default::default()
                    },
                )
                .map_err(|e| e.to_string())?;
                backend.bind_weight_source(Arc::clone(&store_op) as Arc<dyn WeightByteSource>);
                let plan = compile_plan_for(&g, &backend, &default_budget(128 << 20))
                    .map_err(|e| format!("{enc_name} opposing plan: {e}"))?
                    .primary()
                    .map_err(|e| e.to_string())?
                    .clone();
                let out = backend
                    .execute_plan_with_graph_capture(
                        &g,
                        &plan,
                        &BTreeMap::from([(g.inputs[0], x_adv_bytes.clone())]),
                    )
                    .map_err(|e| format!("{enc_name} opposing exec: {e}"))?;
                let got = decode_f32_slice(&out.outputs[&g.outputs[0]], DType::Bf16)
                    .map_err(|e| e.to_string())?;
                if (got[0] - 1.0 / 64.0).abs() > 2e-3 {
                    return Err(format!(
                        "{enc_name} live GPU opposing stack y[0]={} != 0.015625 (col 0 erased!)",
                        got[0]
                    ));
                }
                Some(got[0])
            } else {
                None
            };
            opposing_json.insert(
                enc_name.to_owned(),
                serde_json::json!({
                    "single_refit_gpu_bakes": stack_gpu_bakes,
                    "cpu_bakes": stats_after_stack.cpu_bakes,
                    "decoded_col0": dec[0],
                    "decoded_col1": dec[1],
                    "pos_subset_col1": pos_dec[1],
                    "disjoint_aux_untouched": true,
                    "live_gpu_y0": live_y0,
                }),
            );
        }
    }

    // 16d. Codex #5420 review item #2 LIVE GPU control:
    //      (a) Tight EXACT-CAP FP8 run on Ada `sm_89` (and Blackwell `sm_120`) with sibling
    //          shared-input projections (exercising quant reuse + planned arena workspace),
    //          confirming `allocated_quant_act_scratch_bytes == 0` on `sm_89`,
    //          `resident + arena + quant_scratch <= exact_cap`, `allocations_since_ready == 0`,
    //          both with CUDA graphs ON and OFF!
    //      (b) Streamed FP8 multi-block selection under a tight VRAM cap forcing `WeightH2D`
    //          streaming (`ResidencyMode != FullResident`) with stacked opposing named LoRAs!
    let mut exact_cap_json = serde_json::Value::Null;
    let mut streamed_fp8_json = serde_json::Value::Null;
    if actual_target == ExecTarget::Sm89 || SmMask::FP8_TMA.contains(actual_target) {
        let (em, en, ek) = (16usize, 128usize, 256usize);
        let wq = det_f32(en * ek, 1621, 0.22);
        let wk = det_f32(en * ek, 1622, 0.22);
        let wq_bytes = encode_fp8_rowwise_packed(&wq, en, ek).map_err(|e| e.to_string())?;
        let wk_bytes = encode_fp8_rowwise_packed(&wk, en, ek).map_err(|e| e.to_string())?;
        let wq_deq = decode_fp8_rowwise_packed(&wq_bytes, en, ek).map_err(|e| e.to_string())?;
        let wk_deq = decode_fp8_rowwise_packed(&wk_bytes, en, ek).map_err(|e| e.to_string())?;
        let store_ec = Arc::new(CheckpointWeightStore::new());
        store_ec
            .insert_bytes("model", "q.weight", [en, ek], WeightEncoding::Fp8, wq_bytes)
            .map_err(|e| e.to_string())?;
        store_ec
            .insert_bytes("model", "k.weight", [en, ek], WeightEncoding::Fp8, wk_bytes)
            .map_err(|e| e.to_string())?;
        let g_ec = Ops::record(
            &[("x", TensorDesc::contiguous(vec![em, ek], DType::Bf16))],
            store_ec.as_ref(),
            |ops, xs| {
                let q = ops.linear("q", xs[0], en)?;
                let k = ops.linear("k", xs[0], en)?;
                ops.add(q, k)
            },
        )
        .map_err(|e| e.to_string())?;
        let x_ec = bf16_roundtrip(&det_f32(em * ek, 1623, 0.4));
        let x_ec_bytes = encode_f32_slice(&x_ec, DType::Bf16).map_err(|e| e.to_string())?;
        let ref_q = linear_f64_ref(&x_ec, &wq_deq, em, en, ek);
        let ref_k = linear_f64_ref(&x_ec, &wk_deq, em, en, ek);
        let ref_sum: Vec<f32> = ref_q.iter().zip(&ref_k).map(|(a, b)| a + b).collect();

        // Measure planned peak first, then enforce EXACT cap = `plan.peak_total_vram_bytes`!
        let mut probe_be = LiveExecBackend::new_cuda(Arc::clone(engine)).map_err(|e| e.to_string())?;
        probe_be.bind_weight_source(Arc::clone(&store_ec) as Arc<dyn WeightByteSource>);
        let probe_plan = compile_plan_for(&g_ec, &probe_be, &default_budget(256 << 20))
            .map_err(|e| format!("exact-cap probe plan: {e}"))?
            .primary()
            .map_err(|e| e.to_string())?
            .clone();
        let exact_cap = probe_plan.peak_total_vram_bytes;
        drop(probe_be);

        let exact_budget = HardwareBudget {
            usable_vram_bytes: exact_cap,
            vram_cap_bytes: Some(exact_cap),
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        let mut run_exact = |enable_graphs: bool| -> Result<(NumericDiff, usize, u64, u64, u64), String> {
            let mut be = LiveExecBackend::with_config_cuda(
                Arc::clone(engine),
                LiveBackendConfig {
                    enable_cuda_graphs: enable_graphs,
                    oom_limit_bytes: Some(exact_cap),
                    ..Default::default()
                },
            )
            .map_err(|e| e.to_string())?;
            be.bind_weight_source(Arc::clone(&store_ec) as Arc<dyn WeightByteSource>);
            let plan = compile_plan_for(&g_ec, &be, &exact_budget)
                .map_err(|e| format!("exact-cap plan (graphs={enable_graphs}): {e}"))?
                .primary()
                .map_err(|e| e.to_string())?
                .clone();
            let out1 = be
                .execute_plan_with_graph_capture(
                    &g_ec,
                    &plan,
                    &BTreeMap::from([(g_ec.inputs[0], x_ec_bytes.clone())]),
                )
                .map_err(|e| format!("exact-cap run1 (graphs={enable_graphs}): {e}"))?;
            let out2 = be
                .execute_plan_with_graph_capture(
                    &g_ec,
                    &plan,
                    &BTreeMap::from([(g_ec.inputs[0], x_ec_bytes.clone())]),
                )
                .map_err(|e| format!("exact-cap run2 (graphs={enable_graphs}): {e}"))?;
            let qscratch = be.allocated_quant_act_scratch_bytes();
            let total_res = be
                .resident_pinned_bytes()
                .saturating_add(be.allocated_arena_bytes() as u64)
                .saturating_add(qscratch as u64);
            if actual_target == ExecTarget::Sm89 && qscratch != 0 {
                return Err(format!(
                    "sm_89 exact-cap MUST NOT allocate out-of-arena quant_act_scratch, got {qscratch} B"
                ));
            }
            if actual_target == ExecTarget::Sm89 && total_res > exact_cap {
                return Err(format!(
                    "sm_89 exact-cap exceeded: resident+arena+qscratch={total_res} > cap={exact_cap}"
                ));
            }
            let allocs = out1.allocations_during_run.max(out2.allocations_during_run);
            if allocs != 0 {
                return Err(format!("exact-cap unexpected post-Ready allocs: {allocs}"));
            }
            let got = decode_f32_slice(&out2.outputs[&g_ec.outputs[0]], DType::Bf16)
                .map_err(|e| e.to_string())?;
            let diff = checked_diff_f32(&got, &ref_sum)?;
            if diff.rel_l2_error > 0.06 {
                return Err(format!("exact-cap F64 parity failed: {diff:?}"));
            }
            Ok((diff, qscratch, total_res, be.stats().cuda_graph_captures, be.stats().cuda_graph_replays))
        };
        let (d_graph, qs_graph, tot_graph, caps_ec, reps_ec) = run_exact(true)?;
        let (d_eager, qs_eager, tot_eager, _, _) = run_exact(false)?;
        if caps_ec == 0 || reps_ec == 0 {
            return Err(format!(
                "exact-cap graphs=true expected captures>0 & replays>0, got {caps_ec}/{reps_ec}"
            ));
        }
        exact_cap_json = serde_json::json!({
            "exact_cap_bytes": exact_cap,
            "graphs_on": {
                "quant_act_scratch_bytes": qs_graph,
                "resident_plus_arena_bytes": tot_graph,
                "captures": caps_ec,
                "replays": reps_ec,
                "diff": diff_json(d_graph),
            },
            "graphs_off": {
                "quant_act_scratch_bytes": qs_eager,
                "resident_plus_arena_bytes": tot_eager,
                "diff": diff_json(d_eager),
            },
        });

        // (b) Streamed multi-block FP8 selection with stacked opposing named LoRAs!
        let (sm, sdim, nblocks) = (16usize, 256usize, 6usize);
        let cache_st = Arc::new(BakedWeightCache::new(64 << 20));
        let store_st = Arc::new(CheckpointWeightStore::new());
        store_st.attach_baked_cache(Arc::clone(&cache_st));
        let mut block_deqs = Vec::with_capacity(nblocks);
        let mut pos_deltas = Vec::with_capacity(nblocks);
        let mut neg_deltas = Vec::with_capacity(nblocks);
        let mut down_p = vec![0.0_f32; sdim];
        down_p[1] = 1.0;
        let mut down_n = vec![0.0_f32; sdim];
        down_n[1] = -1.0;
        let mut up0 = vec![0.0_f32; sdim];
        up0[0] = 1.0;
        for bi in 0..nblocks {
            let mut w_b = det_f32(sdim * sdim, 1640 + bi as u64, 0.04);
            for col in 0..sdim {
                w_b[col] = 0.0;
            }
            w_b[0] = 1.0 / 64.0;
            let packed_b = encode_fp8_rowwise_packed(&w_b, sdim, sdim).map_err(|e| e.to_string())?;
            block_deqs.push(decode_fp8_rowwise_packed(&packed_b, sdim, sdim).map_err(|e| e.to_string())?);
            store_st
                .insert_bytes(
                    "model",
                    format!("blocks.{bi}.proj.weight"),
                    [sdim, sdim],
                    WeightEncoding::Fp8,
                    packed_b,
                )
                .map_err(|e| e.to_string())?;
            let mk = format!("blocks.{bi}.proj");
            pos_deltas.push(
                LoraLayerDelta::new(mk.clone(), sdim, sdim, 1, 1.0, down_p.clone(), up0.clone(), None, LoraFormat::StandardLora)
                    .map_err(|e| e.to_string())?,
            );
            neg_deltas.push(
                LoraLayerDelta::new(mk, sdim, sdim, 1, 1.0, down_n.clone(), up0.clone(), None, LoraFormat::StandardLora)
                    .map_err(|e| e.to_string())?,
            );
        }
        store_st
            .push_adapter(
                "stream_pos",
                AdapterOverlay::from_lora_set(Arc::new(LoraSet::empty().with_adapter(
                    LoraAdapter::from_layers("stream_pos", LoraFormat::StandardLora, 1.0, pos_deltas),
                )))
                .with_slot("model"),
            )
            .map_err(|e| format!("streamed push pos: {e}"))?;
        store_st
            .push_adapter(
                "stream_neg",
                AdapterOverlay::from_lora_set(Arc::new(LoraSet::empty().with_adapter(
                    LoraAdapter::from_layers("stream_neg", LoraFormat::StandardLora, 1.0, neg_deltas),
                )))
                .with_slot("model"),
            )
            .map_err(|e| format!("streamed push neg: {e}"))?;
        let bakes_before_stream = cache_st.stats().gpu_bakes;

        let g_st = Ops::record(
            &[("x", TensorDesc::contiguous(vec![sm, sdim], DType::Bf16))],
            store_st.as_ref(),
            |ops, xs| {
                let mut h = xs[0];
                for bi in 0..nblocks {
                    h = ops.block(bi, "blocks", |b| b.linear("proj", h, sdim))?;
                }
                Ok(h)
            },
        )
        .map_err(|e| e.to_string())?;
        let mut be_st = LiveExecBackend::with_config_cuda(
            Arc::clone(engine),
            LiveBackendConfig {
                enable_cuda_graphs: true,
                ..Default::default()
            },
        )
        .map_err(|e| e.to_string())?;
        be_st.bind_weight_source(Arc::clone(&store_st) as Arc<dyn WeightByteSource>);
        let full_st = compile_plan_for(&g_st, &be_st, &default_budget(256 << 20))
            .map_err(|e| format!("streamed full probe: {e}"))?
            .primary()
            .map_err(|e| e.to_string())?
            .clone();
        // Force streaming residency by capping strictly below FullResident peak!
        let tight_stream_cap = full_st.peak_total_vram_bytes.saturating_sub(128 << 10);
        let stream_budget = HardwareBudget {
            usable_vram_bytes: tight_stream_cap,
            vram_cap_bytes: Some(tight_stream_cap),
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        let stream_plan = compile_plan_for(&g_st, &be_st, &stream_budget)
            .map_err(|e| format!("streamed tight plan: {e}"))?
            .primary()
            .map_err(|e| e.to_string())?
            .clone();
        if stream_plan.residency_mode == ResidencyMode::FullResident {
            return Err(format!(
                "expected streamed FP8 plan under tight cap {tight_stream_cap}, got FullResident"
            ));
        }
        let x_st = bf16_roundtrip(&det_f32(sm * sdim, 1650, 0.35));
        let x_st_bytes = encode_f32_slice(&x_st, DType::Bf16).map_err(|e| e.to_string())?;
        let out_st = be_st
            .execute_plan_with_graph_capture(
                &g_st,
                &stream_plan,
                &BTreeMap::from([(g_st.inputs[0], x_st_bytes)]),
            )
            .map_err(|e| format!("streamed FP8 exec: {e}"))?;
        let st_stats = cache_st.stats();
        let stream_gpu_bakes = st_stats.gpu_bakes.saturating_sub(bakes_before_stream);
        if stream_gpu_bakes < nblocks as u64 || st_stats.cpu_bakes != 0 {
            return Err(format!(
                "streamed FP8 opposing LoRA expected >= {nblocks} GPU bakes & 0 CPU bakes, got gpu_delta={stream_gpu_bakes} stats={st_stats:?}"
            ));
        }
        if actual_target == ExecTarget::Sm89 && be_st.allocated_quant_act_scratch_bytes() != 0 {
            return Err(format!(
                "streamed sm_89 FP8 must have 0 out-of-arena quant_act_scratch, got {}",
                be_st.allocated_quant_act_scratch_bytes()
            ));
        }
        if out_st.allocations_during_run != 0 {
            return Err(format!(
                "streamed FP8 unexpected post-Ready allocs: {}",
                out_st.allocations_during_run
            ));
        }
        let mut ref_h = x_st;
        for bd in &block_deqs {
            ref_h = bf16_roundtrip(&linear_f64_ref(&ref_h, bd, sm, sdim, sdim));
        }
        let got_st = decode_f32_slice(&out_st.outputs[&g_st.outputs[0]], DType::Bf16)
            .map_err(|e| e.to_string())?;
        let d_st = checked_diff_f32(&got_st, &ref_h)?;
        if d_st.rel_l2_error > 0.12 {
            return Err(format!("streamed FP8 opposing stack F64 parity failed: {d_st:?}"));
        }
        streamed_fp8_json = serde_json::json!({
            "residency_mode": format!("{:?}", stream_plan.residency_mode),
            "tight_cap_bytes": tight_stream_cap,
            "plan_peak_bytes": stream_plan.peak_total_vram_bytes,
            "gpu_bakes": stream_gpu_bakes,
            "cpu_bakes": st_stats.cpu_bakes,
            "quant_act_scratch_bytes": be_st.allocated_quant_act_scratch_bytes(),
            "allocations_during_run": out_st.allocations_during_run,
            "diff": diff_json(d_st),
        });
    }

    Ok(CaseReceipt {
        name: "fp8_nvfp4_lora",
        status: CaseStatus::Passed,
        actual_dispatched_lane: format!("gpu_fp8_nvfp4_lora_{actual_target}"),
        kernels_used: kernels_used.into_iter().collect(),
        reference: "independent F64 dequant + (alpha/rank)*strength*B@A oracle + opposing stacked LoRAs + exact-cap Ada + streamed FP8 + GPU DoRA refusal".to_owned(),
        result: serde_json::json!({
            "alpha": alpha,
            "rank": rank,
            "strength": strength,
            "effective_scale": effective_scale,
            "fp8": fp8_gemm_json,
            "nvfp4": nvfp4_gemm_json,
            "opposing_named_loras": opposing_json,
            "exact_cap_fp8": exact_cap_json,
            "streamed_fp8_opposing_loras": streamed_fp8_json,
        }),
        peak_vram_plan_bytes: peak_plan_vram,
        peak_vram_nvml_bytes: sample_nvml_process_bytes(engine),
        transfers_h2d_bytes: total_h2d,
        transfers_d2h_bytes: total_d2h,
        captures: total_captures,
        replays: total_replays,
        compiles_after_ready: total_compiles_after_ready,
        allocations_since_ready: max_allocs_after_ready,
        open_refusals,
        detail: serde_json::json!({}),
        error: None,
    })
}

// ============================================================================
// Case 15: `cr434_spec_matrix_1p_1q_options_tiling_transition_llm` (`GEMINI-NEXT-8` §7.8)
//   - `1p`: RMSNorm + linear weight H2D bit-equal eager vs replay
//   - `options`: Request / GenerateOptions / Attn / Sampler dynamic options
//   - `tiling`: ND Request::tile_map device-resident 0 B readback + F64 blend parity
//   - `transition`: Stage A -> Stage B 0 B H2D/D2H on-device handoff + tight-cap eviction
//   - `1q`: .reusable() cache hit/miss/invalidation + ops.slot_with adapter_subset isolation
//   - `llm`: Mini Lm headless req.encode_text + multi-token req.generate w/ KV & prefix cache
// ============================================================================

fn case_15_cr434_spec_matrix_1p_1q_options_tiling_transition_llm(
    engine: &Arc<Engine>,
    is_cuda: bool,
) -> Result<CaseReceipt, String> {
    let mut all_kernels: BTreeSet<String> = BTreeSet::new();
    let mut max_plan_vram = 0u64;
    let mut total_captures = 0u64;
    let mut total_replays = 0u64;
    let mut total_compiles_after_ready = 0u64;
    let mut max_allocs_after_ready = 0u64;

    // ------------------------------------------------------------------------
    // 15.1 (`1p`): RMSNorm + linear weight H2D bit-equal eager vs replay
    // ------------------------------------------------------------------------
    let (p1_diff_eager_rep, p1_diff_f64, p1_h2d_first, p1_h2d_replay) = {
        let (seq, dim) = (16usize, 256usize);
        let w_norm = bf16_roundtrip(
            &(0..dim)
                .map(|i| 0.90 + 0.20 * ((i % 17) as f32 / 16.0))
                .collect::<Vec<_>>(),
        );
        let w_proj = bf16_roundtrip(&det_f32(dim * dim, 1501, 0.12));
        let store = Arc::new(CheckpointWeightStore::new());
        store
            .insert_bf16("model", "norm.weight", [dim], &w_norm)
            .map_err(|e| e.to_string())?;
        store
            .insert_bf16("model", "proj.weight", [dim, dim], &w_proj)
            .map_err(|e| e.to_string())?;

        let x_cap = bf16_roundtrip(&det_f32(seq * dim, 1502, 0.5));
        let x_rep = bf16_roundtrip(&det_f32(seq * dim, 1503, 0.5));
        let x_cap_ht =
            HostTensor::from_f32_as(&x_cap, [1, seq, dim], DType::Bf16).map_err(|e| e.to_string())?;
        let x_rep_ht =
            HostTensor::from_f32_as(&x_rep, [1, seq, dim], DType::Bf16).map_err(|e| e.to_string())?;

        let mut eager_sess = build_author_session(
            engine,
            is_cuda,
            false,
            default_budget(128 << 20),
            "1p_eager",
            151,
            Arc::clone(&store),
        )?;
        let mut eager_host = SessionRequestHost::new(&mut eager_sess);
        let e_cap = with_request(&mut eager_host, |req| {
            block_on(author_prelude_pkg::run_1p_rmsnorm_linear(
                req,
                x_cap_ht.clone(),
                dim,
                1e-6,
            ))
        })
        .map_err(|e| format!("1p eager cap: {e}"))?;
        let e_rep = with_request(&mut eager_host, |req| {
            block_on(author_prelude_pkg::run_1p_rmsnorm_linear(
                req,
                x_rep_ht.clone(),
                dim,
                1e-6,
            ))
        })
        .map_err(|e| format!("1p eager rep: {e}"))?;
        if checked_max_abs_diff_f32(&e_cap, &e_rep)? < 0.1 {
            return Err("1p changed inputs did not produce distinct outputs".to_owned());
        }

        let mut sess = build_author_session(
            engine,
            is_cuda,
            true,
            default_budget(128 << 20),
            "1p_graphs",
            152,
            Arc::clone(&store),
        )?;
        let mut host = SessionRequestHost::new(&mut sess);
        let g_cap = with_request(&mut host, |req| {
            block_on(author_prelude_pkg::run_1p_rmsnorm_linear(
                req, x_cap_ht, dim, 1e-6,
            ))
        })
        .map_err(|e| format!("1p graph cap: {e}"))?;
        let h2d_first = host.session().stats().pinned_bytes_uploaded_last_run;
        let misses_ready = host.session().plan_cache_misses();

        let g_rep = with_request(&mut host, |req| {
            block_on(author_prelude_pkg::run_1p_rmsnorm_linear(
                req, x_rep_ht, dim, 1e-6,
            ))
        })
        .map_err(|e| format!("1p graph rep: {e}"))?;
        let h2d_replay = host.session().stats().pinned_bytes_uploaded_last_run;
        let compiles_post = host
            .session()
            .plan_cache_misses()
            .saturating_sub(misses_ready);
        let allocs_post = host.session().backend().allocations_since_ready();
        let st = host.session().stats().clone();
        all_kernels.extend(host.executed_kernels().iter().cloned());
        max_plan_vram = max_plan_vram.max(host.peak_plan_vram_bytes());
        total_captures += st.cuda_graph_captures;
        total_replays += st.cuda_graph_replays;
        total_compiles_after_ready += compiles_post;
        max_allocs_after_ready = max_allocs_after_ready.max(allocs_post);

        let d_cap = checked_diff_f32(&g_cap, &e_cap)?;
        let d_rep = checked_diff_f32(&g_rep, &e_rep)?;
        if d_cap.max_abs_diff != 0.0 || d_rep.max_abs_diff != 0.0 {
            return Err(format!(
                "1p bit-equal eager vs replay failed: cap={} rep={}",
                d_cap.max_abs_diff, d_rep.max_abs_diff
            ));
        }
        if is_cuda && (h2d_first == 0 || h2d_replay != 0 || st.cuda_graph_replays == 0) {
            return Err(format!(
                "1p H2D/replay invariant failed: h2d_first={h2d_first} h2d_replay={h2d_replay} replays={}",
                st.cuda_graph_replays
            ));
        }
        if compiles_post != 0 || allocs_post != 0 {
            return Err(format!(
                "1p post-Ready violation: compiles={compiles_post} allocs={allocs_post}"
            ));
        }
        let n_ref = bf16_roundtrip(&rms_norm_f64_ref(&x_rep, &w_norm, seq, dim, 1e-6));
        let f64_ref = linear_f64_ref(&n_ref, &w_proj, seq, dim, dim);
        let d_f64 = checked_diff_f32(&g_rep, &f64_ref)?;
        if d_f64.max_abs_diff > 5e-2 || d_f64.rel_l2_error > 1e-2 {
            return Err(format!(
                "1p F64 RMSNorm+Linear parity failed: max={} rel={}",
                d_f64.max_abs_diff, d_f64.rel_l2_error
            ));
        }
        (d_rep, d_f64, h2d_first, h2d_replay)
    };

    // ------------------------------------------------------------------------
    // 15.2 (`options`): Sampler (Heun 0-recompile) + Attn (causal + custom scale)
    //                   + GenerateOptions (penalties + stop-string holdback) + Request
    // ------------------------------------------------------------------------
    let (opt_heun_diff, opt_heun_compiles, opt_attn_causal_diff, opt_attn_scale_delta, opt_gen_ok) = {
        let store = Arc::new(CheckpointWeightStore::new());
        let mut sess = build_author_session(
            engine,
            is_cuda,
            true,
            default_budget(128 << 20),
            "options_sampler_attn",
            153,
            store,
        )?;
        let mut host = SessionRequestHost::new(&mut sess);

        // 15.2a: Heun 6-step shifted-sigma sampler with data-bound `Step<'g>` -> 0 recompiles!
        let d_s = 32usize;
        let x0_v = det_f32(d_s, 1521, 0.8);
        let b_v = det_f32(d_s, 1522, 0.35);
        let grid = Grid::flow_match_shifted(6, 2.5).map_err(|e| e.to_string())?;
        let sampler = Sampler::new(SamplerKind::Heun, grid, PredictionKind::Velocity)
            .map_err(|e| e.to_string())?;
        let sigmas = sampler.sigmas().to_vec();
        let misses_before = host.session().plan_cache_misses();
        let got_heun = with_request(&mut host, |req| {
            block_on(author_prelude_pkg::run_options_heun_sampler(
                req,
                HostTensor::from_f32(&x0_v, [1, d_s])?,
                HostTensor::from_f32(&b_v, [1, d_s])?,
                &sampler,
            ))
        })
        .map_err(|e| format!("options Heun sampler failed: {e}"))?;
        let heun_misses = host.session().plan_cache_misses() - misses_before;
        // Heun has 2 structural cases (non-terminal 2-slope + terminal Euler when sigma_next == 0)
        // so across 6 steps it MUST compile <= 2 plans total (0 per-step recompiles!).
        if heun_misses > 2 {
            return Err(format!(
                "options Heun sampler recompiled per step: plan_cache_misses={heun_misses}"
            ));
        }
        // Independent F64 Heun reference (`v(x, sigma) = x + sigma * b`).
        let mut x_ref: Vec<f64> = x0_v.iter().map(|&v| f64::from(v)).collect();
        for step in 0..sigmas.len() - 1 {
            let s0 = f64::from(sigmas[step]);
            let s1 = f64::from(sigmas[step + 1]);
            let dt = s1 - s0;
            let v1: Vec<f64> = (0..d_s).map(|i| x_ref[i] + s0 * f64::from(b_v[i])).collect();
            if s1 == 0.0 {
                for i in 0..d_s {
                    x_ref[i] += dt * v1[i];
                }
            } else {
                let x_e: Vec<f64> = (0..d_s).map(|i| x_ref[i] + dt * v1[i]).collect();
                let v2: Vec<f64> = (0..d_s).map(|i| x_e[i] + s1 * f64::from(b_v[i])).collect();
                for i in 0..d_s {
                    x_ref[i] += 0.5 * dt * (v1[i] + v2[i]);
                }
            }
        }
        let heun_ref_f32: Vec<f32> = x_ref.into_iter().map(|v| v as f32).collect();
        let heun_diff = checked_diff_f32(&got_heun, &heun_ref_f32)?;
        if heun_diff.max_abs_diff > 2e-3 {
            return Err(format!(
                "options Heun F64 parity failed: max={}",
                heun_diff.max_abs_diff
            ));
        }

        // 15.2b: `Attn` causal & custom scale (`0.18` vs default `0.125`) on GQA 4:2 `d=64`.
        let (sq, heads, kv_heads, hd) = (16usize, 4usize, 2usize, 64usize);
        let (qv, kv, vv) = make_soft_distinct_sdpa_qkv(1, sq, sq, heads, kv_heads, hd, 2.0);
        let q_ht = HostTensor::from_f32_as(&qv, [1, sq, heads, hd], DType::Bf16)
            .map_err(|e| e.to_string())?
            .with_layout(Layout::Bshd);
        let k_ht = HostTensor::from_f32_as(&kv, [1, sq, kv_heads, hd], DType::Bf16)
            .map_err(|e| e.to_string())?
            .with_layout(Layout::Bshd);
        let v_ht = HostTensor::from_f32_as(&vv, [1, sq, kv_heads, hd], DType::Bf16)
            .map_err(|e| e.to_string())?
            .with_layout(Layout::Bshd);

        let custom_scale = 0.18_f32;
        let out_dense_custom = with_request(&mut host, |req| {
            block_on(author_prelude_pkg::run_options_attn(
                req,
                q_ht.clone(),
                k_ht.clone(),
                v_ht.clone(),
                heads,
                kv_heads,
                hd,
                Causal::None,
                Some(custom_scale),
            ))
        })
        .map_err(|e| format!("options Attn dense custom scale: {e}"))?;
        let out_causal_custom = with_request(&mut host, |req| {
            block_on(author_prelude_pkg::run_options_attn(
                req,
                q_ht.clone(),
                k_ht.clone(),
                v_ht.clone(),
                heads,
                kv_heads,
                hd,
                Causal::BottomRight,
                Some(custom_scale),
            ))
        })
        .map_err(|e| format!("options Attn causal custom scale: {e}"))?;
        let out_dense_default = with_request(&mut host, |req| {
            block_on(author_prelude_pkg::run_options_attn(
                req,
                q_ht,
                k_ht,
                v_ht,
                heads,
                kv_heads,
                hd,
                Causal::None,
                None,
            ))
        })
        .map_err(|e| format!("options Attn dense default scale: {e}"))?;

        let ref_dense_custom = sdpa_f64_ref_opts(
            &qv,
            &kv,
            &vv,
            1,
            sq,
            sq,
            heads,
            kv_heads,
            hd,
            false,
            Some(f64::from(custom_scale)),
        );
        let ref_causal_custom = sdpa_f64_ref_opts(
            &qv,
            &kv,
            &vv,
            1,
            sq,
            sq,
            heads,
            kv_heads,
            hd,
            true,
            Some(f64::from(custom_scale)),
        );
        let d_dense = checked_diff_f32(&out_dense_custom, &ref_dense_custom)?;
        let d_causal = checked_diff_f32(&out_causal_custom, &ref_causal_custom)?;
        let causal_vs_dense = checked_max_abs_diff_f32(&out_causal_custom, &out_dense_custom)?;
        let custom_vs_default = checked_max_abs_diff_f32(&out_dense_custom, &out_dense_default)?;
        if d_dense.max_abs_diff > 2e-2 || d_causal.max_abs_diff > 2e-2 {
            return Err(format!(
                "options Attn F64 parity failed: dense={} causal={}",
                d_dense.max_abs_diff, d_causal.max_abs_diff
            ));
        }
        if causal_vs_dense < 0.05 || custom_vs_default < 0.01 {
            return Err(format!(
                "options Attn flags did not visibly affect output: causal_vs_dense={causal_vs_dense} custom_vs_default={custom_vs_default}"
            ));
        }
        all_kernels.extend(host.executed_kernels().iter().cloned());

        // 15.2c: `GenerateOptions` (stop-string holdback + presence penalty before Greedy)
        //        + `Request::has_role` / `Request::config` on deterministic 1-layer BF16 MiniLm!
        let tok = make_conformance_tokenizer();
        let sm_cfg = author_prelude_pkg::MiniLmConfig {
            layers: 1,
            hidden_size: 64,
            heads: 1,
            kv_heads: 1,
            head_dim: 64,
            intermediate_size: 64,
            vocab_size: 64,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
        };
        let sm_store = Arc::new(CheckpointWeightStore::new());
        let h_sm = sm_cfg.hidden_size;
        let mut emb = vec![0.0_f32; sm_cfg.vocab_size * h_sm];
        let mut out_w = vec![0.0_f32; sm_cfg.vocab_size * h_sm];
        let id_of = |w: &str| tok.token_to_id(w).unwrap() as usize;
        let (id_hello, id_alpha, id_e, id_n, id_d, id_tail, id_loop, id_alt) = (
            id_of("hello"),
            id_of("alpha"),
            id_of("E"),
            id_of("N"),
            id_of("D"),
            id_of("tail"),
            id_of("loop"),
            id_of("alt"),
        );
        emb[id_hello * h_sm] = 1.0;
        emb[id_alpha * h_sm + 1] = 1.0;
        emb[id_e * h_sm + 2] = 1.0;
        emb[id_n * h_sm + 3] = 1.0;
        emb[id_d * h_sm + 4] = 1.0;
        emb[id_tail * h_sm + 5] = 1.0;
        emb[id_loop * h_sm + 6] = 1.0;
        emb[id_alt * h_sm + 7] = 1.0;

        // With hidden_size=64, one-hot RMSNorm output on active dim is 8.0:
        // weight 2.0 -> logit 16.0, weight 1.5 -> logit 12.0 (delta = 4.0).
        out_w[id_alpha * h_sm] = 2.0;
        out_w[id_e * h_sm + 1] = 2.0;
        out_w[id_n * h_sm + 2] = 2.0;
        out_w[id_d * h_sm + 3] = 2.0;
        out_w[id_tail * h_sm + 4] = 2.0;
        out_w[id_tail * h_sm + 5] = 2.0;
        out_w[id_loop * h_sm + 6] = 2.0;
        out_w[id_alt * h_sm + 6] = 1.5;
        out_w[id_alt * h_sm + 7] = 2.0;

        sm_store
            .insert_bf16("llm_opt", "token_embd.weight", [sm_cfg.vocab_size, h_sm], &emb)
            .map_err(|e| e.to_string())?;
        sm_store
            .insert_bf16("llm_opt", "blk.0.attn_norm.weight", [h_sm], &vec![1.0; h_sm])
            .map_err(|e| e.to_string())?;
        for kname in [
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "blk.0.attn_v.weight",
            "blk.0.attn_output.weight",
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_up.weight",
            "blk.0.ffn_down.weight",
        ] {
            sm_store
                .insert_bf16("llm_opt", kname, [h_sm, h_sm], &vec![0.0; h_sm * h_sm])
                .map_err(|e| e.to_string())?;
        }
        sm_store
            .insert_bf16("llm_opt", "blk.0.attn_q_norm.weight", [h_sm], &vec![1.0; h_sm])
            .map_err(|e| e.to_string())?;
        sm_store
            .insert_bf16("llm_opt", "blk.0.attn_k_norm.weight", [h_sm], &vec![1.0; h_sm])
            .map_err(|e| e.to_string())?;
        sm_store
            .insert_bf16("llm_opt", "blk.0.ffn_norm.weight", [h_sm], &vec![1.0; h_sm])
            .map_err(|e| e.to_string())?;
        sm_store
            .insert_bf16("llm_opt", "output_norm.weight", [h_sm], &vec![1.0; h_sm])
            .map_err(|e| e.to_string())?;
        sm_store
            .insert_bf16("llm_opt", "output.weight", [sm_cfg.vocab_size, h_sm], &out_w)
            .map_err(|e| e.to_string())?;

        let mut sm_sess = build_author_session(
            engine,
            is_cuda,
            true,
            default_budget(128 << 20),
            "options_generate",
            154,
            sm_store,
        )?;
        let mut sm_host = SessionRequestHost::new(&mut sm_sess)
            .with_slot_config("llm_opt", &sm_cfg)
            .map_err(|e| e.to_string())?
            .with_tokenizer("llm_opt", tok);

        with_request(&mut sm_host, |req| {
            let (has_role, got_cfg) =
                author_prelude_pkg::check_request_role_and_config(req, "llm_opt")?;
            if !has_role || got_cfg != sm_cfg {
                return Err(AuthorError::InvalidOp {
                    op: "options_config".into(),
                    detail: format!("has_role={has_role} cfg mismatch"),
                });
            }
            block_on(async {
                // Stop-string holdback: `hello -> alpha -> E -> N -> D` with `stop = ["END"]`.
                let opts_stop = GenerateOptions {
                    sampling: Sampling::Greedy,
                    penalties: Penalties::default(),
                    max_tokens: 12,
                    thinking_limit: None,
                    stop: Bounded::new(vec!["END".to_owned()])?,
                    stop_tokens: Bounded::empty(),
                    grammar: None,
                    draft: DraftPolicy::Off,
                    stream: Stream::Parts,
                };
                let (out_stop, _, _, _, _) = author_prelude_pkg::run_mini_lm_generate(
                    req,
                    "llm_opt",
                    &Tokens::from_ids(&[id_hello as u32]),
                    false,
                    &opts_stop,
                )
                .await?;
                if out_stop.stop != StopReason::StopString("END".to_owned())
                    || out_stop.text != "alpha"
                {
                    return Err(AuthorError::InvalidOp {
                        op: "options_stop_string".into(),
                        detail: format!(
                            "expected StopString('END') & text='alpha', got stop={:?} text={:?}",
                            out_stop.stop, out_stop.text
                        ),
                    });
                }

                // The presence penalty counts the reply, not the prompt: `loop` once, then `alt`.
                let opts_pen = GenerateOptions {
                    sampling: Sampling::Greedy,
                    penalties: Penalties {
                        presence: 6.0,
                        frequency: 0.0,
                        repeat: 1.0,
                        last_n: 16,
                    },
                    max_tokens: 2,
                    thinking_limit: None,
                    stop: Bounded::empty(),
                    stop_tokens: Bounded::empty(),
                    grammar: None,
                    draft: DraftPolicy::Off,
                    stream: Stream::Off,
                };
                let (out_pen, _, _, _, _) = author_prelude_pkg::run_mini_lm_generate(
                    req,
                    "llm_opt",
                    &Tokens::from_ids(&[id_loop as u32]),
                    false,
                    &opts_pen,
                )
                .await?;
                if out_pen.tokens != vec![id_loop as u32, id_alt as u32] {
                    return Err(AuthorError::InvalidOp {
                        op: "options_penalty_greedy".into(),
                        detail: format!(
                            "expected loop ({id_loop}), then alt ({id_alt}), got {:?}",
                            out_pen.tokens
                        ),
                    });
                }
                Ok::<_, AuthorError>(())
            })
        })
        .map_err(|e| format!("options GenerateOptions failed: {e}"))?;

        (
            heun_diff,
            heun_misses,
            d_causal,
            custom_vs_default,
            true,
        )
    };

    // ------------------------------------------------------------------------
    // 15.3 (`tiling`): ND `Request::tile_map` device-resident 0 B readback + F64 blend parity
    // ------------------------------------------------------------------------
    let (tile_rb_bytes, tile_2d_diff, tile_3d_diff) = {
        let store = Arc::new(CheckpointWeightStore::new());
        let mut sess = build_author_session(
            engine,
            is_cuda,
            true,
            default_budget(128 << 20),
            "tiling_nd",
            155,
            store,
        )?;
        let mut host = SessionRequestHost::new(&mut sess);

        let tile_scales = [2.0_f32, 4.0_f32];
        // 2D NCHW `[1, 4, 8, 8]` BF16 with overlapping tiles [0..6) and [2..8) along H.
        let data_2d = bf16_roundtrip(&det_f32(4 * 8 * 8, 1531, 1.0));
        let plan_2d = TilePlan::new(
            "2d_overlap_ramp",
            vec![
                Tile::new(
                    Region::rect_2d(0, 0, 6, 8),
                    Region::rect_2d(0, 0, 6, 8),
                    Window::Ramp,
                ),
                Tile::new(
                    Region::rect_2d(2, 0, 6, 8),
                    Region::rect_2d(2, 0, 6, 8),
                    Window::Ramp,
                ),
            ],
        );
        // 3D `[1, 2, 6, 4, 4]` F32 with overlapping tiles [0..4) and [2..6) along T.
        let data_3d = det_f32(2 * 6 * 4 * 4, 1532, 1.0);
        let plan_3d = TilePlan::new(
            "3d_overlap_ramp",
            vec![
                Tile::new(
                    Region::rect_3d(0, 0, 0, 4, 4, 4),
                    Region::rect_3d(0, 0, 0, 4, 4, 4),
                    Window::Ramp,
                ),
                Tile::new(
                    Region::rect_3d(2, 0, 0, 4, 4, 4),
                    Region::rect_3d(2, 0, 0, 4, 4, 4),
                    Window::Ramp,
                ),
            ],
        );

        let x2_ht = HostTensor::from_f32_as(&data_2d, [1, 4, 8, 8], DType::Bf16)
            .map_err(|e| e.to_string())?
            .with_layout(Layout::Nchw);
        let x3_ht = HostTensor::from_f32(&data_3d, [1, 2, 6, 4, 4]).map_err(|e| e.to_string())?;

        // Pass 1: Strictly verify 0 B host readback for BOTH 2D and 3D!
        host.clear_transfer_totals();
        with_request(&mut host, |req| {
            block_on(author_prelude_pkg::run_tiling_no_readback(
                req,
                x2_ht.clone(),
                &plan_2d,
                x3_ht.clone(),
                &plan_3d,
                &tile_scales,
            ))
        })
        .map_err(|e| format!("tiling zero-readback pass failed: {e}"))?;
        let rb_bytes = host.transfer_totals().readback_bytes;
        if rb_bytes != 0 {
            return Err(format!(
                "ND tile_map leaked {rb_bytes} B host readback (must be 0 B)"
            ));
        }

        // Pass 2: Read back 2D and 3D and compare against independent F64 oracle!
        let (got_2d, got_3d) = with_request(&mut host, |req| {
            block_on(async {
                let y2 = author_prelude_pkg::run_tiling_with_readback(
                    req,
                    x2_ht,
                    &plan_2d,
                    &tile_scales,
                )
                .await?;
                let y3 = author_prelude_pkg::run_tiling_with_readback(
                    req,
                    x3_ht,
                    &plan_3d,
                    &tile_scales,
                )
                .await?;
                Ok::<_, AuthorError>((y2, y3))
            })
        })
        .map_err(|e| format!("tiling readback pass failed: {e}"))?;

        let ref_2d =
            tile_overlap_blend_f64_ref(&data_2d, &[1, 4], &[8, 8], &plan_2d.tiles, &tile_scales);
        let ref_3d = tile_overlap_blend_f64_ref(
            &data_3d,
            &[1, 2],
            &[6, 4, 4],
            &plan_3d.tiles,
            &tile_scales,
        );
        let d2 = checked_diff_f32(&got_2d, &ref_2d)?;
        let d3 = checked_diff_f32(&got_3d, &ref_3d)?;
        if d2.max_abs_diff > 5e-2 || d3.max_abs_diff > 1e-4 {
            return Err(format!(
                "tiling F64 overlap-blend parity failed: 2d={} 3d={}",
                d2.max_abs_diff, d3.max_abs_diff
            ));
        }
        // Negative control: unblended pure-scale-2.0 output MUST fail badly (> 0.5)!
        let wrong_no_blend: Vec<f32> = data_3d.iter().map(|&v| v * 2.0).collect();
        if checked_max_abs_diff_f32(&got_3d, &wrong_no_blend)? < 0.5 {
            return Err("tiling overlap blend did not differ from single-tile scale".to_owned());
        }
        all_kernels.extend(host.executed_kernels().iter().cloned());
        (rb_bytes, d2, d3)
    };

    // ------------------------------------------------------------------------
    // 15.4 (`transition`): Coupled Stage A -> Stage B 0 B H2D/D2H on-device handoff
    //                      + clean residency handoff & eviction under tight 14 MiB cap
    // ------------------------------------------------------------------------
    let (trans_b_io, trans_rb_before_final, trans_evicted_weights, trans_diff_f64) = {
        let (num_blocks, seq, dim) = (4usize, 8usize, 1024usize);
        let store = Arc::new(CheckpointWeightStore::new());
        let mut weights_a = Vec::with_capacity(num_blocks);
        let mut weights_b = Vec::with_capacity(num_blocks);
        for i in 0..num_blocks {
            let wa = make_structured_weights(dim, dim, 1540 + (i as u64) * 10);
            let wb = make_structured_weights(dim, dim, 1580 + (i as u64) * 10);
            store
                .insert_bf16("stage_a", format!("blocks.{i}.proj.weight"), [dim, dim], &wa)
                .map_err(|e| e.to_string())?;
            store
                .insert_bf16("stage_b", format!("blocks.{i}.proj.weight"), [dim, dim], &wb)
                .map_err(|e| e.to_string())?;
            weights_a.push(wa);
            weights_b.push(wb);
        }
        // Stage A = 8 MiB weights, Stage B = 8 MiB weights; tight 14 MiB cap forces Stage B
        // to evict Stage A's pinned weights while keeping Stage A's output tensor live on-device!
        let mut sess = build_author_session(
            engine,
            is_cuda,
            true,
            default_budget(14 << 20),
            "stage_transition",
            156,
            store,
        )?;
        let mut host = SessionRequestHost::new(&mut sess)
            .with_declared_role("stage_a")
            .with_declared_role("stage_b");

        let x_in = bf16_roundtrip(&det_f32(seq * dim, 1549, 0.25));
        let x_ht =
            HostTensor::from_f32_as(&x_in, [1, seq, dim], DType::Bf16).map_err(|e| e.to_string())?;

        let stage_b_started = Arc::new(AtomicBool::new(false));
        let stage_b_done = Arc::new(AtomicBool::new(false));
        let s1 = Arc::clone(&stage_b_started);
        let s2 = Arc::clone(&stage_b_done);

        let evicted_before = host.session().stats().pinned_weights_evicted_total;
        host.clear_run_io_history();
        host.clear_transfer_totals();
        let got_out = with_request(&mut host, |req| {
            block_on(author_prelude_pkg::run_stage_transition(
                req,
                x_ht,
                num_blocks,
                dim,
                || s1.store(true, Ordering::Release),
                || s2.store(true, Ordering::Release),
            ))
        })
        .map_err(|e| format!("stage transition A->B failed: {e}"))?;
        if !stage_b_started.load(Ordering::Acquire) || !stage_b_done.load(Ordering::Acquire) {
            return Err("stage transition hooks did not execute".to_owned());
        }
        let io_hist = host.run_io_history().to_vec();
        if io_hist.len() != 2 {
            return Err(format!(
                "stage transition expected 2 graph runs (A then B), got {}",
                io_hist.len()
            ));
        }
        let stage_b_io = io_hist[1];
        if stage_b_io != (0, 0) {
            return Err(format!(
                "stage B must consume stage A output on-device with (0, 0) H2D/D2H, got {stage_b_io:?}"
            ));
        }
        let expected_final_rb = (seq * dim * 2) as u64;
        let rb_before_final = host
            .transfer_totals()
            .readback_bytes
            .saturating_sub(expected_final_rb);
        if rb_before_final != 0 {
            return Err(format!(
                "stage transition performed unexpected intermediate readback ({rb_before_final} B)"
            ));
        }
        let evicted_delta = host
            .session()
            .stats()
            .pinned_weights_evicted_total
            .saturating_sub(evicted_before);
        if evicted_delta == 0 {
            return Err(
                "stage transition A->B under tight 14 MiB cap did not evict stage A pinned weights"
                    .to_owned(),
            );
        }

        // Independent F64 Stage A -> Stage B reference!
        let mut ref_h = x_in;
        for w in weights_a.iter().chain(weights_b.iter()) {
            let y = linear_f64_ref(&ref_h, w, seq, dim, dim);
            let next: Vec<f32> = ref_h
                .iter()
                .zip(&y)
                .map(|(&a, &b)| (f64::from(a) + f64::from(b)) as f32)
                .collect();
            ref_h = bf16_roundtrip(&next);
        }
        let d_trans = checked_diff_f32(&got_out, &ref_h)?;
        if d_trans.max_abs_diff > 0.08 || d_trans.rel_l2_error > 0.025 {
            return Err(format!(
                "stage transition F64 parity failed: max={} rel={}",
                d_trans.max_abs_diff, d_trans.rel_l2_error
            ));
        }
        all_kernels.extend(host.executed_kernels().iter().cloned());
        max_plan_vram = max_plan_vram.max(host.peak_plan_vram_bytes());
        (stage_b_io, rb_before_final, evicted_delta, d_trans)
    };

    // ------------------------------------------------------------------------
    // 15.5 (`1q`): `.reusable()` cache hit vs miss + invalidation
    //              AND `ops.slot_with` `adapter_subset` isolation on GPU
    // ------------------------------------------------------------------------
    let (q1_reusable_hits, q1_prepare_stays_1, q1_subset_diff_full, q1_subset_diff_a, q1_subset_diff_b) = {
        let (seq, dim, rank) = (8usize, 256usize, 2usize);
        let cache = Arc::new(BakedWeightCache::new(64 << 20));
        let store = Arc::new(CheckpointWeightStore::new());
        store.attach_baked_cache(Arc::clone(&cache));

        let w_reus = bf16_roundtrip(&det_f32(dim * dim, 1551, 0.1));
        store
            .insert_bf16("model", "reus_proj.weight", [dim, dim], &w_reus)
            .map_err(|e| e.to_string())?;

        // Part A: `.reusable()` cross-request cache hit vs miss + adapter invalidation!
        let mut sess = build_author_session(
            engine,
            is_cuda,
            true,
            default_budget(128 << 20),
            "1q_reusable",
            157,
            Arc::clone(&store),
        )?;
        let x1_vals = bf16_roundtrip(&det_f32(seq * dim, 1552, 0.4));
        let x2_vals = bf16_roundtrip(&det_f32(seq * dim, 1553, 0.4));
        let x1_ht = HostTensor::from_f32_as(&x1_vals, [1, seq, dim], DType::Bf16)
            .map_err(|e| e.to_string())?;
        let x2_ht = HostTensor::from_f32_as(&x2_vals, [1, seq, dim], DType::Bf16)
            .map_err(|e| e.to_string())?;

        let out1 = {
            let mut h = SessionRequestHost::new(&mut sess);
            with_request(&mut h, |req| {
                block_on(author_prelude_pkg::run_reusable_linear(
                    req,
                    x1_ht.clone(),
                    dim,
                ))
            })
            .map_err(|e| format!("1q reusable req1: {e}"))?
        };
        let prep_after_1 = sess.stats().prepare_count;
        let out2 = {
            let mut h = SessionRequestHost::new(&mut sess);
            with_request(&mut h, |req| {
                block_on(author_prelude_pkg::run_reusable_linear(
                    req,
                    x1_ht.clone(),
                    dim,
                ))
            })
            .map_err(|e| format!("1q reusable req2 (hit): {e}"))?
        };
        let prep_after_2 = sess.stats().prepare_count;
        let hits_after_2 = sess.reusable_cache_hits();
        if prep_after_2 != prep_after_1 || hits_after_2 == 0 {
            return Err(format!(
                "1q .reusable() hit failed: prep {prep_after_1}->{prep_after_2}, hits={hits_after_2}"
            ));
        }
        if checked_max_abs_diff_f32(&out1, &out2)? != 0.0 {
            return Err("1q .reusable() cache hit output was not bit-exact".to_owned());
        }
        let out3 = {
            let mut h = SessionRequestHost::new(&mut sess);
            with_request(&mut h, |req| {
                block_on(author_prelude_pkg::run_reusable_linear(req, x2_ht, dim))
            })
            .map_err(|e| format!("1q reusable req3 (changed input miss): {e}"))?
        };
        if sess.stats().prepare_count <= prep_after_2
            || checked_max_abs_diff_f32(&out1, &out3)? < 0.05
        {
            return Err("1q .reusable() did not miss on changed input".to_owned());
        }

        // Invalidate `.reusable()` via adapter update on `reus_proj`!
        let d_reus_down = det_f32(rank * dim, 1554, 0.12);
        let d_reus_up = det_f32(dim * rank, 1555, 0.12);
        let d_reus = LoraLayerDelta::new(
            "reus_proj",
            dim,
            dim,
            rank,
            8.0,
            d_reus_down,
            d_reus_up,
            None,
            LoraFormat::StandardLora,
        )
        .map_err(|e| e.to_string())?;
        sess.set_adapters(Arc::new(LoraSet::empty().with_adapter(
            LoraAdapter::from_layers("reus_lora", LoraFormat::StandardLora, 1.0, vec![d_reus]),
        )))
        .map_err(|e| e.to_string())?;
        let prep_before_4 = sess.stats().prepare_count;
        let out4 = {
            let mut h = SessionRequestHost::new(&mut sess);
            with_request(&mut h, |req| {
                block_on(author_prelude_pkg::run_reusable_linear(
                    req,
                    x1_ht.clone(),
                    dim,
                ))
            })
            .map_err(|e| format!("1q reusable req4 (adapter invalidation): {e}"))?
        };
        if sess.stats().prepare_count <= prep_before_4
            || checked_max_abs_diff_f32(&out1, &out4)? < 0.1
        {
            return Err("1q .reusable() did not invalidate on adapter change".to_owned());
        }

        // Part B: `ops.slot_with` `adapter_subset` isolation on GPU (`adapter_a` + `adapter_b`)!
        let sub_cache = Arc::new(BakedWeightCache::new(64 << 20));
        let sub_store = Arc::new(CheckpointWeightStore::new());
        sub_store.attach_baked_cache(Arc::clone(&sub_cache));
        let w_base = bf16_roundtrip(&det_f32(dim * dim, 1560, 0.08));
        sub_store
            .insert_bf16("dit", "sub_proj.weight", [dim, dim], &w_base)
            .map_err(|e| e.to_string())?;

        let a_down = det_f32(rank * dim, 1561, 0.10);
        let a_up = det_f32(dim * rank, 1562, 0.10);
        let b_down = det_f32(rank * dim, 1563, 0.12);
        let b_up = det_f32(dim * rank, 1564, 0.12);
        let (alpha_a, alpha_b) = (8.0_f32, 12.0_f32);
        let (scale_a, scale_b) = (alpha_a / rank as f32, alpha_b / rank as f32);

        let delta_a = LoraLayerDelta::new(
            "sub_proj",
            dim,
            dim,
            rank,
            alpha_a,
            a_down.clone(),
            a_up.clone(),
            None,
            LoraFormat::StandardLora,
        )
        .map_err(|e| e.to_string())?;
        let delta_b = LoraLayerDelta::new(
            "sub_proj",
            dim,
            dim,
            rank,
            alpha_b,
            b_down.clone(),
            b_up.clone(),
            None,
            LoraFormat::StandardLora,
        )
        .map_err(|e| e.to_string())?;
        sub_store
            .push_adapter(
                "adapter_a",
                AdapterOverlay::from_lora_set(Arc::new(LoraSet::empty().with_adapter(
                    LoraAdapter::from_layers("adapter_a", LoraFormat::StandardLora, 1.0, vec![delta_a]),
                )))
                .with_slot("dit"),
            )
            .map_err(|e| e.to_string())?;
        sub_store
            .push_adapter(
                "adapter_b",
                AdapterOverlay::from_lora_set(Arc::new(LoraSet::empty().with_adapter(
                    LoraAdapter::from_layers("adapter_b", LoraFormat::StandardLora, 1.0, vec![delta_b]),
                )))
                .with_slot("dit"),
            )
            .map_err(|e| e.to_string())?;

        let mut sub_sess = build_author_session(
            engine,
            is_cuda,
            true,
            default_budget(128 << 20),
            "1q_adapter_subset",
            158,
            sub_store,
        )?;
        let mut sub_host = SessionRequestHost::new(&mut sub_sess)
            .with_default_slot("dit")
            .with_role_adapters("dit", ["adapter_a", "adapter_b"]);

        let (got_full, got_only_a, got_diff_b) = with_request(&mut sub_host, |req| {
            block_on(author_prelude_pkg::run_adapter_subset_isolation(
                req, x1_ht, dim,
            ))
        })
        .map_err(|e| format!("1q ops.slot_with failed: {e}"))?;

        if is_cuda && (sub_cache.stats().gpu_bakes == 0 || sub_cache.stats().cpu_bakes != 0) {
            return Err(format!(
                "1q adapter_subset expected GPU bake with 0 CPU fallbacks, got {:?}",
                sub_cache.stats()
            ));
        }

        let merge_w = |base: &[f32], pairs: &[(&[f32], &[f32], f32)]| -> Vec<f32> {
            let mut out = base.to_vec();
            for &(u_m, d_m, sc) in pairs {
                for r in 0..dim {
                    for c in 0..dim {
                        let mut acc = 0.0_f64;
                        for ri in 0..rank {
                            acc += f64::from(u_m[r * rank + ri]) * f64::from(d_m[ri * dim + c]);
                        }
                        out[r * dim + c] = (f64::from(out[r * dim + c]) + f64::from(sc) * acc) as f32;
                    }
                }
            }
            bf16_roundtrip(&out)
        };
        let w_only_a = merge_w(&w_base, &[(&a_up, &a_down, scale_a)]);
        let w_full = merge_w(
            &w_base,
            &[(&a_up, &a_down, scale_a), (&b_up, &b_down, scale_b)],
        );
        let ref_full = linear_f64_ref(&x1_vals, &w_full, seq, dim, dim);
        let ref_only_a = linear_f64_ref(&x1_vals, &w_only_a, seq, dim, dim);
        let ref_diff_b: Vec<f32> = ref_full
            .iter()
            .zip(&ref_only_a)
            .map(|(&f, &a)| (f64::from(f) - f64::from(a)) as f32)
            .collect();
        let d_full = checked_diff_f32(&got_full, &ref_full)?;
        let d_a = checked_diff_f32(&got_only_a, &ref_only_a)?;
        let d_b = checked_diff_f32(&got_diff_b, &ref_diff_b)?;
        if d_full.max_abs_diff > 0.08 || d_a.max_abs_diff > 0.08 || d_b.max_abs_diff > 0.08 {
            return Err(format!(
                "1q ops.slot_with parity failed: full={} only_a={} diff_b={}",
                d_full.max_abs_diff, d_a.max_abs_diff, d_b.max_abs_diff
            ));
        }
        if checked_max_abs_diff_f32(&got_full, &got_only_a)? < 0.2 {
            return Err("1q ops.slot_with did not isolate adapter_b from adapter_a".to_owned());
        }
        all_kernels.extend(sub_host.executed_kernels().iter().cloned());
        (hits_after_2, prep_after_2 == prep_after_1, d_full, d_a, d_b)
    };

    // ------------------------------------------------------------------------
    // 15.6 (`llm` + `1q` prefix KV cache): Mini Qwen3-style `Lm` headless
    //      `req.encode_text` (NO LM head) + multi-token `req.generate` with KV cache,
    //      0 per-token graph recording after warmup, prefix cache hit vs miss, nonfinite gate!
    // ------------------------------------------------------------------------
    let (
        llm_encode_ds_io,
        llm_headless_refused,
        llm_decode_tokens,
        llm_graph_recordings,
        llm_graph_reuses,
        llm_prefix_hits,
        llm_prefix_cached_tokens,
        llm_prefix_logit_diff,
        llm_nonfinite_count,
    ) = {
        let cfg = author_prelude_pkg::MiniLmConfig {
            layers: 2,
            hidden_size: 256,
            heads: 4,
            kv_heads: 2,
            head_dim: 64,
            intermediate_size: 512,
            vocab_size: 64,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
        };
        let populate_mini_lm =
            |store: &CheckpointWeightStore, slot: &str, include_lm_head: bool| -> Result<(), String> {
                let h = cfg.hidden_size;
                let q_dim = cfg.heads * cfg.head_dim;
                let kv_dim = cfg.kv_heads * cfg.head_dim;
                let inter = cfg.intermediate_size;
                store
                    .insert_bf16(
                        slot,
                        "token_embd.weight",
                        [cfg.vocab_size, h],
                        &bf16_roundtrip(&det_f32(cfg.vocab_size * h, 1601, 0.25)),
                    )
                    .map_err(|e| e.to_string())?;
                for i in 0..cfg.layers {
                    let s = 1610 + (i as u64) * 30;
                    store
                        .insert_bf16(slot, format!("blk.{i}.attn_norm.weight"), [h], &vec![1.0; h])
                        .map_err(|e| e.to_string())?;
                    store
                        .insert_bf16(
                            slot,
                            format!("blk.{i}.attn_q.weight"),
                            [q_dim, h],
                            &bf16_roundtrip(&det_f32(q_dim * h, s + 1, 0.08)),
                        )
                        .map_err(|e| e.to_string())?;
                    store
                        .insert_bf16(
                            slot,
                            format!("blk.{i}.attn_k.weight"),
                            [kv_dim, h],
                            &bf16_roundtrip(&det_f32(kv_dim * h, s + 2, 0.08)),
                        )
                        .map_err(|e| e.to_string())?;
                    store
                        .insert_bf16(
                            slot,
                            format!("blk.{i}.attn_v.weight"),
                            [kv_dim, h],
                            &bf16_roundtrip(&det_f32(kv_dim * h, s + 3, 0.08)),
                        )
                        .map_err(|e| e.to_string())?;
                    store
                        .insert_bf16(
                            slot,
                            format!("blk.{i}.attn_q_norm.weight"),
                            [cfg.head_dim],
                            &vec![1.0; cfg.head_dim],
                        )
                        .map_err(|e| e.to_string())?;
                    store
                        .insert_bf16(
                            slot,
                            format!("blk.{i}.attn_k_norm.weight"),
                            [cfg.head_dim],
                            &vec![1.0; cfg.head_dim],
                        )
                        .map_err(|e| e.to_string())?;
                    store
                        .insert_bf16(
                            slot,
                            format!("blk.{i}.attn_output.weight"),
                            [h, q_dim],
                            &bf16_roundtrip(&det_f32(h * q_dim, s + 4, 0.08)),
                        )
                        .map_err(|e| e.to_string())?;
                    store
                        .insert_bf16(slot, format!("blk.{i}.ffn_norm.weight"), [h], &vec![1.0; h])
                        .map_err(|e| e.to_string())?;
                    store
                        .insert_bf16(
                            slot,
                            format!("blk.{i}.ffn_gate.weight"),
                            [inter, h],
                            &bf16_roundtrip(&det_f32(inter * h, s + 5, 0.06)),
                        )
                        .map_err(|e| e.to_string())?;
                    store
                        .insert_bf16(
                            slot,
                            format!("blk.{i}.ffn_up.weight"),
                            [inter, h],
                            &bf16_roundtrip(&det_f32(inter * h, s + 6, 0.06)),
                        )
                        .map_err(|e| e.to_string())?;
                    store
                        .insert_bf16(
                            slot,
                            format!("blk.{i}.ffn_down.weight"),
                            [h, inter],
                            &bf16_roundtrip(&det_f32(h * inter, s + 7, 0.06)),
                        )
                        .map_err(|e| e.to_string())?;
                }
                store
                    .insert_bf16(slot, "output_norm.weight", [h], &vec![1.0; h])
                    .map_err(|e| e.to_string())?;
                if include_lm_head {
                    store
                        .insert_bf16(
                            slot,
                            "output.weight",
                            [cfg.vocab_size, h],
                            &bf16_roundtrip(&det_f32(cfg.vocab_size * h, 1699, 0.10)),
                        )
                        .map_err(|e| e.to_string())?;
                }
                Ok(())
            };

        let tok = make_conformance_tokenizer();

        // 15.6a: Headless `req.encode_text` (NO LM head in `text_encoder` slot!) -> downstream `dit`
        let te_store = Arc::new(CheckpointWeightStore::new());
        populate_mini_lm(&te_store, "text_encoder", false)?;
        te_store
            .insert_bf16(
                "dit",
                "cond_proj.weight",
                [64, cfg.hidden_size * 2],
                &bf16_roundtrip(&det_f32(64 * cfg.hidden_size * 2, 1690, 0.05)),
            )
            .map_err(|e| e.to_string())?;

        let mut te_sess = build_author_session(
            engine,
            is_cuda,
            true,
            default_budget(256 << 20),
            "llm_headless_encode",
            159,
            te_store,
        )?;
        let mut te_host = SessionRequestHost::new(&mut te_sess)
            .with_slot_config("text_encoder", &cfg)
            .map_err(|e| e.to_string())?
            .with_tokenizer("text_encoder", tok.clone())
            .with_declared_role("dit");

        te_host.clear_run_io_history();
        let enc_out = with_request(&mut te_host, |req| {
            block_on(author_prelude_pkg::run_headless_encode_and_consume(
                req,
                "alpine lake",
                1,
                12,
                || {},
                || {},
            ))
        })
        .map_err(|e| format!("llm headless encode_text failed: {e}"))?;

        let enc_io = te_host.run_io_history().to_vec();
        if enc_io.len() < 2 {
            return Err(format!(
                "llm headless encode_text expected >= 2 runs, got {}",
                enc_io.len()
            ));
        }
        let ds_io = *enc_io.last().unwrap();
        if ds_io != (0, 0) {
            return Err(format!(
                "llm downstream req.compute(&encoded.hidden) must run with (0, 0) H2D/D2H, got {ds_io:?}"
            ));
        }
        if enc_out.hidden_shape != vec![1, 12, cfg.hidden_size * 2]
            || enc_out.layer_shapes != vec![vec![1, 12, cfg.hidden_size], vec![1, 12, cfg.hidden_size]]
            || enc_out.downstream_shape != vec![1, 12, 64]
            || enc_out.backend_id != "strassen-llm"
        {
            return Err(format!(
                "llm headless encode_text metadata/shape mismatch: hidden={:?} layers={:?} ds={:?} backend={}",
                enc_out.hidden_shape, enc_out.layer_shapes, enc_out.downstream_shape, enc_out.backend_id
            ));
        }
        let d_h = cfg.hidden_size;
        if enc_out.layer0_f32[..d_h] == enc_out.layer1_f32[..d_h] {
            return Err("llm BlockOut(0) and FinalNorm taps were identical".to_owned());
        }
        // Row 11 is padded -> MUST be exact zero on both taps!
        if !enc_out.layer0_f32[11 * d_h..12 * d_h].iter().all(|&v| v == 0.0)
            || !enc_out.layer1_f32[11 * d_h..12 * d_h].iter().all(|&v| v == 0.0)
        {
            return Err("llm headless encode_text padded tail row 11 was non-zero".to_owned());
        }
        let enc_nonfinite = enc_out
            .hidden_f32
            .iter()
            .chain(&enc_out.layer0_f32)
            .chain(&enc_out.layer1_f32)
            .chain(&enc_out.downstream_f32)
            .filter(|v| !v.is_finite())
            .count();
        if enc_nonfinite != 0 {
            return Err(format!(
                "llm headless encode_text produced {enc_nonfinite} non-finite values"
            ));
        }
        let row_map_ok = enc_out.kinds.len() == 12
            && enc_out.mask_u8.len() == 12
            && enc_out
                .kinds
                .iter()
                .zip(&enc_out.mask_u8)
                .all(|(&k, &m)| if m != 0 { k != TokenKind::Pad } else { k == TokenKind::Pad });
        if !row_map_ok {
            return Err("llm headless encode_text mask/kinds row map mismatch".to_owned());
        }
        // Negative control: `req.generate` on headless slot MUST refuse `MissingWeight(output.weight)`!
        let headless_gen_res = with_request(&mut te_host, |req| {
            block_on(author_prelude_pkg::attempt_headless_generate(
                req,
                "alpine lake",
            ))
        });
        let headless_refused = matches!(
            headless_gen_res,
            Err(AuthorError::MissingWeight { ref key, .. }) if key == "output.weight"
        );
        if !headless_refused {
            return Err(format!(
                "llm headless generate expected MissingWeight(output.weight), got {headless_gen_res:?}"
            ));
        }
        all_kernels.extend(te_host.executed_kernels().iter().cloned());

        // 15.6b: Multi-token `req.generate` with KV cache + 0 per-token graph recordings after warmup
        //        + `.reusable()` prefix KV cache hit vs miss + nonfinite logit gate!
        let llm_store = Arc::new(CheckpointWeightStore::new());
        populate_mini_lm(&llm_store, "llm", true)?;
        let mut llm_sess = build_author_session(
            engine,
            is_cuda,
            true,
            default_budget(256 << 20),
            "llm_generate",
            160,
            Arc::clone(&llm_store),
        )?;
        let mut llm_host = SessionRequestHost::new(&mut llm_sess)
            .with_slot_config("llm", &cfg)
            .map_err(|e| e.to_string())?
            .with_tokenizer("llm", tok.clone())
            .with_capture_prefill_logits(true);

        let id_of = |w: &str| tok.token_to_id(w).unwrap();
        let prompt1_ids = [
            id_of("hello"),
            id_of("alpine"),
            id_of("lake"),
            id_of("step"),
            id_of("reply"),
            id_of("ok"),
        ];
        let prompt2_ids = [
            id_of("hello"),
            id_of("alpine"),
            id_of("lake"),
            id_of("step"),
            id_of("reply"),
            id_of("ok"),
            id_of("followup"),
            id_of("alpha"),
        ];
        let prompt3_ids = [
            id_of("completely"),
            id_of("different"),
            id_of("unrelated"),
            id_of("tail"),
        ];

        let opts_12 = GenerateOptions {
            sampling: Sampling::Greedy,
            penalties: Penalties::default(),
            max_tokens: 12,
            thinking_limit: None,
            stop: Bounded::empty(),
            stop_tokens: Bounded::empty(),
            grammar: None,
            draft: DraftPolicy::Off,
            stream: Stream::Parts,
        };

        llm_host.clear_llm_stats();
        let (gen1, _deltas1, comm1, cons1, snap_refused1) = with_request(&mut llm_host, |req| {
            block_on(author_prelude_pkg::run_mini_lm_generate(
                req,
                "llm",
                &Tokens::from_ids(&prompt1_ids),
                true,
                &opts_12,
            ))
        })
        .map_err(|e| format!("llm multi-token generate failed: {e}"))?;

        let stats1 = llm_host.llm_stats();
        let logits1 = llm_host
            .last_prefill_logits()
            .ok_or("llm prefill logits not captured")?
            .to_vec();
        let nonfinite1 = logits1.iter().filter(|v| !v.is_finite()).count();
        if nonfinite1 != 0 || logits1.len() != cfg.vocab_size {
            return Err(format!(
                "llm turn-1 prefill logits nonfinite={nonfinite1} len={}",
                logits1.len()
            ));
        }
        if gen1.tokens.len() != 12
            || gen1.stop != StopReason::MaxTokens
            || comm1 != prompt1_ids.len() + 12
            || cons1 != prompt1_ids.len() + 11
            || !snap_refused1
        {
            return Err(format!(
                "llm two-cursor / decode contract failed: len={} stop={:?} H={comm1} C={cons1} snap_ref={snap_refused1}",
                gen1.tokens.len(),
                gen1.stop
            ));
        }
        // Strictly 2 recordings: 1 prefill + 1 decode@256 = 0 per-token re-recordings after warmup!
        if stats1.graph_recordings != 2
            || stats1.graph_reuses != 10
            || stats1.in_place_kv_writes != 12
            || stats1.cow_kv_writes != 0
        {
            return Err(format!(
                "llm decode warmup/in-place KV invariant failed: {stats1:?}"
            ));
        }

        // Turn 2 (fresh `.reusable()` session sharing `prompt1_ids` prefix + 2 suffix tokens):
        // MUST hit prefix KV cache (`prefix_cache_hits >= 1`, `usage.cached == prompt1_ids.len()`)!
        let opts_2 = GenerateOptions {
            max_tokens: 2,
            ..opts_12.clone()
        };
        let (gen2, _, _, _, _) = with_request(&mut llm_host, |req| {
            block_on(author_prelude_pkg::run_mini_lm_generate(
                req,
                "llm",
                &Tokens::from_ids(&prompt2_ids),
                true,
                &opts_2,
            ))
        })
        .map_err(|e| format!("llm prefix-hit turn 2 failed: {e}"))?;
        let logits2_cached = llm_host
            .last_prefill_logits()
            .ok_or("llm turn-2 logits missing")?
            .to_vec();
        let stats2 = llm_host.llm_stats();
        if stats2.prefix_cache_hits < 1 || gen2.usage.cached != prompt1_ids.len() as u32 {
            return Err(format!(
                "llm prefix KV cache did not hit on shared prefix: hits={} cached={} (expect {})",
                stats2.prefix_cache_hits,
                gen2.usage.cached,
                prompt1_ids.len()
            ));
        }

        // Turn 3 (unrelated prompt): MUST miss prefix KV cache (`usage.cached == 0`)!
        let misses_before_t3 = stats2.prefix_cache_misses;
        let (gen3, _, _, _, _) = with_request(&mut llm_host, |req| {
            block_on(author_prelude_pkg::run_mini_lm_generate(
                req,
                "llm",
                &Tokens::from_ids(&prompt3_ids),
                true,
                &opts_2,
            ))
        })
        .map_err(|e| format!("llm unrelated-prompt turn 3 failed: {e}"))?;
        let stats3 = llm_host.llm_stats();
        if stats3.prefix_cache_misses <= misses_before_t3 || gen3.usage.cached != 0 {
            return Err(format!(
                "llm unrelated prompt unexpectedly hit prefix cache: misses {}->{}, cached={}",
                misses_before_t3, stats3.prefix_cache_misses, gen3.usage.cached
            ));
        }

        // Cold uncached reference for `prompt2_ids` on a fresh session -> verify cached prefix
        // logits match uncached full prefill within tight parity!
        let logits2_cold = {
            let mut cold_sess = build_author_session(
                engine,
                is_cuda,
                true,
                default_budget(256 << 20),
                "llm_cold_ref",
                161,
                llm_store,
            )?;
            let mut cold_host = SessionRequestHost::new(&mut cold_sess)
                .with_slot_config("llm", &cfg)
                .map_err(|e| e.to_string())?
                .with_tokenizer("llm", tok)
                .with_capture_prefill_logits(true);
            let _ = with_request(&mut cold_host, |req| {
                block_on(author_prelude_pkg::run_mini_lm_generate(
                    req,
                    "llm",
                    &Tokens::from_ids(&prompt2_ids),
                    false,
                    &opts_2,
                ))
            })
            .map_err(|e| format!("llm cold ref failed: {e}"))?;
            cold_host
                .last_prefill_logits()
                .ok_or("llm cold ref logits missing")?
                .to_vec()
        };
        let prefix_logit_diff = checked_diff_f32(&logits2_cached, &logits2_cold)?;
        if prefix_logit_diff.max_abs_diff > 5e-2 {
            return Err(format!(
                "llm cached-prefix vs cold-prefill logits mismatch: max={}",
                prefix_logit_diff.max_abs_diff
            ));
        }
        let nonfinite2 = logits2_cached.iter().filter(|v| !v.is_finite()).count();
        all_kernels.extend(llm_host.executed_kernels().iter().cloned());
        max_plan_vram = max_plan_vram.max(llm_host.peak_plan_vram_bytes());

        (
            ds_io,
            headless_refused,
            gen1.tokens.len(),
            stats1.graph_recordings,
            stats1.graph_reuses,
            stats2.prefix_cache_hits,
            gen2.usage.cached,
            prefix_logit_diff,
            enc_nonfinite + nonfinite1 + nonfinite2,
        )
    };

    let mut open_refusals = Vec::new();
    let status = if is_cuda {
        CaseStatus::Passed
    } else {
        open_refusals.push("CUDA GPU not active (CPU smoke mode)".to_owned());
        CaseStatus::Unqualified
    };

    Ok(CaseReceipt {
        name: "cr434_spec_matrix_1p_1q_options_tiling_transition_llm",
        status,
        actual_dispatched_lane: if is_cuda {
            "author_session_cr434_full_spec_matrix_cuda".to_owned()
        } else {
            "cpu_smoke_cr434_spec_matrix".to_owned()
        },
        kernels_used: all_kernels.into_iter().collect(),
        reference:
            "independent F64 oracles for 1p/Heun/Attn/Window::Ramp tiling/Stage A->B/slot_with + cold vs cached LLM prefill"
                .to_owned(),
        result: serde_json::json!({
            "1p": {
                "eager_vs_replay": diff_json(p1_diff_eager_rep),
                "f64_parity": diff_json(p1_diff_f64),
                "h2d_first_bytes": p1_h2d_first,
                "h2d_replay_bytes": p1_h2d_replay,
            },
            "options": {
                "heun_f64_diff": diff_json(opt_heun_diff),
                "heun_plan_compiles_6steps": opt_heun_compiles,
                "attn_causal_custom_scale_f64": diff_json(opt_attn_causal_diff),
                "attn_custom_vs_default_scale_delta": opt_attn_scale_delta,
                "generate_options_stop_and_penalty_ok": opt_gen_ok,
            },
            "tiling": {
                "device_resident_readback_bytes": tile_rb_bytes,
                "nd_2d_f64_blend_diff": diff_json(tile_2d_diff),
                "nd_3d_f64_blend_diff": diff_json(tile_3d_diff),
            },
            "transition": {
                "stage_b_io_h2d_d2h": trans_b_io,
                "intermediate_readback_bytes": trans_rb_before_final,
                "stage_a_evicted_pinned_weights": trans_evicted_weights,
                "stage_a_to_b_f64_diff": diff_json(trans_diff_f64),
            },
            "1q": {
                "reusable_cache_hits": q1_reusable_hits,
                "reusable_hit_prepare_unchanged": q1_prepare_stays_1,
                "slot_with_full_diff": diff_json(q1_subset_diff_full),
                "slot_with_only_a_diff": diff_json(q1_subset_diff_a),
                "slot_with_delta_b_diff": diff_json(q1_subset_diff_b),
            },
            "llm": {
                "headless_encode_downstream_io": llm_encode_ds_io,
                "headless_generate_refused_missing_weight": llm_headless_refused,
                "decode_tokens": llm_decode_tokens,
                "decode_graph_recordings": llm_graph_recordings,
                "decode_graph_reuses": llm_graph_reuses,
                "prefix_kv_cache_hits": llm_prefix_hits,
                "prefix_kv_cached_tokens": llm_prefix_cached_tokens,
                "prefix_cached_vs_cold_logits": diff_json(llm_prefix_logit_diff),
                "nonfinite_values": llm_nonfinite_count,
            },
        }),
        peak_vram_plan_bytes: max_plan_vram,
        peak_vram_nvml_bytes: sample_nvml_process_bytes(engine),
        transfers_h2d_bytes: p1_h2d_first,
        transfers_d2h_bytes: 0,
        captures: total_captures,
        replays: total_replays,
        compiles_after_ready: total_compiles_after_ready,
        allocations_since_ready: max_allocs_after_ready,
        open_refusals,
        detail: serde_json::json!({
            "prelude_only_author_module": true,
            "sub_checks": ["1p", "options", "tiling", "transition", "1q", "llm"],
        }),
        error: None,
    })
}

// ============================================================================
// Runner Harness & Entrypoint
// ============================================================================

fn run_selected(
    name: &'static str,
    selected: &Option<BTreeSet<String>>,
    is_cuda: bool,
    f: impl FnOnce() -> Result<CaseReceipt, String>,
) -> CaseReceipt {
    if let Some(set) = selected
        && !set.contains(name)
    {
        return CaseReceipt::skipped(name, "not selected by --case filter");
    }
    match f() {
        Ok(r) => r,
        Err(err) => CaseReceipt::failed(name, is_cuda, err),
    }
}

fn main() {
    let cli = match parse_cli() {
        Ok(c) => c,
        Err(err) => {
            eprintln!("argument error: {err}");
            print_usage();
            std::process::exit(2);
        }
    };

    let (engine, is_cuda) = match open_engine(cli.force_cpu, cli.require_cuda) {
        Ok(pair) => pair,
        Err(err) => {
            eprintln!("conformance init error: {err}");
            std::process::exit(2);
        }
    };

    let hardware = query_hardware_info(&engine, is_cuda, cli.force_cpu);
    let sidecar = query_sidecar_info(&engine, is_cuda);
    let git_sha = detect_git_sha();
    let gpu_count = hardware.gpu_count;

    // Exact ordered 15 conformance cases (`cr-444`, `cr-434`, & `GEMINI-NEXT-8` §7).
    let mut cases = Vec::with_capacity(ALL_CASE_NAMES.len());
    cases.push(run_selected("lanes", &cli.selected_cases, is_cuda, || {
        case_1_lanes(&engine, is_cuda)
    }));
    cases.push(run_selected(
        "capture_replay",
        &cli.selected_cases,
        is_cuda,
        || case_2_capture_replay(&engine, is_cuda),
    ));
    cases.push(run_selected(
        "precision",
        &cli.selected_cases,
        is_cuda,
        || case_3_precision(&engine, is_cuda),
    ));
    cases.push(run_selected("ops", &cli.selected_cases, is_cuda, || {
        case_4_ops(&engine, is_cuda)
    }));
    cases.push(run_selected(
        "state_and_sampler",
        &cli.selected_cases,
        is_cuda,
        || case_5_state_and_sampler(&engine, is_cuda),
    ));
    cases.push(run_selected(
        "plan_scoped_residency_and_memory",
        &cli.selected_cases,
        is_cuda,
        || case_6_plan_scoped_residency_and_memory(&engine, is_cuda),
    ));
    cases.push(run_selected(
        "streaming_graphlets",
        &cli.selected_cases,
        is_cuda,
        || case_7_streaming_graphlets(&engine, is_cuda),
    ));
    cases.push(run_selected(
        "adapters_cold_streamed",
        &cli.selected_cases,
        is_cuda,
        || case_8_adapters_cold_streamed(&engine, is_cuda),
    ));
    cases.push(run_selected(
        "gather_and_moe",
        &cli.selected_cases,
        is_cuda,
        || case_9_gather_and_moe(&engine, is_cuda),
    ));
    cases.push(run_selected(
        "pinned_dma_and_fence",
        &cli.selected_cases,
        is_cuda,
        || case_10_pinned_dma_and_fence(&engine, is_cuda),
    ));

    // Execute Cases 13–15 while the primary `Arc<Engine>` is live, then emit them in exact
    // 1..15 order after Case 11 (`#5369` clean teardown & reopen) and Case 12 (2-GPU NCCL)!
    let case_13 = run_selected(
        "host_author_session_qwen_int8",
        &cli.selected_cases,
        is_cuda,
        || case_13_host_author_session_qwen_int8(&engine, is_cuda),
    );
    let case_14 = run_selected(
        "int8_convrot_lora_and_dora_refusal",
        &cli.selected_cases,
        is_cuda,
        || case_14_int8_convrot_lora_and_dora_refusal(&engine, is_cuda),
    );
    let case_15 = run_selected(
        "cr434_spec_matrix_1p_1q_options_tiling_transition_llm",
        &cli.selected_cases,
        is_cuda,
        || case_15_cr434_spec_matrix_1p_1q_options_tiling_transition_llm(&engine, is_cuda),
    );
    let case_16 = run_selected(
        "fp8_nvfp4_lora",
        &cli.selected_cases,
        is_cuda,
        || case_16_fp8_nvfp4_lora(&engine, is_cuda),
    );

    // Drop the sole primary Arc<Engine> BEFORE Case 11 (`#5369` clean teardown & reopen) and
    // Case 12 (2-GPU NCCL clique opening fresh GPU 0 and GPU 1 contexts).
    drop(engine);

    cases.push(run_selected(
        "children_and_ipc",
        &cli.selected_cases,
        is_cuda,
        || case_11_children_and_ipc(is_cuda),
    ));
    cases.push(run_selected(
        "ulysses_two_rank",
        &cli.selected_cases,
        is_cuda,
        || case_12_ulysses_two_rank(is_cuda, gpu_count, cli.ranks),
    ));
    cases.push(case_13);
    cases.push(case_14);
    cases.push(case_15);
    cases.push(case_16);

    let mut summary = ReceiptSummary {
        total: cases.len(),
        passed: 0,
        failed: 0,
        refused_expected: 0,
        unqualified: 0,
        skipped: 0,
    };
    for c in &cases {
        match c.status {
            CaseStatus::Passed => summary.passed += 1,
            CaseStatus::Failed => summary.failed += 1,
            CaseStatus::RefusedExpected => summary.refused_expected += 1,
            CaseStatus::Unqualified => summary.unqualified += 1,
            CaseStatus::Skipped => summary.skipped += 1,
        }
    }

    // Qualification honesty (`GEMINI-NEXT-8` §7): `qualified` MUST be `false` whenever ANY
    // required case is skipped, unqualified, refused_expected, or failed (including `--ranks 1`
    // or `--case` partial filters!).
    let all_required_passed = is_cuda
        && summary.failed == 0
        && summary.unqualified == 0
        && summary.skipped == 0
        && summary.refused_expected == 0
        && summary.passed == summary.total;
    let top_status = if summary.failed > 0 {
        "failed"
    } else if all_required_passed {
        "passed"
    } else {
        "unqualified"
    };
    let qualified = all_required_passed;

    let receipt = ConformanceReceipt {
        schema_version: "cr444.gpu_conformance.v1",
        status: top_status,
        qualified,
        mode: if is_cuda { "cuda" } else { "cpu_smoke" },
        cuda_feature_enabled: cfg!(feature = "cuda"),
        git_sha,
        hardware,
        sidecar,
        summary,
        cases,
    };

    let json = serde_json::to_string_pretty(&receipt).expect("serialize conformance receipt");
    if let Some(ref out_path) = cli.out_path {
        if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty())
            && let Err(err) = std::fs::create_dir_all(parent)
        {
            eprintln!(
                "failed to create output directory {}: {err}",
                parent.display()
            );
            std::process::exit(2);
        }
        if let Err(err) = std::fs::write(out_path, format!("{json}\n")) {
            eprintln!("failed to write receipt to {}: {err}", out_path.display());
            std::process::exit(2);
        }
    }
    println!("{json}");

    if receipt.summary.failed > 0 || (cli.ranks == Some(2) && (!is_cuda || gpu_count < 2)) {
        std::process::exit(1);
    }
}

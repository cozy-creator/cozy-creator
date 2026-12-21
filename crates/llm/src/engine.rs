//! Real `libllama` inference engine (zero-GGUF TensorFS loading, optional raw GGUF A/B loading,
//! chunked prefill, token-by-token decode, UTF-8-safe stop-sequence streaming, and strict teardown).
//!
//! Pure-Rust components (`EngineConfig`, `GenerationStats`, `GenerationOutput`, `StopStreamBuffer`,
//! `parse_first_device`) compile and unit-test on CPU without `--features llama`. Live `libllama`
//! execution is compiled under `#[cfg(feature = "llama")]`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use tensorfs::sha256::hex_digest;

use crate::ffi::{
    GgmlTypeId, LlamaFlashAttnType, MemoryBreakdown, GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32,
};
use crate::vision::{
    Qwen3VlPromptMode, QWEN_IMAGE_2_SYS_PREFIX, TOKEN_TAG_TEXT, TOKEN_TAG_VISION,
};

/// Configuration for loading and running a `libllama` model/context pair.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineConfig {
    /// Context window length in tokens (`llama_context_params::n_ctx`).
    pub n_ctx: u32,
    /// Logical batch size for chunked prefill (`llama_context_params::n_batch`).
    pub n_batch: u32,
    /// Physical micro-batch size (`llama_context_params::n_ubatch`).
    pub n_ubatch: u32,
    /// Number of layers offloaded to GPU (`-1` = all layers, `0` = CPU only).
    pub n_gpu_layers: i32,
    /// Primary GPU ordinal (`llama_model_params::main_gpu`).
    pub main_gpu: i32,
    /// CPU thread count (`0` = auto-resolve via [`resolved_cpu_threads`], clamped to `1..=32`).
    pub n_threads: i32,
    /// Flash Attention policy (`Auto`, `Disabled`, `Enabled`).
    #[serde(skip)]
    pub flash_attn: LlamaFlashAttnType,
    /// Optional `mmproj` GGUF projector path for `libmtmd` multimodal vision conditioning.
    #[serde(default)]
    pub mmproj_path: Option<PathBuf>,
    /// When `true`, defer loading `mmproj_path` (`mtmd_context` + ViT VRAM reservation) until an
    /// inference request actually carries visual inputs (images/videos), keeping text-only loads
    /// free of `mmproj` VRAM overhead and warmup latency.
    #[serde(default)]
    pub defer_mmproj: bool,
    /// Optional 1-based transformer layer cap applied at model load time (prunes trailing
    /// `blk.{i}.*` weights with `i >= max_layer` so they are never loaded or evaluated).
    #[serde(default)]
    pub max_layer: Option<usize>,
    /// Omit `output.weight` / `output.bias` (`lm_head`) at model load time when loading strictly
    /// for hidden-state extraction.
    #[serde(default)]
    pub skip_lm_head: bool,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            n_ctx: 4096,
            n_batch: 512,
            n_ubatch: 512,
            n_gpu_layers: if cfg!(any(feature = "cuda", feature = "metal")) { -1 } else { 0 },
            main_gpu: 0,
            n_threads: 0,
            flash_attn: LlamaFlashAttnType::Auto,
            mmproj_path: None,
            defer_mmproj: false,
            max_layer: None,
            skip_lm_head: false,
        }
    }
}

#[cfg(target_os = "linux")]
fn parse_linux_cpu_list(spec: &str) -> Vec<u32> {
    let mut out = Vec::new();
    for part in spec.trim().split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((a, b)) = part.split_once('-') {
            if let (Ok(start), Ok(end)) = (a.trim().parse::<u32>(), b.trim().parse::<u32>())
                && start <= end
                && end.saturating_sub(start) <= 4096
            {
                out.extend(start..=end);
            }
        } else if let Ok(id) = part.parse::<u32>() {
            out.push(id);
        }
    }
    out
}

#[cfg(target_os = "linux")]
fn linux_physical_perf_cores() -> Option<usize> {
    use std::collections::BTreeSet;

    // Prefer Intel hybrid P-core PMU list when present (excludes E-cores).
    let mut candidates = fs::read_to_string("/sys/devices/cpu_core/cpus")
        .ok()
        .map(|s| parse_linux_cpu_list(&s))
        .unwrap_or_default();

    // Otherwise enumerate online CPUs and filter ARM big.LITTLE cores to max capacity.
    if candidates.is_empty() {
        candidates = fs::read_to_string("/sys/devices/system/cpu/online")
            .ok()
            .map(|s| parse_linux_cpu_list(&s))
            .unwrap_or_default();
        if !candidates.is_empty() {
            let caps: Vec<(u32, u32)> = candidates
                .iter()
                .filter_map(|&cpu| {
                    let cap = fs::read_to_string(format!(
                        "/sys/devices/system/cpu/cpu{cpu}/cpu_capacity"
                    ))
                    .ok()?
                    .trim()
                    .parse::<u32>()
                    .ok()?;
                    Some((cpu, cap))
                })
                .collect();
            if caps.len() == candidates.len() {
                let min_cap = caps.iter().map(|&(_, c)| c).min().unwrap_or(0);
                let max_cap = caps.iter().map(|&(_, c)| c).max().unwrap_or(0);
                if min_cap < max_cap {
                    candidates = caps
                        .into_iter()
                        .filter(|&(_, c)| c == max_cap)
                        .map(|(cpu, _)| cpu)
                        .collect();
                }
            }
        }
    }

    if candidates.is_empty() {
        return None;
    }

    // Deduplicate SMT sibling threads into physical cores via sysfs topology.
    let mut physical_cores = BTreeSet::new();
    for cpu in &candidates {
        let base = format!("/sys/devices/system/cpu/cpu{cpu}/topology");
        let key = fs::read_to_string(format!("{base}/thread_siblings_list"))
            .or_else(|_| fs::read_to_string(format!("{base}/core_cpus_list")))
            .or_else(|_| fs::read_to_string(format!("{base}/thread_siblings")))
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());
        if let Some(k) = key {
            physical_cores.insert(k);
        }
    }
    if !physical_cores.is_empty() {
        Some(physical_cores.len())
    } else {
        Some(candidates.len())
    }
}

fn detect_physical_performance_cores() -> i32 {
    let logical = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8);

    #[cfg(target_os = "linux")]
    let physical = linux_physical_perf_cores();
    #[cfg(target_os = "macos")]
    let physical = crate::ffi::macos_physical_perf_cores();
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    let physical: Option<usize> = None;

    let count = match physical {
        Some(p) if p > 0 => p.min(logical),
        _ if logical <= 4 => logical,
        _ => logical / 2,
    };
    count.clamp(1, 32) as i32
}

/// Resolve the effective CPU thread count for `llama_context_params` (`n_threads` and
/// `n_threads_batch`) and `mtmd_context_params`.
///
/// When `configured <= 0` (the default `EngineConfig::n_threads = 0`), selects the host's
/// physical performance core count (excluding SMT siblings and E-cores, capped by process CPU
/// affinity and clamped to `1..=32`) so CPU-offloaded MoE experts and layers avoid SMT/E-core
/// thrashing (`cr-384` `ML-3`). Explicit positive thread counts are honored verbatim.
pub fn resolved_cpu_threads(configured: i32) -> i32 {
    if configured > 0 {
        return configured;
    }
    static AUTO_THREADS: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *AUTO_THREADS.get_or_init(detect_physical_performance_cores)
}

/// Default compute scratch + cuBLAS + CUDA graph reserve subtracted from available GPU VRAM
/// when budgeting transformer layer offload (`1.5 GiB`).
pub const DEFAULT_COMPUTE_SCRATCH_RESERVE_BYTES: u64 = 1536 * 1024 * 1024;

/// Safe default cap on automatic on-demand `n_ctx` growth when live VRAM is tight or unavailable
/// (e.g. 24 GB GPUs: `MiniMax-H3-Image-PE` T2I's 15.8 KiB `task_prompt.txt` ~3,800 tokens + 4,096
/// decode -> 8,192, and Edit's 38.4 KiB `edit/task_prompt.txt` ~9,500 tokens + multi-reference 1 MP
/// images + 4,096 decode -> 18k-32k). On larger GPUs (80–141 GB), [`dynamic_max_n_ctx`] scales
/// above this cap up to the model's GGUF `context_length` whenever live free VRAM fits the KV cache.
pub const AUTO_MAX_N_CTX: u32 = 32768;

/// Maximum explicit per-request `n_ctx` accepted via IPC payload (`256K` tokens); runtime
/// allocation is further bounded by the model's GGUF `context_length` and live free VRAM via
/// [`dynamic_max_n_ctx`].
pub const MAX_EXPLICIT_N_CTX: u32 = 262_144;

/// Estimate F16 KV-cache VRAM bytes for `plan` at context length `n_ctx`.
pub fn estimate_kv_cache_bytes(plan: &crate::loader::GgufMetadataPlan, n_ctx: u32) -> u64 {
    let ctx = u64::from(n_ctx.max(512));
    let fallback = (ctx.div_ceil(4096)).saturating_mul(512 * 1024 * 1024);
    let Some(arch) = plan.architecture() else {
        return fallback;
    };
    let kv_u64 = |suffix: &str| -> Option<u64> {
        let key = format!("{arch}.{suffix}");
        plan.kv.iter().find(|(k, _)| k == &key).and_then(|(_, v)| match v {
            crate::loader::GgufValue::Uint8(n) => Some(u64::from(*n)),
            crate::loader::GgufValue::Uint16(n) => Some(u64::from(*n)),
            crate::loader::GgufValue::Uint32(n) => Some(u64::from(*n)),
            crate::loader::GgufValue::Uint64(n) => Some(*n),
            crate::loader::GgufValue::Int32(n) if *n > 0 => Some(*n as u64),
            crate::loader::GgufValue::Int64(n) if *n > 0 => Some(*n as u64),
            _ => None,
        })
    };
    let n_layers = plan.block_count().unwrap_or(0) as u64;
    if n_layers == 0 {
        return fallback;
    }
    let head_count = kv_u64("attention.head_count");
    let embd = kv_u64("embedding_length");
    let default_head_dim = match (embd, head_count) {
        (Some(e), Some(h)) if h > 0 => Some(e / h),
        _ => None,
    };
    let k_dim = kv_u64("attention.key_length").or(default_head_dim);
    let v_dim = kv_u64("attention.value_length").or(k_dim);
    let (Some(k_dim), Some(v_dim)) = (k_dim, v_dim) else {
        return fallback;
    };

    let full_attn_layers = match kv_u64("full_attention_interval") {
        Some(interval) if interval > 1 => (n_layers / interval).max(1),
        _ => {
            let recurrent_key = format!("{arch}.attention.recurrent_layers");
            plan.kv
                .iter()
                .find(|(k, _)| k == &recurrent_key)
                .and_then(|(_, v)| match v {
                    crate::loader::GgufValue::Array { values, .. } if !values.is_empty() => {
                        let non_recr = values
                            .iter()
                            .take(n_layers as usize)
                            .filter(|item| {
                                matches!(
                                    item,
                                    crate::loader::GgufValue::Bool(false)
                                        | crate::loader::GgufValue::Uint8(0)
                                        | crate::loader::GgufValue::Uint32(0)
                                        | crate::loader::GgufValue::Int32(0)
                                )
                            })
                            .count() as u64;
                        (non_recr > 0).then_some(non_recr)
                    }
                    _ => None,
                })
                .unwrap_or(n_layers)
        }
    };
    let kv_heads_key = format!("{arch}.attention.head_count_kv");
    let total_kv_heads_across_layers: Option<u64> = plan
        .kv
        .iter()
        .find(|(k, _)| k == &kv_heads_key)
        .and_then(|(_, v)| match v {
            crate::loader::GgufValue::Uint8(n) => Some(u64::from(*n).saturating_mul(full_attn_layers)),
            crate::loader::GgufValue::Uint16(n) => Some(u64::from(*n).saturating_mul(full_attn_layers)),
            crate::loader::GgufValue::Uint32(n) => Some(u64::from(*n).saturating_mul(full_attn_layers)),
            crate::loader::GgufValue::Uint64(n) => Some(n.saturating_mul(full_attn_layers)),
            crate::loader::GgufValue::Int32(n) if *n > 0 => Some((*n as u64).saturating_mul(full_attn_layers)),
            crate::loader::GgufValue::Int64(n) if *n > 0 => Some((*n as u64).saturating_mul(full_attn_layers)),
            crate::loader::GgufValue::Array { values, .. } => {
                let mut sum = 0u64;
                for item in values.iter().take(n_layers as usize) {
                    let h = match item {
                        crate::loader::GgufValue::Uint8(n) => u64::from(*n),
                        crate::loader::GgufValue::Uint16(n) => u64::from(*n),
                        crate::loader::GgufValue::Uint32(n) => u64::from(*n),
                        crate::loader::GgufValue::Uint64(n) => *n,
                        crate::loader::GgufValue::Int32(n) if *n > 0 => *n as u64,
                        crate::loader::GgufValue::Int64(n) if *n > 0 => *n as u64,
                        _ => 0,
                    };
                    sum = sum.saturating_add(h);
                }
                (sum > 0).then_some(sum)
            }
            _ => None,
        })
        .or_else(|| head_count.map(|h| h.saturating_mul(n_layers)));

    let Some(total_kv_heads) = total_kv_heads_across_layers else {
        return fallback;
    };
    // F16 K + V cache = 2 bytes per element.
    let raw = total_kv_heads
        .saturating_mul(k_dim.saturating_add(v_dim))
        .saturating_mul(ctx)
        .saturating_mul(2);
    // Add 128 MiB minimum floor for recurrent/state/attention metadata buffers.
    raw.max(128 * 1024 * 1024)
}

/// Extra GPU VRAM headroom (`1 GiB`) required above `estimate_mmproj_vram_bytes` before lazily
/// attaching `mmproj` on GPU, ensuring deferred multimodal init never drains a tightly packed GPU
/// below `~1 GiB` and OOMs `eval_chunks` / `ensure_n_ctx`.
pub const MMPROJ_GPU_SAFETY_HEADROOM_BYTES: u64 = 1024 * 1024 * 1024;

/// Decide whether `load_mmproj` should attempt GPU initialization given `use_gpu`, estimated
/// `mmproj_vram_bytes`, and live available VRAM (`free.min(cap)` from `AllocatorBridge`).
#[inline]
pub fn should_init_mmproj_on_gpu(
    use_gpu: bool,
    mmproj_vram_bytes: u64,
    available_vram_bytes: Option<u64>,
) -> bool {
    if !use_gpu {
        return false;
    }
    match available_vram_bytes {
        Some(avail) => {
            avail >= mmproj_vram_bytes.saturating_add(MMPROJ_GPU_SAFETY_HEADROOM_BYTES)
        }
        None => true,
    }
}

/// Estimate VRAM footprint reserved for an optional `libmtmd` vision projector (`mmproj` GGUF).
pub fn estimate_mmproj_vram_bytes(mmproj_path: Option<&Path>) -> u64 {
    let Some(path) = mmproj_path else {
        return 0;
    };
    let file_bytes = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    if file_bytes == 0 {
        return 0;
    }
    // 1.25× weights + 128 MiB for ViT activation scratch.
    file_bytes
        .saturating_add(file_bytes / 4)
        .saturating_add(128 * 1024 * 1024)
}

/// Regex pattern passed to `llama_model_tensor_buft_override` to pin Qwen4 / Gemma4 Per-Layer
/// N-gram Embedding (PLE / Engram) tables on CPU host RAM (zero VRAM, zero pinned `CUDA_Host` blowup).
pub const PLE_CPU_OVERRIDE_PATTERN: &str = r"^(per_layer_token_embd|engram_embd)\.";

/// Threshold above which PLE tables are placed on CPU even when GPU VRAM capacity is unknown,
/// matching upstream `llama.cpp` `LLAMA_LAZY_MODE_AUTO`'s 4 GiB heuristic.
const PLE_AUTO_CPU_MIN_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Returns `true` when `arch` names a Qwen4 architecture (`qwen4exp`, `qwen4_moe`, `qwen4`).
pub fn is_qwen4_arch(arch: Option<&str>) -> bool {
    arch.is_some_and(|a| {
        matches!(
            a.trim().to_ascii_lowercase().as_str(),
            "qwen4exp" | "qwen4_moe" | "qwen4moe" | "qwen4"
        )
    })
}

/// Returns `true` when `llama_name` names a CPU-resident Per-Layer N-gram Embedding (PLE /
/// Engram) table tensor (`per_layer_token_embd.weight`, `per_layer_token_embd.scale`, etc.).
///
/// Upstream `llama.cpp` classifies `LLM_TENSOR_PER_LAYER_TOKEN_EMBD` as `LLM_TENSOR_LAYER_INPUT`
/// (`TENSOR_READ_LAZY`), placing it on CPU / demand-paged mmap rather than GPU VRAM.
pub fn is_ple_embedding_tensor(llama_name: &str) -> bool {
    llama_name == "per_layer_token_embd"
        || llama_name.starts_with("per_layer_token_embd.")
        || llama_name == "engram_embd"
        || llama_name.starts_with("engram_embd.")
}

/// Total byte footprint of CPU-resident PLE / Engram embedding table tensors in `plan`.
pub fn ple_cpu_resident_bytes(plan: &crate::loader::GgufMetadataPlan) -> u64 {
    plan.tensors
        .iter()
        .filter(|t| is_ple_embedding_tensor(&t.llama_name))
        .fold(0u64, |acc, t| acc.saturating_add(t.nbytes))
}

/// Returns `true` when `plan` contains a PLE / Engram embedding table that should be explicitly
/// kept on CPU host RAM / demand-paged mmap (`lazy_mode` + `tensor_buft_overrides` + `no_host`)
/// rather than competing for GPU VRAM or pinned `CUDA_Host` RAM.
pub fn should_place_ple_on_cpu(
    plan: &crate::loader::GgufMetadataPlan,
    config: &EngineConfig,
    available_vram_bytes: Option<u64>,
    mmproj_vram_bytes: u64,
) -> bool {
    let ple_bytes = ple_cpu_resident_bytes(plan);
    if ple_bytes == 0 {
        return false;
    }
    if is_qwen4_arch(plan.architecture()) {
        // Upstream `llama.cpp` always assigns `per_layer_token_embd` to `dev_input` (CPU);
        // keep Qwen4's ~20.5B PLE explicitly on CPU/mmap whenever VRAM cannot comfortably hold
        // both decoder + PLE (or whenever the table exceeds 4 GiB).
        return match available_vram_bytes {
            Some(avail) => {
                let total = plan
                    .total_weight_bytes()
                    .saturating_add(estimate_kv_cache_bytes(plan, config.n_ctx))
                    .saturating_add(DEFAULT_COMPUTE_SCRATCH_RESERVE_BYTES)
                    .saturating_add(mmproj_vram_bytes);
                total > avail || ple_bytes > PLE_AUTO_CPU_MIN_BYTES
            }
            None => true,
        };
    }
    ple_bytes > PLE_AUTO_CPU_MIN_BYTES
}

/// Compute the VRAM-aware `n_gpu_layers` setting for loading `plan` under `config`.
///
/// - Explicit non-negative `config.n_gpu_layers` is always honored verbatim.
/// - CPU-resident PLE / Engram tables (`per_layer_token_embd.*`, e.g. Qwen4-35B-A3B's ~20.5B
///   n-gram table) are excluded from the GPU VRAM layer budget so 24–48 GB GPUs keep all active
///   MoE decoder layers on GPU while PLE stays in host RAM / mmap.
/// - When `config.n_gpu_layers < 0` (auto-offload) and the GPU-resident weights + KV cache +
///   compute scratch + optional `mmproj` fit inside `available_vram_bytes`, returns `-1` (all
///   layers on GPU, zero performance regression on 32 GB / 80 GB GPUs or compact models on 24 GB
///   GPUs).
/// - When the GPU-resident weights exceed `available_vram_bytes` (e.g. 27 GB `qwen3-vl-32b` on a
///   24 GB RTX 4090), computes the maximum number of transformer layers whose weights + per-layer
///   KV cache fit safely on GPU while overflowing the remaining layers to CPU.
pub fn plan_n_gpu_layers(
    plan: &crate::loader::GgufMetadataPlan,
    config: &EngineConfig,
    available_vram_bytes: Option<u64>,
    mmproj_vram_bytes: u64,
) -> i32 {
    if config.n_gpu_layers >= 0 {
        return config.n_gpu_layers;
    }
    let Some(avail) = available_vram_bytes else {
        return -1;
    };

    let ple_bytes = ple_cpu_resident_bytes(plan);
    let gpu_weight_bytes = plan.total_weight_bytes().saturating_sub(ple_bytes);
    let kv_bytes = estimate_kv_cache_bytes(plan, config.n_ctx);
    let fixed_reserve = DEFAULT_COMPUTE_SCRATCH_RESERVE_BYTES.saturating_add(mmproj_vram_bytes);
    if gpu_weight_bytes
        .saturating_add(kv_bytes)
        .saturating_add(fixed_reserve)
        <= avail
    {
        return -1;
    }

    let max_idx_plus_one = plan
        .tensors
        .iter()
        .filter_map(|t| crate::loader::parse_gguf_block_index(&t.llama_name))
        .max()
        .map(|m| m.saturating_add(1))
        .unwrap_or(0);
    let n_layers = plan.block_count().unwrap_or(0).max(max_idx_plus_one);
    if n_layers == 0 {
        return 0;
    }

    let mut per_layer_bytes = vec![0u64; n_layers];
    for t in &plan.tensors {
        if let Some(idx) = crate::loader::parse_gguf_block_index(&t.llama_name)
            && idx < n_layers
        {
            per_layer_bytes[idx] = per_layer_bytes[idx].saturating_add(t.nbytes);
        }
    }

    let kv_per_layer = kv_bytes / (n_layers as u64).max(1);
    let budget_for_layers = avail.saturating_sub(fixed_reserve);
    // `llama.cpp` offloads trailing layers `[n_layers - n_gpu_layers .. n_layers)` first.
    let mut used = 0u64;
    let mut fit_layers = 0usize;
    for &layer_bytes in per_layer_bytes.iter().rev() {
        let layer_cost = layer_bytes.saturating_add(kv_per_layer);
        if used.saturating_add(layer_cost) > budget_for_layers {
            break;
        }
        used = used.saturating_add(layer_cost);
        fit_layers += 1;
    }
    i32::try_from(fit_layers).unwrap_or(i32::MAX)
}

/// Next conservative `n_gpu_layers` retry step when `llama_model_init_from_user`,
/// `llama_model_load_from_file`, or `llama_init_from_model` fails to allocate on a tight GPU.
pub fn next_fallback_n_gpu_layers(attempted: i32, n_layers: usize) -> Option<i32> {
    if attempted == 0 {
        return None;
    }
    if attempted < 0 {
        if n_layers >= 4 {
            return Some((n_layers.saturating_mul(3) / 4) as i32);
        }
        return Some(0);
    }
    if attempted > 4 {
        Some(attempted / 2)
    } else {
        Some(0)
    }
}

/// Maximum number of GPU-layer step-down attempts shared by checkpoint and cached-GGUF loaders.
pub const MAX_GPU_LOAD_ATTEMPTS: usize = 5;

/// Query initial available GPU VRAM (bytes) before planning `n_gpu_layers`:
///
/// Reclaims idle, unpinned `varena` pages on `main_gpu` first, then returns live
/// `free.min(cap)` instead of raw GPU capacity `cap` so `cozy-llama` never oversubscribes
/// physical VRAM when another model (e.g. a resident DiT) already occupies part of the GPU.
pub fn initial_available_vram_bytes(
    allocator: Option<&crate::allocator::AllocatorBridge>,
    main_gpu: i32,
) -> Option<u64> {
    let alloc = allocator?;
    let _ = alloc.reclaim_idle(main_gpu);
    alloc
        .device_vram_room(main_gpu)
        .map(|(free, cap)| free.min(cap))
}

/// Returns `true` when `llama_model_params::no_host` should be enabled to skip `llama.cpp`'s
/// `cudaMallocHost` page-pinning on CPU-resident tensors.
///
/// Enabled for:
/// - Qwen4 / Gemma4 CPU-resident PLE tables (`place_ple_on_cpu == true`),
/// - Warm reloads from `PinnedModelWeights` (`from_pinned_weights == true`), whose weights are
///   already staged in our own page-locked host cache,
/// - Partial CPU layer or MoE-expert offload (`is_partial_cpu_offload == true`), preventing
///   `llama.cpp` from spending `5.5–6.0 s` calling `cudaHostAlloc` on CPU-offloaded layers
///   (e.g. `qwen3-vl-32b` on a 32 GiB RTX 5090), AND
/// - Cold TensorFS streaming loads (`is_tensorfs_stream == true`), keeping `ggml-cpu` buffers
///   ordinary pageable RAM so `fill_tensor_data` can read straight into `tensor->data` without
///   touching `cuMemHostAlloc` DMA pages (`#4682`).
#[inline]
pub fn should_disable_llama_host_pinning(
    place_ple_on_cpu: bool,
    from_pinned_weights: bool,
    is_partial_cpu_offload: bool,
    is_tensorfs_stream: bool,
) -> bool {
    place_ple_on_cpu || from_pinned_weights || is_partial_cpu_offload || is_tensorfs_stream
}

/// Returns `Some(block_idx)` when `llama_name` names a routed MoE expert tensor
/// (`blk.{i}.ffn_{gate,up,gate_up,down}_{,ch}exps.*`), excluding shared experts (`ffn_*_shexp`)
/// and routers (`ffn_gate_inp`) so attention, linear-attention state, KV cache, routers, and
/// shared experts remain GPU-resident (`cr-384` `ML-3`).
pub fn routed_moe_expert_block_index(llama_name: &str) -> Option<usize> {
    let after_blk = llama_name.strip_prefix("blk.")?;
    let (idx_str, rest) = after_blk.split_once('.')?;
    let bid = idx_str.parse::<usize>().ok()?;
    let stem = rest.split_once('.').map_or(rest, |(head, _)| head);
    match stem {
        "ffn_gate_exps"
        | "ffn_up_exps"
        | "ffn_gate_up_exps"
        | "ffn_down_exps"
        | "ffn_gate_chexps"
        | "ffn_up_chexps"
        | "ffn_gate_up_chexps"
        | "ffn_down_chexps" => Some(bid),
        _ => None,
    }
}

/// Build one `llama_model_tensor_buft_override` regex offloading ONLY the routed MoE expert
/// tensors of `layers` to CPU host memory (`cr-384` `ML-3`).
pub fn build_moe_expert_cpu_override_pattern(layers: &[usize]) -> Option<String> {
    if layers.is_empty() {
        return None;
    }
    let layer_alt = layers
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join("|");
    Some(format!(
        r"^blk\.({layer_alt})\.ffn_(gate|up|gate_up|down)_(ch)?exps(\.|$)"
    ))
}

/// Maximum prefill `n_batch` / `n_ubatch` target when host-resident weights (MoE CPU experts or
/// partial GPU layers) are active, avoiding 4× redundant CPU weight passes on 1k–2k prompts
/// (`cr-384` `ML-3`).
pub const HOST_OFFLOAD_MAX_BATCH: u32 = 2048;

/// Resolve effective `(n_batch, n_ubatch)` for `config` given whether weights are host-resident
/// and the planned GPU VRAM budget.
pub fn resolve_effective_batch_sizes(
    config: &EngineConfig,
    has_host_weights: bool,
    avail_vram_bytes: Option<u64>,
    plan: &crate::loader::GgufMetadataPlan,
    budget: &GpuLayerBudget,
) -> (u32, u32) {
    let base_batch = config.n_batch.max(1);
    let base_ubatch = config.n_ubatch.min(base_batch).max(1);
    if !has_host_weights {
        return (base_batch, base_ubatch);
    }
    let prompt_budget = config.n_ctx.max(base_batch);
    let target = prompt_budget.min(HOST_OFFLOAD_MAX_BATCH);
    let budget_cap = match avail_vram_bytes {
        Some(avail) if config.n_gpu_layers != 0 => {
            let kv_bytes = estimate_kv_cache_bytes(plan, config.n_ctx);
            let reserved_non_scratch = budget
                .estimated_gpu_weight_bytes
                .saturating_add(kv_bytes)
                .saturating_add(budget.mmproj_vram_bytes);
            let scratch_room = avail.saturating_sub(reserved_non_scratch);
            if scratch_room >= DEFAULT_COMPUTE_SCRATCH_RESERVE_BYTES {
                HOST_OFFLOAD_MAX_BATCH
            } else if scratch_room >= DEFAULT_COMPUTE_SCRATCH_RESERVE_BYTES * 2 / 3 {
                1024
            } else {
                base_batch
            }
        }
        _ => HOST_OFFLOAD_MAX_BATCH,
    };
    let eff_batch = base_batch.max(target.min(budget_cap)).min(prompt_budget);
    (eff_batch, eff_batch)
}

/// Shared VRAM-aware `n_gpu_layers` + MoE routed-expert offload budget and OOM step-down schedule
/// used identically by checkpoint, pinned-RAM, and cached-GGUF loaders.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuLayerBudget {
    pub planned_ngl: i32,
    pub n_layers: usize,
    pub mmproj_vram_bytes: u64,
    pub ple_cpu_bytes: u64,
    pub place_ple_on_cpu: bool,
    pub allow_retry: bool,
    /// All block indices in `plan` containing routed MoE expert tensors (`_exps`).
    pub all_moe_layers: Vec<usize>,
    /// Minimal subset of `all_moe_layers` whose routed experts are offloaded to CPU via
    /// `tensor_buft_overrides` while keeping attention, linear-attention state, KV cache,
    /// routers, and shared experts GPU-resident (`cr-384` `ML-3`).
    pub moe_cpu_expert_layers: Vec<usize>,
    /// Total bytes of routed MoE expert tensors offloaded to CPU by `moe_cpu_expert_layers`.
    pub moe_cpu_expert_bytes: u64,
    /// Estimated GPU-resident weight bytes under the initial plan (used to verify compute-scratch
    /// headroom before lifting `n_batch`/`n_ubatch`).
    pub estimated_gpu_weight_bytes: u64,
}

impl GpuLayerBudget {
    pub fn from_plan(
        plan: &crate::loader::GgufMetadataPlan,
        config: &EngineConfig,
        initial_avail_vram: Option<u64>,
    ) -> Self {
        let mmproj_vram_bytes = if config.defer_mmproj {
            0
        } else {
            estimate_mmproj_vram_bytes(config.mmproj_path.as_deref())
        };
        let ple_cpu_bytes = ple_cpu_resident_bytes(plan);
        let place_ple_on_cpu =
            should_place_ple_on_cpu(plan, config, initial_avail_vram, mmproj_vram_bytes);
        let max_idx_plus_one = plan
            .tensors
            .iter()
            .filter_map(|t| crate::loader::parse_gguf_block_index(&t.llama_name))
            .max()
            .map(|m| m.saturating_add(1))
            .unwrap_or(0);
        let n_layers = plan.block_count().unwrap_or(0).max(max_idx_plus_one);

        let mut routed_expert_bytes = vec![0u64; n_layers];
        let mut non_expert_layer_bytes = vec![0u64; n_layers];
        let mut total_routed_expert_bytes = 0u64;
        for t in &plan.tensors {
            if let Some(idx) = routed_moe_expert_block_index(&t.llama_name)
                && idx < n_layers
            {
                routed_expert_bytes[idx] = routed_expert_bytes[idx].saturating_add(t.nbytes);
                total_routed_expert_bytes = total_routed_expert_bytes.saturating_add(t.nbytes);
            } else if let Some(idx) = crate::loader::parse_gguf_block_index(&t.llama_name)
                && idx < n_layers
            {
                non_expert_layer_bytes[idx] = non_expert_layer_bytes[idx].saturating_add(t.nbytes);
            }
        }
        let all_moe_layers: Vec<usize> = routed_expert_bytes
            .iter()
            .enumerate()
            .filter_map(|(idx, &b)| (b > 0).then_some(idx))
            .collect();

        let gpu_weight_bytes = plan.total_weight_bytes().saturating_sub(ple_cpu_bytes);
        let kv_bytes = estimate_kv_cache_bytes(plan, config.n_ctx);
        let fixed_reserve = DEFAULT_COMPUTE_SCRATCH_RESERVE_BYTES.saturating_add(mmproj_vram_bytes);
        let total_needed = gpu_weight_bytes
            .saturating_add(kv_bytes)
            .saturating_add(fixed_reserve);

        let mut moe_cpu_expert_layers = Vec::new();
        let mut moe_cpu_expert_bytes = 0u64;
        let planned_ngl;
        let estimated_gpu_weight_bytes;

        if config.n_gpu_layers >= 0 {
            planned_ngl = config.n_gpu_layers;
            estimated_gpu_weight_bytes = if planned_ngl == 0 {
                0
            } else {
                gpu_weight_bytes
            };
        } else if let Some(avail) = initial_avail_vram
            && total_needed > avail
            && total_routed_expert_bytes > 0
        {
            // MoE model exceeds VRAM: keep all layers' attention, linear-attention state, KV
            // cache, routers, and shared experts on GPU (`planned_ngl = -1`) and offload ONLY
            // the fewest routed-expert layers needed to CPU (`cr-384` `ML-3`).
            let excess = total_needed.saturating_sub(avail);
            for (idx, &exp_bytes) in routed_expert_bytes.iter().enumerate() {
                if exp_bytes == 0 {
                    continue;
                }
                moe_cpu_expert_layers.push(idx);
                moe_cpu_expert_bytes = moe_cpu_expert_bytes.saturating_add(exp_bytes);
                if moe_cpu_expert_bytes >= excess {
                    break;
                }
            }
            if moe_cpu_expert_bytes >= excess {
                planned_ngl = -1;
                estimated_gpu_weight_bytes = gpu_weight_bytes.saturating_sub(moe_cpu_expert_bytes);
            } else {
                // Even with all routed experts on CPU, remaining non-expert weights exceed VRAM:
                // keep routed experts on CPU and fit as many non-expert layers on GPU as room allows.
                let kv_per_layer = kv_bytes / (n_layers as u64).max(1);
                let budget_for_layers = avail.saturating_sub(fixed_reserve);
                let mut used = 0u64;
                let mut gpu_layer_weights = 0u64;
                let mut fit_layers = 0usize;
                for &layer_bytes in non_expert_layer_bytes.iter().rev() {
                    let layer_cost = layer_bytes.saturating_add(kv_per_layer);
                    if used.saturating_add(layer_cost) > budget_for_layers {
                        break;
                    }
                    used = used.saturating_add(layer_cost);
                    gpu_layer_weights = gpu_layer_weights.saturating_add(layer_bytes);
                    fit_layers += 1;
                }
                if fit_layers == 0 {
                    moe_cpu_expert_layers.clear();
                    moe_cpu_expert_bytes = 0;
                }
                planned_ngl = i32::try_from(fit_layers).unwrap_or(i32::MAX);
                estimated_gpu_weight_bytes = gpu_layer_weights;
            }
        } else {
            // Dense model or full-fit MoE: preserve existing whole-layer split / full GPU offload.
            planned_ngl = plan_n_gpu_layers(plan, config, initial_avail_vram, mmproj_vram_bytes);
            estimated_gpu_weight_bytes = if planned_ngl < 0 {
                gpu_weight_bytes
            } else if planned_ngl == 0 {
                0
            } else {
                non_expert_layer_bytes
                    .iter()
                    .zip(&routed_expert_bytes)
                    .rev()
                    .take(planned_ngl as usize)
                    .fold(0u64, |acc, (&non_exp, &exp)| {
                        acc.saturating_add(non_exp).saturating_add(exp)
                    })
            };
        }

        Self {
            planned_ngl,
            n_layers,
            mmproj_vram_bytes,
            ple_cpu_bytes,
            place_ple_on_cpu,
            allow_retry: config.n_gpu_layers < 0,
            all_moe_layers,
            moe_cpu_expert_layers,
            moe_cpu_expert_bytes,
            estimated_gpu_weight_bytes,
        }
    }

    /// Count the actual GGUF tensor bytes on the CPU for this placement.
    /// A retry can move whole blocks or only routed experts onto the host.
    #[cfg(any(feature = "llama", test))]
    fn cpu_offload_bytes(
        &self,
        plan: &crate::loader::GgufMetadataPlan,
        ngl: i32,
        moe_cpu_layers: usize,
    ) -> u64 {
        let first_gpu = self.n_layers.saturating_sub(usize::try_from(ngl).unwrap_or(usize::MAX));
        let experts = &self.all_moe_layers[..moe_cpu_layers.min(self.all_moe_layers.len())];
        plan.tensors.iter().filter(|t| {
            if is_ple_embedding_tensor(&t.llama_name) {
                return self.place_ple_on_cpu || ngl == 0;
            }
            if let Some(layer) = crate::loader::parse_gguf_block_index(&t.llama_name) {
                return layer < first_gpu || (routed_moe_expert_block_index(&t.llama_name).is_some()
                    && experts.binary_search(&layer).is_ok());
            }
            // Input embedding and output head stay on the host in a partial split.
            ngl >= 0 && (ngl as usize) <= self.n_layers
        }).fold(0u64, |n, t| n.saturating_add(t.nbytes))
    }

    #[cfg(feature = "llama")]
    fn admit_llm_attempt(
        &self,
        plan: &crate::loader::GgufMetadataPlan,
        ngl: i32,
        moe_cpu_layers: usize,
        borrowed_ple: u64,
    ) -> Result<(), EngineError> {
        if cfg!(target_os = "linux") {
            let cpu = self.cpu_offload_bytes(plan, ngl, moe_cpu_layers)
                .saturating_sub(borrowed_ple.min(self.ple_cpu_bytes));
            let host = varena::ledger::host::budget();
            executor_api::admit_llm_offload(cpu, 0, host.room().min(varena::ledger::host::admission(&host)))?;
        }
        Ok(())
    }

    /// Build the routed-expert CPU override regex for a retry attempt (`None` on CPU-only or
    /// when `moe_cpu_layers == 0`).
    pub fn moe_override_pattern_for_attempt(
        &self,
        attempt_ngl: i32,
        moe_cpu_layers: usize,
    ) -> Option<String> {
        if attempt_ngl == 0 {
            return None;
        }
        build_moe_expert_cpu_override_pattern(
            &self.all_moe_layers[..moe_cpu_layers.min(self.all_moe_layers.len())],
        )
    }

    /// Build the per-attempt [`EngineConfig`], lifting `n_batch`/`n_ubatch` on attempt 0 when
    /// weights are host-resident and VRAM scratch headroom allows.
    pub fn attempt_config(
        &self,
        base: &EngineConfig,
        attempt: usize,
        attempt_ngl: i32,
        has_moe_override: bool,
        initial_avail_vram: Option<u64>,
        plan: &crate::loader::GgufMetadataPlan,
    ) -> EngineConfig {
        let mut cfg = base.clone();
        cfg.n_gpu_layers = attempt_ngl;
        let has_host_weights = has_moe_override
            || self.place_ple_on_cpu
            || (attempt_ngl >= 0 && (attempt_ngl as usize) < self.n_layers);
        if attempt == 0 {
            let (eff_batch, eff_ubatch) = resolve_effective_batch_sizes(
                &cfg,
                has_host_weights,
                initial_avail_vram,
                plan,
                self,
            );
            cfg.n_batch = eff_batch;
            cfg.n_ubatch = eff_ubatch;
        }
        cfg
    }

    /// Advance `(n_gpu_layers, moe_cpu_expert_layer_count)` after a GPU OOM during model/context
    /// init. For MoE models with GPU-resident routed experts remaining, offloads more routed-expert
    /// layers to CPU first before dropping whole layers from GPU.
    pub fn resolve_retry(
        &self,
        attempt: usize,
        attempted_ngl: i32,
        attempted_moe_cpu_layers: usize,
        plan: &crate::loader::GgufMetadataPlan,
        config: &EngineConfig,
        current_free_vram: Option<u64>,
    ) -> Option<(i32, usize)> {
        if attempt + 1 >= MAX_GPU_LOAD_ATTEMPTS {
            return None;
        }
        // Guarantee the final retry always gets a clean CPU fallback (`0`) even on MoE models.
        if attempt + 2 == MAX_GPU_LOAD_ATTEMPTS {
            return (attempted_ngl != 0).then_some((0, 0));
        }
        let total_moe = self.all_moe_layers.len();
        if attempted_ngl != 0 && total_moe > 0 && attempted_moe_cpu_layers < total_moe {
            let remaining = total_moe - attempted_moe_cpu_layers;
            // First MoE OOM halves remaining GPU-resident experts; next MoE OOM offloads all
            // routed experts to CPU so subsequent retries can step down whole layers cleanly.
            let next_moe = if attempt == 0 && remaining > 1 {
                (attempted_moe_cpu_layers + remaining.div_ceil(2)).min(total_moe)
            } else {
                total_moe
            };
            return Some((attempted_ngl, next_moe));
        }
        let next_ngl =
            self.resolve_retry_ngl(attempt, attempted_ngl, plan, config, current_free_vram)?;
        let next_moe = if next_ngl == 0 {
            0
        } else {
            attempted_moe_cpu_layers
        };
        Some((next_ngl, next_moe))
    }

    pub fn resolve_retry_ngl(
        &self,
        attempt: usize,
        attempted_ngl: i32,
        plan: &crate::loader::GgufMetadataPlan,
        config: &EngineConfig,
        current_free_vram: Option<u64>,
    ) -> Option<i32> {
        if attempt + 1 >= MAX_GPU_LOAD_ATTEMPTS {
            return None;
        }
        let mut next_ngl = next_fallback_n_gpu_layers(attempted_ngl, self.n_layers)?;
        if let Some(free_vram) = current_free_vram {
            let free_fit =
                plan_n_gpu_layers(plan, config, Some(free_vram), self.mmproj_vram_bytes);
            if free_fit >= 0 && free_fit < next_ngl {
                next_ngl = free_fit;
            }
        }
        // Guarantee the final retry always gets a clean CPU fallback (`0`) even on deep
        // 64+ layer models.
        if attempt + 2 == MAX_GPU_LOAD_ATTEMPTS && next_ngl > 0 {
            next_ngl = 0;
        }
        Some(next_ngl)
    }
}

/// Compute the dynamic upper bound on `n_ctx` growth given the loaded model's metadata
/// `context_length` (`model_train_n_ctx`), an optional per-request explicit `n_ctx`, the estimated
/// F16 KV-cache size per 4096 tokens (`kv_bytes_at_4k`), live available GPU VRAM, and the current
/// context length (whose KV cache is freed before reallocation).
///
/// - When live VRAM is known (`Some(avail)`), strictly honors live VRAM headroom (computing the
///   fitting context in 2048-token steps without inflating back to 32K on tight cards, keeping
///   only a minimal `min(2048, model_cap)` floor).
/// - When live VRAM is unavailable (`None`, e.g. CPU-only), keeps [`AUTO_MAX_N_CTX`] (`32768`) as
///   the default auto cap and honors explicit per-request `n_ctx` up to `model_cap`.
pub fn dynamic_max_n_ctx(
    model_train_n_ctx: Option<u32>,
    explicit_n_ctx: Option<u32>,
    kv_bytes_at_4k: u64,
    available_vram_bytes: Option<u64>,
    current_n_ctx: u32,
) -> u32 {
    let model_cap = model_train_n_ctx
        .filter(|&n| n > 0)
        .map_or(MAX_EXPLICIT_N_CTX, |t| t.min(MAX_EXPLICIT_N_CTX));
    let Some(avail) = available_vram_bytes else {
        let safe_floor = AUTO_MAX_N_CTX.min(model_cap);
        let requested = explicit_n_ctx.unwrap_or(0).min(model_cap);
        return safe_floor.max(requested);
    };

    let kv_per_4k = kv_bytes_at_4k.max(128 * 1024 * 1024);
    let current_kv = if current_n_ctx > 0 {
        u64::from(current_n_ctx)
            .saturating_mul(kv_per_4k)
            .div_ceil(4096)
    } else {
        0
    };
    let kv_budget = avail
        .saturating_add(current_kv)
        .saturating_sub(DEFAULT_COMPUTE_SCRATCH_RESERVE_BYTES);
    let min_floor = 2048u32.min(model_cap);
    let raw_tokens = (u128::from(kv_budget) * 4096) / u128::from(kv_per_4k);
    let vram_max_ctx = ((raw_tokens / 2048) * 2048).min(u128::from(model_cap)) as u32;
    vram_max_ctx.max(min_floor).min(model_cap)
}

/// Compute a grown `n_ctx` when a request's required token count (`prompt + max_tokens`, or
/// explicit `n_ctx`) exceeds `current_n_ctx`, rounded to a clean 2048-token bucket and clamped
/// to `min(model_train_n_ctx, hard_cap)`.
///
/// Returns `None` when `current_n_ctx` already satisfies `needed_tokens` or is already at cap.
pub fn compute_grown_n_ctx(
    current_n_ctx: u32,
    needed_tokens: usize,
    model_train_n_ctx: Option<u32>,
    hard_cap: u32,
) -> Option<u32> {
    let cap = model_train_n_ctx
        .filter(|&n| n > 0)
        .map_or(hard_cap, |t| t.min(hard_cap))
        .max(current_n_ctx);
    if needed_tokens <= current_n_ctx as usize || current_n_ctx >= cap {
        return None;
    }
    let desired = u32::try_from(needed_tokens).unwrap_or(cap).min(cap);
    let bucket = desired.next_multiple_of(2048).min(cap);
    (bucket > current_n_ctx).then_some(bucket)
}

/// Errors returned by the `libllama` inference engine.
#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    // Never classify a placement refusal as a corrupt GGUF (ModelLoad).
    #[error("{0}")]
    InsufficientHostRam(#[from] executor_api::LlmHostShortfall),
    #[error("loader error: {0}")]
    Loader(#[from] crate::loader::LoadError),
    #[error("model load failed: {0}")]
    ModelLoad(String),
    #[error("context initialization failed: {0}")]
    ContextInit(String),
    #[error("tokenization failed: {0}")]
    Tokenize(String),
    #[error("prompt length ({prompt_tokens} tokens) exceeds context window ({n_ctx} tokens)")]
    ContextExceeded { prompt_tokens: usize, n_ctx: u32 },
    #[error("llama_decode failed during {phase} with code {code}")]
    DecodeFailed { code: i32, phase: &'static str },
    #[error("detokenization failed for token {token}: {detail}")]
    Detokenize { token: i32, detail: String },
    #[error("hidden-state extraction failed: {0}")]
    HiddenState(String),
    #[error("multimodal vision error: {0}")]
    Vision(#[from] crate::vision::VisionError),
    #[error("stream callback I/O error: {0}")]
    StreamIo(#[from] std::io::Error),
}

/// Phase timings and weight-transfer throughput for loading a model + initializing its context.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LoadTimings {
    /// Time spent building `GgufMetadataPlan` from a TensorFS checkpoint (0.0 for raw `.gguf`).
    pub metadata_plan_ms: f64,
    /// Cumulative time reading TensorFS shards into host staging (`None` for raw `.gguf`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub disk_to_host_ms: Option<f64>,
    /// Cumulative time copying tensor bytes into device buffers (`None` for raw `.gguf`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub host_to_device_ms: Option<f64>,
    /// Wall time of `llama_model_init_from_user` or `llama_model_load_from_file`.
    pub model_load_ms: f64,
    /// Wall time of `llama_init_from_model` (KV cache + compute scratch allocation).
    pub context_init_ms: f64,
    /// Total model weight bytes loaded.
    pub weight_bytes_loaded: u64,
    /// Effective model-load throughput in GB/s (`weight_bytes_loaded / (model_load_ms / 1000) / 1e9`).
    pub load_gbps: f64,
}

/// Telemetry from a completed (or cancelled) generation call.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GenerationStats {
    pub prompt_tokens: u32,
    pub generated_tokens: u32,
    pub decode_steps: u32,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub ttft_ms: f64,
    pub total_ms: f64,
    pub prompt_tok_per_s: f64,
    pub decode_tok_per_s: f64,
    pub finish_reason: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory_breakdown: Option<MemoryBreakdown>,
}

/// Complete output of a generation call.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GenerationOutput {
    pub text: String,
    pub tokens: Vec<i32>,
    pub stats: GenerationStats,
}

/// Resolve the logical CUDA device ordinal given Engine's `devices` string (e.g. `"0"`,
/// `"cuda:1"`, `"1,2"`, `"GPU-..."`, `""`) and an optional `CUDA_VISIBLE_DEVICES` mask.
pub fn resolve_cuda_device_ordinal(devices: &str, cuda_visible_devices: Option<&str>) -> i32 {
    let token = devices
        .split(',')
        .map(str::trim)
        .find(|s| !s.is_empty())
        .map(|s| s.strip_prefix("cuda:").unwrap_or(s))
        .unwrap_or("");
    if token.is_empty() {
        return 0;
    }

    if let Some(cvd) = cuda_visible_devices {
        let visible: Vec<&str> = cvd
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if !visible.is_empty() {
            if let Some(pos) = visible.iter().position(|&v| v == token) {
                return pos as i32;
            }
            if let Ok(idx) = token.parse::<i32>()
                && idx >= 0
                && (idx as usize) < visible.len()
            {
                return idx;
            }
            return 0;
        }
    }

    token.parse::<i32>().ok().filter(|&d| d >= 0).unwrap_or(0)
}

/// Parse the first logical CUDA device ordinal from Engine's `devices` string (e.g. `"0"`,
/// `"cuda:1"`, `"1,2"`, `""`), accounting for `CUDA_VISIBLE_DEVICES` isolation.
pub fn parse_first_device(devices: &str) -> i32 {
    let cvd = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    resolve_cuda_device_ordinal(devices, cvd.as_deref())
}

/// Read peak host resident set size (`VmHWM`) in bytes from `/proc/self/status` on Linux.
pub fn peak_host_rss_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        parse_proc_status_vm_hwm_bytes(&status)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Read current host resident set size (`VmRSS`) in bytes from `/proc/self/status` on Linux.
pub fn current_host_rss_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        parse_proc_status_field_bytes(&status, "VmRSS:")
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Parse `VmHWM:` from Linux `/proc/self/status` contents into bytes.
pub fn parse_proc_status_vm_hwm_bytes(status: &str) -> Option<u64> {
    parse_proc_status_field_bytes(status, "VmHWM:")
}

/// Parse `VmRSS:` from Linux `/proc/self/status` contents into bytes.
pub fn parse_proc_status_vm_rss_bytes(status: &str) -> Option<u64> {
    parse_proc_status_field_bytes(status, "VmRSS:")
}

fn parse_proc_status_field_bytes(status: &str, prefix: &str) -> Option<u64> {
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix(prefix) {
            let mut parts = rest.split_whitespace();
            let val: u64 = parts.next()?.parse().ok()?;
            let unit = parts.next().unwrap_or("kB");
            return match unit {
                "kB" | "KB" => val.checked_mul(1024),
                "mB" | "MB" => val.checked_mul(1024 * 1024),
                "B" => Some(val),
                _ => None,
            };
        }
    }
    None
}

/// Incremental UTF-8 decoder and stop-sequence holdback buffer for token-by-token streaming.
///
/// Guarantees:
/// - Multi-byte UTF-8 sequences split across consecutive BPE tokens are buffered until complete
///   and never emit spurious replacement characters mid-stream.
/// - When stop sequences are configured, up to `max_stop_len - 1` trailing bytes are held back so
///   a stop sequence (or partial prefix of one) is never prematurely flushed to the client.
pub struct StopStreamBuffer {
    stops: Vec<String>,
    holdback_bytes: usize,
    pending_bytes: Vec<u8>,
    pending_text: String,
    stopped: bool,
}

impl StopStreamBuffer {
    pub fn new(stops: &[String]) -> Self {
        let filtered: Vec<String> = stops
            .iter()
            .filter(|s| !s.is_empty())
            .cloned()
            .collect();
        let max_len = filtered.iter().map(String::len).max().unwrap_or(0);
        Self {
            stops: filtered,
            holdback_bytes: max_len.saturating_sub(1),
            pending_bytes: Vec::new(),
            pending_text: String::new(),
            stopped: false,
        }
    }

    /// Feed raw bytes from one decoded token piece.
    ///
    /// Returns `(delta_to_emit, matched_stop)`. Once `matched_stop` is `true`, subsequent calls
    /// return `(String::new(), true)`.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> (String, bool) {
        if self.stopped {
            return (String::new(), true);
        }
        self.pending_bytes.extend_from_slice(bytes);
        self.drain_valid_utf8();

        if let Some(pos) = self.earliest_stop_pos() {
            let emitted = self.pending_text[..pos].to_owned();
            self.pending_text.clear();
            self.pending_bytes.clear();
            self.stopped = true;
            return (emitted, true);
        }

        if self.pending_text.len() <= self.holdback_bytes {
            return (String::new(), false);
        }

        let target = self.pending_text.len() - self.holdback_bytes;
        let split_at = floor_char_boundary(&self.pending_text, target);
        if split_at == 0 {
            return (String::new(), false);
        }
        let emitted: String = self.pending_text.drain(..split_at).collect();
        (emitted, false)
    }

    /// Flush any remaining buffered bytes/text at end-of-generation (EOG, max_tokens, or cancel).
    pub fn finish(&mut self) -> String {
        if self.stopped {
            return String::new();
        }
        if !self.pending_bytes.is_empty() {
            let tail = String::from_utf8_lossy(&self.pending_bytes);
            self.pending_text.push_str(&tail);
            self.pending_bytes.clear();
        }
        if let Some(pos) = self.earliest_stop_pos() {
            self.pending_text.truncate(pos);
            self.stopped = true;
        }
        std::mem::take(&mut self.pending_text)
    }

    fn earliest_stop_pos(&self) -> Option<usize> {
        self.stops
            .iter()
            .filter_map(|stop| self.pending_text.find(stop.as_str()))
            .min()
    }

    fn drain_valid_utf8(&mut self) {
        loop {
            match std::str::from_utf8(&self.pending_bytes) {
                Ok(valid) => {
                    self.pending_text.push_str(valid);
                    self.pending_bytes.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        let prefix = std::str::from_utf8(&self.pending_bytes[..valid_up_to])
                            .expect("valid_up_to guaranteed by Utf8Error");
                        self.pending_text.push_str(prefix);
                        self.pending_bytes.drain(..valid_up_to);
                    }
                    match err.error_len() {
                        Some(bad_len) => {
                            self.pending_text.push('\u{FFFD}');
                            self.pending_bytes.drain(..bad_len);
                        }
                        // Incomplete multi-byte sequence at tail; wait for next token.
                        None => break,
                    }
                }
            }
        }
    }
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

// --------------------------------------------------------------------------- thinking & JSON extraction

/// Thought and answer components extracted from a reasoning-model response (`<think>...</think>`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitThinking<'a> {
    pub thought: &'a str,
    pub answer: &'a str,
}

/// Split a reasoning decode (such as Qwen3.5/Qwen4 `<think>...</think>` or Gemma-4
/// `<|channel>thought...<channel|>`) into its reasoning trace and final answer.
///
/// Exact parity with `qwen-image-2/qwen_image_2/rewriter.py::split` (`pe_core.split_thinking`):
/// - When `</think>` is present (including when the chat template already opened `<think>` in the
///   prompt), everything before the first `</think>` (minus any leading `<think>`) is `thought`
///   and everything after it is `answer`.
/// - When `<think>` is present with no closing `</think>`, the token budget expired mid-thought
///   and `answer` is empty.
/// - Same semantics for Gemma-4 `<|channel>thought...<channel|>`.
/// - Otherwise `thought` is empty and the trimmed input is `answer`.
pub fn split_thinking(text: &str) -> SplitThinking<'_> {
    if let Some((before, after)) = text.split_once("</think>") {
        let thought = match before.split_once("<think>") {
            Some((_, inner)) => inner.trim(),
            None => before.trim(),
        };
        return SplitThinking {
            thought,
            answer: after.trim(),
        };
    }
    if let Some((before, after)) = text.split_once("<channel|>") {
        let thought = match before.split_once("<|channel>thought") {
            Some((_, inner)) => inner.trim(),
            None => match before.split_once("<|channel>") {
                Some((_, inner)) => inner.trim(),
                None => before.trim(),
            },
        };
        return SplitThinking {
            thought,
            answer: after.trim(),
        };
    }
    if let Some((_, inner)) = text.split_once("<think>") {
        return SplitThinking {
            thought: inner.trim(),
            answer: "",
        };
    }
    if let Some((_, inner)) = text.split_once("<|channel>thought") {
        return SplitThinking {
            thought: inner.trim(),
            answer: "",
        };
    }
    SplitThinking {
        thought: "",
        answer: text.trim(),
    }
}

/// Strip any `<think>...</think>` reasoning prefix and return the trimmed answer slice.
pub fn strip_thinking(text: &str) -> &str {
    split_thinking(text).answer
}

/// Extract every balanced top-level `{...}` span from `text`, ignoring braces inside JSON string
/// literals (exact parity with `qwen-image-2/qwen_image_2/rewriter.py::_spans`).
pub fn extract_balanced_json_objects(text: &str) -> Vec<&str> {
    let mut spans = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    let mut in_string = false;
    let mut escaped = false;

    for (idx, ch) in text.char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' if depth > 0 => in_string = true,
            '{' => {
                if depth == 0 {
                    start = idx;
                }
                depth += 1;
            }
            '}' if depth > 0 => {
                depth -= 1;
                if depth == 0 {
                    spans.push(&text[start..idx + ch.len_utf8()]);
                }
            }
            _ => {}
        }
    }
    spans
}

/// Strip `<think>...</think>` and parse the last valid balanced top-level JSON object in the
/// answer.
pub fn extract_last_json_object(text: &str) -> Option<serde_json::Value> {
    let answer = strip_thinking(text);
    for span in extract_balanced_json_objects(answer).into_iter().rev() {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(span)
            && val.is_object()
        {
            return Some(val);
        }
    }
    None
}

/// Strip `<think>...</think>` and return the last valid JSON object in the answer containing any
/// of `required_any_keys` (e.g. `&["rewritten_prompt", "rewrited_prompt"]` for Qwen-Image-2).
pub fn extract_json_object_with_key(
    text: &str,
    required_any_keys: &[&str],
) -> Option<serde_json::Value> {
    let answer = strip_thinking(text);
    for span in extract_balanced_json_objects(answer).into_iter().rev() {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(span)
            && let Some(obj) = val.as_object()
            && required_any_keys.iter().any(|k| obj.contains_key(*k))
        {
            return Some(val);
        }
    }
    None
}

// --------------------------------------------------------------------------- sampler plan

/// `llama.cpp`'s `LLAMA_DEFAULT_SEED` sentinel (`0xFFFF_FFFF`) means "draw a random seed".
pub const LLAMA_RANDOM_SEED_SENTINEL: u32 = u32::MAX;

/// Temperatures strictly below this threshold collapse to deterministic greedy decoding so tiny
/// positive values / denormals (e.g. `1e-40`) cannot overflow `logit / temp` to ±inf (LE-10).
pub const GREEDY_TEMPERATURE_THRESHOLD: f32 = 1e-3;

/// Remap `0xFFFF_FFFF` (`LLAMA_DEFAULT_SEED`) to `0xFFFF_FFFE` so `llama_sampler_init_dist`
/// never silently switches to non-reproducible random seeding (LE-10).
pub const fn sanitize_llm_seed(seed: u32) -> u32 {
    if seed == LLAMA_RANDOM_SEED_SENTINEL {
        LLAMA_RANDOM_SEED_SENTINEL - 1
    } else {
        seed
    }
}

/// Deterministically fold a `u64` seed (including 53-bit Calcifer seeds) into a `u32` seed
/// safe for `llama_sampler_init_dist`, mapping `0xFFFF_FFFF` to `0xFFFF_FFFE` (LE-10).
pub const fn llm_seed(seed: u64) -> u32 {
    let folded = if seed <= u32::MAX as u64 {
        seed as u32
    } else {
        (seed as u32) ^ ((seed >> 32) as u32)
    };
    sanitize_llm_seed(folded)
}

/// Ordered sampler step planned for `llama_sampler_chain_add` (pure-Rust testable without
/// `libllama`).
#[derive(Clone, Debug, PartialEq)]
pub enum SamplerStep {
    /// Repetition / frequency / presence penalty (`llama_sampler_init_penalties`).
    Penalties {
        n_vocab: i32,
        penalty_last_n: i32,
        penalty_repeat: f32,
        penalty_freq: f32,
        penalty_present: f32,
    },
    /// GBNF grammar constraint (`llama_sampler_init_grammar`).
    Grammar {
        grammar: String,
        root: String,
    },
    /// Top-K truncation (`llama_sampler_init_top_k`).
    TopK(i32),
    /// Nucleus sampling (`llama_sampler_init_top_p`).
    TopP { p: f32, min_keep: usize },
    /// Temperature scaling (`llama_sampler_init_temp`).
    Temp(f32),
    /// Categorical draw (`llama_sampler_init_dist`).
    Dist { seed: u32 },
    /// Deterministic argmax (`llama_sampler_init_greedy`).
    Greedy,
}

/// Build the ordered `llama_sampler` chain plan for a generation request.
///
/// Key invariants:
/// - `presence_penalty` (when `Some(p)` with `p != 0.0`) is placed FIRST with
///   `penalty_last_n = n_ctx` (never `-1`, which `llama.cpp b12466` clamps to `0` and disables!),
///   and applies to BOTH greedy decoding (`flux.3-klein` upsampler `temperature = 0.0`,
///   `presence_penalty = 1.5`) and stochastic decoding (`qwen-image-2` PE-T2I `temperature = 1.0`,
///   `top_p = 0.95`, `top_k = 20`, `presence_penalty = 1.5`).
pub fn build_sampler_plan(
    temperature: f32,
    top_p: f32,
    top_k: Option<i32>,
    presence_penalty: Option<f32>,
    seed: u32,
    n_vocab: i32,
    n_ctx: u32,
) -> Result<Vec<SamplerStep>, EngineError> {
    build_sampler_plan_with_grammar(
        temperature,
        top_p,
        top_k,
        presence_penalty,
        seed,
        n_vocab,
        n_ctx,
        None,
    )
}

/// Build the ordered `llama_sampler` chain plan with an optional GBNF grammar constraint.
///
/// When `grammar` is `Some(g)`, [`SamplerStep::Grammar`] is placed before top-k / top-p / temp /
/// dist / greedy so logit masking strictly restricts every downstream sampler to grammar-valid
/// tokens.
#[allow(clippy::too_many_arguments)]
pub fn build_sampler_plan_with_grammar(
    temperature: f32,
    top_p: f32,
    top_k: Option<i32>,
    presence_penalty: Option<f32>,
    seed: u32,
    n_vocab: i32,
    n_ctx: u32,
    grammar: Option<&str>,
) -> Result<Vec<SamplerStep>, EngineError> {
    if !temperature.is_finite() || temperature < 0.0 {
        return Err(EngineError::ContextInit(format!(
            "invalid temperature {temperature} (must be finite and >= 0)"
        )));
    }
    if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
        return Err(EngineError::ContextInit(format!(
            "invalid top_p {top_p} (must be in (0, 1])"
        )));
    }
    if let Some(k) = top_k
        && k < 0
    {
        return Err(EngineError::ContextInit(format!(
            "invalid top_k {k} (must be >= 0)"
        )));
    }
    if let Some(p) = presence_penalty
        && !p.is_finite()
    {
        return Err(EngineError::ContextInit(format!(
            "invalid presence_penalty {p} (must be finite)"
        )));
    }
    if let Some(g) = grammar {
        if g.trim().is_empty() {
            return Err(EngineError::ContextInit(
                "grammar must not be empty".into(),
            ));
        }
        if g.contains('\0') {
            return Err(EngineError::ContextInit(
                "grammar must not contain interior NUL bytes".into(),
            ));
        }
    }

    let mut steps = Vec::with_capacity(6);
    if let Some(p) = presence_penalty
        && p != 0.0
    {
        if n_vocab <= 0 || n_ctx == 0 {
            return Err(EngineError::ContextInit(format!(
                "presence_penalty requires positive n_vocab ({n_vocab}) and n_ctx ({n_ctx})"
            )));
        }
        let last_n = i32::try_from(n_ctx).unwrap_or(i32::MAX);
        steps.push(SamplerStep::Penalties {
            n_vocab,
            penalty_last_n: last_n,
            penalty_repeat: 1.0,
            penalty_freq: 0.0,
            penalty_present: p,
        });
    }

    if let Some(g) = grammar {
        steps.push(SamplerStep::Grammar {
            grammar: g.to_owned(),
            root: crate::json_schema::ROOT_RULE.to_owned(),
        });
    }

    if temperature < GREEDY_TEMPERATURE_THRESHOLD {
        steps.push(SamplerStep::Greedy);
    } else {
        if let Some(k) = top_k
            && k > 0
        {
            steps.push(SamplerStep::TopK(k));
        }
        if top_p < 1.0 {
            steps.push(SamplerStep::TopP { p: top_p, min_keep: 1 });
        }
        steps.push(SamplerStep::Temp(temperature));
        steps.push(SamplerStep::Dist {
            seed: sanitize_llm_seed(seed),
        });
    }
    Ok(steps)
}

// --------------------------------------------------------------------------- right-padding & position_ids

/// Right-padding and custom `position_ids` policy for hidden-state extraction.
///
/// Supports `flux.3-klein`'s exact requirement: right-pad to
/// `min(ceil(real_len / 80) * 80, 4096)` with `position_ids = 1` on padded positions
/// (`attention_mask == 0`), returning all `S_pad` tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RightPadConfig {
    /// Pad length upward to the next multiple of `pad_multiple` (must be `>= 1`).
    pub pad_multiple: usize,
    /// Maximum sequence length cap (truncates real tokens first if longer, and caps padded length).
    pub max_length: usize,
    /// Explicit `position_ids` assigned to padded positions (`attention_mask == 0`).
    pub pad_position_id: i32,
    /// Optional explicit pad token ID; when `None`, resolves `llama_vocab_pad(vocab)` (falling
    /// back to `llama_vocab_eos(vocab)`).
    #[serde(default)]
    pub pad_token_id: Option<i32>,
}

impl RightPadConfig {
    /// Exact `flux.3-klein` (`Flux3TextEncoderStep`) right-padding preset:
    /// `pad_multiple = 80`, `max_length = 4096`, `pad_position_id = 1`.
    pub const fn flux3_klein() -> Self {
        Self {
            pad_multiple: 80,
            max_length: 4096,
            pad_position_id: 1,
            pad_token_id: None,
        }
    }

    pub fn validate(&self) -> Result<(), EngineError> {
        if self.pad_multiple == 0 {
            return Err(EngineError::HiddenState(
                "pad_multiple must be >= 1".into(),
            ));
        }
        if self.max_length == 0 {
            return Err(EngineError::HiddenState(
                "right-pad max_length must be >= 1".into(),
            ));
        }
        Ok(())
    }
}

/// Right-padded token sequence with explicit `position_ids` and binary `attention_mask`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PaddedTokenBatch {
    /// Padded token IDs of length `padded_len` (`real_tokens` followed by `pad_token_id`).
    pub tokens: Vec<i32>,
    /// Per-token `position_ids` of length `padded_len`: `0..real_len` on real positions,
    /// `pad_position_id` on padded positions.
    pub position_ids: Vec<i32>,
    /// Binary attention mask of length `padded_len`: `1` on real tokens, `0` on padded positions.
    pub attention_mask: Vec<u8>,
    /// Number of real (non-pad) tokens after truncation to `max_length`.
    pub real_len: usize,
    /// Final padded sequence length `min(ceil(real_len / pad_multiple) * pad_multiple, max_length)`.
    pub padded_len: usize,
}

/// Right-pad `tokens` to `min(ceil(real_len / cfg.pad_multiple) * cfg.pad_multiple, cfg.max_length)`
/// with `position_ids = 0..real_len` on real tokens and `cfg.pad_position_id` on padded positions.
pub fn build_right_padded_batch(
    tokens: &[i32],
    pad_token_id: i32,
    cfg: RightPadConfig,
) -> Result<PaddedTokenBatch, EngineError> {
    cfg.validate()?;
    if tokens.is_empty() {
        return Err(EngineError::HiddenState(
            "cannot right-pad an empty token sequence".into(),
        ));
    }
    let real_len = tokens.len().min(cfg.max_length);
    let real_len_i32 = i32::try_from(real_len).map_err(|_| {
        EngineError::HiddenState(format!("real_len {real_len} exceeds i32::MAX"))
    })?;
    let padded_len = real_len
        .div_ceil(cfg.pad_multiple)
        .saturating_mul(cfg.pad_multiple)
        .min(cfg.max_length);
    let pad_count = padded_len - real_len;

    let mut padded_tokens = Vec::with_capacity(padded_len);
    padded_tokens.extend_from_slice(&tokens[..real_len]);
    padded_tokens.extend(std::iter::repeat_n(pad_token_id, pad_count));

    let mut position_ids = Vec::with_capacity(padded_len);
    position_ids.extend(0..real_len_i32);
    position_ids.extend(std::iter::repeat_n(cfg.pad_position_id, pad_count));

    let mut attention_mask = Vec::with_capacity(padded_len);
    attention_mask.extend(std::iter::repeat_n(1u8, real_len));
    attention_mask.extend(std::iter::repeat_n(0u8, pad_count));

    Ok(PaddedTokenBatch {
        tokens: padded_tokens,
        position_ids,
        attention_mask,
        real_len,
        padded_len,
    })
}

/// Planned text-only hidden-state decode batch produced from tokenized input + [`HiddenStateSpec`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextHiddenStateBatchPlan {
    /// Exact token IDs fed to `llama_decode` (strictly `real_len` unpadded tokens when
    /// `spec.right_pad` is set).
    pub decode_tokens: Vec<i32>,
    /// Optional explicit `position_ids`. Always `None` when `spec.right_pad` is set so
    /// `llama_decode` uses `llama_batch_get_one` (safe for 4-plane M-RoPE Qwen3-VL).
    pub position_ids: Option<Vec<i32>>,
    /// Optional binary attention mask of length `padded_len` (`[1; real_len] + [0; pad_count]`).
    pub attention_mask: Option<Vec<u8>>,
    /// Number of real decoded tokens (`decode_tokens.len()`).
    pub real_len: usize,
    /// Output sequence length after post-decode zero-padding (`>= real_len`).
    pub padded_len: usize,
}

/// Plan text-only hidden-state prefill tokens, positions, and post-decode zero-padding.
///
/// When `spec.right_pad` is set, ONLY the `real_len` unpadded tokens are decoded with
/// `position_ids = None` (`llama_batch_get_one`, avoiding 4-plane M-RoPE `llama_batch_init`
/// under-allocation on Qwen3-VL), and extracted hidden states are subsequently zero-padded from
/// `real_len` to `padded_len` (`next_multiple_of(pad_multiple)` capped at `max_length`) while
/// preserving `attention_mask = [1; real_len] + [0; pad_count]`.
pub fn plan_text_hidden_state_batch(
    tokens: Vec<i32>,
    spec: &HiddenStateSpec,
    n_ctx: u32,
) -> Result<TextHiddenStateBatchPlan, EngineError> {
    if tokens.is_empty() {
        return Err(EngineError::HiddenState(
            "prompt tokenized to 0 tokens".into(),
        ));
    }
    if let Some(max_len) = spec.max_length
        && max_len == 0
    {
        return Err(EngineError::HiddenState(
            "max_length must be >= 1".into(),
        ));
    }
    let plan = if let Some(rp) = spec.right_pad {
        rp.validate()?;
        let max_len = spec.effective_max_length().unwrap_or(rp.max_length);
        let real_len = tokens.len().min(max_len);
        let padded_len = real_len
            .div_ceil(rp.pad_multiple)
            .saturating_mul(rp.pad_multiple)
            .min(max_len);
        let pad_count = padded_len - real_len;
        let mut attn_mask = Vec::with_capacity(padded_len);
        attn_mask.extend(std::iter::repeat_n(1u8, real_len));
        attn_mask.extend(std::iter::repeat_n(0u8, pad_count));
        TextHiddenStateBatchPlan {
            decode_tokens: tokens[..real_len].to_vec(),
            position_ids: None,
            attention_mask: Some(attn_mask),
            real_len,
            padded_len,
        }
    } else if let Some(ref custom_pos) = spec.position_ids {
        if custom_pos.len() != tokens.len() {
            return Err(EngineError::HiddenState(format!(
                "explicit position_ids length ({}) does not match tokenized prompt length ({})",
                custom_pos.len(),
                tokens.len()
            )));
        }
        let n = spec
            .max_length
            .map_or(tokens.len(), |max_len| tokens.len().min(max_len));
        TextHiddenStateBatchPlan {
            decode_tokens: tokens[..n].to_vec(),
            position_ids: Some(custom_pos[..n].to_vec()),
            attention_mask: None,
            real_len: n,
            padded_len: n,
        }
    } else {
        let mut tokens = tokens;
        if let Some(max_len) = spec.max_length
            && tokens.len() > max_len
        {
            tokens.truncate(max_len);
        }
        let n = tokens.len();
        TextHiddenStateBatchPlan {
            decode_tokens: tokens,
            position_ids: None,
            attention_mask: None,
            real_len: n,
            padded_len: n,
        }
    };
    if plan.decode_tokens.len() > n_ctx as usize {
        return Err(EngineError::ContextExceeded {
            prompt_tokens: plan.decode_tokens.len(),
            n_ctx,
        });
    }
    Ok(plan)
}

// --------------------------------------------------------------------------- Gemma 4 / LTX-2 packing

/// Gemma 4 12B transformer layer count (`l_out-0..47`).
pub const GEMMA4_12B_NUM_LAYERS: usize = 48;
/// Gemma 4 12B hidden dimension per layer.
pub const GEMMA4_12B_HIDDEN_DIM: usize = 3840;
/// Gemma 4 12B packed all-49-layer feature width (`(48 + 1) * 3840 = 188160`).
pub const GEMMA4_12B_PACKED_DIM: usize = (GEMMA4_12B_NUM_LAYERS + 1) * GEMMA4_12B_HIDDEN_DIM;
/// Default Diffusers `LTX2Pipeline` / `per_layer_masked_mean_norm` scale factor (`8.0`).
pub const LTX2_DEFAULT_NORM_SCALE_FACTOR: f32 = 8.0;
/// Default Diffusers `per_layer_masked_mean_norm` stability epsilon (`1e-6`).
pub const LTX2_DEFAULT_NORM_EPS: f32 = 1e-6;

/// Build the ordered all-layer capture targets for Gemma / LTX-2:
/// `[InputEmbeddings ("embd"), LayerOut(0) ("l_out-0"), ..., LayerOut(n_layers - 1)]`.
///
/// For Gemma 4 12B (`num_transformer_layers = 48`), returns all 49 targets (`embd` + `l_out-0..47`).
pub fn gemma4_all_layer_targets(num_transformer_layers: usize) -> Vec<HiddenStateTarget> {
    let mut targets = Vec::with_capacity(num_transformer_layers.saturating_add(1));
    targets.push(HiddenStateTarget::InputEmbeddings);
    for il in 0..num_transformer_layers {
        targets.push(HiddenStateTarget::LayerOut(il));
    }
    targets
}

/// Normalize and pack all Gemma hidden states (`embd` + `l_out-0..N-1`) matching Diffusers
/// `LTX2Pipeline._get_gemma_prompt_embeds` + `connectors.py::per_layer_masked_mean_norm`.
///
/// For each layer `l` independently over valid non-pad tokens (`valid_mask[t] == true`):
/// - `mean_l = sum(x[t, d, l]) / (valid_tokens * hidden_dim + eps)`
/// - `min_l  = min(x[t, d, l])`, `max_l = max(x[t, d, l])`
/// - `norm[t, d, l] = ((x[t, d, l] - mean_l) / (max_l - min_l + eps)) * scale_factor`
/// - Padded positions (`!valid_mask[t]`) are zeroed.
///
/// Packed output follows Diffusers `torch.stack(hidden_states, dim=-1).flatten(2, 3)` layout
/// `[seq_len, hidden_dim * num_layers]`: element `(t, d, l)` sits at
/// `(t * hidden_dim + d) * num_layers + l`.
pub fn normalize_and_pack_gemma_hidden_states(
    layers: &[&[f32]],
    seq_len: usize,
    hidden_dim: usize,
    valid_mask: &[bool],
    scale_factor: f32,
    eps: f32,
) -> Result<Vec<f32>, EngineError> {
    let num_layers = layers.len();
    if num_layers == 0 || seq_len == 0 || hidden_dim == 0 {
        return Err(EngineError::HiddenState(format!(
            "invalid Gemma hidden-state dimensions: layers={num_layers}, seq_len={seq_len}, hidden_dim={hidden_dim}"
        )));
    }
    if valid_mask.len() != seq_len {
        return Err(EngineError::HiddenState(format!(
            "valid_mask length ({}) must match seq_len ({seq_len})",
            valid_mask.len()
        )));
    }
    if !scale_factor.is_finite() || !eps.is_finite() || eps <= 0.0 {
        return Err(EngineError::HiddenState(format!(
            "invalid Gemma normalization parameters: scale_factor={scale_factor}, eps={eps} (eps must be finite and > 0)"
        )));
    }
    let valid_tokens = valid_mask.iter().filter(|&&v| v).count();
    if valid_tokens == 0 {
        return Err(EngineError::HiddenState(
            "valid_mask must contain at least one non-pad token".into(),
        ));
    }
    let layer_elems = seq_len.checked_mul(hidden_dim).ok_or_else(|| {
        EngineError::HiddenState("Gemma layer element count overflow".into())
    })?;
    for (idx, layer) in layers.iter().enumerate() {
        if layer.len() != layer_elems {
            return Err(EngineError::HiddenState(format!(
                "Gemma layer {idx} length ({}) does not match seq_len*hidden_dim ({layer_elems})",
                layer.len()
            )));
        }
    }
    let packed_dim = hidden_dim.checked_mul(num_layers).ok_or_else(|| {
        EngineError::HiddenState("Gemma packed_dim overflow".into())
    })?;
    let total_elems = seq_len.checked_mul(packed_dim).ok_or_else(|| {
        EngineError::HiddenState("Gemma packed element count overflow".into())
    })?;

    let valid_positions = (valid_tokens as f64) * (hidden_dim as f64) + f64::from(eps);
    let mut out = vec![0.0f32; total_elems];

    for (l, &layer) in layers.iter().enumerate() {
        let mut sum = 0.0f64;
        let mut x_min = f32::INFINITY;
        let mut x_max = f32::NEG_INFINITY;

        for (t, &is_valid) in valid_mask.iter().enumerate() {
            if !is_valid {
                continue;
            }
            let row = &layer[t * hidden_dim..(t + 1) * hidden_dim];
            for &v in row {
                sum += f64::from(v);
                if v < x_min {
                    x_min = v;
                }
                if v > x_max {
                    x_max = v;
                }
            }
        }

        let mean = (sum / valid_positions) as f32;
        let denom = (x_max - x_min) + eps;

        for (t, &is_valid) in valid_mask.iter().enumerate() {
            if !is_valid {
                continue;
            }
            let row = &layer[t * hidden_dim..(t + 1) * hidden_dim];
            let token_base = t * packed_dim;
            for (d, &v) in row.iter().enumerate() {
                out[token_base + d * num_layers + l] = ((v - mean) / denom) * scale_factor;
            }
        }
    }

    Ok(out)
}

/// Pack all Gemma hidden states (`[seq_len, hidden_dim, num_layers].flatten(2, 3)`) without
/// mean/range normalization (matching Diffusers `LTX2Pipeline._get_gemma_prompt_embeds` when
/// `LTX2TextConnectors` performs `per_token_rms_norm` downstream).
pub fn pack_gemma_hidden_states_raw(
    layers: &[&[f32]],
    seq_len: usize,
    hidden_dim: usize,
) -> Result<Vec<f32>, EngineError> {
    let num_layers = layers.len();
    if num_layers == 0 || seq_len == 0 || hidden_dim == 0 {
        return Err(EngineError::HiddenState(format!(
            "invalid Gemma hidden-state dimensions: layers={num_layers}, seq_len={seq_len}, hidden_dim={hidden_dim}"
        )));
    }
    let layer_elems = seq_len.checked_mul(hidden_dim).ok_or_else(|| {
        EngineError::HiddenState("Gemma layer element count overflow".into())
    })?;
    for (idx, layer) in layers.iter().enumerate() {
        if layer.len() != layer_elems {
            return Err(EngineError::HiddenState(format!(
                "Gemma layer {idx} length ({}) does not match seq_len*hidden_dim ({layer_elems})",
                layer.len()
            )));
        }
    }
    let packed_dim = hidden_dim.checked_mul(num_layers).ok_or_else(|| {
        EngineError::HiddenState("Gemma packed_dim overflow".into())
    })?;
    let total_elems = seq_len.checked_mul(packed_dim).ok_or_else(|| {
        EngineError::HiddenState("Gemma packed element count overflow".into())
    })?;

    let mut out = vec![0.0f32; total_elems];
    for (l, &layer) in layers.iter().enumerate() {
        for t in 0..seq_len {
            let row = &layer[t * hidden_dim..(t + 1) * hidden_dim];
            let token_base = t * packed_dim;
            for (d, &v) in row.iter().enumerate() {
                out[token_base + d * num_layers + l] = v;
            }
        }
    }
    Ok(out)
}

// --------------------------------------------------------------------------- intermediate hidden states

/// Output element dtype for extracted hidden states.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HiddenStateDtype {
    #[default]
    Bf16,
    F32,
}

impl HiddenStateDtype {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::F32 => "f32",
        }
    }

    pub const fn safetensors_dtype(self) -> &'static str {
        match self {
            Self::Bf16 => "BF16",
            Self::F32 => "F32",
        }
    }

    pub const fn element_bytes(self) -> usize {
        match self {
            Self::Bf16 => 2,
            Self::F32 => 4,
        }
    }

    pub fn parse(s: &str) -> Result<Self, EngineError> {
        match s.to_ascii_lowercase().as_str() {
            "bf16" | "bfloat16" => Ok(Self::Bf16),
            "f32" | "fp32" | "float32" => Ok(Self::F32),
            other => Err(EngineError::HiddenState(format!(
                "unsupported hidden-state dtype `{other}` (expected `bf16` or `f32`)"
            ))),
        }
    }
}

/// On-disk spool artifact format for extracted hidden states.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HiddenStateSpoolFormat {
    #[default]
    Safetensors,
    Bin,
}

impl HiddenStateSpoolFormat {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Safetensors => "safetensors",
            Self::Bin => "bin",
        }
    }

    pub const fn default_filename(self) -> &'static str {
        match self {
            Self::Safetensors => "hidden_states.safetensors",
            Self::Bin => "hidden_states.bin",
        }
    }

    pub fn parse(s: &str) -> Result<Self, EngineError> {
        match s.to_ascii_lowercase().as_str() {
            "safetensors" => Ok(Self::Safetensors),
            "bin" | "raw" => Ok(Self::Bin),
            other => Err(EngineError::HiddenState(format!(
                "unsupported spool format `{other}` (expected `safetensors` or `bin`)"
            ))),
        }
    }
}

/// Which tensor in the `llama.cpp` compute graph to capture during hidden-state extraction.
///
/// Note on `llama.cpp` vs HuggingFace layer numbering:
/// - `llama.cpp` names each transformer block's pre-final-norm output `"l_out-{i}"` (0-based block
///   index `0..n_layer`).
/// - HuggingFace `outputs.hidden_states[0]` is token embeddings (`inp_embd`) and
///   `outputs.hidden_states[k]` (`k >= 1`) is the output after the `k`-th block (`l_out-{k - 1}`).
///   Use [`HiddenStateTarget::from_hf_hidden_state`] when translating a 1-based HF index (e.g.,
///   MiniMax-H3's `outputs.hidden_states[50]` -> `l_out-49`), or [`HiddenStateTarget::LayerOut`]
///   for direct `l_out-{layer}` targeting.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", content = "index", rename_all = "snake_case")]
pub enum HiddenStateTarget {
    /// Post-final-RMSNorm embeddings (`result_norm`, or `llama_get_embeddings_ith`).
    FinalNorm,
    /// Pre-final-norm output of the last transformer block (`l_out-{n_layer - 1}`).
    ///
    /// Resolved dynamically against `LlamaEngine::n_layer` at extraction time so callers do not
    /// hardcode backbone depth (e.g. `l_out-35` on 36-layer Qwen3-VL-8B for Qwen-Image 2.1).
    LastPreNorm,
    /// Pre-final-norm output of transformer block `layer` (`l_out-{layer}`).
    LayerOut(usize),
    /// Token embedding output prior to layer 0 (`embd`, HF `hidden_states[0]`).
    ///
    /// Note: in `llama.cpp b12466` (`src/llama-graph.cpp`), `"inp_embd"` is a graph leaf that
    /// `cb_eval` never visits, whereas `cb(inpL, "embd", -1)` emits the evaluated embedding tensor.
    InputEmbeddings,
}

impl HiddenStateTarget {
    /// Translate a HuggingFace `outputs.hidden_states[hf_idx]` index into the corresponding
    /// `llama.cpp` graph tensor (`0 => embd`, `k >= 1 => l_out-{k - 1}`).
    pub const fn from_hf_hidden_state(hf_idx: usize) -> Self {
        match hf_idx {
            0 => Self::InputEmbeddings,
            k => Self::LayerOut(k - 1),
        }
    }

    /// Exact `ggml_tensor::name` emitted by `llama.cpp` graph builders (`cb(cur, name, il)`).
    pub fn tensor_name(self) -> String {
        match self {
            Self::FinalNorm => String::from("result_norm"),
            Self::LastPreNorm => String::from("last_pre_norm"),
            Self::LayerOut(layer) => format!("l_out-{layer}"),
            Self::InputEmbeddings => String::from("embd"),
        }
    }
}

/// Multi-layer packing mode applied when assembling captured hidden states.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum HiddenStatePacking {
    /// Standard behavior: honors `HiddenStateSpec::concat_layers` (`[seq_len, layers * dim]`
    /// concatenated per-layer or `[layers * seq_len, dim]` stacked).
    #[default]
    Default,
    /// Diffusers `LTX2Pipeline._get_gemma_prompt_embeds` + `per_layer_masked_mean_norm`:
    /// per-layer mean/max-min normalization over valid non-pad tokens, scaled by `scale_factor`,
    /// zeroing pad tokens, packed in `[seq_len, hidden_dim, num_layers].flatten(2, 3)` order.
    GemmaLtx2Normalized {
        #[serde(default = "default_ltx2_scale_factor")]
        scale_factor: f32,
        #[serde(default = "default_ltx2_eps")]
        eps: f32,
    },
    /// Raw Diffusers Gemma interleaved layout `[seq_len, hidden_dim, num_layers].flatten(2, 3)`
    /// without mean/range normalization (for LTX-2.3/2.5 `per_token_rms_norm` connectors).
    GemmaInterleaved,
}

fn default_ltx2_scale_factor() -> f32 {
    LTX2_DEFAULT_NORM_SCALE_FACTOR
}

fn default_ltx2_eps() -> f32 {
    LTX2_DEFAULT_NORM_EPS
}

/// Specification governing an intermediate or final hidden-state extraction pass.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HiddenStateSpec {
    /// Ordered graph tensors to capture (e.g. `[LayerOut(50)]`, `[LayerOut(9), LayerOut(18),
    /// LayerOut(27)]`, or `[FinalNorm]`).
    pub targets: Vec<HiddenStateTarget>,
    /// Output element precision (`bf16` or `f32`).
    pub dtype: HiddenStateDtype,
    /// When capturing multiple layers, concatenate per-token rows along the hidden dimension
    /// (`[seq_len, layers * hidden_dim]`, matching FLUX.2 Klein / Mistral-3.2). When `false`,
    /// layers are stacked sequentially (`[layers * seq_len, hidden_dim]`).
    pub concat_layers: bool,
    /// Whether `llama_tokenize` / `mtmd_tokenize` prepends model special tokens (default `false`
    /// for Qwen3-VL / MiniMax-H3).
    pub add_special_tokens: bool,
    /// Whether special token strings (e.g. `<|vision_start|>`) are parsed.
    pub parse_special: bool,
    /// Artifact format when written into an `executor-api` request spool directory.
    pub format: HiddenStateSpoolFormat,
    /// Optional explicit output filename within the spool directory (validated against traversal).
    #[serde(default)]
    pub output_filename: Option<String>,
    /// Optional 1-based early-exit layer cap (`max_layer`): stops evaluation after layer
    /// `max_layer - 1` when no `FinalNorm` target is requested (e.g. `Some(30)` for FLUX.2
    /// Mistral3, `Some(27)` for Klein Qwen3, `Some(50)` for MiniMax-H3 Qwen3-VL).
    #[serde(default)]
    pub max_layer: Option<usize>,
    /// Optional right-padding & custom pad `position_ids` specification (e.g. `flux.3-klein`:
    /// `pad_multiple = 80`, `max_length = 4096`, `pad_position_id = 1`).
    #[serde(default)]
    pub right_pad: Option<RightPadConfig>,
    /// Optional maximum text token length cap applied even when `right_pad` is `None`
    /// (truncating tokenized prompts longer than `max_length` before prefill and `n_ctx` growth,
    /// e.g. `ideogram-4-6` `max_length = 2048`).
    #[serde(default)]
    pub max_length: Option<usize>,
    /// Optional explicit per-token `position_ids` override (mutually exclusive with `right_pad`).
    #[serde(default)]
    pub position_ids: Option<Vec<i32>>,
    /// Number of leading system-prompt tokens to slice off after encoding (Qwen-Image-2 `_drop_idx`).
    #[serde(default)]
    pub drop_idx: usize,
    /// When `true`, extract and return a boolean `image_pad_mask` alongside hidden states
    /// (Qwen-Image-2 `<|image_pad|>` token mask).
    #[serde(default)]
    pub return_image_pad_mask: bool,
    /// Packing / normalization mode for multi-layer outputs (defaults to `Default`).
    #[serde(default)]
    pub packing: HiddenStatePacking,
    /// Optional per-request minimum context window length (`n_ctx`). When unset, `cozy-llama`
    /// keeps its default `4096` context and auto-grows on demand up to `AUTO_MAX_N_CTX` if a
    /// long prompt exceeds the active context window.
    #[serde(default)]
    pub n_ctx: Option<u32>,
}

impl Default for HiddenStateSpec {
    fn default() -> Self {
        Self {
            targets: vec![HiddenStateTarget::FinalNorm],
            dtype: HiddenStateDtype::Bf16,
            concat_layers: true,
            add_special_tokens: false,
            parse_special: true,
            format: HiddenStateSpoolFormat::Safetensors,
            output_filename: None,
            max_layer: None,
            right_pad: None,
            max_length: None,
            position_ids: None,
            drop_idx: 0,
            return_image_pad_mask: false,
            packing: HiddenStatePacking::Default,
            n_ctx: None,
        }
    }
}

impl HiddenStateSpec {
    /// Resolve the validated output filename inside the spool directory.
    pub fn resolved_filename(&self) -> Result<&str, EngineError> {
        let name = self
            .output_filename
            .as_deref()
            .unwrap_or_else(|| self.format.default_filename());
        validate_spool_filename(name)?;
        Ok(name)
    }

    /// Minimum number of transformer layers required to produce all requested targets, or `None`
    /// if `FinalNorm` or `LastPreNorm` is requested (which requires the full depth of the loaded model).
    pub fn required_layer_count(&self) -> Option<usize> {
        let mut max_needed = 0usize;
        for t in &self.targets {
            match *t {
                HiddenStateTarget::FinalNorm | HiddenStateTarget::LastPreNorm => return None,
                HiddenStateTarget::InputEmbeddings => max_needed = max_needed.max(1),
                HiddenStateTarget::LayerOut(idx) => {
                    max_needed = max_needed.max(idx.saturating_add(1));
                }
            }
        }
        (max_needed > 0).then_some(max_needed)
    }

    /// Resolve model-depth-dependent targets (such as [`HiddenStateTarget::LastPreNorm`]) against
    /// the loaded model's `n_layer` count into concrete `llama.cpp` graph tensor targets, and
    /// validate explicit [`HiddenStateTarget::LayerOut`] indices when `n_layer > 0`.
    pub fn resolve_targets(&self, n_layer: usize) -> Result<Vec<HiddenStateTarget>, EngineError> {
        let mut resolved = Vec::with_capacity(self.targets.len());
        for &target in &self.targets {
            match target {
                HiddenStateTarget::LastPreNorm => {
                    if n_layer == 0 {
                        return Err(EngineError::HiddenState(
                            "cannot resolve LastPreNorm target: loaded model reports 0 transformer layers"
                                .into(),
                        ));
                    }
                    resolved.push(HiddenStateTarget::LayerOut(n_layer - 1));
                }
                HiddenStateTarget::LayerOut(idx) => {
                    if n_layer > 0 && idx >= n_layer {
                        return Err(EngineError::HiddenState(format!(
                            "requested layer l_out-{idx} out of range for model with {n_layer} layers (0..{})",
                            n_layer - 1
                        )));
                    }
                    resolved.push(HiddenStateTarget::LayerOut(idx));
                }
                other => resolved.push(other),
            }
        }
        Ok(resolved)
    }

    /// Effective maximum text sequence length cap from `right_pad` and/or standalone `max_length`.
    pub fn effective_max_length(&self) -> Option<usize> {
        match (self.right_pad.map(|rp| rp.max_length), self.max_length) {
            (Some(rp_max), Some(ml)) => Some(rp_max.min(ml)),
            (Some(rp_max), None) => Some(rp_max),
            (None, Some(ml)) => Some(ml),
            (None, None) => None,
        }
    }

    /// Validate all fields of this hidden-state specification eagerly (zero GPU work).
    pub fn validate(&self) -> Result<(), EngineError> {
        self.resolved_filename()?;
        let _ = HiddenStateCaptureState::new(&self.targets)?;
        if let Some(max_len) = self.max_length
            && max_len == 0
        {
            return Err(EngineError::HiddenState(
                "max_length must be >= 1".into(),
            ));
        }
        if let Some(cap) = self.max_layer {
            if cap == 0 {
                return Err(EngineError::HiddenState(
                    "max_layer must be >= 1".into(),
                ));
            }
            for target in &self.targets {
                if let HiddenStateTarget::LayerOut(idx) = target
                    && *idx >= cap
                {
                    return Err(EngineError::HiddenState(format!(
                        "requested target l_out-{idx} exceeds max_layer={cap} (valid indices 0..{})",
                        cap - 1
                    )));
                }
            }
        }
        if let Some(rp) = self.right_pad {
            rp.validate()?;
            if self.position_ids.is_some() {
                return Err(EngineError::HiddenState(
                    "right_pad and explicit position_ids are mutually exclusive".into(),
                ));
            }
        }
        if let HiddenStatePacking::GemmaLtx2Normalized { scale_factor, eps } = self.packing
            && (!scale_factor.is_finite() || !eps.is_finite() || eps <= 0.0)
        {
            return Err(EngineError::HiddenState(format!(
                "invalid GemmaLtx2Normalized params: scale_factor={scale_factor}, eps={eps} (eps must be finite and > 0)"
            )));
        }
        Ok(())
    }
}

/// Telemetry from a hidden-state extraction pass.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct HiddenStateStats {
    pub prompt_tokens: u32,
    pub vision_tokens: u32,
    pub text_tokens: u32,
    pub encode_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory_breakdown: Option<MemoryBreakdown>,
}

/// Receipt returned when hidden states are written to a validated spool artifact.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpoolWriteReceipt {
    pub path: PathBuf,
    pub filename: String,
    pub format: HiddenStateSpoolFormat,
    pub digest: String,
    pub length: u64,
}

/// Payload backing a [`HiddenStateOutput`]: raw tensor bytes in memory or a persisted spool file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HiddenStateData {
    Bytes(Vec<u8>),
    SpoolFile(SpoolWriteReceipt),
}

/// Typed output of intermediate or final hidden-state extraction.
#[derive(Clone, Debug, PartialEq)]
pub struct HiddenStateOutput {
    /// Tensor shape `[seq_len, hidden_dim]` (with `hidden_dim = per_layer_dim * n_layers` when
    /// multiple layers are concatenated along the feature dimension).
    pub shape: [usize; 2],
    /// Element precision (`Bf16` or `F32`).
    pub dtype: HiddenStateDtype,
    /// Per-token modality tags (`0` = vision, `1` = text); length equals `shape[0]`.
    pub token_tags: Vec<u8>,
    /// Optional binary attention mask (`1` = real token, `0` = pad token); length equals `shape[0]`.
    pub attention_mask: Option<Vec<u8>>,
    /// Optional boolean `<|image_pad|>` token mask (Qwen-Image-2); length equals `shape[0]`.
    pub image_pad_mask: Option<Vec<bool>>,
    /// Exact captured tensor names in order (e.g. `["l_out-50"]`, `["l_out-9", "l_out-18", "l_out-27"]`).
    pub captured_layers: Vec<String>,
    /// Raw little-endian tensor bytes or persisted spool receipt.
    pub data: HiddenStateData,
    /// Timing and memory telemetry.
    pub stats: HiddenStateStats,
}

/// Slice off `drop_idx` leading system-prompt token rows from an in-memory [`HiddenStateOutput`]
/// (Qwen-Image-2 `_drop_idx` slicing), keeping `token_tags`, `attention_mask`, `image_pad_mask`,
/// `shape[0]`, and `stats` aligned.
/// Compute the effective `drop_idx` for hidden-state prefix slicing.
///
/// When `mode == Some(Qwen3VlPromptMode::QwenImage2)` and `spec_drop_idx == 0`, dynamically
/// computes the token count of [`QWEN_IMAGE_2_SYS_PREFIX`] using the loaded model's tokenizer
/// (`add_special = false, parse_special = true`). Explicit non-zero `spec_drop_idx` overrides
/// are preserved unchanged.
pub fn resolve_effective_drop_idx<F>(
    spec_drop_idx: usize,
    mode: Option<Qwen3VlPromptMode>,
    tokenize_prefix_len: F,
) -> Result<usize, EngineError>
where
    F: FnOnce(&str) -> Result<usize, EngineError>,
{
    if spec_drop_idx == 0 && mode == Some(Qwen3VlPromptMode::QwenImage2) {
        tokenize_prefix_len(QWEN_IMAGE_2_SYS_PREFIX)
    } else {
        Ok(spec_drop_idx)
    }
}

pub fn slice_hidden_state_prefix(
    mut output: HiddenStateOutput,
    drop_idx: usize,
) -> Result<HiddenStateOutput, EngineError> {
    if drop_idx == 0 {
        return Ok(output);
    }
    let seq_len = output.shape[0];
    let hidden_dim = output.shape[1];
    if drop_idx >= seq_len {
        return Err(EngineError::HiddenState(format!(
            "drop_idx ({drop_idx}) must be strictly less than seq_len ({seq_len})"
        )));
    }
    let row_bytes = hidden_dim
        .checked_mul(output.dtype.element_bytes())
        .ok_or_else(|| EngineError::HiddenState("hidden-state row byte length overflow".into()))?;
    let byte_offset = drop_idx
        .checked_mul(row_bytes)
        .ok_or_else(|| EngineError::HiddenState("hidden-state drop_idx offset overflow".into()))?;

    let HiddenStateData::Bytes(mut bytes) = output.data else {
        return Err(EngineError::HiddenState(
            "cannot slice HiddenStateOutput already materialized to spool".into(),
        ));
    };
    let expected = seq_len.checked_mul(row_bytes).ok_or_else(|| {
        EngineError::HiddenState("hidden-state byte length overflow".into())
    })?;
    if bytes.len() != expected {
        return Err(EngineError::HiddenState(format!(
            "cannot slice hidden states: byte length {} != expected {expected}",
            bytes.len()
        )));
    }
    bytes.drain(..byte_offset);
    let new_len = seq_len - drop_idx;
    output.shape[0] = new_len;
    output.data = HiddenStateData::Bytes(bytes);
    if output.token_tags.len() == seq_len {
        output.token_tags.drain(..drop_idx);
    }
    if let Some(mask) = output.attention_mask.as_mut()
        && mask.len() == seq_len
    {
        mask.drain(..drop_idx);
    }
    if let Some(imask) = output.image_pad_mask.as_mut()
        && imask.len() == seq_len
    {
        imask.drain(..drop_idx);
    }
    output.stats.prompt_tokens = new_len as u32;
    output.stats.vision_tokens = output
        .token_tags
        .iter()
        .filter(|&&t| t == TOKEN_TAG_VISION)
        .count() as u32;
    output.stats.text_tokens = output
        .token_tags
        .iter()
        .filter(|&&t| t == TOKEN_TAG_TEXT)
        .count() as u32;
    Ok(output)
}

impl HiddenStateOutput {
    /// Access in-memory raw tensor bytes (`None` if already materialized only as a spool receipt).
    pub fn bytes(&self) -> Option<&[u8]> {
        match &self.data {
            HiddenStateData::Bytes(b) => Some(b.as_slice()),
            HiddenStateData::SpoolFile(_) => None,
        }
    }

    /// Expected raw byte length of `hidden_states` (`shape[0] * shape[1] * dtype.element_bytes()`).
    pub fn expected_tensor_bytes(&self) -> Option<usize> {
        self.shape[0]
            .checked_mul(self.shape[1])
            .and_then(|elems| elems.checked_mul(self.dtype.element_bytes()))
    }
}

/// IEEE-754 float32 → bfloat16 conversion with round-to-nearest-even (preserving quiet NaNs).
pub fn f32_to_bf16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    // Preserve NaN (set quiet bit so signaling NaN doesn't turn into infinity).
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    // Round-to-nearest-even bias: 0x7FFF + LSB of upper 16 bits.
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

/// Convert IEEE-754 bfloat16 bits to float32.
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Convert IEEE-754 float16 (binary16) bits to float32.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal binary16: value = (-1)^sign * 2^-14 * (mant / 2^10).
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f32_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f32_exp | (m << 13));
    }
    if exp == 31 {
        let f32_mant = if mant == 0 { 0 } else { (mant << 13) | 0x0040_0000 };
        return f32::from_bits(sign | 0x7F80_0000 | f32_mant);
    }
    let f32_exp = (exp + 112) << 23;
    f32::from_bits(sign | f32_exp | (mant << 13))
}

/// Stateful tensor-capture collector driven by `llama.cpp`'s `cb_eval` graph evaluation hook
/// (and directly unit-testable on CPU without `libllama`).
///
/// Supports:
/// - Single intermediate layer (`l_out-50`, `l_out-49`, `l_out-35`),
/// - Multi-layer extraction (`[9, 18, 27]` -> `l_out-9`, `l_out-18`, `l_out-27`),
/// - Pre-final-norm (`l_out-{i}`) vs post-final-norm (`result_norm`) vs embeddings (`inp_embd`),
/// - Multi-chunk prefill accumulation (appending rows across consecutive `llama_decode` batches).
#[derive(Clone, Debug)]
pub struct HiddenStateCaptureState {
    target_names: Vec<String>,
    buffers: Vec<LayerCaptureBuffer>,
    error: Option<String>,
    /// Optional single-batch early-exit target token count: when `Some(n)` and every target has
    /// captured `n` tokens, `cb_eval` may abort remaining trailing layers cleanly.
    early_exit_at_tokens: Option<usize>,
    early_exited: bool,
    /// Set once a node literally named `"result_norm"` is recorded so a downstream
    /// `"result_embd_pooled"` node (if any) never double-appends into the `FinalNorm` slot.
    captured_result_norm_directly: bool,
    /// Set once `"inp_scaled"` is observed (Gemma 2/3/4 scales `inp_embd` by `sqrt(n_embd)`
    /// in-graph); suppresses subsequent `"inp_embd"` captures on later microbatches so the
    /// `"embd"` slot records only scaled token embeddings.
    seen_inp_scaled: bool,
    /// Snapshot `(slot_idx, prev_values_len, prev_seq_len)` recorded right before appending an
    /// `"inp_embd"` chunk, so a subsequent `"inp_scaled"` node in the same microbatch replaces
    /// the unscaled rows in place rather than double-appending.
    last_unscaled_embd_append: Option<(usize, usize, usize)>,
}

#[derive(Clone, Debug, Default)]
struct LayerCaptureBuffer {
    hidden_dim: Option<usize>,
    seq_len: usize,
    values: Vec<f32>,
}

impl HiddenStateCaptureState {
    /// Initialize a capture state for the ordered `targets` list.
    pub fn new(targets: &[HiddenStateTarget]) -> Result<Self, EngineError> {
        if targets.is_empty() {
            return Err(EngineError::HiddenState(
                "at least one hidden-state capture target is required".into(),
            ));
        }
        let mut target_names = Vec::with_capacity(targets.len());
        for t in targets {
            let name = t.tensor_name();
            if target_names.contains(&name) {
                return Err(EngineError::HiddenState(format!(
                    "duplicate hidden-state target `{name}`"
                )));
            }
            target_names.push(name);
        }
        let buffers = vec![LayerCaptureBuffer::default(); target_names.len()];
        Ok(Self {
            target_names,
            buffers,
            error: None,
            early_exit_at_tokens: None,
            early_exited: false,
            captured_result_norm_directly: false,
            seen_inp_scaled: false,
            last_unscaled_embd_append: None,
        })
    }

    /// Arm single-batch early-exit: once every requested target has recorded `expected_tokens`
    /// rows, [`should_early_exit`] returns `true` so `cb_eval` can skip trailing layers.
    pub fn arm_early_exit(&mut self, expected_tokens: usize) {
        self.early_exit_at_tokens = (expected_tokens > 0).then_some(expected_tokens);
        self.early_exited = false;
    }

    /// Returns `true` when single-batch early-exit is armed and every target has captured all
    /// expected rows without error.
    pub fn should_early_exit(&self) -> bool {
        let Some(expected) = self.early_exit_at_tokens else {
            return false;
        };
        // Do not early-exit right after unscaled `"inp_embd"` when `"embd"` is the sole target
        // so a downstream `"inp_scaled"` node (Gemma 2/3/4) still gets a chance to run.
        if self.last_unscaled_embd_append.is_some()
            && self.target_names.len() == 1
            && self.target_names[0] == "embd"
        {
            return false;
        }
        self.error.is_none()
            && self
                .buffers
                .iter()
                .all(|b| b.hidden_dim.is_some() && b.seq_len >= expected)
    }

    /// Record that `cb_eval` triggered clean early-exit after capturing all requested targets.
    pub fn mark_early_exited(&mut self) {
        self.early_exited = true;
    }

    /// Returns `true` if `cb_eval` aborted the trailing graph via clean early-exit.
    pub fn early_exited(&self) -> bool {
        self.early_exited
    }

    /// Ordered tensor names watched by this capture state.
    pub fn target_names(&self) -> &[String] {
        &self.target_names
    }

    /// Resolve the target slot index for an evaluated ggml tensor name.
    ///
    /// - In `llama.cpp` `b12466`, `llm_graph_context::build_pooling` (called whenever
    ///   `llama_set_embeddings(ctx, true)` is active) aliases `cur = res->t_embd` under
    ///   `LLAMA_POOLING_TYPE_NONE` and invokes `cb(cur, "result_embd_pooled", -1)`, overwriting the
    ///   node's name in place from `"result_norm"` to `"result_embd_pooled"`. Matching
    ///   `"result_embd_pooled"` to the `"result_norm"` slot (unless `"result_norm"` was already
    ///   captured directly) captures post-final-RMSNorm states cleanly across mixed `l_out-* +
    ///   FinalNorm`, multimodal, and multi-batch runs.
    /// - Similarly, `llama.cpp` emits `"inp_embd"` (raw lookup) followed by `"inp_scaled"`
    ///   (`sqrt(n_embd)` scaled on Gemma 2/3/4), never literal `"embd"`. Mapping `"inp_scaled"`
    ///   always and `"inp_embd"` until `"inp_scaled"` is observed matches HuggingFace
    ///   `hidden_states[0]` on both Gemma and unscaled models.
    fn slot_for_tensor_name(&self, tensor_name: &str) -> Option<usize> {
        self.target_names.iter().position(|n| {
            n == tensor_name
                || (n == "result_norm"
                    && tensor_name == "result_embd_pooled"
                    && !self.captured_result_norm_directly)
                || (n == "embd"
                    && (tensor_name == "inp_scaled"
                        || (tensor_name == "inp_embd" && !self.seen_inp_scaled)))
        })
    }

    /// Callback predicate (`ask == true` in `ggml_backend_sched_eval_callback`): returns `true`
    /// only for requested target tensor names so non-target ops incur zero copy overhead.
    pub fn should_observe(&self, tensor_name: &str) -> bool {
        !self.early_exited
            && self.error.is_none()
            && self.slot_for_tensor_name(tensor_name).is_some()
    }

    /// Record an evaluated tensor's F32 values (shape `[n_tokens, hidden_dim]` row-major, matching
    /// ggml `ne[0] = hidden_dim, ne[1] = n_tokens`).
    pub fn record_f32_rows(
        &mut self,
        tensor_name: &str,
        hidden_dim: usize,
        n_tokens: usize,
        data: &[f32],
    ) -> Result<(), EngineError> {
        let Some(slot_idx) = self.slot_for_tensor_name(tensor_name) else {
            return Ok(());
        };
        if hidden_dim == 0 || n_tokens == 0 {
            let msg = format!(
                "captured tensor `{tensor_name}` has zero dimension [{n_tokens}, {hidden_dim}]"
            );
            self.error = Some(msg.clone());
            return Err(EngineError::HiddenState(msg));
        }
        let expected = hidden_dim.checked_mul(n_tokens).ok_or_else(|| {
            EngineError::HiddenState(format!(
                "tensor `{tensor_name}` shape [{n_tokens}, {hidden_dim}] overflows"
            ))
        })?;
        if data.len() != expected {
            let msg = format!(
                "tensor `{tensor_name}` length {} disagrees with shape [{n_tokens}, {hidden_dim}] ({expected})",
                data.len()
            );
            self.error = Some(msg.clone());
            return Err(EngineError::HiddenState(msg));
        }
        if tensor_name == "result_norm" {
            self.captured_result_norm_directly = true;
        }
        let buf = &mut self.buffers[slot_idx];
        match buf.hidden_dim {
            None => buf.hidden_dim = Some(hidden_dim),
            Some(prev) if prev != hidden_dim => {
                let msg = format!(
                    "tensor `{tensor_name}` hidden_dim changed mid-prefill ({prev} -> {hidden_dim})"
                );
                self.error = Some(msg.clone());
                return Err(EngineError::HiddenState(msg));
            }
            Some(_) => {}
        }
        if tensor_name == "inp_embd" {
            self.last_unscaled_embd_append = Some((slot_idx, buf.values.len(), buf.seq_len));
        } else if tensor_name == "inp_scaled" {
            self.seen_inp_scaled = true;
            if let Some((prev_slot, prev_values_len, prev_seq_len)) =
                self.last_unscaled_embd_append.take()
                && prev_slot == slot_idx
            {
                buf.values.truncate(prev_values_len);
                buf.seq_len = prev_seq_len;
            }
        }
        buf.values.extend_from_slice(data);
        buf.seq_len += n_tokens;
        Ok(())
    }

    /// Record an external callback error so `assemble()` surfaces it cleanly.
    pub fn record_error(&mut self, msg: impl Into<String>) {
        if self.error.is_none() {
            self.error = Some(msg.into());
        }
    }

    fn fail(&mut self, msg: String) -> EngineError {
        self.record_error(msg.clone());
        EngineError::HiddenState(msg)
    }

    /// Record raw little-endian bytes read via `ggml_backend_tensor_get` for F32, BF16, or F16.
    pub fn record_raw_ggml_bytes(
        &mut self,
        tensor_name: &str,
        ggml_type: GgmlTypeId,
        hidden_dim: usize,
        n_tokens: usize,
        bytes: &[u8],
    ) -> Result<(), EngineError> {
        if !self.should_observe(tensor_name) {
            return Ok(());
        }
        let Some(elems) = hidden_dim.checked_mul(n_tokens) else {
            return Err(self.fail(format!(
                "tensor `{tensor_name}` element count overflow"
            )));
        };
        let f32_vals: Vec<f32> = match ggml_type {
            GGML_TYPE_F32 => {
                let Some(expected_bytes) = elems.checked_mul(4) else {
                    return Err(self.fail("f32 byte length overflow".into()));
                };
                if bytes.len() != expected_bytes {
                    return Err(self.fail(format!(
                        "F32 tensor `{tensor_name}` byte length {} != {expected_bytes}",
                        bytes.len()
                    )));
                }
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| f32::from_le_bytes(c))
                    .collect()
            }
            GGML_TYPE_BF16 => {
                let Some(expected_bytes) = elems.checked_mul(2) else {
                    return Err(self.fail("bf16 byte length overflow".into()));
                };
                if bytes.len() != expected_bytes {
                    return Err(self.fail(format!(
                        "BF16 tensor `{tensor_name}` byte length {} != {expected_bytes}",
                        bytes.len()
                    )));
                }
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&c| bf16_to_f32(u16::from_le_bytes(c)))
                    .collect()
            }
            GGML_TYPE_F16 => {
                let Some(expected_bytes) = elems.checked_mul(2) else {
                    return Err(self.fail("f16 byte length overflow".into()));
                };
                if bytes.len() != expected_bytes {
                    return Err(self.fail(format!(
                        "F16 tensor `{tensor_name}` byte length {} != {expected_bytes}",
                        bytes.len()
                    )));
                }
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&c| f16_to_f32(u16::from_le_bytes(c)))
                    .collect()
            }
            other => {
                return Err(self.fail(format!(
                    "unsupported ggml_type {other} for captured hidden-state tensor `{tensor_name}` (expected F32, BF16, or F16)"
                )));
            }
        };
        self.record_f32_rows(tensor_name, hidden_dim, n_tokens, &f32_vals)
    }

    /// Returns `true` if every requested target has captured at least one token row.
    pub fn all_captured(&self) -> bool {
        self.buffers.iter().all(|b| b.seq_len > 0 && b.hidden_dim.is_some())
    }

    /// Surface any error recorded inside the C-ABI callback.
    pub fn take_error(&mut self) -> Option<String> {
        self.error.take()
    }

    /// Zero-pad every captured layer buffer on the right from its captured `seq_len` up to
    /// `padded_len` (no-op when `padded_len == seq_len`).
    pub fn zero_pad_right(&mut self, padded_len: usize) -> Result<(), EngineError> {
        for (name, buf) in self.target_names.iter().zip(self.buffers.iter_mut()) {
            let Some(h) = buf.hidden_dim else {
                continue;
            };
            if padded_len < buf.seq_len {
                return Err(EngineError::HiddenState(format!(
                    "zero_pad_right target padded_len ({padded_len}) < captured seq_len ({}) for `{name}`",
                    buf.seq_len
                )));
            }
            if padded_len == buf.seq_len {
                continue;
            }
            let target_elems = padded_len.checked_mul(h).ok_or_else(|| {
                EngineError::HiddenState(format!(
                    "zero_pad_right element count overflow for `{name}` ({padded_len} x {h})"
                ))
            })?;
            buf.values.resize(target_elems, 0.0);
            buf.seq_len = padded_len;
        }
        Ok(())
    }

    /// Assemble captured layer buffers into a typed [`HiddenStateOutput`].
    pub fn assemble(
        self,
        dtype: HiddenStateDtype,
        concat_layers: bool,
        token_tags: Vec<u8>,
        stats: HiddenStateStats,
    ) -> Result<HiddenStateOutput, EngineError> {
        let spec = HiddenStateSpec {
            dtype,
            concat_layers,
            ..HiddenStateSpec::default()
        };
        self.assemble_with_options(&spec, token_tags, None, None, stats)
    }

    /// Assemble captured layer buffers honoring [`HiddenStateSpec`] packing (`Default`,
    /// `GemmaLtx2Normalized`, `GemmaInterleaved`), optional `attention_mask` / `image_pad_mask`,
    /// and optional Qwen-Image-2 `drop_idx` prefix slicing.
    pub fn assemble_with_options(
        self,
        spec: &HiddenStateSpec,
        token_tags: Vec<u8>,
        attention_mask: Option<Vec<u8>>,
        image_pad_mask: Option<Vec<bool>>,
        mut stats: HiddenStateStats,
    ) -> Result<HiddenStateOutput, EngineError> {
        if let Some(err) = self.error {
            return Err(EngineError::HiddenState(err));
        }

        let mut seq_len: Option<usize> = None;
        let mut hidden_dim: Option<usize> = None;
        for (name, buf) in self.target_names.iter().zip(self.buffers.iter()) {
            let Some(h) = buf.hidden_dim else {
                return Err(EngineError::HiddenState(format!(
                    "target tensor `{name}` was never captured during evaluation (check layer index against model depth)"
                )));
            };
            if buf.seq_len == 0 {
                return Err(EngineError::HiddenState(format!(
                    "target tensor `{name}` captured 0 tokens"
                )));
            }
            if let Some(bad_idx) = buf.values.iter().position(|v| !v.is_finite()) {
                return Err(EngineError::HiddenState(format!(
                    "captured hidden-state layer `{name}` contains non-finite value ({}) at element {bad_idx}",
                    buf.values[bad_idx]
                )));
            }
            match seq_len {
                None => seq_len = Some(buf.seq_len),
                Some(prev) if prev != buf.seq_len => {
                    return Err(EngineError::HiddenState(format!(
                        "captured layer `{name}` seq_len ({}) disagrees with previous layer ({prev})",
                        buf.seq_len
                    )));
                }
                Some(_) => {}
            }
            match hidden_dim {
                None => hidden_dim = Some(h),
                Some(prev) if prev != h => {
                    return Err(EngineError::HiddenState(format!(
                        "captured layer `{name}` hidden_dim ({h}) disagrees with previous layer ({prev})"
                    )));
                }
                Some(_) => {}
            }
        }

        let seq_len = seq_len.ok_or_else(|| {
            EngineError::HiddenState("no hidden states were captured".into())
        })?;
        let per_layer_dim = hidden_dim.expect("verified above");
        let n_layers = self.buffers.len();

        let tags = if token_tags.is_empty() {
            vec![TOKEN_TAG_TEXT; seq_len]
        } else {
            if token_tags.len() != seq_len {
                return Err(EngineError::HiddenState(format!(
                    "token_tags length ({}) does not match captured seq_len ({seq_len})",
                    token_tags.len()
                )));
            }
            token_tags
        };

        if let Some(ref mask) = attention_mask
            && mask.len() != seq_len
        {
            return Err(EngineError::HiddenState(format!(
                "attention_mask length ({}) does not match captured seq_len ({seq_len})",
                mask.len()
            )));
        }
        if let Some(ref imask) = image_pad_mask
            && imask.len() != seq_len
        {
            return Err(EngineError::HiddenState(format!(
                "image_pad_mask length ({}) does not match captured seq_len ({seq_len})",
                imask.len()
            )));
        }

        let vision_tokens = tags.iter().filter(|&&t| t == TOKEN_TAG_VISION).count() as u32;
        let text_tokens = tags.iter().filter(|&&t| t == TOKEN_TAG_TEXT).count() as u32;
        stats.prompt_tokens = seq_len as u32;
        stats.vision_tokens = vision_tokens;
        stats.text_tokens = text_tokens;

        let (shape, f32_packed): ([usize; 2], Vec<f32>) = match spec.packing {
            HiddenStatePacking::GemmaLtx2Normalized { scale_factor, eps } => {
                let total_dim = per_layer_dim.checked_mul(n_layers).ok_or_else(|| {
                    EngineError::HiddenState("Gemma packed hidden_dim overflow".into())
                })?;
                let layer_slices: Vec<&[f32]> =
                    self.buffers.iter().map(|b| b.values.as_slice()).collect();
                let valid_mask: Vec<bool> = match attention_mask.as_deref() {
                    Some(mask) => mask.iter().map(|&m| m != 0).collect(),
                    None => vec![true; seq_len],
                };
                let packed = normalize_and_pack_gemma_hidden_states(
                    &layer_slices,
                    seq_len,
                    per_layer_dim,
                    &valid_mask,
                    scale_factor,
                    eps,
                )?;
                ([seq_len, total_dim], packed)
            }
            HiddenStatePacking::GemmaInterleaved => {
                let total_dim = per_layer_dim.checked_mul(n_layers).ok_or_else(|| {
                    EngineError::HiddenState("Gemma interleaved hidden_dim overflow".into())
                })?;
                let layer_slices: Vec<&[f32]> =
                    self.buffers.iter().map(|b| b.values.as_slice()).collect();
                let packed = pack_gemma_hidden_states_raw(&layer_slices, seq_len, per_layer_dim)?;
                ([seq_len, total_dim], packed)
            }
            HiddenStatePacking::Default => {
                if n_layers == 1 {
                    ([seq_len, per_layer_dim], self.buffers.into_iter().next().unwrap().values)
                } else if spec.concat_layers {
                    let total_dim = per_layer_dim.checked_mul(n_layers).ok_or_else(|| {
                        EngineError::HiddenState("concatenated hidden_dim overflow".into())
                    })?;
                    let total_elems = seq_len.checked_mul(total_dim).ok_or_else(|| {
                        EngineError::HiddenState("concatenated element count overflow".into())
                    })?;
                    let mut out = Vec::with_capacity(total_elems);
                    for tok in 0..seq_len {
                        let row_start = tok * per_layer_dim;
                        let row_end = row_start + per_layer_dim;
                        for buf in &self.buffers {
                            out.extend_from_slice(&buf.values[row_start..row_end]);
                        }
                    }
                    ([seq_len, total_dim], out)
                } else {
                    let stacked_rows = seq_len.checked_mul(n_layers).ok_or_else(|| {
                        EngineError::HiddenState("stacked seq_len overflow".into())
                    })?;
                    let total_elems = stacked_rows.checked_mul(per_layer_dim).ok_or_else(|| {
                        EngineError::HiddenState("stacked element count overflow".into())
                    })?;
                    let mut out = Vec::with_capacity(total_elems);
                    for buf in &self.buffers {
                        out.extend_from_slice(&buf.values);
                    }
                    ([stacked_rows, per_layer_dim], out)
                }
            }
        };

        if let Some(bad_idx) = f32_packed.iter().position(|v| !v.is_finite()) {
            let layers = self.target_names.join(", ");
            return Err(EngineError::HiddenState(format!(
                "packed hidden states for layer(s) [{layers}] contain non-finite value ({}) at element {bad_idx}",
                f32_packed[bad_idx]
            )));
        }

        let raw_bytes = encode_f32_slice_as_dtype(&f32_packed, spec.dtype);

        let output = HiddenStateOutput {
            shape,
            dtype: spec.dtype,
            token_tags: tags,
            attention_mask,
            image_pad_mask,
            captured_layers: self.target_names,
            data: HiddenStateData::Bytes(raw_bytes),
            stats,
        };

        if spec.drop_idx > 0 {
            if !spec.concat_layers
                && n_layers > 1
                && matches!(spec.packing, HiddenStatePacking::Default)
            {
                return Err(EngineError::HiddenState(
                    "drop_idx slicing requires concat_layers=true (or single-layer / Gemma packing)"
                        .into(),
                ));
            }
            slice_hidden_state_prefix(output, spec.drop_idx)
        } else {
            Ok(output)
        }
    }
}

/// Validated 2D `ggml_tensor` layout returned by [`validate_ggml_2d_tensor_layout`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ggml2dTensorLayout {
    pub hidden_dim: usize,
    pub n_tokens: usize,
    pub elem_bytes: usize,
    pub row_bytes: usize,
    pub row_stride_bytes: usize,
    pub is_contiguous: bool,
}

/// Validate a captured `ggml_tensor`'s shape, element type, and row strides before calling
/// `ggml_backend_tensor_get`.
///
/// Enforces:
/// - 2D tensor (`ne[0] > 0`, `ne[1] > 0`, `ne[2] == 1`, `ne[3] == 1`),
/// - Supported float dtype (`F32`, `BF16`, or `F16`),
/// - Dense innermost element stride (`nb[0] == elem_bytes`),
/// - Non-overlapping row stride (`nb[1] >= ne[0] * elem_bytes`),
/// - All accessed bytes fall within `nbytes` (supporting both contiguous tensors and strided
///   `ggml_view_2d` rows such as Qwen3-VL `embd` / deepstack views).
pub fn validate_ggml_2d_tensor_layout(
    tensor_name: &str,
    ggml_type: GgmlTypeId,
    ne: [i64; 4],
    nb: [usize; 4],
    nbytes: usize,
) -> Result<Ggml2dTensorLayout, EngineError> {
    let elem_bytes = match ggml_type {
        GGML_TYPE_F32 => 4usize,
        GGML_TYPE_BF16 | GGML_TYPE_F16 => 2usize,
        other => {
            return Err(EngineError::HiddenState(format!(
                "unsupported ggml_type {other} for captured tensor `{tensor_name}` (expected F32, BF16, or F16)"
            )));
        }
    };
    if ne[0] <= 0 || ne[1] <= 0 || ne[2] != 1 || ne[3] != 1 {
        return Err(EngineError::HiddenState(format!(
            "captured tensor `{tensor_name}` has unsupported shape {:?} (expected [hidden_dim, n_tokens, 1, 1])",
            ne
        )));
    }
    let hidden_dim = usize::try_from(ne[0]).map_err(|_| {
        EngineError::HiddenState(format!("captured tensor `{tensor_name}` ne[0] overflow"))
    })?;
    let n_tokens = usize::try_from(ne[1]).map_err(|_| {
        EngineError::HiddenState(format!("captured tensor `{tensor_name}` ne[1] overflow"))
    })?;
    if nb[0] != elem_bytes {
        return Err(EngineError::HiddenState(format!(
            "captured tensor `{tensor_name}` is not element-contiguous: nb[0]={} != {elem_bytes}",
            nb[0]
        )));
    }
    let row_bytes = hidden_dim.checked_mul(elem_bytes).ok_or_else(|| {
        EngineError::HiddenState(format!("captured tensor `{tensor_name}` row_bytes overflow"))
    })?;
    let row_stride_bytes = nb[1];
    if row_stride_bytes < row_bytes {
        return Err(EngineError::HiddenState(format!(
            "captured tensor `{tensor_name}` row stride nb[1]={row_stride_bytes} < row_bytes={row_bytes}"
        )));
    }
    let last_row_offset = n_tokens
        .saturating_sub(1)
        .checked_mul(row_stride_bytes)
        .ok_or_else(|| {
            EngineError::HiddenState(format!("captured tensor `{tensor_name}` stride offset overflow"))
        })?;
    let required_span = last_row_offset.checked_add(row_bytes).ok_or_else(|| {
        EngineError::HiddenState(format!("captured tensor `{tensor_name}` span overflow"))
    })?;
    if nbytes < required_span {
        return Err(EngineError::HiddenState(format!(
            "captured tensor `{tensor_name}` backing nbytes={nbytes} < required span={required_span}"
        )));
    }
    Ok(Ggml2dTensorLayout {
        hidden_dim,
        n_tokens,
        elem_bytes,
        row_bytes,
        row_stride_bytes,
        is_contiguous: row_stride_bytes == row_bytes,
    })
}

/// Validate whether `llama_get_embeddings_ith(ctx, i)` fallback is safe for `FinalNorm`.
///
/// `llama_get_embeddings_ith` only exposes outputs from the most recent `llama_decode` batch;
/// indexing past `n_batch` or across multimodal `mtmd_helper_eval_chunks` sub-batches triggers
/// `GGML_ABORT` inside `libllama`. Returns `Ok(Some(total_elems))` only for single-batch text
/// prefill, `Ok(None)` when not applicable, or `Err` with an explicit diagnostic when a fallback
/// would be unsafe.
pub fn check_final_norm_ith_fallback(
    targets: &[HiddenStateTarget],
    used_multimodal: bool,
    n_tokens: usize,
    n_batch: usize,
    n_embd: usize,
) -> Result<Option<usize>, EngineError> {
    if targets != [HiddenStateTarget::FinalNorm] || n_embd == 0 {
        return Ok(None);
    }
    if used_multimodal {
        return Err(EngineError::HiddenState(
            "target `result_norm` was not captured by cb_eval during multimodal eval; cannot safely fall back to llama_get_embeddings_ith across mtmd sub-batches"
                .into(),
        ));
    }
    if n_tokens > n_batch {
        return Err(EngineError::HiddenState(format!(
            "target `result_norm` was not captured by cb_eval and prompt length ({n_tokens} tokens) exceeds single-batch limit n_batch ({n_batch}); cannot safely fall back to llama_get_embeddings_ith"
        )));
    }
    let total_elems = n_tokens.checked_mul(n_embd).ok_or_else(|| {
        EngineError::HiddenState(format!(
            "embedding buffer size overflow for n_tokens={n_tokens}, n_embd={n_embd}"
        ))
    })?;
    Ok(Some(total_elems))
}

/// Encode an F32 slice into little-endian raw tensor bytes for `dtype` (`Bf16` or `F32`).
pub fn encode_f32_slice_as_dtype(values: &[f32], dtype: HiddenStateDtype) -> Vec<u8> {
    match dtype {
        HiddenStateDtype::Bf16 => {
            let mut out = Vec::with_capacity(values.len() * 2);
            for &v in values {
                out.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
            }
            out
        }
        HiddenStateDtype::F32 => {
            let mut out = Vec::with_capacity(values.len() * 4);
            for &v in values {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        }
    }
}

/// Encode a [`HiddenStateOutput`] into standard HuggingFace `.safetensors` binary format
/// (`hidden_states` in `BF16`|`F32` + `token_tags` in `U8` + `__metadata__`).
pub fn encode_hidden_states_safetensors(output: &HiddenStateOutput) -> Result<Vec<u8>, EngineError> {
    let hidden_bytes = output.bytes().ok_or_else(|| {
        EngineError::HiddenState(
            "cannot serialize HiddenStateOutput to safetensors: tensor bytes already materialized to spool"
                .into(),
        )
    })?;
    let expected = output.expected_tensor_bytes().ok_or_else(|| {
        EngineError::HiddenState("hidden_states byte length overflow".into())
    })?;
    if hidden_bytes.len() != expected {
        return Err(EngineError::HiddenState(format!(
            "hidden_states byte length {} does not match shape {:?} x {}",
            hidden_bytes.len(),
            output.shape,
            output.dtype.as_str()
        )));
    }

    let tags_bytes = output.token_tags.as_slice();
    let hidden_end = hidden_bytes.len();
    let tags_end = hidden_end
        .checked_add(tags_bytes.len())
        .ok_or_else(|| EngineError::HiddenState("safetensors data offset overflow".into()))?;
    let mut cursor = tags_end;

    let mut header = BTreeMap::<String, serde_json::Value>::new();
    header.insert(
        "__metadata__".into(),
        serde_json::json!({
            "format": "cozy-llama.hidden_states/1",
            "dtype": output.dtype.as_str(),
            "captured_layers": output.captured_layers.join(","),
        }),
    );
    header.insert(
        "hidden_states".into(),
        serde_json::json!({
            "dtype": output.dtype.safetensors_dtype(),
            "shape": [output.shape[0], output.shape[1]],
            "data_offsets": [0usize, hidden_end],
        }),
    );
    header.insert(
        "token_tags".into(),
        serde_json::json!({
            "dtype": "U8",
            "shape": [tags_bytes.len()],
            "data_offsets": [hidden_end, tags_end],
        }),
    );

    if let Some(mask) = output.attention_mask.as_deref() {
        let end = cursor
            .checked_add(mask.len())
            .ok_or_else(|| EngineError::HiddenState("safetensors attention_mask offset overflow".into()))?;
        header.insert(
            "attention_mask".into(),
            serde_json::json!({
                "dtype": "U8",
                "shape": [mask.len()],
                "data_offsets": [cursor, end],
            }),
        );
        cursor = end;
    }

    let image_pad_bytes: Option<Vec<u8>> = output
        .image_pad_mask
        .as_deref()
        .map(|m| m.iter().map(|&b| u8::from(b)).collect());
    if let Some(ref imask) = image_pad_bytes {
        let end = cursor
            .checked_add(imask.len())
            .ok_or_else(|| EngineError::HiddenState("safetensors image_pad_mask offset overflow".into()))?;
        header.insert(
            "image_pad_mask".into(),
            serde_json::json!({
                "dtype": "U8",
                "shape": [imask.len()],
                "data_offsets": [cursor, end],
            }),
        );
        cursor = end;
    }

    let header_json = serde_json::to_vec(&header).map_err(|e| {
        EngineError::HiddenState(format!("serialize safetensors header: {e}"))
    })?;
    let header_len = u64::try_from(header_json.len()).map_err(|_| {
        EngineError::HiddenState("safetensors header exceeds u64".into())
    })?;

    let total_len = 8usize
        .checked_add(header_json.len())
        .and_then(|n| n.checked_add(cursor))
        .ok_or_else(|| EngineError::HiddenState("safetensors file size overflow".into()))?;
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(&header_json);
    out.extend_from_slice(hidden_bytes);
    out.extend_from_slice(tags_bytes);
    if let Some(mask) = output.attention_mask.as_deref() {
        out.extend_from_slice(mask);
    }
    if let Some(ref imask) = image_pad_bytes {
        out.extend_from_slice(imask);
    }
    Ok(out)
}

/// Validate a single spool artifact filename against path traversal, separators, and NUL bytes.
pub fn validate_spool_filename(filename: &str) -> Result<(), EngineError> {
    if filename.is_empty() {
        return Err(EngineError::HiddenState(
            "spool artifact filename must not be empty".into(),
        ));
    }
    if filename.contains('\0') || filename.contains('/') || filename.contains('\\') {
        return Err(EngineError::HiddenState(format!(
            "spool artifact filename `{filename}` contains forbidden path separator or NUL byte"
        )));
    }
    if filename == "." || filename == ".." || filename.starts_with("..") {
        return Err(EngineError::HiddenState(format!(
            "spool artifact filename `{filename}` is a path traversal"
        )));
    }
    let mut comps = Path::new(filename).components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(_)), None) => Ok(()),
        _ => Err(EngineError::HiddenState(format!(
            "spool artifact filename `{filename}` must be a single normal filename"
        ))),
    }
}

/// Validate `spool` directory and `filename` against path traversal and symlink redirection.
///
/// Refuses:
/// - Any `..` component in `spool` or `filename`.
/// - Any symlink on `spool` itself or an existing target file at `<spool>/<filename>`.
/// - Any parent-directory mismatch after canonicalizing `spool`.
pub fn resolve_safe_spool_path(spool: &Path, filename: &str) -> Result<PathBuf, EngineError> {
    validate_spool_filename(filename)?;

    if spool.as_os_str().is_empty() {
        return Err(EngineError::HiddenState(
            "spool directory path must not be empty".into(),
        ));
    }
    for comp in spool.components() {
        if matches!(comp, Component::ParentDir) {
            return Err(EngineError::HiddenState(format!(
                "spool path `{}` must not contain `..` traversal components",
                spool.display()
            )));
        }
    }

    // Walk every existing prefix component of `spool` and reject any symlinked intermediate
    // parent directory OR symlinked spool directory BEFORE calling `create_dir_all`.
    // (On macOS, OS-owned root links `/var` -> `/private/var` and `/tmp` -> `/private/tmp` are
    // standard system paths returned by `std::env::temp_dir()`.)
    let mut probe = PathBuf::new();
    for comp in spool.components() {
        probe.push(comp);
        if let Ok(meta) = fs::symlink_metadata(&probe)
            && meta.file_type().is_symlink()
        {
            #[cfg(target_os = "macos")]
            let is_macos_root_alias =
                probe == Path::new("/var") || probe == Path::new("/tmp");
            #[cfg(not(target_os = "macos"))]
            let is_macos_root_alias = false;

            if !is_macos_root_alias {
                return Err(EngineError::HiddenState(format!(
                    "spool path `{}` traverses symlink `{}`",
                    spool.display(),
                    probe.display()
                )));
            }
        }
    }

    if let Ok(meta) = fs::symlink_metadata(spool) {
        if meta.file_type().is_symlink() {
            return Err(EngineError::HiddenState(format!(
                "spool directory `{}` must not be a symlink",
                spool.display()
            )));
        }
        if !meta.is_dir() {
            return Err(EngineError::HiddenState(format!(
                "spool path `{}` exists and is not a directory",
                spool.display()
            )));
        }
    } else {
        fs::create_dir_all(spool).map_err(|e| {
            EngineError::HiddenState(format!("create spool dir `{}`: {e}", spool.display()))
        })?;
    }

    // Re-check after creation to close symlink race on the spool leaf itself.
    let spool_meta = fs::symlink_metadata(spool).map_err(|e| {
        EngineError::HiddenState(format!("stat spool dir `{}`: {e}", spool.display()))
    })?;
    if spool_meta.file_type().is_symlink() || !spool_meta.is_dir() {
        return Err(EngineError::HiddenState(format!(
            "spool directory `{}` must be a real directory, not a symlink",
            spool.display()
        )));
    }

    let canonical_spool = fs::canonicalize(spool).map_err(|e| {
        EngineError::HiddenState(format!("canonicalize spool dir `{}`: {e}", spool.display()))
    })?;
    let target = canonical_spool.join(filename);
    if target.parent() != Some(canonical_spool.as_path()) {
        return Err(EngineError::HiddenState(format!(
            "resolved artifact path `{}` escapes spool `{}`",
            target.display(),
            canonical_spool.display()
        )));
    }

    if let Ok(target_meta) = fs::symlink_metadata(&target) {
        if target_meta.file_type().is_symlink() {
            return Err(EngineError::HiddenState(format!(
                "refusing to write through symlink `{}` inside spool",
                target.display()
            )));
        }
        if !target_meta.is_file() {
            return Err(EngineError::HiddenState(format!(
                "spool target `{}` exists and is not a regular file",
                target.display()
            )));
        }
    }

    Ok(target)
}

/// Write pre-encoded hidden-state artifact bytes to `<spool>/<filename>`, validating against
/// path traversal and symlink redirection, and return its digest receipt.
pub fn write_encoded_hidden_states_to_spool(
    spool: &Path,
    filename: &str,
    format: HiddenStateSpoolFormat,
    bytes: &[u8],
) -> Result<SpoolWriteReceipt, EngineError> {
    let target = resolve_safe_spool_path(spool, filename)?;
    write_file_no_symlink(&target, bytes)?;
    let digest = format!("sha256:{}", hex_digest(bytes));
    Ok(SpoolWriteReceipt {
        path: target,
        filename: filename.to_owned(),
        format,
        digest,
        length: bytes.len() as u64,
    })
}

/// Write a [`HiddenStateOutput`] to `<spool>/<filename>` in `.safetensors` or raw `.bin` format,
/// validating against path traversal and symlink redirection, and return its digest receipt.
pub fn write_hidden_states_to_spool(
    spool: &Path,
    filename: &str,
    format: HiddenStateSpoolFormat,
    output: &HiddenStateOutput,
) -> Result<SpoolWriteReceipt, EngineError> {
    match format {
        HiddenStateSpoolFormat::Safetensors => {
            let bytes = encode_hidden_states_safetensors(output)?;
            write_encoded_hidden_states_to_spool(spool, filename, format, &bytes)
        }
        HiddenStateSpoolFormat::Bin => {
            let bytes = output.bytes().ok_or_else(|| {
                EngineError::HiddenState(
                    "hidden_states output has no in-memory bytes to write".into(),
                )
            })?;
            write_encoded_hidden_states_to_spool(spool, filename, format, bytes)
        }
    }
}

pub(crate) fn write_file_no_symlink(path: &Path, bytes: &[u8]) -> Result<(), EngineError> {
    use std::io::Write as _;

    let mut opts = fs::OpenOptions::new();
    opts.write(true).create(true).truncate(true);

    // Double-check symlink metadata on all platforms before opening.
    if let Ok(meta) = fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err(EngineError::HiddenState(format!(
            "refusing to write through symlink `{}`",
            path.display()
        )));
    }

    let mut file = platform::durable::open_nofollow(path, &opts).map_err(|e| {
        let e = std::io::Error::from(e);
        EngineError::HiddenState(format!("open spool artifact `{}`: {e}", path.display()))
    })?;
    file.write_all(bytes).map_err(|e| {
        EngineError::HiddenState(format!("write spool artifact `{}`: {e}", path.display()))
    })?;
    file.flush().map_err(|e| {
        EngineError::HiddenState(format!("flush spool artifact `{}`: {e}", path.display()))
    })?;
    Ok(())
}

// --------------------------------------------------------------------------- live libllama engine

#[cfg(feature = "llama")]
#[allow(unsafe_code)]
pub mod live {
    //! Live `libllama` model/context wrapper with strict RAII teardown order.

    use std::ffi::{c_char, c_void, CStr, CString};
    use std::io;
    use std::marker::PhantomData;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};
    use std::sync::{Arc, Mutex, OnceLock};
    use std::time::Instant;

    use tensorfs::store::Checkpoint;

    use super::{
        build_sampler_plan_with_grammar, check_final_norm_ith_fallback, compute_grown_n_ctx,
        dynamic_max_n_ctx, estimate_kv_cache_bytes, plan_text_hidden_state_batch,
        resolve_effective_drop_idx, validate_ggml_2d_tensor_layout, EngineConfig, EngineError,
        GenerationOutput, GenerationStats, GpuLayerBudget, HiddenStateCaptureState,
        HiddenStateOutput, HiddenStateSpec, HiddenStateStats, HiddenStateTarget, LoadTimings,
        SamplerStep, StopStreamBuffer, TextHiddenStateBatchPlan, MAX_GPU_LOAD_ATTEMPTS,
    };
    use crate::allocator::AllocatorBridge;
    use crate::ffi;
    use crate::loader::{self, GgufMetadataPlan};
    use crate::server::GenerationRequest;
    use crate::vision::{
        build_image_pad_mask_from_mtmd_chunks, build_token_tags_from_mtmd_chunks,
        MtmdVisionContext, MultimodalPayload, DEFAULT_MEDIA_MARKER, IMAGE_PAD_TOKEN,
        TOKEN_TAG_TEXT, VISION_END_TOKEN, VISION_START_TOKEN,
    };

    type CaptureSlot = Mutex<Option<HiddenStateCaptureState>>;
    type AbortSlot = AtomicPtr<AtomicBool>;

    /// RAII guard that points `LlamaEngine`'s `abort_callback_data` slot at the active request's
    /// `AtomicBool` for the duration of `generate()` / `extract_hidden_states()`, clearing it back
    /// to null unconditionally on return or unwind.
    struct AbortSlotGuard<'a> {
        slot: Arc<AbortSlot>,
        _marker: PhantomData<&'a AtomicBool>,
    }

    impl<'a> AbortSlotGuard<'a> {
        fn arm(slot: Option<&Arc<AbortSlot>>, cancel: Option<&'a AtomicBool>) -> Option<Self> {
            let slot = Arc::clone(slot?);
            let ptr = cancel.map_or(std::ptr::null_mut(), |flag| {
                (flag as *const AtomicBool).cast_mut()
            });
            slot.store(ptr, Ordering::Release);
            Some(Self {
                slot,
                _marker: PhantomData,
            })
        }
    }

    impl Drop for AbortSlotGuard<'_> {
        fn drop(&mut self) {
            self.slot.store(std::ptr::null_mut(), Ordering::Release);
        }
    }

    /// Lock-free `ggml_abort_callback` trampoline installed once on `LlamaEngine`'s
    /// `llama_context` so `llama_decode` / `mtmd_helper_eval_chunks` aborts mid-graph as soon as
    /// the active request's cancellation `AtomicBool` flips `true`.
    unsafe extern "C" fn llama_abort_callback(data: *mut c_void) -> bool {
        if data.is_null() {
            return false;
        }
        // SAFETY: `data` is `Arc::as_ptr(&abort_slot)` from `LlamaEngine`, which stays live until
        // strictly after `llama_free(self.ctx)` in `Drop`. Any non-null `AtomicBool` pointer
        // stored in the slot is pinned by `AbortSlotGuard` until after the FFI eval call returns.
        let slot = unsafe { &*data.cast::<AbortSlot>() };
        let flag = slot.load(Ordering::Acquire);
        if flag.is_null() {
            return false;
        }
        // SAFETY: Non-null `flag` points to the caller's live `AtomicBool` for this call.
        unsafe { (*flag).load(Ordering::Acquire) }
    }

    /// RAII guard that arms a [`CaptureSlot`] and guarantees disarming even on early error or panic.
    struct CaptureSlotGuard {
        slot: Arc<CaptureSlot>,
        disarmed: bool,
    }

    impl CaptureSlotGuard {
        fn arm(slot: Arc<CaptureSlot>, state: HiddenStateCaptureState) -> Result<Self, EngineError> {
            {
                let mut guard = slot
                    .lock()
                    .map_err(|_| EngineError::HiddenState("capture slot lock poisoned".into()))?;
                *guard = Some(state);
            }
            Ok(Self {
                slot,
                disarmed: false,
            })
        }

        fn disarm_and_take(mut self) -> Result<HiddenStateCaptureState, EngineError> {
            self.disarmed = true;
            let mut guard = self
                .slot
                .lock()
                .map_err(|_| EngineError::HiddenState("capture slot lock poisoned".into()))?;
            guard.take().ok_or_else(|| {
                EngineError::HiddenState("capture slot unexpectedly empty".into())
            })
        }
    }

    impl Drop for CaptureSlotGuard {
        fn drop(&mut self) {
            if !self.disarmed
                && let Ok(mut guard) = self.slot.lock()
            {
                *guard = None;
            }
        }
    }

    /// Unwind-safe `ggml_backend_sched_eval_callback` trampoline installed once on `LlamaEngine`'s
    /// `llama_context`. When no hidden-state extraction is active (`CaptureSlot` is `None`),
    /// returns `false` on `ask == true` in one check with zero tensor copies.
    unsafe extern "C" fn hidden_state_eval_callback(
        tensor: *mut ffi::GgmlTensor,
        ask: bool,
        user_data: *mut c_void,
    ) -> bool {
        if tensor.is_null() || user_data.is_null() {
            return false;
        }
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // SAFETY: `user_data` is `Arc::as_ptr(&capture_slot)` from `LlamaEngine`, which stays
            // live until after `llama_free(self.ctx)` in `Drop` (no `Box`/`Unique` aliasing UB).
            let slot = unsafe { &*user_data.cast::<CaptureSlot>() };
            let Ok(mut guard) = slot.lock() else {
                return false;
            };
            let Some(state) = guard.as_mut() else {
                return false;
            };

            // SAFETY: `tensor` is a live `ggml_tensor` passed by ggml's backend scheduler.
            let name_ptr = unsafe { ffi::ggml_get_name(tensor) };
            if name_ptr.is_null() {
                return false;
            }
            // SAFETY: `ggml_get_name` returns a NUL-terminated C string inside `tensor->name`.
            let Ok(name) = unsafe { CStr::from_ptr(name_ptr) }.to_str() else {
                return false;
            };

            if ask {
                return state.should_observe(name);
            }

            if !state.should_observe(name) {
                return true;
            }

            // SAFETY: `tensor` has just finished evaluating; validate backing storage & layout
            // before calling `ggml_backend_tensor_get`.
            let (ggml_type, ne, nb, nbytes, has_backing) = unsafe {
                let t = &*tensor;
                let backing_buf = !t.buffer.is_null()
                    || (!t.view_src.is_null() && !(*t.view_src).buffer.is_null());
                (
                    t.type_,
                    t.ne,
                    t.nb,
                    ffi::ggml_nbytes(tensor),
                    !t.data.is_null() && backing_buf,
                )
            };
            if !has_backing {
                state.record_error(format!(
                    "captured tensor `{name}` has null data pointer or unbacked buffer"
                ));
                return false;
            }
            let layout = match validate_ggml_2d_tensor_layout(name, ggml_type, ne, nb, nbytes) {
                Ok(l) => l,
                Err(err) => {
                    state.record_error(err.to_string());
                    return false;
                }
            };

            let Some(dense_bytes) = layout.row_bytes.checked_mul(layout.n_tokens) else {
                state.record_error(format!("captured tensor `{name}` dense byte size overflow"));
                return false;
            };
            let mut host_buf = vec![0u8; dense_bytes];
            if layout.is_contiguous {
                // SAFETY: `layout` verified dense contiguity and `dense_bytes <= nbytes`, and
                // `has_backing` verified non-null data + backing buffer.
                unsafe {
                    ffi::ggml_backend_tensor_get(
                        tensor,
                        host_buf.as_mut_ptr().cast::<c_void>(),
                        0,
                        dense_bytes,
                    );
                }
            } else {
                // Strided 2D view (e.g. `ggml_view_2d`): copy each dense row at its exact offset.
                for row in 0..layout.n_tokens {
                    let src_offset = row * layout.row_stride_bytes;
                    let dst_offset = row * layout.row_bytes;
                    // SAFETY: `validate_ggml_2d_tensor_layout` proved
                    // `src_offset + layout.row_bytes <= nbytes`, and `dst_offset + row_bytes <= dense_bytes`.
                    unsafe {
                        ffi::ggml_backend_tensor_get(
                            tensor,
                            host_buf[dst_offset..].as_mut_ptr().cast::<c_void>(),
                            src_offset,
                            layout.row_bytes,
                        );
                    }
                }
            }

            if state
                .record_raw_ggml_bytes(
                    name,
                    ggml_type,
                    layout.hidden_dim,
                    layout.n_tokens,
                    &host_buf,
                )
                .is_err()
            {
                return false;
            }
            if state.should_early_exit() {
                state.mark_early_exited();
                return false;
            }
            true
        }))
        .unwrap_or(false)
    }

    struct EmbeddingsModeGuard {
        ctx: *mut ffi::LlamaContext,
    }

    impl Drop for EmbeddingsModeGuard {
        fn drop(&mut self) {
            if !self.ctx.is_null() {
                // SAFETY: Restore standard decode mode after hidden-state extraction completes.
                unsafe { ffi::llama_set_embeddings(self.ctx, false) };
            }
        }
    }

    static LLAMA_BACKEND_INIT: OnceLock<()> = OnceLock::new();

    /// Initialize `libllama` + `ggml` backends once per process.
    ///
    /// When using `--features cuda,llama`, callers MUST call
    /// `AllocatorBridge::install_on_ggml_cuda(device)` BEFORE the first call to `init_backend()`.
    pub fn init_backend() {
        LLAMA_BACKEND_INIT.get_or_init(|| {
            // SAFETY: Called once per process via `OnceLock` before any model/context creation.
            unsafe {
                ffi::llama_backend_init();
            }
        });
    }

    struct SamplerGuard {
        ptr: *mut ffi::LlamaSampler,
    }

    impl Drop for SamplerGuard {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                // SAFETY: `self.ptr` was allocated by `llama_sampler_chain_init` and is freed once.
                unsafe {
                    ffi::llama_sampler_free(self.ptr);
                }
            }
        }
    }

    struct BatchGuard {
        batch: ffi::LlamaBatch,
    }

    impl Drop for BatchGuard {
        fn drop(&mut self) {
            // SAFETY: `self.batch` was allocated by `llama_batch_init` and is freed once.
            unsafe {
                ffi::llama_batch_free(self.batch);
            }
        }
    }

    /// Live `libllama` model + context pair (with optional `libmtmd` vision projector and
    /// zero-overhead `cb_eval` hidden-state capture trampoline).
    ///
    /// Strict teardown invariant enforced in [`Drop`]: `llama_free(ctx)` and `mtmd_free(mtmd)`
    /// ALWAYS run BEFORE `llama_model_free(model)` and BEFORE dropping `capture_slot`, releasing
    /// every KV cache, compute pool, cuBLAS workspace, projector buffer, and weight buffer before
    /// the caller verifies `active_allocations == 0` and uninstalls the external `varena` allocator.
    pub struct LlamaEngine {
        ctx: *mut ffi::LlamaContext,
        model: *mut ffi::LlamaModel,
        vocab: *const ffi::LlamaVocab,
        mtmd: Option<MtmdVisionContext>,
        loaded_mmproj_path: Option<PathBuf>,
        pending_mmproj_path: Option<PathBuf>,
        // Arc-backed slot whose stable pointer (`Arc::as_ptr`) is passed to
        // `llama_context_params::cb_eval_user_data` ONLY when hidden-state capture is active
        // (avoids `Box`/`Unique` aliasing UB on move). Dropped strictly AFTER `llama_free(self.ctx)`.
        capture_slot: Option<Arc<CaptureSlot>>,
        /// Whether `self.ctx` currently has `hidden_state_eval_callback` installed. Kept `false`
        /// during plain generation so `ggml_backend_sched` skips per-node eval callbacks and
        /// per-split synchronizations (`cr-384`).
        cb_eval_installed: bool,
        // Arc-backed lock-free abort flag pointer slot passed to
        // `llama_context_params::abort_callback_data`. Dropped strictly AFTER `llama_free(self.ctx)`.
        abort_slot: Option<Arc<AbortSlot>>,
        n_ctx: u32,
        /// Baseline default context window to shrink back to after large requests / on pressure (LE-2).
        base_n_ctx: u32,
        n_batch: u32,
        n_ubatch: u32,
        n_embd: usize,
        n_layer: usize,
        filled_bytes: u64,
        model_size_bytes: u64,
        model_desc: String,
        device: i32,
        n_threads: i32,
        use_gpu: bool,
        offload_kqv: bool,
        flash_attn: ffi::LlamaFlashAttnType,
        kv_bytes_at_4k: u64,
        load_timings: LoadTimings,
        // Keep the bridge alive at least as long as `ctx` and `model` so `ggml-cuda` free
        // callbacks invoked during `Drop` always observe a live `AllocatorBridge`.
        _allocator: Option<Arc<AllocatorBridge>>,
    }

    // SAFETY: `LlamaEngine` owns exclusive access to its `llama_context`, `llama_model`, and
    // optional `mtmd_context`; all inference calls require `&mut self`.
    unsafe impl Send for LlamaEngine {}

    impl Drop for LlamaEngine {
        fn drop(&mut self) {
            // 1. Free `mtmd` projector before `llama_model` (mtmd borrows `text_model`).
            self.mtmd = None;
            // 2. SAFETY: Strict teardown order — free context (KV/scratch/backend pools) BEFORE
            // model (weight buffers) and BEFORE releasing `capture_slot`.
            unsafe {
                if !self.ctx.is_null() {
                    ffi::llama_free(self.ctx);
                    self.ctx = std::ptr::null_mut();
                }
                self.capture_slot = None;
                self.abort_slot = None;
                if !self.model.is_null() {
                    ffi::llama_model_free(self.model);
                    self.model = std::ptr::null_mut();
                }
            }
        }
    }

    impl LlamaEngine {
        /// Load a model directly from a TensorFS `cozytensors` checkpoint in memory via
        /// `llama_model_init_from_user`.
        ///
        /// Automatically budgets `n_gpu_layers` against available GPU VRAM when
        /// `config.n_gpu_layers < 0` (keeping `-1` / full offload whenever weights + KV + scratch
        /// fit, and overflowing excess transformer layers to CPU when loading e.g. a 27 GB model
        /// on a 24 GB GPU), retrying with progressively fewer GPU layers if allocation still fails.
        pub fn load_from_checkpoint(
            checkpoint: &Checkpoint,
            plan: &GgufMetadataPlan,
            config: &EngineConfig,
            allocator: Option<Arc<AllocatorBridge>>,
        ) -> Result<Self, EngineError> {
            Self::load_from_checkpoint_with_cache(checkpoint, plan, config, allocator, None)
        }

        /// Load a model directly from a TensorFS `cozytensors` checkpoint while optionally
        /// teeing transcoded tensor bytes into an atomic [`crate::gguf_cache::GgufWriteThroughSession`].
        pub fn load_from_checkpoint_with_cache(
            checkpoint: &Checkpoint,
            plan: &GgufMetadataPlan,
            config: &EngineConfig,
            allocator: Option<Arc<AllocatorBridge>>,
            cache_writer: Option<&mut crate::gguf_cache::GgufWriteThroughSession>,
        ) -> Result<Self, EngineError> {
            Self::load_from_checkpoint_with_cache_and_lora(
                checkpoint,
                plan,
                config,
                allocator,
                cache_writer,
                None,
            )
        }

        /// Load a model directly from a TensorFS `cozytensors` checkpoint with optional PEFT
        /// [`crate::lora::LoraOverlay`] baking and write-through GGUF disk caching.
        pub fn load_from_checkpoint_with_cache_and_lora(
            checkpoint: &Checkpoint,
            plan: &GgufMetadataPlan,
            config: &EngineConfig,
            allocator: Option<Arc<AllocatorBridge>>,
            cache_writer: Option<&mut crate::gguf_cache::GgufWriteThroughSession>,
            lora: Option<&crate::lora::LoraOverlay>,
        ) -> Result<Self, EngineError> {
            Self::load_from_checkpoint_with_cache_lora_and_pinned(
                checkpoint,
                plan,
                config,
                allocator,
                cache_writer,
                lora,
                None,
            )
        }

        /// Load a model directly from a TensorFS `cozytensors` checkpoint with optional PEFT
        /// [`crate::lora::LoraOverlay`] baking, write-through GGUF disk caching, and in-flight
        /// capture into a [`loader::PinnedModelWeightsBuilder`] for zero-copy warm reloads.
        pub fn load_from_checkpoint_with_cache_lora_and_pinned(
            checkpoint: &Checkpoint,
            plan: &GgufMetadataPlan,
            config: &EngineConfig,
            allocator: Option<Arc<AllocatorBridge>>,
            mut cache_writer: Option<&mut crate::gguf_cache::GgufWriteThroughSession>,
            lora: Option<&crate::lora::LoraOverlay>,
            mut pinned_builder: Option<&mut loader::PinnedModelWeightsBuilder>,
        ) -> Result<Self, EngineError> {
            init_backend();

            let initial_avail_vram =
                super::initial_available_vram_bytes(allocator.as_deref(), config.main_gpu);
            let budget = GpuLayerBudget::from_plan(plan, config, initial_avail_vram);

            if budget.place_ple_on_cpu {
                tracing::info!(
                    device = config.main_gpu,
                    arch = plan.architecture().unwrap_or("unknown"),
                    ple_cpu_mib = budget.ple_cpu_bytes / (1024 * 1024),
                    gpu_weight_mib =
                        plan.total_weight_bytes().saturating_sub(budget.ple_cpu_bytes)
                            / (1024 * 1024),
                    planned_n_gpu_layers = budget.planned_ngl,
                    "placing PLE embedding table on CPU host RAM while offloading decoder layers to GPU"
                );
            }

            if !budget.moe_cpu_expert_layers.is_empty() {
                tracing::info!(
                    device = config.main_gpu,
                    total_weight_mib = plan.total_weight_bytes() / (1024 * 1024),
                    moe_cpu_expert_mib = budget.moe_cpu_expert_bytes / (1024 * 1024),
                    moe_cpu_expert_layers = budget.moe_cpu_expert_layers.len(),
                    total_moe_layers = budget.all_moe_layers.len(),
                    avail_vram_mib = initial_avail_vram.unwrap_or(0) / (1024 * 1024),
                    planned_n_gpu_layers = budget.planned_ngl,
                    n_threads = super::resolved_cpu_threads(config.n_threads),
                    "offloading routed MoE expert tensors to CPU while keeping attention, KV, routers, and shared experts on GPU"
                );
            } else if config.n_gpu_layers < 0
                && budget.planned_ngl >= 0
                && (budget.planned_ngl as usize) < budget.n_layers
            {
                tracing::warn!(
                    device = config.main_gpu,
                    total_weight_mib = plan.total_weight_bytes() / (1024 * 1024),
                    ple_cpu_mib = budget.ple_cpu_bytes / (1024 * 1024),
                    avail_vram_mib = initial_avail_vram.unwrap_or(0) / (1024 * 1024),
                    mmproj_mib = budget.mmproj_vram_bytes / (1024 * 1024),
                    n_layers = budget.n_layers,
                    planned_n_gpu_layers = budget.planned_ngl,
                    n_threads = super::resolved_cpu_threads(config.n_threads),
                    "budgeted partial GPU layer offload for model exceeding GPU VRAM"
                );
            }

            let mut attempt_ngl = budget.planned_ngl;
            let mut attempt_moe_cpu_layers = budget.moe_cpu_expert_layers.len();
            let mut last_err: Option<EngineError> = None;

            for attempt in 0..MAX_GPU_LOAD_ATTEMPTS {
                let moe_override_pattern =
                    budget.moe_override_pattern_for_attempt(attempt_ngl, attempt_moe_cpu_layers);
                let attempt_cfg = budget.attempt_config(
                    config,
                    attempt,
                    attempt_ngl,
                    moe_override_pattern.is_some(),
                    initial_avail_vram,
                    plan,
                );

                budget.admit_llm_attempt(plan, attempt_ngl, attempt_moe_cpu_layers, 0)?;
                let t_model = Instant::now();
                let gguf = loader::live::build_gguf_context(plan)?;
                let async_cuda_device =
                    (attempt_cfg.n_gpu_layers != 0).then_some(attempt_cfg.main_gpu);
                let fill_ctx = loader::live::FillContext::new_with_cache_lora_pinned_and_device(
                    checkpoint,
                    plan,
                    cache_writer.as_deref_mut(),
                    lora,
                    pinned_builder.as_deref_mut(),
                    async_cuda_device,
                );
                let borrowed_cpu_buft = if budget.place_ple_on_cpu {
                    loader::live::BorrowedCpuBuftGuard::from_fill_context(&fill_ctx)
                } else {
                    None
                };
                let is_partial_cpu_offload =
                    (attempt_ngl >= 0 && (attempt_ngl as usize) < budget.n_layers)
                        || moe_override_pattern.is_some();
                let owned_mparams = OwnedModelParams::new_with_borrowed_cpu_buft(
                    &attempt_cfg,
                    budget.place_ple_on_cpu,
                    false,
                    false,
                    is_partial_cpu_offload,
                    moe_override_pattern.as_deref(),
                    borrowed_cpu_buft,
                );
                let mparams = owned_mparams.as_raw();

                let model = fill_ctx.run_with_prefetch(|| {
                    // SAFETY: `gguf.gguf` is a valid in-memory `gguf_context`, `fill_tensor_data`
                    // is an unwind-safe C-ABI callback, `owned_mparams` keeps
                    // `tensor_buft_overrides` and any borrowed-CPU placement buffer type alive,
                    // and `fill_ctx` outlives `llama_model_init_from_user`.
                    unsafe {
                        ffi::llama_model_init_from_user(
                            gguf.gguf,
                            Some(loader::live::fill_tensor_data),
                            (&fill_ctx as *const loader::live::FillContext<'_>)
                                .cast::<c_void>()
                                .cast_mut(),
                            mparams,
                        )
                    }
                });
                drop(owned_mparams);

                // Synchronize any pipelined async H2D transfers unconditionally before inspecting
                // `model` or releasing `fill_ctx` (sync errors are recorded in `fill_ctx.error()`).
                let _ = fill_ctx.finish_async_uploads();

                // Release temporary GGUF/ggml descriptor metadata immediately after model load.
                drop(gguf);
                let model_load_ms = t_model.elapsed().as_secs_f64() * 1000.0;

                if let Some(fill_err) = fill_ctx.error() {
                    if !model.is_null() {
                        // SAFETY: Free partially initialized model before surfacing tensor fill error.
                        unsafe {
                            ffi::llama_model_free(model);
                        }
                    }
                    return Err(EngineError::ModelLoad(format!(
                        "tensor fill failed: {fill_err}"
                    )));
                }

                if model.is_null() {
                    let err = EngineError::ModelLoad(
                        "llama_model_init_from_user returned null".into(),
                    );
                    if !budget.allow_retry {
                        return Err(err);
                    }
                    if let Some(ref alloc) = allocator {
                        let _ = alloc.reclaim_idle(config.main_gpu);
                    }
                    let free_vram = allocator
                        .as_ref()
                        .and_then(|a| a.device_vram_room(config.main_gpu))
                        .map(|(free, _)| free);
                    let Some((next_ngl, next_moe)) = budget.resolve_retry(
                        attempt,
                        attempt_ngl,
                        attempt_moe_cpu_layers,
                        plan,
                        config,
                        free_vram,
                    ) else {
                        return Err(err);
                    };
                    tracing::warn!(
                        attempt,
                        attempted_n_gpu_layers = attempt_ngl,
                        retry_n_gpu_layers = next_ngl,
                        attempted_moe_cpu_layers = attempt_moe_cpu_layers,
                        retry_moe_cpu_layers = next_moe,
                        total_weight_mib = plan.total_weight_bytes() / (1024 * 1024),
                        "llama_model_init_from_user returned null; retrying with reduced GPU placement"
                    );
                    attempt_ngl = next_ngl;
                    attempt_moe_cpu_layers = next_moe;
                    last_err = Some(err);
                    continue;
                }

                let filled_bytes = fill_ctx.filled_bytes();
                let load_gbps = if model_load_ms > 0.0 {
                    (filled_bytes as f64) / (model_load_ms / 1000.0) / 1e9
                } else {
                    0.0
                };
                let timings = LoadTimings {
                    metadata_plan_ms: 0.0,
                    disk_to_host_ms: Some(fill_ctx.disk_to_host_ms()),
                    host_to_device_ms: Some(fill_ctx.host_to_device_ms()),
                    model_load_ms,
                    context_init_ms: 0.0,
                    weight_bytes_loaded: filled_bytes,
                    load_gbps,
                };
                match Self::finish_init(
                    model,
                    filled_bytes,
                    timings,
                    &attempt_cfg,
                    allocator.clone(),
                    Some(estimate_kv_cache_bytes(plan, 4096)),
                ) {
                    Ok(engine) => return Ok(engine),
                    Err(err @ EngineError::ContextInit(_)) if budget.allow_retry => {
                        if let Some(ref alloc) = allocator {
                            let _ = alloc.reclaim_idle(config.main_gpu);
                        }
                        let free_vram = allocator
                            .as_ref()
                            .and_then(|a| a.device_vram_room(config.main_gpu))
                            .map(|(free, _)| free);
                        let Some((next_ngl, next_moe)) = budget.resolve_retry(
                            attempt,
                            attempt_ngl,
                            attempt_moe_cpu_layers,
                            plan,
                            config,
                            free_vram,
                        ) else {
                            return Err(err);
                        };
                        tracing::warn!(
                            attempt,
                            attempted_n_gpu_layers = attempt_ngl,
                            retry_n_gpu_layers = next_ngl,
                            attempted_moe_cpu_layers = attempt_moe_cpu_layers,
                            retry_moe_cpu_layers = next_moe,
                            error = %err,
                            "llama_init_from_model failed on tight GPU; retrying with reduced GPU placement"
                        );
                        attempt_ngl = next_ngl;
                        attempt_moe_cpu_layers = next_moe;
                        last_err = Some(err);
                    }
                    Err(err) => return Err(err),
                }
            }

            Err(last_err.unwrap_or_else(|| {
                EngineError::ModelLoad("llama_model_init_from_user returned null".into())
            }))
        }

        /// Warm-reload a model directly from a page-locked [`loader::PinnedModelWeights`] host-RAM
        /// cache via `llama_model_init_from_user` + [`loader::live::fill_tensor_data_pinned`]
        /// (zero disk I/O, zero `mmap` page faults, zero `Vec<u8>` bounce, zero transcoding) with
        /// the exact same VRAM-aware [`GpuLayerBudget`] + OOM step-down retry loop.
        pub fn load_from_pinned_weights(
            plan: &GgufMetadataPlan,
            pinned_weights: &loader::PinnedModelWeights,
            config: &EngineConfig,
            allocator: Option<Arc<AllocatorBridge>>,
        ) -> Result<Self, EngineError> {
            Self::load_from_pinned_weights_with_fallback(
                plan,
                pinned_weights,
                None,
                None,
                config,
                allocator,
            )
        }

        /// Same as [`Self::load_from_pinned_weights`], with an optional TensorFS fallback source
        /// for CPU-resident PLE / Engram embedding tables (`per_layer_token_embd.*`,
        /// `engram_embd.*`) that are intentionally excluded from pinned host RAM.
        pub fn load_from_pinned_weights_with_fallback(
            plan: &GgufMetadataPlan,
            pinned_weights: &loader::PinnedModelWeights,
            fallback_checkpoint: Option<&Checkpoint>,
            fallback_lora: Option<&crate::lora::LoraOverlay>,
            config: &EngineConfig,
            allocator: Option<Arc<AllocatorBridge>>,
        ) -> Result<Self, EngineError> {
            init_backend();

            let initial_avail_vram =
                super::initial_available_vram_bytes(allocator.as_deref(), config.main_gpu);
            let budget = GpuLayerBudget::from_plan(plan, config, initial_avail_vram);

            if !budget.moe_cpu_expert_layers.is_empty() {
                tracing::info!(
                    device = config.main_gpu,
                    total_weight_mib = plan.total_weight_bytes() / (1024 * 1024),
                    moe_cpu_expert_mib = budget.moe_cpu_expert_bytes / (1024 * 1024),
                    moe_cpu_expert_layers = budget.moe_cpu_expert_layers.len(),
                    total_moe_layers = budget.all_moe_layers.len(),
                    avail_vram_mib = initial_avail_vram.unwrap_or(0) / (1024 * 1024),
                    planned_n_gpu_layers = budget.planned_ngl,
                    n_threads = super::resolved_cpu_threads(config.n_threads),
                    "offloading routed MoE expert tensors to CPU for pinned-RAM model while keeping attention, KV, routers, and shared experts on GPU"
                );
            } else if config.n_gpu_layers < 0
                && budget.planned_ngl >= 0
                && (budget.planned_ngl as usize) < budget.n_layers
            {
                tracing::warn!(
                    device = config.main_gpu,
                    total_weight_mib = plan.total_weight_bytes() / (1024 * 1024),
                    avail_vram_mib = initial_avail_vram.unwrap_or(0) / (1024 * 1024),
                    mmproj_mib = budget.mmproj_vram_bytes / (1024 * 1024),
                    n_layers = budget.n_layers,
                    planned_n_gpu_layers = budget.planned_ngl,
                    n_threads = super::resolved_cpu_threads(config.n_threads),
                    "budgeted partial GPU layer offload for pinned-RAM model exceeding GPU VRAM"
                );
            }

            let mut attempt_ngl = budget.planned_ngl;
            let mut attempt_moe_cpu_layers = budget.moe_cpu_expert_layers.len();
            let mut last_err: Option<EngineError> = None;

            for attempt in 0..MAX_GPU_LOAD_ATTEMPTS {
                let moe_override_pattern =
                    budget.moe_override_pattern_for_attempt(attempt_ngl, attempt_moe_cpu_layers);
                let attempt_cfg = budget.attempt_config(
                    config,
                    attempt,
                    attempt_ngl,
                    moe_override_pattern.is_some(),
                    initial_avail_vram,
                    plan,
                );

                let t_model = Instant::now();
                let gguf = loader::live::build_gguf_context(plan)?;
                let async_cuda_device =
                    (attempt_cfg.n_gpu_layers != 0).then_some(attempt_cfg.main_gpu);
                let fill_ctx = loader::live::PinnedFillContext::new_with_fallback_and_device(
                    pinned_weights,
                    fallback_checkpoint,
                    Some(plan),
                    fallback_lora,
                    async_cuda_device,
                );
                let borrowed_cpu_buft = if budget.place_ple_on_cpu {
                    loader::live::BorrowedCpuBuftGuard::from_pinned_weights(pinned_weights)
                } else {
                    None
                };
                let borrowed = if borrowed_cpu_buft.is_some() {
                    pinned_weights.pageable_byte_len() as u64
                } else {
                    0
                };
                budget.admit_llm_attempt(plan, attempt_ngl, attempt_moe_cpu_layers, borrowed)?;
                let is_partial_cpu_offload =
                    (attempt_ngl >= 0 && (attempt_ngl as usize) < budget.n_layers)
                        || moe_override_pattern.is_some();
                let owned_mparams = OwnedModelParams::new_with_borrowed_cpu_buft(
                    &attempt_cfg,
                    budget.place_ple_on_cpu,
                    false,
                    true,
                    is_partial_cpu_offload,
                    moe_override_pattern.as_deref(),
                    borrowed_cpu_buft,
                );
                let mparams = owned_mparams.as_raw();

                // SAFETY: `gguf.gguf` is a valid in-memory `gguf_context`,
                // `fill_tensor_data_pinned` is an unwind-safe C-ABI callback, `owned_mparams`
                // keeps `tensor_buft_overrides` and any borrowed-CPU placement buffer type alive,
                // and `fill_ctx` (borrowing immutable `pinned_weights`) outlives
                // `llama_model_init_from_user`.
                let model = unsafe {
                    ffi::llama_model_init_from_user(
                        gguf.gguf,
                        Some(loader::live::fill_tensor_data_pinned),
                        (&fill_ctx as *const loader::live::PinnedFillContext<'_>)
                            .cast::<c_void>()
                            .cast_mut(),
                        mparams,
                    )
                };
                drop(owned_mparams);

                // Single end-of-load barrier for all pipelined async H2D copies (runs
                // unconditionally before `model` use or drop; errors surface via `fill_ctx.error()`).
                let _ = fill_ctx.finish_async_uploads();

                drop(gguf);
                let model_load_ms = t_model.elapsed().as_secs_f64() * 1000.0;

                if let Some(fill_err) = fill_ctx.error() {
                    if !model.is_null() {
                        // SAFETY: Free partially initialized model before surfacing tensor fill error.
                        unsafe {
                            ffi::llama_model_free(model);
                        }
                    }
                    return Err(EngineError::ModelLoad(format!(
                        "pinned tensor fill failed: {fill_err}"
                    )));
                }

                if model.is_null() {
                    let err = EngineError::ModelLoad(
                        "llama_model_init_from_user (pinned) returned null".into(),
                    );
                    if !budget.allow_retry {
                        return Err(err);
                    }
                    if let Some(ref alloc) = allocator {
                        let _ = alloc.reclaim_idle(config.main_gpu);
                    }
                    let free_vram = allocator
                        .as_ref()
                        .and_then(|a| a.device_vram_room(config.main_gpu))
                        .map(|(free, _)| free);
                    let Some((next_ngl, next_moe)) = budget.resolve_retry(
                        attempt,
                        attempt_ngl,
                        attempt_moe_cpu_layers,
                        plan,
                        config,
                        free_vram,
                    ) else {
                        return Err(err);
                    };
                    tracing::warn!(
                        attempt,
                        attempted_n_gpu_layers = attempt_ngl,
                        retry_n_gpu_layers = next_ngl,
                        attempted_moe_cpu_layers = attempt_moe_cpu_layers,
                        retry_moe_cpu_layers = next_moe,
                        total_weight_mib = plan.total_weight_bytes() / (1024 * 1024),
                        "llama_model_init_from_user (pinned) returned null; retrying with reduced GPU placement"
                    );
                    attempt_ngl = next_ngl;
                    attempt_moe_cpu_layers = next_moe;
                    last_err = Some(err);
                    continue;
                }

                let filled_bytes = fill_ctx.filled_bytes();
                let zero_copy_cpu_mib = fill_ctx.zero_copy_cpu_bytes() / (1024 * 1024);
                let async_h2d_mib = fill_ctx.async_h2d_bytes() / (1024 * 1024);
                let h2d_ms = fill_ctx.host_to_device_ms();
                let load_gbps = if model_load_ms > 0.0 {
                    (filled_bytes as f64) / (model_load_ms / 1000.0) / 1e9
                } else {
                    0.0
                };
                tracing::info!(
                    device = attempt_cfg.main_gpu,
                    filled_mib = filled_bytes / (1024 * 1024),
                    async_h2d_mib,
                    zero_copy_cpu_mib,
                    h2d_ms,
                    model_load_ms,
                    load_gbps,
                    "completed pinned host-RAM model reload"
                );
                let timings = LoadTimings {
                    metadata_plan_ms: 0.0,
                    disk_to_host_ms: Some(0.0),
                    host_to_device_ms: Some(h2d_ms),
                    model_load_ms,
                    context_init_ms: 0.0,
                    weight_bytes_loaded: filled_bytes,
                    load_gbps,
                };
                match Self::finish_init(
                    model,
                    filled_bytes,
                    timings,
                    &attempt_cfg,
                    allocator.clone(),
                    Some(estimate_kv_cache_bytes(plan, 4096)),
                ) {
                    Ok(engine) => return Ok(engine),
                    Err(err @ EngineError::ContextInit(_)) if budget.allow_retry => {
                        if let Some(ref alloc) = allocator {
                            let _ = alloc.reclaim_idle(config.main_gpu);
                        }
                        let free_vram = allocator
                            .as_ref()
                            .and_then(|a| a.device_vram_room(config.main_gpu))
                            .map(|(free, _)| free);
                        let Some((next_ngl, next_moe)) = budget.resolve_retry(
                            attempt,
                            attempt_ngl,
                            attempt_moe_cpu_layers,
                            plan,
                            config,
                            free_vram,
                        ) else {
                            return Err(err);
                        };
                        tracing::warn!(
                            attempt,
                            attempted_n_gpu_layers = attempt_ngl,
                            retry_n_gpu_layers = next_ngl,
                            attempted_moe_cpu_layers = attempt_moe_cpu_layers,
                            retry_moe_cpu_layers = next_moe,
                            error = %err,
                            "llama_init_from_model (pinned) failed on tight GPU; retrying with reduced GPU placement"
                        );
                        attempt_ngl = next_ngl;
                        attempt_moe_cpu_layers = next_moe;
                        last_err = Some(err);
                    }
                    Err(err) => return Err(err),
                }
            }

            Err(last_err.unwrap_or_else(|| {
                EngineError::ModelLoad("llama_model_init_from_user (pinned) returned null".into())
            }))
        }

        /// Load a cached `.gguf` file on disk via `llama_model_load_from_file` with
        /// `LlamaLoadMode::Mmap` and the exact same VRAM-aware [`plan_n_gpu_layers`] + OOM
        /// step-down retry loop and `mmproj` attachment as [`Self::load_from_checkpoint`].
        pub fn load_from_gguf_file_with_plan(
            path: &Path,
            plan: &GgufMetadataPlan,
            config: &EngineConfig,
            allocator: Option<Arc<AllocatorBridge>>,
        ) -> Result<Self, EngineError> {
            init_backend();

            let path_str = path.to_str().ok_or_else(|| {
                EngineError::ModelLoad(format!("non-UTF-8 GGUF path: {}", path.display()))
            })?;
            let cpath = CString::new(path_str).map_err(|_| {
                EngineError::ModelLoad(format!("GGUF path contains NUL: {path_str}"))
            })?;

            let initial_avail_vram =
                super::initial_available_vram_bytes(allocator.as_deref(), config.main_gpu);
            let budget = GpuLayerBudget::from_plan(plan, config, initial_avail_vram);

            if !budget.moe_cpu_expert_layers.is_empty() {
                tracing::info!(
                    device = config.main_gpu,
                    path = %path.display(),
                    total_weight_mib = plan.total_weight_bytes() / (1024 * 1024),
                    moe_cpu_expert_mib = budget.moe_cpu_expert_bytes / (1024 * 1024),
                    moe_cpu_expert_layers = budget.moe_cpu_expert_layers.len(),
                    total_moe_layers = budget.all_moe_layers.len(),
                    avail_vram_mib = initial_avail_vram.unwrap_or(0) / (1024 * 1024),
                    planned_n_gpu_layers = budget.planned_ngl,
                    n_threads = super::resolved_cpu_threads(config.n_threads),
                    "offloading routed MoE expert tensors to CPU for cached GGUF while keeping attention, KV, routers, and shared experts on GPU"
                );
            } else if config.n_gpu_layers < 0
                && budget.planned_ngl >= 0
                && (budget.planned_ngl as usize) < budget.n_layers
            {
                tracing::warn!(
                    device = config.main_gpu,
                    path = %path.display(),
                    total_weight_mib = plan.total_weight_bytes() / (1024 * 1024),
                    avail_vram_mib = initial_avail_vram.unwrap_or(0) / (1024 * 1024),
                    mmproj_mib = budget.mmproj_vram_bytes / (1024 * 1024),
                    n_layers = budget.n_layers,
                    planned_n_gpu_layers = budget.planned_ngl,
                    n_threads = super::resolved_cpu_threads(config.n_threads),
                    "budgeted partial GPU layer offload for cached GGUF model exceeding GPU VRAM"
                );
            }

            let mut attempt_ngl = budget.planned_ngl;
            let mut attempt_moe_cpu_layers = budget.moe_cpu_expert_layers.len();
            let mut last_err: Option<EngineError> = None;

            for attempt in 0..MAX_GPU_LOAD_ATTEMPTS {
                let moe_override_pattern =
                    budget.moe_override_pattern_for_attempt(attempt_ngl, attempt_moe_cpu_layers);
                let attempt_cfg = budget.attempt_config(
                    config,
                    attempt,
                    attempt_ngl,
                    moe_override_pattern.is_some(),
                    initial_avail_vram,
                    plan,
                );

                budget.admit_llm_attempt(plan, attempt_ngl, attempt_moe_cpu_layers, 0)?;
                let is_partial_cpu_offload =
                    (attempt_ngl >= 0 && (attempt_ngl as usize) < budget.n_layers)
                        || moe_override_pattern.is_some();
                let owned_mparams = OwnedModelParams::new_with_borrowed_cpu_buft(
                    &attempt_cfg,
                    budget.place_ple_on_cpu,
                    true,
                    false,
                    is_partial_cpu_offload,
                    moe_override_pattern.as_deref(),
                    None,
                );
                let mparams = owned_mparams.as_raw();
                let t_model = Instant::now();

                // SAFETY: `cpath` is a valid NUL-terminated string, `owned_mparams` keeps
                // `tensor_buft_overrides` alive for the call, and `mparams` came from
                // `llama_model_default_params()`.
                let model = unsafe { ffi::llama_model_load_from_file(cpath.as_ptr(), mparams) };
                drop(owned_mparams);
                let model_load_ms = t_model.elapsed().as_secs_f64() * 1000.0;

                if model.is_null() {
                    let err = EngineError::ModelLoad(format!(
                        "llama_model_load_from_file returned null for {}",
                        path.display()
                    ));
                    if !budget.allow_retry {
                        return Err(err);
                    }
                    if let Some(ref alloc) = allocator {
                        let _ = alloc.reclaim_idle(config.main_gpu);
                    }
                    let free_vram = allocator
                        .as_ref()
                        .and_then(|a| a.device_vram_room(config.main_gpu))
                        .map(|(free, _)| free);
                    let Some((next_ngl, next_moe)) = budget.resolve_retry(
                        attempt,
                        attempt_ngl,
                        attempt_moe_cpu_layers,
                        plan,
                        config,
                        free_vram,
                    ) else {
                        return Err(err);
                    };
                    tracing::warn!(
                        attempt,
                        path = %path.display(),
                        attempted_n_gpu_layers = attempt_ngl,
                        retry_n_gpu_layers = next_ngl,
                        attempted_moe_cpu_layers = attempt_moe_cpu_layers,
                        retry_moe_cpu_layers = next_moe,
                        total_weight_mib = plan.total_weight_bytes() / (1024 * 1024),
                        "llama_model_load_from_file returned null; retrying with reduced GPU placement"
                    );
                    attempt_ngl = next_ngl;
                    attempt_moe_cpu_layers = next_moe;
                    last_err = Some(err);
                    continue;
                }

                // SAFETY: `model` is non-null and valid.
                let model_size = unsafe { ffi::llama_model_size(model) };
                let load_gbps = if model_load_ms > 0.0 {
                    (model_size as f64) / (model_load_ms / 1000.0) / 1e9
                } else {
                    0.0
                };
                let timings = LoadTimings {
                    metadata_plan_ms: 0.0,
                    disk_to_host_ms: None,
                    host_to_device_ms: None,
                    model_load_ms,
                    context_init_ms: 0.0,
                    weight_bytes_loaded: model_size,
                    load_gbps,
                };
                match Self::finish_init(
                    model,
                    model_size,
                    timings,
                    &attempt_cfg,
                    allocator.clone(),
                    Some(estimate_kv_cache_bytes(plan, 4096)),
                ) {
                    Ok(engine) => return Ok(engine),
                    Err(err @ EngineError::ContextInit(_)) if budget.allow_retry => {
                        if let Some(ref alloc) = allocator {
                            let _ = alloc.reclaim_idle(config.main_gpu);
                        }
                        let free_vram = allocator
                            .as_ref()
                            .and_then(|a| a.device_vram_room(config.main_gpu))
                            .map(|(free, _)| free);
                        let Some((next_ngl, next_moe)) = budget.resolve_retry(
                            attempt,
                            attempt_ngl,
                            attempt_moe_cpu_layers,
                            plan,
                            config,
                            free_vram,
                        ) else {
                            return Err(err);
                        };
                        tracing::warn!(
                            attempt,
                            path = %path.display(),
                            attempted_n_gpu_layers = attempt_ngl,
                            retry_n_gpu_layers = next_ngl,
                            attempted_moe_cpu_layers = attempt_moe_cpu_layers,
                            retry_moe_cpu_layers = next_moe,
                            error = %err,
                            "llama_init_from_model failed on tight GPU for cached GGUF; retrying with reduced GPU placement"
                        );
                        attempt_ngl = next_ngl;
                        attempt_moe_cpu_layers = next_moe;
                        last_err = Some(err);
                    }
                    Err(err) => return Err(err),
                }
            }

            Err(last_err.unwrap_or_else(|| {
                EngineError::ModelLoad(format!(
                    "llama_model_load_from_file returned null for {}",
                    path.display()
                ))
            }))
        }

        /// Load a model from a raw `.gguf` file on disk via `llama_model_load_from_file`
        /// (for A/B parity testing against stock `llama-cli` / `llama-server`).
        pub fn load_from_gguf_file(
            path: &Path,
            config: &EngineConfig,
            allocator: Option<Arc<AllocatorBridge>>,
        ) -> Result<Self, EngineError> {
            init_backend();

            let path_str = path.to_str().ok_or_else(|| {
                EngineError::ModelLoad(format!("non-UTF-8 GGUF path: {}", path.display()))
            })?;
            let cpath = CString::new(path_str).map_err(|_| {
                EngineError::ModelLoad(format!("GGUF path contains NUL: {path_str}"))
            })?;
            let owned_mparams = OwnedModelParams::new(config, false, true, false);
            let mparams = owned_mparams.as_raw();
            let t_model = Instant::now();

            // SAFETY: `cpath` is a valid NUL-terminated string and `mparams` came from
            // `llama_model_default_params()`.
            let model = unsafe { ffi::llama_model_load_from_file(cpath.as_ptr(), mparams) };
            drop(owned_mparams);
            let model_load_ms = t_model.elapsed().as_secs_f64() * 1000.0;
            if model.is_null() {
                return Err(EngineError::ModelLoad(format!(
                    "llama_model_load_from_file returned null for {}",
                    path.display()
                )));
            }
            // SAFETY: `model` is non-null and valid.
            let model_size = unsafe { ffi::llama_model_size(model) };
            let load_gbps = if model_load_ms > 0.0 {
                (model_size as f64) / (model_load_ms / 1000.0) / 1e9
            } else {
                0.0
            };
            let timings = LoadTimings {
                metadata_plan_ms: 0.0,
                disk_to_host_ms: None,
                host_to_device_ms: None,
                model_load_ms,
                context_init_ms: 0.0,
                weight_bytes_loaded: model_size,
                load_gbps,
            };
            Self::finish_init(model, model_size, timings, config, allocator, None)
        }

        fn finish_init(
            model: *mut ffi::LlamaModel,
            filled_bytes: u64,
            mut load_timings: LoadTimings,
            config: &EngineConfig,
            allocator: Option<Arc<AllocatorBridge>>,
            kv_bytes_at_4k: Option<u64>,
        ) -> Result<Self, EngineError> {
            // SAFETY: `model` is non-null.
            let vocab = unsafe { ffi::llama_model_get_vocab(model) };
            if vocab.is_null() {
                // SAFETY: Free `model` on error path.
                unsafe { ffi::llama_model_free(model) };
                return Err(EngineError::ModelLoad(
                    "llama_model_get_vocab returned null".into(),
                ));
            }

            let capture_slot = Arc::new(Mutex::new(None));
            let capture_ptr = Arc::as_ptr(&capture_slot) as *mut c_void;
            let abort_slot = Arc::new(AtomicPtr::new(std::ptr::null_mut()));
            let abort_ptr = Arc::as_ptr(&abort_slot) as *mut c_void;

            // Leave `cb_eval` unset during plain generation so `ggml_backend_sched` skips per-node
            // callback dispatch, `ggml_graph_view` CUDA graph breaks, and per-split syncs (`cr-384`).
            // Dedicated hidden-state extractors (`skip_lm_head = true`) install it eagerly; dual-use
            // models toggle it on demand in `ensure_n_ctx`.
            let install_cb_eval = config.skip_lm_head;
            let mut cparams = build_context_params(config);
            if install_cb_eval {
                cparams.cb_eval = Some(hidden_state_eval_callback);
                cparams.cb_eval_user_data = capture_ptr;
            }
            cparams.abort_callback = Some(llama_abort_callback);
            cparams.abort_callback_data = abort_ptr;

            let t_ctx = Instant::now();
            // SAFETY: `model` is valid, `cparams` came from `llama_context_default_params()`, and
            // `capture_slot` (`Arc`) keeps its allocation address valid across moves of `Self`
            // until after `llama_free(ctx)` in `Drop`.
            let mut ctx = unsafe { ffi::llama_init_from_model(model, cparams) };
            if ctx.is_null() && cparams.offload_kqv {
                tracing::warn!(
                    n_ctx = cparams.n_ctx,
                    n_gpu_layers = config.n_gpu_layers,
                    "llama_init_from_model failed with offload_kqv=true; retrying with KV cache on host RAM"
                );
                cparams.offload_kqv = false;
                // SAFETY: Same invariants as above with `offload_kqv = false`.
                ctx = unsafe { ffi::llama_init_from_model(model, cparams) };
            }
            load_timings.context_init_ms = t_ctx.elapsed().as_secs_f64() * 1000.0;
            if ctx.is_null() {
                // SAFETY: Free `model` before returning context initialization error.
                unsafe { ffi::llama_model_free(model) };
                return Err(EngineError::ContextInit(
                    "llama_init_from_model returned null".into(),
                ));
            }

            // SAFETY: `ctx` and `model` are non-null and valid.
            let n_ctx = unsafe { ffi::llama_n_ctx(ctx) };
            // SAFETY: `ctx` is non-null and valid.
            let n_batch = unsafe { ffi::llama_n_batch(ctx) };
            let n_ubatch = config.n_ubatch.min(n_batch.max(1)).max(1);
            // SAFETY: `model` is non-null and valid.
            let n_embd = unsafe { ffi::llama_model_n_embd(model) }.max(0) as usize;
            // SAFETY: `model` is non-null and valid.
            let n_layer = unsafe { ffi::llama_model_n_layer(model) }.max(0) as usize;
            // SAFETY: `model` is non-null and valid.
            let model_size_bytes = unsafe { ffi::llama_model_size(model) };
            let model_desc = read_model_desc(model);

            let effective_n_threads = super::resolved_cpu_threads(config.n_threads);
            if config.n_gpu_layers >= 0 && (config.n_gpu_layers as usize) < n_layer {
                let cpu_layers = n_layer - config.n_gpu_layers as usize;
                tracing::warn!(
                    device = config.main_gpu,
                    model = %model_desc,
                    n_gpu_layers = config.n_gpu_layers,
                    total_layers = n_layer,
                    cpu_layers,
                    n_threads = effective_n_threads,
                    "partial CPU layer offload active in cozy-llama; CPU-resident transformer layers will run on host threads"
                );
            }

            let mut engine = Self {
                ctx,
                model,
                vocab,
                mtmd: None,
                loaded_mmproj_path: None,
                pending_mmproj_path: None,
                capture_slot: Some(capture_slot),
                cb_eval_installed: install_cb_eval,
                abort_slot: Some(abort_slot),
                n_ctx,
                base_n_ctx: n_ctx,
                n_batch,
                n_ubatch,
                n_embd,
                n_layer,
                filled_bytes,
                model_size_bytes,
                model_desc,
                device: config.main_gpu,
                n_threads: effective_n_threads,
                use_gpu: config.n_gpu_layers != 0,
                offload_kqv: cparams.offload_kqv,
                flash_attn: config.flash_attn,
                kv_bytes_at_4k: kv_bytes_at_4k.unwrap_or(512 * 1024 * 1024),
                load_timings,
                _allocator: allocator,
            };

            if let Some(mmproj) = &config.mmproj_path {
                if config.defer_mmproj {
                    engine.pending_mmproj_path = Some(mmproj.clone());
                } else {
                    engine.load_mmproj(mmproj)?;
                }
            }

            Ok(engine)
        }

        /// Ensure the active `llama_context` has at least enough capacity for `needed_tokens`
        /// (or an explicit per-request `explicit_n_ctx`), recreating ONLY the `llama_context`
        /// on the resident `llama_model` (zero weight reload!) when growth is required.
        ///
        /// Keeps the default `4096` context untouched for ordinary runs so KV cache VRAM never
        /// bloats on 24 GB GPUs. If GPU KV allocation fails during growth, falls back cleanly to
        /// host-RAM KV cache (`offload_kqv = false`) before preserving the previous context.
        fn ensure_n_ctx(
            &mut self,
            needed_tokens: usize,
            explicit_n_ctx: Option<u32>,
            need_cb_eval: bool,
        ) -> Result<(), EngineError> {
            let desired = needed_tokens.max(explicit_n_ctx.unwrap_or(0) as usize);
            // SAFETY: `self.model` is valid for the lifetime of `self`.
            let train_raw = unsafe { ffi::llama_model_n_ctx_train(self.model) };
            let train_n_ctx = (train_raw > 0).then_some(train_raw as u32);
            let avail_vram = if self.use_gpu {
                self._allocator
                    .as_deref()
                    .and_then(|alloc| alloc.device_vram_room(self.device))
                    .map(|(free, cap)| free.min(cap))
            } else {
                None
            };
            let hard_cap = dynamic_max_n_ctx(
                train_n_ctx,
                explicit_n_ctx,
                self.kv_bytes_at_4k,
                avail_vram,
                self.n_ctx,
            );
            if self.ctx.is_null() {
                let cap = train_n_ctx
                    .filter(|&n| n > 0)
                    .map_or(hard_cap, |t| t.min(hard_cap))
                    .max(2048);
                let target_n_ctx = u32::try_from(desired.max(1))
                    .unwrap_or(cap)
                    .min(cap)
                    .next_multiple_of(2048)
                    .min(cap)
                    .max(1);
                self.resize_context(target_n_ctx, need_cb_eval)?;
                if self.ctx.is_null() {
                    return Err(EngineError::ContextInit(format!(
                        "llama_context remained null after recreating n_ctx={target_n_ctx}"
                    )));
                }
                if need_cb_eval && !self.cb_eval_installed {
                    return Err(EngineError::ContextInit(
                        "failed to recreate llama_context with hidden-state cb_eval enabled".into(),
                    ));
                }
                return Ok(());
            }
            let target_n_ctx =
                match compute_grown_n_ctx(self.n_ctx, desired, train_n_ctx, hard_cap) {
                    Some(grown) => grown,
                    None if self.cb_eval_installed != need_cb_eval => self.n_ctx,
                    None => return Ok(()),
                };
            self.resize_context(target_n_ctx, need_cb_eval)?;
            if self.ctx.is_null() {
                return Err(EngineError::ContextInit(format!(
                    "llama_context is null after resizing to n_ctx={target_n_ctx}"
                )));
            }
            if need_cb_eval && !self.cb_eval_installed {
                return Err(EngineError::ContextInit(
                    "failed to recreate llama_context with hidden-state cb_eval enabled".into(),
                ));
            }
            Ok(())
        }

        fn resize_context(
            &mut self,
            new_n_ctx: u32,
            install_cb_eval: bool,
        ) -> Result<(), EngineError> {
            let old_n_ctx = if self.ctx.is_null() { 0 } else { self.n_ctx };
            let old_offload_kqv = self.offload_kqv;
            let old_cb_eval = self.cb_eval_installed;
            let capture_ptr = self
                .capture_slot
                .as_ref()
                .map(|slot| Arc::as_ptr(slot) as *mut c_void)
                .unwrap_or(std::ptr::null_mut());
            let abort_ptr = self
                .abort_slot
                .as_ref()
                .map(|slot| Arc::as_ptr(slot) as *mut c_void)
                .unwrap_or(std::ptr::null_mut());

            // Free old context BEFORE allocating the grown context so old KV cache VRAM is
            // returned first (preventing a 2× KV allocation spike on tight 24 GB GPUs).
            // Clear `self.n_ctx = 0` immediately so struct metadata never advertises a live
            // context while `self.ctx` is null.
            if !self.ctx.is_null() {
                // SAFETY: `self.ctx` is valid and exclusively borrowed via `&mut self`.
                unsafe {
                    ffi::llama_free(self.ctx);
                }
                self.ctx = std::ptr::null_mut();
            }
            self.n_ctx = 0;
            self.cb_eval_installed = false;
            if let Some(ref alloc) = self._allocator {
                let _ = alloc.reclaim_idle(self.device);
            }

            let make_cparams = |n_ctx: u32, offload_kqv: bool, with_cb_eval: bool| {
                // SAFETY: Always initialize from `llama_context_default_params()`.
                let mut params = unsafe { ffi::llama_context_default_params() };
                params.n_ctx = n_ctx;
                params.n_batch = self.n_batch.max(1);
                params.n_ubatch = self.n_ubatch.min(params.n_batch).max(1);
                params.n_seq_max = 1;
                params.flash_attn_type = self.flash_attn.to_raw();
                params.offload_kqv = offload_kqv;
                params.no_perf = true;
                let threads = super::resolved_cpu_threads(self.n_threads);
                params.n_threads = threads;
                params.n_threads_batch = threads;
                if with_cb_eval && !capture_ptr.is_null() {
                    params.cb_eval = Some(hidden_state_eval_callback);
                    params.cb_eval_user_data = capture_ptr;
                }
                if !abort_ptr.is_null() {
                    params.abort_callback = Some(llama_abort_callback);
                    params.abort_callback_data = abort_ptr;
                }
                params
            };

            let needed_kv = u64::from(new_n_ctx)
                .saturating_mul(self.kv_bytes_at_4k.max(128 * 1024 * 1024))
                .div_ceil(4096);
            let live_avail = if self.use_gpu {
                self._allocator
                    .as_deref()
                    .and_then(|alloc| alloc.device_vram_room(self.device))
                    .map(|(free, cap)| free.min(cap))
            } else {
                None
            };
            // Recompute `offload_kqv` from live VRAM on every resize so a temporary host fallback
            // on a large request never leaves subsequent smaller contexts stuck on host RAM (LE-2).
            let mut tried_offload =
                self.use_gpu && live_avail.is_none_or(|avail| avail >= needed_kv);
            let mut cparams = make_cparams(new_n_ctx, tried_offload, install_cb_eval);
            // SAFETY: `self.model` is valid and `capture_slot` outlives `self.ctx`.
            let mut ctx = unsafe { ffi::llama_init_from_model(self.model, cparams) };
            if ctx.is_null() && tried_offload {
                tracing::warn!(
                    old_n_ctx,
                    new_n_ctx,
                    "llama_init_from_model failed when growing n_ctx on GPU; retrying with KV cache on host RAM"
                );
                tried_offload = false;
                cparams = make_cparams(new_n_ctx, false, install_cb_eval);
                // SAFETY: Same invariants as above with `offload_kqv = false`.
                ctx = unsafe { ffi::llama_init_from_model(self.model, cparams) };
            }

            if !ctx.is_null() {
                self.ctx = ctx;
                // SAFETY: `ctx` is non-null and valid.
                self.n_ctx = unsafe { ffi::llama_n_ctx(ctx) };
                self.offload_kqv = tried_offload;
                self.cb_eval_installed = install_cb_eval && !capture_ptr.is_null();
                tracing::info!(
                    old_n_ctx,
                    new_n_ctx = self.n_ctx,
                    offload_kqv = self.offload_kqv,
                    cb_eval = self.cb_eval_installed,
                    "recreated llama context window on demand without reloading weights"
                );
                return Ok(());
            }

            // Restore the previous context when one existed so `self.ctx` is never left null.
            if old_n_ctx > 0 {
                let restore_gpu = make_cparams(old_n_ctx, old_offload_kqv, old_cb_eval);
                // SAFETY: `self.model` is valid and `capture_slot` outlives `self.ctx`.
                let mut restored = unsafe { ffi::llama_init_from_model(self.model, restore_gpu) };
                let mut restored_offload = old_offload_kqv;
                if restored.is_null() && old_offload_kqv {
                    restored_offload = false;
                    let restore_cpu = make_cparams(old_n_ctx, false, old_cb_eval);
                    // SAFETY: Same invariants as above with `offload_kqv = false`.
                    restored = unsafe { ffi::llama_init_from_model(self.model, restore_cpu) };
                }
                if !restored.is_null() {
                    self.ctx = restored;
                    // SAFETY: `restored` is non-null and valid.
                    self.n_ctx = unsafe { ffi::llama_n_ctx(restored) };
                    self.offload_kqv = restored_offload;
                    self.cb_eval_installed = old_cb_eval && !capture_ptr.is_null();
                    tracing::warn!(
                        old_n_ctx,
                        requested_n_ctx = new_n_ctx,
                        "failed to expand llama n_ctx; restored previous context window"
                    );
                    return Ok(());
                }
            }
            self.n_ctx = 0;
            self.cb_eval_installed = false;
            Err(EngineError::ContextInit(format!(
                "llama_init_from_model returned null when resizing n_ctx from {old_n_ctx} to {new_n_ctx}"
            )))
        }

        /// Shrink a grown `llama_context` back down to `self.base_n_ctx` (returning peak KV cache
        /// VRAM to `varena` after a long request or under memory pressure, and recomputing
        /// `offload_kqv` from live VRAM so host-fallback KV moves back to GPU when room returns).
        pub fn shrink_context_to_default(&mut self) -> Result<bool, EngineError> {
            if self.base_n_ctx == 0 || self.n_ctx <= self.base_n_ctx {
                return Ok(false);
            }
            self.resize_context(self.base_n_ctx, self.cb_eval_installed)?;
            Ok(true)
        }

        /// Lazily attach any deferred `mmproj` projector configured with `defer_mmproj = true`.
        pub fn ensure_mmproj_loaded(&mut self) -> Result<(), EngineError> {
            if self.mtmd.is_some() {
                return Ok(());
            }
            if let Some(path) = self.pending_mmproj_path.clone() {
                tracing::info!(
                    path = %path.display(),
                    "lazily attaching deferred mmproj vision projector for multimodal request"
                );
                self.load_mmproj(&path)?;
            }
            Ok(())
        }

        /// Load (or reload) a trusted `libmtmd` vision projector (`mmproj` GGUF) bound to this model.
        ///
        /// Caches the canonical path to skip redundant reloads, and initializes the replacement
        /// projector BEFORE dropping any previously loaded one so a load failure never leaves an
        /// active projector torn down.
        pub fn load_mmproj(&mut self, mmproj_path: &Path) -> Result<(), EngineError> {
            let canonical = MtmdVisionContext::validate_mmproj_path(mmproj_path)?;
            if self.mtmd.is_some()
                && self.loaded_mmproj_path.as_deref() == Some(canonical.as_path())
            {
                return Ok(());
            }
            if let Some(ref alloc) = self._allocator {
                let _ = alloc.reclaim_idle(self.device);
            }
            let avail_vram = self
                ._allocator
                .as_ref()
                .and_then(|alloc| alloc.device_vram_room(self.device))
                .map(|(free, cap)| free.min(cap));
            let mmproj_vram = super::estimate_mmproj_vram_bytes(Some(&canonical));
            let try_gpu = super::should_init_mmproj_on_gpu(self.use_gpu, mmproj_vram, avail_vram);
            if self.use_gpu && !try_gpu {
                tracing::info!(
                    path = %canonical.display(),
                    avail_vram_mib = avail_vram.unwrap_or(0) / (1024 * 1024),
                    needed_mib = mmproj_vram.saturating_add(super::MMPROJ_GPU_SAFETY_HEADROOM_BYTES) / (1024 * 1024),
                    "skipping mmproj GPU init due to tight live VRAM; initializing vision projector directly on CPU"
                );
            }
            let image_max_tokens = crate::mmproj::read_mmproj_qwen_vl_image_max_tokens(&canonical);
            // SAFETY: `self.model` is valid and `self.mtmd` is always dropped before `self.model`.
            let owned = match unsafe {
                ffi::mtmd_bridge::OwnedMtmdContext::init_from_file(
                    &canonical,
                    self.model,
                    try_gpu,
                    self.n_threads,
                    self.flash_attn,
                    Some(DEFAULT_MEDIA_MARKER),
                    image_max_tokens,
                )
            } {
                Ok(ctx) => ctx,
                Err(gpu_err) if try_gpu && ffi::mtmd_bridge::is_linked() => {
                    tracing::warn!(
                        path = %canonical.display(),
                        error = %gpu_err,
                        "mmproj GPU initialization failed on tight VRAM; retrying vision projector on CPU"
                    );
                    // SAFETY: `self.model` is valid and `self.mtmd` is always dropped before `self.model`.
                    unsafe {
                        ffi::mtmd_bridge::OwnedMtmdContext::init_from_file(
                            &canonical,
                            self.model,
                            false,
                            self.n_threads,
                            self.flash_attn,
                            Some(DEFAULT_MEDIA_MARKER),
                            image_max_tokens,
                        )
                    }
                    .map_err(|msg| EngineError::Vision(crate::vision::VisionError::Mtmd(msg)))?
                }
                Err(msg) => {
                    return Err(if ffi::mtmd_bridge::is_linked() {
                        EngineError::Vision(crate::vision::VisionError::Mtmd(msg))
                    } else {
                        EngineError::Vision(crate::vision::VisionError::MtmdUnavailable(msg))
                    });
                }
            };
            // Swap only after the new projector initializes cleanly.
            self.mtmd = Some(MtmdVisionContext::from_owned(owned));
            self.loaded_mmproj_path = Some(canonical);
            self.pending_mmproj_path = None;
            Ok(())
        }

        pub fn n_embd(&self) -> usize {
            self.n_embd
        }

        pub fn n_layer(&self) -> usize {
            self.n_layer
        }

        pub fn has_mtmd(&self) -> bool {
            self.mtmd.is_some()
        }

        pub fn n_ctx(&self) -> u32 {
            self.n_ctx
        }

        pub fn n_batch(&self) -> u32 {
            self.n_batch
        }

        pub fn filled_bytes(&self) -> u64 {
            self.filled_bytes
        }

        pub fn model_size_bytes(&self) -> u64 {
            self.model_size_bytes
        }

        pub fn model_desc(&self) -> &str {
            &self.model_desc
        }

        pub fn device(&self) -> i32 {
            self.device
        }

        pub fn load_timings(&self) -> &LoadTimings {
            &self.load_timings
        }

        pub fn set_metadata_plan_ms(&mut self, metadata_plan_ms: f64) {
            self.load_timings.metadata_plan_ms = metadata_plan_ms;
        }

        /// Query `cozy_llama_get_memory_breakdown` (when `csrc/llama_shim.cpp` was linked).
        pub fn memory_breakdown(&self) -> Option<ffi::MemoryBreakdown> {
            if self.ctx.is_null() {
                return None;
            }
            #[cfg(cozy_llama_shim)]
            {
                // SAFETY: Query entry count with null output buffer.
                let total = unsafe {
                    ffi::cozy_llama_get_memory_breakdown(self.ctx, std::ptr::null_mut(), 0)
                };
                if total == 0 {
                    return Some(ffi::MemoryBreakdown::default());
                }
                let mut entries = vec![
                    ffi::LlamaMemoryBreakdownEntry {
                        buft_name: std::ptr::null(),
                        is_host: false,
                        model: 0,
                        context: 0,
                        compute: 0,
                    };
                    total
                ];
                // SAFETY: `entries` has capacity `total` for the breakdown snapshot.
                let count = unsafe {
                    ffi::cozy_llama_get_memory_breakdown(
                        self.ctx,
                        entries.as_mut_ptr(),
                        entries.len(),
                    )
                };
                let valid = count.min(entries.len());
                // SAFETY: `buft_name` pointers returned by `ggml_backend_buft_name` are valid C strings.
                Some(unsafe { ffi::MemoryBreakdown::from_raw_entries(&entries[..valid]) })
            }
            #[cfg(not(cozy_llama_shim))]
            {
                None
            }
        }

        /// Tokenize `text` using the model's vocabulary.
        pub fn tokenize(
            &self,
            text: &str,
            add_special: bool,
            parse_special: bool,
        ) -> Result<Vec<ffi::LlamaToken>, EngineError> {
            let text_len = i32::try_from(text.len())
                .map_err(|_| EngineError::Tokenize("prompt exceeds i32::MAX bytes".into()))?;
            let text_ptr = text.as_ptr().cast::<c_char>();

            // Pass 1: query required token count.
            // SAFETY: Passing `tokens = NULL, n_tokens_max = 0` queries the negative token count.
            let needed = unsafe {
                ffi::llama_tokenize(
                    self.vocab,
                    text_ptr,
                    text_len,
                    std::ptr::null_mut(),
                    0,
                    add_special,
                    parse_special,
                )
            };
            if needed == i32::MIN {
                return Err(EngineError::Tokenize("token count overflow".into()));
            }
            let cap = if needed < 0 {
                needed.checked_neg().ok_or_else(|| {
                    EngineError::Tokenize("token count negation overflow".into())
                })?
            } else {
                needed
            };
            if cap == 0 {
                return Ok(Vec::new());
            }

            let mut tokens = vec![0 as ffi::LlamaToken; cap as usize];
            // Pass 2: fill token buffer.
            // SAFETY: `tokens` has length `cap` matching `n_tokens_max`.
            let written = unsafe {
                ffi::llama_tokenize(
                    self.vocab,
                    text_ptr,
                    text_len,
                    tokens.as_mut_ptr(),
                    cap,
                    add_special,
                    parse_special,
                )
            };
            if written < 0 {
                return Err(EngineError::Tokenize(format!(
                    "llama_tokenize returned {written} for buffer capacity {cap}"
                )));
            }
            tokens.truncate(written as usize);
            Ok(tokens)
        }

        /// Convert a single token ID into its raw byte piece (`special = false`).
        pub fn token_to_bytes(&self, token: ffi::LlamaToken) -> Result<Vec<u8>, EngineError> {
            self.token_to_bytes_with_special(token, false)
        }

        fn token_to_bytes_with_special(
            &self,
            token: ffi::LlamaToken,
            special: bool,
        ) -> Result<Vec<u8>, EngineError> {
            let mut stack_buf = [0u8; 64];
            // SAFETY: `self.vocab` is valid and `stack_buf` has 64 writable bytes.
            let n = unsafe {
                ffi::llama_token_to_piece(
                    self.vocab,
                    token,
                    stack_buf.as_mut_ptr().cast::<c_char>(),
                    stack_buf.len() as i32,
                    0,
                    special,
                )
            };
            if n >= 0 {
                return Ok(stack_buf[..n as usize].to_vec());
            }
            let needed = n.checked_neg().ok_or_else(|| EngineError::Detokenize {
                token,
                detail: "negative buffer length overflow".into(),
            })? as usize;
            let mut heap_buf = vec![0u8; needed];
            // SAFETY: `heap_buf` has `needed` writable bytes.
            let n2 = unsafe {
                ffi::llama_token_to_piece(
                    self.vocab,
                    token,
                    heap_buf.as_mut_ptr().cast::<c_char>(),
                    needed as i32,
                    0,
                    special,
                )
            };
            if n2 < 0 {
                return Err(EngineError::Detokenize {
                    token,
                    detail: format!("llama_token_to_piece returned {n2} after resize to {needed}"),
                });
            }
            heap_buf.truncate(n2 as usize);
            Ok(heap_buf)
        }

        /// Tokenize structured prompt segments where trusted template delimiters use
        /// `parse_special = true` and untrusted user content uses `parse_special = false` (LE-8).
        fn tokenize_prompt_segments(
            &self,
            segments: &[crate::server::PromptTextSegment],
            add_special: bool,
        ) -> Result<Vec<ffi::LlamaToken>, EngineError> {
            let mut out = Vec::new();
            let mut is_first = true;
            for seg in segments {
                if seg.text.is_empty() {
                    continue;
                }
                let toks = self.tokenize(&seg.text, add_special && is_first, seg.parse_special)?;
                out.extend(toks);
                is_first = false;
            }
            Ok(out)
        }

        /// Run full tokenize → chunked prefill → token-by-token decode, streaming valid UTF-8
        /// deltas via `on_delta` while honoring `max_tokens`, `temperature`, `top_p`, `seed`,
        /// stop sequences, and optional cancellation.
        pub fn generate<F>(
            &mut self,
            req: &GenerationRequest,
            cancel: Option<&AtomicBool>,
            on_delta: F,
        ) -> Result<GenerationOutput, EngineError>
        where
            F: FnMut(&str) -> io::Result<()>,
        {
            let res = self.generate_inner(req, cancel, on_delta);
            // Reclaim any grown KV cache immediately after the request completes so large PE
            // contexts do not hold multi-GiB KV beside diffusion models (LE-2).
            if let Err(shrink_err) = self.shrink_context_to_default() {
                tracing::warn!(
                    error = %shrink_err,
                    base_n_ctx = self.base_n_ctx,
                    "failed to shrink grown llama context back to default after generate"
                );
            }
            res
        }

        fn generate_inner<F>(
            &mut self,
            req: &GenerationRequest,
            cancel: Option<&AtomicBool>,
            mut on_delta: F,
        ) -> Result<GenerationOutput, EngineError>
        where
            F: FnMut(&str) -> io::Result<()>,
        {
            let t_start = Instant::now();
            if is_cancelled(cancel) {
                return Ok(GenerationOutput {
                    text: String::new(),
                    tokens: Vec::new(),
                    stats: GenerationStats {
                        total_ms: t_start.elapsed().as_secs_f64() * 1000.0,
                        finish_reason: "cancelled".into(),
                        memory_breakdown: self.memory_breakdown(),
                        ..GenerationStats::default()
                    },
                });
            }
            let _abort_guard = AbortSlotGuard::arm(self.abort_slot.as_ref(), cancel);

            // Optional multimodal prefill (`libmtmd`) when images/video frames are supplied.
            // Tokenize first so we know exact prompt length + `max_tokens` and can auto-grow
            // `n_ctx` on demand (e.g. `MiniMax-H3-Image-PE` 2+ reference-image expansion) before
            // clearing KV memory and running prefill.
            let n_prompt = if let Some(mm) = req.multimodal.as_ref().filter(|m| m.has_media_or_mode()) {
                let default_marker = self
                    .mtmd
                    .as_ref()
                    .map(|m| m.marker().to_owned())
                    .unwrap_or_else(|| DEFAULT_MEDIA_MARKER.to_owned());
                let (mm_prompt, bitmaps, plan) =
                    mm.build_prompt_and_bitmaps(&req.prompt, &default_marker)?;

                if !bitmaps.is_empty() {
                    self.ensure_mmproj_loaded()?;
                    let add_special = plan.as_ref().is_none_or(|p| p.add_special_tokens);
                    let parse_special = plan.as_ref().is_none_or(|p| p.parse_special);
                    // LE-8: when structured `prompt_segments` are provided (e.g. Qwen VLM chat
                    // framing) and their media markers align 1:1 with `bitmaps`, tokenize trusted
                    // template delimiters with `parse_special = true` and untrusted user content
                    // with `parse_special = false` so user text cannot inject control tokens.
                    let use_segmented_mm = plan.is_none()
                        && !req.prompt_segments.is_empty()
                        && req
                            .prompt_segments
                            .iter()
                            .map(|s| s.text.matches(&default_marker).count())
                            .sum::<usize>()
                            == bitmaps.len();
                    let seg_chunks: Vec<crate::ffi::mtmd_bridge::OwnedMtmdChunks> =
                        if use_segmented_mm {
                            let mtmd = self.mtmd.as_mut().ok_or_else(|| {
                                EngineError::Vision(crate::vision::VisionError::MtmdUnavailable(
                                    "multimodal request contains visual inputs but no `mmproj` projector is loaded"
                                        .into(),
                                ))
                            })?;
                            let mut chunks_vec = Vec::with_capacity(req.prompt_segments.len());
                            let mut bitmap_cursor = 0usize;
                            let mut is_first = true;
                            for seg in &req.prompt_segments {
                                if seg.text.is_empty() {
                                    continue;
                                }
                                let seg_markers = seg.text.matches(&default_marker).count();
                                let seg_bitmaps =
                                    &bitmaps[bitmap_cursor..bitmap_cursor + seg_markers];
                                bitmap_cursor += seg_markers;
                                chunks_vec.push(mtmd.tokenize(
                                    &seg.text,
                                    add_special && is_first,
                                    seg.parse_special,
                                    seg_bitmaps,
                                )?);
                                is_first = false;
                            }
                            chunks_vec
                        } else {
                            let mtmd = self.mtmd.as_mut().ok_or_else(|| {
                                EngineError::Vision(crate::vision::VisionError::MtmdUnavailable(
                                    "multimodal request contains visual inputs but no `mmproj` projector is loaded"
                                        .into(),
                                ))
                            })?;
                            vec![mtmd.tokenize(&mm_prompt, add_special, parse_special, &bitmaps)?]
                        };
                    let n_tokens: usize = seg_chunks.iter().map(|c| c.total_tokens()).sum();
                    self.ensure_n_ctx(
                        n_tokens.saturating_add(req.max_tokens.max(1) as usize),
                        req.n_ctx,
                        false,
                    )?;
                    // Clear KV / recurrent state from any previous request on this context.
                    // SAFETY: `self.ctx` is valid and exclusively borrowed via `&mut self`.
                    unsafe {
                        let mem = ffi::llama_get_memory(self.ctx);
                        if !mem.is_null() {
                            ffi::llama_memory_clear(mem, true);
                        }
                    }
                    if n_tokens >= self.n_ctx as usize {
                        return Err(EngineError::ContextExceeded {
                            prompt_tokens: n_tokens,
                            n_ctx: self.n_ctx,
                        });
                    }
                    if is_cancelled(cancel) {
                        return Ok(GenerationOutput {
                            text: String::new(),
                            tokens: Vec::new(),
                            stats: GenerationStats {
                                prompt_tokens: n_tokens as u32,
                                total_ms: t_start.elapsed().as_secs_f64() * 1000.0,
                                finish_reason: "cancelled".into(),
                                memory_breakdown: self.memory_breakdown(),
                                ..GenerationStats::default()
                            },
                        });
                    }
                    let mut n_past: ffi::LlamaPos = 0;
                    let n_batch_i32 = (self.n_batch as i32).max(1);
                    for (idx, chunks) in seg_chunks.iter().enumerate() {
                        let is_last = idx + 1 == seg_chunks.len();
                        let eval_res = {
                            let mtmd = self
                                .mtmd
                                .as_mut()
                                .expect("mtmd presence verified immediately above");
                            // SAFETY: `self.ctx` belongs to the same `self.model` that owns `mtmd`.
                            unsafe {
                                mtmd.inner_mut().eval_chunks(
                                    self.ctx,
                                    chunks,
                                    n_past,
                                    0,
                                    n_batch_i32,
                                    is_last,
                                )
                            }
                        };
                        match eval_res {
                            Ok(next_past) => n_past = next_past,
                            Err(e) => {
                                if is_cancelled(cancel) {
                                    return Ok(GenerationOutput {
                                        text: String::new(),
                                        tokens: Vec::new(),
                                        stats: GenerationStats {
                                            prompt_tokens: n_tokens as u32,
                                            total_ms: t_start.elapsed().as_secs_f64() * 1000.0,
                                            finish_reason: "cancelled".into(),
                                            memory_breakdown: self.memory_breakdown(),
                                            ..GenerationStats::default()
                                        },
                                    });
                                }
                                return Err(EngineError::Vision(crate::vision::VisionError::Mtmd(
                                    e,
                                )));
                            }
                        }
                    }
                    n_tokens
                } else {
                    let add_special = plan.as_ref().is_none_or(|p| p.add_special_tokens);
                    let parse_special = plan.as_ref().is_none_or(|p| p.parse_special);
                    let mut prompt_tokens = if plan.is_none() && !req.prompt_segments.is_empty() {
                        self.tokenize_prompt_segments(&req.prompt_segments, add_special)?
                    } else {
                        self.tokenize(&mm_prompt, add_special, parse_special)?
                    };
                    if prompt_tokens.is_empty() {
                        // SAFETY: `self.vocab` is valid.
                        let bos = unsafe { ffi::llama_vocab_bos(self.vocab) };
                        if bos != ffi::LLAMA_TOKEN_NULL {
                            prompt_tokens.push(bos);
                        } else {
                            return Err(EngineError::Tokenize(
                                "prompt tokenized to 0 tokens and vocab has no BOS token".into(),
                            ));
                        }
                    }
                    let n_prompt = prompt_tokens.len();
                    self.ensure_n_ctx(
                        n_prompt.saturating_add(req.max_tokens.max(1) as usize),
                        req.n_ctx,
                        false,
                    )?;
                    // Clear KV / recurrent state from any previous request on this context.
                    // SAFETY: `self.ctx` is valid and exclusively borrowed via `&mut self`.
                    unsafe {
                        let mem = ffi::llama_get_memory(self.ctx);
                        if !mem.is_null() {
                            ffi::llama_memory_clear(mem, true);
                        }
                    }
                    if n_prompt >= self.n_ctx as usize {
                        return Err(EngineError::ContextExceeded {
                            prompt_tokens: n_prompt,
                            n_ctx: self.n_ctx,
                        });
                    }
                    if self.prefill_text_tokens(&mut prompt_tokens, cancel, &t_start)? {
                        return Ok(GenerationOutput {
                            text: String::new(),
                            tokens: Vec::new(),
                            stats: GenerationStats {
                                prompt_tokens: n_prompt as u32,
                                total_ms: t_start.elapsed().as_secs_f64() * 1000.0,
                                finish_reason: "cancelled".into(),
                                memory_breakdown: self.memory_breakdown(),
                                ..GenerationStats::default()
                            },
                        });
                    }
                    n_prompt
                }
            } else {
                let mut prompt_tokens = if !req.prompt_segments.is_empty() {
                    self.tokenize_prompt_segments(&req.prompt_segments, true)?
                } else {
                    self.tokenize(&req.prompt, true, true)?
                };
                if prompt_tokens.is_empty() {
                    // SAFETY: `self.vocab` is valid.
                    let bos = unsafe { ffi::llama_vocab_bos(self.vocab) };
                    if bos != ffi::LLAMA_TOKEN_NULL {
                        prompt_tokens.push(bos);
                    } else {
                        return Err(EngineError::Tokenize(
                            "prompt tokenized to 0 tokens and vocab has no BOS token".into(),
                        ));
                    }
                }

                let n_prompt = prompt_tokens.len();
                self.ensure_n_ctx(
                    n_prompt.saturating_add(req.max_tokens.max(1) as usize),
                    req.n_ctx,
                    false,
                )?;
                // Clear KV / recurrent state from any previous request on this context.
                // SAFETY: `self.ctx` is valid and exclusively borrowed via `&mut self`.
                unsafe {
                    let mem = ffi::llama_get_memory(self.ctx);
                    if !mem.is_null() {
                        ffi::llama_memory_clear(mem, true);
                    }
                }
                if n_prompt >= self.n_ctx as usize {
                    return Err(EngineError::ContextExceeded {
                        prompt_tokens: n_prompt,
                        n_ctx: self.n_ctx,
                    });
                }

                if self.prefill_text_tokens(&mut prompt_tokens, cancel, &t_start)? {
                    return Ok(GenerationOutput {
                        text: String::new(),
                        tokens: Vec::new(),
                        stats: GenerationStats {
                            prompt_tokens: n_prompt as u32,
                            total_ms: t_start.elapsed().as_secs_f64() * 1000.0,
                            finish_reason: "cancelled".into(),
                            memory_breakdown: self.memory_breakdown(),
                            ..GenerationStats::default()
                        },
                    });
                }
                n_prompt
            };

            // SAFETY: `self.vocab` is valid.
            let n_vocab = unsafe { ffi::llama_vocab_n_tokens(self.vocab) };
            let sampler = build_sampler(req, self.vocab, n_vocab, self.n_ctx)?;

            let prefill_ms = t_start.elapsed().as_secs_f64() * 1000.0;

            if is_cancelled(cancel) {
                return Ok(GenerationOutput {
                    text: String::new(),
                    tokens: Vec::new(),
                    stats: GenerationStats {
                        prompt_tokens: n_prompt as u32,
                        prefill_ms,
                        total_ms: t_start.elapsed().as_secs_f64() * 1000.0,
                        prompt_tok_per_s: if prefill_ms > 0.0 {
                            (n_prompt as f64) / (prefill_ms / 1000.0)
                        } else {
                            0.0
                        },
                        finish_reason: "cancelled".into(),
                        memory_breakdown: self.memory_breakdown(),
                        ..GenerationStats::default()
                    },
                });
            }

            // Sample first token from the last prompt token's logits (index -1).
            // SAFETY: Prefill succeeded with logits enabled for the final token; `sampler.ptr` is valid.
            let mut next_token = unsafe { ffi::llama_sampler_sample(sampler.ptr, self.ctx, -1) };
            let ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;

            let max_gen = req
                .max_tokens
                .min((self.n_ctx as usize).saturating_sub(n_prompt) as u32);
            let mut generated_tokens = Vec::with_capacity(max_gen as usize);
            let mut full_text = String::new();
            // LE-11: control tokens render as empty pieces under `llama_token_to_piece(..., special=false)`,
            // so partition any stop strings naming a single control token into `stop_token_ids`
            // (checked directly on sampled token IDs) and keep only visible text stops in `StopStreamBuffer`.
            let mut text_stops: Vec<String> = Vec::with_capacity(req.stop.len());
            let mut stop_token_ids: Vec<ffi::LlamaToken> = Vec::new();
            for s in &req.stop {
                if s.is_empty() {
                    continue;
                }
                if let Some(tok_id) = self.single_special_token(s)
                    && self.token_to_bytes(tok_id).is_ok_and(|b| b.is_empty())
                {
                    if !stop_token_ids.contains(&tok_id) {
                        stop_token_ids.push(tok_id);
                    }
                } else {
                    text_stops.push(s.clone());
                }
            }
            let mut stop_buf = StopStreamBuffer::new(&text_stops);
            // xs-261 A6: Prebuilt GGUFs (e.g. `openuncensored/qwen4-35b-a3b-uncensored`) may
            // mark reasoning delimiters as `LLAMA_TOKEN_TYPE_CONTROL`, causing
            // `llama_token_to_piece(..., special=false)` to return empty bytes so downstream
            // `ThinkStreamFilter` / `postprocess_output` / `split_thinking` never see `</think>`
            // or `<channel|>`. Look up single-token control IDs for reasoning delimiters whose
            // normal piece is empty and emit their literal UTF-8 bytes when sampled.
            const VISIBLE_REASONING_CONTROL_TOKENS: &[&str] =
                &["<think>", "</think>", "<|channel>", "<channel|>"];
            let mut visible_control_tokens: Vec<(ffi::LlamaToken, &'static [u8])> = Vec::new();
            for &tok_str in VISIBLE_REASONING_CONTROL_TOKENS {
                if let Some(tok_id) = self.single_special_token(tok_str)
                    && !stop_token_ids.contains(&tok_id)
                    && self.token_to_bytes(tok_id).is_ok_and(|b| b.is_empty())
                    && self
                        .token_to_bytes_with_special(tok_id, true)
                        .is_ok_and(|b| b == tok_str.as_bytes())
                    && !visible_control_tokens.iter().any(|&(id, _)| id == tok_id)
                {
                    visible_control_tokens.push((tok_id, tok_str.as_bytes()));
                }
            }
            let mut finish_reason = "length";
            let mut decode_steps = 0u32;

            let t_decode = Instant::now();
            for step in 0..max_gen {
                if is_cancelled(cancel) {
                    finish_reason = "cancelled";
                    break;
                }
                // SAFETY: `self.vocab` is valid.
                if unsafe { ffi::llama_vocab_is_eog(self.vocab, next_token) }
                    || stop_token_ids.contains(&next_token)
                {
                    finish_reason = "stop";
                    break;
                }

                generated_tokens.push(next_token);
                let piece = if let Some(&(_, literal)) = visible_control_tokens
                    .iter()
                    .find(|&&(id, _)| id == next_token)
                {
                    literal.to_vec()
                } else {
                    self.token_to_bytes(next_token)?
                };
                let (delta, hit_stop) = stop_buf.push_bytes(&piece);
                if !delta.is_empty() {
                    full_text.push_str(&delta);
                    on_delta(&delta)?;
                }
                if hit_stop {
                    finish_reason = "stop";
                    break;
                }

                if step + 1 >= max_gen {
                    finish_reason = "length";
                    break;
                }

                // Re-check cancellation before launching the next GPU forward pass.
                if is_cancelled(cancel) {
                    finish_reason = "cancelled";
                    break;
                }

                let mut single = [next_token];
                // SAFETY: `single` is live for the `llama_decode` call.
                let rc = unsafe {
                    let batch = ffi::llama_batch_get_one(single.as_mut_ptr(), 1);
                    ffi::llama_decode(self.ctx, batch)
                };
                if rc != 0 {
                    if is_cancelled(cancel) {
                        finish_reason = "cancelled";
                        break;
                    }
                    return Err(EngineError::DecodeFailed {
                        code: rc,
                        phase: "decode",
                    });
                }
                decode_steps += 1;
                // SAFETY: Single-token decode succeeded; sample from index -1.
                next_token = unsafe { ffi::llama_sampler_sample(sampler.ptr, self.ctx, -1) };
            }
            let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;

            let tail = stop_buf.finish();
            if !tail.is_empty() {
                full_text.push_str(&tail);
                on_delta(&tail)?;
            }

            let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
            let prompt_tok_per_s = if prefill_ms > 0.0 {
                (n_prompt as f64) / (prefill_ms / 1000.0)
            } else {
                0.0
            };
            let decode_tok_per_s = if decode_ms > 0.0 && decode_steps > 0 {
                f64::from(decode_steps) / (decode_ms / 1000.0)
            } else {
                0.0
            };

            let n_generated = generated_tokens.len() as u32;

            Ok(GenerationOutput {
                text: full_text,
                tokens: generated_tokens,
                stats: GenerationStats {
                    prompt_tokens: n_prompt as u32,
                    generated_tokens: n_generated,
                    decode_steps,
                    prefill_ms,
                    decode_ms,
                    ttft_ms,
                    total_ms,
                    prompt_tok_per_s,
                    decode_tok_per_s,
                    finish_reason: finish_reason.to_owned(),
                    memory_breakdown: self.memory_breakdown(),
                },
            })
        }

        /// Prefill a slice of text tokens in `n_batch`-sized chunks. Returns `Ok(true)` if
        /// cancelled mid-prefill.
        fn prefill_text_tokens(
            &mut self,
            prompt_tokens: &mut [ffi::LlamaToken],
            cancel: Option<&AtomicBool>,
            t_start: &Instant,
        ) -> Result<bool, EngineError> {
            self.prefill_text_tokens_with_positions(prompt_tokens, None, false, cancel, t_start)
        }

        /// Prefill a slice of text tokens in `n_batch`-sized chunks with optional explicit
        /// `position_ids` (using `llama_batch_init` + `BatchGuard` when custom positions are
        /// supplied). Recognizes clean single-batch early-exit (`GGML_STATUS_ABORTED == 2`) when
        /// armed on `self.capture_slot`.
        fn prefill_text_tokens_with_positions(
            &mut self,
            prompt_tokens: &mut [ffi::LlamaToken],
            position_ids: Option<&[i32]>,
            all_logits: bool,
            cancel: Option<&AtomicBool>,
            _t_start: &Instant,
        ) -> Result<bool, EngineError> {
            let n_prompt = prompt_tokens.len();
            if let Some(pos) = position_ids
                && pos.len() != n_prompt
            {
                return Err(EngineError::HiddenState(format!(
                    "position_ids length ({}) does not match token count ({n_prompt})",
                    pos.len()
                )));
            }
            let batch_cap = (self.n_batch as usize).max(1);
            let mut offset = 0usize;
            while offset < n_prompt {
                if is_cancelled(cancel) {
                    return Ok(true);
                }
                let end = (offset + batch_cap).min(n_prompt);
                let is_last_chunk = end == n_prompt;
                let rc = if let Some(pos) = position_ids {
                    let chunk_toks = &prompt_tokens[offset..end];
                    let chunk_pos = &pos[offset..end];
                    let chunk_len = chunk_toks.len();
                    let chunk_len_i32 = i32::try_from(chunk_len).map_err(|_| {
                        EngineError::HiddenState("chunk length exceeds i32::MAX".into())
                    })?;
                    // SAFETY: Allocate a temporary `llama_batch` with capacity `chunk_len`,
                    // populate token/pos/seq_id/logits arrays within `0..chunk_len`, decode, and
                    // free unconditionally via `BatchGuard`.
                    let mut guard = BatchGuard {
                        batch: unsafe { ffi::llama_batch_init(chunk_len_i32, 0, 1) },
                    };
                    if guard.batch.token.is_null()
                        || guard.batch.pos.is_null()
                        || guard.batch.n_seq_id.is_null()
                        || guard.batch.seq_id.is_null()
                        || guard.batch.logits.is_null()
                    {
                        return Err(EngineError::ContextInit(
                            "llama_batch_init returned null buffer".into(),
                        ));
                    }
                    guard.batch.n_tokens = chunk_len_i32;
                    for i in 0..chunk_len {
                        let emit_logit = all_logits || (is_last_chunk && i + 1 == chunk_len);
                        // SAFETY: `i < chunk_len` and `guard.batch` was allocated for `chunk_len`
                        // tokens with `n_seq_max = 1`.
                        unsafe {
                            *guard.batch.token.add(i) = chunk_toks[i];
                            *guard.batch.pos.add(i) = chunk_pos[i];
                            *guard.batch.n_seq_id.add(i) = 1;
                            *(*guard.batch.seq_id.add(i)) = 0;
                            *guard.batch.logits.add(i) = i8::from(emit_logit);
                        }
                    }
                    // SAFETY: `self.ctx` and `guard.batch` are valid for the duration of `llama_decode`.
                    unsafe { ffi::llama_decode(self.ctx, guard.batch) }
                } else {
                    let chunk = &mut prompt_tokens[offset..end];
                    // SAFETY: `chunk` is live for the duration of `llama_decode`; `llama_batch_get_one`
                    // sets `pos = NULL` (auto-tracked) and `logits = NULL` (outputs logits for last token).
                    unsafe {
                        let batch = ffi::llama_batch_get_one(chunk.as_mut_ptr(), chunk.len() as i32);
                        ffi::llama_decode(self.ctx, batch)
                    }
                };
                if rc != 0 {
                    if is_cancelled(cancel) {
                        return Ok(true);
                    }
                    // `GGML_STATUS_ABORTED` (`rc == 2`) is expected ONLY when single-batch
                    // early-exit fired cleanly on the final chunk.
                    let clean_early_exit = rc == 2
                        && is_last_chunk
                        && self.capture_slot.as_ref().is_some_and(|slot| {
                            slot.lock()
                                .ok()
                                .and_then(|g| g.as_ref().map(HiddenStateCaptureState::early_exited))
                                .unwrap_or(false)
                        });
                    if clean_early_exit {
                        break;
                    }
                    return Err(EngineError::DecodeFailed {
                        code: rc,
                        phase: "prefill",
                    });
                }
                offset = end;
            }
            Ok(false)
        }

        /// Extract intermediate or final hidden states (`[seq_len, hidden_dim]`) via
        /// `llama_set_embeddings` + `cb_eval` tensor capture (`l_out-{layer}` / multi-layer
        /// `[9, 18, 27]` / `result_norm` / `embd`) with optional `libmtmd` vision/video
        /// conditioning, custom `position_ids` / right-padding, Qwen-Image-2 `_drop_idx` /
        /// `image_pad_mask`, Gemma 4 packing, and early-exit truncation.
        pub fn extract_hidden_states(
            &mut self,
            prompt: &str,
            spec: &HiddenStateSpec,
            multimodal: Option<&MultimodalPayload>,
            cancel: Option<&AtomicBool>,
        ) -> Result<HiddenStateOutput, EngineError> {
            let res = self.extract_hidden_states_inner(prompt, spec, multimodal, cancel);
            if let Err(shrink_err) = self.shrink_context_to_default() {
                tracing::warn!(
                    error = %shrink_err,
                    base_n_ctx = self.base_n_ctx,
                    "failed to shrink grown llama context back to default after extract_hidden_states"
                );
            }
            res
        }

        fn extract_hidden_states_inner(
            &mut self,
            prompt: &str,
            spec: &HiddenStateSpec,
            multimodal: Option<&MultimodalPayload>,
            cancel: Option<&AtomicBool>,
        ) -> Result<HiddenStateOutput, EngineError> {
            let t_start = Instant::now();
            if is_cancelled(cancel) {
                return Err(EngineError::HiddenState(
                    "hidden-state extraction cancelled".into(),
                ));
            }
            let _abort_guard = AbortSlotGuard::arm(self.abort_slot.as_ref(), cancel);
            spec.validate()?;

            // Resolve model-depth-dependent targets (e.g. `LastPreNorm` -> `l_out-{n_layer-1}`)
            // and validate explicit layer targets against the loaded model depth when known.
            let resolved_targets = spec.resolve_targets(self.n_layer)?;

            // Prepare/tokenize inputs BEFORE arming `EmbeddingsModeGuard { ctx: self.ctx }` so
            // `ensure_n_ctx` can safely expand `self.ctx` on demand when a long multimodal or
            // text prompt exceeds the default 4096 context window.
            enum PreparedHsInput {
                Multimodal {
                    chunks: crate::ffi::mtmd_bridge::OwnedMtmdChunks,
                    total_tokens: usize,
                    token_tags: Vec<u8>,
                    imask: Option<Vec<bool>>,
                },
                Text {
                    raw_tokens: Vec<ffi::LlamaToken>,
                },
            }

            let prepared_input =
                if let Some(mm) = multimodal.filter(|m| m.has_media_or_mode()) {
                    let default_marker = self
                        .mtmd
                        .as_ref()
                        .map(|m| m.marker().to_owned())
                        .unwrap_or_else(|| DEFAULT_MEDIA_MARKER.to_owned());
                    let (mm_prompt, bitmaps, plan) =
                        mm.build_prompt_and_bitmaps(prompt, &default_marker)?;
                    let add_special = plan
                        .as_ref()
                        .map_or(spec.add_special_tokens, |p| p.add_special_tokens);
                    let parse_special = plan
                        .as_ref()
                        .map_or(spec.parse_special, |p| p.parse_special);

                    if !bitmaps.is_empty() {
                        if spec.right_pad.is_some() || spec.position_ids.is_some() {
                            return Err(EngineError::HiddenState(
                                "custom position_ids / right_pad is not supported with multimodal bitmaps (libmtmd manages M-RoPE positions)"
                                    .into(),
                            ));
                        }
                        self.ensure_mmproj_loaded()?;
                        let vision_start_id = self.single_special_token(VISION_START_TOKEN);
                        let vision_end_id = self.single_special_token(VISION_END_TOKEN);
                        let image_pad_id = spec
                            .return_image_pad_mask
                            .then(|| self.single_special_token(IMAGE_PAD_TOKEN))
                            .flatten();
                        let chunks = {
                            let mtmd = self.mtmd.as_mut().ok_or_else(|| {
                                EngineError::Vision(crate::vision::VisionError::MtmdUnavailable(
                                    "multimodal hidden-state extraction requires a loaded `mmproj` projector"
                                        .into(),
                                ))
                            })?;
                            mtmd.tokenize(&mm_prompt, add_special, parse_special, &bitmaps)?
                        };
                        let total_tokens = chunks.total_tokens();
                        if total_tokens == 0 {
                            return Err(EngineError::HiddenState(
                                "multimodal prompt tokenized to 0 tokens".into(),
                            ));
                        }
                        let token_tags = build_token_tags_from_mtmd_chunks(
                            chunks.spans(),
                            vision_start_id,
                            vision_end_id,
                        );
                        let imask = spec.return_image_pad_mask.then(|| {
                            build_image_pad_mask_from_mtmd_chunks(chunks.spans(), image_pad_id)
                        });
                        self.ensure_n_ctx(total_tokens, spec.n_ctx, true)?;
                        PreparedHsInput::Multimodal {
                            chunks,
                            total_tokens,
                            token_tags,
                            imask,
                        }
                    } else {
                        let mut raw_tokens =
                            self.tokenize(&mm_prompt, add_special, parse_special)?;
                        if raw_tokens.is_empty() {
                            self.fallback_empty_hidden_state_tokens(&mut raw_tokens);
                        }
                        let required = spec
                            .effective_max_length()
                            .map_or(raw_tokens.len(), |max_len| raw_tokens.len().min(max_len));
                        self.ensure_n_ctx(required, spec.n_ctx, true)?;
                        PreparedHsInput::Text { raw_tokens }
                    }
                } else {
                    let mut raw_tokens =
                        self.tokenize(prompt, spec.add_special_tokens, spec.parse_special)?;
                    if raw_tokens.is_empty() {
                        self.fallback_empty_hidden_state_tokens(&mut raw_tokens);
                    }
                    let required = spec
                        .effective_max_length()
                        .map_or(raw_tokens.len(), |max_len| raw_tokens.len().min(max_len));
                    self.ensure_n_ctx(required, spec.n_ctx, true)?;
                    PreparedHsInput::Text { raw_tokens }
                };

            // Clear KV / recurrent state before encoding.
            // SAFETY: `self.ctx` is valid (post any `ensure_n_ctx` resize) and exclusively
            // borrowed via `&mut self`.
            unsafe {
                let mem = ffi::llama_get_memory(self.ctx);
                if !mem.is_null() {
                    ffi::llama_memory_clear(mem, true);
                }
                ffi::llama_set_embeddings(self.ctx, true);
            }
            let _embd_guard = EmbeddingsModeGuard { ctx: self.ctx };

            let capture_state = HiddenStateCaptureState::new(&resolved_targets)?;
            let capture_slot = self.capture_slot.as_ref().cloned().ok_or_else(|| {
                EngineError::HiddenState("capture slot unavailable on LlamaEngine".into())
            })?;
            // RAII guard ensures `capture_slot` is disarmed even if eval returns early or panics.
            let capture_guard = CaptureSlotGuard::arm(Arc::clone(&capture_slot), capture_state)?;

            let can_early_exit = spec.max_layer.is_some()
                && spec.required_layer_count().is_some()
                && (self.n_layer == 0 || spec.max_layer.is_some_and(|cap| cap <= self.n_layer));

            let (n_tokens, padded_len, token_tags, attention_mask, image_pad_mask, used_multimodal) =
                match prepared_input {
                    PreparedHsInput::Multimodal {
                        chunks,
                        total_tokens,
                        token_tags,
                        imask,
                    } => {
                        if total_tokens > self.n_ctx as usize {
                            return Err(EngineError::ContextExceeded {
                                prompt_tokens: total_tokens,
                                n_ctx: self.n_ctx,
                            });
                        }
                        if is_cancelled(cancel) {
                            return Err(EngineError::HiddenState(
                                "hidden-state extraction cancelled".into(),
                            ));
                        }
                        let mtmd = self
                            .mtmd
                            .as_mut()
                            .expect("mtmd presence verified during tokenization");
                        // SAFETY: `self.ctx` belongs to the same `self.model` that owns `mtmd`.
                        if let Err(e) = unsafe {
                            mtmd.inner_mut().eval_chunks(
                                self.ctx,
                                &chunks,
                                0,
                                0,
                                (self.n_batch as i32).max(1),
                                true,
                            )
                        } {
                            if is_cancelled(cancel) {
                                return Err(EngineError::HiddenState(
                                    "hidden-state extraction cancelled".into(),
                                ));
                            }
                            return Err(EngineError::Vision(crate::vision::VisionError::Mtmd(e)));
                        }
                        (total_tokens, total_tokens, token_tags, None, imask, true)
                    }
                    PreparedHsInput::Text { raw_tokens } => {
                        let raw_len = raw_tokens.len();
                        let plan = self.prepare_text_hidden_state_batch(raw_tokens, spec)?;
                        if raw_len > plan.real_len {
                            tracing::info!(
                                raw_tokens = raw_len,
                                truncated_tokens = plan.real_len,
                                max_length = ?spec.effective_max_length(),
                                "truncated hidden-state prompt tokens to max_length"
                            );
                        }
                        let mut tokens = plan.decode_tokens;
                        let n_tokens = plan.real_len;
                        let padded_len = plan.padded_len;
                        if can_early_exit && n_tokens <= self.n_batch as usize {
                            if let Ok(mut guard) = capture_slot.lock()
                                && let Some(st) = guard.as_mut()
                            {
                                st.arm_early_exit(n_tokens);
                            }
                        }
                        let mut imask = self.compute_text_image_pad_mask(&tokens, spec);
                        if let Some(ref mut mask) = imask {
                            mask.resize(padded_len, false);
                        }
                        let need_all_logits = resolved_targets.iter().any(|t| {
                            matches!(t, HiddenStateTarget::FinalNorm | HiddenStateTarget::LastPreNorm)
                                || (self.n_layer > 0
                                    && matches!(t, HiddenStateTarget::LayerOut(idx) if *idx + 1 >= self.n_layer))
                        });
                        if self.prefill_text_tokens_with_positions(
                            &mut tokens,
                            plan.position_ids.as_deref(),
                            need_all_logits,
                            cancel,
                            &t_start,
                        )? {
                            return Err(EngineError::HiddenState(
                                "hidden-state extraction cancelled".into(),
                            ));
                        }
                        (
                            n_tokens,
                            padded_len,
                            vec![TOKEN_TAG_TEXT; padded_len],
                            plan.attention_mask,
                            imask,
                            false,
                        )
                    }
                };

            let mut captured = capture_guard.disarm_and_take()?;

            // Guarded `FinalNorm` fallback: strictly single-batch non-multimodal text prefill so
            // `llama_get_embeddings_ith(ctx, i)` never indexes past `last_batch_tokens` (`GGML_ABORT`).
            if !captured.all_captured()
                && let Some(total_elems) = check_final_norm_ith_fallback(
                    &resolved_targets,
                    used_multimodal,
                    n_tokens,
                    self.n_batch as usize,
                    self.n_embd,
                )?
            {
                let mut rows = Vec::with_capacity(total_elems);
                let mut fallback_ok = true;
                for i in 0..n_tokens {
                    // SAFETY: Single-batch text decode (`n_tokens <= n_batch`) completed with
                    // embeddings enabled; valid ptr covers `self.n_embd` contiguous `f32` values.
                    let ptr = unsafe { ffi::llama_get_embeddings_ith(self.ctx, i as i32) };
                    if ptr.is_null() {
                        fallback_ok = false;
                        break;
                    }
                    // SAFETY: `ptr` is non-null and points to `self.n_embd` contiguous `f32` values.
                    let slice = unsafe { std::slice::from_raw_parts(ptr, self.n_embd) };
                    rows.extend_from_slice(slice);
                }
                if fallback_ok {
                    captured.record_f32_rows("result_norm", self.n_embd, n_tokens, &rows)?;
                }
            }

            if padded_len > n_tokens {
                captured.zero_pad_right(padded_len)?;
            }

            let stats = HiddenStateStats {
                prompt_tokens: padded_len as u32,
                vision_tokens: 0,
                text_tokens: 0,
                encode_ms: t_start.elapsed().as_secs_f64() * 1000.0,
                memory_breakdown: self.memory_breakdown(),
            };
            let effective_drop_idx = resolve_effective_drop_idx(
                spec.drop_idx,
                multimodal.and_then(|m| m.qwen3vl_mode),
                |prefix| Ok(self.tokenize(prefix, false, true)?.len()),
            )?;
            let effective_spec = if effective_drop_idx != spec.drop_idx {
                let mut cloned = spec.clone();
                cloned.drop_idx = effective_drop_idx;
                std::borrow::Cow::Owned(cloned)
            } else {
                std::borrow::Cow::Borrowed(spec)
            };
            captured.assemble_with_options(
                effective_spec.as_ref(),
                token_tags,
                attention_mask,
                image_pad_mask,
                stats,
            )
        }

        fn prepare_text_hidden_state_batch(
            &self,
            tokens: Vec<ffi::LlamaToken>,
            spec: &HiddenStateSpec,
        ) -> Result<TextHiddenStateBatchPlan, EngineError> {
            plan_text_hidden_state_batch(tokens, spec, self.n_ctx)
        }

        fn compute_text_image_pad_mask(
            &self,
            tokens: &[ffi::LlamaToken],
            spec: &HiddenStateSpec,
        ) -> Option<Vec<bool>> {
            if !spec.return_image_pad_mask {
                return None;
            }
            let pad_id = self.single_special_token(IMAGE_PAD_TOKEN);
            Some(
                tokens
                    .iter()
                    .map(|&t| pad_id.is_some_and(|id| t == id))
                    .collect(),
            )
        }

        /// Resolve a single special token string (e.g. `<|vision_start|>`) to its token ID.
        fn single_special_token(&self, token_str: &str) -> Option<ffi::LlamaToken> {
            let ids = self.tokenize(token_str, false, true).ok()?;
            if ids.len() == 1 {
                Some(ids[0])
            } else {
                None
            }
        }

        /// Populate a single fallback token when an empty text prompt tokenized to 0 tokens with
        /// `add_special_tokens = false` (e.g. Qwen3-VL text-only conditioning on `""`).
        fn fallback_empty_hidden_state_tokens(&self, tokens: &mut Vec<ffi::LlamaToken>) {
            if !tokens.is_empty() {
                return;
            }
            if let Ok(space_tokens) = self.tokenize(" ", false, false)
                && !space_tokens.is_empty()
            {
                tokens.extend(space_tokens);
                return;
            }
            // SAFETY: `self.vocab` is valid for the lifetime of `self`.
            let bos = unsafe { ffi::llama_vocab_bos(self.vocab) };
            if bos != ffi::LLAMA_TOKEN_NULL {
                tokens.push(bos);
                return;
            }
            // SAFETY: `self.vocab` is valid for the lifetime of `self`.
            let eos = unsafe { ffi::llama_vocab_eos(self.vocab) };
            if eos != ffi::LLAMA_TOKEN_NULL {
                tokens.push(eos);
            }
        }
    }

    fn is_cancelled(cancel: Option<&AtomicBool>) -> bool {
        cancel.is_some_and(|flag| flag.load(Ordering::Acquire))
    }

    /// NUL-terminated C regex pattern matching [`super::PLE_CPU_OVERRIDE_PATTERN`].
    const PLE_CPU_OVERRIDE_CSTR: &std::ffi::CStr = c"^(per_layer_token_embd|engram_embd)\\.";

    /// Owns `llama_model_params` alongside any `tensor_buft_overrides` array, dynamic override
    /// regex string(s), and optional temporary borrowed-CPU placement buffer type so pointers
    /// passed to `llama_model_init_from_user` / `llama_model_load_from_file` stay valid for the
    /// entire load.
    pub(super) struct OwnedModelParams<'a> {
        params: ffi::LlamaModelParams,
        overrides: Vec<ffi::LlamaModelTensorBuftOverride>,
        /// Arc-backed NUL-terminated MoE routed-expert override regex referenced by `overrides`
        /// (avoids `Box`/`Unique` pointer invalidation when `OwnedModelParams` moves).
        _moe_override_pattern: Option<Arc<CString>>,
        _borrowed_cpu_buft: Option<loader::live::BorrowedCpuBuftGuard<'a>>,
    }

    impl OwnedModelParams<'static> {
        pub(super) fn new(
            config: &EngineConfig,
            place_ple_on_cpu: bool,
            is_mmap_file: bool,
            from_pinned_weights: bool,
        ) -> Self {
            let is_partial_cpu_offload = config.n_gpu_layers >= 0;
            Self::new_with_borrowed_cpu_buft(
                config,
                place_ple_on_cpu,
                is_mmap_file,
                from_pinned_weights,
                is_partial_cpu_offload,
                None,
                None,
            )
        }
    }

    impl<'a> OwnedModelParams<'a> {
        pub(super) fn new_with_borrowed_cpu_buft(
            config: &EngineConfig,
            place_ple_on_cpu: bool,
            is_mmap_file: bool,
            from_pinned_weights: bool,
            is_partial_cpu_offload: bool,
            moe_override_pattern: Option<&str>,
            borrowed_cpu_buft: Option<loader::live::BorrowedCpuBuftGuard<'a>>,
        ) -> Self {
            // SAFETY: Always initialize from `llama_model_default_params()` to preserve ABI defaults.
            let mut params = unsafe { ffi::llama_model_default_params() };
            params.n_gpu_layers = config.n_gpu_layers;
            params.split_mode = ffi::LlamaSplitMode::None.to_raw();
            params.main_gpu = config.main_gpu;
            if is_mmap_file {
                params.load_mode = ffi::LlamaLoadMode::Mmap.to_raw();
            }
            let is_tensorfs_stream = !is_mmap_file && !from_pinned_weights;
            if super::should_disable_llama_host_pinning(
                place_ple_on_cpu,
                from_pinned_weights,
                is_partial_cpu_offload || moe_override_pattern.is_some(),
                is_tensorfs_stream,
            ) {
                params.no_host = true;
            }

            let mut overrides = Vec::new();
            if place_ple_on_cpu {
                // Keep Qwen4's ~20.5B PLE table demand-paged in mmap when loading from a GGUF file,
                // or in pageable CPU host RAM (`no_host = true` prevents `cudaHostAlloc` pinning
                // 10–20 GiB) when loading from TensorFS / pinned RAM via `llama_model_init_from_user`.
                params.lazy_mode = if is_mmap_file {
                    ffi::LlamaLazyMode::On.to_raw()
                } else {
                    ffi::LlamaLazyMode::Off.to_raw()
                };
                let cpu_buft = match &borrowed_cpu_buft {
                    Some(guard) if !guard.as_buft().is_null() => guard.as_buft(),
                    // SAFETY: `ggml_backend_cpu_buffer_type()` returns the global static CPU buffer type.
                    _ => unsafe { ffi::ggml_backend_cpu_buffer_type() },
                };
                overrides.push(ffi::LlamaModelTensorBuftOverride {
                    pattern: PLE_CPU_OVERRIDE_CSTR.as_ptr(),
                    buft: cpu_buft,
                });
            }
            let moe_override_cstr = moe_override_pattern
                .and_then(|pat| CString::new(pat).ok())
                .map(Arc::new);
            if let Some(ref pat) = moe_override_cstr {
                // SAFETY: `ggml_backend_cpu_buffer_type()` returns the global static CPU buffer
                // type (enabling upstream `llama_model_loader` to select optimal CPU repacked
                // weight buffer types for routed MoE experts).
                let cpu_buft = unsafe { ffi::ggml_backend_cpu_buffer_type() };
                overrides.push(ffi::LlamaModelTensorBuftOverride {
                    pattern: pat.as_ptr(),
                    buft: cpu_buft,
                });
            }
            if !overrides.is_empty() {
                overrides.push(ffi::LlamaModelTensorBuftOverride {
                    pattern: std::ptr::null(),
                    buft: std::ptr::null_mut(),
                });
            }

            Self {
                params,
                overrides,
                _moe_override_pattern: moe_override_cstr,
                _borrowed_cpu_buft: borrowed_cpu_buft,
            }
        }

        pub(super) fn as_raw(&self) -> ffi::LlamaModelParams {
            let mut params = self.params;
            params.tensor_buft_overrides = if self.overrides.is_empty() {
                std::ptr::null()
            } else {
                self.overrides.as_ptr()
            };
            params
        }
    }

    fn build_context_params(config: &EngineConfig) -> ffi::LlamaContextParams {
        // SAFETY: Always initialize from `llama_context_default_params()` to preserve ABI defaults.
        let mut params = unsafe { ffi::llama_context_default_params() };
        params.n_ctx = config.n_ctx;
        params.n_batch = config.n_batch.max(1);
        params.n_ubatch = config.n_ubatch.min(params.n_batch).max(1);
        params.n_seq_max = 1;
        params.flash_attn_type = config.flash_attn.to_raw();
        params.offload_kqv = config.n_gpu_layers != 0;
        params.no_perf = true;
        let threads = super::resolved_cpu_threads(config.n_threads);
        params.n_threads = threads;
        params.n_threads_batch = threads;
        params
    }

    fn build_sampler(
        req: &GenerationRequest,
        vocab: *const ffi::LlamaVocab,
        n_vocab: i32,
        n_ctx: u32,
    ) -> Result<SamplerGuard, EngineError> {
        let plan = build_sampler_plan_with_grammar(
            req.temperature,
            req.top_p,
            req.top_k,
            req.presence_penalty,
            req.seed,
            n_vocab,
            n_ctx,
            req.grammar.as_deref(),
        )?;
        // SAFETY: `llama_sampler_chain_default_params` and `llama_sampler_chain_init` have no preconditions.
        let chain = unsafe {
            let sparams = ffi::llama_sampler_chain_default_params();
            ffi::llama_sampler_chain_init(sparams)
        };
        if chain.is_null() {
            return Err(EngineError::ContextInit(
                "llama_sampler_chain_init returned null".into(),
            ));
        }
        let guard = SamplerGuard { ptr: chain };
        for step in plan {
            let child = match step {
                SamplerStep::Penalties {
                    n_vocab,
                    penalty_last_n,
                    penalty_repeat,
                    penalty_freq,
                    penalty_present,
                } => {
                    // SAFETY: Pure FFI sampler constructor; ownership transfers to `guard.ptr` below.
                    unsafe {
                        ffi::llama_sampler_init_penalties(
                            n_vocab,
                            penalty_last_n,
                            penalty_repeat,
                            penalty_freq,
                            penalty_present,
                        )
                    }
                }
                SamplerStep::Grammar { grammar, root } => {
                    let c_grammar = CString::new(grammar).map_err(|_| {
                        EngineError::ContextInit(
                            "grammar string contains interior NUL byte".into(),
                        )
                    })?;
                    let c_root = CString::new(root).map_err(|_| {
                        EngineError::ContextInit(
                            "grammar root rule contains interior NUL byte".into(),
                        )
                    })?;
                    // SAFETY: `vocab` is live for the lifetime of `LlamaEngine`, and
                    // `llama_sampler_init_grammar` copies `grammar_str` and `grammar_root`
                    // into owned `std::string`s during initialization (returning null on parse error).
                    let ptr = unsafe {
                        ffi::llama_sampler_init_grammar(
                            vocab,
                            c_grammar.as_ptr(),
                            c_root.as_ptr(),
                        )
                    };
                    if ptr.is_null() {
                        return Err(EngineError::ContextInit(
                            "llama_sampler_init_grammar rejected GBNF grammar".into(),
                        ));
                    }
                    ptr
                }
                // SAFETY: Pure FFI sampler constructors; ownership transfers to `guard.ptr` below.
                SamplerStep::TopK(k) => unsafe { ffi::llama_sampler_init_top_k(k) },
                SamplerStep::TopP { p, min_keep } => unsafe {
                    ffi::llama_sampler_init_top_p(p, min_keep)
                },
                SamplerStep::Temp(t) => unsafe { ffi::llama_sampler_init_temp(t) },
                SamplerStep::Dist { seed } => unsafe { ffi::llama_sampler_init_dist(seed) },
                SamplerStep::Greedy => unsafe { ffi::llama_sampler_init_greedy() },
            };
            if child.is_null() {
                return Err(EngineError::ContextInit(
                    "llama_sampler_init returned null".into(),
                ));
            }
            // SAFETY: `guard.ptr` is a valid sampler chain and `child` is non-null; ownership of
            // `child` transfers into `guard.ptr`.
            unsafe {
                ffi::llama_sampler_chain_add(guard.ptr, child);
            }
        }
        Ok(guard)
    }

    fn read_model_desc(model: *const ffi::LlamaModel) -> String {
        let mut buf = [0u8; 256];
        // SAFETY: `model` is valid and `buf` has 256 writable bytes.
        let n = unsafe {
            ffi::llama_model_desc(model, buf.as_mut_ptr().cast::<c_char>(), buf.len())
        };
        if n <= 0 {
            return String::new();
        }
        CStr::from_bytes_until_nul(&buf)
            .map(|cstr| cstr.to_string_lossy().into_owned())
            .unwrap_or_else(|_| {
                let len = (n as usize).min(buf.len());
                String::from_utf8_lossy(&buf[..len]).into_owned()
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_first_device_handles_empty_single_and_csv() {
        assert_eq!(parse_first_device(""), 0);
        assert_eq!(parse_first_device("0"), 0);
        assert_eq!(parse_first_device("2"), 2);
        assert_eq!(parse_first_device(" 1 , 3 "), 1);
        assert_eq!(parse_first_device("-1"), 0);
        assert_eq!(parse_first_device("bad"), 0);
        assert_eq!(resolve_cuda_device_ordinal("1", Some("1")), 0);
        assert_eq!(resolve_cuda_device_ordinal("cuda:1", Some("1")), 0);
        assert_eq!(resolve_cuda_device_ordinal("3", Some("2,3")), 1);
        assert_eq!(resolve_cuda_device_ordinal("1", None), 1);
        assert_eq!(resolve_cuda_device_ordinal("GPU-abc", Some("GPU-abc")), 0);
    }

    #[test]
    fn stop_stream_buffer_reassembles_split_utf8_without_replacement() {
        // 4-byte emoji '🚀' = [0xF0, 0x9F, 0x9A, 0x80] split across 2 tokens.
        let mut buf = StopStreamBuffer::new(&[]);
        let (d1, stop1) = buf.push_bytes(&[b'h', b'i', b' ', 0xF0, 0x9F]);
        assert_eq!(d1, "hi ");
        assert!(!stop1);

        let (d2, stop2) = buf.push_bytes(&[0x9A, 0x80, b'!']);
        assert_eq!(d2, "🚀!");
        assert!(!stop2);

        assert_eq!(buf.finish(), "");
    }

    #[test]
    fn stop_stream_buffer_matches_stop_sequence_spanning_multiple_tokens() {
        let mut buf = StopStreamBuffer::new(&["<|end|>".to_owned(), "\n\n".to_owned()]);
        let mut emitted = String::new();

        let (d, s) = buf.push_bytes(b"Hello ");
        assert!(!s);
        emitted.push_str(&d);

        let (d, s) = buf.push_bytes(b"world<|");
        assert!(!s);
        emitted.push_str(&d);
        assert!(!emitted.contains("<|"), "must not leak partial stop prefix");

        let (d, s) = buf.push_bytes(b"end|>trailing");
        assert!(s, "must stop once full sequence arrives");
        emitted.push_str(&d);
        emitted.push_str(&buf.finish());

        assert_eq!(emitted, "Hello world");
    }

    #[test]
    fn stop_stream_buffer_flushes_non_matching_partial_prefix_on_finish() {
        let mut buf = StopStreamBuffer::new(&["STOP".to_owned()]);
        let mut emitted = String::new();

        let (d, s) = buf.push_bytes(b"almost STO");
        assert!(!s);
        emitted.push_str(&d);
        assert_eq!(emitted, "almost ");

        emitted.push_str(&buf.finish());
        assert_eq!(emitted, "almost STO");
    }

    #[test]
    fn parses_proc_status_vm_hwm_bytes() {
        let sample = "Name:\tcozy-llm\nVmPeak:\t  512000 kB\nVmHWM:\t  123456 kB\nVmRSS:\t  100000 kB\n";
        assert_eq!(
            parse_proc_status_vm_hwm_bytes(sample),
            Some(123_456 * 1024)
        );
        assert_eq!(parse_proc_status_vm_hwm_bytes("VmHWM:\t4 MB\n"), Some(4 * 1024 * 1024));
        assert_eq!(parse_proc_status_vm_hwm_bytes("Name:\tempty\n"), None);
        #[cfg(target_os = "linux")]
        assert!(peak_host_rss_bytes().is_some_and(|b| b > 0));
    }

    #[test]
    fn bf16_rne_and_f16_conversions_preserve_precision_and_ties() {
        // Exact BF16 values round-trip cleanly.
        for &v in &[0.0f32, -0.0, 1.0, -2.5, 42.0, 1024.0] {
            let bf = f32_to_bf16_rne(v);
            assert_eq!(bf16_to_f32(bf).to_bits(), v.to_bits());
        }
        // Round-to-nearest-even tie check: 1.0 = 0x3F80_0000; half ULP = 0x3F80_8000 -> rounds to even 0x3F80.
        assert_eq!(f32_to_bf16_rne(f32::from_bits(0x3F80_8000)), 0x3F80);
        // Odd LSB tie: 0x3F81_8000 -> rounds up to even 0x3F82.
        assert_eq!(f32_to_bf16_rne(f32::from_bits(0x3F81_8000)), 0x3F82);
        // Quiet NaN stays NaN.
        assert!(bf16_to_f32(f32_to_bf16_rne(f32::NAN)).is_nan());

        // IEEE-754 binary16 conversions: 0.0, 1.0 (0x3C00), -2.0 (0xC000), 0.5 (0x3800), smallest subnormal (0x0001).
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xC000), -2.0);
        assert_eq!(f16_to_f32(0x3800), 0.5);
        assert!((f16_to_f32(0x0001) - 2.0f32.powi(-24)).abs() < 1e-12);
    }

    #[test]
    fn hidden_state_capture_selects_l_out_50_and_distinguishes_pre_vs_final_norm() {
        // Direct l_out-50 target (pre-final-norm hook).
        let mut cap =
            HiddenStateCaptureState::new(&[HiddenStateTarget::LayerOut(50)]).expect("capture");
        assert!(cap.should_observe("l_out-50"));
        assert!(!cap.should_observe("l_out-49"));
        assert!(!cap.should_observe("result_norm"));
        assert!(!cap.should_observe("ffn_out-50"));

        // Verify HF 1-based helper maps hidden_states[50] -> l_out-49 and hidden_states[0] -> embd.
        assert_eq!(
            HiddenStateTarget::from_hf_hidden_state(50).tensor_name(),
            "l_out-49"
        );
        assert_eq!(
            HiddenStateTarget::from_hf_hidden_state(0).tensor_name(),
            "embd"
        );
        assert_eq!(HiddenStateTarget::FinalNorm.tensor_name(), "result_norm");
        assert_eq!(HiddenStateTarget::LastPreNorm.tensor_name(), "last_pre_norm");

        // Verify `LastPreNorm` dynamically resolves to `l_out-{n_layer - 1}` for any model depth.
        let last_pre_spec = HiddenStateSpec {
            targets: vec![HiddenStateTarget::LastPreNorm],
            ..HiddenStateSpec::default()
        };
        assert_eq!(last_pre_spec.required_layer_count(), None);
        assert_eq!(
            last_pre_spec.resolve_targets(36).expect("36-layer Qwen3-VL-8B"),
            vec![HiddenStateTarget::LayerOut(35)]
        );
        assert_eq!(
            last_pre_spec.resolve_targets(28).expect("28-layer"),
            vec![HiddenStateTarget::LayerOut(27)]
        );
        assert!(last_pre_spec.resolve_targets(0).is_err());
        let dup_spec = HiddenStateSpec {
            targets: vec![HiddenStateTarget::LayerOut(35), HiddenStateTarget::LastPreNorm],
            ..HiddenStateSpec::default()
        };
        let dup_resolved = dup_spec.resolve_targets(36).expect("resolve dup");
        assert!(HiddenStateCaptureState::new(&dup_resolved).is_err());

        // Simulate 2-chunk prefill (2 tokens then 1 token, hidden_dim = 4).
        cap.record_f32_rows("l_out-49", 4, 2, &[99.0; 8])
            .expect("ignored non-target");
        cap.record_f32_rows("l_out-50", 4, 2, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
            .expect("chunk 1");
        cap.record_f32_rows("l_out-50", 4, 1, &[9.0, 10.0, 11.0, 12.0])
            .expect("chunk 2");
        cap.record_f32_rows("result_norm", 4, 3, &[0.0; 12])
            .expect("ignored final norm");

        let out = cap
            .assemble(
                HiddenStateDtype::F32,
                true,
                vec![TOKEN_TAG_TEXT, TOKEN_TAG_VISION, TOKEN_TAG_TEXT],
                HiddenStateStats::default(),
            )
            .expect("assemble");
        assert_eq!(out.shape, [3, 4]);
        assert_eq!(out.dtype, HiddenStateDtype::F32);
        assert_eq!(out.captured_layers, vec!["l_out-50"]);
        assert_eq!(
            out.token_tags,
            vec![TOKEN_TAG_TEXT, TOKEN_TAG_VISION, TOKEN_TAG_TEXT]
        );
        assert_eq!(out.stats.prompt_tokens, 3);
        assert_eq!(out.stats.vision_tokens, 1);
        assert_eq!(out.stats.text_tokens, 2);
        let decoded: Vec<f32> = out
            .bytes()
            .expect("bytes")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        assert_eq!(
            decoded,
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]
        );
    }

    #[test]
    fn hidden_state_capture_multi_layer_9_18_27_concatenates_per_token() {
        let targets = [
            HiddenStateTarget::LayerOut(9),
            HiddenStateTarget::LayerOut(18),
            HiddenStateTarget::LayerOut(27),
        ];
        let mut cap = HiddenStateCaptureState::new(&targets).expect("capture");
        assert!(cap.should_observe("l_out-9"));
        assert!(cap.should_observe("l_out-18"));
        assert!(cap.should_observe("l_out-27"));
        assert!(!cap.should_observe("l_out-10"));

        // 2 tokens, hidden_dim = 2 per layer -> concatenated [2, 6].
        cap.record_f32_rows("l_out-9", 2, 2, &[1.0, 2.0, 3.0, 4.0])
            .expect("l9");
        // Test BF16 raw bytes path for l_out-18.
        let l18_bf16 = encode_f32_slice_as_dtype(&[10.0, 20.0, 30.0, 40.0], HiddenStateDtype::Bf16);
        cap.record_raw_ggml_bytes("l_out-18", GGML_TYPE_BF16, 2, 2, &l18_bf16)
            .expect("l18");
        cap.record_f32_rows("l_out-27", 2, 2, &[100.0, 200.0, 300.0, 400.0])
            .expect("l27");

        let out = cap
            .assemble(
                HiddenStateDtype::Bf16,
                true,
                vec![TOKEN_TAG_TEXT, TOKEN_TAG_TEXT],
                HiddenStateStats::default(),
            )
            .expect("assemble");
        assert_eq!(out.shape, [2, 6]);
        assert_eq!(out.captured_layers, vec!["l_out-9", "l_out-18", "l_out-27"]);
        let vals: Vec<f32> = out
            .bytes()
            .expect("bytes")
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16_to_f32(u16::from_le_bytes(c)))
            .collect();
        // Token 0: [l9_0, l18_0, l27_0], Token 1: [l9_1, l18_1, l27_1]
        assert_eq!(
            vals,
            vec![1.0, 2.0, 10.0, 20.0, 100.0, 200.0, 3.0, 4.0, 30.0, 40.0, 300.0, 400.0]
        );
    }

    #[test]
    fn hidden_state_capture_supports_final_norm_target() {
        let mut cap =
            HiddenStateCaptureState::new(&[HiddenStateTarget::FinalNorm]).expect("capture");
        assert!(cap.should_observe("result_norm"));
        assert!(!cap.should_observe("l_out-0"));
        cap.record_f32_rows("result_norm", 3, 2, &[0.5, -1.0, 2.0, 1.5, 0.0, -0.5])
            .expect("record");
        let out = cap
            .assemble(
                HiddenStateDtype::F32,
                true,
                Vec::new(),
                HiddenStateStats::default(),
            )
            .expect("assemble");
        assert_eq!(out.shape, [2, 3]);
        assert_eq!(out.captured_layers, vec!["result_norm"]);
        assert_eq!(out.token_tags, vec![TOKEN_TAG_TEXT, TOKEN_TAG_TEXT]);

        // Mixed decoder LayerOut + FinalNorm (p-h3-image layers 12,18,24,30 + result_norm).
        let mixed_targets = [
            HiddenStateTarget::LayerOut(12),
            HiddenStateTarget::LayerOut(18),
            HiddenStateTarget::LayerOut(24),
            HiddenStateTarget::LayerOut(30),
            HiddenStateTarget::FinalNorm,
        ];
        let mut mixed = HiddenStateCaptureState::new(&mixed_targets).expect("mixed capture");
        for (i, name) in ["l_out-12", "l_out-18", "l_out-24", "l_out-30", "result_norm"]
            .iter()
            .enumerate()
        {
            assert!(mixed.should_observe(name));
            let base = (i + 1) as f32;
            mixed
                .record_f32_rows(name, 2, 2, &[base, base + 0.5, base + 1.0, base + 1.5])
                .expect("record mixed");
        }
        let mixed_out = mixed
            .assemble(
                HiddenStateDtype::F32,
                true,
                vec![TOKEN_TAG_TEXT, TOKEN_TAG_VISION],
                HiddenStateStats::default(),
            )
            .expect("assemble mixed");
        assert_eq!(mixed_out.shape, [2, 10]);
        assert_eq!(
            mixed_out.captured_layers,
            vec!["l_out-12", "l_out-18", "l_out-24", "l_out-30", "result_norm"]
        );

        // Mixed decoder LayerOut + FinalNorm when `llama.cpp b12466` `build_pooling` renames
        // `result_norm` in place to `result_embd_pooled` under `llama_set_embeddings(true)`.
        let mut mixed_pooled =
            HiddenStateCaptureState::new(&mixed_targets).expect("mixed pooled capture");
        for (i, name) in [
            "l_out-12",
            "l_out-18",
            "l_out-24",
            "l_out-30",
            "result_embd_pooled",
        ]
        .iter()
        .enumerate()
        {
            assert!(mixed_pooled.should_observe(name), "must observe {name}");
            let base = (i + 1) as f32;
            mixed_pooled
                .record_f32_rows(name, 2, 2, &[base, base + 0.5, base + 1.0, base + 1.5])
                .expect("record mixed pooled");
        }
        assert!(mixed_pooled.all_captured());
        let mixed_pooled_out = mixed_pooled
            .assemble(
                HiddenStateDtype::F32,
                true,
                vec![TOKEN_TAG_TEXT, TOKEN_TAG_VISION],
                HiddenStateStats::default(),
            )
            .expect("assemble mixed pooled");
        assert_eq!(mixed_pooled_out.shape, [2, 10]);
        assert_eq!(
            mixed_pooled_out.captured_layers,
            vec!["l_out-12", "l_out-18", "l_out-24", "l_out-30", "result_norm"]
        );
        assert_eq!(mixed_pooled_out.bytes(), mixed_out.bytes());

        // Guard against double-capture when a graph emits both `result_norm` and a downstream
        // `result_embd_pooled` tensor.
        let mut dedup =
            HiddenStateCaptureState::new(&[HiddenStateTarget::FinalNorm]).expect("dedup capture");
        assert!(dedup.should_observe("result_norm"));
        assert!(dedup.should_observe("result_embd_pooled"));
        dedup
            .record_f32_rows("result_norm", 2, 1, &[1.0, 2.0])
            .expect("record direct result_norm");
        assert!(
            !dedup.should_observe("result_embd_pooled"),
            "must not double-capture result_embd_pooled after direct result_norm"
        );
        dedup
            .record_f32_rows("result_embd_pooled", 2, 1, &[9.0, 9.0])
            .expect("ignore redundant result_embd_pooled");
        let dedup_out = dedup
            .assemble(
                HiddenStateDtype::F32,
                true,
                vec![TOKEN_TAG_TEXT],
                HiddenStateStats::default(),
            )
            .expect("assemble dedup");
        assert_eq!(dedup_out.shape, [1, 2]);
        assert_eq!(dedup_out.bytes().unwrap(), &[0, 0, 128, 63, 0, 0, 0, 64]);
    }

    #[test]
    fn safetensors_spool_writer_round_trips_bf16_and_f32_and_blocks_traversal_and_symlinks() {
        let dir = tempfile::tempdir().expect("tempdir");
        let spool = dir.path().join("spool-hs");

        let mut cap =
            HiddenStateCaptureState::new(&[HiddenStateTarget::LayerOut(50)]).expect("capture");
        cap.record_f32_rows("l_out-50", 4, 2, &[1.0, -2.0, 3.5, 4.0, -0.5, 6.0, 7.0, 8.0])
            .expect("record");
        let out_bf16 = cap
            .assemble(
                HiddenStateDtype::Bf16,
                true,
                vec![TOKEN_TAG_TEXT, TOKEN_TAG_VISION],
                HiddenStateStats::default(),
            )
            .expect("assemble bf16");

        let receipt = write_hidden_states_to_spool(
            &spool,
            "hidden_states.safetensors",
            HiddenStateSpoolFormat::Safetensors,
            &out_bf16,
        )
        .expect("write safetensors");
        assert!(receipt.digest.starts_with("sha256:"));
        assert_eq!(receipt.format, HiddenStateSpoolFormat::Safetensors);

        // Parse safetensors binary layout: 8-byte LE header len + JSON header + raw tensor bytes.
        let raw = fs::read(&receipt.path).expect("read safetensors");
        assert_eq!(raw.len() as u64, receipt.length);
        let header_len = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
        let header: serde_json::Value =
            serde_json::from_slice(&raw[8..8 + header_len]).expect("valid safetensors json");
        assert_eq!(header["hidden_states"]["dtype"], "BF16");
        assert_eq!(header["hidden_states"]["shape"], serde_json::json!([2, 4]));
        assert_eq!(header["hidden_states"]["data_offsets"], serde_json::json!([0, 16]));
        assert_eq!(header["token_tags"]["dtype"], "U8");
        assert_eq!(header["token_tags"]["shape"], serde_json::json!([2]));
        assert_eq!(header["token_tags"]["data_offsets"], serde_json::json!([16, 18]));
        assert_eq!(header["__metadata__"]["captured_layers"], "l_out-50");

        let data_section = &raw[8 + header_len..];
        assert_eq!(&data_section[..16], out_bf16.bytes().unwrap());
        assert_eq!(&data_section[16..18], &[TOKEN_TAG_TEXT, TOKEN_TAG_VISION]);

        // Raw `.bin` F32 spool write.
        let mut cap_f32 =
            HiddenStateCaptureState::new(&[HiddenStateTarget::FinalNorm]).expect("capture f32");
        cap_f32
            .record_f32_rows("result_norm", 2, 1, &[0.25, -0.75])
            .expect("record f32");
        let out_f32 = cap_f32
            .assemble(
                HiddenStateDtype::F32,
                true,
                vec![TOKEN_TAG_TEXT],
                HiddenStateStats::default(),
            )
            .expect("assemble f32");
        let bin_receipt = write_hidden_states_to_spool(
            &spool,
            "hidden_states.bin",
            HiddenStateSpoolFormat::Bin,
            &out_f32,
        )
        .expect("write bin");
        assert_eq!(bin_receipt.length, 8);
        assert_eq!(fs::read(&bin_receipt.path).expect("read bin"), out_f32.bytes().unwrap());

        // Path traversal rejections on filename and spool path.
        assert!(write_hidden_states_to_spool(
            &spool,
            "../escape.safetensors",
            HiddenStateSpoolFormat::Safetensors,
            &out_bf16
        )
        .is_err());
        assert!(write_hidden_states_to_spool(
            &spool,
            "sub/nested.safetensors",
            HiddenStateSpoolFormat::Safetensors,
            &out_bf16
        )
        .is_err());
        assert!(write_hidden_states_to_spool(
            &dir.path().join("spool-hs").join("..").join("escape"),
            "hidden_states.safetensors",
            HiddenStateSpoolFormat::Safetensors,
            &out_bf16
        )
        .is_err());

        // Symlink rejections (both symlinked target file inside spool AND symlinked spool dir).
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let outside_file = dir.path().join("outside.txt");
            fs::write(&outside_file, b"untouched").expect("write outside");
            let sym_target = spool.join("link.safetensors");
            symlink(&outside_file, &sym_target).expect("create target symlink");
            assert!(write_hidden_states_to_spool(
                &spool,
                "link.safetensors",
                HiddenStateSpoolFormat::Safetensors,
                &out_bf16
            )
            .is_err());
            assert_eq!(fs::read(&outside_file).expect("outside intact"), b"untouched");

            let outside_dir = dir.path().join("outside-dir");
            fs::create_dir(&outside_dir).expect("mkdir outside");
            let sym_spool = dir.path().join("spool-link");
            symlink(&outside_dir, &sym_spool).expect("create spool symlink");
            assert!(write_hidden_states_to_spool(
                &sym_spool,
                "hidden_states.safetensors",
                HiddenStateSpoolFormat::Safetensors,
                &out_bf16
            )
            .is_err());

            // Intermediate parent symlink before `create_dir_all` must also be refused!
            let nested_under_sym = sym_spool.join("nested").join("leaf");
            assert!(write_hidden_states_to_spool(
                &nested_under_sym,
                "hidden_states.safetensors",
                HiddenStateSpoolFormat::Safetensors,
                &out_bf16
            )
            .is_err());
            assert!(
                !outside_dir.join("nested").exists(),
                "must not create directories through an intermediate symlink"
            );
        }
    }

    #[test]
    fn ggml_2d_tensor_layout_and_callback_error_recording_and_fallback_guards() {
        // Dense F32 [4, 3, 1, 1] -> contiguous.
        let dense = validate_ggml_2d_tensor_layout(
            "l_out-50",
            GGML_TYPE_F32,
            [4, 3, 1, 1],
            [4, 16, 48, 48],
            48,
        )
        .expect("dense F32");
        assert!(dense.is_contiguous);
        assert_eq!(dense.hidden_dim, 4);
        assert_eq!(dense.n_tokens, 3);

        // Strided 2D view (e.g. `ggml_view_2d` on Qwen3-VL `embd`): nb[1] = 32 > row_bytes = 16.
        let strided = validate_ggml_2d_tensor_layout(
            "embd",
            GGML_TYPE_F32,
            [4, 3, 1, 1],
            [4, 32, 96, 96],
            96,
        )
        .expect("strided 2D view");
        assert!(!strided.is_contiguous);
        assert_eq!(strided.row_stride_bytes, 32);

        // Reject 3D/4D shapes (`ne[2] != 1` or `ne[3] != 1`).
        assert!(validate_ggml_2d_tensor_layout(
            "l_out-50",
            GGML_TYPE_F32,
            [4, 3, 2, 1],
            [4, 16, 48, 96],
            96
        )
        .is_err());
        // Reject non-contiguous innermost stride `nb[0] != elem_bytes`.
        assert!(validate_ggml_2d_tensor_layout(
            "l_out-50",
            GGML_TYPE_BF16,
            [4, 2, 1, 1],
            [4, 16, 32, 32],
            32
        )
        .is_err());
        // Reject truncated backing `nbytes`.
        assert!(validate_ggml_2d_tensor_layout(
            "l_out-50",
            GGML_TYPE_F32,
            [4, 3, 1, 1],
            [4, 32, 96, 96],
            64
        )
        .is_err());

        // `record_raw_ggml_bytes` must record `self.error` on byte length mismatch so `assemble()` surfaces it.
        let mut cap =
            HiddenStateCaptureState::new(&[HiddenStateTarget::LayerOut(50)]).expect("cap");
        assert!(cap
            .record_raw_ggml_bytes("l_out-50", GGML_TYPE_F32, 4, 2, &[0u8; 12])
            .is_err());
        assert!(!cap.should_observe("l_out-50"));
        let err = cap
            .assemble(
                HiddenStateDtype::F32,
                true,
                Vec::new(),
                HiddenStateStats::default(),
            )
            .unwrap_err();
        assert!(err.to_string().contains("byte length"), "{err}");

        // Guarded FinalNorm fallback: single-batch text allowed; multi-batch & multimodal refused.
        assert_eq!(
            check_final_norm_ith_fallback(&[HiddenStateTarget::FinalNorm], false, 8, 512, 64)
                .expect("single batch"),
            Some(512)
        );
        assert!(
            check_final_norm_ith_fallback(&[HiddenStateTarget::FinalNorm], false, 600, 512, 64)
                .is_err()
        );
        assert!(
            check_final_norm_ith_fallback(&[HiddenStateTarget::FinalNorm], true, 8, 512, 64)
                .is_err()
        );
        assert!(
            check_final_norm_ith_fallback(
                &[HiddenStateTarget::FinalNorm],
                false,
                usize::MAX,
                usize::MAX,
                64
            )
            .is_err()
        );
    }

    #[test]
    fn split_thinking_and_json_extraction_handle_qwen_rewriter_outputs() {
        // 1. Standard `<think>...</think>` followed by JSON with braces inside string values.
        let raw = "<think>Let me analyze {the scene} carefully.\n</think>\nSure:\n{\"draft\": true}\n{\"rewritten_prompt\": \"A {glowing} lantern with \\\"gold\\\" trim\", \"wh_ratio\": \"16:9\"}";
        let sp = split_thinking(raw);
        assert_eq!(sp.thought, "Let me analyze {the scene} carefully.");
        assert!(sp.answer.starts_with("Sure:"));
        assert_eq!(strip_thinking(raw), sp.answer);

        let spans = extract_balanced_json_objects(sp.answer);
        assert_eq!(spans.len(), 2);
        let last = extract_last_json_object(raw).expect("last json");
        assert_eq!(
            last["rewritten_prompt"],
            "A {glowing} lantern with \"gold\" trim"
        );
        assert_eq!(last["wh_ratio"], "16:9");

        // 2. Chat-template pre-opened `<think>` (no opening tag in decode, only `</think>`).
        let pre_opened = "step 1\nstep 2</think> {\"rewrited_prompt\": \"sunny meadow\"}";
        let sp2 = split_thinking(pre_opened);
        assert_eq!(sp2.thought, "step 1\nstep 2");
        assert_eq!(sp2.answer, "{\"rewrited_prompt\": \"sunny meadow\"}");
        let matched = extract_json_object_with_key(
            pre_opened,
            &["rewritten_prompt", "rewrited_prompt"],
        )
        .expect("matched key");
        assert_eq!(matched["rewrited_prompt"], "sunny meadow");

        // 3. Unclosed `<think>` (budget ran out mid-thought) -> empty answer, no JSON.
        let truncated = "<think>still thinking {\"rewritten_prompt\": \"never finished\"}";
        let sp3 = split_thinking(truncated);
        assert!(sp3.thought.starts_with("still thinking"));
        assert_eq!(sp3.answer, "");
        assert!(extract_last_json_object(truncated).is_none());

        // 4. Plain response without think tags.
        let plain = "  {\"ok\": 1}  ";
        assert_eq!(split_thinking(plain), SplitThinking { thought: "", answer: "{\"ok\": 1}" });
        assert_eq!(extract_last_json_object(plain).unwrap()["ok"], 1);

        // 5. Unmatched quote in prose before a JSON object must NOT swallow the JSON object.
        let inch_prose = "A 5\" lantern: {\"rewritten_prompt\": \"glowing\"}";
        assert_eq!(
            extract_balanced_json_objects(inch_prose),
            vec!["{\"rewritten_prompt\": \"glowing\"}"]
        );
        let parsed_inch = extract_last_json_object(inch_prose).expect("json after unmatched quote");
        assert_eq!(parsed_inch["rewritten_prompt"], "glowing");

        // 6. Gemma-4 `<|channel>thought...<channel|>` reasoning (closed, unclosed, and thought
        //    body mentioning `<think>` in prose).
        let gemma_closed = "<|channel>thought\nConsider <think> delimiters carefully.\n<channel|>Final answer.";
        assert_eq!(
            split_thinking(gemma_closed),
            SplitThinking {
                thought: "Consider <think> delimiters carefully.",
                answer: "Final answer.",
            }
        );
        let gemma_unclosed = "<|channel>thought\nstill reasoning without closing tag";
        assert_eq!(
            split_thinking(gemma_unclosed),
            SplitThinking {
                thought: "still reasoning without closing tag",
                answer: "",
            }
        );
    }

    #[test]
    fn build_sampler_plan_wires_presence_penalty_for_greedy_and_stochastic_chains() {
        // flux.3-klein upsampler: greedy + presence_penalty = 1.5.
        let klein = build_sampler_plan(0.0, 1.0, None, Some(1.5), 0, 151_936, 4096)
            .expect("klein greedy + penalty");
        assert_eq!(
            klein,
            vec![
                SamplerStep::Penalties {
                    n_vocab: 151_936,
                    penalty_last_n: 4096,
                    penalty_repeat: 1.0,
                    penalty_freq: 0.0,
                    penalty_present: 1.5,
                },
                SamplerStep::Greedy,
            ]
        );

        // qwen-image-2 PE-T2I: temp=1.0, top_p=0.95, top_k=20, presence_penalty=1.5.
        let pe = build_sampler_plan(1.0, 0.95, Some(20), Some(1.5), 42, 151_936, 16256)
            .expect("qwen-image-2 PE-T2I");
        assert_eq!(
            pe,
            vec![
                SamplerStep::Penalties {
                    n_vocab: 151_936,
                    penalty_last_n: 16256,
                    penalty_repeat: 1.0,
                    penalty_freq: 0.0,
                    penalty_present: 1.5,
                },
                SamplerStep::TopK(20),
                SamplerStep::TopP { p: 0.95, min_keep: 1 },
                SamplerStep::Temp(1.0),
                SamplerStep::Dist { seed: 42 },
            ]
        );

        // presence_penalty = Some(0.0) or None omits the penalties sampler.
        let zero_pen = build_sampler_plan(0.0, 1.0, None, Some(0.0), 0, 1000, 512).unwrap();
        assert_eq!(zero_pen, vec![SamplerStep::Greedy]);

        // Non-finite presence_penalty is refused.
        assert!(build_sampler_plan(0.0, 1.0, None, Some(f32::NAN), 0, 1000, 512).is_err());
        assert!(build_sampler_plan(0.0, 1.0, None, Some(f32::INFINITY), 0, 1000, 512).is_err());
    }

    #[test]
    fn build_sampler_plan_with_grammar_places_grammar_before_decoding_samplers() {
        let gbnf = "root ::= \"true\" | \"false\"\n";
        let greedy = build_sampler_plan_with_grammar(
            0.0,
            1.0,
            None,
            Some(1.0),
            0,
            1000,
            512,
            Some(gbnf),
        )
        .expect("greedy + grammar");
        assert_eq!(
            greedy,
            vec![
                SamplerStep::Penalties {
                    n_vocab: 1000,
                    penalty_last_n: 512,
                    penalty_repeat: 1.0,
                    penalty_freq: 0.0,
                    penalty_present: 1.0,
                },
                SamplerStep::Grammar {
                    grammar: gbnf.to_owned(),
                    root: "root".to_owned(),
                },
                SamplerStep::Greedy,
            ]
        );

        let stochastic = build_sampler_plan_with_grammar(
            0.7,
            0.9,
            Some(20),
            None,
            7,
            1000,
            512,
            Some(gbnf),
        )
        .expect("stochastic + grammar");
        assert_eq!(
            stochastic,
            vec![
                SamplerStep::Grammar {
                    grammar: gbnf.to_owned(),
                    root: "root".to_owned(),
                },
                SamplerStep::TopK(20),
                SamplerStep::TopP { p: 0.9, min_keep: 1 },
                SamplerStep::Temp(0.7),
                SamplerStep::Dist { seed: 7 },
            ]
        );

        // Empty or interior-NUL grammar is refused before hitting FFI.
        assert!(
            build_sampler_plan_with_grammar(0.0, 1.0, None, None, 0, 1000, 512, Some("   "))
                .is_err()
        );
        assert!(
            build_sampler_plan_with_grammar(0.0, 1.0, None, None, 0, 1000, 512, Some("root ::= \"a\0\""))
                .is_err()
        );
    }

    #[test]
    fn right_padded_batch_matches_flux3_klein_pad_multiple_80_and_pos_id_1() {
        let cfg = RightPadConfig::flux3_klein();
        assert_eq!(cfg.pad_multiple, 80);
        assert_eq!(cfg.max_length, 4096);
        assert_eq!(cfg.pad_position_id, 1);
        const PAD: i32 = 151_643;

        // 1. Short prompt (5 tokens) -> padded to 80, pos = [0,1,2,3,4, 1,1,...], mask = [1x5, 0x75].
        let b1 = build_right_padded_batch(&[10, 11, 12, 13, 14], PAD, cfg).expect("pad 5");
        assert_eq!(b1.real_len, 5);
        assert_eq!(b1.padded_len, 80);
        assert_eq!(b1.tokens.len(), 80);
        assert_eq!(&b1.tokens[..5], &[10, 11, 12, 13, 14]);
        assert!(b1.tokens[5..].iter().all(|&t| t == PAD));
        assert_eq!(&b1.position_ids[..5], &[0, 1, 2, 3, 4]);
        assert!(b1.position_ids[5..].iter().all(|&p| p == 1));
        assert!(b1.attention_mask[..5].iter().all(|&m| m == 1));
        assert!(b1.attention_mask[5..].iter().all(|&m| m == 0));

        // 2. Exact multiple of 80 -> zero pad tokens added.
        let exact: Vec<i32> = (0..80).collect();
        let b2 = build_right_padded_batch(&exact, PAD, cfg).expect("pad 80");
        assert_eq!(b2.real_len, 80);
        assert_eq!(b2.padded_len, 80);
        assert!(b2.attention_mask.iter().all(|&m| m == 1));
        assert_eq!(b2.position_ids, (0..80).collect::<Vec<i32>>());

        // 3. 81 tokens -> padded to 160.
        let over: Vec<i32> = (0..81).collect();
        let b3 = build_right_padded_batch(&over, PAD, cfg).expect("pad 81");
        assert_eq!(b3.real_len, 81);
        assert_eq!(b3.padded_len, 160);
        assert_eq!(b3.position_ids[80], 80);
        assert_eq!(b3.position_ids[81], 1);
        assert_eq!(b3.attention_mask[80], 1);
        assert_eq!(b3.attention_mask[81], 0);

        // 4. 4090 tokens -> ceil(4090/80)*80 = 4160, capped at 4096 (6 pad tokens at pos = 1).
        let near_cap: Vec<i32> = (0..4090).collect();
        let b4 = build_right_padded_batch(&near_cap, PAD, cfg).expect("pad 4090");
        assert_eq!(b4.real_len, 4090);
        assert_eq!(b4.padded_len, 4096);
        assert_eq!(b4.position_ids[4089], 4089);
        assert!(b4.position_ids[4090..4096].iter().all(|&p| p == 1));
        assert!(b4.attention_mask[4090..4096].iter().all(|&m| m == 0));

        // 5. Over max_length (5000 tokens) -> truncated to 4096.
        let huge: Vec<i32> = (0..5000).collect();
        let b5 = build_right_padded_batch(&huge, PAD, cfg).expect("truncate 5000");
        assert_eq!(b5.real_len, 4096);
        assert_eq!(b5.padded_len, 4096);
        assert!(b5.attention_mask.iter().all(|&m| m == 1));
    }

    #[test]
    fn right_pad_plan_decodes_only_real_len_with_no_pos_ids_and_zero_pads_captured_hidden_states() {
        let spec = HiddenStateSpec {
            targets: vec![
                HiddenStateTarget::LayerOut(9),
                HiddenStateTarget::LayerOut(18),
            ],
            dtype: HiddenStateDtype::F32,
            concat_layers: true,
            right_pad: Some(RightPadConfig::flux3_klein()),
            ..HiddenStateSpec::default()
        };
        let raw_tokens = vec![101, 102, 103, 104, 105];
        let plan = plan_text_hidden_state_batch(raw_tokens.clone(), &spec, 4096)
            .expect("plan flux3_klein right-pad batch");

        // Must decode strictly `real_len` unpadded tokens with `position_ids = None`
        // (`llama_batch_get_one`, safe for 4-plane M-RoPE Qwen3-VL).
        assert_eq!(plan.real_len, 5);
        assert_eq!(plan.padded_len, 80);
        assert_eq!(plan.decode_tokens, raw_tokens);
        assert_eq!(plan.position_ids, None);
        let mask = plan
            .attention_mask
            .clone()
            .expect("right-pad plan must emit attention_mask");
        assert_eq!(mask.len(), 80);
        assert!(mask[..5].iter().all(|&m| m == 1));
        assert!(mask[5..].iter().all(|&m| m == 0));

        // Capture `real_len = 5` decoded rows per target, then zero-pad to `padded_len = 80`.
        let mut cap = HiddenStateCaptureState::new(&spec.targets).unwrap();
        let l9_rows: Vec<f32> = (0..10).map(|i| 1.0 + i as f32).collect();
        let l18_rows: Vec<f32> = (0..10).map(|i| 100.0 + i as f32).collect();
        cap.record_f32_rows("l_out-9", 2, 5, &l9_rows).unwrap();
        cap.record_f32_rows("l_out-18", 2, 5, &l18_rows).unwrap();
        cap.zero_pad_right(plan.padded_len)
            .expect("zero-pad captured layers to 80");

        let out = cap
            .assemble_with_options(
                &spec,
                vec![TOKEN_TAG_TEXT; plan.padded_len],
                plan.attention_mask,
                None,
                HiddenStateStats::default(),
            )
            .expect("assemble right-padded output");
        assert_eq!(out.shape, [80, 4]);
        assert_eq!(out.attention_mask.as_deref(), Some(mask.as_slice()));
        assert_eq!(out.stats.prompt_tokens, 80);

        let decoded: Vec<f32> = out
            .bytes()
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        assert_eq!(decoded.len(), 80 * 4);
        // Real rows [0..5] preserve exact concatenated [l9, l18] values.
        for tok in 0..5 {
            assert_eq!(
                &decoded[tok * 4..(tok + 1) * 4],
                &[
                    l9_rows[tok * 2],
                    l9_rows[tok * 2 + 1],
                    l18_rows[tok * 2],
                    l18_rows[tok * 2 + 1],
                ]
            );
        }
        // Padded rows [5..80] are strictly zero-filled.
        assert!(decoded[5 * 4..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn hidden_state_spec_max_layer_early_exit_and_drop_idx_with_masks_round_trip() {
        // Early-exit validation: FLUX.2 Mistral3 stops at layer 30 (indices 0..=29).
        let mut spec = HiddenStateSpec {
            targets: vec![
                HiddenStateTarget::LayerOut(9),
                HiddenStateTarget::LayerOut(19),
                HiddenStateTarget::LayerOut(29),
            ],
            max_layer: Some(30),
            ..HiddenStateSpec::default()
        };
        assert_eq!(spec.required_layer_count(), Some(30));
        spec.validate().expect("valid max_layer=30");

        // Target l_out-30 with max_layer=30 must be rejected.
        spec.targets.push(HiddenStateTarget::LayerOut(30));
        assert!(spec.validate().is_err());

        // Single-batch early-exit arming fires only once ALL targets capture all tokens.
        let mut cap = HiddenStateCaptureState::new(&[
            HiddenStateTarget::LayerOut(9),
            HiddenStateTarget::LayerOut(29),
        ])
        .unwrap();
        cap.arm_early_exit(4);
        cap.record_f32_rows("l_out-9", 2, 4, &[1.0; 8]).unwrap();
        assert!(!cap.should_early_exit());
        cap.record_f32_rows("l_out-29", 2, 4, &[2.0; 8]).unwrap();
        assert!(cap.should_early_exit());
        cap.mark_early_exited();
        assert!(cap.early_exited());
        assert!(
            !cap.should_observe("l_out-9") && !cap.should_observe("l_out-29"),
            "should_observe must return false once early_exited is set"
        );

        // Qwen-Image-2 `_drop_idx` slicing + `image_pad_mask` + `attention_mask` + safetensors.
        let mut cap_qi2 =
            HiddenStateCaptureState::new(&[HiddenStateTarget::LayerOut(35)]).unwrap();
        // 5 tokens x dim 2: rows [0,1] are system prefix (dropped), [2,3,4] kept.
        cap_qi2
            .record_f32_rows(
                "l_out-35",
                2,
                5,
                &[0.0, 0.1, 1.0, 1.1, 2.0, 2.1, 3.0, 3.1, 4.0, 4.1],
            )
            .unwrap();
        let qi2_spec = HiddenStateSpec {
            targets: vec![HiddenStateTarget::LayerOut(35)],
            dtype: HiddenStateDtype::F32,
            drop_idx: 2,
            return_image_pad_mask: true,
            ..HiddenStateSpec::default()
        };
        let out = cap_qi2
            .assemble_with_options(
                &qi2_spec,
                vec![TOKEN_TAG_TEXT, TOKEN_TAG_TEXT, TOKEN_TAG_VISION, TOKEN_TAG_VISION, TOKEN_TAG_TEXT],
                Some(vec![1, 1, 1, 1, 0]),
                Some(vec![false, false, true, true, false]),
                HiddenStateStats::default(),
            )
            .expect("assemble qi2");
        assert_eq!(out.shape, [3, 2]);
        assert_eq!(out.token_tags, vec![TOKEN_TAG_VISION, TOKEN_TAG_VISION, TOKEN_TAG_TEXT]);
        assert_eq!(out.attention_mask, Some(vec![1, 1, 0]));
        assert_eq!(out.image_pad_mask, Some(vec![true, true, false]));
        assert_eq!(out.stats.prompt_tokens, 3);
        assert_eq!(out.stats.vision_tokens, 2);
        assert_eq!(out.stats.text_tokens, 1);

        let decoded: Vec<f32> = out
            .bytes()
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        assert_eq!(decoded, vec![2.0, 2.1, 3.0, 3.1, 4.0, 4.1]);

        // Safetensors includes `attention_mask` and `image_pad_mask` when present.
        let st = encode_hidden_states_safetensors(&out).expect("encode safetensors");
        let hdr_len = u64::from_le_bytes(st[..8].try_into().unwrap()) as usize;
        let hdr: serde_json::Value = serde_json::from_slice(&st[8..8 + hdr_len]).unwrap();
        assert_eq!(hdr["attention_mask"]["shape"], serde_json::json!([3]));
        assert_eq!(hdr["image_pad_mask"]["shape"], serde_json::json!([3]));
        let data = &st[8 + hdr_len..];
        let am_start = hdr["attention_mask"]["data_offsets"][0].as_u64().unwrap() as usize;
        let am_end = hdr["attention_mask"]["data_offsets"][1].as_u64().unwrap() as usize;
        assert_eq!(&data[am_start..am_end], &[1u8, 1, 0]);
        let im_start = hdr["image_pad_mask"]["data_offsets"][0].as_u64().unwrap() as usize;
        let im_end = hdr["image_pad_mask"]["data_offsets"][1].as_u64().unwrap() as usize;
        assert_eq!(&data[im_start..im_end], &[1u8, 1, 0]);

        // drop_idx >= seq_len must be refused.
        assert!(slice_hidden_state_prefix(out.clone(), 3).is_err());
        assert!(slice_hidden_state_prefix(out, 10).is_err());
    }

    #[test]
    fn gemma4_49_layer_targets_normalization_and_diffusers_interleaved_packing() {
        // 48 transformer layers -> 49 targets: `embd` + `l_out-0..47`, total packed dim 188160.
        let targets48 = gemma4_all_layer_targets(GEMMA4_12B_NUM_LAYERS);
        assert_eq!(targets48.len(), 49);
        assert_eq!(targets48[0], HiddenStateTarget::InputEmbeddings);
        assert_eq!(targets48[0].tensor_name(), "embd");
        assert_eq!(targets48[1], HiddenStateTarget::LayerOut(0));
        assert_eq!(targets48[48], HiddenStateTarget::LayerOut(47));
        assert_eq!(targets48[48].tensor_name(), "l_out-47");
        assert_eq!(GEMMA4_12B_PACKED_DIM, 188_160);

        // Verify exact per-layer mean/max-min normalization over valid non-pad tokens only,
        // and exact Diffusers `(t, d, l) -> (t * D + d) * L + l` interleaved packing.
        // seq_len = 3 (token 0 = pad with extreme outliers, tokens 1..=2 = valid), D = 2, L = 2.
        let valid_mask = [false, true, true];
        let layer0 = [
            999.0, -999.0, // pad token 0 (must be ignored in stats and zeroed in output)
            1.0, 3.0, // token 1
            5.0, 7.0, // token 2 -> valid vals [1,3,5,7]: mean = 4.0, min = 1.0, max = 7.0, range = 6.0
        ];
        let layer1 = [
            -500.0, 500.0, // pad token 0
            10.0, 20.0, // token 1
            30.0, 40.0, // token 2 -> valid vals [10,20,30,40]: mean = 25.0, min = 10.0, max = 40.0, range = 30.0
        ];
        let scale = 8.0f32;
        let eps = 1e-6f32;

        let packed = normalize_and_pack_gemma_hidden_states(
            &[&layer0, &layer1],
            3,
            2,
            &valid_mask,
            scale,
            eps,
        )
        .expect("normalize and pack");
        assert_eq!(packed.len(), 3 * 2 * 2);

        // Token 0 (pad) must be strictly zero.
        assert_eq!(&packed[0..4], &[0.0, 0.0, 0.0, 0.0]);

        // Token 1: interleaved [(d=0,l=0), (d=0,l=1), (d=1,l=0), (d=1,l=1)].
        let mean0 = (16.0 / (4.0 + f64::from(eps))) as f32;
        let denom0 = 6.0 + eps;
        let mean1 = (100.0 / (4.0 + f64::from(eps))) as f32;
        let denom1 = 30.0 + eps;
        let expected_tok1 = [
            ((1.0 - mean0) / denom0) * scale,
            ((10.0 - mean1) / denom1) * scale,
            ((3.0 - mean0) / denom0) * scale,
            ((20.0 - mean1) / denom1) * scale,
        ];
        for (a, b) in packed[4..8].iter().zip(expected_tok1.iter()) {
            assert!((a - b).abs() < 1e-5, "tok1 mismatch: {a} vs {b}");
        }

        // Token 2: [(d=0,l=0), (d=0,l=1), (d=1,l=0), (d=1,l=1)].
        let expected_tok2 = [
            ((5.0 - mean0) / denom0) * scale,
            ((30.0 - mean1) / denom1) * scale,
            ((7.0 - mean0) / denom0) * scale,
            ((40.0 - mean1) / denom1) * scale,
        ];
        for (a, b) in packed[8..12].iter().zip(expected_tok2.iter()) {
            assert!((a - b).abs() < 1e-5, "tok2 mismatch: {a} vs {b}");
        }

        // Raw interleaved packing (without normalization).
        let raw_packed = pack_gemma_hidden_states_raw(&[&layer0, &layer1], 3, 2).unwrap();
        // Token 1: [layer0[1,0]=1, layer1[1,0]=10, layer0[1,1]=3, layer1[1,1]=20]
        assert_eq!(&raw_packed[4..8], &[1.0, 10.0, 3.0, 20.0]);

        // End-to-end via HiddenStateCaptureState::assemble_with_options.
        let mut cap = HiddenStateCaptureState::new(&[
            HiddenStateTarget::InputEmbeddings,
            HiddenStateTarget::LayerOut(0),
        ])
        .unwrap();
        cap.record_f32_rows("embd", 2, 3, &layer0).unwrap();
        cap.record_f32_rows("l_out-0", 2, 3, &layer1).unwrap();
        let spec = HiddenStateSpec {
            targets: vec![
                HiddenStateTarget::InputEmbeddings,
                HiddenStateTarget::LayerOut(0),
            ],
            dtype: HiddenStateDtype::F32,
            packing: HiddenStatePacking::GemmaLtx2Normalized {
                scale_factor: scale,
                eps,
            },
            ..HiddenStateSpec::default()
        };
        let out = cap
            .assemble_with_options(
                &spec,
                vec![TOKEN_TAG_TEXT; 3],
                Some(vec![0, 1, 1]),
                None,
                HiddenStateStats::default(),
            )
            .expect("assemble gemma");
        assert_eq!(out.shape, [3, 4]);
        let got: Vec<f32> = out
            .bytes()
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        assert_eq!(got, packed);

        // Refuse eps <= 0.0 (both direct helper and HiddenStateSpec::validate) to prevent 0/0 NaN.
        assert!(normalize_and_pack_gemma_hidden_states(
            &[&layer0],
            3,
            2,
            &valid_mask,
            8.0,
            0.0,
        )
        .is_err());
        assert!(normalize_and_pack_gemma_hidden_states(
            &[&layer0],
            3,
            2,
            &valid_mask,
            8.0,
            -1e-6,
        )
        .is_err());
        let bad_eps_spec = HiddenStateSpec {
            targets: vec![HiddenStateTarget::InputEmbeddings],
            packing: HiddenStatePacking::GemmaLtx2Normalized {
                scale_factor: 8.0,
                eps: 0.0,
            },
            ..HiddenStateSpec::default()
        };
        assert!(bad_eps_spec.validate().is_err());

        // Constant layer with positive eps produces finite outputs (never NaN/Inf).
        let const_layer = [5.0f32; 6];
        let const_packed = normalize_and_pack_gemma_hidden_states(
            &[&const_layer],
            3,
            2,
            &valid_mask,
            8.0,
            1e-6,
        )
        .expect("constant layer with positive eps");
        assert!(const_packed.iter().all(|v| v.is_finite()));
        assert_eq!(&const_packed[0..2], &[0.0, 0.0], "pad row must stay zero");
    }

    #[test]
    fn input_embeddings_capture_handles_unscaled_gemma_scaled_multibatch_and_early_exit() {
        let decode_f32 = |out: &HiddenStateOutput| -> Vec<f32> {
            out.bytes()
                .unwrap()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect()
        };

        // (a) Unscaled model emitting `"inp_embd"` only across 2 microbatches.
        let mut unscaled = HiddenStateCaptureState::new(&[
            HiddenStateTarget::InputEmbeddings,
            HiddenStateTarget::LayerOut(0),
        ])
        .unwrap();
        assert!(unscaled.should_observe("inp_embd"));
        assert!(unscaled.should_observe("inp_scaled"));
        assert!(unscaled.should_observe("embd"));
        unscaled
            .record_f32_rows("inp_embd", 2, 2, &[1.0, 2.0, 3.0, 4.0])
            .unwrap();
        unscaled
            .record_f32_rows("l_out-0", 2, 2, &[10.0, 20.0, 30.0, 40.0])
            .unwrap();
        // Microbatch 2: still observes `"inp_embd"` because `"inp_scaled"` was never seen.
        assert!(unscaled.should_observe("inp_embd"));
        unscaled
            .record_f32_rows("inp_embd", 2, 1, &[5.0, 6.0])
            .unwrap();
        unscaled
            .record_f32_rows("l_out-0", 2, 1, &[50.0, 60.0])
            .unwrap();
        let unscaled_out = unscaled
            .assemble_with_options(
                &HiddenStateSpec {
                    targets: vec![
                        HiddenStateTarget::InputEmbeddings,
                        HiddenStateTarget::LayerOut(0),
                    ],
                    dtype: HiddenStateDtype::F32,
                    packing: HiddenStatePacking::GemmaInterleaved,
                    ..HiddenStateSpec::default()
                },
                vec![TOKEN_TAG_TEXT; 3],
                None,
                None,
                HiddenStateStats::default(),
            )
            .expect("assemble unscaled");
        assert_eq!(unscaled_out.shape, [3, 4]);
        assert_eq!(unscaled_out.captured_layers, vec!["embd", "l_out-0"]);
        assert_eq!(
            decode_f32(&unscaled_out),
            vec![
                1.0, 10.0, 2.0, 20.0, // tok 0
                3.0, 30.0, 4.0, 40.0, // tok 1
                5.0, 50.0, 6.0, 60.0, // tok 2
            ]
        );

        // (b1) Gemma scaled model emitting `"inp_embd"` then `"inp_scaled"` in a single microbatch
        //      with InputEmbeddings as the SOLE target + early-exit armed!
        let mut sole =
            HiddenStateCaptureState::new(&[HiddenStateTarget::InputEmbeddings]).unwrap();
        sole.arm_early_exit(2);
        sole.record_f32_rows("inp_embd", 2, 2, &[1.0, 2.0, 3.0, 4.0])
            .unwrap();
        assert!(
            !sole.should_early_exit(),
            "must NOT early-exit right after inp_embd before inp_scaled has a chance to run"
        );
        sole.record_f32_rows("inp_scaled", 2, 2, &[10.0, 20.0, 30.0, 40.0])
            .unwrap();
        assert!(
            sole.should_early_exit(),
            "must allow early-exit once inp_scaled replaces inp_embd"
        );
        assert!(
            !sole.should_observe("inp_embd"),
            "must ignore inp_embd once inp_scaled has been observed"
        );
        let sole_out = sole
            .assemble(
                HiddenStateDtype::F32,
                true,
                vec![TOKEN_TAG_TEXT; 2],
                HiddenStateStats::default(),
            )
            .expect("assemble sole scaled");
        assert_eq!(sole_out.shape, [2, 2]);
        assert_eq!(sole_out.captured_layers, vec!["embd"]);
        assert_eq!(decode_f32(&sole_out), vec![10.0, 20.0, 30.0, 40.0]);

        // (b2) Gemma scaled model across MULTIPLE microbatches: microbatch 1 replaces unscaled
        //      `"inp_embd"` with `"inp_scaled"`, microbatch 2 skips `"inp_embd"` and appends
        //      `"inp_scaled"` cleanly.
        let mut gemma_mb = HiddenStateCaptureState::new(&[
            HiddenStateTarget::InputEmbeddings,
            HiddenStateTarget::LayerOut(0),
        ])
        .unwrap();
        // Microbatch 1 (2 tokens):
        gemma_mb
            .record_f32_rows("inp_embd", 2, 2, &[1.0, 1.0, 2.0, 2.0])
            .unwrap();
        gemma_mb
            .record_f32_rows("inp_scaled", 2, 2, &[100.0, 101.0, 200.0, 201.0])
            .unwrap();
        gemma_mb
            .record_f32_rows("l_out-0", 2, 2, &[10.0, 11.0, 20.0, 21.0])
            .unwrap();
        // Microbatch 2 (1 token): `"inp_embd"` must NOT be observed or recorded.
        assert!(!gemma_mb.should_observe("inp_embd"));
        assert!(gemma_mb.should_observe("inp_scaled"));
        gemma_mb
            .record_f32_rows("inp_embd", 2, 1, &[999.0, 999.0])
            .unwrap();
        gemma_mb
            .record_f32_rows("inp_scaled", 2, 1, &[300.0, 301.0])
            .unwrap();
        gemma_mb
            .record_f32_rows("l_out-0", 2, 1, &[30.0, 31.0])
            .unwrap();
        let mb_out = gemma_mb
            .assemble_with_options(
                &HiddenStateSpec {
                    targets: vec![
                        HiddenStateTarget::InputEmbeddings,
                        HiddenStateTarget::LayerOut(0),
                    ],
                    dtype: HiddenStateDtype::F32,
                    packing: HiddenStatePacking::GemmaInterleaved,
                    ..HiddenStateSpec::default()
                },
                vec![TOKEN_TAG_TEXT; 3],
                None,
                None,
                HiddenStateStats::default(),
            )
            .expect("assemble gemma multi-microbatch");
        assert_eq!(mb_out.shape, [3, 4]);
        assert_eq!(mb_out.captured_layers, vec!["embd", "l_out-0"]);
        assert_eq!(
            decode_f32(&mb_out),
            vec![
                100.0, 10.0, 101.0, 11.0, // tok 0
                200.0, 20.0, 201.0, 21.0, // tok 1
                300.0, 30.0, 301.0, 31.0, // tok 2
            ]
        );
    }

    #[test]
    fn resolve_effective_drop_idx_computes_dynamic_qwen_image_2_prefix_and_preserves_overrides() {
        let mut captured_prefix: Option<String> = None;
        let dyn_drop = resolve_effective_drop_idx(0, Some(Qwen3VlPromptMode::QwenImage2), |p| {
            captured_prefix = Some(p.to_owned());
            Ok(11)
        })
        .expect("dynamic drop_idx");
        assert_eq!(dyn_drop, 11);
        assert_eq!(captured_prefix.as_deref(), Some(QWEN_IMAGE_2_SYS_PREFIX));

        // Explicit non-zero drop_idx override is preserved without calling tokenizer.
        let explicit = resolve_effective_drop_idx(7, Some(Qwen3VlPromptMode::QwenImage2), |_| {
            panic!("tokenizer must not be invoked when explicit drop_idx > 0")
        })
        .expect("explicit drop_idx");
        assert_eq!(explicit, 7);

        // Non-QwenImage2 modes keep drop_idx = 0.
        let other = resolve_effective_drop_idx(0, Some(Qwen3VlPromptMode::Ref2Va), |_| {
            panic!("tokenizer must not be invoked for non-QwenImage2 mode")
        })
        .expect("ref2va drop_idx");
        assert_eq!(other, 0);
        let none_mode = resolve_effective_drop_idx(0, None, |_| {
            panic!("tokenizer must not be invoked when mode is None")
        })
        .expect("none drop_idx");
        assert_eq!(none_mode, 0);

        // Verify slicing with dynamic drop_idx slices both hidden_states and image_pad_mask.
        let mut cap = HiddenStateCaptureState::new(&[HiddenStateTarget::FinalNorm]).unwrap();
        cap.record_f32_rows(
            "result_norm",
            2,
            5,
            &[
                0.0, 0.0, // sys tok 0 (dropped)
                1.0, 1.0, // sys tok 1 (dropped)
                2.0, 3.0, // user tok 0
                4.0, 5.0, // image_pad tok
                6.0, 7.0, // user tok 1
            ],
        )
        .unwrap();
        let drop_len =
            resolve_effective_drop_idx(0, Some(Qwen3VlPromptMode::QwenImage2), |_| Ok(2)).unwrap();
        let spec = HiddenStateSpec {
            targets: vec![HiddenStateTarget::FinalNorm],
            dtype: HiddenStateDtype::F32,
            drop_idx: drop_len,
            return_image_pad_mask: true,
            ..HiddenStateSpec::default()
        };
        let out = cap
            .assemble_with_options(
                &spec,
                vec![
                    TOKEN_TAG_TEXT,
                    TOKEN_TAG_TEXT,
                    TOKEN_TAG_TEXT,
                    TOKEN_TAG_VISION,
                    TOKEN_TAG_TEXT,
                ],
                None,
                Some(vec![false, false, false, true, false]),
                HiddenStateStats::default(),
            )
            .expect("assemble with dynamic drop_idx");
        assert_eq!(out.shape, [3, 2]);
        assert_eq!(out.image_pad_mask, Some(vec![false, true, false]));
        assert_eq!(
            out.token_tags,
            vec![TOKEN_TAG_TEXT, TOKEN_TAG_VISION, TOKEN_TAG_TEXT]
        );
    }

    #[test]
    fn engine_config_default_gpu_offload_matches_gpu_features() {
        let cfg = EngineConfig::default();
        if cfg!(any(feature = "cuda", feature = "metal")) {
            assert_eq!(cfg.n_gpu_layers, -1);
        } else {
            assert_eq!(cfg.n_gpu_layers, 0);
        }
    }

    fn synthetic_layer_plan(
        arch: &str,
        n_layers: usize,
        bytes_per_layer: u64,
        non_layer_bytes: u64,
        head_count_kv: u32,
        head_dim: u32,
    ) -> crate::loader::GgufMetadataPlan {
        use crate::loader::{F32ElementTransform, GgufValue, MappedTensor, TensorReadMode};

        let mut tensors = Vec::with_capacity(n_layers + 1);
        let mut tensor_index = BTreeMap::new();
        tensor_index.insert("token_embd.weight".to_owned(), 0);
        tensors.push(MappedTensor {
            llama_name: "token_embd.weight".to_owned(),
            source_key: None,
            ggml_type_id: GGML_TYPE_BF16,
            ggml_type_name: "bf16".to_owned(),
            ne: vec![1024, 1024],
            nbytes: non_layer_bytes,
            sources: Vec::new(),
            permute_heads: None,
            read_mode: TensorReadMode::Direct,
            f32_transform: F32ElementTransform::None,
            qwen35_v_reorder: None,
        });
        for i in 0..n_layers {
            let name = format!("blk.{i}.ffn_up.weight");
            tensor_index.insert(name.clone(), tensors.len());
            tensors.push(MappedTensor {
                llama_name: name,
                source_key: None,
                ggml_type_id: GGML_TYPE_BF16,
                ggml_type_name: "bf16".to_owned(),
                ne: vec![1024, 1024],
                nbytes: bytes_per_layer,
                sources: Vec::new(),
                permute_heads: None,
                read_mode: TensorReadMode::Direct,
                f32_transform: F32ElementTransform::None,
                qwen35_v_reorder: None,
            });
        }
        crate::loader::GgufMetadataPlan {
            version: 3,
            kv: vec![
                ("general.architecture".into(), GgufValue::String(arch.into())),
                (format!("{arch}.block_count"), GgufValue::Uint32(n_layers as u32)),
                (
                    format!("{arch}.attention.head_count_kv"),
                    GgufValue::Uint32(head_count_kv),
                ),
                (format!("{arch}.attention.key_length"), GgufValue::Uint32(head_dim)),
                (
                    format!("{arch}.attention.value_length"),
                    GgufValue::Uint32(head_dim),
                ),
            ],
            tensors,
            tensor_index,
            unbakeable_lora_targets: Vec::new(),
        }
    }

    #[test]
    fn plan_n_gpu_layers_keeps_full_offload_when_model_fits_and_offloads_partial_on_24gb() {
        let gib = 1024u64 * 1024 * 1024;
        let mib = 1024u64 * 1024;
        let mut cfg = EngineConfig::default();
        cfg.n_gpu_layers = -1;
        cfg.n_ctx = 4096;

        // 27 GiB Qwen3-VL-32B (64 layers * 400 MiB + 1.5 GiB embed/output) + ~1 GiB mmproj.
        let plan_32b = synthetic_layer_plan("qwen3vl", 64, 400 * mib, 1536 * mib, 8, 128);
        let mmproj_32b = 1024 * mib;

        // 1. Explicit non-negative caller pin is always honored verbatim.
        let mut pinned = cfg.clone();
        pinned.n_gpu_layers = 12;
        assert_eq!(plan_n_gpu_layers(&plan_32b, &pinned, Some(23 * gib), mmproj_32b), 12);
        pinned.n_gpu_layers = 0;
        assert_eq!(plan_n_gpu_layers(&plan_32b, &pinned, Some(80 * gib), mmproj_32b), 0);

        // 2. Unknown VRAM (`None`) preserves `-1` full offload.
        assert_eq!(plan_n_gpu_layers(&plan_32b, &cfg, None, mmproj_32b), -1);

        // 3. 80 GB H100 (`76 GiB` capacity): full 27 GB model fits -> `-1` (zero perf regression).
        assert_eq!(plan_n_gpu_layers(&plan_32b, &cfg, Some(76 * gib), mmproj_32b), -1);

        // 4. 24 GB RTX 4090 (`23 GiB` capacity): 27 GB model overflows -> partial GPU layer budget!
        let fit_24gb = plan_n_gpu_layers(&plan_32b, &cfg, Some(23 * gib), mmproj_32b);
        assert!(
            fit_24gb > 30 && fit_24gb < 64,
            "27 GB 64-layer model on 23 GiB GPU must partially offload ~40-52 layers, got {fit_24gb}"
        );

        // 5. Compact 9.9 GB Qwen3.5-9B (`moss-image`) fits cleanly on 24 GB -> `-1` (all GPU!).
        let plan_9b = synthetic_layer_plan("qwen35", 32, 280 * mib, 900 * mib, 4, 256);
        assert_eq!(plan_n_gpu_layers(&plan_9b, &cfg, Some(23 * gib), 512 * mib), -1);

        // 6. Retry step-down schedule reaches CPU fallback cleanly without looping.
        assert_eq!(next_fallback_n_gpu_layers(-1, 64), Some(48));
        assert_eq!(next_fallback_n_gpu_layers(48, 64), Some(24));
        assert_eq!(next_fallback_n_gpu_layers(24, 64), Some(12));
        assert_eq!(next_fallback_n_gpu_layers(6, 64), Some(3));
        assert_eq!(next_fallback_n_gpu_layers(3, 64), Some(0));
        assert_eq!(next_fallback_n_gpu_layers(0, 64), None);
    }

    #[test]
    fn compute_grown_n_ctx_grows_on_demand_without_bloating_small_runs() {
        // Small run (<= 4096 tokens): stays at 4096 (zero KV cache bloat on 24 GB!).
        assert_eq!(compute_grown_n_ctx(4096, 1024, Some(262144), AUTO_MAX_N_CTX), None);
        assert_eq!(compute_grown_n_ctx(4096, 4096, Some(262144), AUTO_MAX_N_CTX), None);

        // MiniMax-H3-Image-PE T2I (15.8 KiB task prompt ~3800 + 4096 output = 7896 -> 8192).
        assert_eq!(
            compute_grown_n_ctx(4096, 7096, Some(262144), AUTO_MAX_N_CTX),
            Some(8192)
        );
        // 4-ref expansion: ~1000 + ~4000 + 4096 = 9096 -> 10240.
        assert_eq!(
            compute_grown_n_ctx(4096, 9096, Some(262144), AUTO_MAX_N_CTX),
            Some(10240)
        );
        // MiniMax-H3-Image-PE Edit (38.4 KiB edit task prompt ~9500 + 4x1MP ~5200 + 4096 = 18796 -> 20480).
        assert_eq!(
            compute_grown_n_ctx(4096, 18796, Some(262144), AUTO_MAX_N_CTX),
            Some(20480)
        );
        // Clamped to hard cap (`AUTO_MAX_N_CTX` = 32768) when needed > cap, or model train_n_ctx when smaller.
        assert_eq!(
            compute_grown_n_ctx(4096, 40000, Some(262144), AUTO_MAX_N_CTX),
            Some(AUTO_MAX_N_CTX)
        );
        assert_eq!(
            compute_grown_n_ctx(4096, 40000, Some(8192), AUTO_MAX_N_CTX),
            Some(8192)
        );
        assert_eq!(
            compute_grown_n_ctx(AUTO_MAX_N_CTX, 40000, Some(262144), AUTO_MAX_N_CTX),
            None
        );
    }

    #[test]
    fn dynamic_max_n_ctx_unlocks_long_context_on_large_vram_and_respects_tight_vram_and_model_cap()
    {
        let gib = 1024u64 * 1024 * 1024;
        let mib = 1024u64 * 1024;
        let kv_4k = 256 * mib;

        // Tight 24 GB GPU (~2.5 GiB free + 256 MiB current KV - 1.5 GiB scratch = 1.25 GiB -> 20480):
        // honors live VRAM rather than inflating to the 32K floor (LE-2).
        assert_eq!(
            dynamic_max_n_ctx(Some(262_144), None, kv_4k, Some(2560 * mib), 4096),
            20_480
        );

        // 80 GB H100 (~56 GiB free): unlocks full model metadata context_length up to MAX_EXPLICIT_N_CTX.
        assert_eq!(
            dynamic_max_n_ctx(Some(262_144), None, kv_4k, Some(56 * gib), 4096),
            262_144
        );
        assert_eq!(
            dynamic_max_n_ctx(Some(65_536), Some(131_072), kv_4k, Some(120 * gib), 4096),
            65_536
        );

        // Intermediate free VRAM (~6 GiB free + 256 MiB current KV - 1.5 GiB scratch = 4.75 GiB -> 19 * 4096 = 77824).
        assert_eq!(
            dynamic_max_n_ctx(Some(262_144), None, kv_4k, Some(6 * gib), 4096),
            77_824
        );

        // Without VRAM telemetry (CPU-only): keeps AUTO_MAX_N_CTX for auto, honors explicit up to model cap.
        assert_eq!(
            dynamic_max_n_ctx(Some(262_144), None, kv_4k, None, 4096),
            AUTO_MAX_N_CTX
        );
        assert_eq!(
            dynamic_max_n_ctx(Some(262_144), Some(131_072), kv_4k, None, 4096),
            131_072
        );
    }

    #[test]
    fn pro46_rechecks_cached_gguf_cpu_bytes_after_each_step_down() {
        let gib = 1u64 << 30;
        let plan = synthetic_layer_plan("qwen3vl", 64, gib / 2, gib, 8, 128);
        let budget = GpuLayerBudget::from_plan(&plan, &EngineConfig::default(), Some(6 * gib));
        assert_eq!(budget.cpu_offload_bytes(&plan, 10, 0), 28 * gib);
        assert_eq!(budget.cpu_offload_bytes(&plan, 0, 0), 33 * gib);
        let cpu = budget.cpu_offload_bytes(&plan, budget.planned_ngl, 0);
        assert!(executor_api::admit_llm_offload(cpu, 0, (32 * gib) as i64).is_err());
    }

    #[test]
    fn gpu_layer_budget_accounts_for_mmproj_and_steps_down_to_cpu_on_tight_vram() {
        let gib = 1024u64 * 1024 * 1024;
        let mib = 1024u64 * 1024;
        let plan_32b = synthetic_layer_plan("qwen3vl", 64, 400 * mib, 1536 * mib, 8, 128);

        // Create a real dummy mmproj file so `estimate_mmproj_vram_bytes` reads its on-disk size.
        let dir = tempfile::tempdir().expect("tempdir");
        let mmproj_path = dir.path().join("qwen3vl_mmproj.gguf");
        let mmproj_file = fs::File::create(&mmproj_path).expect("create mmproj");
        mmproj_file.set_len(1200 * mib).expect("set len");

        let cfg_no_mmproj = EngineConfig {
            n_gpu_layers: -1,
            n_ctx: 4096,
            ..Default::default()
        };

        let mut cfg_with_mmproj = cfg_no_mmproj.clone();
        cfg_with_mmproj.mmproj_path = Some(mmproj_path);

        let b_no = GpuLayerBudget::from_plan(&plan_32b, &cfg_no_mmproj, Some(23 * gib));
        let b_mm = GpuLayerBudget::from_plan(&plan_32b, &cfg_with_mmproj, Some(23 * gib));
        assert_eq!(b_no.mmproj_vram_bytes, 0);
        assert!(b_mm.mmproj_vram_bytes > 1200 * mib);
        assert!(
            b_mm.planned_ngl < b_no.planned_ngl,
            "mmproj reservation must reduce offloaded GPU layers on tight 24 GB VRAM ({} vs {})",
            b_mm.planned_ngl,
            b_no.planned_ngl
        );
        assert!(b_mm.allow_retry);

        // Walk the full retry loop: guaranteed to reach CPU fallback (`0`) by the final attempt!
        let mut ngl = b_mm.planned_ngl;
        let mut saw_zero = false;
        for attempt in 0..MAX_GPU_LOAD_ATTEMPTS {
            match b_mm.resolve_retry_ngl(attempt, ngl, &plan_32b, &cfg_with_mmproj, Some(23 * gib))
            {
                Some(next) => {
                    assert!(next < ngl, "retry must strictly decrease n_gpu_layers");
                    ngl = next;
                    if ngl == 0 {
                        saw_zero = true;
                    }
                }
                None => break,
            }
        }
        assert!(saw_zero, "retry schedule must reach CPU fallback (0) before exhausting attempts");
    }

    #[test]
    fn initial_available_vram_uses_live_free_not_capacity_when_sibling_occupies_gpu() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicU64, Ordering};

        use crate::allocator::{AllocError, AllocatorBridge, DeviceBackend};

        struct MockRoomBackend {
            free_bytes: AtomicU64,
            idle_reclaimable_bytes: AtomicU64,
            cap_bytes: u64,
            reclaim_calls: AtomicU64,
        }

        impl DeviceBackend for MockRoomBackend {
            fn alloc_raw(&self, _device: i32, _size: usize) -> Result<(usize, u64), AllocError> {
                Ok((0x1000, 1))
            }
            fn free_raw(&self, _device: i32, _addr: usize, _token: u64, _size: usize) {}
            fn reclaim_idle(&self, _device: i32) -> u64 {
                self.reclaim_calls.fetch_add(1, Ordering::AcqRel);
                let reclaimed = self.idle_reclaimable_bytes.swap(0, Ordering::AcqRel);
                self.free_bytes.fetch_add(reclaimed, Ordering::AcqRel);
                reclaimed
            }
            fn device_vram_room(&self, _device: i32) -> Option<(u64, u64)> {
                Some((self.free_bytes.load(Ordering::Acquire), self.cap_bytes))
            }
        }

        let gib = 1024u64 * 1024 * 1024;
        let mib = 1024u64 * 1024;

        // 24 GiB GPU with 15 GiB occupied by a sibling DiT (8 GiB free + 1 GiB idle reclaimable
        // = 9 GiB live free after reclaim_idle, vs 24 GiB total capacity).
        let backend = Arc::new(MockRoomBackend {
            free_bytes: AtomicU64::new(8 * gib),
            idle_reclaimable_bytes: AtomicU64::new(gib),
            cap_bytes: 24 * gib,
            reclaim_calls: AtomicU64::new(0),
        });
        let bridge = AllocatorBridge::new(Arc::clone(&backend) as Arc<dyn DeviceBackend>, None);

        let avail = initial_available_vram_bytes(Some(&bridge), 0);
        assert_eq!(
            backend.reclaim_calls.load(Ordering::Acquire),
            1,
            "initial_available_vram_bytes must reclaim idle pages before querying room"
        );
        assert_eq!(
            avail,
            Some(9 * gib),
            "must report live free.min(cap) (9 GiB), NOT raw GPU capacity (24 GiB)"
        );

        // ~9.5 GiB Qwen3.5-9B TE (32 layers x 280 MiB + 768 MiB non-layer weights):
        // fits comfortably on an empty 24 GiB GPU (`planned_ngl = -1`), but MUST step down to
        // partial offload when only 9 GiB is free alongside a resident DiT!
        let plan_9b = synthetic_layer_plan("qwen35", 32, 280 * mib, 768 * mib, 8, 128);
        let cfg = EngineConfig {
            n_gpu_layers: -1,
            n_ctx: 4096,
            ..Default::default()
        };

        let budget_tight = GpuLayerBudget::from_plan(&plan_9b, &cfg, avail);
        assert!(
            budget_tight.planned_ngl > 0 && budget_tight.planned_ngl < 32,
            "9.5 GiB TE with 9 GiB live free must budget partial GPU offload, got {}",
            budget_tight.planned_ngl
        );

        let budget_empty = GpuLayerBudget::from_plan(&plan_9b, &cfg, Some(22 * gib));
        assert_eq!(
            budget_empty.planned_ngl, -1,
            "9.5 GiB TE on empty 24 GiB GPU must still keep full GPU offload (-1)"
        );
    }

    #[test]
    fn qwen4_ple_table_stays_on_cpu_and_does_not_evict_decoder_layers_from_24gb_or_48gb_gpu() {
        use crate::loader::{F32ElementTransform, GgufValue, MappedTensor, TensorReadMode};

        let gib = 1024u64 * 1024 * 1024;
        let mib = 1024u64 * 1024;

        // Model Qwen4-35B-A3B (`qwen4exp`): 40 MoE decoder layers (~18.0 GiB total: 450 MiB/layer)
        // + 1.0 GiB embed/output + 20.5 GiB FP8 PLE n-gram table (`per_layer_token_embd.weight`)
        // + hybrid full_attention_interval = 4 (only 10 full-attention KV layers).
        let mut plan_qwen4 = synthetic_layer_plan("qwen4exp", 40, 450 * mib, 1024 * mib, 2, 256);
        plan_qwen4
            .kv
            .push(("qwen4exp.full_attention_interval".into(), GgufValue::Uint32(4)));
        let ple_idx = plan_qwen4.tensors.len();
        let ple_bytes = 20 * gib + 512 * mib;
        plan_qwen4
            .tensor_index
            .insert("per_layer_token_embd.weight".into(), ple_idx);
        plan_qwen4.tensors.push(MappedTensor {
            llama_name: "per_layer_token_embd.weight".into(),
            source_key: None,
            ggml_type_id: crate::ffi::GGML_TYPE_F8_E4M3,
            ggml_type_name: "f8_e4m3".into(),
            ne: vec![256, 85_983_232],
            nbytes: ple_bytes,
            sources: Vec::new(),
            permute_heads: None,
            read_mode: TensorReadMode::Direct,
            f32_transform: F32ElementTransform::None,
            qwen35_v_reorder: None,
        });
        let scale_idx = plan_qwen4.tensors.len();
        plan_qwen4
            .tensor_index
            .insert("per_layer_token_embd.scale".into(), scale_idx);
        plan_qwen4.tensors.push(MappedTensor {
            llama_name: "per_layer_token_embd.scale".into(),
            source_key: None,
            ggml_type_id: crate::ffi::GGML_TYPE_F32,
            ggml_type_name: "f32".into(),
            ne: vec![1],
            nbytes: 4,
            sources: Vec::new(),
            permute_heads: None,
            read_mode: TensorReadMode::Direct,
            f32_transform: F32ElementTransform::None,
            qwen35_v_reorder: None,
        });

        assert!(is_qwen4_arch(plan_qwen4.architecture()));
        assert_eq!(ple_cpu_resident_bytes(&plan_qwen4), ple_bytes + 4);

        let cfg = EngineConfig {
            n_gpu_layers: -1,
            n_ctx: 8192,
            ..Default::default()
        };
        let mmproj_vram = 1024 * mib;

        // 1. On a 24 GiB GPU (23 GiB free): total weights are ~39.5 GiB, but excluding the 20.5 GiB
        //    CPU-resident PLE table leaves ~19.0 GiB decoder + ~128 MiB KV + 2.5 GiB reserve = ~21.6 GiB
        //    -> ALL 40 MoE decoder layers fit on GPU (`-1`) while PLE stays on CPU!
        assert!(should_place_ple_on_cpu(
            &plan_qwen4,
            &cfg,
            Some(23 * gib),
            mmproj_vram
        ));
        assert_eq!(
            plan_n_gpu_layers(&plan_qwen4, &cfg, Some(23 * gib), mmproj_vram),
            -1
        );

        // 2. On a 48 GiB GPU (45 GiB free): still places 20.5 GiB PLE on CPU and all 40 decoder layers on GPU.
        let budget_48 = GpuLayerBudget::from_plan(&plan_qwen4, &cfg, Some(45 * gib));
        assert_eq!(budget_48.planned_ngl, -1);
        assert_eq!(budget_48.ple_cpu_bytes, ple_bytes + 4);
        assert!(budget_48.place_ple_on_cpu);

        // 3. On a tight 16 GiB GPU (15 GiB free): decoder layers themselves exceed VRAM -> partial
        //    decoder offload (~25-30 layers), NOT 0 layers!
        let fit_16gb = plan_n_gpu_layers(&plan_qwen4, &cfg, Some(15 * gib), mmproj_vram);
        assert!(
            fit_16gb > 20 && fit_16gb < 40,
            "19 GiB Qwen4 decoder on 15 GiB free GPU should partially offload ~25-30 layers, got {fit_16gb}"
        );

        // 4. Non-PLE models are unaffected (`ple_cpu_bytes == 0`, `place_ple_on_cpu == false`).
        let plan_qwen3 = synthetic_layer_plan("qwen3", 32, 280 * mib, 768 * mib, 8, 128);
        assert_eq!(ple_cpu_resident_bytes(&plan_qwen3), 0);
        assert!(!should_place_ple_on_cpu(&plan_qwen3, &cfg, Some(23 * gib), 0));
    }

    #[test]
    fn pinned_weight_reload_sets_no_host_while_preserving_ple_policy() {
        // Warm reload from `PinnedModelWeights` enables `no_host = true`.
        assert!(should_disable_llama_host_pinning(false, true, false, false));
        // Qwen4 PLE CPU placement enables `no_host = true`.
        assert!(should_disable_llama_host_pinning(true, false, false, false));
        assert!(should_disable_llama_host_pinning(true, true, false, false));
        // Cold partial CPU offload (e.g. 34 GiB 32B model on 32 GiB RTX 5090) MUST enable
        // `no_host = true` so `llama.cpp` never runs `cudaHostAlloc` on CPU-offloaded layers.
        assert!(should_disable_llama_host_pinning(false, false, true, false));
        // Cold TensorFS streaming loads MUST enable `no_host = true`.
        assert!(should_disable_llama_host_pinning(false, false, false, true));
        assert!(should_disable_llama_host_pinning(false, false, true, true));
        // Only full-GPU mmap `.gguf` file loads with zero CPU offload keep `no_host = false`.
        assert!(!should_disable_llama_host_pinning(false, false, false, false));

        // Verify realistic 34 GiB 64-layer Qwen3-VL-32B plan on a 32 GiB RTX 5090 (~30 GiB free)
        // plans partial CPU offload and disables llama host pinning.
        let gib = 1024u64 * 1024 * 1024;
        let mib = 1024u64 * 1024;
        let plan_32b = synthetic_layer_plan("qwen3vl", 64, 520 * mib, 1536 * mib, 8, 128);
        let cfg_auto = EngineConfig {
            n_gpu_layers: -1,
            n_ctx: 4096,
            ..Default::default()
        };
        let budget = GpuLayerBudget::from_plan(&plan_32b, &cfg_auto, Some(30 * gib));
        let is_partial = budget.planned_ngl >= 0 && (budget.planned_ngl as usize) < budget.n_layers;
        assert!(
            is_partial,
            "34 GiB 32B model on 30 GiB free RTX 5090 must trigger partial offload, got ngl={}",
            budget.planned_ngl
        );
        assert!(should_disable_llama_host_pinning(
            budget.place_ple_on_cpu,
            false,
            is_partial,
            false,
        ));
        assert!(should_disable_llama_host_pinning(
            budget.place_ple_on_cpu,
            false,
            is_partial,
            true,
        ));

        #[cfg(feature = "llama")]
        {
            let cfg_full = EngineConfig {
                n_gpu_layers: -1,
                ..EngineConfig::default()
            };
            let pinned_params = live::OwnedModelParams::new(&cfg_full, false, false, true);
            assert!(
                pinned_params.as_raw().no_host,
                "load_from_pinned_weights must set params.no_host = true"
            );
            assert!(
                pinned_params.as_raw().tensor_buft_overrides.is_null(),
                "non-PLE pinned load must not attach PLE CPU overrides"
            );

            let ple_params = live::OwnedModelParams::new(&cfg_full, true, false, false);
            assert!(ple_params.as_raw().no_host);
            assert!(!ple_params.as_raw().tensor_buft_overrides.is_null());

            // Cold TensorFS stream (`is_mmap_file = false`, `from_pinned_weights = false`)
            // MUST set `no_host = true` even when `n_gpu_layers = -1`.
            let cold_tensorfs_params = live::OwnedModelParams::new(&cfg_full, false, false, false);
            assert!(
                cold_tensorfs_params.as_raw().no_host,
                "cold TensorFS load must set params.no_host = true"
            );

            // Cold partial-offload mmap GGUF MUST also set `no_host = true`.
            let cfg_partial = EngineConfig {
                n_gpu_layers: 40,
                ..EngineConfig::default()
            };
            let partial_mmap_params = live::OwnedModelParams::new(&cfg_partial, false, true, false);
            assert!(
                partial_mmap_params.as_raw().no_host,
                "partial CPU offload mmap load must set params.no_host = true"
            );

            // Full-GPU mmap GGUF with `n_gpu_layers = -1` keeps `no_host = false`.
            let full_mmap_params = live::OwnedModelParams::new(&cfg_full, false, true, false);
            assert!(!full_mmap_params.as_raw().no_host);
        }
    }

    #[test]
    fn deferred_mmproj_zeroes_vram_budget_lifting_4090_and_5090_gpu_layers() {
        let gib = 1024u64 * 1024 * 1024;
        let mib = 1024u64 * 1024;
        // 50-layer Qwen3-VL-32B style plan (~25.5 GiB weights) + 1.14 GiB mmproj (~1.55 GiB VRAM).
        let plan_50 = synthetic_layer_plan("qwen3vl", 50, 490 * mib, 1536 * mib, 8, 128);

        let dir = tempfile::tempdir().expect("tempdir");
        let mmproj_path = dir.path().join("qwen3vl_mmproj.gguf");
        let mmproj_file = fs::File::create(&mmproj_path).expect("create mmproj");
        mmproj_file.set_len(1168 * mib).expect("set len");

        let cfg_eager = EngineConfig {
            n_gpu_layers: -1,
            n_ctx: 4096,
            mmproj_path: Some(mmproj_path.clone()),
            defer_mmproj: false,
            ..Default::default()
        };
        let cfg_deferred = EngineConfig {
            defer_mmproj: true,
            ..cfg_eager.clone()
        };

        // RTX 4090 (~23 GiB usable): deferring mmproj zeroes mmproj_vram_bytes and lifts GPU layers.
        let eager_4090 = GpuLayerBudget::from_plan(&plan_50, &cfg_eager, Some(23 * gib));
        let deferred_4090 = GpuLayerBudget::from_plan(&plan_50, &cfg_deferred, Some(23 * gib));
        assert!(eager_4090.mmproj_vram_bytes > 1400 * mib);
        assert_eq!(deferred_4090.mmproj_vram_bytes, 0);
        assert!(
            deferred_4090.planned_ngl > eager_4090.planned_ngl,
            "deferring mmproj on 4090 must lift offloaded GPU layers ({} vs {})",
            deferred_4090.planned_ngl,
            eager_4090.planned_ngl
        );

        // RTX 5090 (28.5 GiB free): eager mmproj spills to partial offload while deferred fits all 50/50 (-1).
        let eager_5090 = GpuLayerBudget::from_plan(&plan_50, &cfg_eager, Some(28 * gib + 512 * mib));
        let deferred_5090 =
            GpuLayerBudget::from_plan(&plan_50, &cfg_deferred, Some(28 * gib + 512 * mib));
        assert!(
            eager_5090.planned_ngl >= 0,
            "eager mmproj should exceed 28.5 GiB headroom and trigger partial offload"
        );
        assert_eq!(
            deferred_5090.planned_ngl, -1,
            "deferred mmproj must fit all 50/50 layers on 32 GB RTX 5090"
        );
    }

    #[test]
    fn mmproj_gpu_headroom_check_routes_tight_vram_directly_to_cpu() {
        let mib = 1024u64 * 1024;
        let gib = 1024 * mib;
        let mmproj_vram = 1588 * mib; // ~1.55 GiB (1.14 GiB file * 1.25 + 128 MiB)
        let needed_with_safety = mmproj_vram + MMPROJ_GPU_SAFETY_HEADROOM_BYTES; // ~2.55 GiB

        // CPU engine always uses CPU.
        assert!(!should_init_mmproj_on_gpu(false, mmproj_vram, Some(24 * gib)));
        // Unknown VRAM falls back to trying GPU (preserving retry fallback).
        assert!(should_init_mmproj_on_gpu(true, mmproj_vram, None));
        // Tight VRAM after deferred text-only load (e.g. 1.8 GiB free < 2.55 GiB): route directly to CPU!
        assert!(!should_init_mmproj_on_gpu(true, mmproj_vram, Some(1800 * mib)));
        assert!(!should_init_mmproj_on_gpu(true, mmproj_vram, Some(needed_with_safety - 1)));
        // Healthy VRAM headroom (>= mmproj + 1 GiB): initialize on GPU!
        assert!(should_init_mmproj_on_gpu(true, mmproj_vram, Some(needed_with_safety)));
        assert!(should_init_mmproj_on_gpu(true, mmproj_vram, Some(5 * gib)));
    }

    #[test]
    fn resolved_cpu_threads_auto_bounds_and_honors_explicit_values() {
        let auto = resolved_cpu_threads(0);
        assert!(
            (1..=32).contains(&auto),
            "resolved_cpu_threads(0) must be clamped in 1..=32, got {auto}"
        );
        assert_eq!(resolved_cpu_threads(-1), auto);
        assert_eq!(resolved_cpu_threads(1), 1);
        assert_eq!(resolved_cpu_threads(12), 12);
        assert_eq!(resolved_cpu_threads(64), 64);
    }

    #[test]
    fn plan_text_hidden_state_batch_enforces_max_length_without_right_pad() {
        let spec = HiddenStateSpec {
            targets: vec![HiddenStateTarget::LayerOut(0)],
            dtype: HiddenStateDtype::Bf16,
            right_pad: None,
            max_length: Some(2048),
            ..HiddenStateSpec::default()
        };
        assert_eq!(spec.effective_max_length(), Some(2048));
        spec.validate().expect("valid standalone max_length");

        // 4500-token Magic Prompt must truncate cleanly to 2048 even when `n_ctx = 2048` and `right_pad = None`.
        let long_tokens: Vec<i32> = (0..4500).collect();
        let plan = plan_text_hidden_state_batch(long_tokens, &spec, 2048)
            .expect("truncate long prompt to standalone max_length");
        assert_eq!(plan.real_len, 2048);
        assert_eq!(plan.padded_len, 2048);
        assert_eq!(plan.decode_tokens.len(), 2048);
        assert_eq!(plan.decode_tokens[0], 0);
        assert_eq!(plan.decode_tokens[2047], 2047);
        assert!(plan.attention_mask.is_none());
        assert!(plan.position_ids.is_none());

        // Short prompt passes through unchanged.
        let short_plan = plan_text_hidden_state_batch(vec![10, 20, 30], &spec, 2048)
            .expect("short prompt unchanged");
        assert_eq!(short_plan.real_len, 3);
        assert_eq!(short_plan.decode_tokens, vec![10, 20, 30]);

        // Zero `max_length` must fail validation and batch planning.
        let bad_spec = HiddenStateSpec {
            max_length: Some(0),
            ..HiddenStateSpec::default()
        };
        assert!(bad_spec.validate().is_err());
        assert!(plan_text_hidden_state_batch(vec![1, 2], &bad_spec, 2048).is_err());
    }

    #[test]
    fn write_encoded_hidden_states_to_spool_matches_write_hidden_states_to_spool() {
        let dir = tempfile::tempdir().unwrap();
        let out = HiddenStateOutput {
            shape: [2, 4],
            dtype: HiddenStateDtype::Bf16,
            token_tags: vec![TOKEN_TAG_TEXT, TOKEN_TAG_TEXT],
            attention_mask: None,
            image_pad_mask: None,
            captured_layers: vec!["l_out-0".into(), "l_out-3".into()],
            data: HiddenStateData::Bytes((0u8..16).collect()),
            stats: HiddenStateStats::default(),
        };

        let expected = write_hidden_states_to_spool(
            dir.path(),
            "expected.safetensors",
            HiddenStateSpoolFormat::Safetensors,
            &out,
        )
        .expect("write_hidden_states_to_spool");

        let encoded = encode_hidden_states_safetensors(&out).expect("single encode");
        let actual = write_encoded_hidden_states_to_spool(
            dir.path(),
            "actual.safetensors",
            HiddenStateSpoolFormat::Safetensors,
            &encoded,
        )
        .expect("write_encoded_hidden_states_to_spool");

        assert_eq!(actual.digest, expected.digest);
        assert_eq!(actual.length, expected.length);
        assert_eq!(
            fs::read(&actual.path).unwrap(),
            fs::read(&expected.path).unwrap()
        );
    }
}

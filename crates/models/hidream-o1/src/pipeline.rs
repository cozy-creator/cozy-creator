//! End-to-end pure-Rust HiDream-O1-Image pipeline (`generate` Full & `generate_turbo` Dev)
//! built cleanly on `strassen::author::Net` + `strassen::exec::CudaExecBackend` +
//! `OomStepDownRunner`.
//!
//! Zero duplicated runtime, memory, streaming, or graph-capture policy:
//! - Stage-scoped vision tower (`vision_backend`) is lazily loaded only on reference requests and
//!   immediately drained (`drain_and_release_ephemeral`) before decoder execution.
//! - `embed_tokens` (`1.16 GiB`) gathers only the requested prefix rows directly on host via
//!   `Checkpoint::read_targets_host` (`0 B` GPU VRAM).
//! - Compiled `PlanLadder`s, pinned weights, and `CudaExecBackend` CUDA Graphs persist across
//!   denoising steps and warm invocations on the session.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Instant;

use strassen::DType;
use strassen::author::{
    AuthorError, AuthorResult, MemoryWeightResolver, WeightMeta, WeightResolver, WeightSlot,
    decode_f32_slice, encode_f32_slice,
};
use strassen::diffusion::{CfgArgs, bf16_bits_to_f32, cfg_blend_slice_f32, f32_to_bf16_bits};
use strassen::engine::Engine;
use strassen::exec::{
    CudaExecBackend, ExecBackend, ExecError, ExecOutput, GraphFingerprint, HardwareBudget,
    LiveBackendConfig, LiveBackendStats, OomStepDownRunner, OpGraph, PlanLadder, ResidencyMode,
    StepDownAttempt, StepDownOutcome, StepDownReceipt, ValId, WeightByteSource,
    compile_plan_ladder,
};
use strassen::tokenizer::Tokenizer;
use strassen::yield_gate::StepYieldGate;
use strassen::{Error, Result};
use strassen_media::image::{RgbImage, encode_png_rgb};
use tensorfs::format::{Body, Dtype as CozyDtype, Location};
use tensorfs::sha256::hex_digest;
use tensorfs::store::Checkpoint;

use crate::config::{
    HIDREAM_O1_COMPONENT_NAME, HIDREAM_O1_DEFAULT_GUIDANCE, HIDREAM_O1_FULL_SHIFT,
    HIDREAM_O1_FULL_STEPS, HIDREAM_O1_GUIDED, HIDREAM_O1_MAX_GUIDANCE, HIDREAM_O1_MIN_GUIDANCE,
    HIDREAM_O1_SUBJECT_SHIFT, HIDREAM_O1_T_EPS, HIDREAM_O1_UNCONDITIONAL,
    HIDREAM_O1_UNUSED_LM_HEAD_KEY, HiDreamO1Config,
};
use crate::layout::{
    HiDreamSequence, PlacedReference, build_interleaved_mrope_cos_sin, build_sequence,
    chw_to_patch_rows, condition_image_with_side, patch_rows_to_rgb_image, prepare_layout,
    rgb_image_to_patch_rows,
};
use crate::model::{
    derive_hidream_manifest, record_denoise_graph, record_prefix_graph, sinusoidal_timestep_bf16,
};
use crate::sampling::{HiDreamSampler, HiDreamSamplerRecipe, noise_stream};
use crate::vision::{
    VisionInputs, VisionOutputBytes, build_vision_2d_rope_cos_sin, fast_pos_embed_interpolate,
    preprocess_condition_images, record_vision_graph,
};

const CANCELLED_DURING_H2D_CONTEXT: &str = "hidream_weight_h2d_cancelled";
const DEFAULT_FALLBACK_VRAM_BYTES: u64 = 24 * 1024 * 1024 * 1024;
const MAX_CACHED_PREFIX_ENTRIES: usize = 4;
const EMBED_TOKENS_KEY: &str = "model.language_model.embed_tokens.weight";
const VISUAL_POS_EMBED_KEY: &str = "model.visual.pos_embed.weight";
const VISUAL_PATCH_PROJ_WEIGHT_KEY: &str = "model.visual.patch_embed.proj.weight";

// ============================================================================
// Request, Output & Parity Tap Types
// ============================================================================

/// Request parameters for [`HiDreamO1Pipeline::generate`].
#[derive(Debug, Clone)]
pub struct HiDreamO1GenerateParams {
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub pictures: Vec<PlacedReference>,
    pub aspect_ratio: Option<f64>,
    pub megapixels: Option<f64>,
    /// Optional explicit `(width, height)` override (used by tests / direct API calls).
    pub explicit_size: Option<(u32, u32)>,
    /// `true` for `generate_turbo` (`hidream-o1-dev`, 28 steps, no CFG); `false` for `generate` (Full).
    pub turbo: bool,
    /// Optional step override for Full (`generate`); clamped to `[1, 200]`. Ignored on Dev (`28`).
    pub steps: Option<usize>,
    /// Optional CFG guidance scale for Full (`generate`); clamped to `[1.0, 20.0]`. Ignored on Dev.
    pub guidance: Option<f32>,
    /// Full model limited-interval guidance (CFG over first 80% of steps only). Default `true`.
    pub guidance_interval: bool,
    pub seed: u64,
}

impl HiDreamO1GenerateParams {
    pub fn full(prompt: impl Into<String>, seed: u64) -> Self {
        Self {
            prompt: prompt.into(),
            negative_prompt: None,
            pictures: Vec::new(),
            aspect_ratio: None,
            megapixels: None,
            explicit_size: None,
            turbo: false,
            steps: None,
            guidance: None,
            guidance_interval: true,
            seed,
        }
    }

    pub fn turbo(prompt: impl Into<String>, seed: u64) -> Self {
        Self {
            prompt: prompt.into(),
            negative_prompt: None,
            pictures: Vec::new(),
            aspect_ratio: None,
            megapixels: None,
            explicit_size: None,
            turbo: true,
            steps: None,
            guidance: None,
            guidance_interval: false,
            seed,
        }
    }
}

/// Output of [`HiDreamO1Pipeline::generate`].
#[derive(Debug, Clone)]
pub struct HiDreamO1GenerateOutput {
    pub image: RgbImage,
    pub png_bytes: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub seed: u64,
    pub prompt: String,
    pub steps_executed: usize,
    pub warnings: Vec<String>,
    pub cancelled: bool,
}

/// Optional parity-oracle tap snapshots captured during [`HiDreamO1Pipeline::generate_with_taps`].
#[derive(Debug, Clone, Default)]
pub struct HiDreamParityTaps {
    pub v_step0: Option<(Vec<usize>, Vec<f32>)>,
    pub latent_final: Option<(Vec<usize>, Vec<f32>)>,
}

/// Content-addressed key authorizing reuse of step-invariant causal prefix K/V across warm runs.
#[derive(Debug, Clone, PartialEq, Eq)]
struct PrefixCacheKey {
    prefix_ids: Vec<u32>,
    positions: [Vec<i64>; 3],
    image_pad_runs: Vec<(usize, usize)>,
    vision_digest: String,
}

impl PrefixCacheKey {
    fn build(seq: &HiDreamSequence, vision: Option<&VisionOutputBytes>) -> Self {
        let vision_digest = match vision {
            None => String::new(),
            Some(vis) => {
                let mut buf = Vec::with_capacity(
                    vis.pooler_bytes.len()
                        + vis.deepstack_bytes.iter().map(|d| d.len() + 8).sum::<usize>()
                        + 8,
                );
                buf.extend_from_slice(&(vis.pooler_bytes.len() as u64).to_le_bytes());
                buf.extend_from_slice(&vis.pooler_bytes);
                for ds in &vis.deepstack_bytes {
                    buf.extend_from_slice(&(ds.len() as u64).to_le_bytes());
                    buf.extend_from_slice(ds);
                }
                hex_digest(&buf)
            }
        };
        Self {
            prefix_ids: seq.ids[..seq.prefix_len].to_vec(),
            positions: seq.positions.clone(),
            image_pad_runs: seq.image_pad_runs.clone(),
            vision_digest,
        }
    }
}

/// Cached causal prefix K/V bytes and sliced denoise RoPE bytes for one branch (cond or uncond).
#[derive(Debug, Clone)]
struct CachedPrefix {
    prefix_len: usize,
    k_layers: Vec<Vec<u8>>,
    v_layers: Vec<Vec<u8>>,
    cos_denoise_bytes: Vec<u8>,
    sin_denoise_bytes: Vec<u8>,
}

// ============================================================================
// Unified Checkpoint / Synthetic `WeightResolver` + `WeightByteSource`
// ============================================================================

/// Shared read-only weight metadata (`WeightResolver`) and byte provider (`WeightByteSource`)
/// backing `CudaExecBackend` for both live TensorFS checkpoints and deterministic synthetic models.
///
/// - `model.language_model.embed_tokens.weight` (`1.16 GiB`) is gathered row-by-row directly on
///   host via `Checkpoint::read_targets_host` (`0 B` GPU VRAM).
/// - `model.visual.*` (`1.07 GiB`) is lazily registered only when a request supplies references.
pub struct HiDreamO1WeightStore {
    config: HiDreamO1Config,
    checkpoint: Option<Arc<Checkpoint>>,
    checkpoint_key_map: RwLock<BTreeMap<String, String>>,
    checkpoint_src_dtypes: RwLock<BTreeMap<String, DType>>,
    resolver: RwLock<MemoryWeightResolver>,
    bytes: RwLock<BTreeMap<String, Vec<u8>>>,
    vision_loaded: AtomicBool,
    cancel_token: RwLock<Arc<AtomicBool>>,
}

impl HiDreamO1WeightStore {
    /// Open a live TensorFS checkpoint without registering `model.visual.*` until the first
    /// reference-image request calls [`Self::ensure_vision_loaded`].
    pub fn from_checkpoint(ck: Arc<Checkpoint>) -> Result<(HiDreamO1Config, Self)> {
        let comp = ck
            .component(HIDREAM_O1_COMPONENT_NAME)
            .map_err(|e| Error::Weights(e.to_string()))?;
        let cfg = HiDreamO1Config::from_component(comp)?;
        let mut resolver = MemoryWeightResolver::new().with_strict_slots(true);
        let mut key_map = BTreeMap::new();
        let mut src_dtypes = BTreeMap::new();

        for t in &comp.tensors {
            let canon = strassen::weights::canonical_component_tensor_key(comp, &t.key).into_owned();
            if canon == HIDREAM_O1_UNUSED_LM_HEAD_KEY || canon.starts_with("model.visual.") {
                continue;
            }
            let src_dt = tensor_src_dtype(t);
            key_map.insert(canon.clone(), t.key.clone());
            src_dtypes.insert(canon.clone(), src_dt);
            if canon == EMBED_TOKENS_KEY {
                continue;
            }
            let shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
            resolver
                .insert_bf16(WeightSlot::DEFAULT, &canon, shape)
                .map_err(map_author_err)?;
        }

        Ok((
            cfg.clone(),
            Self {
                config: cfg,
                checkpoint: Some(ck),
                checkpoint_key_map: RwLock::new(key_map),
                checkpoint_src_dtypes: RwLock::new(src_dtypes),
                resolver: RwLock::new(resolver),
                bytes: RwLock::new(BTreeMap::new()),
                vision_loaded: AtomicBool::new(false),
                cancel_token: RwLock::new(Arc::new(AtomicBool::new(false))),
            },
        ))
    }

    /// Construct deterministic BF16 synthetic weights for `cfg` (optionally omitting `visual`).
    pub fn synthetic(cfg: &HiDreamO1Config, seed: u64, with_vision: bool) -> Result<Self> {
        cfg.validate()?;
        let manifest = derive_hidream_manifest(cfg).map_err(map_author_err)?;
        let mut resolver = MemoryWeightResolver::new().with_strict_slots(true);
        let mut bytes = BTreeMap::new();

        let mut state = seed ^ 0xA076_1D64_78BD_642F;
        let mut next_u64 = || -> u64 {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            state.wrapping_mul(0x2545_F491_4F6C_DD1D)
        };

        for w in &manifest.weights {
            if !with_vision && w.key.starts_with("model.visual.") {
                continue;
            }
            let shape = w.shape.as_slice().to_vec();
            let numel: usize = shape.iter().product();
            let raw = if is_unit_norm_weight(&w.key) {
                encode_f32_slice(&vec![1.0_f32; numel], DType::Bf16).map_err(map_author_err)?
            } else if w.key.ends_with(".bias") {
                vec![0u8; numel * 2]
            } else {
                let fan_in = shape.last().copied().unwrap_or(1).max(1) as f32;
                let scale = 0.5 / fan_in.sqrt();
                let mut buf = Vec::with_capacity(numel * 2);
                for _ in 0..numel {
                    let u = ((next_u64() >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
                    buf.extend_from_slice(&f32_to_bf16_bits(u * scale).to_le_bytes());
                }
                buf
            };

            if w.key != EMBED_TOKENS_KEY && w.key != VISUAL_POS_EMBED_KEY {
                let reg_shape = if w.key == VISUAL_PATCH_PROJ_WEIGHT_KEY {
                    vec![cfg.vision.hidden_size, cfg.vision.patch_in_features()]
                } else {
                    shape
                };
                resolver
                    .insert_bf16(WeightSlot::DEFAULT, &w.key, reg_shape)
                    .map_err(map_author_err)?;
            }
            bytes.insert(w.key.clone(), raw);
        }

        Ok(Self {
            config: cfg.clone(),
            checkpoint: None,
            checkpoint_key_map: RwLock::new(BTreeMap::new()),
            checkpoint_src_dtypes: RwLock::new(BTreeMap::new()),
            resolver: RwLock::new(resolver),
            bytes: RwLock::new(bytes),
            vision_loaded: AtomicBool::new(with_vision),
            cancel_token: RwLock::new(Arc::new(AtomicBool::new(false))),
        })
    }

    pub fn has_vision_loaded(&self) -> bool {
        self.vision_loaded.load(Ordering::Acquire)
    }

    /// Lazily register all `model.visual.*` weights from the backing checkpoint on first I2I.
    pub fn ensure_vision_loaded(&self) -> Result<()> {
        if self.vision_loaded.load(Ordering::Acquire) {
            return Ok(());
        }
        let Some(ref ck) = self.checkpoint else {
            return Err(Error::Config(
                "HiDreamO1Pipeline has no vision tower loaded and no checkpoint attached".into(),
            ));
        };
        let t0 = Instant::now();
        let comp = ck
            .component(HIDREAM_O1_COMPONENT_NAME)
            .map_err(|e| Error::Weights(e.to_string()))?;

        let mut res_guard = self.resolver.write().unwrap_or_else(|e| e.into_inner());
        let mut km_guard = self
            .checkpoint_key_map
            .write()
            .unwrap_or_else(|e| e.into_inner());
        let mut dt_guard = self
            .checkpoint_src_dtypes
            .write()
            .unwrap_or_else(|e| e.into_inner());

        for t in &comp.tensors {
            let canon = strassen::weights::canonical_component_tensor_key(comp, &t.key).into_owned();
            if !canon.starts_with("model.visual.") {
                continue;
            }
            let src_dt = tensor_src_dtype(t);
            km_guard.insert(canon.clone(), t.key.clone());
            dt_guard.insert(canon.clone(), src_dt);
            if canon == VISUAL_POS_EMBED_KEY {
                continue;
            }
            let shape = if canon == VISUAL_PATCH_PROJ_WEIGHT_KEY {
                vec![
                    self.config.vision.hidden_size,
                    self.config.vision.patch_in_features(),
                ]
            } else {
                t.shape.iter().map(|&d| d as usize).collect()
            };
            res_guard
                .insert_bf16(WeightSlot::DEFAULT, &canon, shape)
                .map_err(map_author_err)?;
        }

        self.vision_loaded.store(true, Ordering::Release);
        tracing::info!(
            elapsed_ms = t0.elapsed().as_millis() as u64,
            "HiDream-O1 lazily registered Qwen3-VL vision tower for reference editing"
        );
        Ok(())
    }

    pub fn set_cancel_token(&self, token: Arc<AtomicBool>) {
        *self.cancel_token.write().unwrap_or_else(|e| e.into_inner()) = token;
    }

    /// Gather `[1, ids.len(), hidden_size]` BF16 rows from `embed_tokens` directly on host
    /// (`0 B` GPU VRAM). Uses positioned `Checkpoint::read_targets_host` for `Body::Data`.
    pub fn gather_embed_tokens(&self, ids: &[u32]) -> Result<Vec<u8>> {
        let vocab = self.config.text.vocab_size;
        let d = self.config.text.hidden_size;
        for (pos, &id) in ids.iter().enumerate() {
            if (id as usize) >= vocab {
                return Err(Error::Config(format!(
                    "HiDreamEmbedTokens: token id {id} at pos {pos} >= vocab_size {vocab}"
                )));
            }
        }
        let row_bf16_bytes = d * 2;
        if let Some(table) = self
            .bytes
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(EMBED_TOKENS_KEY)
        {
            let mut out = Vec::with_capacity(ids.len() * row_bf16_bytes);
            for &id in ids {
                let start = (id as usize) * row_bf16_bytes;
                let end = start + row_bf16_bytes;
                if end > table.len() {
                    return Err(Error::Weights(format!(
                        "embed_tokens row {id} out of bounds (table {} B)",
                        table.len()
                    )));
                }
                out.extend_from_slice(&table[start..end]);
            }
            return Ok(out);
        }

        let ck = self
            .checkpoint
            .as_ref()
            .ok_or_else(|| Error::Weights("missing embed_tokens weight source".into()))?;
        let actual = self
            .checkpoint_key_map
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(EMBED_TOKENS_KEY)
            .cloned()
            .unwrap_or_else(|| EMBED_TOKENS_KEY.to_owned());
        let comp = ck
            .component(HIDREAM_O1_COMPONENT_NAME)
            .map_err(|e| Error::Weights(e.to_string()))?;
        let tensor = comp
            .tensors
            .iter()
            .find(|t| t.key == actual)
            .ok_or_else(|| Error::Weights(format!("checkpoint missing {actual}")))?;

        match &tensor.body {
            Body::Data(base_loc) => {
                let src_dt = cozy_to_dtype(&tensor.dtype);
                let row_src_bytes = d * src_dt.byte_size();
                let locs: Vec<Location> = ids
                    .iter()
                    .map(|&id| Location {
                        chunk: base_loc.chunk,
                        offset: base_loc.offset + (id as u64) * (row_src_bytes as u64),
                        length: row_src_bytes as u64,
                    })
                    .collect();
                let mut raw = vec![0u8; ids.len() * row_src_bytes];
                {
                    let mut targets: Vec<(&Location, &mut [u8])> = locs
                        .iter()
                        .zip(raw.chunks_exact_mut(row_src_bytes))
                        .collect();
                    ck.read_targets_host(&mut targets)
                        .map_err(|e| Error::Weights(format!("read_targets_host({actual}): {e}")))?;
                }
                convert_bytes_to_bf16(raw, src_dt)
            }
            Body::Encoded { .. } => {
                let table = ck
                    .read(HIDREAM_O1_COMPONENT_NAME, &actual)
                    .map_err(|e| Error::Weights(format!("checkpoint.read({actual}): {e}")))?;
                let mut out = Vec::with_capacity(ids.len() * row_bf16_bytes);
                for &id in ids {
                    let start = (id as usize) * row_bf16_bytes;
                    let end = start + row_bf16_bytes;
                    if end > table.len() {
                        return Err(Error::Weights(format!(
                            "embed_tokens row {id} out of bounds (decoded {} B)",
                            table.len()
                        )));
                    }
                    out.extend_from_slice(&table[start..end]);
                }
                Ok(out)
            }
        }
    }

    /// Load `model.visual.pos_embed.weight` as host FP32 for `fast_pos_embed_interpolate`.
    pub fn load_pos_embed_f32(&self) -> Result<Vec<f32>> {
        if let Some(raw) = self
            .bytes
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(VISUAL_POS_EMBED_KEY)
        {
            return decode_f32_slice(raw, DType::Bf16).map_err(map_author_err);
        }
        let ck = self
            .checkpoint
            .as_ref()
            .ok_or_else(|| Error::Weights("missing visual.pos_embed weight source".into()))?;
        let actual = self
            .checkpoint_key_map
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(VISUAL_POS_EMBED_KEY)
            .cloned()
            .unwrap_or_else(|| VISUAL_POS_EMBED_KEY.to_owned());
        let src_dt = self
            .checkpoint_src_dtypes
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(VISUAL_POS_EMBED_KEY)
            .copied()
            .unwrap_or(DType::Bf16);
        let raw = ck
            .read(HIDREAM_O1_COMPONENT_NAME, &actual)
            .map_err(|e| Error::Weights(format!("checkpoint.read({actual}): {e}")))?;
        decode_f32_slice(&raw, src_dt).map_err(map_author_err)
    }
}

impl WeightResolver for HiDreamO1WeightStore {
    fn resolve(&self, slot: &str, key: &str) -> AuthorResult<WeightMeta> {
        self.resolver
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .resolve(slot, key)
    }

    fn contains(&self, slot: &str, key: &str) -> bool {
        self.resolver
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .contains(slot, key)
    }

    fn has_slot(&self, slot: &str) -> bool {
        self.resolver
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .has_slot(slot)
    }
}

impl WeightByteSource for HiDreamO1WeightStore {
    fn load_weight_bytes(&self, slot: &str, key: &str) -> std::result::Result<Vec<u8>, ExecError> {
        if self
            .cancel_token
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .load(Ordering::Acquire)
        {
            return Err(ExecError::Backend {
                context: CANCELLED_DURING_H2D_CONTEXT.to_owned(),
                detail: format!("request cancelled during H2D copy of {slot}:{key}"),
            });
        }
        if let Some(raw) = self
            .bytes
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(key)
        {
            return Ok(raw.clone());
        }
        if slot == WeightSlot::DEFAULT
            && let Some(ref ck) = self.checkpoint
        {
            let actual = self
                .checkpoint_key_map
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .get(key)
                .cloned()
                .unwrap_or_else(|| key.to_owned());
            let src_dt = self
                .checkpoint_src_dtypes
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .get(key)
                .copied()
                .unwrap_or(DType::Bf16);
            let raw = ck
                .read(HIDREAM_O1_COMPONENT_NAME, &actual)
                .map_err(|e| ExecError::Backend {
                    context: format!("checkpoint.read({slot}:{key})"),
                    detail: e.to_string(),
                })?;
            return convert_bytes_to_bf16(raw, src_dt).map_err(|e| ExecError::Backend {
                context: format!("convert {src_dt} -> bf16 for {slot}:{key}"),
                detail: e.to_string(),
            });
        }
        Err(ExecError::MissingWeight {
            slot: slot.to_owned(),
            key: key.to_owned(),
        })
    }
}

// ============================================================================
// End-to-End `HiDreamO1Pipeline` on `CudaExecBackend` + `OomStepDownRunner`
// ============================================================================

/// End-to-end pure-Rust HiDream-O1-Image pipeline (CPU & CUDA).
pub struct HiDreamO1Pipeline {
    config: HiDreamO1Config,
    store: Arc<HiDreamO1WeightStore>,
    tokenizer: Arc<Tokenizer>,
    backend: CudaExecBackend,
    vision_backend: CudaExecBackend,
    plan_cache: BTreeMap<(GraphFingerprint, u64), PlanLadder>,
    prefix_cache: Vec<(PrefixCacheKey, CachedPrefix)>,
    hw_budget: HardwareBudget,
    yield_gate: Option<Arc<StepYieldGate>>,
    cancel_token: Option<Arc<AtomicBool>>,
    last_residency_modes: Vec<ResidencyMode>,
    last_step_downs: usize,
    last_plan_cache_hits: u64,
}

impl HiDreamO1Pipeline {
    pub fn from_weight_store(
        engine: Arc<Engine>,
        config: HiDreamO1Config,
        store: Arc<HiDreamO1WeightStore>,
        tokenizer: Arc<Tokenizer>,
        use_graphs: bool,
        hw_budget: HardwareBudget,
    ) -> Self {
        let weight_src: Arc<dyn WeightByteSource> = store.clone();
        let mut backend = CudaExecBackend::with_config(
            Arc::clone(&engine),
            LiveBackendConfig {
                enable_cuda_graphs: use_graphs,
                oom_limit_bytes: None,
            },
        );
        backend.bind_weight_source(Arc::clone(&weight_src));

        let mut vision_backend = CudaExecBackend::with_config(
            engine,
            LiveBackendConfig {
                enable_cuda_graphs: false,
                oom_limit_bytes: None,
            },
        );
        vision_backend.bind_weight_source(weight_src);

        Self {
            config,
            store,
            tokenizer,
            backend,
            vision_backend,
            plan_cache: BTreeMap::new(),
            prefix_cache: Vec::new(),
            hw_budget,
            yield_gate: None,
            cancel_token: None,
            last_residency_modes: Vec::new(),
            last_step_downs: 0,
            last_plan_cache_hits: 0,
        }
    }

    /// Construct a pipeline backed by a live TensorFS checkpoint (`visual` loaded lazily on I2I).
    pub fn from_checkpoint(
        engine: Arc<Engine>,
        checkpoint: Arc<Checkpoint>,
        tokenizer: Arc<Tokenizer>,
        use_graphs: bool,
        hw_budget: HardwareBudget,
    ) -> Result<Self> {
        let (cfg, store) = HiDreamO1WeightStore::from_checkpoint(checkpoint)?;
        Ok(Self::from_weight_store(
            engine,
            cfg,
            Arc::new(store),
            tokenizer,
            use_graphs,
            hw_budget,
        ))
    }

    /// Construct a deterministic synthetic pipeline (with vision tower loaded) on `engine`.
    pub fn synthetic(
        engine: Arc<Engine>,
        config: HiDreamO1Config,
        tokenizer: Arc<Tokenizer>,
        seed: u64,
        use_graphs: bool,
    ) -> Result<Self> {
        let store = Arc::new(HiDreamO1WeightStore::synthetic(&config, seed, true)?);
        let hw_budget = default_hw_budget(&engine, None, None);
        Ok(Self::from_weight_store(
            engine,
            config,
            store,
            tokenizer,
            use_graphs,
            hw_budget,
        ))
    }

    /// Construct a deterministic synthetic T2I-only pipeline without loading `model.visual.*`.
    pub fn synthetic_without_vision(
        engine: Arc<Engine>,
        config: HiDreamO1Config,
        tokenizer: Arc<Tokenizer>,
        seed: u64,
        use_graphs: bool,
    ) -> Result<Self> {
        let store = Arc::new(HiDreamO1WeightStore::synthetic(&config, seed, false)?);
        let hw_budget = default_hw_budget(&engine, None, None);
        Ok(Self::from_weight_store(
            engine,
            config,
            store,
            tokenizer,
            use_graphs,
            hw_budget,
        ))
    }

    #[inline]
    pub fn config(&self) -> &HiDreamO1Config {
        &self.config
    }

    #[inline]
    pub fn has_vision_loaded(&self) -> bool {
        self.store.has_vision_loaded()
    }

    #[inline]
    pub fn weight_store(&self) -> &Arc<HiDreamO1WeightStore> {
        &self.store
    }

    #[inline]
    pub fn backend(&self) -> &CudaExecBackend {
        &self.backend
    }

    #[inline]
    pub fn backend_mut(&mut self) -> &mut CudaExecBackend {
        &mut self.backend
    }

    #[inline]
    pub fn backend_stats(&self) -> &LiveBackendStats {
        self.backend.stats()
    }

    #[inline]
    pub fn last_residency_modes(&self) -> &[ResidencyMode] {
        &self.last_residency_modes
    }

    #[inline]
    pub fn last_step_downs(&self) -> usize {
        self.last_step_downs
    }

    #[inline]
    pub fn last_plan_cache_hits(&self) -> u64 {
        self.last_plan_cache_hits
    }

    pub fn with_hw_budget(mut self, hw_budget: HardwareBudget) -> Self {
        self.hw_budget = hw_budget;
        self
    }

    pub fn set_hw_budget(&mut self, hw_budget: HardwareBudget) {
        self.hw_budget = hw_budget;
    }

    /// Attach or clear a Tier 2 cooperative [`StepYieldGate`] checked on every denoise step.
    pub fn set_yield_gate(&mut self, gate: Option<Arc<StepYieldGate>>) {
        self.yield_gate = gate;
    }

    /// Attach or clear a shared cancellation token polled during step boundaries and H2D loads.
    pub fn set_cancel_token(&mut self, cancel: Option<Arc<AtomicBool>>) {
        if let Some(ref tok) = cancel {
            self.store.set_cancel_token(Arc::clone(tok));
        } else {
            self.store
                .set_cancel_token(Arc::new(AtomicBool::new(false)));
        }
        self.cancel_token = cancel;
    }

    /// Release ephemeral arenas and stage-scoped vision buffers across both backends.
    pub fn drain_ephemeral(&mut self) {
        self.backend.drain_and_release_ephemeral();
        self.vision_backend.drain_and_release_ephemeral();
    }

    /// Resolve `(recipe, guidance, negative_prompt, interval)` exactly matching
    /// `packages/hidream-o1/hidream_o1/__init__.py::{generate, generate_turbo}`.
    fn resolve_sampling(
        params: &HiDreamO1GenerateParams,
        has_boxes: bool,
    ) -> (HiDreamSamplerRecipe, f32, Option<String>, bool) {
        if params.turbo {
            let recipe = if params.pictures.len() == 1 && !has_boxes {
                HiDreamSamplerRecipe::dev_euler()
            } else {
                HiDreamSamplerRecipe::dev_flash()
            };
            (recipe, 0.0, None, false)
        } else {
            let shift = if params.pictures.len() > 1 || has_boxes {
                HIDREAM_O1_SUBJECT_SHIFT
            } else {
                HIDREAM_O1_FULL_SHIFT
            };
            let guidance = params
                .guidance
                .unwrap_or(HIDREAM_O1_DEFAULT_GUIDANCE)
                .clamp(HIDREAM_O1_MIN_GUIDANCE, HIDREAM_O1_MAX_GUIDANCE);
            let cfg = guidance > 1.0;
            let negative = if cfg {
                Some(
                    params
                        .negative_prompt
                        .clone()
                        .unwrap_or_else(|| HIDREAM_O1_UNCONDITIONAL.to_owned()),
                )
            } else {
                None
            };
            let steps = params.steps.unwrap_or(HIDREAM_O1_FULL_STEPS).clamp(1, 200);
            (
                HiDreamSamplerRecipe::unipc(steps, shift),
                guidance,
                negative,
                params.guidance_interval,
            )
        }
    }

    /// Stage 1a: execute stage-scoped Qwen3-VL ViT vision tower once and immediately release its
    /// device buffers so decoder denoising starts with full VRAM headroom.
    fn run_vision_stage(
        &mut self,
        vi: &VisionInputs,
        hw_budget: &HardwareBudget,
    ) -> Result<VisionOutputBytes> {
        let vis_cfg = &self.config.vision;
        let merge_sq = vis_cfg.spatial_merge_size * vis_cfg.spatial_merge_size;
        let n_merged = vi.total_patches / merge_sq;

        let patches_bf16 =
            encode_f32_slice(&vi.pixel_values, DType::Bf16).map_err(map_author_err)?;
        let pos_table_f32 = self.store.load_pos_embed_f32()?;
        let pos_interp_f32 = fast_pos_embed_interpolate(
            &pos_table_f32,
            vis_cfg.num_grid_per_side(),
            vis_cfg.hidden_size,
            vis_cfg.spatial_merge_size,
            &vi.grid_thw,
        )?;
        let pos_bf16 = encode_f32_slice(&pos_interp_f32, DType::Bf16).map_err(map_author_err)?;
        let (cos_f32, sin_f32) = build_vision_2d_rope_cos_sin(vis_cfg, &vi.grid_thw);
        let cos_bytes = encode_f32_slice(&cos_f32, DType::F32).map_err(map_author_err)?;
        let sin_bytes = encode_f32_slice(&sin_f32, DType::F32).map_err(map_author_err)?;

        let vis_graph =
            record_vision_graph(vis_cfg, &vi.grid_thw, DType::Bf16, self.store.as_ref())
                .map_err(map_author_err)?;
        let mut vis_budget = *hw_budget;
        vis_budget.steps = 1;
        let ladder = compile_plan_ladder(&vis_graph, self.vision_backend.target(), &vis_budget)
            .map_err(|e| Error::Schedule(e.to_string()))?;

        let inputs = BTreeMap::from([
            (vis_graph.inputs[0], patches_bf16),
            (vis_graph.inputs[1], pos_bf16),
            (vis_graph.inputs[2], cos_bytes),
            (vis_graph.inputs[3], sin_bytes),
        ]);
        let res = OomStepDownRunner::run(&vis_graph, &ladder, &mut self.vision_backend, &inputs)
            .map_err(map_exec_err);
        // Always release stage-scoped vision buffers before decoder runs.
        self.vision_backend.drain_and_release_ephemeral();

        let (out, rec) = res?;
        self.last_residency_modes.push(rec.winning_mode);
        self.last_step_downs += rec.step_downs;

        let pooler_bytes = out.outputs[&vis_graph.outputs[0]].clone();
        let deepstack_bytes: Vec<Vec<u8>> = vis_graph.outputs[1..]
            .iter()
            .map(|id| out.outputs[id].clone())
            .collect();
        Ok(VisionOutputBytes {
            pooler_bytes,
            deepstack_bytes,
            n_merged,
        })
    }

    /// Stage 1b: compute cached causal prefix K/V for one caption branch (cond or uncond).
    fn compute_prefix(
        &mut self,
        seq: &HiDreamSequence,
        vision: Option<&VisionOutputBytes>,
        hw_budget: &HardwareBudget,
    ) -> Result<CachedPrefix> {
        let cache_key = PrefixCacheKey::build(seq, vision);
        if let Some(cached) = self.lookup_prefix_cache(&cache_key) {
            return Ok(cached);
        }

        let cfg = self.config.clone();
        let d = cfg.text.hidden_size;
        let hd = cfg.text.head_dim;
        let half_hd = hd / 2;
        let prefix_len = seq.prefix_len;

        // Build full interleaved M-RoPE table and slice prefix vs denoise.
        let (cos_f32, sin_f32) = build_interleaved_mrope_cos_sin(&cfg.text, &seq.positions)?;
        let prefix_rope_elems = prefix_len * half_hd;
        let (cos_prefix, cos_denoise) = cos_f32.split_at(prefix_rope_elems);
        let (sin_prefix, sin_denoise) = sin_f32.split_at(prefix_rope_elems);
        let cos_prefix_bytes = encode_f32_slice(cos_prefix, DType::F32).map_err(map_author_err)?;
        let sin_prefix_bytes = encode_f32_slice(sin_prefix, DType::F32).map_err(map_author_err)?;
        let cos_denoise_bytes =
            encode_f32_slice(cos_denoise, DType::F32).map_err(map_author_err)?;
        let sin_denoise_bytes =
            encode_f32_slice(sin_denoise, DType::F32).map_err(map_author_err)?;

        // Host-side `embed_tokens` lookup (`0 B` GPU VRAM) + overwrite `<|image_pad|>` runs.
        let mut h_init_bytes = self.store.gather_embed_tokens(&seq.ids[..prefix_len])?;
        if let Some(vis) = vision {
            overwrite_vision_runs_bf16(&mut h_init_bytes, &vis.pooler_bytes, &seq.image_pad_runs, d)?;
        }

        let deepstack_count = vision.map_or(0, |v| v.deepstack_bytes.len());
        let prefix_graph = record_prefix_graph(
            &cfg,
            prefix_len,
            &seq.image_pad_runs,
            deepstack_count,
            DType::Bf16,
            self.store.as_ref(),
        )
        .map_err(map_author_err)?;
        let mut pref_budget = *hw_budget;
        pref_budget.steps = 1;
        let (ladder, hit) = self.get_or_compile_ladder(&prefix_graph, &pref_budget)?;
        self.last_plan_cache_hits += u64::from(hit);

        let mut p_inputs = BTreeMap::from([
            (prefix_graph.inputs[0], h_init_bytes),
            (prefix_graph.inputs[1], cos_prefix_bytes),
            (prefix_graph.inputs[2], sin_prefix_bytes),
        ]);
        if let Some(vis) = vision
            && !seq.image_pad_runs.is_empty()
        {
            for (i, ds) in vis.deepstack_bytes.iter().enumerate() {
                p_inputs.insert(prefix_graph.inputs[3 + i], ds.clone());
            }
        }

        let (p_out, p_rec) =
            self.execute_graph_with_step_down(&prefix_graph, &ladder, &p_inputs, false)?;
        self.last_residency_modes.push(p_rec.winning_mode);
        self.last_step_downs += p_rec.step_downs;

        let num_layers = cfg.text.num_hidden_layers;
        let mut k_layers = Vec::with_capacity(num_layers);
        let mut v_layers = Vec::with_capacity(num_layers);
        for idx in 0..num_layers {
            k_layers.push(p_out.outputs[&prefix_graph.outputs[2 * idx]].clone());
            v_layers.push(p_out.outputs[&prefix_graph.outputs[2 * idx + 1]].clone());
        }

        let entry = CachedPrefix {
            prefix_len,
            k_layers,
            v_layers,
            cos_denoise_bytes,
            sin_denoise_bytes,
        };
        self.insert_prefix_cache(cache_key, entry.clone());
        Ok(entry)
    }

    /// Execute end-to-end HiDream-O1 generation (`generate` or `generate_turbo`).
    pub fn generate(
        &mut self,
        params: &HiDreamO1GenerateParams,
        on_step: impl FnMut(usize, usize),
        is_cancelled: impl Fn() -> bool,
    ) -> Result<HiDreamO1GenerateOutput> {
        self.generate_with_taps(params, None, on_step, is_cancelled)
    }

    /// Execute end-to-end HiDream-O1 generation with optional [`HiDreamParityTaps`] capture (`cr-420`).
    pub fn generate_with_taps(
        &mut self,
        params: &HiDreamO1GenerateParams,
        mut parity_taps: Option<&mut HiDreamParityTaps>,
        mut on_step: impl FnMut(usize, usize),
        is_cancelled: impl Fn() -> bool,
    ) -> Result<HiDreamO1GenerateOutput> {
        self.last_residency_modes.clear();
        self.last_step_downs = 0;
        self.last_plan_cache_hits = 0;

        let cfg = self.config.clone();
        let patch = cfg.patch_size;
        let vis_step = cfg.vision.patch_size * cfg.vision.spatial_merge_size;

        // 1. Resolve output size, prepared references, and layout canvas (if any boxes).
        let layout = prepare_layout(
            &params.pictures,
            params.aspect_ratio,
            params.megapixels,
            params.explicit_size,
            patch as u32,
        )?;
        let (width, height) = (layout.width, layout.height);
        let rows = (height as usize) / patch;
        let cols = (width as usize) / patch;
        let n_target = rows * cols;
        let patch_dim = cfg.patch_dim();

        // 2. Resolve sampling recipe, CFG, and negative prompt.
        let (recipe, guidance, negative, interval) =
            Self::resolve_sampling(params, layout.has_boxes);

        // 3. Prepare condition images for the vision tower (only when references exist!).
        let has_refs = !layout.references.is_empty();
        if has_refs {
            self.store.ensure_vision_loaded()?;
        }

        let condition_images: Vec<RgbImage> = if has_refs {
            layout
                .references
                .iter()
                .map(|r| {
                    condition_image_with_side(
                        r,
                        layout.references.len(),
                        cfg.vision.condition_image_size,
                        vis_step,
                    )
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let vision_inputs = if has_refs {
            Some(preprocess_condition_images(&condition_images, &cfg.vision)?)
        } else {
            None
        };
        let cond_merged_grids: Vec<(usize, usize, usize)> = vision_inputs
            .as_ref()
            .map_or_else(Vec::new, |vi| vi.merged_grids.clone());
        let ref_patch_grids: Vec<(usize, usize)> = layout
            .references
            .iter()
            .map(|r| (r.height / patch, r.width / patch))
            .collect();

        let captions: Vec<&str> = match negative.as_deref() {
            Some(neg) => vec![params.prompt.as_str(), neg],
            None => vec![params.prompt.as_str()],
        };
        let sequences: Vec<HiDreamSequence> = captions
            .iter()
            .map(|cap| {
                build_sequence(
                    &self.tokenizer,
                    cap,
                    &cond_merged_grids,
                    &ref_patch_grids,
                    rows,
                    cols,
                )
            })
            .collect::<Result<Vec<_>>>()?;

        if is_cancelled() {
            return Ok(cancelled_output(width, height, params, layout.warnings));
        }

        let hw_budget = self.hw_budget;

        // 4. Stage 1a: Run stage-scoped Qwen3-VL vision tower ONCE (only when references exist!).
        let vision_out: Option<VisionOutputBytes> = if let Some(ref vi) = vision_inputs {
            match self.run_vision_stage(vi, &hw_budget) {
                Ok(v) => Some(v),
                Err(Error::Cancelled) => {
                    return Ok(cancelled_output(width, height, params, layout.warnings));
                }
                Err(e) => return Err(e),
            }
        } else {
            None
        };

        // 5. Stage 1b: Compute cached causal prefix K/V for cond (and uncond if CFG).
        let mut prefixes = Vec::with_capacity(sequences.len());
        for seq in &sequences {
            if is_cancelled() {
                return Ok(cancelled_output(width, height, params, layout.warnings));
            }
            match self.compute_prefix(seq, vision_out.as_ref(), &hw_budget) {
                Ok(p) => prefixes.push(p),
                Err(Error::Cancelled) => {
                    return Ok(cancelled_output(width, height, params, layout.warnings));
                }
                Err(e) => return Err(e),
            }
        }
        drop(vision_out);

        // 6. Pack reference patch rows once as BF16 `[1, N_refs, patch_dim]`.
        let n_refs: usize = ref_patch_grids.iter().map(|&(rh, rw)| rh * rw).sum();
        let refs_bf16_bytes: Option<Vec<u8>> = if n_refs > 0 {
            let mut ref_f32 = Vec::with_capacity(n_refs * patch_dim);
            for r in &layout.references {
                ref_f32.extend_from_slice(&rgb_image_to_patch_rows(r, patch)?);
            }
            Some(encode_f32_slice(&ref_f32, DType::Bf16).map_err(map_author_err)?)
        } else {
            None
        };

        // 7. Initial noise (scaled by `recipe.noise_scale()`); Flash steps continue this stream.
        let mut rng = noise_stream(params.seed);
        let scale = recipe.noise_scale();
        let init_chw: Vec<f32> = rng
            .randn_f32(3 * (height as usize) * (width as usize))
            .into_iter()
            .map(|v| v * scale)
            .collect();
        let init_rows_f32 = chw_to_patch_rows(&init_chw, height as usize, width as usize, patch)?;
        // Upstream casts initial noise to BF16 before step 0 (`z = to_rows(noise[0].to(bf16))`).
        let mut z_bf16_bytes: Vec<u8> = init_rows_f32
            .iter()
            .flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())
            .collect();
        let mut z_f32: Vec<f32> = z_bf16_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16_bits_to_f32(u16::from_le_bytes(b)))
            .collect();

        let mut sampler = HiDreamSampler::from_recipe(recipe);
        let timesteps: Vec<i64> = sampler.timesteps().to_vec();
        let total_steps = timesteps.len();
        let guided_steps = if interval {
            (HIDREAM_O1_GUIDED * (total_steps as f64)).round_ties_even() as usize
        } else {
            total_steps
        };

        let mut step_budget = hw_budget;
        step_budget.steps = total_steps.max(1);

        // Record one immutable `OpGraph` per prefix branch before the loop so plans & CUDA
        // graphs are reused across every denoising step with 0 B warm pinned weight movement!
        let mut branch_graphs = Vec::with_capacity(prefixes.len());
        for pref in &prefixes {
            branch_graphs.push(
                record_denoise_graph(
                    &cfg,
                    pref.prefix_len,
                    n_target,
                    n_refs,
                    DType::Bf16,
                    self.store.as_ref(),
                )
                .map_err(map_author_err)?,
            );
        }

        // 8. Stage 2: Denoising loop with cooperative `StepYieldGate` on every step.
        let yield_gate = self.yield_gate.clone();
        let cancel_token = self.cancel_token.clone();
        let _yield_loop_guard = yield_gate.as_ref().map(|g| g.enter_loop());
        let mut steps_executed = 0usize;

        for (step_idx, &step_t_int) in timesteps.iter().enumerate() {
            if is_cancelled() {
                return Ok(cancelled_output(width, height, params, layout.warnings));
            }

            let t_val = (step_t_int as f32) / 1000.0;
            let sigma = t_val.max(HIDREAM_O1_T_EPS);
            let t_model = 1.0 - t_val;
            let t_sin_bytes = sinusoidal_timestep_bf16(cfg.timestep_frequencies, t_model);

            let active_branches = if prefixes.len() == 2 && step_idx < guided_steps {
                2
            } else {
                1
            };

            let mut velocities: Vec<Vec<f32>> = Vec::with_capacity(active_branches);
            for branch in 0..active_branches {
                let pref = &prefixes[branch];
                let graph = &branch_graphs[branch];
                let (ladder, hit) = self.get_or_compile_ladder(graph, &step_budget)?;
                self.last_plan_cache_hits += u64::from(hit);

                let mut s_inputs = BTreeMap::from([
                    (graph.inputs[0], z_bf16_bytes.clone()),
                    (graph.inputs[1], t_sin_bytes.clone()),
                    (graph.inputs[2], pref.cos_denoise_bytes.clone()),
                    (graph.inputs[3], pref.sin_denoise_bytes.clone()),
                ]);
                let mut kv_start = 4usize;
                if let Some(ref ref_bytes) = refs_bf16_bytes {
                    s_inputs.insert(graph.inputs[4], ref_bytes.clone());
                    kv_start = 5;
                }
                for idx in 0..cfg.text.num_hidden_layers {
                    s_inputs.insert(graph.inputs[kv_start + 2 * idx], pref.k_layers[idx].clone());
                    s_inputs.insert(
                        graph.inputs[kv_start + 2 * idx + 1],
                        pref.v_layers[idx].clone(),
                    );
                }

                let (s_out, s_rec) =
                    match self.execute_graph_with_step_down(graph, &ladder, &s_inputs, true) {
                        Ok(pair) => pair,
                        Err(Error::Cancelled) => {
                            return Ok(cancelled_output(width, height, params, layout.warnings));
                        }
                        Err(e) => return Err(e),
                    };
                self.last_residency_modes.push(s_rec.winning_mode);
                self.last_step_downs += s_rec.step_downs;

                let x0_f32 = decode_f32_slice(&s_out.outputs[&graph.outputs[0]], DType::Bf16)
                    .map_err(map_author_err)?;
                let inv_sigma = 1.0 / sigma;
                let vel: Vec<f32> = x0_f32
                    .iter()
                    .zip(z_f32.iter())
                    .map(|(&x0_v, &z_v)| (x0_v - z_v) * inv_sigma)
                    .collect();
                velocities.push(vel);
            }

            // Named CFG blend (`CfgArgs`, never positional) & negated flow (`-velocity`) into sampler.
            let guided_vel: Vec<f32> = if velocities.len() == 2 {
                let mut blended = vec![0.0_f32; velocities[0].len()];
                cfg_blend_slice_f32(
                    CfgArgs {
                        cond: &velocities[0],
                        uncond: &velocities[1],
                        scale: guidance,
                    },
                    &mut blended,
                )?;
                blended
            } else {
                velocities.swap_remove(0)
            };
            if step_idx == 0
                && let Some(taps) = parity_taps.as_deref_mut()
            {
                taps.v_step0 = Some((vec![1, n_target, patch_dim], guided_vel.clone()));
            }
            let neg_flow: Vec<f32> = guided_vel.iter().map(|&v| -v).collect();

            let z_next_f32 = sampler.step(step_idx, &neg_flow, &z_f32, &mut rng)?;
            // Upstream casts `z` back to BF16 between steps.
            z_bf16_bytes.clear();
            z_bf16_bytes.reserve(z_next_f32.len() * 2);
            z_f32.clear();
            for &v in &z_next_f32 {
                let bits = f32_to_bf16_bits(v);
                z_bf16_bytes.extend_from_slice(&bits.to_le_bytes());
                z_f32.push(bf16_bits_to_f32(bits));
            }

            steps_executed += 1;
            on_step(step_idx + 1, total_steps);

            if let Some(ref gate) = yield_gate
                && step_idx + 1 < total_steps
            {
                gate.maybe_yield_at_step_boundary_with(
                    step_idx,
                    cancel_token.as_deref(),
                    &mut self.backend,
                    |b| {
                        b.drain_and_release_ephemeral();
                        Ok(0)
                    },
                    |_b| Ok(()),
                )?;
            }
        }
        drop(_yield_loop_guard);

        if let Some(taps) = parity_taps {
            taps.latent_final = Some((vec![1, n_target, patch_dim], z_f32.clone()));
        }

        // 9. Unpatch pixel-space output directly into RGB8 & PNG (no VAE!).
        let image = patch_rows_to_rgb_image(&z_f32, height as usize, width as usize, patch)?;
        let png_bytes = encode_png_rgb(&image.data, width, height)
            .map_err(|e| Error::Media(format!("encode_png_rgb: {e}")))?;

        Ok(HiDreamO1GenerateOutput {
            image,
            png_bytes,
            width,
            height,
            seed: params.seed,
            prompt: params.prompt.clone(),
            steps_executed,
            warnings: layout.warnings,
            cancelled: false,
        })
    }

    fn lookup_prefix_cache(&mut self, key: &PrefixCacheKey) -> Option<CachedPrefix> {
        let pos = self.prefix_cache.iter().position(|(k, _)| k == key)?;
        let entry = self.prefix_cache.remove(pos);
        let val = entry.1.clone();
        self.prefix_cache.push(entry);
        Some(val)
    }

    fn insert_prefix_cache(&mut self, key: PrefixCacheKey, val: CachedPrefix) {
        if let Some(pos) = self.prefix_cache.iter().position(|(k, _)| k == &key) {
            self.prefix_cache.remove(pos);
        }
        if self.prefix_cache.len() >= MAX_CACHED_PREFIX_ENTRIES {
            self.prefix_cache.remove(0);
        }
        self.prefix_cache.push((key, val));
    }

    fn get_or_compile_ladder(
        &mut self,
        graph: &OpGraph,
        hw_budget: &HardwareBudget,
    ) -> Result<(PlanLadder, bool)> {
        let key = (graph.fingerprint, hw_budget.effective_cap_bytes());
        if let Some(ladder) = self.plan_cache.get(&key) {
            return Ok((ladder.clone(), true));
        }
        let ladder = compile_plan_ladder(graph, self.backend.target(), hw_budget)
            .map_err(|e| Error::Schedule(e.to_string()))?;
        self.plan_cache.insert(key, ladder.clone());
        Ok((ladder, false))
    }

    fn execute_graph_with_step_down(
        &mut self,
        graph: &OpGraph,
        ladder: &PlanLadder,
        inputs: &BTreeMap<ValId, Vec<u8>>,
        allow_graph_capture: bool,
    ) -> Result<(ExecOutput, StepDownReceipt)> {
        if allow_graph_capture
            && self.backend.config().enable_cuda_graphs
            && self.backend.engine().is_cuda()
            && let Some(primary) = ladder.primary()
            && primary.residency_mode == ResidencyMode::FullResident
        {
            return match self
                .backend
                .execute_plan_with_graph_capture(graph, primary, inputs)
            {
                Ok(out) => Ok((
                    out,
                    StepDownReceipt {
                        winning_tier_index: 0,
                        winning_mode: primary.residency_mode,
                        step_downs: 0,
                        attempts: vec![StepDownAttempt {
                            tier_index: 0,
                            residency_mode: primary.residency_mode,
                            peak_total_vram_bytes: primary.peak_total_vram_bytes,
                            outcome: StepDownOutcome::Succeeded,
                        }],
                    },
                )),
                Err(oom @ ExecError::OutOfMemory { .. }) => {
                    self.backend.drain_and_release_ephemeral();
                    if ladder.plans.len() <= 1 {
                        return Err(map_exec_err(oom));
                    }
                    let remaining = PlanLadder {
                        plans: ladder.plans[1..].to_vec(),
                        ..ladder.clone()
                    };
                    let (out, mut sub) =
                        OomStepDownRunner::run(graph, &remaining, &mut self.backend, inputs)
                            .map_err(map_exec_err)?;
                    sub.winning_tier_index += 1;
                    sub.step_downs += 1;
                    Ok((out, sub))
                }
                Err(other) => {
                    self.backend.drain_and_release_ephemeral();
                    Err(map_exec_err(other))
                }
            };
        }
        OomStepDownRunner::run(graph, ladder, &mut self.backend, inputs).map_err(map_exec_err)
    }
}

// ============================================================================
// Pure Helpers
// ============================================================================

pub(crate) fn default_hw_budget(
    engine: &Engine,
    usable_hint: Option<u64>,
    cap_hint: Option<u64>,
) -> HardwareBudget {
    HardwareBudget {
        usable_vram_bytes: usable_hint
            .filter(|&b| b > 0)
            .or_else(|| engine.mem_info().map(|(_, total)| total))
            .unwrap_or(DEFAULT_FALLBACK_VRAM_BYTES),
        vram_cap_bytes: cap_hint,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 5.0,
    }
}

/// Overwrite contiguous `<|image_pad|>` runs in BF16 host buffer `h` (`[1, S, D]`) from
/// `vis` (`[N_vis, D]` BF16 bytes).
fn overwrite_vision_runs_bf16(
    h: &mut [u8],
    vis: &[u8],
    runs: &[(usize, usize)],
    hidden_size: usize,
) -> Result<()> {
    let row_bytes = hidden_size * 2;
    let total_run_len: usize = runs.iter().map(|&(_, len)| len).sum();
    if total_run_len * row_bytes != vis.len() {
        return Err(Error::Config(format!(
            "overwrite_vision_runs_bf16: image_pad bytes ({}) != vision bytes ({})",
            total_run_len * row_bytes,
            vis.len()
        )));
    }
    let mut src_off = 0usize;
    for &(dst_start, len) in runs {
        if len == 0 {
            continue;
        }
        let span = len * row_bytes;
        let dst_off = dst_start * row_bytes;
        if dst_off + span > h.len() {
            return Err(Error::Config(format!(
                "overwrite_vision_runs_bf16: run ({dst_start}, {len}) exceeds prefix length"
            )));
        }
        h[dst_off..dst_off + span].copy_from_slice(&vis[src_off..src_off + span]);
        src_off += span;
    }
    Ok(())
}

fn is_unit_norm_weight(key: &str) -> bool {
    key.ends_with(".norm.weight")
        || key.ends_with(".norm1.weight")
        || key.ends_with(".norm2.weight")
        || key.ends_with(".q_norm.weight")
        || key.ends_with(".k_norm.weight")
        || key.ends_with(".input_layernorm.weight")
        || key.ends_with(".post_attention_layernorm.weight")
}

fn cozy_to_dtype(dt: &CozyDtype) -> DType {
    match dt {
        CozyDtype::F32 => DType::F32,
        CozyDtype::F16 => DType::Fp16,
        _ => DType::Bf16,
    }
}

fn tensor_src_dtype(t: &tensorfs::format::Tensor) -> DType {
    match &t.body {
        Body::Data(_) => cozy_to_dtype(&t.dtype),
        // `Checkpoint::read` decodes `Body::Encoded` tensors directly to dense BF16.
        Body::Encoded { .. } => DType::Bf16,
    }
}

fn convert_bytes_to_bf16(raw: Vec<u8>, src_dt: DType) -> Result<Vec<u8>> {
    if src_dt == DType::Bf16 {
        return Ok(raw);
    }
    let vals = decode_f32_slice(&raw, src_dt).map_err(map_author_err)?;
    encode_f32_slice(&vals, DType::Bf16).map_err(map_author_err)
}

fn map_exec_err(err: ExecError) -> Error {
    match err {
        ExecError::OutOfMemory {
            location,
            requested_bytes,
            available_bytes,
        } => Error::OutOfMemory(format!(
            "{location}: requested {requested_bytes} B > available {available_bytes} B"
        )),
        ExecError::LadderExhausted {
            attempted,
            last_error,
        } => Error::OutOfMemory(format!(
            "all {attempted} plan ladder tiers exhausted: {last_error}"
        )),
        ExecError::Backend { context, .. } if context == CANCELLED_DURING_H2D_CONTEXT => {
            Error::Cancelled
        }
        other => Error::Runtime(other.to_string()),
    }
}

fn map_author_err(err: AuthorError) -> Error {
    match err {
        AuthorError::Cancelled => Error::Cancelled,
        AuthorError::Strassen(e) => e,
        AuthorError::Exec(e) => map_exec_err(e),
        other => Error::Config(other.to_string()),
    }
}

fn cancelled_output(
    width: u32,
    height: u32,
    params: &HiDreamO1GenerateParams,
    warnings: Vec<String>,
) -> HiDreamO1GenerateOutput {
    HiDreamO1GenerateOutput {
        image: RgbImage {
            width: 0,
            height: 0,
            data: Vec::new(),
        },
        png_bytes: Vec::new(),
        width,
        height,
        seed: params.seed,
        prompt: params.prompt.clone(),
        steps_executed: 0,
        warnings,
        cancelled: true,
    }
}

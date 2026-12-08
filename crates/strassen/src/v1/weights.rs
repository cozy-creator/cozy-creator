//! Declarative weight loading, single-source-of-truth manifests, and automatic
//! `StreamedBlocks<B>` scheduling (`strassen::v1::weights`).
//!
//! Replaces hand-duplicated `expected_tensors()` / `block_groups()` manifests in model
//! `lib.rs` files and hides 100% of `varena` region packing, streaming policy selection,
//! and cancellation polling behind a safe, zero-unsafe API.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Deref;
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use tensorfs::format::Header;

use crate::graph::{VmmBudget, recommended_varena_lookahead_depth};
use crate::kernels::QuantLane;
use crate::models::{BlockGroupKind, BlockGroupSpec, ExpectedTensor};
use crate::v1::adapter::{QuantPolicy, canonicalize_module_key};
use crate::v1::ctx::{DEFAULT_VRAM_BUDGET_BYTES, StepCtx};
use crate::v1::graph::{GraphKey, StepGraph};
use crate::v1::tensor::{DType, DimVec, IntoShape, Tensor, WeightSlice};
use crate::weights::{align_up_256, quant_lane_from_tensor};
use crate::{Error, Result};

/// Automatic residency / streaming mode chosen for a [`StreamedBlocks`] sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum StreamingPolicy {
    /// All blocks fit simultaneously in the VRAM streaming window (zero evictions per step).
    FullResident,
    /// Adjacent blocks overlap via double-buffered async prefetch/eviction.
    DoubleBuffered,
    /// Tight VRAM window (or large blocks under `<= 6.25 GiB` cap): strict single-slot demand
    /// streaming (prefetch -> execute -> evict).
    SingleSlot,
}

/// Automatically select [`StreamingPolicy`] from VRAM capacity, pinned + activation footprint,
/// and per-block aligned byte sizes.
pub fn select_streaming_policy(
    vram_budget_bytes: u64,
    pinned_bytes: u64,
    activation_bytes: u64,
    block_bytes: &[u64],
) -> Result<StreamingPolicy> {
    let budget = VmmBudget::new(vram_budget_bytes, pinned_bytes, activation_bytes)?;
    if block_bytes.is_empty() {
        return Ok(StreamingPolicy::FullResident);
    }
    let max_block = block_bytes.iter().copied().max().unwrap_or(0);
    if max_block > budget.stream_window_bytes {
        return Err(Error::Schedule(format!(
            "largest block ({max_block} B) exceeds available VRAM stream window ({} B)",
            budget.stream_window_bytes
        )));
    }
    let total_blocks = block_bytes
        .iter()
        .try_fold(0u64, |acc, &b| acc.checked_add(b))
        .ok_or_else(|| Error::Schedule("total block byte size overflow".into()))?;
    if total_blocks <= budget.stream_window_bytes {
        return Ok(StreamingPolicy::FullResident);
    }
    let max_pair = block_bytes
        .windows(2)
        .map(|w| w[0].saturating_add(w[1]))
        .max()
        .unwrap_or(max_block);
    let lookahead = recommended_varena_lookahead_depth(Some(vram_budget_bytes), max_block);
    if max_pair <= budget.stream_window_bytes && lookahead >= 2 {
        Ok(StreamingPolicy::DoubleBuffered)
    } else {
        Ok(StreamingPolicy::SingleSlot)
    }
}

/// 2D convolution configuration (`#[non_exhaustive]` for SemVer safety).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Conv2dConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    pub kernel: (usize, usize),
    pub stride: (usize, usize),
    pub padding: (usize, usize),
    pub dilation: (usize, usize),
    pub groups: usize,
    pub bias: bool,
}

impl Conv2dConfig {
    pub fn new(in_channels: usize, out_channels: usize, kernel: (usize, usize)) -> Self {
        Self {
            in_channels,
            out_channels,
            kernel,
            stride: (1, 1),
            padding: (0, 0),
            dilation: (1, 1),
            groups: 1,
            bias: true,
        }
    }

    pub fn with_stride(mut self, stride: (usize, usize)) -> Self {
        self.stride = stride;
        self
    }

    pub fn with_padding(mut self, padding: (usize, usize)) -> Self {
        self.padding = padding;
        self
    }

    pub fn with_dilation(mut self, dilation: (usize, usize)) -> Self {
        self.dilation = dilation;
        self
    }

    pub fn with_groups(mut self, groups: usize) -> Self {
        self.groups = groups;
        self
    }

    pub fn with_bias(mut self, bias: bool) -> Self {
        self.bias = bias;
        self
    }
}

/// Temporal + spatial padding mode for 3D video convolutions (causal or symmetric).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum CausalPad3d {
    Symmetric {
        pad_t: usize,
        pad_h: usize,
        pad_w: usize,
    },
    Causal {
        pad_t_left: usize,
        pad_h: usize,
        pad_w: usize,
    },
}

/// 3D video convolution configuration (`#[non_exhaustive]` for SemVer safety).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Conv3dConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    pub kernel: (usize, usize, usize),
    pub stride: (usize, usize, usize),
    pub padding: CausalPad3d,
    pub bias: bool,
}

impl Conv3dConfig {
    pub fn causal(
        in_channels: usize,
        out_channels: usize,
        kernel: (usize, usize, usize),
        pad_t_left: usize,
        pad_h: usize,
        pad_w: usize,
    ) -> Self {
        Self {
            in_channels,
            out_channels,
            kernel,
            stride: (1, 1, 1),
            padding: CausalPad3d::Causal {
                pad_t_left,
                pad_h,
                pad_w,
            },
            bias: true,
        }
    }

    pub fn symmetric(
        in_channels: usize,
        out_channels: usize,
        kernel: (usize, usize, usize),
        padding: (usize, usize, usize),
    ) -> Self {
        Self {
            in_channels,
            out_channels,
            kernel,
            stride: (1, 1, 1),
            padding: CausalPad3d::Symmetric {
                pad_t: padding.0,
                pad_h: padding.1,
                pad_w: padding.2,
            },
            bias: true,
        }
    }

    pub fn with_stride(mut self, stride: (usize, usize, usize)) -> Self {
        self.stride = stride;
        self
    }

    pub fn with_bias(mut self, bias: bool) -> Self {
        self.bias = bias;
        self
    }
}

/// Metadata-validated checkpoint specification (built from a `cozytensors/1` [`Header`]
/// or explicit key inventory).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointSpec {
    pub component: String,
    pub available_keys: BTreeSet<String>,
    pub tensor_lanes: BTreeMap<String, QuantLane>,
}

impl CheckpointSpec {
    /// Extract a `CheckpointSpec` from a parsed `tensorfs::format::Header` for `component`.
    pub fn from_header(header: &Header, component: impl Into<String>) -> Result<Self> {
        let component = component.into();
        let comp = header.component(&component).ok_or_else(|| {
            Error::Weights(format!("checkpoint header missing component {component:?}"))
        })?;
        let mut available_keys = BTreeSet::new();
        let mut tensor_lanes = BTreeMap::new();
        for t in &comp.tensors {
            let lane = quant_lane_from_tensor(t)?;
            available_keys.insert(t.key.clone());
            tensor_lanes.insert(t.key.clone(), lane);
        }
        Ok(Self {
            component,
            available_keys,
            tensor_lanes,
        })
    }

    /// Build a `CheckpointSpec` from an explicit set of available keys (defaulting to BF16).
    pub fn from_keys(component: impl Into<String>, keys: impl IntoIterator<Item = String>) -> Self {
        let mut available_keys = BTreeSet::new();
        let mut tensor_lanes = BTreeMap::new();
        for k in keys {
            tensor_lanes.insert(k.clone(), QuantLane::Bf16);
            available_keys.insert(k);
        }
        Self {
            component: component.into(),
            available_keys,
            tensor_lanes,
        }
    }

    pub fn with_lane(mut self, key: impl Into<String>, lane: QuantLane) -> Self {
        let key = key.into();
        self.available_keys.insert(key.clone());
        self.tensor_lanes.insert(key, lane);
        self
    }

    pub fn contains_key(&self, key: &str) -> bool {
        self.available_keys.contains(key)
    }

    pub fn lane_for(&self, key: &str) -> QuantLane {
        self.tensor_lanes
            .get(key)
            .copied()
            .unwrap_or(QuantLane::Bf16)
    }
}

/// One declared weight entry emitted by [`WeightLoader`] (Single Source of Truth).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpectedWeight {
    pub key: String,
    pub shape: DimVec,
    pub dtype: DType,
    pub quantizable: bool,
    pub optional: bool,
    pub group: String,
    pub sub_phase: Option<String>,
    pub logical_bytes: u64,
    pub lora_target: Option<String>,
}

/// One logical weight group (either pinned shared or one streamed block) emitted by
/// [`WeightLoader::pinned_group`] / [`WeightLoader::streamed_blocks`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockGroupManifest {
    pub name: String,
    pub kind: BlockGroupKind,
    pub weights: Vec<String>,
    pub sub_phases: Vec<String>,
    pub logical_bytes: u64,
    pub aligned_bytes: u64,
}

/// Complete single-source-of-truth manifest collected during a [`WeightLoader`] run.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightManifest {
    pub weights: Vec<ExpectedWeight>,
    pub groups: Vec<BlockGroupManifest>,
}

impl WeightManifest {
    /// Convert into legacy [`ExpectedTensor`] entries for `inspect_checkpoint` interop.
    pub fn to_expected_tensors(&self) -> Vec<ExpectedTensor> {
        self.weights
            .iter()
            .map(|w| ExpectedTensor {
                key: w.key.clone(),
                shape: w.shape.to_u64_vec(),
                quantizable: w.quantizable,
                optional: w.optional,
            })
            .collect()
    }

    /// Convert into legacy [`BlockGroupSpec`] entries for `DitArchitecture` interop.
    pub fn to_block_group_specs(&self) -> Vec<BlockGroupSpec> {
        self.groups
            .iter()
            .map(|g| BlockGroupSpec {
                name: g.name.clone(),
                kind: g.kind,
                tensor_keys: g.weights.clone(),
            })
            .collect()
    }

    /// Total aligned bytes of all pinned shared groups.
    pub fn pinned_bytes(&self) -> u64 {
        self.groups
            .iter()
            .filter(|g| g.kind == BlockGroupKind::PinnedShared)
            .map(|g| g.aligned_bytes)
            .sum()
    }

    /// Largest aligned byte size among streamed blocks.
    pub fn max_block_bytes(&self) -> u64 {
        self.groups
            .iter()
            .filter(|g| g.kind == BlockGroupKind::StreamedBlock)
            .map(|g| g.aligned_bytes)
            .max()
            .unwrap_or(0)
    }

    /// Total logical bytes across every declared weight.
    pub fn total_logical_bytes(&self) -> u64 {
        self.weights.iter().map(|w| w.logical_bytes).sum()
    }
}

/// Safe handle to a declared model weight tensor (no raw pointers).
#[derive(Debug, Clone)]
pub struct WeightTensor {
    pub key: String,
    pub group: String,
    pub sub_phase: Option<String>,
    pub shape: DimVec,
    pub dtype: DType,
    pub quantizable: bool,
    pub lane: QuantLane,
    tensor: Tensor,
}

impl WeightTensor {
    /// Underlying safe [`Tensor`] handle backed by [`crate::v1::tensor::StorageRef::Weight`].
    #[inline]
    pub fn as_tensor(&self) -> &Tensor {
        &self.tensor
    }
}

/// Declaratively loaded linear layer weight bundle (consumed by `nn::Linear`).
#[derive(Debug, Clone)]
pub struct LinearWeights {
    pub weight: WeightTensor,
    pub bias: Option<WeightTensor>,
    pub in_features: usize,
    pub out_features: usize,
    pub quantizable: bool,
    pub lora_target: String,
}

/// Declaratively loaded 2D convolution weight bundle.
#[derive(Debug, Clone)]
pub struct Conv2dWeights {
    pub weight: WeightTensor,
    pub bias: Option<WeightTensor>,
    pub config: Conv2dConfig,
    pub lora_target: String,
}

/// Declaratively loaded 3D convolution weight bundle.
#[derive(Debug, Clone)]
pub struct Conv3dWeights {
    pub weight: WeightTensor,
    pub bias: Option<WeightTensor>,
    pub config: Conv3dConfig,
    pub lora_target: String,
}

/// Declaratively loaded RMSNorm weight bundle.
#[derive(Debug, Clone)]
pub struct RmsNormWeights {
    pub weight: WeightTensor,
    pub dim: usize,
    pub eps: f32,
}

/// Declaratively loaded LayerNorm weight bundle.
#[derive(Debug, Clone)]
pub struct LayerNormWeights {
    pub weight: Option<WeightTensor>,
    pub bias: Option<WeightTensor>,
    pub dim: usize,
    pub eps: f32,
    pub affine: bool,
}

/// Declaratively loaded GroupNorm weight bundle.
#[derive(Debug, Clone)]
pub struct GroupNormWeights {
    pub weight: WeightTensor,
    pub bias: WeightTensor,
    pub groups: usize,
    pub channels: usize,
    pub eps: f32,
}

/// Wrapper for a pinned shared module loaded via [`WeightLoader::pinned_group`].
#[derive(Debug, Clone)]
pub struct PinnedModule<M> {
    pub manifest: BlockGroupManifest,
    inner: M,
}

impl<M> PinnedModule<M> {
    pub fn into_inner(self) -> M {
        self.inner
    }
}

impl<M> Deref for PinnedModule<M> {
    type Target = M;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

/// Wrapper for sub-block phased weights loaded via [`WeightLoader::sub_phase`] (e.g., MiniMax-H3
/// `adaln` / `attn` / `ffn` phases for 6 GiB streaming).
#[derive(Debug, Clone)]
pub struct PhasedWeight<T> {
    pub phase_name: String,
    pub logical_bytes: u64,
    pub aligned_bytes: u64,
    inner: T,
}

impl<T> PhasedWeight<T> {
    pub fn into_inner(self) -> T {
        self.inner
    }
}

impl<T> Deref for PhasedWeight<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

/// Operating mode of a [`WeightLoader`].
#[derive(Debug, Clone)]
enum LoaderMode {
    Manifest,
    Synthetic {
        lane: QuantLane,
        seed: u64,
    },
    Checkpoint {
        spec: Arc<CheckpointSpec>,
        policy: QuantPolicy,
    },
}

#[derive(Debug)]
struct ActiveGroup {
    name: String,
    kind: BlockGroupKind,
    weights: Vec<String>,
    sub_phases: Vec<String>,
    logical_bytes: u64,
    aligned_bytes: u64,
}

#[derive(Debug)]
struct LoaderState {
    mode: LoaderMode,
    vram_budget_bytes: u64,
    activation_budget_bytes: u64,
    weights: Vec<ExpectedWeight>,
    groups: Vec<BlockGroupManifest>,
    active_group: Option<ActiveGroup>,
    active_sub_phase: Option<(String, u64, u64)>,
}

/// Declarative checkpoint / synthetic / manifest dry-run weight loader.
///
/// Cloning or calling [`WeightLoader::pp`] shares the underlying manifest state so every
/// declared weight and block group is recorded automatically in declaration order.
#[derive(Debug, Clone)]
pub struct WeightLoader {
    prefix: String,
    state: Arc<Mutex<LoaderState>>,
}

impl WeightLoader {
    /// Dry-run manifest mode: builds [`ExpectedWeight`] and [`BlockGroupManifest`] without
    /// touching disk or GPU.
    pub fn manifest() -> Self {
        Self::with_mode(LoaderMode::Manifest)
    }

    /// Deterministic synthetic weight mode (for offline testing and benchmarking).
    pub fn synthetic(lane: QuantLane, seed: u64) -> Self {
        Self::with_mode(LoaderMode::Synthetic { lane, seed })
    }

    /// Checkpoint-backed mode validating presence of required keys and resolving optional keys.
    pub fn from_checkpoint(checkpoint: CheckpointSpec, policy: QuantPolicy) -> Self {
        Self::with_mode(LoaderMode::Checkpoint {
            spec: Arc::new(checkpoint),
            policy,
        })
    }

    fn with_mode(mode: LoaderMode) -> Self {
        Self {
            prefix: String::new(),
            state: Arc::new(Mutex::new(LoaderState {
                mode,
                vram_budget_bytes: DEFAULT_VRAM_BUDGET_BYTES,
                activation_budget_bytes: 512 * 1024 * 1024,
                weights: Vec::new(),
                groups: Vec::new(),
                active_group: None,
                active_sub_phase: None,
            })),
        }
    }

    /// Configure the VRAM budget and activation estimate used by [`Self::streamed_blocks`]
    /// to auto-select [`StreamingPolicy`].
    pub fn with_vram_budget(self, vram_budget_bytes: u64, activation_budget_bytes: u64) -> Self {
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.vram_budget_bytes = vram_budget_bytes;
            st.activation_budget_bytes = activation_budget_bytes;
        }
        self
    }

    /// Return the synthetic seed if in synthetic mode.
    pub fn synthetic_seed(&self) -> Option<u64> {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        match st.mode {
            LoaderMode::Synthetic { seed, .. } => Some(seed),
            _ => None,
        }
    }

    /// Current dotted prefix path.
    #[inline]
    pub fn prefix(&self) -> &str {
        &self.prefix
    }

    /// Derive a child loader with `.prefix` appended (Candle `VarBuilder::pp` style).
    pub fn pp(&self, segment: impl AsRef<str>) -> Self {
        let seg = segment.as_ref().trim_matches('.');
        let prefix = if seg.is_empty() {
            self.prefix.clone()
        } else if self.prefix.is_empty() {
            seg.to_owned()
        } else {
            format!("{}.{seg}", self.prefix)
        };
        Self {
            prefix,
            state: Arc::clone(&self.state),
        }
    }

    fn full_key(&self, name: &str) -> String {
        let name = name.trim_matches('.');
        if self.prefix.is_empty() {
            name.to_owned()
        } else if name.is_empty() {
            self.prefix.clone()
        } else {
            format!("{}.{name}", self.prefix)
        }
    }

    fn register_tensor(
        &self,
        key: String,
        shape: DimVec,
        dtype: DType,
        quantizable: bool,
        optional: bool,
        lora_target: Option<String>,
    ) -> Result<WeightTensor> {
        let logical_bytes = shape.byte_len(dtype)? as u64;
        let aligned_part = align_up_256(logical_bytes);

        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let lane = match &st.mode {
            LoaderMode::Manifest => QuantLane::Bf16,
            LoaderMode::Synthetic { lane, .. } => {
                if quantizable {
                    *lane
                } else {
                    QuantLane::Bf16
                }
            }
            LoaderMode::Checkpoint { spec, policy } => {
                if !optional && !spec.contains_key(&key) {
                    return Err(Error::Weights(format!(
                        "checkpoint component {:?} is missing required weight {key:?}",
                        spec.component
                    )));
                }
                let stored = spec.lane_for(&key);
                if quantizable {
                    policy.resolve_lane(&key, stored, crate::kernels::SmArch::Sm89)
                } else {
                    QuantLane::Bf16
                }
            }
        };

        let (group_name, region_offset) = if let Some(ref mut grp) = st.active_group {
            let off = grp.aligned_bytes as usize;
            grp.weights.push(key.clone());
            grp.logical_bytes = grp.logical_bytes.saturating_add(logical_bytes);
            grp.aligned_bytes = grp.aligned_bytes.saturating_add(aligned_part);
            (grp.name.clone(), off)
        } else {
            ("ungrouped".to_owned(), 0usize)
        };

        let sub_phase_name = if let Some((ref name, ref mut lb, ref mut ab)) = st.active_sub_phase {
            *lb = lb.saturating_add(logical_bytes);
            *ab = ab.saturating_add(aligned_part);
            Some(name.clone())
        } else {
            None
        };

        st.weights.push(ExpectedWeight {
            key: key.clone(),
            shape,
            dtype,
            quantizable,
            optional,
            group: group_name.clone(),
            sub_phase: sub_phase_name.clone(),
            logical_bytes,
            lora_target,
        });

        let slice = WeightSlice {
            group: group_name.clone(),
            key: key.clone(),
            byte_offset: region_offset,
            byte_len: logical_bytes as usize,
        };
        let tensor = Tensor::from_weight(slice, shape, dtype)?;
        Ok(WeightTensor {
            key,
            group: group_name,
            sub_phase: sub_phase_name,
            shape,
            dtype,
            quantizable,
            lane,
            tensor,
        })
    }

    fn key_present_for_optional(&self, key: &str) -> bool {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        match &st.mode {
            LoaderMode::Manifest | LoaderMode::Synthetic { .. } => true,
            LoaderMode::Checkpoint { spec, .. } => spec.contains_key(key),
        }
    }

    /// Declare a quantizable bias-free linear projection `<prefix>.<name>.weight` `[out_features, in_features]`.
    pub fn linear(
        &self,
        name: &str,
        in_features: usize,
        out_features: usize,
    ) -> Result<LinearWeights> {
        self.build_linear(name, in_features, out_features, false, true, false)
    }

    /// Declare a quantizable linear projection with bias (`weight` + `bias`).
    pub fn linear_bias(
        &self,
        name: &str,
        in_features: usize,
        out_features: usize,
    ) -> Result<LinearWeights> {
        self.build_linear(name, in_features, out_features, true, true, false)
    }

    /// Declare a non-quantizable (always BF16/FP16) linear projection.
    pub fn linear_no_quant(
        &self,
        name: &str,
        in_features: usize,
        out_features: usize,
    ) -> Result<LinearWeights> {
        self.build_linear(name, in_features, out_features, false, false, false)
    }

    /// Declare an optional linear projection (absent on some variants, e.g. `guidance_embedder`
    /// on FLUX.2 Klein).
    pub fn optional_linear(
        &self,
        name: &str,
        in_features: usize,
        out_features: usize,
    ) -> Result<Option<LinearWeights>> {
        let module_path = self.full_key(name);
        let weight_key = format!("{module_path}.weight");
        if !self.key_present_for_optional(&weight_key) {
            return Ok(None);
        }
        Ok(Some(self.build_linear(
            name,
            in_features,
            out_features,
            false,
            true,
            true,
        )?))
    }

    fn build_linear(
        &self,
        name: &str,
        in_features: usize,
        out_features: usize,
        has_bias: bool,
        quantizable: bool,
        optional: bool,
    ) -> Result<LinearWeights> {
        let module_path = self.full_key(name);
        let lora_target = canonicalize_module_key(&module_path);
        let weight = self.register_tensor(
            format!("{module_path}.weight"),
            DimVec::from_slice(&[out_features, in_features])?,
            DType::Bf16,
            quantizable,
            optional,
            Some(lora_target.clone()),
        )?;
        let bias = if has_bias {
            Some(self.register_tensor(
                format!("{module_path}.bias"),
                DimVec::from_slice(&[out_features])?,
                DType::Bf16,
                false,
                optional,
                None,
            )?)
        } else {
            None
        };
        Ok(LinearWeights {
            weight,
            bias,
            in_features,
            out_features,
            quantizable,
            lora_target,
        })
    }

    /// Declare a 2D convolution layer (`weight` `[out_c, in_c / groups, kh, kw]` + optional `bias`).
    pub fn conv2d(&self, name: &str, cfg: Conv2dConfig) -> Result<Conv2dWeights> {
        if cfg.groups == 0 || !cfg.in_channels.is_multiple_of(cfg.groups) {
            return Err(Error::Config(format!(
                "conv2d {name:?}: in_channels {} must be divisible by groups {}",
                cfg.in_channels, cfg.groups
            )));
        }
        let module_path = self.full_key(name);
        let lora_target = canonicalize_module_key(&module_path);
        let shape = DimVec::from_slice(&[
            cfg.out_channels,
            cfg.in_channels / cfg.groups,
            cfg.kernel.0,
            cfg.kernel.1,
        ])?;
        let weight = self.register_tensor(
            format!("{module_path}.weight"),
            shape,
            DType::Bf16,
            false,
            false,
            Some(lora_target.clone()),
        )?;
        let bias = if cfg.bias {
            Some(self.register_tensor(
                format!("{module_path}.bias"),
                DimVec::from_slice(&[cfg.out_channels])?,
                DType::Bf16,
                false,
                false,
                None,
            )?)
        } else {
            None
        };
        Ok(Conv2dWeights {
            weight,
            bias,
            config: cfg,
            lora_target,
        })
    }

    /// Declare a 3D video convolution layer (`weight` `[out_c, in_c, kt, kh, kw]` + optional `bias`).
    pub fn conv3d(&self, name: &str, cfg: Conv3dConfig) -> Result<Conv3dWeights> {
        let module_path = self.full_key(name);
        let lora_target = canonicalize_module_key(&module_path);
        let shape = DimVec::from_slice(&[
            cfg.out_channels,
            cfg.in_channels,
            cfg.kernel.0,
            cfg.kernel.1,
            cfg.kernel.2,
        ])?;
        let weight = self.register_tensor(
            format!("{module_path}.weight"),
            shape,
            DType::Bf16,
            false,
            false,
            Some(lora_target.clone()),
        )?;
        let bias = if cfg.bias {
            Some(self.register_tensor(
                format!("{module_path}.bias"),
                DimVec::from_slice(&[cfg.out_channels])?,
                DType::Bf16,
                false,
                false,
                None,
            )?)
        } else {
            None
        };
        Ok(Conv3dWeights {
            weight,
            bias,
            config: cfg,
            lora_target,
        })
    }

    /// Declare an RMSNorm weight `[dim]`.
    pub fn rms_norm(&self, name: &str, dim: usize, eps: f32) -> Result<RmsNormWeights> {
        let module_path = self.full_key(name);
        let weight = self.register_tensor(
            format!("{module_path}.weight"),
            DimVec::from_slice(&[dim])?,
            DType::Bf16,
            false,
            false,
            None,
        )?;
        Ok(RmsNormWeights { weight, dim, eps })
    }

    /// Declare a LayerNorm (with optional affine `weight` + `bias` of shape `[dim]`).
    pub fn layer_norm(
        &self,
        name: &str,
        dim: usize,
        eps: f32,
        affine: bool,
    ) -> Result<LayerNormWeights> {
        let module_path = self.full_key(name);
        let (weight, bias) = if affine {
            let w = self.register_tensor(
                format!("{module_path}.weight"),
                DimVec::from_slice(&[dim])?,
                DType::Bf16,
                false,
                false,
                None,
            )?;
            let b = self.register_tensor(
                format!("{module_path}.bias"),
                DimVec::from_slice(&[dim])?,
                DType::Bf16,
                false,
                false,
                None,
            )?;
            (Some(w), Some(b))
        } else {
            (None, None)
        };
        Ok(LayerNormWeights {
            weight,
            bias,
            dim,
            eps,
            affine,
        })
    }

    /// Declare a GroupNorm (`weight` + `bias` of shape `[channels]`).
    pub fn group_norm(
        &self,
        name: &str,
        groups: usize,
        channels: usize,
        eps: f32,
    ) -> Result<GroupNormWeights> {
        if groups == 0 || !channels.is_multiple_of(groups) {
            return Err(Error::Config(format!(
                "group_norm {name:?}: channels {channels} must be divisible by groups {groups}"
            )));
        }
        let module_path = self.full_key(name);
        let weight = self.register_tensor(
            format!("{module_path}.weight"),
            DimVec::from_slice(&[channels])?,
            DType::Bf16,
            false,
            false,
            None,
        )?;
        let bias = self.register_tensor(
            format!("{module_path}.bias"),
            DimVec::from_slice(&[channels])?,
            DType::Bf16,
            false,
            false,
            None,
        )?;
        Ok(GroupNormWeights {
            weight,
            bias,
            groups,
            channels,
            eps,
        })
    }

    /// Declare a raw parameter tensor at `<prefix>.<name>`.
    pub fn tensor(&self, name: &str, shape: impl IntoShape) -> Result<WeightTensor> {
        let key = self.full_key(name);
        let shape = shape.into_shape()?;
        self.register_tensor(key, shape, DType::Bf16, false, false, None)
    }

    /// Define a pinned shared weight group (embedders, shared modulations, final norm/proj).
    pub fn pinned_group<M>(
        &self,
        name: &str,
        build: impl FnOnce(&WeightLoader) -> Result<M>,
    ) -> Result<PinnedModule<M>> {
        self.begin_group(name, BlockGroupKind::PinnedShared)?;
        let res = build(self);
        let manifest = self.end_group()?;
        Ok(PinnedModule {
            manifest,
            inner: res?,
        })
    }

    /// Define a sub-block phase group (e.g. MiniMax-H3 `adaln` / `attn` / `ffn`) for extreme
    /// 6 GiB streaming when one full transformer block exceeds the streaming window.
    pub fn sub_phase<T>(
        &self,
        phase_name: &str,
        build: impl FnOnce(&WeightLoader) -> Result<T>,
    ) -> Result<PhasedWeight<T>> {
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.active_sub_phase.is_some() {
                return Err(Error::Config(format!(
                    "nested sub_phase {phase_name:?} is not supported"
                )));
            }
            if let Some(ref mut grp) = st.active_group
                && !grp.sub_phases.iter().any(|p| p == phase_name)
            {
                grp.sub_phases.push(phase_name.to_owned());
            }
            st.active_sub_phase = Some((phase_name.to_owned(), 0, 0));
        }
        let res = build(self);
        let (logical_bytes, aligned_bytes) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            match st.active_sub_phase.take() {
                Some((_, lb, ab)) => (lb, ab),
                None => (0, 0),
            }
        };
        Ok(PhasedWeight {
            phase_name: phase_name.to_owned(),
            logical_bytes,
            aligned_bytes,
            inner: res?,
        })
    }

    /// Define a streamed sequence of transformer/UNet blocks.
    ///
    /// Records each block's 256B-aligned [`BlockGroupManifest`] and automatically selects
    /// [`StreamingPolicy`] (`FullResident` vs `DoubleBuffered` vs `SingleSlot`) based on the
    /// configured VRAM budget, pinned weight footprint, and block byte sizes.
    pub fn streamed_blocks<B>(
        &self,
        count: usize,
        name_fn: impl Fn(usize) -> String,
        build: impl Fn(usize, &WeightLoader) -> Result<B>,
    ) -> Result<StreamedBlocks<B>> {
        let mut blocks = Vec::with_capacity(count);
        let mut manifests = Vec::with_capacity(count);
        for idx in 0..count {
            let group_name = name_fn(idx);
            self.begin_group(&group_name, BlockGroupKind::StreamedBlock)?;
            let block_res = build(idx, self);
            let manifest = self.end_group()?;
            blocks.push(block_res?);
            manifests.push(manifest);
        }

        let (vram_budget, activation_budget, pinned_bytes) = {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let pinned: u64 = st
                .groups
                .iter()
                .filter(|g| g.kind == BlockGroupKind::PinnedShared)
                .map(|g| g.aligned_bytes)
                .sum();
            (st.vram_budget_bytes, st.activation_budget_bytes, pinned)
        };
        let block_sizes: Vec<u64> = manifests.iter().map(|m| m.aligned_bytes).collect();
        let policy =
            select_streaming_policy(vram_budget, pinned_bytes, activation_budget, &block_sizes)
                .unwrap_or(StreamingPolicy::SingleSlot);

        Ok(StreamedBlocks {
            blocks,
            manifests,
            policy,
            total_runs: 0,
        })
    }

    /// Snapshot the complete single-source-of-truth [`WeightManifest`] collected so far.
    pub fn finish_manifest(&self) -> WeightManifest {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        WeightManifest {
            weights: st.weights.clone(),
            groups: st.groups.clone(),
        }
    }

    fn begin_group(&self, name: &str, kind: BlockGroupKind) -> Result<()> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.active_group.is_some() {
            return Err(Error::Config(format!(
                "nested weight group {name:?} inside another active group is not supported"
            )));
        }
        st.active_group = Some(ActiveGroup {
            name: name.to_owned(),
            kind,
            weights: Vec::new(),
            sub_phases: Vec::new(),
            logical_bytes: 0,
            aligned_bytes: 0,
        });
        Ok(())
    }

    fn end_group(&self) -> Result<BlockGroupManifest> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let grp = st
            .active_group
            .take()
            .ok_or_else(|| Error::Config("end_group called with no active group".into()))?;
        let manifest = BlockGroupManifest {
            name: grp.name,
            kind: grp.kind,
            weights: grp.weights,
            sub_phases: grp.sub_phases,
            logical_bytes: grp.logical_bytes,
            aligned_bytes: grp.aligned_bytes,
        };
        st.groups.push(manifest.clone());
        Ok(manifest)
    }
}

/// Ordered sequence of streamed model blocks with automatic [`StreamingPolicy`] selection,
/// cancellation polling at every block boundary, and transparent [`StepGraph`] integration.
#[derive(Debug)]
pub struct StreamedBlocks<B> {
    blocks: Vec<B>,
    manifests: Vec<BlockGroupManifest>,
    policy: StreamingPolicy,
    total_runs: u64,
}

impl<B> StreamedBlocks<B> {
    #[inline]
    pub fn len(&self) -> usize {
        self.blocks.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    /// Selected streaming policy (`FullResident`, `DoubleBuffered`, or `SingleSlot`).
    #[inline]
    pub fn policy(&self) -> StreamingPolicy {
        self.policy
    }

    /// Per-block weight manifests in execution order.
    #[inline]
    pub fn block_manifests(&self) -> &[BlockGroupManifest] {
        &self.manifests
    }

    /// Borrow block `idx`.
    #[inline]
    pub fn get(&self, idx: usize) -> Option<&B> {
        self.blocks.get(idx)
    }

    /// Re-evaluate [`StreamingPolicy`] against an explicit VRAM budget (fails loudly if a single
    /// block cannot fit in the streaming window).
    pub fn with_vram_budget(
        mut self,
        vram_budget_bytes: u64,
        pinned_bytes: u64,
        activation_bytes: u64,
    ) -> Result<Self> {
        let block_sizes: Vec<u64> = self.manifests.iter().map(|m| m.aligned_bytes).collect();
        self.policy = select_streaming_policy(
            vram_budget_bytes,
            pinned_bytes,
            activation_bytes,
            &block_sizes,
        )?;
        Ok(self)
    }

    /// Total number of block executions completed across all steps.
    #[inline]
    pub fn total_runs(&self) -> u64 {
        self.total_runs
    }

    /// Execute every block in order with cancellation polling at every block boundary and
    /// optional per-block [`StepGraph`] capture/replay (using `geometry_hash = 0`).
    pub fn for_each(
        &mut self,
        ctx: &mut StepCtx,
        graphs: Option<&mut StepGraph>,
        f: impl FnMut(&mut StepCtx, usize, &B) -> Result<()>,
    ) -> Result<()> {
        self.for_each_with_geometry(ctx, 0, graphs, f)
    }

    /// Execute every block in order with an explicit `geometry_hash` for [`StepGraph`] keying.
    pub fn for_each_with_geometry(
        &mut self,
        ctx: &mut StepCtx,
        geometry_hash: u64,
        mut graphs: Option<&mut StepGraph>,
        mut f: impl FnMut(&mut StepCtx, usize, &B) -> Result<()>,
    ) -> Result<()> {
        for (idx, block) in self.blocks.iter().enumerate() {
            ctx.check_cancelled()?;
            if let Some(ref mut g) = graphs {
                let key = GraphKey::new(idx, 0, geometry_hash);
                g.run(ctx, key, |c| f(c, idx, block))?;
            } else {
                f(ctx, idx, block)?;
            }
            ctx.record_block_executed();
            self.total_runs += 1;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v1::graph::geometry_hash;

    struct DummyBlock {
        q: LinearWeights,
        norm: RmsNormWeights,
        ff_phase: PhasedWeight<LinearWeights>,
    }

    #[test]
    fn manifest_dry_run_single_source_of_truth() {
        let w = WeightLoader::manifest();

        let pinned = w
            .pinned_group("pinned_shared", |g| {
                let emb = g.linear_no_quant("x_embedder", 64, 128)?;
                let opt = g.optional_linear("guidance_embedder", 128, 128)?;
                let conv = g.conv2d("stem_conv", Conv2dConfig::new(4, 16, (3, 3)))?;
                let conv3d = g.conv3d(
                    "video_stem",
                    Conv3dConfig::causal(16, 32, (3, 3, 3), 2, 1, 1),
                )?;
                let gn = g.group_norm("final_gn", 4, 16, 1e-6)?;
                let ln = g.layer_norm("final_ln", 128, 1e-6, true)?;
                let extra = g.tensor("pos_embed", [1, 16, 128])?;
                Ok((emb, opt, conv, conv3d, gn, ln, extra))
            })
            .unwrap();
        assert!(pinned.1.is_some());
        assert_eq!(pinned.3.weight.shape.as_slice(), &[32, 16, 3, 3, 3]);

        let blocks = w
            .streamed_blocks(
                3,
                |i| format!("block_{i}"),
                |i, loader| {
                    let b = loader.pp(format!("transformer_blocks.{i}"));
                    let q = b.pp("attn").linear("to_q", 128, 128)?;
                    let norm = b.pp("attn").rms_norm("norm_q", 128, 1e-6)?;
                    let ff_phase =
                        b.sub_phase("ffn", |p| p.pp("ff").linear_bias("out", 256, 128))?;
                    Ok(DummyBlock { q, norm, ff_phase })
                },
            )
            .unwrap();
        assert_eq!(blocks.len(), 3);
        assert_eq!(
            blocks.get(0).unwrap().q.weight.key,
            "transformer_blocks.0.attn.to_q.weight"
        );
        assert_eq!(
            blocks.get(0).unwrap().norm.weight.key,
            "transformer_blocks.0.attn.norm_q.weight"
        );
        assert_eq!(blocks.get(0).unwrap().ff_phase.phase_name, "ffn");

        let manifest = w.finish_manifest();
        // 1 pinned + 3 streamed blocks = 4 groups
        assert_eq!(manifest.groups.len(), 4);
        assert_eq!(manifest.groups[0].kind, BlockGroupKind::PinnedShared);
        assert_eq!(manifest.groups[1].kind, BlockGroupKind::StreamedBlock);
        assert_eq!(manifest.groups[1].sub_phases, vec!["ffn".to_owned()]);

        // Verify optional flag and LoRA target propagation
        let opt_w = manifest
            .weights
            .iter()
            .find(|x| x.key == "guidance_embedder.weight")
            .unwrap();
        assert!(opt_w.optional);
        let q_w = manifest
            .weights
            .iter()
            .find(|x| x.key == "transformer_blocks.2.attn.to_q.weight")
            .unwrap();
        assert!(q_w.quantizable);
        assert_eq!(
            q_w.lora_target.as_deref(),
            Some("transformer_blocks.2.attn.to_q")
        );

        // Interop with legacy DitArchitecture ExpectedTensor / BlockGroupSpec
        let legacy_tensors = manifest.to_expected_tensors();
        let legacy_groups = manifest.to_block_group_specs();
        assert_eq!(legacy_tensors.len(), manifest.weights.len());
        assert_eq!(legacy_groups.len(), 4);
    }

    #[test]
    fn streamed_blocks_auto_selects_full_resident_double_buffered_and_single_slot() {
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;

        // 8 blocks of 400 MiB each (3.2 GiB total)
        let blocks_400m = vec![400 * MIB; 8];

        // 24 GiB GPU -> FullResident
        assert_eq!(
            select_streaming_policy(24 * GIB, 512 * MIB, GIB, &blocks_400m).unwrap(),
            StreamingPolicy::FullResident
        );

        // 4 GiB GPU (pinned 512 MiB + act 512 MiB -> 3 GiB stream window < 3.2 GiB total,
        // but pair 800 MiB <= 3 GiB and max_block 400 MiB <= 512 MiB) -> DoubleBuffered
        assert_eq!(
            select_streaming_policy(4 * GIB, 512 * MIB, 512 * MIB, &blocks_400m).unwrap(),
            StreamingPolicy::DoubleBuffered
        );

        // 6 GiB GPU with FLUX.2 klein-9b 910 MiB blocks -> SingleSlot (strict <=6.25 GiB guard)
        let blocks_910m = vec![910 * MIB; 8];
        assert_eq!(
            select_streaming_policy(6 * GIB, 512 * MIB, GIB, &blocks_910m).unwrap(),
            StreamingPolicy::SingleSlot
        );

        // Tight 2.5 GiB GPU with 1.2 GiB blocks (pair 2.4 GiB > 1.5 GiB window, single fits) -> SingleSlot
        let blocks_1200m = vec![1200 * MIB; 4];
        assert_eq!(
            select_streaming_policy(2560 * MIB, 512 * MIB, 512 * MIB, &blocks_1200m).unwrap(),
            StreamingPolicy::SingleSlot
        );

        // Block larger than stream window -> loud Schedule error!
        assert!(select_streaming_policy(2 * GIB, 512 * MIB, 512 * MIB, &blocks_1200m).is_err());
    }

    #[test]
    fn streamed_blocks_for_each_integrates_step_graph_and_cancellation() {
        let w = WeightLoader::synthetic(QuantLane::Bf16, 42);
        let mut blocks = w
            .streamed_blocks(
                3,
                |i| format!("block_{i}"),
                |i, loader| loader.pp(format!("blocks.{i}")).linear("proj", 32, 32),
            )
            .unwrap();

        let mut ctx = StepCtx::new(64 * 1024);
        let mut graph = StepGraph::new(true);
        let gh = geometry_hash(&[1, 16, 32]);

        let mut calls = 0usize;
        for _step in 0..3 {
            ctx.begin_step();
            blocks
                .for_each_with_geometry(&mut ctx, gh, Some(&mut graph), |c, _idx, _b| {
                    calls += 1;
                    c.scope(|s| {
                        let _t = s.alloc([16, 32], DType::Bf16)?;
                        Ok(())
                    })
                })
                .unwrap();
        }
        // 3 blocks * (step0 warmup + step1 capture) = 6 calls; step2 replayed all 3!
        assert_eq!(calls, 6);
        assert_eq!(graph.stats().warmups, 3);
        assert_eq!(graph.stats().captures, 3);
        assert_eq!(graph.stats().replays, 3);
        assert_eq!(blocks.total_runs(), 9);

        // Cancellation stops execution before the next block!
        ctx.cancel_token()
            .store(true, std::sync::atomic::Ordering::Relaxed);
        ctx.begin_step();
        let err = blocks.for_each(&mut ctx, None, |_, _, _| Ok(()));
        assert!(err.is_err());
    }

    #[test]
    fn checkpoint_mode_validates_required_and_skips_missing_optional() {
        let ck = CheckpointSpec::from_keys("transformer", vec!["x_embedder.weight".into()]);
        let w = WeightLoader::from_checkpoint(ck, QuantPolicy::auto());
        assert!(w.linear_no_quant("x_embedder", 16, 32).is_ok());
        assert!(
            w.optional_linear("guidance_embedder", 32, 32)
                .unwrap()
                .is_none()
        );
        assert!(w.linear("missing_required", 16, 32).is_err());
    }
}

//! Declarative weight loading, single-source-of-truth manifests, and automatic
//! `StreamedBlocks<B>` scheduling (`strassen::v1::weights`).
//!
//! Replaces hand-duplicated `expected_tensors()` / `block_groups()` manifests in model
//! `lib.rs` files and hides 100% of `varena` region packing, streaming policy selection,
//! and cancellation polling behind a safe, zero-unsafe API.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::ops::Deref;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use tensorfs::format::{Body, Dtype as CozyDtype, Header, TableEntry};
use tensorfs::store::Checkpoint;
use tensorfs::Selection;

use crate::raw_graph::VmmBudget;
use crate::kernels::{QuantLane, SmArch};
use crate::models::{BlockGroupKind, BlockGroupSpec, ExpectedTensor};
use crate::v1::adapter::{QuantPolicy, canonicalize_module_key};
use crate::v1::ctx::{DEFAULT_VRAM_BUDGET_BYTES, StepCtx};
use crate::v1::engine::Engine;
use crate::v1::graph::{GraphKey, GraphState, StepGraph};
use crate::v1::nn;
use crate::v1::tensor::{DType, DimVec, IntoShape, Tensor, WeightSlice};
use crate::raw_weights::{align_up_256, ggml_part_row_tail_bytes, quant_lane_from_tensor, resolve_header_tensor};
pub use crate::raw_weights::{PinnedHostReservation, GlobalPinnedHostBudget};
pub use varena::ledger::host::budget as host_memory_budget;
use crate::{Error, Result};

#[cfg(feature = "cuda")]
use std::sync::atomic::AtomicBool;
#[cfg(feature = "cuda")]
use crate::cuda_ffi::varena_bridge::{VarenaUploadContext, map_varena_err};
#[cfg(feature = "metal")]
use crate::metal_ffi::map_metal_err;
#[cfg(feature = "cuda")]
use crate::raw_weights::varena_bind::BoundBlockRegion;
#[cfg(feature = "cuda")]
use crate::v1::engine::{ActiveWeightPin, active_lora_overlay_fingerprint};
#[cfg(feature = "cuda")]
use crate::raw_weights::{BlockRegionLayout, BoundPart, BoundTensor};

/// Validate the single physical impossibility condition for streamed blocks: the largest single
/// atomic block must fit inside the available VRAM window (`vram - pinned - activation`).
///
/// `varena` handles residency continuously via an always-armed `Plan` + `varena-ahead` lookahead
/// (O(1) resident hits when all blocks fit, Belady prefix retention + sliding-window streaming the
/// instant live VRAM tightens) — never switching between discrete streaming policies.
fn validate_single_block_fit(
    vram_budget_bytes: u64,
    pinned_bytes: u64,
    activation_bytes: u64,
    block_bytes: &[u64],
) -> Result<()> {
    let budget = VmmBudget::new(vram_budget_bytes, pinned_bytes, activation_bytes)?;
    let max_block = block_bytes.iter().copied().max().unwrap_or(0);
    if max_block > budget.stream_window_bytes {
        return Err(Error::Schedule(format!(
            "largest block ({max_block} B) exceeds available VRAM stream window ({} B)",
            budget.stream_window_bytes
        )));
    }
    Ok(())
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
    /// Checkpoint tensors whose dtype/encoding cannot be resolved into a Strassen execution lane.
    /// Recorded lazily so unrequested auxiliary metadata tensors never block model loading, while
    /// requesting one fails loudly with the underlying error.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub unsupported_keys: BTreeMap<String, String>,
}

/// Enumerate physical keys and only those aliases that actually resolve back to them.
/// Resolve precedence before lane/shape checks, so an unsupported shadowed alias
/// cannot poison a usable exact key or rescue an unusable one.
fn checkpoint_entries<'a>(
    header: &'a Header,
    comp: &'a tensorfs::format::Component,
) -> impl Iterator<Item = (&'a tensorfs::format::Tensor, Option<String>)> {
    let composed = comp.assets.contains_key(COMPOSED_ADAPTER_GRAPH_ASSET);
    comp.tensors.iter().map(move |t| {
        let alias = composed
            .then(|| crate::raw_weights::strip_base_layer_alias_key(&t.key))
            .flatten()
            .filter(|key| resolve_header_tensor(header, &comp.name, key).is_some_and(|source| source.key == t.key));
        (t, alias)
    })
}

impl CheckpointSpec {
    /// Extract a `CheckpointSpec` from a parsed `tensorfs::format::Header` for `component`.
    pub fn from_header(header: &Header, component: impl Into<String>) -> Result<Self> {
        let component = component.into();
        let comp = header.component(&component).ok_or_else(|| {
            let available: Vec<&str> = header.components().iter().map(|c| c.name.as_str()).collect();
            Error::Weights(format!(
                "checkpoint header missing component {component:?} (available components: {available:?})"
            ))
        })?;
        let mut available_keys = BTreeSet::new();
        let mut tensor_lanes = BTreeMap::new();
        let mut unsupported_keys = BTreeMap::new();
        for (t, alias) in checkpoint_entries(header, comp) {
            match quant_lane_from_tensor(t) {
                Ok(lane) => {
                    available_keys.insert(t.key.clone());
                    tensor_lanes.insert(t.key.clone(), lane);
                    if let Some(canonical) = alias {
                        available_keys.insert(canonical.clone());
                        tensor_lanes.insert(canonical, lane);
                    }
                }
                Err(err) => {
                    let msg = err.to_string();
                    unsupported_keys.insert(t.key.clone(), msg.clone());
                    if let Some(canonical) = alias {
                        unsupported_keys.entry(canonical).or_insert(msg);
                    }
                }
            }
        }
        Ok(Self {
            component,
            available_keys,
            tensor_lanes,
            unsupported_keys,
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
            unsupported_keys: BTreeMap::new(),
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

fn default_bf16_lane() -> QuantLane {
    QuantLane::Bf16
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
    #[serde(default = "default_bf16_lane")]
    pub lane: QuantLane,
}

/// One logical weight group (pinned shared, stage-scoped, or streamed block) emitted by
/// [`WeightLoader::pinned_group`] / [`WeightLoader::stage_group`] / [`WeightLoader::streamed_blocks`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockGroupManifest {
    pub name: String,
    pub kind: BlockGroupKind,
    pub weights: Vec<String>,
    pub sub_phases: Vec<String>,
    pub logical_bytes: u64,
    pub aligned_bytes: u64,
    /// `true` for lazy, stage-scoped groups loaded via [`WeightLoader::stage_group`] that are NOT
    /// eagerly uploaded, NOT marked `high` residency, and NOT counted in permanently pinned VRAM.
    #[serde(default)]
    pub stage_only: bool,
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
                stage_only: g.stage_only,
            })
            .collect()
    }

    /// Total aligned bytes of all permanently pinned shared groups (excluding lazy `stage_only`
    /// stage groups that are only mapped on demand and evicted immediately after use).
    pub fn pinned_bytes(&self) -> u64 {
        self.groups
            .iter()
            .filter(|g| g.kind == BlockGroupKind::PinnedShared && !g.stage_only)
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

    /// Dominant execution [`QuantLane`] across quantizable weights (by logical byte share),
    /// defaulting to [`QuantLane::Bf16`] when no quantized lane is active.
    pub fn dominant_lane(&self) -> QuantLane {
        let mut counts: BTreeMap<QuantLane, u64> = BTreeMap::new();
        for w in &self.weights {
            if !w.quantizable {
                continue;
            }
            *counts.entry(w.lane).or_insert(0) = counts
                .get(&w.lane)
                .copied()
                .unwrap_or(0)
                .saturating_add(w.logical_bytes);
        }
        counts
            .into_iter()
            .max_by_key(|&(_, bytes)| bytes)
            .map_or(QuantLane::Bf16, |(lane, _)| lane)
    }

    /// Verify an exact 1-to-1 bijection (unique keys AND exact shapes) between this manifest
    /// and a canonical `(key, shape)` reference iterable (e.g., from a TensorFS family JSON).
    /// Returns the number of verified tensors on success.
    pub fn verify_bijection<'a>(
        &self,
        label: &str,
        canonical: impl IntoIterator<Item = (&'a str, &'a [u64])>,
    ) -> Result<usize> {
        verify_manifest_bijection(label, &self.to_expected_tensors(), canonical)
    }

    /// Collect the exact tensor keys discovered during a dry-run [`WeightLoader::manifest`]
    /// traversal into a declarative [`TensorNeedSet`] for selective download before `varena`
    /// binding.
    pub fn to_need_set(&self, component: &str) -> TensorNeedSet {
        let include_keys = self.weights.iter().map(|w| w.key.clone()).collect();
        TensorNeedSet {
            component: component.to_owned(),
            include_keys,
            exclude_patterns: Vec::new(),
            include_assets: false,
            repo_files: BTreeSet::new(),
        }
    }
}

/// Caller-declared set of tensors, exclude patterns, and repository side-files required from a
/// TensorFS [`Checkpoint`] before `varena` binding or weight reads.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TensorNeedSet {
    pub component: String,
    pub include_keys: BTreeSet<String>,
    pub exclude_patterns: Vec<String>,
    pub include_assets: bool,
    pub repo_files: BTreeSet<String>,
}

impl TensorNeedSet {
    /// Start an empty need set for `component`.
    pub fn new(component: impl Into<String>) -> Self {
        Self {
            component: component.into(),
            include_keys: BTreeSet::new(),
            exclude_patterns: Vec::new(),
            include_assets: false,
            repo_files: BTreeSet::new(),
        }
    }

    /// Append tensor-key glob/range patterns to exclude from download.
    pub fn with_exclude_patterns(
        mut self,
        patterns: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        self.exclude_patterns
            .extend(patterns.into_iter().map(Into::into));
        self
    }

    /// Append commit repository side-file paths (e.g. `"tables/index.json"`) to include.
    pub fn with_repo_files(mut self, paths: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.repo_files.extend(paths.into_iter().map(Into::into));
        self
    }

    /// Toggle whether `component`'s companion assets are also required.
    pub fn with_include_assets(mut self, include_assets: bool) -> Self {
        self.include_assets = include_assets;
        self
    }

    /// Translate this need set into TensorFS [`Selection`] entries:
    /// - `Selection::ComponentFilter` for `self.component` (when non-empty)
    /// - optional `Selection::RepoFiles` (when `self.repo_files` is non-empty).
    pub fn to_selections(&self) -> Vec<Selection> {
        let mut selections = Vec::new();
        if !self.component.is_empty() {
            let include = (!self.include_keys.is_empty())
                .then(|| self.include_keys.iter().cloned().collect::<Vec<_>>());
            selections.push(Selection::ComponentFilter {
                component: self.component.clone(),
                include,
                exclude: self.exclude_patterns.clone(),
                include_assets: self.include_assets,
            });
        }
        if !self.repo_files.is_empty() {
            selections.push(Selection::RepoFiles {
                paths: self.repo_files.iter().cloned().collect(),
            });
        }
        selections
    }
}

/// Precomputed side-file table loaded from a commit's `tables/index.json` (`cozy.tables/1`).
#[derive(Debug, Clone)]
pub struct SideFileTable {
    pub id: String,
    pub entry: TableEntry,
    pub safetensors_bytes: Vec<u8>,
    pub meta_bytes: Option<Vec<u8>>,
}

impl SideFileTable {
    /// Load table `table_id` from `checkpoint`'s `tables/index.json` side-file index.
    ///
    /// Returns `Ok(None)` when `checkpoint` has no `tables/index.json` or no entry named
    /// `table_id`; returns `Err` on format, integrity, or read failures.
    pub fn load(checkpoint: &Checkpoint, table_id: &str) -> Result<Option<Self>> {
        let Some(index) = checkpoint.table_index()? else {
            return Ok(None);
        };
        if index.find(table_id).is_none() {
            return Ok(None);
        }
        let (entry, safetensors_bytes, meta_bytes) = checkpoint.read_table_side_file(table_id)?;
        Ok(Some(Self {
            id: table_id.to_owned(),
            entry,
            safetensors_bytes,
            meta_bytes,
        }))
    }

    /// Parse optional JSON metadata (`entry.meta`) if attached.
    pub fn meta_json(&self) -> Result<Option<serde_json::Value>> {
        match &self.meta_bytes {
            Some(bytes) => Ok(Some(serde_json::from_slice(bytes)?)),
            None => Ok(None),
        }
    }

    /// Tensor-key glob patterns in `entry.component` replaced by this precomputed table.
    pub fn replaced_patterns(&self) -> &[String] {
        self.entry.replaced_patterns()
    }
}

/// Verify an exact 1-to-1 bijection (unique keys AND exact shapes) between `expected` tensors
/// (from [`DitArchitecture::expected_tensors`](crate::DitArchitecture::expected_tensors) or
/// [`WeightManifest::to_expected_tensors`]) and a canonical `(key, shape)` reference iterable.
/// Returns the number of verified tensors on success.
pub fn verify_manifest_bijection<'a>(
    label: &str,
    expected: &[ExpectedTensor],
    canonical: impl IntoIterator<Item = (&'a str, &'a [u64])>,
) -> Result<usize> {
    let mut expected_map: BTreeMap<&str, &[u64]> = BTreeMap::new();
    for t in expected {
        if expected_map
            .insert(t.key.as_str(), t.shape.as_slice())
            .is_some()
        {
            return Err(Error::Weights(format!(
                "{label} manifest has duplicate expected tensor key: {:?}",
                t.key
            )));
        }
    }

    let mut canonical_map: BTreeMap<&str, &[u64]> = BTreeMap::new();
    for (k, shape) in canonical {
        if canonical_map.insert(k, shape).is_some() {
            return Err(Error::Weights(format!(
                "{label} canonical manifest has duplicate tensor key: {k:?}"
            )));
        }
    }

    let missing: Vec<&str> = canonical_map
        .keys()
        .copied()
        .filter(|k| !expected_map.contains_key(k))
        .collect();
    let extra: Vec<&str> = expected_map
        .keys()
        .copied()
        .filter(|k| !canonical_map.contains_key(k))
        .collect();
    let mismatched: Vec<String> = canonical_map
        .iter()
        .filter_map(|(k, c_shape)| {
            expected_map
                .get(k)
                .filter(|e_shape| *e_shape != c_shape)
                .map(|e_shape| format!("{k}: expected={e_shape:?} != canonical={c_shape:?}"))
        })
        .collect();

    if !missing.is_empty() || !extra.is_empty() || !mismatched.is_empty() {
        return Err(Error::Weights(format!(
            "{label} manifest bijection failed (expected={}, canonical={}): missing={} ({:?}), extra={} ({:?}), mismatched={} ({:?})",
            expected_map.len(),
            canonical_map.len(),
            missing.len(),
            &missing[..missing.len().min(5)],
            extra.len(),
            &extra[..extra.len().min(5)],
            mismatched.len(),
            &mismatched[..mismatched.len().min(5)],
        )));
    }
    Ok(expected_map.len())
}

/// Parse `components.<component>.keys` (`[[key, [dim, ...]], ...]`) from a TensorFS family
/// manifest JSON string into a sorted `(key -> shape)` map.
pub fn parse_family_component_keys(
    family_json: &str,
    component: &str,
) -> Result<BTreeMap<String, Vec<u64>>> {
    let parsed: serde_json::Value = serde_json::from_str(family_json)
        .map_err(|e| Error::Config(format!("parse family JSON: {e}")))?;
    let keys_arr = parsed
        .get("components")
        .and_then(|c| c.get(component))
        .and_then(|t| t.get("keys"))
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| {
            Error::Config(format!(
                "family JSON missing components.{component}.keys array"
            ))
        })?;
    let mut map = BTreeMap::new();
    for entry in keys_arr {
        let arr = entry.as_array().filter(|a| a.len() == 2).ok_or_else(|| {
            Error::Config(format!("invalid [key, shape] entry in components.{component}.keys"))
        })?;
        let key = arr[0]
            .as_str()
            .ok_or_else(|| {
                Error::Config(format!("non-string key in components.{component}.keys"))
            })?
            .to_owned();
        let shape: Vec<u64> = arr[1]
            .as_array()
            .ok_or_else(|| {
                Error::Config(format!(
                    "non-array shape for {key} in components.{component}.keys"
                ))
            })?
            .iter()
            .map(|v| {
                v.as_u64().ok_or_else(|| {
                    Error::Config(format!(
                        "non-u64 dim for {key} in components.{component}.keys"
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        if map.insert(key.clone(), shape).is_some() {
            return Err(Error::Config(format!(
                "duplicate tensor key {key:?} in components.{component}.keys"
            )));
        }
    }
    Ok(map)
}

/// Whether `lane` supports load-time zero-copy contiguous row-concatenation of `[weight; scale?]`
/// parts across sibling bias-free linears without re-quantizing or extra memory.
#[inline]
pub(crate) fn is_row_concatenable_lane(lane: QuantLane) -> bool {
    matches!(
        lane,
        QuantLane::Int8ConvRot | QuantLane::Fp8Rowwise | QuantLane::Bf16 | QuantLane::Fp16
    )
}

/// Deterministic internal key identifying a load-time row-concatenated weight buffer
/// (never emitted into [`WeightManifest`]).
pub(crate) fn concat_weight_key(member_keys: &[String]) -> String {
    format!("__concat__:{}", member_keys.join("+"))
}

/// One constituent member of a load-time row-concatenated [`WeightTensor`].
#[derive(Debug, Clone)]
pub(crate) struct ConcatMemberSpec {
    pub(crate) lora_target: String,
    pub(crate) weight: WeightTensor,
    pub(crate) row_offset: usize,
    pub(crate) out_features: usize,
}

/// Metadata describing the constituent checkpoint tensors backing a load-time row-concatenated
/// [`WeightTensor`] built via [`WeightLoader::linear_concat_rows`].
#[derive(Debug, Clone)]
pub(crate) struct ConcatWeightInfo {
    /// Whether all members shared a row-concatenable lane at load time and were requested to pack
    /// contiguously back-to-back inside the owning GPU weight region.
    #[cfg_attr(not(any(feature = "cuda", feature = "metal", test)), allow(dead_code))]
    pub(crate) is_packed: bool,
    pub(crate) members: Vec<ConcatMemberSpec>,
}

/// Read-only zero-copy view over a cross-process shared host weight slab (`tfs-316`, `var-047`).
pub struct SharedHostWeightMapping {
    slab_id: String, digest: String, offset: usize, len: usize, cuda_registered: bool,
    backing: Arc<dyn AsRef<[u8]> + Send + Sync>,
}
impl SharedHostWeightMapping {
    pub fn new(slab_id: impl Into<String>, digest: impl Into<String>, backing: Arc<dyn AsRef<[u8]> + Send + Sync>, cuda_registered: bool) -> Self {
        let len = (*backing).as_ref().len();
        Self { slab_id: slab_id.into(), digest: digest.into(), offset: 0, len, cuda_registered, backing }
    }
    pub fn slice(&self, offset: usize, len: usize) -> Result<Self> {
        let end = offset.checked_add(len).ok_or_else(|| Error::Weights("shared weight slice overflow".into()))?;
        if end > self.len { return Err(Error::Weights(format!("shared weight slice {offset}..{end} exceeds {}", self.len))); }
        Ok(Self { slab_id: self.slab_id.clone(), digest: self.digest.clone(), offset: self.offset + offset, len, cuda_registered: self.cuda_registered, backing: Arc::clone(&self.backing) })
    }
    #[inline] pub fn as_slice(&self) -> &[u8] { &(*self.backing).as_ref()[self.offset..self.offset + self.len] }
    #[inline] pub fn len(&self) -> usize { self.len }
    #[inline] pub fn is_empty(&self) -> bool { self.len == 0 }
    #[inline] pub fn slab_id(&self) -> &str { &self.slab_id }
    #[inline] pub fn digest(&self) -> &str { &self.digest }
    #[inline] pub fn is_cuda_registered(&self) -> bool { self.cuda_registered }
    #[inline] pub fn backing_addr(&self) -> usize { self.as_slice().as_ptr() as usize }
}
impl AsRef<[u8]> for SharedHostWeightMapping { #[inline] fn as_ref(&self) -> &[u8] { self.as_slice() } }
impl fmt::Debug for SharedHostWeightMapping {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedHostWeightMapping").field("slab_id", &self.slab_id).field("len", &self.len).field("cuda_registered", &self.cuda_registered).finish()
    }
}
pub trait SharedWeightProvider: Send + Sync {
    fn resolve_shared_weight(&self, key: &str) -> Option<Arc<SharedHostWeightMapping>>;
}
#[derive(Debug, Clone)]
enum HostWeightData { Owned(Arc<Vec<u8>>), Shared(Arc<SharedHostWeightMapping>) }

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
    stored_bytes: u64,
    tensor: Tensor,
    host_data: Option<HostWeightData>,
    synthetic_seed: Option<u64>,
    concat_info: Option<Arc<ConcatWeightInfo>>,
}

impl WeightTensor {
    /// Underlying safe [`Tensor`] handle backed by [`crate::v1::tensor::StorageRef::Weight`].
    #[inline]
    pub fn as_tensor(&self) -> &Tensor {
        &self.tensor
    }

    /// Physical stored byte length (reflects quantized encodings under [`WeightLoader::dry_run`]).
    #[inline]
    pub fn stored_bytes(&self) -> u64 { self.stored_bytes }

    pub(crate) fn host_bytes(&self) -> Option<&[u8]> {
        match self.host_data.as_ref()? { HostWeightData::Owned(v) => Some(v.as_slice()), HostWeightData::Shared(m) => Some(m.as_slice()) }
    }
    #[inline]
    pub fn shared_mapping(&self) -> Option<&Arc<SharedHostWeightMapping>> {
        match self.host_data.as_ref() { Some(HostWeightData::Shared(m)) => Some(m), _ => None }
    }

    pub(crate) fn synthetic_seed(&self) -> Option<u64> {
        self.synthetic_seed
    }

    pub(crate) fn concat_info(&self) -> Option<&ConcatWeightInfo> {
        self.concat_info.as_deref()
    }

    /// Decode host-resident weight bytes into `Vec<f32>` if available (e.g. for small 1D norm
    /// vectors inspected at load time such as `has_outlier_key_gain(&norm_k.weight)`).
    pub fn host_f32(&self) -> Option<Vec<f32>> {
        let bytes = self.host_bytes()?;
        crate::v1::engine::decode_bytes_to_f32(bytes, self.dtype).ok()
    }
}

/// Type alias preserved for PR 1 compatibility (`LinearWeights` IS [`nn::Linear`]).
pub type LinearWeights = nn::Linear;

/// Type alias preserved for PR 1 compatibility (`Conv2dWeights` IS [`nn::Conv2d`]).
pub type Conv2dWeights = nn::Conv2d;

/// Type alias preserved for PR 1 compatibility (`Conv3dWeights` IS [`nn::Conv3d`]).
pub type Conv3dWeights = nn::Conv3d;

/// Type alias preserved for PR 1 compatibility (`RmsNormWeights` IS [`nn::RMSNorm`]).
pub type RmsNormWeights = nn::RMSNorm;

/// Type alias for 2D channel-wise RMSNorm weights ([`nn::RMSNorm2d`]).
pub type RmsNorm2dWeights = nn::RMSNorm2d;

/// Type alias preserved for PR 1 compatibility (`LayerNormWeights` IS [`nn::LayerNorm`]).
pub type LayerNormWeights = nn::LayerNorm;

/// Type alias preserved for PR 1 compatibility (`GroupNormWeights` IS [`nn::GroupNorm`]).
pub type GroupNormWeights = nn::GroupNorm;

/// Wrapper for a pinned shared module loaded via [`WeightLoader::pinned_group`].
pub struct PinnedModule<M> {
    pub manifest: BlockGroupManifest,
    inner: M,
    #[cfg(feature = "cuda")]
    cuda_region: Option<Arc<BoundBlockRegion>>,
    #[cfg(feature = "cuda")]
    _engine: Option<Arc<Engine>>,
}

impl<M: fmt::Debug> fmt::Debug for PinnedModule<M> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PinnedModule")
            .field("manifest", &self.manifest)
            .field("inner", &self.inner)
            .finish()
    }
}

impl<M: Clone> Clone for PinnedModule<M> {
    fn clone(&self) -> Self {
        Self {
            manifest: self.manifest.clone(),
            inner: self.inner.clone(),
            #[cfg(feature = "cuda")]
            cuda_region: self.cuda_region.clone(),
            #[cfg(feature = "cuda")]
            _engine: self._engine.clone(),
        }
    }
}

impl<M> PinnedModule<M> {
    pub fn into_inner(self) -> M {
        self.inner
    }

    /// Ensure the pinned shared weight region is resident on GPU for `ctx`'s compute stream
    /// (returns an RAII pin guard on CUDA; no-op on CPU).
    ///
    /// Rejects calls while `ctx.is_capturing()` is `true`: a temporary pin acquired inside a
    /// `StepGraph` capture would drop at the end of capture while its VA stays baked into
    /// `CUgraphExec`, leaving the region unpinned (`pins == 0`, evictable) on future replays.
    #[cfg(feature = "cuda")]
    pub fn acquire_pin(&self, ctx: &StepCtx) -> Result<Option<ActiveWeightPin>> {
        if ctx.is_capturing() {
            return Err(Error::Schedule(format!(
                "PinnedModule '{}' cannot acquire a temporary VMM pin inside an active StepGraph \
                 capture (pin before entering StepGraph::run so the pin stays live across replays)",
                self.manifest.name
            )));
        }
        if let Some(ref reg) = self.cuda_region {
            let cuda = ctx.engine().cuda_inner()?;
            let pin = cuda.acquire_group_pin_with_cow_bake(
                &self.manifest.name,
                reg,
                ctx.loras(),
                ctx.quant_policy(),
                ctx.engine().arch(),
                false,
            )?;
            return Ok(Some(pin));
        }
        Ok(None)
    }

    /// Execute `f(&self)` with the pinned shared weight region guaranteed resident on GPU
    /// (acquires and fences the VMM pin on CUDA; zero-cost direct call on CPU).
    ///
    /// Rejects calls while `ctx.is_capturing()` is `true` on both CPU and CUDA so models cannot
    /// bake temporarily-pinned `PinnedModule` VAs into a captured `StepGraph`.
    pub fn with_pinned<R>(&self, ctx: &StepCtx, f: impl FnOnce(&M) -> Result<R>) -> Result<R> {
        if ctx.is_capturing() {
            return Err(Error::Schedule(format!(
                "PinnedModule '{}' cannot be pinned inside an active StepGraph capture \
                 (acquire the pin outside StepGraph::run or wrap in ctx.no_graph)",
                self.manifest.name
            )));
        }
        #[cfg(feature = "cuda")]
        let _pin = if ctx.engine().is_cuda() {
            self.acquire_pin(ctx)?
        } else {
            None
        };
        let _dry_pin = ctx.engine().dry_run_pin_region(&self.manifest.name, self.manifest.aligned_bytes);
        f(&self.inner)
    }

    /// Explicitly unmap and release this module's idle physical VMM pages on CUDA while keeping
    /// its stable VA reservation and checkpoint/host backing intact so future [`Self::with_pinned`]
    /// calls reload transparently on demand. Safe no-op on CPU/Metal or when not resident.
    ///
    /// Returns exact physical VRAM bytes released.
    pub fn evict_vram(&self) -> usize {
        #[cfg(feature = "cuda")]
        if let (Some(reg), Some(engine)) = (&self.cuda_region, &self._engine)
            && let Ok(cuda) = engine.cuda_inner()
        {
            let _ = engine.sync_compute();
            let mut released = cuda.evict_group_overlay(&self.manifest.name);
            if let Some(vr) = reg.varena_region() {
                released = released.saturating_add(
                    cuda.varena_device()
                        .reclaim_regions(&[vr.id()], true)
                        .unwrap_or(0),
                );
            }
            return released;
        }
        0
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

#[derive(Debug, Clone)]
struct DryRunHeaderMeta { shape: DimVec, dtype: DType, lane: QuantLane, stored_bytes: u64, aligned_stored_bytes: u64 }

fn map_cozy_dtype_for_dry_run(dt: &CozyDtype) -> DType {
    match dt {
        CozyDtype::BF16 => DType::Bf16,
        CozyDtype::F16 => DType::Fp16,
        CozyDtype::F32 => DType::F32,
        CozyDtype::I8 => DType::I8,
        CozyDtype::U8 | CozyDtype::BOOL | CozyDtype::F4 | CozyDtype::F6_E2M3 | CozyDtype::F6_E3M2 => DType::U8,
        CozyDtype::F8_E4M3 | CozyDtype::F8_E5M2 | CozyDtype::F8_E8M0 | CozyDtype::F8_E4M3FNUZ | CozyDtype::F8_E5M2FNUZ => DType::Fp8E4m3,
        CozyDtype::I32 | CozyDtype::U32 => DType::I32,
        CozyDtype::I64 | CozyDtype::U64 => DType::I64,
        _ => DType::Bf16,
    }
}

fn parse_dry_run_header_entries(header: &Header, component_filter: Option<&str>) -> Result<(BTreeMap<String, DryRunHeaderMeta>, BTreeMap<String, String>)> {
    let comps: Vec<_> = match component_filter {
        Some(name) => vec![header.component(name).ok_or_else(|| Error::Weights(format!("checkpoint header missing component {name:?}")))?],
        None => header.components().iter().collect(),
    };
    let multi = component_filter.is_none() && comps.len() > 1;
    let (mut tensors, mut unsupported) = (BTreeMap::new(), BTreeMap::new());
    for comp in comps {
        for (t, alias) in checkpoint_entries(header, comp) {
            let dims: Vec<usize> = t.shape.iter().map(|&d| usize::try_from(d).map_err(|_| Error::Weights(format!("tensor {:?} dim overflow", t.key)))).collect::<Result<_>>()?;
            let shape = DimVec::from_slice(&dims)?;
            let is_ggml = matches!(&t.body, Body::Encoded { encoding, .. } if encoding.scheme.starts_with("ggml."));
            let lane = if is_ggml { Ok(QuantLane::Bf16) } else { quant_lane_from_tensor(t) };
            let (stored_bytes, aligned_stored_bytes) = match &t.body {
                Body::Data(loc) => (loc.length, align_up_256(loc.length)),
                Body::Encoded { parts, .. } => {
                    let (mut raw, mut cursor) = (0u64, 0u64);
                    for p in parts {
                        raw = raw.saturating_add(p.length);
                        cursor = align_up_256(cursor).saturating_add(p.length);
                        if p.role == "blocks" && p.dtype == CozyDtype::U8 { cursor = cursor.saturating_add(ggml_part_row_tail_bytes(&t.shape, &p.shape).unwrap_or(0)); }
                    }
                    (raw, align_up_256(cursor))
                }
            };
            match lane {
                Ok(lane) => {
                    let meta = DryRunHeaderMeta { shape, dtype: map_cozy_dtype_for_dry_run(&t.dtype), lane, stored_bytes, aligned_stored_bytes };
                    tensors.entry(t.key.clone()).or_insert_with(|| meta.clone());
                    if multi && !comp.name.is_empty() { tensors.insert(format!("{}.{}", comp.name, t.key), meta.clone()); }
                    if let Some(canonical) = alias { tensors.entry(canonical).or_insert(meta); }
                }
                Err(err) => {
                    let msg = err.to_string();
                    unsupported.insert(t.key.clone(), msg.clone());
                    if let Some(canonical) = alias { unsupported.entry(canonical).or_insert(msg); }
                }
            }
        }
    }
    Ok((tensors, unsupported))
}

/// Operating mode of a [`WeightLoader`].
#[derive(Clone)]
enum LoaderMode {
    Manifest,
    DryRunHeader { tensors: Arc<BTreeMap<String, DryRunHeaderMeta>>, unsupported: Arc<BTreeMap<String, String>> },
    Synthetic {
        lane: QuantLane,
        seed: u64,
    },
    HostMap {
        tensors: Arc<BTreeMap<String, Arc<Vec<u8>>>>,
        metadata: Option<Arc<BTreeMap<String, (DimVec, DType)>>>,
        allow_float_cast: bool,
        seed: Option<u64>,
    },
    PersistentMap {
        tensors: Arc<BTreeMap<String, Tensor>>,
    },
    Checkpoint {
        spec: Arc<CheckpointSpec>,
        policy: QuantPolicy,
        #[cfg(any(feature = "cuda", feature = "metal"))]
        live_checkpoint: Option<Arc<Checkpoint>>,
    },
}

impl fmt::Debug for LoaderMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Manifest => write!(f, "Manifest"),
            Self::DryRunHeader { tensors, .. } => f.debug_struct("DryRunHeader").field("count", &tensors.len()).finish(),
            Self::Synthetic { lane, seed } => f
                .debug_struct("Synthetic")
                .field("lane", lane)
                .field("seed", seed)
                .finish(),
            Self::HostMap { tensors, seed, .. } => f
                .debug_struct("HostMap")
                .field("count", &tensors.len())
                .field("seed", seed)
                .finish(),
            Self::PersistentMap { tensors } => f
                .debug_struct("PersistentMap")
                .field("count", &tensors.len())
                .finish(),
            Self::Checkpoint { spec, policy, .. } => f
                .debug_struct("Checkpoint")
                .field("component", &spec.component)
                .field("policy", policy)
                .finish(),
        }
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
struct ActiveWeightEntry {
    key: String,
    shape: DimVec,
    dtype: DType,
    lane: QuantLane,
    logical_bytes: u64,
    concat_group: Option<u64>,
}

#[derive(Debug)]
struct ActiveGroup {
    name: String,
    kind: BlockGroupKind,
    stage_only: bool,
    weights: Vec<String>,
    entries: Vec<ActiveWeightEntry>,
    sub_phases: Vec<String>,
    logical_bytes: u64,
    aligned_bytes: u64,
}

struct LoaderState {
    mode: LoaderMode,
    engine: Option<Arc<Engine>>,
    shared_provider: Option<Arc<dyn SharedWeightProvider>>,
    target_arch: SmArch,
    vram_budget_bytes: u64,
    activation_budget_bytes: u64,
    weights: Vec<ExpectedWeight>,
    groups: Vec<BlockGroupManifest>,
    active_group: Option<ActiveGroup>,
    active_sub_phase: Option<(String, u64, u64)>,
    next_concat_group_id: u64,
}

impl fmt::Debug for LoaderState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoaderState").field("mode", &self.mode).field("has_shared_provider", &self.shared_provider.is_some()).finish()
    }
}

/// RAII guard for an active weight group (`pinned_group` / `streamed_blocks`).
/// Rolls back `active_group`, `active_sub_phase`, and uncommitted `weights` on `Drop`
/// unless explicitly committed via [`GroupGuard::commit`].
struct GroupGuard {
    state: Arc<Mutex<LoaderState>>,
    weights_mark: usize,
    committed: bool,
}

impl GroupGuard {
    fn enter(
        state: &Arc<Mutex<LoaderState>>,
        name: &str,
        kind: BlockGroupKind,
        stage_only: bool,
    ) -> Result<Self> {
        let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
        if st.active_group.is_some() {
            return Err(Error::Config(format!(
                "nested weight group {name:?} inside another active group is not supported"
            )));
        }
        let weights_mark = st.weights.len();
        st.active_group = Some(ActiveGroup {
            name: name.to_owned(),
            kind,
            stage_only,
            weights: Vec::new(),
            entries: Vec::new(),
            sub_phases: Vec::new(),
            logical_bytes: 0,
            aligned_bytes: 0,
        });
        drop(st);
        Ok(Self {
            state: Arc::clone(state),
            weights_mark,
            committed: false,
        })
    }

    fn commit(mut self) -> Result<(BlockGroupManifest, Vec<ActiveWeightEntry>)> {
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
            stage_only: grp.stage_only,
        };
        st.groups.push(manifest.clone());
        self.committed = true;
        Ok((manifest, grp.entries))
    }
}

impl Drop for GroupGuard {
    fn drop(&mut self) {
        if !self.committed {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.active_group = None;
            st.active_sub_phase = None;
            st.weights.truncate(self.weights_mark);
        }
    }
}

/// RAII guard for a sub-block phase (`sub_phase`).
/// Restores `active_sub_phase`, `weights`, and enclosing `active_group` marks on `Drop`
/// unless explicitly committed via [`SubPhaseGuard::commit`].
struct SubPhaseGuard {
    state: Arc<Mutex<LoaderState>>,
    weights_mark: usize,
    group_mark: Option<(usize, usize, u64, u64)>,
    committed: bool,
}

impl SubPhaseGuard {
    fn enter(state: &Arc<Mutex<LoaderState>>, phase_name: &str) -> Result<Self> {
        let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
        if st.active_sub_phase.is_some() {
            return Err(Error::Config(format!(
                "nested sub_phase {phase_name:?} is not supported"
            )));
        }
        let weights_mark = st.weights.len();
        let group_mark = st.active_group.as_ref().map(|g| {
            (
                g.weights.len(),
                g.sub_phases.len(),
                g.logical_bytes,
                g.aligned_bytes,
            )
        });
        if let Some(ref mut grp) = st.active_group
            && !grp.sub_phases.iter().any(|p| p == phase_name)
        {
            grp.sub_phases.push(phase_name.to_owned());
        }
        st.active_sub_phase = Some((phase_name.to_owned(), 0, 0));
        drop(st);
        Ok(Self {
            state: Arc::clone(state),
            weights_mark,
            group_mark,
            committed: false,
        })
    }

    fn commit(mut self) -> (u64, u64) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.committed = true;
        match st.active_sub_phase.take() {
            Some((_, lb, ab)) => (lb, ab),
            None => (0, 0),
        }
    }
}

impl Drop for SubPhaseGuard {
    fn drop(&mut self) {
        if !self.committed {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.active_sub_phase = None;
            st.weights.truncate(self.weights_mark);
            if let (Some(grp), Some((w_len, sp_len, lb, ab))) =
                (&mut st.active_group, self.group_mark)
            {
                grp.weights.truncate(w_len);
                grp.entries.truncate(w_len);
                grp.sub_phases.truncate(sp_len);
                grp.logical_bytes = lb;
                grp.aligned_bytes = ab;
            }
        }
    }
}

/// RAII rollback guard for an entire [`WeightLoader::streamed_blocks`] sequence so partial
/// blocks are never left committed in `groups`/`weights` if block `k` fails or panics.
struct StreamedSequenceGuard {
    state: Arc<Mutex<LoaderState>>,
    weights_mark: usize,
    groups_mark: usize,
    committed: bool,
}

impl StreamedSequenceGuard {
    fn enter(state: &Arc<Mutex<LoaderState>>) -> Self {
        let st = state.lock().unwrap_or_else(|e| e.into_inner());
        let weights_mark = st.weights.len();
        let groups_mark = st.groups.len();
        drop(st);
        Self {
            state: Arc::clone(state),
            weights_mark,
            groups_mark,
            committed: false,
        }
    }

    fn commit(mut self) {
        self.committed = true;
    }
}

impl Drop for StreamedSequenceGuard {
    fn drop(&mut self) {
        if !self.committed {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.weights.truncate(self.weights_mark);
            st.groups.truncate(self.groups_mark);
        }
    }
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
        Self::with_mode(LoaderMode::Manifest, None)
    }

    /// Virtual zero-byte dry-run weight loader reading shapes, dtypes, and physical storage sizes
    /// directly from a `.cozytensors` CBOR [`Header`] without touching chunk bytes.
    pub fn dry_run(header: &Header, engine: &Arc<Engine>) -> Result<Self> { Self::dry_run_inner(header, None, engine) }
    /// Component-scoped variant of [`Self::dry_run`].
    pub fn dry_run_component(header: &Header, component: &str, engine: &Arc<Engine>) -> Result<Self> { Self::dry_run_inner(header, Some(component), engine) }
    /// Virtual zero-byte dry-run weight loader from a [`Checkpoint`]'s CBOR header (zero chunk reads).
    pub fn dry_run_from_checkpoint(checkpoint: &Checkpoint, component: &str, engine: &Arc<Engine>) -> Result<Self> { Self::dry_run_inner(checkpoint.header(), Some(component), engine) }

    fn dry_run_inner(header: &Header, component: Option<&str>, engine: &Arc<Engine>) -> Result<Self> {
        if !engine.is_dry_run() { return Err(Error::Config("WeightLoader::dry_run requires an Engine::dry_run engine".into())); }
        let (tensors, unsupported) = parse_dry_run_header_entries(header, component)?;
        let arch = engine.arch();
        Ok(Self::with_mode(LoaderMode::DryRunHeader { tensors: Arc::new(tensors), unsupported: Arc::new(unsupported) }, Some(Arc::clone(engine))).with_target_arch(arch))
    }

    /// Construct a zero-byte virtual [`WeightTensor`] directly from a [`Self::dry_run`] header entry.
    pub fn dry_run_tensor(&self, name: &str) -> Result<WeightTensor> {
        let key = self.full_key(name);
        let (shape, dtype) = {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let LoaderMode::DryRunHeader { tensors, unsupported } = &st.mode else { return Err(Error::Config("WeightLoader::dry_run_tensor requires WeightLoader::dry_run".into())); };
            if let Some(reason) = unsupported.get(&key) { return Err(Error::Weights(reason.clone())); }
            let m = tensors.get(&key).ok_or_else(|| Error::Weights(format!("dry-run header missing tensor {key:?}")))?;
            (m.shape, m.dtype)
        };
        self.register_tensor(key, shape, dtype, false, false, None)
    }

    /// Zero-copy persistent-tensor overlay loader: binds any key present in `tensors` directly to
    /// its already-resident [`Tensor`] (preserving exact device storage and dtype with zero extra
    /// VRAM allocation), while keys absent from `tensors` (e.g., matrices served from an external
    /// `GgmlWeightBank`) receive 0-byte symbolic handles.
    pub fn from_persistent_tensors(tensors: BTreeMap<String, Tensor>) -> Self {
        Self::with_mode(
            LoaderMode::PersistentMap {
                tensors: Arc::new(tensors),
            },
            None,
        )
    }

    /// Deterministic synthetic weight mode (for offline testing and benchmarking).
    pub fn synthetic(lane: QuantLane, seed: u64) -> Self {
        Self::with_mode(LoaderMode::Synthetic { lane, seed }, None)
    }

    /// Live synthetic weight mode bound to an [`Engine`] (CPU or CUDA with automatic `varena`
    /// region packing and streaming).
    pub fn synthetic_on(engine: Arc<Engine>, lane: QuantLane, seed: u64) -> Self {
        let arch = engine.arch();
        let vram = engine.vram_budget_bytes();
        Self::with_mode(LoaderMode::Synthetic { lane, seed }, Some(engine))
            .with_target_arch(arch)
            .with_vram_budget(vram, 512 * 1024 * 1024)
    }

    /// Host-buffer weight map mode for exact CPU numerical parity tests.
    ///
    /// Keys not present in `tensors` fall back to deterministic synthetic values from `seed`.
    pub fn from_host_bytes_map(tensors: BTreeMap<String, Vec<u8>>, seed: u64) -> Self {
        let wrapped = tensors
            .into_iter()
            .map(|(k, v)| (k, Arc::new(v)))
            .collect::<BTreeMap<_, _>>();
        Self::with_mode(
            LoaderMode::HostMap {
                tensors: Arc::new(wrapped),
                metadata: None,
                allow_float_cast: false,
                seed: Some(seed),
            },
            None,
        )
    }

    /// Host-buffer weight map bound to an [`Engine`] (CPU or CUDA) with deterministic synthetic
    /// fallback for keys absent from `tensors`.
    pub fn from_host_bytes_map_on_engine(
        engine: Arc<Engine>,
        tensors: BTreeMap<String, Vec<u8>>,
        seed: u64,
    ) -> Self {
        let arch = engine.arch();
        let vram = engine.vram_budget_bytes();
        let wrapped = tensors
            .into_iter()
            .map(|(k, v)| (k, Arc::new(v)))
            .collect::<BTreeMap<_, _>>();
        Self::with_mode(
            LoaderMode::HostMap {
                tensors: Arc::new(wrapped),
                metadata: None,
                allow_float_cast: false,
                seed: Some(seed),
            },
            Some(engine),
        )
        .with_target_arch(arch)
        .with_vram_budget(vram, 512 * 1024 * 1024)
    }

    /// Strict host-folded weight loader bound to an [`Engine`] (CPU or CUDA).
    ///
    /// Validates every entry's byte length against `(shape, dtype)` upfront and, on a CUDA
    /// [`Engine`], uploads every `pinned_group` / `streamed_blocks` weight group directly into a
    /// GPU weight region (e.g. load-time weight-norm folded FP32 `Conv1d`/`ConvTranspose1d`
    /// tensors for `H3AudioVae`). On a CPU [`Engine`], registers the host bytes directly just like
    /// [`Self::from_host_bytes_map`].
    pub fn from_host_bytes_on_engine(
        engine: Arc<Engine>,
        map: BTreeMap<String, (Vec<u8>, DimVec, DType)>,
    ) -> Result<Self> {
        let mut tensors = BTreeMap::new();
        let mut metadata = BTreeMap::new();
        for (key, (bytes, shape, dtype)) in map {
            let expected = shape.byte_len(dtype)?;
            if bytes.len() != expected {
                return Err(Error::Weights(format!(
                    "from_host_bytes_on_engine: weight {key:?} has {} bytes, expected {expected} for shape {:?} ({dtype})",
                    bytes.len(),
                    shape.as_slice()
                )));
            }
            tensors.insert(key.clone(), Arc::new(bytes));
            metadata.insert(key, (shape, dtype));
        }
        let arch = engine.arch();
        let vram = engine.vram_budget_bytes();
        Ok(Self::with_mode(
            LoaderMode::HostMap {
                tensors: Arc::new(tensors),
                metadata: Some(Arc::new(metadata)),
                allow_float_cast: false,
                seed: None,
            },
            Some(engine),
        )
        .with_target_arch(arch)
        .with_vram_budget(vram, 512 * 1024 * 1024))
    }

    /// Load weights from an in-memory HuggingFace `.safetensors` buffer bound to an [`Engine`]
    /// (CPU, CUDA, or Metal).
    ///
    /// Validates the 8-byte header length prefix, UTF-8 JSON header, tensor dtypes/shapes,
    /// non-overlapping bounds-checked `data_offsets`, and exact `numel * dtype.byte_size()` byte
    /// lengths upfront. Floating-point weights (`F32`, `BF16`, `F16`) automatically convert to
    /// the layer's declared floating-point [`DType`] (e.g. `F32` / `F16` weights loaded into
    /// BF16 [`nn::Linear`] or [`nn::RMSNorm`]), while shape mismatches, missing required keys,
    /// and non-float dtype mismatches fail loudly with [`Error::Weights`].
    pub fn from_safetensors_bytes(engine: Arc<Engine>, bytes: &[u8]) -> Result<Self> {
        let (tensors, metadata) = parse_safetensors_bytes(bytes)?;
        Ok(Self::from_parsed_safetensors(engine, tensors, metadata))
    }

    /// Load weights from a single HuggingFace `.safetensors` file on disk bound to an [`Engine`]
    /// (CPU, CUDA, or Metal).
    pub fn from_safetensors(engine: Arc<Engine>, path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes = std::fs::read(path).map_err(|e| {
            Error::Weights(format!(
                "failed to read safetensors file '{}': {e}",
                path.display()
            ))
        })?;
        Self::from_safetensors_bytes(engine, &bytes)
    }

    /// Load weights from multiple HuggingFace `.safetensors` shard files (e.g.
    /// `model-00001-of-00002.safetensors`, `model-00002-of-00002.safetensors`) bound to an
    /// [`Engine`] (CPU, CUDA, or Metal).
    ///
    /// Rejects empty shard lists and duplicate tensor keys across shards with [`Error::Weights`].
    pub fn from_safetensors_files<I, P>(engine: Arc<Engine>, paths: I) -> Result<Self>
    where
        I: IntoIterator<Item = P>,
        P: AsRef<Path>,
    {
        let mut tensors = BTreeMap::new();
        let mut metadata = BTreeMap::new();
        let mut count = 0usize;
        for path in paths {
            let path = path.as_ref();
            count += 1;
            let bytes = std::fs::read(path).map_err(|e| {
                Error::Weights(format!(
                    "failed to read safetensors shard '{}': {e}",
                    path.display()
                ))
            })?;
            let (shard_tensors, shard_meta) = parse_safetensors_bytes(&bytes).map_err(|e| {
                Error::Weights(format!("in safetensors shard '{}': {e}", path.display()))
            })?;
            for (key, data) in shard_tensors {
                if tensors.contains_key(&key) {
                    return Err(Error::Weights(format!(
                        "duplicate safetensors weight key {key:?} across shards (second occurrence in '{}')",
                        path.display()
                    )));
                }
                tensors.insert(key, data);
            }
            metadata.extend(shard_meta);
        }
        if count == 0 {
            return Err(Error::Weights(
                "from_safetensors_files requires at least one safetensors shard path".into(),
            ));
        }
        Ok(Self::from_parsed_safetensors(engine, tensors, metadata))
    }

    fn from_parsed_safetensors(
        engine: Arc<Engine>,
        tensors: BTreeMap<String, Arc<Vec<u8>>>,
        metadata: BTreeMap<String, (DimVec, DType)>,
    ) -> Self {
        let arch = engine.arch();
        let vram = engine.vram_budget_bytes();
        Self::with_mode(
            LoaderMode::HostMap {
                tensors: Arc::new(tensors),
                metadata: Some(Arc::new(metadata)),
                allow_float_cast: true,
                seed: None,
            },
            Some(engine),
        )
        .with_target_arch(arch)
        .with_vram_budget(vram, 512 * 1024 * 1024)
    }

    /// Checkpoint-backed mode validating presence of required keys and resolving optional keys.
    pub fn from_checkpoint(checkpoint: CheckpointSpec, policy: QuantPolicy) -> Self {
        Self::with_mode(
            LoaderMode::Checkpoint {
                spec: Arc::new(checkpoint),
                policy,
                #[cfg(any(feature = "cuda", feature = "metal"))]
                live_checkpoint: None,
            },
            None,
        )
    }

    /// Ensure only the chunks and repository side-files declared in `needs` are resident locally
    /// via [`Checkpoint::ensure_selection`] BEFORE any `varena` binding or weight read.
    pub fn prefetch_needed(checkpoint: &Checkpoint, needs: &TensorNeedSet) -> Result<()> {
        let selections = needs.to_selections();
        if selections.is_empty() {
            return Ok(());
        }
        checkpoint.ensure_selection(&selections)?;
        Ok(())
    }

    /// Live GPU checkpoint loader binding every `pinned_group` and `streamed_blocks` sequence
    /// directly into `varena` VMM / standalone `DeviceBuf` regions (CUDA) or unified-memory
    /// `MetalBufferHandle` regions (Metal) on `engine`.
    #[cfg(any(feature = "cuda", feature = "metal"))]
    pub fn from_checkpoint_live(
        engine: Arc<Engine>,
        checkpoint: Arc<Checkpoint>,
        component: &str,
        policy: QuantPolicy,
    ) -> Result<Self> {
        let spec = CheckpointSpec::from_header(checkpoint.header(), component)?;
        let arch = engine.arch();
        let vram = engine.vram_budget_bytes();
        Ok(Self::with_mode(
            LoaderMode::Checkpoint {
                spec: Arc::new(spec),
                policy,
                live_checkpoint: Some(checkpoint),
            },
            Some(engine),
        )
        .with_target_arch(arch)
        .with_vram_budget(vram, 512 * 1024 * 1024))
    }

    fn with_mode(mode: LoaderMode, engine: Option<Arc<Engine>>) -> Self {
        Self {
            prefix: String::new(),
            state: Arc::new(Mutex::new(LoaderState {
                mode,
                engine,
                shared_provider: None,
                target_arch: SmArch::Sm89,
                vram_budget_bytes: DEFAULT_VRAM_BUDGET_BYTES,
                activation_budget_bytes: 512 * 1024 * 1024,
                weights: Vec::new(),
                groups: Vec::new(),
                active_group: None,
                active_sub_phase: None,
                next_concat_group_id: 1,
            })),
        }
    }

    pub fn with_shared_weight_provider(self, provider: Arc<dyn SharedWeightProvider>) -> Self {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).shared_provider = Some(provider);
        self
    }
    pub fn shared_weight_provider(&self) -> Option<Arc<dyn SharedWeightProvider>> {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).shared_provider.clone()
    }
    pub fn resolve_shared_weight(&self, key: &str) -> Option<Arc<SharedHostWeightMapping>> {
        self.shared_weight_provider()?.resolve_shared_weight(key)
    }

    /// Configure the VRAM budget and activation estimate used by [`Self::streamed_blocks`]
    /// to verify that at least one single atomic block physically fits in VRAM.
    pub fn with_vram_budget(self, vram_budget_bytes: u64, activation_budget_bytes: u64) -> Self {
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.vram_budget_bytes = vram_budget_bytes;
            st.activation_budget_bytes = activation_budget_bytes;
        }
        self
    }

    /// Configure the target GPU [`SmArch`] used by [`QuantPolicy::resolve_lane`] in checkpoint mode.
    pub fn with_target_arch(self, arch: SmArch) -> Self {
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.target_arch = arch;
        }
        self
    }

    /// Return the configured target GPU [`SmArch`] for this loader.
    pub fn target_arch(&self) -> SmArch {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).target_arch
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
        let mut stored_bytes = logical_bytes;
        let mut aligned_part = align_up_256(logical_bytes);

        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut persistent_override: Option<Tensor> = None;
        let shared_hit = st.shared_provider.as_ref().and_then(|p| p.resolve_shared_weight(&key));
        if let Some(ref mapping) = shared_hit
            && mapping.len() as u64 != logical_bytes
        {
            return Err(Error::Weights(format!(
                "shared weight {key:?} byte length {} != expected {logical_bytes} for shape {:?} ({dtype})",
                mapping.len(),
                shape.as_slice()
            )));
        }
        let (lane, owned_host_data, synthetic_seed) = match &st.mode {
            LoaderMode::Manifest => (QuantLane::Bf16, None, None),
            LoaderMode::DryRunHeader { tensors, unsupported } => {
                if let Some(reason) = unsupported.get(&key) { return Err(Error::Weights(reason.clone())); }
                if let Some(m) = tensors.get(&key) {
                    if m.shape != shape {
                        return Err(Error::Weights(format!("dry-run header tensor {key:?} shape {:?} != {:?}", m.shape.as_slice(), shape.as_slice())));
                    }
                    stored_bytes = m.stored_bytes;
                    aligned_part = m.aligned_stored_bytes;
                    (m.lane, None, None)
                } else if !optional {
                    return Err(Error::Weights(format!("dry-run header missing required weight {key:?}")));
                } else { (QuantLane::Bf16, None, None) }
            }
            LoaderMode::PersistentMap { tensors } => {
                persistent_override = tensors.get(&key).cloned();
                (QuantLane::Bf16, None, None)
            }
            LoaderMode::Synthetic { lane, seed } => (
                if quantizable { *lane } else { QuantLane::Bf16 },
                None,
                Some(*seed),
            ),
            LoaderMode::HostMap {
                tensors,
                metadata,
                allow_float_cast,
                seed,
            } => {
                let mut src_dtype_override = None;
                if let Some(meta) = metadata
                    && let Some(&(exp_shape, exp_dtype)) = meta.get(&key)
                {
                    if exp_shape != shape {
                        return Err(Error::Weights(format!(
                            "host weight {key:?} metadata mismatch: map has shape {:?} ({exp_dtype}), declared {:?} ({dtype})",
                            exp_shape.as_slice(),
                            shape.as_slice()
                        )));
                    }
                    if exp_dtype != dtype {
                        if *allow_float_cast
                            && is_castable_float_dtype(exp_dtype)
                            && is_castable_float_dtype(dtype)
                        {
                            src_dtype_override = Some(exp_dtype);
                        } else {
                            return Err(Error::Weights(format!(
                                "host weight {key:?} metadata mismatch: map has shape {:?} ({exp_dtype}), declared {:?} ({dtype})",
                                exp_shape.as_slice(),
                                shape.as_slice()
                            )));
                        }
                    }
                }
                let found = match (tensors.get(&key), src_dtype_override) {
                    (Some(raw), Some(src_dtype)) => {
                        let f32s = crate::v1::engine::decode_bytes_to_f32(raw, src_dtype)?;
                        let converted = crate::v1::engine::encode_f32_to_bytes(&f32s, dtype)?;
                        Some(Arc::new(converted))
                    }
                    (Some(raw), None) => Some(Arc::clone(raw)),
                    (None, _) => None,
                };
                if let Some(ref bytes) = found {
                    if bytes.len() as u64 != logical_bytes {
                        return Err(Error::Weights(format!(
                            "host weight {key:?} byte length {} != expected {logical_bytes} for shape {:?} ({dtype})",
                            bytes.len(),
                            shape.as_slice()
                        )));
                    }
                } else if seed.is_none() && !optional {
                    return Err(Error::Weights(format!(
                        "host weight map is missing required weight {key:?}"
                    )));
                }
                (QuantLane::Bf16, found, *seed)
            }
            LoaderMode::Checkpoint { spec, policy, .. } => {
                if let Some(reason) = spec.unsupported_keys.get(&key) {
                    return Err(Error::Weights(reason.clone()));
                }
                if !optional && !spec.contains_key(&key) {
                    return Err(Error::Weights(format!(
                        "checkpoint component {:?} is missing required weight {key:?}",
                        spec.component
                    )));
                }
                let stored = spec.lane_for(&key);
                let resolved = if quantizable {
                    policy.resolve_lane(&key, stored, st.target_arch)
                } else {
                    QuantLane::Bf16
                };
                (resolved, None, None)
            }
        };

        let (group_name, region_offset) = if let Some(ref mut grp) = st.active_group {
            let off = usize::try_from(grp.aligned_bytes).map_err(|_| {
                Error::Weights(format!(
                    "weight group {:?} byte offset {} overflows usize",
                    grp.name, grp.aligned_bytes
                ))
            })?;
            let next_logical = grp
                .logical_bytes
                .checked_add(logical_bytes)
                .ok_or_else(|| {
                    Error::Weights(format!(
                        "weight group {:?} logical byte size overflow",
                        grp.name
                    ))
                })?;
            let next_aligned = grp.aligned_bytes.checked_add(aligned_part).ok_or_else(|| {
                Error::Weights(format!(
                    "weight group {:?} aligned byte size overflow",
                    grp.name
                ))
            })?;
            grp.weights.push(key.clone());
            grp.entries.push(ActiveWeightEntry {
                key: key.clone(),
                shape,
                dtype,
                lane,
                logical_bytes,
                concat_group: None,
            });
            grp.logical_bytes = next_logical;
            grp.aligned_bytes = next_aligned;
            (grp.name.clone(), off)
        } else {
            ("ungrouped".to_owned(), 0usize)
        };

        let sub_phase_name = if let Some((ref name, ref mut lb, ref mut ab)) = st.active_sub_phase {
            *lb = lb.checked_add(logical_bytes).ok_or_else(|| {
                Error::Weights(format!("sub_phase {name:?} logical byte size overflow"))
            })?;
            *ab = ab.checked_add(aligned_part).ok_or_else(|| {
                Error::Weights(format!("sub_phase {name:?} aligned byte size overflow"))
            })?;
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
            lane,
        });

        let host_data = match (shared_hit, owned_host_data) {
            (Some(shared), _) => Some(HostWeightData::Shared(shared)),
            (None, Some(owned)) => {
                if let Some(engine) = &st.engine {
                    engine.register_cpu_weight(group_name.clone(), key.clone(), Arc::clone(&owned));
                }
                Some(HostWeightData::Owned(owned))
            }
            (None, None) => {
                if let (Some(engine), Some(seed)) = (&st.engine, synthetic_seed) {
                    engine.register_cpu_weight_seed(group_name.clone(), key.clone(), seed, shape);
                }
                None
            }
        };

        let (tensor, actual_shape, actual_dtype) = if let Some(pt) = persistent_override {
            let s = pt.dim_vec();
            let d = pt.dtype();
            (pt, s, d)
        } else {
            let slice = WeightSlice {
                group: group_name.clone(),
                key: key.clone(),
                byte_offset: region_offset,
                byte_len: logical_bytes as usize,
            };
            (Tensor::from_weight(slice, shape, dtype)?, shape, dtype)
        };
        Ok(WeightTensor {
            key,
            group: group_name,
            sub_phase: sub_phase_name,
            shape: actual_shape,
            dtype: actual_dtype,
            quantizable,
            lane,
            stored_bytes,
            tensor,
            host_data,
            synthetic_seed,
            concat_info: None,
        })
    }

    fn key_present_for_optional(&self, key: &str) -> bool {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        match &st.mode {
            LoaderMode::Manifest | LoaderMode::Synthetic { .. } => true,
            LoaderMode::DryRunHeader { tensors, .. } => tensors.contains_key(key),
            LoaderMode::HostMap { tensors, .. } => tensors.contains_key(key),
            LoaderMode::PersistentMap { tensors } => tensors.contains_key(key),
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

    /// Declare a load-time row-concatenated bias-free linear projection stacking `members`
    /// (`(name, out_features)` pairs) along output rows (`[sum(out_features), in_features]`).
    ///
    /// Every constituent checkpoint key (`<prefix>.<name>.weight`) is declared individually in
    /// [`WeightManifest`] under its original canonical name, preserving exact 1:1 manifest
    /// bijection. When all members resolve to the same row-concatenable lane
    /// (`Int8ConvRot`, `Fp8Rowwise`, `Bf16`, `Fp16`), their weight payloads (and per-row
    /// `"scale"` vectors) are packed contiguously back-to-back inside the owning GPU weight
    /// region with zero extra VRAM or host RAM, executing as a single fused GEMM while
    /// preserving per-member runtime [`crate::v1::adapter::LoraSet`] deltas. Non-concatenable
    /// lanes (e.g. `Nvfp4`, `SvdqNvfp4`, `W4A8ConvRot`) or mixed lanes transparently fall back
    /// to per-member execution.
    pub fn linear_concat_rows(
        &self,
        members: &[(&str, usize)],
        in_features: usize,
    ) -> Result<LinearWeights> {
        if members.is_empty() {
            return Err(Error::Config(
                "linear_concat_rows requires at least one member".into(),
            ));
        }
        if in_features == 0 {
            return Err(Error::Config(
                "linear_concat_rows requires in_features > 0".into(),
            ));
        }
        if members.len() == 1 {
            return self.linear(members[0].0, in_features, members[0].1);
        }

        let mut seen_keys = std::collections::BTreeSet::new();
        let mut total_out = 0usize;
        for &(name, out_f) in members {
            if out_f == 0 {
                return Err(Error::Config(format!(
                    "linear_concat_rows member {name:?} requires out_features > 0"
                )));
            }
            let weight_key = format!("{}.weight", self.full_key(name));
            if !seen_keys.insert(weight_key.clone()) {
                return Err(Error::Config(format!(
                    "linear_concat_rows duplicate member weight key {weight_key:?}"
                )));
            }
            total_out = total_out.checked_add(out_f).ok_or_else(|| {
                Error::Config("linear_concat_rows total out_features overflow".into())
            })?;
        }

        let mut member_specs = Vec::with_capacity(members.len());
        let mut member_keys = Vec::with_capacity(members.len());
        let mut member_names = Vec::with_capacity(members.len());
        let mut row_offset = 0usize;
        for &(name, out_f) in members {
            let module_path = self.full_key(name);
            let lora_target = canonicalize_module_key(&module_path);
            let weight_key = format!("{module_path}.weight");
            let wt = self.register_tensor(
                weight_key.clone(),
                DimVec::from_slice(&[out_f, in_features])?,
                DType::Bf16,
                true,
                false,
                Some(lora_target.clone()),
            )?;
            member_keys.push(weight_key);
            member_names.push(name);
            member_specs.push(ConcatMemberSpec {
                lora_target,
                weight: wt,
                row_offset,
                out_features: out_f,
            });
            row_offset += out_f;
        }

        let first_lane = member_specs[0].weight.lane;
        let same_lane = member_specs.iter().all(|m| m.weight.lane == first_lane);
        let mut is_packed = false;

        if same_lane && is_row_concatenable_lane(first_lane) {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let gid = st.next_concat_group_id;
            st.next_concat_group_id = st.next_concat_group_id.wrapping_add(1).max(1);
            if let Some(ref mut grp) = st.active_group {
                let n_mem = member_specs.len();
                let start = grp.entries.len().saturating_sub(n_mem);
                if grp.entries.len() - start == n_mem
                    && grp.entries[start..]
                        .iter()
                        .zip(member_keys.iter())
                        .all(|(e, k)| &e.key == k)
                {
                    for entry in &mut grp.entries[start..] {
                        entry.concat_group = Some(gid);
                    }
                    is_packed = true;
                }
            }
        }

        let fused_shape = DimVec::from_slice(&[total_out, in_features])?;
        let fused_logical_bytes = fused_shape.byte_len(DType::Bf16)?;
        let fused_key = concat_weight_key(&member_keys);
        let joined = member_names.join("+");
        let fused_lora_target = canonicalize_module_key(&self.full_key(&joined));
        let first_wt = &member_specs[0].weight;
        let group_name = first_wt.group.clone();
        let sub_phase = first_wt.sub_phase.clone();
        let synthetic_seed = first_wt.synthetic_seed;

        let slice = WeightSlice {
            group: group_name.clone(),
            key: fused_key.clone(),
            byte_offset: 0,
            byte_len: fused_logical_bytes,
        };
        let tensor = Tensor::from_weight(slice, fused_shape, DType::Bf16)?;
        let fused_stored_bytes: u64 = member_specs.iter().map(|m| m.weight.stored_bytes).sum();
        let fused_wt = WeightTensor {
            key: fused_key,
            group: group_name,
            sub_phase,
            shape: fused_shape,
            dtype: DType::Bf16,
            quantizable: true,
            lane: if is_packed { first_lane } else { QuantLane::Bf16 },
            stored_bytes: fused_stored_bytes,
            tensor,
            host_data: None,
            synthetic_seed,
            concat_info: Some(Arc::new(ConcatWeightInfo {
                is_packed,
                members: member_specs,
            })),
        };

        Ok(LinearWeights {
            weight: fused_wt,
            bias: None,
            in_features,
            out_features: total_out,
            quantizable: true,
            lora_target: fused_lora_target,
        })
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
        if cfg.groups == 0
            || !cfg.in_channels.is_multiple_of(cfg.groups)
            || !cfg.out_channels.is_multiple_of(cfg.groups)
        {
            return Err(Error::Config(format!(
                "conv2d {name:?}: in_channels {} and out_channels {} must both be divisible by groups {}",
                cfg.in_channels, cfg.out_channels, cfg.groups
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

    /// Declare a 3D video convolution layer (`weight` `[out_c, in_c, kt, kh, kw]` + optional `bias`, BF16).
    pub fn conv3d(&self, name: &str, cfg: Conv3dConfig) -> Result<Conv3dWeights> {
        self.conv3d_dtype(name, cfg, DType::Bf16)
    }

    /// Declare a 3D video convolution layer (`weight` `[out_c, in_c, kt, kh, kw]` + optional `bias`)
    /// with an explicit [`DType`] (e.g. `DType::F32` or `DType::Bf16`).
    pub fn conv3d_dtype(
        &self,
        name: &str,
        cfg: Conv3dConfig,
        dtype: DType,
    ) -> Result<Conv3dWeights> {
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
            dtype,
            false,
            false,
            Some(lora_target.clone()),
        )?;
        let bias = if cfg.bias {
            Some(self.register_tensor(
                format!("{module_path}.bias"),
                DimVec::from_slice(&[cfg.out_channels])?,
                dtype,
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

    /// Declare an RMSNorm weight `[dim]` (BF16).
    pub fn rms_norm(&self, name: &str, dim: usize, eps: f32) -> Result<nn::RMSNorm> {
        self.rms_norm_dtype(name, dim, eps, DType::Bf16)
    }

    /// Inspect a declared small weight tensor (such as a 1D `norm_k.weight` vector) as `Vec<f32>`
    /// at load time for policy classification (e.g. `has_outlier_key_gain`).
    ///
    /// Reads from host-mapped bytes when available, or directly from the live `tensorfs`
    /// `Checkpoint` under `--features cuda`. Returns `None` for manifest dry-runs or synthetic
    /// loaders without materialized host weights.
    pub fn read_weight_f32(&self, weight: &WeightTensor) -> Option<Vec<f32>> {
        if let Some(vals) = weight.host_f32() {
            return Some(vals);
        }
        #[cfg(feature = "cuda")]
        {
            let mode = {
                let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                st.mode.clone()
            };
            if let LoaderMode::Checkpoint {
                spec,
                live_checkpoint: Some(ck),
                ..
            } = mode
                && let Some(t_hdr) = resolve_header_tensor(ck.header(), &spec.component, &weight.key)
            {
                let src_dtype = match t_hdr.dtype.name().to_ascii_uppercase().as_str() {
                    "BF16" => DType::Bf16,
                    "F16" | "FP16" => DType::Fp16,
                    "F32" => DType::F32,
                    _ => return None,
                };
                let raw = ck.read(&spec.component, &t_hdr.key).ok()?;
                return crate::v1::engine::decode_bytes_to_f32(&raw, src_dtype).ok();
            }
        }
        None
    }

    /// Batch-read a slice of small checkpoint weight keys (such as all 50 `norm_k.weight`
    /// vectors for outlier-key classification) in parallel across up to 8 scoped worker threads
    /// when backed by a live `tensorfs` `Checkpoint`. Returns `None` on non-live / CPU / synthetic
    /// loaders so callers fall back cleanly to [`Self::read_weight_f32`].
    pub fn read_checkpoint_weights_f32_batch(&self, keys: &[String]) -> Option<Vec<Option<Vec<f32>>>> {
        #[cfg(feature = "cuda")]
        {
            let mode = {
                let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                st.mode.clone()
            };
            if let LoaderMode::Checkpoint {
                spec,
                live_checkpoint: Some(ck),
                ..
            } = mode
                && ck.header().component(&spec.component).is_some()
            {
                let plan: Vec<Option<(String, DType)>> = keys
                    .iter()
                    .map(|key| {
                        let t_hdr = resolve_header_tensor(ck.header(), &spec.component, key)?;
                        let src_dtype = match t_hdr.dtype.name().to_ascii_uppercase().as_str() {
                            "BF16" => DType::Bf16,
                            "F16" | "FP16" => DType::Fp16,
                            "F32" => DType::F32,
                            _ => return None,
                        };
                        Some((t_hdr.key.clone(), src_dtype))
                    })
                    .collect();

                let workers = std::thread::available_parallelism()
                    .map_or(1, |n| n.get())
                    .min(8)
                    .min(plan.len())
                    .max(1);
                if workers <= 1 {
                    return Some(
                        plan.into_iter()
                            .map(|entry| {
                                let (phys_key, src_dtype) = entry?;
                                let raw = ck.read(&spec.component, &phys_key).ok()?;
                                crate::v1::engine::decode_bytes_to_f32(&raw, src_dtype).ok()
                            })
                            .collect(),
                    );
                }

                let mut out: Vec<Option<Vec<f32>>> = vec![None; plan.len()];
                let chunk_size = plan.len().div_ceil(workers);
                let comp_name = spec.component.as_str();
                std::thread::scope(|s| {
                    for (plan_chunk, out_chunk) in
                        plan.chunks(chunk_size).zip(out.chunks_mut(chunk_size))
                    {
                        let ck_ref = &ck;
                        s.spawn(move || {
                            for (entry, slot) in plan_chunk.iter().zip(out_chunk.iter_mut()) {
                                if let Some((phys_key, src_dtype)) = entry
                                    && let Ok(raw) = ck_ref.read(comp_name, phys_key)
                                    && let Ok(vals) =
                                        crate::v1::engine::decode_bytes_to_f32(&raw, *src_dtype)
                                {
                                    *slot = Some(vals);
                                }
                            }
                        });
                    }
                });
                return Some(out);
            }
        }
        #[cfg(not(feature = "cuda"))]
        let _ = keys;
        None
    }

    /// Declare an RMSNorm weight `[dim]` with an explicit [`DType`] (e.g. `DType::F32` for
    /// 4-for-1 H3 ViT Decoder affine FP32 RMSNorm).
    pub fn rms_norm_dtype(
        &self,
        name: &str,
        dim: usize,
        eps: f32,
        dtype: DType,
    ) -> Result<nn::RMSNorm> {
        let module_path = self.full_key(name);
        let weight = self.register_tensor(
            format!("{module_path}.weight"),
            DimVec::from_slice(&[dim])?,
            dtype,
            false,
            false,
            None,
        )?;
        Ok(nn::RMSNorm {
            weight: Some(weight),
            dim,
            eps,
            zero_center: false,
        })
    }

    /// Declare a zero-centered RMSNorm (`(x / rms) * (1 + weight)`, used by Qwen-Image-2 / Gemma).
    pub fn rms_norm_zero_center(&self, name: &str, dim: usize, eps: f32) -> Result<nn::RMSNorm> {
        Ok(self.rms_norm(name, dim, eps)?.with_zero_center(true))
    }

    /// Declare a spatial 2D channel-wise [`nn::RMSNorm2d`] weight `[channels]` (BF16).
    pub fn rms_norm_2d(&self, name: &str, channels: usize, eps: f32) -> Result<nn::RMSNorm2d> {
        self.rms_norm_2d_dtype(name, channels, eps, DType::Bf16)
    }

    /// Declare a spatial 2D channel-wise [`nn::RMSNorm2d`] weight `[channels]` with explicit [`DType`].
    pub fn rms_norm_2d_dtype(
        &self,
        name: &str,
        channels: usize,
        eps: f32,
        dtype: DType,
    ) -> Result<nn::RMSNorm2d> {
        let module_path = self.full_key(name);
        let weight = self.register_tensor(
            format!("{module_path}.weight"),
            DimVec::from_slice(&[channels])?,
            dtype,
            false,
            false,
            None,
        )?;
        Ok(nn::RMSNorm2d {
            weight: Some(weight),
            bias: None,
            channels,
            eps,
        })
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

    /// Declare a raw parameter tensor at `<prefix>.<name>` (default BF16).
    pub fn tensor(&self, name: &str, shape: impl IntoShape) -> Result<WeightTensor> {
        self.tensor_dtype(name, shape, DType::Bf16)
    }

    /// Declare a raw parameter tensor at `<prefix>.<name>` with explicit [`DType`].
    pub fn tensor_dtype(
        &self,
        name: &str,
        shape: impl IntoShape,
        dtype: DType,
    ) -> Result<WeightTensor> {
        let key = self.full_key(name);
        let shape = shape.into_shape()?;
        self.register_tensor(key, shape, dtype, false, false, None)
    }

    /// Declare a non-quantizable (always BF16) linear projection with bias.
    pub fn linear_bias_no_quant(
        &self,
        name: &str,
        in_features: usize,
        out_features: usize,
    ) -> Result<nn::Linear> {
        self.build_linear(name, in_features, out_features, true, false, false)
    }

    /// Declare a strict-FP32-capable 1D convolution (`weight` `[out_c, in_c/groups, k]` + optional `bias`).
    pub fn conv1d(&self, name: &str, cfg: nn::Conv1dConfig) -> Result<nn::Conv1d> {
        if cfg.groups == 0
            || !cfg.in_channels.is_multiple_of(cfg.groups)
            || !cfg.out_channels.is_multiple_of(cfg.groups)
        {
            return Err(Error::Config(format!(
                "conv1d {name:?}: in_channels {} and out_channels {} must both be divisible by groups {}",
                cfg.in_channels, cfg.out_channels, cfg.groups
            )));
        }
        let module_path = self.full_key(name);
        let lora_target = canonicalize_module_key(&module_path);
        let shape = DimVec::from_slice(&[
            cfg.out_channels,
            cfg.in_channels / cfg.groups,
            cfg.kernel,
        ])?;
        let weight = self.register_tensor(
            format!("{module_path}.weight"),
            shape,
            cfg.dtype,
            false,
            false,
            Some(lora_target.clone()),
        )?;
        let bias = if cfg.bias {
            Some(self.register_tensor(
                format!("{module_path}.bias"),
                DimVec::from_slice(&[cfg.out_channels])?,
                cfg.dtype,
                false,
                false,
                None,
            )?)
        } else {
            None
        };
        Ok(nn::Conv1d {
            weight,
            bias,
            config: cfg,
            lora_target,
        })
    }

    /// Declare a strict-FP32-capable 1D transposed convolution (`weight` `[in_c, out_c/groups, k]` + optional `bias`).
    pub fn conv_transpose1d(
        &self,
        name: &str,
        cfg: nn::ConvTranspose1dConfig,
    ) -> Result<nn::ConvTranspose1d> {
        if cfg.groups == 0
            || !cfg.in_channels.is_multiple_of(cfg.groups)
            || !cfg.out_channels.is_multiple_of(cfg.groups)
        {
            return Err(Error::Config(format!(
                "conv_transpose1d {name:?}: in_channels {} and out_channels {} must both be divisible by groups {}",
                cfg.in_channels, cfg.out_channels, cfg.groups
            )));
        }
        let module_path = self.full_key(name);
        let lora_target = canonicalize_module_key(&module_path);
        let shape = DimVec::from_slice(&[
            cfg.in_channels,
            cfg.out_channels / cfg.groups,
            cfg.kernel,
        ])?;
        let weight = self.register_tensor(
            format!("{module_path}.weight"),
            shape,
            cfg.dtype,
            false,
            false,
            Some(lora_target.clone()),
        )?;
        let bias = if cfg.bias {
            Some(self.register_tensor(
                format!("{module_path}.bias"),
                DimVec::from_slice(&[cfg.out_channels])?,
                cfg.dtype,
                false,
                false,
                None,
            )?)
        } else {
            None
        };
        Ok(nn::ConvTranspose1d {
            weight,
            bias,
            config: cfg,
            lora_target,
        })
    }

    /// Declare a learnable per-channel residual [`nn::LayerScale`] vector `[dim]` (BF16).
    pub fn layer_scale(&self, name: &str, dim: usize) -> Result<nn::LayerScale> {
        self.layer_scale_dtype(name, dim, DType::Bf16)
    }

    /// Declare a learnable per-channel residual [`nn::LayerScale`] vector `[dim]` with an explicit
    /// [`DType`] (e.g. `DType::F32` for 4-for-1 H3 ViT Decoder `scale1`/`scale2`).
    pub fn layer_scale_dtype(
        &self,
        name: &str,
        dim: usize,
        dtype: DType,
    ) -> Result<nn::LayerScale> {
        let key = self.full_key(name);
        let scale =
            self.register_tensor(key, DimVec::from_slice(&[dim])?, dtype, false, false, None)?;
        Ok(nn::LayerScale { scale, dim })
    }

    /// Declare a pre-baked [`nn::AdalnTable`] of shape `[num_rows, num_params, dim]`.
    pub fn adaln_table(
        &self,
        name: &str,
        num_rows: usize,
        num_params: usize,
        dim: usize,
    ) -> Result<nn::AdalnTable> {
        let key = self.full_key(name);
        let table = self.register_tensor(
            key,
            DimVec::from_slice(&[num_rows, num_params, dim])?,
            DType::Bf16,
            false,
            false,
            None,
        )?;
        Ok(nn::AdalnTable {
            table,
            num_rows,
            num_params,
            dim,
        })
    }

    /// Declare a single-row 2D `[num_params, dim]` [`nn::AdalnTable`] (e.g. LTX-2.5
    /// `scale_shift_table` tensors stored without a leading row axis).
    pub fn adaln_table_2d(
        &self,
        name: &str,
        num_params: usize,
        dim: usize,
    ) -> Result<nn::AdalnTable> {
        let key = self.full_key(name);
        let table = self.register_tensor(
            key,
            DimVec::from_slice(&[num_params, dim])?,
            DType::Bf16,
            false,
            false,
            None,
        )?;
        Ok(nn::AdalnTable {
            table,
            num_rows: 1,
            num_params,
            dim,
        })
    }

    /// Define a pinned shared weight group (embedders, shared modulations, final norm/proj).
    ///
    /// Always-hot weights uploaded eagerly at load time with high `varena` residency priority.
    pub fn pinned_group<M>(
        &self,
        name: &str,
        build: impl FnOnce(&WeightLoader) -> Result<M>,
    ) -> Result<PinnedModule<M>> {
        self.load_module_group(name, true, build)
    }

    /// Define a stage-scoped weight group (e.g., vision encoder, VAE encoder/decoder, `wte`,
    /// `lm_head`) that is only pinned during its active [`PinnedModule::with_pinned`] scope.
    ///
    /// Unlike [`Self::pinned_group`], a `stage_group` does NOT eagerly upload at load time and
    /// does NOT mark the `varena` region `high = true`, allowing `varena` to evict cold stage
    /// weights (such as `SigLIP2`, `vae_encoder`, `wte`, `lm_head`) before evicting active
    /// streamed blocks or MoE experts on tight-VRAM GPUs.
    pub fn stage_group<M>(
        &self,
        name: &str,
        build: impl FnOnce(&WeightLoader) -> Result<M>,
    ) -> Result<PinnedModule<M>> {
        self.load_module_group(name, false, build)
    }

    fn load_module_group<M>(
        &self,
        name: &str,
        is_pinned: bool,
        build: impl FnOnce(&WeightLoader) -> Result<M>,
    ) -> Result<PinnedModule<M>> {
        let guard = GroupGuard::enter(&self.state, name, BlockGroupKind::PinnedShared, !is_pinned)?;
        let inner = build(self)?;
        let (manifest, entries) = guard.commit()?;

        #[cfg(any(feature = "cuda", feature = "metal"))]
        let maybe_engine = {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.engine.clone()
        };

        #[cfg(feature = "cuda")]
        let (cuda_region, engine_opt) = {
            if let Some(ref engine) = maybe_engine
                && engine.is_cuda()
            {
                let reg = self.bind_cuda_group(engine, &manifest, &entries, is_pinned)?;
                (Some(reg), Some(Arc::clone(engine)))
            } else {
                (None, None)
            }
        };
        #[cfg(feature = "metal")]
        if let Some(ref engine) = maybe_engine
            && engine.is_metal()
        {
            self.bind_metal_group(engine, &manifest, &entries)?;
        }
        #[cfg(not(feature = "cuda"))]
        let _ = is_pinned;
        #[cfg(not(any(feature = "cuda", feature = "metal")))]
        let _ = entries;

        Ok(PinnedModule {
            manifest,
            inner,
            #[cfg(feature = "cuda")]
            cuda_region,
            #[cfg(feature = "cuda")]
            _engine: engine_opt,
        })
    }

    /// Define a sub-block phase group (e.g. MiniMax-H3 `adaln` / `attn` / `ffn`) for extreme
    /// 6 GiB streaming when one full transformer block exceeds the streaming window.
    pub fn sub_phase<T>(
        &self,
        phase_name: &str,
        build: impl FnOnce(&WeightLoader) -> Result<T>,
    ) -> Result<PhasedWeight<T>> {
        let guard = SubPhaseGuard::enter(&self.state, phase_name)?;
        let inner = build(self)?;
        let (logical_bytes, aligned_bytes) = guard.commit();
        Ok(PhasedWeight {
            phase_name: phase_name.to_owned(),
            logical_bytes,
            aligned_bytes,
            inner,
        })
    }

    /// Define a streamed sequence of transformer/UNet blocks.
    ///
    /// Records each block's 256B-aligned [`BlockGroupManifest`] and verifies single-block physical
    /// fit. Under `--features cuda` with a live CUDA [`Engine`], packs each block into a `varena`
    /// `Region` and ALWAYS arms a `varena::plan::Plan` + async `varena-ahead` lookahead (O(1)
    /// resident hits when all blocks fit, automatic Belady prefix retention + sliding-window
    /// prefetch the instant live VRAM tightens).
    pub fn streamed_blocks<B>(
        &self,
        count: usize,
        name_fn: impl Fn(usize) -> String,
        build: impl Fn(usize, &WeightLoader) -> Result<B>,
    ) -> Result<StreamedBlocks<B>> {
        let seq_guard = StreamedSequenceGuard::enter(&self.state);
        let mut blocks = Vec::with_capacity(count);
        let mut manifests = Vec::with_capacity(count);
        let mut all_entries = Vec::with_capacity(count);
        for idx in 0..count {
            let group_name = name_fn(idx);
            let guard =
                GroupGuard::enter(&self.state, &group_name, BlockGroupKind::StreamedBlock, false)?;
            let block = build(idx, self)?;
            let (manifest, entries) = guard.commit()?;
            blocks.push(block);
            manifests.push(manifest);
            all_entries.push(entries);
        }

        let (is_manifest_mode, vram_budget, activation_budget, pinned_bytes, engine_opt, shared_provider) = {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let pinned: u64 = st
                .groups
                .iter()
                .filter(|g| g.kind == BlockGroupKind::PinnedShared && !g.stage_only)
                .map(|g| g.aligned_bytes)
                .sum();
            (
                matches!(st.mode, LoaderMode::Manifest | LoaderMode::DryRunHeader { .. } | LoaderMode::PersistentMap { .. }),
                st.vram_budget_bytes,
                st.activation_budget_bytes,
                pinned,
                st.engine.clone(),
                st.shared_provider.clone(),
            )
        };
        let block_sizes: Vec<u64> = manifests.iter().map(|m| m.aligned_bytes).collect();
        if !is_manifest_mode {
            validate_single_block_fit(vram_budget, pinned_bytes, activation_budget, &block_sizes)?;
        }

        #[cfg(feature = "metal")]
        if let Some(ref engine) = engine_opt
            && engine.is_metal()
        {
            for (manifest, entries) in manifests.iter().zip(all_entries.iter()) {
                self.bind_metal_group(engine, manifest, entries)?;
            }
        }

        #[cfg(feature = "cuda")]
        let cuda_streaming = if let Some(engine) = engine_opt
            && engine.is_cuda()
        {
            let cuda = engine.cuda_inner()?;
            let mut regions = Vec::with_capacity(manifests.len());
            for (manifest, entries) in manifests.iter().zip(all_entries.iter()) {
                let reg = self.bind_cuda_group(&engine, manifest, entries, false)?;
                regions.push(reg);
            }
            let plan_regions: Vec<Arc<varena::Region>> = regions
                .iter()
                .filter_map(|r| r.varena_region())
                .collect();
            let plan_activated = Arc::new(AtomicBool::new(false));
            // Always construct and register the `varena::Plan` regardless of total VRAM size:
            // O(1) resident hits when all blocks fit, automatic prefix retention + Belady
            // furthest-next-use + async lookahead the instant live VRAM tightens.
            let plan = if should_arm_varena_plan(plan_regions.len()) {
                let p = varena::LoopPlan::new_on_manager(
                    Arc::clone(cuda.varena_device()),
                    vec![("denoise".to_owned(), plan_regions)],
                )
                .map_err(map_varena_err)?;
                cuda.register_vmm_plan(&p, &plan_activated);
                Some(p)
            } else {
                None
            };
            Some(CudaStreamedState {
                plan,
                baked_plan_fp: 0,
                last_plan_lora_fp: 0,
                baked_plan: None,
                baked_plan_activated: Arc::new(AtomicBool::new(false)),
                regions,
                upload: Some(cuda.varena_upload()),
                plan_activated,
                engine,
            })
        } else {
            None
        };
        #[cfg(not(any(feature = "cuda", feature = "metal")))]
        let _ = (all_entries, engine_opt);

        seq_guard.commit();
        Ok(StreamedBlocks {
            blocks,
            manifests,
            total_runs: 0,
            block_id_offset: 0,
            phase_id: 0,
            shared_provider,
            #[cfg(feature = "cuda")]
            cuda_streaming,
        })
    }

    /// Define a 2D bank of independently-streamed MoE experts (`layers * experts_per_layer`
    /// individual `varena::Region`s under `--features cuda`), so sparse routing only pins and
    /// transfers active experts (e.g. 8 of 64 experts per layer during autoregressive decoding).
    pub fn expert_bank<E>(
        &self,
        layers: usize,
        experts_per_layer: usize,
        name_fn: impl Fn(usize, usize) -> String,
        build: impl Fn(usize, usize, &WeightLoader) -> Result<E>,
    ) -> Result<ExpertBank<E>> {
        let total = layers.checked_mul(experts_per_layer).ok_or_else(|| {
            Error::Config(format!(
                "expert_bank size overflow: layers={layers}, experts_per_layer={experts_per_layer}"
            ))
        })?;
        let seq_guard = StreamedSequenceGuard::enter(&self.state);
        let mut experts = Vec::with_capacity(total);
        let mut manifests = Vec::with_capacity(total);
        let mut all_entries = Vec::with_capacity(total);
        for layer in 0..layers {
            for expert in 0..experts_per_layer {
                let group_name = name_fn(layer, expert);
                let guard = GroupGuard::enter(
                    &self.state,
                    &group_name,
                    BlockGroupKind::StreamedBlock,
                    false,
                )?;
                let item = build(layer, expert, self)?;
                let (manifest, entries) = guard.commit()?;
                experts.push(item);
                manifests.push(manifest);
                all_entries.push(entries);
            }
        }

        let pinned_shared_bytes: u64 = self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .groups
            .iter()
            .filter(|g| g.kind == BlockGroupKind::PinnedShared && !g.stage_only)
            .map(|g| g.aligned_bytes)
            .fold(0u64, u64::saturating_add);

        #[cfg(any(feature = "cuda", feature = "metal"))]
        let engine_opt = {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.engine.clone()
        };

        #[cfg(feature = "metal")]
        if let Some(ref engine) = engine_opt
            && engine.is_metal()
        {
            for (manifest, entries) in manifests.iter().zip(all_entries.iter()) {
                self.bind_metal_group(engine, manifest, entries)?;
            }
        }

        #[cfg(feature = "cuda")]
        let cuda_bank = if let Some(engine) = engine_opt
            && engine.is_cuda()
        {
            let cuda = engine.cuda_inner()?;
            let mut regions = Vec::with_capacity(manifests.len());
            for (manifest, entries) in manifests.iter().zip(all_entries.iter()) {
                let reg = self.bind_cuda_group(&engine, manifest, entries, false)?;
                regions.push(reg);
            }
            Some(CudaExpertBankState {
                regions,
                upload: Some(cuda.varena_upload()),
                engine,
            })
        } else {
            None
        };
        #[cfg(not(any(feature = "cuda", feature = "metal")))]
        let _ = all_entries;

        seq_guard.commit();
        Ok(ExpertBank {
            layers,
            experts_per_layer,
            experts,
            manifests,
            pinned_shared_bytes,
            total_runs: AtomicU64::new(0),
            #[cfg(feature = "cuda")]
            cuda_bank,
        })
    }

    #[cfg(feature = "cuda")]
    fn bind_cuda_group(
        &self,
        engine: &Arc<Engine>,
        manifest: &BlockGroupManifest,
        entries: &[ActiveWeightEntry],
        is_pinned: bool,
    ) -> Result<Arc<BoundBlockRegion>> {
        let cuda = engine.cuda_inner()?;
        let mode_snapshot = {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.mode.clone()
        };
        let layout = build_cuda_region_layout(manifest, entries, &mode_snapshot)?;

        let region = {
            let rt = cuda.runtime().lock().unwrap_or_else(|e| e.into_inner());
            let vdev = cuda.varena_device();
            let upload = cuda.varena_upload();
            let set_name = if is_pinned {
                "pinned"
            } else if manifest.stage_only {
                "stage"
            } else {
                "denoise"
            };
            match &mode_snapshot {
                LoaderMode::Checkpoint {
                    spec,
                    live_checkpoint: Some(ck),
                    ..
                } => {
                    let (reg, _disk_bytes) = BoundBlockRegion::from_checkpoint_varena(
                        &rt,
                        vdev,
                        upload,
                        ck,
                        &spec.component,
                        layout,
                        set_name,
                    )?;
                    reg
                }
                LoaderMode::HostMap {
                    tensors,
                    metadata,
                    allow_float_cast,
                    seed,
                } => {
                    let resolved;
                    let map_ref = if *allow_float_cast {
                        resolved = resolve_host_map_for_entries(
                            entries,
                            tensors,
                            metadata.as_deref(),
                        )?;
                        &resolved
                    } else {
                        tensors.as_ref()
                    };
                    BoundBlockRegion::from_host_bytes_varena(
                        &rt, vdev, upload, layout, map_ref, *seed, set_name,
                    )?
                }
                LoaderMode::Synthetic { seed, .. } => BoundBlockRegion::from_synthetic_varena(
                    &rt, vdev, upload, layout, *seed, set_name,
                )?,
                _ => BoundBlockRegion::from_synthetic_varena(
                    &rt, vdev, upload, layout, 0, set_name,
                )?,
            }
        };

        if is_pinned {
            let _ = region.set_high(true);
            let _warm = region.acquire_pin(cuda.copy_stream())?;
            let _ = engine.sync_copy();
        }
        let arc_reg = Arc::new(region);
        cuda.register_weight_region(manifest.name.clone(), Arc::clone(&arc_reg));
        Ok(arc_reg)
    }

    #[cfg(feature = "metal")]
    fn bind_metal_group(
        &self,
        engine: &Arc<Engine>,
        manifest: &BlockGroupManifest,
        entries: &[ActiveWeightEntry],
    ) -> Result<()> {
        let metal = engine.metal_inner()?;
        let mode_snapshot = {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.mode.clone()
        };
        let mut bound = std::collections::HashMap::with_capacity(entries.len());

        let load_metal_entry =
            |entry: &ActiveWeightEntry| -> Result<(Vec<u8>, Option<varena::chunk_slab::ChunkSha256>, usize)> {
                let expected_bytes = usize::try_from(entry.logical_bytes).map_err(|_| {
                    Error::Weights(format!(
                        "weight {:?} byte length {} exceeds usize",
                        entry.key, entry.logical_bytes
                    ))
                })?;

                let (bytes, chunk_sha) = match &mode_snapshot {
                    LoaderMode::Checkpoint {
                        spec,
                        live_checkpoint: Some(ck),
                        ..
                    } => {
                        ck.header().component(&spec.component).ok_or_else(|| {
                            Error::Weights(format!(
                                "checkpoint missing component {:?}",
                                spec.component
                            ))
                        })?;
                        let t_hdr = resolve_header_tensor(ck.header(), &spec.component, &entry.key)
                            .ok_or_else(|| {
                                Error::Weights(format!(
                                    "Metal weight {:?} missing from component {:?}",
                                    entry.key, spec.component
                                ))
                            })?;
                        let loc_sha = match &t_hdr.body {
                            Body::Data(loc) => {
                                let chunk_hdr = ck.header().chunks.get(loc.chunk as usize);
                                chunk_hdr.and_then(|c| {
                                    if loc.offset == 0 && loc.length == c.length {
                                        varena::chunk_slab::parse_chunk_sha256(&c.sha256)
                                    } else {
                                        None
                                    }
                                })
                            }
                            Body::Encoded { .. } => {
                                return Err(Error::Unsupported(format!(
                                    "Metal Phase 1A does not yet decode quantized encoded weight {:?} (use BF16/FP16/FP32 checkpoint)",
                                    entry.key
                                )));
                            }
                        };
                        let src_dtype_name = t_hdr.dtype.name();
                        validate_checkpoint_tensor_numel(
                            &entry.key,
                            &t_hdr.shape,
                            &entry.shape,
                            src_dtype_name,
                            entry.dtype,
                        )?;
                        let raw = ck.read(&spec.component, &t_hdr.key)?;
                        let src_dtype = match src_dtype_name {
                            "BF16" => DType::Bf16,
                            "F16" => DType::Fp16,
                            "F32" => DType::F32,
                            other => {
                                return Err(Error::Unsupported(format!(
                                    "Metal weight {:?} unsupported source dtype {other}",
                                    entry.key
                                )));
                            }
                        };
                        let converted = if src_dtype == entry.dtype {
                            raw
                        } else {
                            let f32s = crate::v1::engine::decode_bytes_to_f32(&raw, src_dtype)?;
                            crate::v1::engine::encode_f32_to_bytes(&f32s, entry.dtype)?
                        };
                        let sha = if src_dtype == entry.dtype {
                            loc_sha
                        } else {
                            None
                        };
                        (converted, sha)
                    }
                    LoaderMode::HostMap {
                        tensors,
                        metadata,
                        allow_float_cast,
                        seed,
                    } => {
                        if let Some(buf) = tensors.get(&entry.key) {
                            let bytes = if *allow_float_cast
                                && let Some(meta) = metadata.as_deref()
                                && let Some(&(_, src_dtype)) = meta.get(&entry.key)
                                && src_dtype != entry.dtype
                                && is_castable_float_dtype(src_dtype)
                                && is_castable_float_dtype(entry.dtype)
                            {
                                let f32s =
                                    crate::v1::engine::decode_bytes_to_f32(buf, src_dtype)?;
                                crate::v1::engine::encode_f32_to_bytes(&f32s, entry.dtype)?
                            } else {
                                buf.as_ref().clone()
                            };
                            (bytes, None)
                        } else {
                            let numel = entry.shape.numel()?;
                            let vals = crate::v1::engine::synthesize_weight_f32(
                                &entry.key,
                                seed.unwrap_or(0x57A5_5E11),
                                numel,
                                entry.shape.as_slice(),
                            );
                            (crate::v1::engine::encode_f32_to_bytes(&vals, entry.dtype)?, None)
                        }
                    }
                    LoaderMode::Synthetic { seed, .. } => {
                        let numel = entry.shape.numel()?;
                        let vals = crate::v1::engine::synthesize_weight_f32(
                            &entry.key,
                            *seed,
                            numel,
                            entry.shape.as_slice(),
                        );
                        (crate::v1::engine::encode_f32_to_bytes(&vals, entry.dtype)?, None)
                    }
                    _ => {
                        let numel = entry.shape.numel()?;
                        let vals = crate::v1::engine::synthesize_weight_f32(
                            &entry.key,
                            0,
                            numel,
                            entry.shape.as_slice(),
                        );
                        (crate::v1::engine::encode_f32_to_bytes(&vals, entry.dtype)?, None)
                    }
                };

                if bytes.len() != expected_bytes {
                    return Err(Error::Weights(format!(
                        "Metal weight {:?} byte length {} != expected {expected_bytes}",
                        entry.key,
                        bytes.len()
                    )));
                }
                Ok((bytes, chunk_sha, expected_bytes))
            };

        let mut i = 0usize;
        while i < entries.len() {
            if let Some(gid) = entries[i].concat_group {
                let mut j = i + 1;
                while j < entries.len() && entries[j].concat_group == Some(gid) {
                    j += 1;
                }
                if j - i >= 2 {
                    let group = &entries[i..j];
                    let mut member_keys = Vec::with_capacity(group.len());
                    let mut spans = Vec::with_capacity(group.len());
                    let mut combined = Vec::new();
                    for entry in group {
                        let (bytes, _sha, expected_bytes) = load_metal_entry(entry)?;
                        let off = combined.len();
                        combined.extend_from_slice(&bytes);
                        member_keys.push(entry.key.clone());
                        spans.push((entry.key.clone(), off, expected_bytes));
                    }
                    let handle = metal
                        .pool()
                        .alloc_with_bytes(&combined)
                        .map_err(map_metal_err)?;
                    for (key, off, len) in spans {
                        bound.insert(key, (Arc::clone(&handle), off, len));
                    }
                    bound.insert(concat_weight_key(&member_keys), (handle, 0usize, combined.len()));
                    i = j;
                    continue;
                }
            }

            let entry = &entries[i];
            let (bytes, chunk_sha, expected_bytes) = load_metal_entry(entry)?;
            let handle = if let Some(sha) = chunk_sha {
                metal
                    .pool()
                    .get_or_alloc_chunk(sha, &bytes)
                    .map_err(map_metal_err)?
                    .0
            } else {
                metal
                    .pool()
                    .alloc_with_bytes(&bytes)
                    .map_err(map_metal_err)?
            };
            bound.insert(entry.key.clone(), (handle, 0usize, expected_bytes));
            i += 1;
        }

        metal.register_weight_group(manifest.name.clone(), bound);
        Ok(())
    }

    /// Snapshot the complete single-source-of-truth [`WeightManifest`] collected so far.
    pub fn finish_manifest(&self) -> WeightManifest {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        WeightManifest {
            weights: st.weights.clone(),
            groups: st.groups.clone(),
        }
    }

    /// Dominant execution [`QuantLane`] across quantizable weights registered so far (by logical
    /// byte share), defaulting to [`QuantLane::Bf16`] when no quantized lane is active.
    pub fn dominant_lane(&self) -> QuantLane {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut counts: BTreeMap<QuantLane, u64> = BTreeMap::new();
        for w in &st.weights {
            if !w.quantizable {
                continue;
            }
            *counts.entry(w.lane).or_insert(0) = counts
                .get(&w.lane)
                .copied()
                .unwrap_or(0)
                .saturating_add(w.logical_bytes);
        }
        counts
            .into_iter()
            .max_by_key(|&(_, bytes)| bytes)
            .map_or(QuantLane::Bf16, |(lane, _)| lane)
    }
}

/// Maximum accepted `.safetensors` JSON header byte length (100 MiB, matching the HuggingFace
/// `safetensors` reference implementation and `tensorfs`).
const MAX_SAFETENSORS_HEADER_BYTES: u64 = 100 * 1024 * 1024;

#[derive(Deserialize)]
struct SafetensorsEntry {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}

type ParsedSafetensors = (
    BTreeMap<String, Arc<Vec<u8>>>,
    BTreeMap<String, (DimVec, DType)>,
);

#[inline]
fn is_castable_float_dtype(dtype: DType) -> bool {
    matches!(dtype, DType::F32 | DType::Bf16 | DType::Fp16)
}

fn parse_safetensors_dtype(name: &str, raw: &str) -> Result<DType> {
    match raw {
        "F32" => Ok(DType::F32),
        "BF16" => Ok(DType::Bf16),
        "F16" => Ok(DType::Fp16),
        "F8_E4M3" => Ok(DType::Fp8E4m3),
        "I8" => Ok(DType::I8),
        "I32" => Ok(DType::I32),
        "I64" => Ok(DType::I64),
        "U8" => Ok(DType::U8),
        other => Err(Error::Weights(format!(
            "safetensors tensor {name:?}: unsupported dtype {other:?}"
        ))),
    }
}

fn parse_safetensors_bytes(bytes: &[u8]) -> Result<ParsedSafetensors> {
    let header_len_bytes: [u8; 8] = bytes
        .get(..8)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| {
            Error::Weights(format!(
                "safetensors buffer truncated: {} bytes (need at least 8-byte header length prefix)",
                bytes.len()
            ))
        })?;
    let header_len = u64::from_le_bytes(header_len_bytes);
    if header_len == 0 || header_len > MAX_SAFETENSORS_HEADER_BYTES {
        return Err(Error::Weights(format!(
            "safetensors header length {header_len} out of bounds (must be 1..={MAX_SAFETENSORS_HEADER_BYTES})"
        )));
    }
    let data_start_u64 = 8u64.checked_add(header_len).ok_or_else(|| {
        Error::Weights(format!(
            "safetensors header length {header_len} overflows offset"
        ))
    })?;
    let file_len = bytes.len() as u64;
    if data_start_u64 > file_len {
        return Err(Error::Weights(format!(
            "safetensors header length {header_len} exceeds total buffer length {file_len}"
        )));
    }
    let data_start = usize::try_from(data_start_u64).map_err(|_| {
        Error::Weights(format!(
            "safetensors data start offset {data_start_u64} exceeds usize"
        ))
    })?;
    let header_str = std::str::from_utf8(&bytes[8..data_start])
        .map_err(|e| Error::Weights(format!("safetensors header is not valid UTF-8: {e}")))?;
    let mut doc: BTreeMap<String, serde_json::Value> =
        serde_json::from_str(header_str).map_err(|e| {
            Error::Weights(format!(
                "safetensors header is not a valid JSON object: {e}"
            ))
        })?;
    doc.remove("__metadata__");

    let data_len = file_len - data_start_u64;
    let mut descriptors: Vec<(u64, u64, String, DimVec, DType)> = Vec::with_capacity(doc.len());

    for (name, value) in doc {
        let entry: SafetensorsEntry = serde_json::from_value(value).map_err(|e| {
            Error::Weights(format!(
                "safetensors tensor {name:?}: invalid header entry: {e}"
            ))
        })?;
        let dtype = parse_safetensors_dtype(&name, &entry.dtype)?;
        let mut dims = Vec::with_capacity(entry.shape.len());
        for &d in &entry.shape {
            let dim = usize::try_from(d).map_err(|_| {
                Error::Weights(format!(
                    "safetensors tensor {name:?}: dimension {d} overflows usize"
                ))
            })?;
            dims.push(dim);
        }
        let shape = DimVec::from_slice(&dims)
            .map_err(|e| Error::Weights(format!("safetensors tensor {name:?}: {e}")))?;
        let expected_bytes = shape
            .byte_len(dtype)
            .map_err(|e| Error::Weights(format!("safetensors tensor {name:?}: {e}")))?;
        let [start, end] = entry.data_offsets;
        if start > end {
            return Err(Error::Weights(format!(
                "safetensors tensor {name:?}: invalid data_offsets [{start}, {end}] (start > end)"
            )));
        }
        // Compare relative to `data_len` before adding `data_start` to prevent u64 wraparound.
        if end > data_len {
            return Err(Error::Weights(format!(
                "safetensors tensor {name:?}: data_offsets [{start}, {end}] exceed payload length {data_len}"
            )));
        }
        let span_len = end - start;
        if span_len != expected_bytes as u64 {
            return Err(Error::Weights(format!(
                "safetensors tensor {name:?}: data_offsets span {span_len} bytes, expected {expected_bytes} bytes for shape {:?} ({dtype})",
                shape.as_slice()
            )));
        }
        descriptors.push((start, end, name, shape, dtype));
    }

    // Validate non-overlapping spans BEFORE copying any tensor payload bytes so crafted headers
    // with many overlapping spans cannot amplify allocations beyond `data_len`.
    descriptors.sort_unstable_by_key(|d| (d.0, d.1));
    if let Some(pair) = descriptors.windows(2).find(|w| w[0].1 > w[1].0) {
        return Err(Error::Weights(format!(
            "safetensors overlapping data_offsets: {:?} [{}..{}] overlaps {:?} [{}..{}]",
            pair[0].2, pair[0].0, pair[0].1, pair[1].2, pair[1].0, pair[1].1
        )));
    }

    let mut tensors = BTreeMap::new();
    let mut metadata = BTreeMap::new();
    for (start, end, name, shape, dtype) in descriptors {
        let abs_start = data_start + start as usize;
        let abs_end = data_start + end as usize;
        tensors.insert(name.clone(), Arc::new(bytes[abs_start..abs_end].to_vec()));
        metadata.insert(name, (shape, dtype));
    }

    Ok((tensors, metadata))
}

#[cfg(feature = "cuda")]
fn resolve_host_map_for_entries(
    entries: &[ActiveWeightEntry],
    tensors: &BTreeMap<String, Arc<Vec<u8>>>,
    metadata: Option<&BTreeMap<String, (DimVec, DType)>>,
) -> Result<BTreeMap<String, Arc<Vec<u8>>>> {
    let mut out = BTreeMap::new();
    for entry in entries {
        if let Some(raw) = tensors.get(&entry.key) {
            let resolved = if let Some(meta) = metadata
                && let Some(&(_, src_dtype)) = meta.get(&entry.key)
                && src_dtype != entry.dtype
                && is_castable_float_dtype(src_dtype)
                && is_castable_float_dtype(entry.dtype)
            {
                let f32s = crate::v1::engine::decode_bytes_to_f32(raw, src_dtype)?;
                Arc::new(crate::v1::engine::encode_f32_to_bytes(&f32s, entry.dtype)?)
            } else {
                Arc::clone(raw)
            };
            out.insert(entry.key.clone(), resolved);
        }
    }
    Ok(out)
}

#[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
fn validate_checkpoint_tensor_numel(
    key: &str,
    ckpt_shape: &[u64],
    expected_shape: &DimVec,
    src_dtype: &str,
    expected_dtype: DType,
) -> Result<()> {
    let expected_numel = expected_shape.numel()? as u64;
    let ckpt_numel = ckpt_shape
        .iter()
        .try_fold(1u64, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| {
            Error::Weights(format!(
                "tensor {key:?}: checkpoint shape {ckpt_shape:?} element count overflows u64"
            ))
        })?;
    if ckpt_numel != expected_numel {
        return Err(Error::Weights(format!(
            "tensor {key:?}: checkpoint shape {ckpt_shape:?} ({ckpt_numel} elements, {src_dtype}) != expected shape {:?} ({expected_numel} elements, {expected_dtype})",
            expected_shape.as_slice()
        )));
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn try_pack_cuda_concat_group(
    group: &[ActiveWeightEntry],
    mode: &LoaderMode,
    cursor: &mut u64,
    raw_stored_bytes: &mut u64,
    logical_bytes: &mut u64,
    dominant_lane: &mut QuantLane,
    tensors: &mut Vec<BoundTensor>,
) -> Result<bool> {
    if group.len() < 2 {
        return Ok(false);
    }
    let lane = group[0].lane;
    if !is_row_concatenable_lane(lane) {
        return Ok(false);
    }
    if group[0].shape.len() != 2 {
        return Ok(false);
    }
    let dtype = group[0].dtype;
    let in_dim = group[0].shape[1] as u64;
    if !group.iter().all(|e| {
        e.lane == lane && e.dtype == dtype && e.shape.len() == 2 && e.shape[1] as u64 == in_dim
    }) {
        return Ok(false);
    }

    match lane {
        QuantLane::Int8ConvRot | QuantLane::Fp8Rowwise => {
            let mut templates: Vec<(BoundPart, BoundPart)> = Vec::with_capacity(group.len());
            for e in group {
                let out_dim = e.shape[0] as u64;
                let expected_w_len = out_dim * in_dim;
                let expected_s_len = out_dim * 4;
                if let LoaderMode::Checkpoint {
                    spec,
                    live_checkpoint: Some(ck),
                    ..
                } = mode
                    && let Some(t_hdr) = resolve_header_tensor(ck.header(), &spec.component, &e.key)
                {
                    let Body::Encoded {
                        parts: enc_parts, ..
                    } = &t_hdr.body
                    else {
                        return Ok(false);
                    };
                    if enc_parts.len() != 2 {
                        return Ok(false);
                    }
                    let Some(w_p) = enc_parts.iter().find(|p| p.role == "weight") else {
                        return Ok(false);
                    };
                    let Some(s_p) = enc_parts.iter().find(|p| p.role == "scale") else {
                        return Ok(false);
                    };
                    if w_p.length != expected_w_len || s_p.length != expected_s_len {
                        return Ok(false);
                    }
                    templates.push((
                        BoundPart {
                            role: w_p.role.clone(),
                            dtype: w_p.dtype.name().to_owned(),
                            shape: w_p.shape.clone(),
                            region_offset: 0,
                            length: w_p.length,
                            chunk: w_p.chunk,
                            chunk_offset: w_p.offset,
                        },
                        BoundPart {
                            role: s_p.role.clone(),
                            dtype: s_p.dtype.name().to_owned(),
                            shape: s_p.shape.clone(),
                            region_offset: 0,
                            length: s_p.length,
                            chunk: s_p.chunk,
                            chunk_offset: s_p.offset,
                        },
                    ));
                } else {
                    templates.push((
                        BoundPart {
                            role: "weight".into(),
                            dtype: if lane == QuantLane::Fp8Rowwise {
                                "fp8_e4m3".into()
                            } else {
                                "i8".into()
                            },
                            shape: e.shape.to_u64_vec(),
                            region_offset: 0,
                            length: expected_w_len,
                            chunk: 0,
                            chunk_offset: 0,
                        },
                        BoundPart {
                            role: "scale".into(),
                            dtype: "f32".into(),
                            shape: vec![out_dim],
                            region_offset: 0,
                            length: expected_s_len,
                            chunk: 0,
                            chunk_offset: 0,
                        },
                    ));
                }
            }

            let base_w = align_up_256(*cursor);
            let mut w_cursor = base_w;
            for (w_part, _) in &mut templates {
                w_part.region_offset = w_cursor;
                w_cursor += w_part.length;
            }
            let base_s = align_up_256(w_cursor);
            let mut s_cursor = base_s;
            for (_, s_part) in &mut templates {
                s_part.region_offset = s_cursor;
                s_cursor += s_part.length;
            }
            *cursor = s_cursor;
            *dominant_lane = lane;

            for (e, (w_part, s_part)) in group.iter().zip(templates) {
                let t_stored = w_part.length + s_part.length;
                *raw_stored_bytes += t_stored;
                *logical_bytes += e.logical_bytes;
                tensors.push(BoundTensor {
                    key: e.key.clone(),
                    logical_dtype: e.dtype.to_string(),
                    logical_shape: e.shape.to_u64_vec(),
                    lane: e.lane,
                    stored_bytes: t_stored,
                    logical_bytes: e.logical_bytes,
                    parts: vec![w_part, s_part],
                });
            }
            Ok(true)
        }
        QuantLane::Bf16 | QuantLane::Fp16 => {
            let mut templates: Vec<BoundPart> = Vec::with_capacity(group.len());
            for e in group {
                let shape_u64 = e.shape.to_u64_vec();
                if let LoaderMode::Checkpoint {
                    spec,
                    live_checkpoint: Some(ck),
                    ..
                } = mode
                    && let Some(t_hdr) = resolve_header_tensor(ck.header(), &spec.component, &e.key)
                {
                    match &t_hdr.body {
                        Body::Data(loc) => {
                            let src_dtype = t_hdr.dtype.name();
                            validate_checkpoint_tensor_numel(
                                &e.key,
                                &t_hdr.shape,
                                &e.shape,
                                src_dtype,
                                e.dtype,
                            )?;
                            let needs_conv_perm = crate::raw_weights::is_channels_last_conv_perm(
                                &t_hdr.shape,
                                &shape_u64,
                            );
                            let (role, stored_dtype, len) = if e.dtype == DType::Bf16
                                && (!src_dtype.eq_ignore_ascii_case("BF16") || needs_conv_perm)
                            {
                                ("convert_bf16".to_owned(), "bf16".to_owned(), e.logical_bytes)
                            } else if e.dtype == DType::F32
                                && (!src_dtype.eq_ignore_ascii_case("F32") || needs_conv_perm)
                            {
                                ("convert_f32".to_owned(), "f32".to_owned(), e.logical_bytes)
                            } else {
                                if loc.length != e.logical_bytes {
                                    return Err(Error::Weights(format!(
                                        "tensor {:?}: checkpoint plain dtype {src_dtype} byte length {} != expected {} B for {:?} ({})",
                                        e.key,
                                        loc.length,
                                        e.logical_bytes,
                                        e.shape.as_slice(),
                                        e.dtype
                                    )));
                                }
                                (String::new(), src_dtype.to_owned(), loc.length)
                            };
                            templates.push(BoundPart {
                                role,
                                dtype: stored_dtype,
                                shape: shape_u64,
                                region_offset: 0,
                                length: len,
                                chunk: loc.chunk,
                                chunk_offset: loc.offset,
                            });
                        }
                        Body::Encoded { .. } if e.lane == QuantLane::Bf16 => {
                            validate_checkpoint_tensor_numel(
                                &e.key,
                                &t_hdr.shape,
                                &e.shape,
                                t_hdr.dtype.name(),
                                e.dtype,
                            )?;
                            let (role, stored_dtype) = if e.dtype == DType::F32 {
                                ("convert_f32".to_owned(), "f32".to_owned())
                            } else {
                                ("decoded_bf16".to_owned(), "bf16".to_owned())
                            };
                            templates.push(BoundPart {
                                role,
                                dtype: stored_dtype,
                                shape: shape_u64,
                                region_offset: 0,
                                length: e.logical_bytes,
                                chunk: 0,
                                chunk_offset: 0,
                            });
                        }
                        _ => return Ok(false),
                    }
                } else {
                    templates.push(BoundPart {
                        role: String::new(),
                        dtype: e.dtype.to_string(),
                        shape: shape_u64,
                        region_offset: 0,
                        length: e.logical_bytes,
                        chunk: 0,
                        chunk_offset: 0,
                    });
                }
            }

            let base_w = align_up_256(*cursor);
            let mut w_cursor = base_w;
            for part in &mut templates {
                part.region_offset = w_cursor;
                w_cursor += part.length;
            }
            *cursor = w_cursor;
            if lane != QuantLane::Bf16 {
                *dominant_lane = lane;
            }

            for (e, part) in group.iter().zip(templates) {
                let t_stored = part.length;
                *raw_stored_bytes += t_stored;
                *logical_bytes += e.logical_bytes;
                tensors.push(BoundTensor {
                    key: e.key.clone(),
                    logical_dtype: e.dtype.to_string(),
                    logical_shape: e.shape.to_u64_vec(),
                    lane: e.lane,
                    stored_bytes: t_stored,
                    logical_bytes: e.logical_bytes,
                    parts: vec![part],
                });
            }
            Ok(true)
        }
        _ => Ok(false),
    }
}

#[cfg(feature = "cuda")]
fn pack_cuda_single_entry(
    e: &ActiveWeightEntry,
    mode: &LoaderMode,
    cursor: &mut u64,
    raw_stored_bytes: &mut u64,
    logical_bytes: &mut u64,
    dominant_lane: &mut QuantLane,
    tensors: &mut Vec<BoundTensor>,
) -> Result<()> {
    if e.lane != QuantLane::Bf16 {
        *dominant_lane = e.lane;
    }
    let shape_u64 = e.shape.to_u64_vec();
    let dtype_str = e.dtype.to_string();
    let mut parts = Vec::new();
    let mut t_stored = 0u64;

    if let LoaderMode::Checkpoint {
        spec,
        live_checkpoint: Some(ck),
        ..
    } = mode
        && let Some(t_hdr) = resolve_header_tensor(ck.header(), &spec.component, &e.key)
    {
        match &t_hdr.body {
            Body::Data(loc) => {
                let off = align_up_256(*cursor);
                let src_dtype = t_hdr.dtype.name();
                validate_checkpoint_tensor_numel(
                    &e.key,
                    &t_hdr.shape,
                    &e.shape,
                    src_dtype,
                    e.dtype,
                )?;
                let needs_conv_perm =
                    crate::raw_weights::is_channels_last_conv_perm(&t_hdr.shape, &shape_u64);
                let (role, stored_dtype, len) = if e.dtype == DType::Bf16
                    && (!src_dtype.eq_ignore_ascii_case("BF16") || needs_conv_perm)
                {
                    ("convert_bf16".to_owned(), "bf16".to_owned(), e.logical_bytes)
                } else if e.dtype == DType::F32
                    && (!src_dtype.eq_ignore_ascii_case("F32") || needs_conv_perm)
                {
                    ("convert_f32".to_owned(), "f32".to_owned(), e.logical_bytes)
                } else {
                    if loc.length != e.logical_bytes {
                        return Err(Error::Weights(format!(
                            "tensor {:?}: checkpoint plain dtype {src_dtype} byte length {} != expected {} B for {:?} ({})",
                            e.key,
                            loc.length,
                            e.logical_bytes,
                            e.shape.as_slice(),
                            e.dtype
                        )));
                    }
                    (String::new(), src_dtype.to_owned(), loc.length)
                };
                parts.push(BoundPart {
                    role,
                    dtype: stored_dtype,
                    shape: shape_u64.clone(),
                    region_offset: off,
                    length: len,
                    chunk: loc.chunk,
                    chunk_offset: loc.offset,
                });
                *cursor = off + len;
                t_stored = len;
            }
            Body::Encoded { parts: enc_parts, .. } => {
                if e.lane == QuantLane::Bf16 {
                    validate_checkpoint_tensor_numel(
                        &e.key,
                        &t_hdr.shape,
                        &e.shape,
                        t_hdr.dtype.name(),
                        e.dtype,
                    )?;
                    let off = align_up_256(*cursor);
                    let (role, stored_dtype) = if e.dtype == DType::F32 {
                        ("convert_f32".to_owned(), "f32".to_owned())
                    } else {
                        ("decoded_bf16".to_owned(), "bf16".to_owned())
                    };
                    parts.push(BoundPart {
                        role,
                        dtype: stored_dtype,
                        shape: shape_u64.clone(),
                        region_offset: off,
                        length: e.logical_bytes,
                        chunk: 0,
                        chunk_offset: 0,
                    });
                    *cursor = off + e.logical_bytes;
                    t_stored = e.logical_bytes;
                } else {
                    for p in enc_parts {
                        let off = align_up_256(*cursor);
                        parts.push(BoundPart {
                            role: p.role.clone(),
                            dtype: p.dtype.name().to_owned(),
                            shape: p.shape.clone(),
                            region_offset: off,
                            length: p.length,
                            chunk: p.chunk,
                            chunk_offset: p.offset,
                        });
                        *cursor = off + p.length;
                        t_stored += p.length;
                    }
                }
            }
        }
    }

    if parts.is_empty() {
        match e.lane {
            QuantLane::Int8ConvRot | QuantLane::Fp8Rowwise if e.shape.len() == 2 => {
                let out_dim = e.shape[0] as u64;
                let in_dim = e.shape[1] as u64;
                let w_len = out_dim * in_dim;
                let w_off = align_up_256(*cursor);
                parts.push(BoundPart {
                    role: "weight".into(),
                    dtype: if e.lane == QuantLane::Fp8Rowwise {
                        "fp8_e4m3".into()
                    } else {
                        "i8".into()
                    },
                    shape: shape_u64.clone(),
                    region_offset: w_off,
                    length: w_len,
                    chunk: 0,
                    chunk_offset: 0,
                });
                *cursor = w_off + w_len;
                let s_len = out_dim * 4;
                let s_off = align_up_256(*cursor);
                parts.push(BoundPart {
                    role: "scale".into(),
                    dtype: "f32".into(),
                    shape: vec![out_dim],
                    region_offset: s_off,
                    length: s_len,
                    chunk: 0,
                    chunk_offset: 0,
                });
                *cursor = s_off + s_len;
                t_stored = w_len + s_len;
            }
            QuantLane::W4A8ConvRot if e.shape.len() == 2 => {
                let out_dim = e.shape[0] as u64;
                let in_dim = e.shape[1] as u64;
                if !in_dim.is_multiple_of(16) {
                    return Err(Error::Weights(format!(
                        "W4A8ConvRot weight {:?} requires in_dim ({in_dim}) divisible by 16 (got shape {:?})",
                        e.key,
                        e.shape.as_slice()
                    )));
                }
                let w_len = out_dim * (in_dim / 2);
                let w_off = align_up_256(*cursor);
                parts.push(BoundPart {
                    role: "weight".into(),
                    dtype: "u8".into(),
                    shape: vec![out_dim, in_dim / 2],
                    region_offset: w_off,
                    length: w_len,
                    chunk: 0,
                    chunk_offset: 0,
                });
                *cursor = w_off + w_len;
                let gs_len = out_dim * (in_dim / 16);
                let gs_off = align_up_256(*cursor);
                parts.push(BoundPart {
                    role: "group_scale".into(),
                    dtype: "fp8_e4m3".into(),
                    shape: vec![out_dim, in_dim / 16],
                    region_offset: gs_off,
                    length: gs_len,
                    chunk: 0,
                    chunk_offset: 0,
                });
                *cursor = gs_off + gs_len;
                let s_len = out_dim * 4;
                let s_off = align_up_256(*cursor);
                parts.push(BoundPart {
                    role: "scale".into(),
                    dtype: "f32".into(),
                    shape: vec![out_dim],
                    region_offset: s_off,
                    length: s_len,
                    chunk: 0,
                    chunk_offset: 0,
                });
                *cursor = s_off + s_len;
                t_stored = w_len + gs_len + s_len;
            }
            QuantLane::Nvfp4 if e.shape.len() == 2 => {
                let out_dim = e.shape[0] as u64;
                let in_dim = e.shape[1] as u64;
                if !in_dim.is_multiple_of(16) {
                    return Err(Error::Weights(format!(
                        "Nvfp4 weight {:?} requires in_dim ({in_dim}) divisible by 16 (got shape {:?})",
                        e.key,
                        e.shape.as_slice()
                    )));
                }
                let w_len = out_dim * (in_dim / 2);
                let w_off = align_up_256(*cursor);
                parts.push(BoundPart {
                    role: "weight".into(),
                    dtype: "u8".into(),
                    shape: vec![out_dim, in_dim / 2],
                    region_offset: w_off,
                    length: w_len,
                    chunk: 0,
                    chunk_offset: 0,
                });
                *cursor = w_off + w_len;
                let s_len = out_dim * (in_dim / 16);
                let s_off = align_up_256(*cursor);
                parts.push(BoundPart {
                    role: "scale".into(),
                    dtype: "fp8_e4m3".into(),
                    shape: vec![out_dim, in_dim / 16],
                    region_offset: s_off,
                    length: s_len,
                    chunk: 0,
                    chunk_offset: 0,
                });
                *cursor = s_off + s_len;
                let s2_len = 4;
                let s2_off = align_up_256(*cursor);
                parts.push(BoundPart {
                    role: "scale_2".into(),
                    dtype: "f32".into(),
                    shape: vec![1],
                    region_offset: s2_off,
                    length: s2_len,
                    chunk: 0,
                    chunk_offset: 0,
                });
                *cursor = s2_off + s2_len;
                t_stored = w_len + s_len + s2_len;
            }
            _ => {
                let off = align_up_256(*cursor);
                parts.push(BoundPart {
                    role: String::new(),
                    dtype: dtype_str.clone(),
                    shape: shape_u64.clone(),
                    region_offset: off,
                    length: e.logical_bytes,
                    chunk: 0,
                    chunk_offset: 0,
                });
                *cursor = off + e.logical_bytes;
                t_stored = e.logical_bytes;
            }
        }
    }

    *raw_stored_bytes += t_stored;
    *logical_bytes += e.logical_bytes;
    tensors.push(BoundTensor {
        key: e.key.clone(),
        logical_dtype: dtype_str,
        logical_shape: shape_u64,
        lane: e.lane,
        stored_bytes: t_stored,
        logical_bytes: e.logical_bytes,
        parts,
    });
    Ok(())
}

#[cfg(feature = "cuda")]
fn build_cuda_region_layout(
    manifest: &BlockGroupManifest,
    entries: &[ActiveWeightEntry],
    mode: &LoaderMode,
) -> Result<BlockRegionLayout> {
    let mut tensors = Vec::with_capacity(entries.len());
    let mut cursor = 0u64;
    let mut raw_stored_bytes = 0u64;
    let mut logical_bytes = 0u64;
    let mut dominant_lane = QuantLane::Bf16;

    let mut idx = 0usize;
    while idx < entries.len() {
        if let Some(gid) = entries[idx].concat_group {
            let mut end = idx + 1;
            while end < entries.len() && entries[end].concat_group == Some(gid) {
                end += 1;
            }
            if end - idx >= 2 {
                if try_pack_cuda_concat_group(
                    &entries[idx..end],
                    mode,
                    &mut cursor,
                    &mut raw_stored_bytes,
                    &mut logical_bytes,
                    &mut dominant_lane,
                    &mut tensors,
                )? {
                    idx = end;
                    continue;
                }
                // Fallback must pack ALL members of the rejected concat group individually with
                // full 256B alignment (never re-trying a partial suffix `[idx+1..end]`).
                for e in &entries[idx..end] {
                    pack_cuda_single_entry(
                        e,
                        mode,
                        &mut cursor,
                        &mut raw_stored_bytes,
                        &mut logical_bytes,
                        &mut dominant_lane,
                        &mut tensors,
                    )?;
                }
                idx = end;
                continue;
            }
        }
        pack_cuda_single_entry(
            &entries[idx],
            mode,
            &mut cursor,
            &mut raw_stored_bytes,
            &mut logical_bytes,
            &mut dominant_lane,
            &mut tensors,
        )?;
        idx += 1;
    }

    Ok(BlockRegionLayout {
        name: manifest.name.clone(),
        kind: manifest.kind,
        aligned_bytes: align_up_256(cursor),
        raw_stored_bytes,
        logical_bytes,
        dominant_lane,
        tensors,
    })
}

#[cfg(any(feature = "cuda", test))]
#[inline]
fn should_arm_varena_plan(region_count: usize) -> bool {
    region_count > 0
}

#[cfg(any(feature = "cuda", test))]
#[inline]
fn should_activate_plan_before_loop(
    graphs_enabled: bool,
    all_captured_before: bool,
    plan_active: bool,
) -> bool {
    (!graphs_enabled || all_captured_before) && !plan_active
}

/// Whether `StreamedBlocks::for_each_with_geometry` may reuse a single-block `next_prefetched_pin`
/// directly in place of calling `acquire_group_pin_with_cow_bake`.
///
/// When an active LoRA (`lora_fp != 0`) has NOT yet baked a CoW overlay for the block,
/// `try_prefetch_group_pin` returns a `Base` pin; reusing it directly would bypass
/// `acquire_group_pin_with_cow_bake`, causing `Linear::forward`'s lazy
/// `ensure_block_overlay_for_group` to bake the block inside the loop and leak its
/// `ActiveWeightPin::Baked` into `cuda.auto_pinned_regions` across all 50 blocks while preventing
/// 1-for-1 base eviction.
#[cfg(any(feature = "cuda", test))]
#[inline]
fn should_reuse_prefetched_pin(lora_fp: u64, has_active_baked_overlay: bool) -> bool {
    lora_fp == 0 || has_active_baked_overlay
}

/// Live CUDA `varena` streaming state owned by [`StreamedBlocks`].
///
/// Field declaration order guarantees exact safe Rust `Drop` teardown:
/// `plan` -> `regions` -> `upload` -> `engine` (primary context drops LAST!).
#[cfg(feature = "cuda")]
struct CudaStreamedState {
    plan: Option<Arc<varena::LoopPlan>>,
    baked_plan_fp: u64,
    last_plan_lora_fp: u64,
    baked_plan: Option<Arc<varena::LoopPlan>>,
    baked_plan_activated: Arc<AtomicBool>,
    regions: Vec<Arc<BoundBlockRegion>>,
    upload: Option<Arc<VarenaUploadContext>>,
    plan_activated: Arc<AtomicBool>,
    engine: Arc<Engine>,
}

#[cfg(feature = "cuda")]
impl CudaStreamedState {
    #[inline]
    fn is_plan_active(&self) -> bool {
        let base_active = self.plan_activated.load(Ordering::Acquire)
            && self.plan.as_ref().is_none_or(|p| p.is_active());
        let baked_active = self.baked_plan_activated.load(Ordering::Acquire)
            && self.baked_plan.as_ref().is_some_and(|p| p.is_active());
        base_active || baked_active
    }

    fn deactivate_all_plans(&mut self) -> Result<()> {
        if let Some(ref plan) = self.plan
            && (self.plan_activated.load(Ordering::Acquire) || plan.is_active())
        {
            plan.deactivate().map_err(map_varena_err)?;
        }
        self.plan_activated.store(false, Ordering::Release);
        if let Some(ref plan) = self.baked_plan
            && (self.baked_plan_activated.load(Ordering::Acquire) || plan.is_active())
        {
            plan.deactivate().map_err(map_varena_err)?;
        }
        self.baked_plan_activated.store(false, Ordering::Release);
        Ok(())
    }

    fn activate_effective_plan(
        &mut self,
        manifests: &[BlockGroupManifest],
        loras: &crate::v1::adapter::LoraSet,
    ) -> Result<()> {
        let engine = Arc::clone(&self.engine);
        let cuda = engine.cuda_inner()?;
        let group_names: Vec<String> = manifests.iter().map(|m| m.name.clone()).collect();
        let fp = active_lora_overlay_fingerprint(loras);
        let has_baked = fp != 0 && cuda.has_any_baked_overlay_for_groups(&group_names, loras);
        if has_baked {
            if self.baked_plan_fp != fp || self.baked_plan.is_none() {
                let _ = self.deactivate_all_plans();
                let effective_regions: Vec<Arc<varena::Region>> = manifests
                    .iter()
                    .zip(self.regions.iter())
                    .filter_map(|(m, reg)| cuda.effective_region_for_group(&m.name, reg))
                    .collect();
                if should_arm_varena_plan(effective_regions.len()) {
                    let p = varena::LoopPlan::new_on_manager(
                        Arc::clone(cuda.varena_device()),
                        vec![("denoise".to_owned(), effective_regions)],
                    )
                    .map_err(map_varena_err)?;
                    cuda.register_vmm_plan(&p, &self.baked_plan_activated);
                    self.baked_plan = Some(p);
                    self.baked_plan_fp = fp;
                } else {
                    self.baked_plan = None;
                    self.baked_plan_fp = 0;
                }
            }
            if let Some(ref p) = self.baked_plan {
                cuda.deactivate_other_vmm_plans(p);
                p.activate("denoise").map_err(map_varena_err)?;
                self.baked_plan_activated.store(true, Ordering::Release);
                self.plan_activated.store(false, Ordering::Release);
            }
            self.last_plan_lora_fp = fp;
            return Ok(());
        }

        if self.baked_plan.is_some() {
            if let Some(ref p) = self.baked_plan
                && (self.baked_plan_activated.load(Ordering::Acquire) || p.is_active())
            {
                let _ = p.deactivate();
            }
            self.baked_plan_activated.store(false, Ordering::Release);
            self.baked_plan = None;
            self.baked_plan_fp = 0;
        }
        if let Some(ref plan) = self.plan {
            cuda.deactivate_other_vmm_plans(plan);
            plan.activate("denoise").map_err(map_varena_err)?;
            self.plan_activated.store(true, Ordering::Release);
        }
        self.last_plan_lora_fp = fp;
        Ok(())
    }
}

#[cfg(feature = "cuda")]
impl Drop for CudaStreamedState {
    fn drop(&mut self) {
        let _ = self.deactivate_all_plans();
        if let Some(ref upload) = self.upload {
            let _ = upload.sync_copy_stream();
        }
        self.baked_plan = None;
        self.plan = None;
    }
}

/// Ordered sequence of streamed model blocks with continuous always-armed `varena`
/// `Region`/`Plan`/`Pin` lifecycle management (under `--features cuda`),
/// cancellation polling at every block boundary, and transparent [`StepGraph`] integration.
pub struct StreamedBlocks<B> {
    blocks: Vec<B>,
    manifests: Vec<BlockGroupManifest>,
    total_runs: u64,
    block_id_offset: usize,
    phase_id: u16,
    shared_provider: Option<Arc<dyn SharedWeightProvider>>,
    #[cfg(feature = "cuda")]
    cuda_streaming: Option<CudaStreamedState>,
}

impl<B: fmt::Debug> fmt::Debug for StreamedBlocks<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StreamedBlocks")
            .field("blocks", &self.blocks)
            .field("manifests", &self.manifests)
            .field("total_runs", &self.total_runs)
            .field("block_id_offset", &self.block_id_offset)
            .field("phase_id", &self.phase_id)
            .finish()
    }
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

    /// Total number of block executions completed across all steps.
    #[inline]
    pub fn total_runs(&self) -> u64 {
        self.total_runs
    }

    /// Set a `StepGraph` `block_id` offset so multiple [`StreamedBlocks`] sequences (e.g.
    /// double-stream + single-stream DiT blocks) can share one [`StepGraph`] without colliding.
    pub fn with_block_id_offset(mut self, offset: usize) -> Self {
        self.block_id_offset = offset;
        self
    }

    /// Set a `StepGraph` `phase_id` so multiple [`StreamedBlocks`] sequences or stages can share
    /// one [`StepGraph`] without colliding on `(block_id, 0)`.
    pub fn with_phase_id(mut self, phase_id: u16) -> Self {
        self.phase_id = phase_id;
        self
    }

    #[inline]
    pub fn block_id_offset(&self) -> usize {
        self.block_id_offset
    }

    #[inline]
    pub fn phase_id(&self) -> u16 {
        self.phase_id
    }

    pub fn with_shared_weight_provider(mut self, provider: Arc<dyn SharedWeightProvider>) -> Self { self.shared_provider = Some(provider); self }
    pub fn shared_weight_provider(&self) -> Option<&Arc<dyn SharedWeightProvider>> { self.shared_provider.as_ref() }
    pub fn resolve_shared_block_weight(&self, key: &str) -> Option<Arc<SharedHostWeightMapping>> { self.shared_provider.as_ref()?.resolve_shared_weight(key) }

    /// Deactivate any active `varena::Plan` phase and drain background lookahead prefetching
    /// without dropping pre-packed host-RAM regions or VA reservations.
    ///
    /// Call after denoising completes and before heavy downstream stages (e.g., LTX-2.5 3D causal
    /// Video VAE decode) or `Map(Level::Ram)` demotion so `varena` demand-reclaim (or
    /// `cozy-runtime::vram_authority`) can cleanly unmap idle DiT block physical VRAM pages only
    /// when VRAM pressure requires it. Subsequent calls to
    /// [`Self::for_each_with_geometry`] transparently re-activate the plan and re-populate blocks.
    pub fn deactivate_plan(&mut self) {
        #[cfg(feature = "cuda")]
        if let Some(ref mut cs) = self.cuda_streaming {
            let _ = cs.deactivate_all_plans();
            if let Some(ref upload) = cs.upload {
                upload.set_ahead_enabled(false);
                let _ = upload.sync_copy_stream();
            }
        }
    }

    /// Re-activate this block sequence's `varena` VMM streaming plan and background lookahead
    /// after a step-boundary [`crate::v1::yield_gate::StepYieldGate`] suspend (`xs-262`).
    ///
    /// When `allow_plan_activate` is `false` (for example, when the upcoming step will capture a
    /// fresh CUDA graph or switch attention regimes), leaves the plan inactive so the next
    /// [`Self::for_each_with_geometry`] call handles capture safely without racing `varena-ahead`.
    pub fn resume_plan(
        &mut self,
        loras: &crate::v1::adapter::LoraSet,
        allow_plan_activate: bool,
    ) -> Result<()> {
        #[cfg(feature = "cuda")]
        if allow_plan_activate
            && let Some(ref mut cs) = self.cuda_streaming
        {
            if let Some(ref upload) = cs.upload {
                upload.set_async_enabled(true);
                upload.set_ahead_enabled(true);
            }
            cs.activate_effective_plan(&self.manifests, loras)?;
        }
        #[cfg(not(feature = "cuda"))]
        let _ = (loras, allow_plan_activate);
        Ok(())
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

    /// Execute every block in order using [`StepCtx`]'s owned [`StepGraph`] and active step
    /// geometry hash (set via [`StepCtx::begin_step_with`] / [`StepCtx::run_step`]), preserving
    /// identical `varena-ahead` double-buffering, cancellation polling, and VMM plan reactivation
    /// with zero caller-managed `StepGraph` boilerplate.
    pub fn for_each_auto<F>(&mut self, ctx: &mut StepCtx, f: F) -> Result<()>
    where
        F: FnMut(&mut StepCtx, usize, &B) -> Result<()>,
    {
        if let Some((geom_hash, mut lease)) = ctx.take_owned_graph_for_auto_step() {
            let res = self.for_each_with_geometry(ctx, geom_hash, Some(lease.graph_mut()), f);
            lease.restore();
            res
        } else {
            self.for_each_with_geometry(ctx, 0, None, f)
        }
    }

    /// Execute every block in order with an explicit `geometry_hash` for [`StepGraph`] keying.
    ///
    /// Under `--features cuda` with a live CUDA `Engine`:
    /// - Acquires `varena::Pin` on `compute_stream` before each block and releases via fenced
    ///   `release_pin_fenced` on drop (no forced per-block `sync_compute()` stall).
    /// - Keeps `varena-ahead` + `plan.activate("denoise")` active on eager runs, Step-0 warmup
    ///   (including after `geometry_hash` / scratch-generation changes where zero blocks capture),
    ///   and Step-2+ steady-state replay (`cr-373`).
    /// - During Step-1 capture (`any_will_capture_now`), disables background `varena-ahead` so
    ///   `acquire_pin` never races with `varena::enter_capture`, and instead overlaps block
    ///   `idx + 1`'s async H2D prefetch via `try_prefetch_pin` immediately AFTER block `idx`
    ///   closes capture and launches its `CUgraphExec` on `compute_stream`.
    pub fn for_each_with_geometry(
        &mut self,
        ctx: &mut StepCtx,
        geometry_hash: u64,
        mut graphs: Option<&mut StepGraph>,
        mut f: impl FnMut(&mut StepCtx, usize, &B) -> Result<()>,
    ) -> Result<()> {
        let _ = GraphState::Captured;
        let block_id_offset = self.block_id_offset;
        let phase_id = self.phase_id;
        #[cfg(feature = "cuda")]
        let outer_capturing = ctx.is_capturing();
        #[cfg(feature = "cuda")]
        let lora_fp = active_lora_overlay_fingerprint(ctx.loras());
        #[cfg(feature = "cuda")]
        let mut use_single_block_prefetch = false;
        #[cfg(feature = "cuda")]
        if !outer_capturing
            && let Some(ref mut cs) = self.cuda_streaming
        {
            if let Ok(cuda) = cs.engine.cuda_inner() {
                cuda.sync_active_lora_fingerprint(ctx.loras(), false);
            }
            if cs.baked_plan_fp != 0 && cs.baked_plan_fp != lora_fp {
                let _ = cs.deactivate_all_plans();
                cs.baked_plan = None;
                cs.baked_plan_fp = 0;
            }
            if cs.last_plan_lora_fp != lora_fp {
                cs.last_plan_lora_fp = 0;
            }
            let graphs_enabled = graphs.as_ref().is_some_and(|g| g.is_enabled())
                && !ctx.engine().is_dry_run()
                && !ctx.has_step_verifier();
            // Only activate multi-block `varena-ahead` once all blocks are captured for the active
            // `(geometry_hash, CtxStructuralSig)` (so Step-0 scratch high-water is stable and
            // cannot OOM tight-VRAM cards) or when CUDA Graphs are disabled and any active LoRA
            // has already baked its CoW overlays. During Step-0 warmup/baking and Step-1 capture,
            // use safe best-effort single-block `try_prefetch_group_pin` instead.
            let all_captured_before = graphs_enabled
                && graphs.as_ref().is_some_and(|g| {
                    g.all_blocks_captured_for(
                        block_id_offset,
                        self.blocks.len(),
                        phase_id,
                        geometry_hash,
                        ctx,
                    )
                });
            let lora_bake_pending = lora_fp != 0 && cs.last_plan_lora_fp != lora_fp;
            use_single_block_prefetch = (graphs_enabled && !all_captured_before) || lora_bake_pending;
            let plan_active = cs.is_plan_active();
            if !lora_bake_pending
                && should_activate_plan_before_loop(graphs_enabled, all_captured_before, plan_active)
            {
                if let Some(ref upload) = cs.upload {
                    upload.set_async_enabled(true);
                    upload.set_ahead_enabled(true);
                }
                cs.activate_effective_plan(&self.manifests, ctx.loras())?;
            } else if !lora_bake_pending && (!graphs_enabled || all_captured_before) {
                if let Some(ref upload) = cs.upload {
                    upload.set_async_enabled(true);
                    upload.set_ahead_enabled(true);
                }
            } else {
                // Step-0 warmup/baking or Step-1 capture pass: keep background `varena-ahead`
                // disabled so it neither races `varena::enter_capture` nor speculatively
                // prefetches shadowed base regions before CoW baking finishes.
                if let Some(ref upload) = cs.upload {
                    upload.set_ahead_enabled(false);
                    upload.set_async_enabled(false);
                }
                if let Ok(cuda) = cs.engine.cuda_inner() {
                    cuda.deactivate_vmm_plans();
                }
                if plan_active {
                    cs.deactivate_all_plans()?;
                    if let Some(ref upload) = cs.upload {
                        upload.sync_copy_stream()?;
                    }
                }
            }
        }

        #[cfg(feature = "cuda")]
        let mut next_prefetched_pin: Option<ActiveWeightPin> = None;

        for (idx, block) in self.blocks.iter().enumerate() {
            ctx.check_cancelled()?;
            #[cfg(feature = "cuda")]
            let active_pin = {
                let prefetched = next_prefetched_pin.take();
                if let Some(ref cs) = self.cuda_streaming {
                    let cuda = cs.engine.cuda_inner()?;
                    let has_baked = lora_fp != 0
                        && cuda.active_baked_overlay(&self.manifests[idx].name).is_some();
                    let can_reuse = should_reuse_prefetched_pin(lora_fp, has_baked);
                    match prefetched {
                        Some(pin) if can_reuse => {
                            ctx.record_timeline_event("vmm_pin", Some(&self.manifests[idx].name));
                            Some(pin)
                        }
                        other => {
                            // Drop any prefetched Base pin BEFORE CoW baking so
                            // `acquire_group_pin_with_cow_bake` runs at the block boundary instead
                            // of leaking a baked pin into `cuda.auto_pinned_regions`, and so the
                            // shadowed base region can evict 1-for-1 while staying warm for
                            // immediate re-pin.
                            drop(other);
                            let pin = cuda.acquire_group_pin_with_cow_bake(
                                &self.manifests[idx].name,
                                &cs.regions[idx],
                                ctx.loras(),
                                ctx.quant_policy(),
                                cs.engine.arch(),
                                outer_capturing || ctx.is_capturing(),
                            )?;
                            ctx.record_timeline_event("vmm_pin", Some(&self.manifests[idx].name));
                            Some(pin)
                        }
                    }
                } else {
                    drop(prefetched);
                    None
                }
            };

            let _dry_pin = ctx.engine().dry_run_pin_region(&self.manifests[idx].name, self.manifests[idx].aligned_bytes);
            let run_res = if let Some(ref mut g) = graphs {
                let key = GraphKey::new(block_id_offset + idx, phase_id, geometry_hash);
                g.run(ctx, key, |c| f(c, idx, block)).map(|_| ())
            } else {
                f(ctx, idx, block)
            };
            drop(_dry_pin);

            #[cfg(feature = "cuda")]
            if active_pin.is_some() {
                drop(active_pin);
                ctx.record_timeline_event("vmm_unpin", Some(&self.manifests[idx].name));
            }

            run_res?;
            ctx.record_block_executed();
            self.total_runs += 1;

            // Step-1 capture overlap (`cr-373`): capture for block `idx` is now closed and its
            // instantiated `CUgraphExec` is running asynchronously on `compute_stream`. Kick off
            // async H2D prefetch of block `idx + 1` (using its active CoW baked overlay if present)
            // on `copy_stream` (ordered via hardware event) so PCIe DMA overlaps compute.
            #[cfg(feature = "cuda")]
            if use_single_block_prefetch
                && !outer_capturing
                && !ctx.is_capturing()
                && idx + 1 < self.blocks.len()
                && let Some(ref cs) = self.cuda_streaming
            {
                let cuda = cs.engine.cuda_inner()?;
                if let Some(ref upload) = cs.upload {
                    upload.set_async_enabled(true);
                }
                let prefetch_res = cuda.try_prefetch_group_pin(
                    &self.manifests[idx + 1].name,
                    &cs.regions[idx + 1],
                    cuda.compute_stream(),
                );
                if let Some(ref upload) = cs.upload {
                    upload.set_async_enabled(false);
                }
                next_prefetched_pin = prefetch_res.ok().flatten();
            }
        }

        // Deferred `plan.activate("denoise")` immediately AFTER all blocks finish capturing
        // (or finish Step-0 eager CoW LoRA baking when graphs are disabled) so `varena` Belady +
        // `varena-ahead` track the active baked overlays natively on steady-state steps!
        #[cfg(feature = "cuda")]
        if !outer_capturing
            && let Some(ref mut cs) = self.cuda_streaming
            && !cs.is_plan_active()
        {
            let graphs_enabled = graphs.as_ref().is_some_and(|g| g.is_enabled())
                && !ctx.engine().is_dry_run()
                && !ctx.has_step_verifier();
            let should_activate_now = if let Some(ref g) = graphs
                && graphs_enabled
            {
                g.all_blocks_captured_for(
                    block_id_offset,
                    self.blocks.len(),
                    phase_id,
                    geometry_hash,
                    ctx,
                )
            } else {
                true
            };
            if should_activate_now {
                if let Some(ref upload) = cs.upload {
                    upload.set_async_enabled(true);
                    upload.set_ahead_enabled(true);
                }
                cs.activate_effective_plan(&self.manifests, ctx.loras())?;
            }
        }

        Ok(())
    }
}

/// Live CUDA `varena` region state owned by [`ExpertBank`].
///
/// Field declaration order guarantees exact safe Rust `Drop` teardown:
/// `regions` -> `upload` -> `engine` (primary context drops LAST!).
#[cfg(feature = "cuda")]
struct CudaExpertBankState {
    regions: Vec<Arc<BoundBlockRegion>>,
    upload: Option<Arc<VarenaUploadContext>>,
    engine: Arc<Engine>,
}

#[cfg(feature = "cuda")]
impl Drop for CudaExpertBankState {
    fn drop(&mut self) {
        if let Some(ref upload) = self.upload {
            let _ = upload.sync_copy_stream();
        }
    }
}

/// Default VRAM free-headroom margin preserved during opportunistic [`ExpertBank::prefetch`].
#[cfg(feature = "cuda")]
const EXPERT_PREFETCH_MIN_FREE_MARGIN_BYTES: usize = 128 * 1024 * 1024;

/// Max scratch headroom reserve kept free when admitting a multi-expert pin (capped at 1/8 budget).
const EXPERT_BANK_PIN_HEADROOM_RESERVE_BYTES: u64 = 256 * 1024 * 1024;

/// Pure admission decision for simultaneously pinning `requested_experts` in [`ExpertBank`].
/// Admits only outside capture when already all-resident, or when `admitted_max_active` (if any)
/// covers `requested_experts` and `requested_bytes` fits inside `headroom_bytes - reserve`.
#[inline]
fn admit_expert_bank_pin(
    is_capturing: bool,
    requested_experts: usize,
    all_resident: bool,
    admitted_max_active: Option<usize>,
    requested_bytes: u64,
    headroom_bytes: u64,
    budget_basis_bytes: u64,
) -> bool {
    if is_capturing || requested_experts == 0 { return false; }
    if all_resident { return true; }
    if admitted_max_active.is_some_and(|max_active| requested_experts > max_active) { return false; }
    requested_bytes <= headroom_bytes.saturating_sub((budget_basis_bytes / 8).min(EXPERT_BANK_PIN_HEADROOM_RESERVE_BYTES))
}

/// Dynamic per-expert `varena` weight bank for sparse Mixture-of-Experts models (e.g. 32 layers ×
/// 64 experts = 2,048 individual `varena::Region`s for Hunyuan-Image-3).
///
/// Each `(layer, expert)` slot owns its own `BoundBlockRegion`, so active experts are pinned and
/// streamed on demand without forcing inactive experts over PCIe.
pub struct ExpertBank<E> {
    layers: usize,
    experts_per_layer: usize,
    experts: Vec<E>,
    manifests: Vec<BlockGroupManifest>,
    pinned_shared_bytes: u64,
    total_runs: AtomicU64,
    #[cfg(feature = "cuda")]
    cuda_bank: Option<CudaExpertBankState>,
}

impl<E: fmt::Debug> fmt::Debug for ExpertBank<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExpertBank")
            .field("layers", &self.layers)
            .field("experts_per_layer", &self.experts_per_layer)
            .field("len", &self.experts.len())
            .field("total_runs", &self.total_runs.load(Ordering::Relaxed))
            .finish()
    }
}

impl<E> ExpertBank<E> {
    #[inline]
    pub fn layers(&self) -> usize {
        self.layers
    }

    #[inline]
    pub fn experts_per_layer(&self) -> usize {
        self.experts_per_layer
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.experts.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.experts.is_empty()
    }

    /// Flat per-expert weight manifests in `(layer * experts_per_layer + expert)` order.
    #[inline]
    pub fn manifests(&self) -> &[BlockGroupManifest] {
        &self.manifests
    }

    #[inline]
    fn flat_index(&self, layer: usize, expert: usize) -> Result<usize> {
        if layer >= self.layers || expert >= self.experts_per_layer {
            return Err(Error::Config(format!(
                "ExpertBank index ({layer}, {expert}) out of bounds for ({}, {})",
                self.layers, self.experts_per_layer
            )));
        }
        Ok(layer * self.experts_per_layer + expert)
    }

    /// Borrow expert `(layer, expert)` metadata/weights directly (without acquiring a CUDA pin).
    #[inline]
    pub fn get(&self, layer: usize, expert: usize) -> Option<&E> {
        if layer >= self.layers || expert >= self.experts_per_layer {
            return None;
        }
        self.experts.get(layer * self.experts_per_layer + expert)
    }

    /// Total number of expert executions completed via [`Self::with_expert`].
    #[inline]
    pub fn total_runs(&self) -> u64 {
        self.total_runs.load(Ordering::Relaxed)
    }

    #[inline]
    fn expert_bytes_at(&self, idx: usize) -> u64 {
        #[cfg(feature = "cuda")]
        if let Some(ref bank) = self.cuda_bank
            && let Some(vr) = bank.regions[idx].varena_region()
        {
            return vr.rounded_bytes() as u64;
        }
        self.manifests[idx].aligned_bytes
    }

    fn are_flat_indices_resident(&self, ctx: &StepCtx, indices: impl IntoIterator<Item = usize>) -> Result<bool> {
        #[cfg(feature = "cuda")]
        if let Some(ref bank) = self.cuda_bank {
            let cuda = bank.engine.cuda_inner()?;
            let mut any = false;
            for idx in indices {
                any = true;
                if !cuda.is_group_region_resident(&self.manifests[idx].name, &bank.regions[idx], ctx.loras()) { return Ok(false); }
            }
            return Ok(any);
        }
        let _ = (ctx, indices);
        Ok(false)
    }

    /// Total aligned byte footprint of all experts in `layer`.
    pub fn layer_bytes(&self, layer: usize) -> Result<u64> {
        if layer >= self.layers { return Err(Error::Config(format!("ExpertBank layer {layer} out of bounds for {}", self.layers))); }
        let base = layer * self.experts_per_layer;
        Ok((0..self.experts_per_layer).fold(0u64, |acc, e| acc.saturating_add(self.expert_bytes_at(base + e))))
    }

    fn pin_budget_headroom(&self, ctx: &StepCtx) -> Result<(u64, u64)> {
        let ctx_budget = ctx.vram_budget_bytes();
        #[cfg(feature = "cuda")]
        if let Some(ref bank) = self.cuda_bank {
            let stats = bank.engine.cuda_inner()?.varena_device().stats();
            let evictable = stats.weight_resident_bytes.saturating_sub(stats.pinned_bytes) as u64;
            let live_headroom = (stats.free_bytes as u64).saturating_add(evictable);
            let non_evictable = (stats.pinned_bytes as u64).max(self.pinned_shared_bytes)
                .saturating_add(stats.scratch_mapped_bytes as u64)
                .saturating_add(stats.persistent_mapped_bytes as u64);
            return Ok((live_headroom.min(ctx_budget.saturating_sub(non_evictable)), (stats.usable_capacity_bytes as u64).min(ctx_budget)));
        }
        let committed = self.pinned_shared_bytes
            .saturating_add(ctx.engine().ephemeral_vram_bytes())
            .saturating_add(ctx.engine().observed_engine_persistent_bytes());
        Ok((ctx_budget.saturating_sub(committed), ctx_budget))
    }

    /// Whether simultaneously pinning all experts in `layer` is admitted: `true` only outside
    /// capture when already all-resident OR (`max_active_experts >= experts_per_layer` and the
    /// full layer bank fits within remaining weight-residency VRAM headroom).
    pub fn can_pin_full_layer_bank(&self, ctx: &StepCtx, layer: usize, max_active_experts: usize) -> Result<bool> {
        if layer >= self.layers { return Err(Error::Config(format!("ExpertBank layer {layer} out of bounds for {}", self.layers))); }
        if self.experts_per_layer == 0 || ctx.is_capturing() { return Ok(false); }
        let base = layer * self.experts_per_layer;
        if self.are_flat_indices_resident(ctx, base..base + self.experts_per_layer)? { return Ok(true); }
        if max_active_experts < self.experts_per_layer { return Ok(false); }
        let (headroom, basis) = self.pin_budget_headroom(ctx)?;
        Ok(admit_expert_bank_pin(false, self.experts_per_layer, false, Some(max_active_experts), self.layer_bytes(layer)?, headroom, basis))
    }

    /// Opportunistically prefetch the specified `expert_ids` in `layer` into free VRAM ahead of
    /// [`Self::with_expert`] without blocking or evicting active pages.
    ///
    /// Returns the number of experts now resident (already resident or freshly pre-uploaded).
    /// On CPU or during CUDA Graph capture, validates indices and returns `Ok(0)`.
    pub fn prefetch(&self, ctx: &StepCtx, layer: usize, expert_ids: &[usize]) -> Result<usize> {
        for &expert in expert_ids {
            let _ = self.flat_index(layer, expert)?;
        }
        if ctx.is_capturing() {
            return Ok(0);
        }
        #[cfg(feature = "cuda")]
        if let Some(ref bank) = self.cuda_bank {
            if let Some(ref upload) = bank.upload {
                upload.set_async_enabled(true);
            }
            let mut resident = 0usize;
            for &expert in expert_ids {
                let idx = layer * self.experts_per_layer + expert;
                let region = &bank.regions[idx];
                if region.holds_contents() {
                    resident += 1;
                    continue;
                }
                if let Some(vr) = region.varena_region() {
                    if vr
                        .preupload_if_free(EXPERT_PREFETCH_MIN_FREE_MARGIN_BYTES)
                        .unwrap_or(false)
                    {
                        resident += 1;
                    }
                }
            }
            return Ok(resident);
        }
        let _ = ctx;
        Ok(0)
    }

    /// Execute `f(&expert)` with expert `(layer, expert)` guaranteed pinned on GPU (and fenced on
    /// drop) after checking request cancellation.
    ///
    /// Rejects calls while `ctx.is_capturing()` is `true` so temporary per-expert VMM pins cannot
    /// bake unpinned virtual addresses into a captured `CUgraphExec`.
    pub fn with_expert<R>(
        &self,
        ctx: &StepCtx,
        layer: usize,
        expert: usize,
        f: impl FnOnce(&E) -> Result<R>,
    ) -> Result<R> {
        ctx.check_cancelled()?;
        let idx = self.flat_index(layer, expert)?;
        if ctx.is_capturing() {
            return Err(Error::Schedule(format!(
                "ExpertBank slot ({layer}, {expert}) '{}' cannot acquire a temporary VMM pin \
                 inside an active StepGraph capture",
                self.manifests[idx].name
            )));
        }

        #[cfg(feature = "cuda")]
        let active_pin = if let Some(ref bank) = self.cuda_bank {
            let cuda = bank.engine.cuda_inner()?;
            let pin = cuda.acquire_group_pin_with_cow_bake(
                &self.manifests[idx].name,
                &bank.regions[idx],
                ctx.loras(),
                ctx.quant_policy(),
                bank.engine.arch(),
                false,
            )?;
            ctx.record_timeline_event("vmm_pin", Some(&self.manifests[idx].name));
            Some(pin)
        } else {
            None
        };

        let _dry_pin = ctx.engine().dry_run_pin_region(&self.manifests[idx].name, self.manifests[idx].aligned_bytes);
        let res = f(&self.experts[idx]);
        drop(_dry_pin);

        #[cfg(feature = "cuda")]
        if active_pin.is_some() {
            drop(active_pin);
            ctx.record_timeline_event("vmm_unpin", Some(&self.manifests[idx].name));
        }

        let out = res?;
        self.total_runs.fetch_add(1, Ordering::Relaxed);
        Ok(out)
    }

    /// Attempt to pin every listed active expert in `layer` simultaneously on GPU and execute
    /// `f(&[(expert_id, &E)])` so grouped MoE kernels (`strassen_moe_grouped_gemm_swiglu_bf16` /
    /// `strassen_moe_grouped_gemm_bf16`) can dispatch all active experts in one launch.
    ///
    /// Returns `Ok(None)` cleanly (dropping any partial pins without error) when `expert_ids` is
    /// empty, `ctx.is_capturing()` is `true`, or VRAM capacity cannot hold all active experts
    /// simultaneously, allowing callers to fall back seamlessly to per-expert [`Self::with_expert`].
    pub fn try_with_experts_pinned<R>(
        &self,
        ctx: &StepCtx,
        layer: usize,
        expert_ids: &[usize],
        f: impl FnOnce(&[(usize, &E)]) -> Result<R>,
    ) -> Result<Option<R>> {
        ctx.check_cancelled()?;
        if expert_ids.is_empty() || ctx.is_capturing() {
            return Ok(None);
        }
        let mut indices = Vec::with_capacity(expert_ids.len());
        let mut seen = vec![false; self.experts_per_layer];
        let mut unique_count = 0usize;
        let mut requested_bytes = 0u64;
        for &expert in expert_ids {
            let idx = self.flat_index(layer, expert)?;
            indices.push((expert, idx));
            if !seen[expert] {
                seen[expert] = true;
                unique_count += 1;
                requested_bytes = requested_bytes.saturating_add(self.expert_bytes_at(idx));
            }
        }

        // Pre-flight guard before acquiring any VMM pin: reject immediately when not resident and
        // combined footprint exceeds remaining VRAM residency headroom (no partial-pin thrash).
        if !self.are_flat_indices_resident(ctx, indices.iter().map(|&(_, idx)| idx))? {
            let (headroom, basis) = self.pin_budget_headroom(ctx)?;
            if !admit_expert_bank_pin(false, unique_count, false, None, requested_bytes, headroom, basis) {
                return Ok(None);
            }
        }

        #[cfg(feature = "cuda")]
        let active_pins = if let Some(ref bank) = self.cuda_bank {
            let cuda = bank.engine.cuda_inner()?;
            let mut pins = Vec::with_capacity(indices.len());
            for &(_, idx) in &indices {
                match cuda.acquire_group_pin_with_cow_bake(
                    &self.manifests[idx].name,
                    &bank.regions[idx],
                    ctx.loras(),
                    ctx.quant_policy(),
                    bank.engine.arch(),
                    false,
                ) {
                    Ok(pin) => pins.push(pin),
                    Err(_) => {
                        drop(pins);
                        return Ok(None);
                    }
                }
            }
            Some(pins)
        } else {
            None
        };

        let borrowed: Vec<(usize, &E)> = indices
            .iter()
            .map(|&(exp_id, idx)| (exp_id, &self.experts[idx]))
            .collect();
        let _dry_pins: Vec<_> = indices.iter().filter_map(|&(_, idx)| ctx.engine().dry_run_pin_region(&self.manifests[idx].name, self.manifests[idx].aligned_bytes)).collect();
        let res = f(&borrowed);
        drop(_dry_pins);

        #[cfg(feature = "cuda")]
        if active_pins.is_some() {
            drop(active_pins);
        }

        let out = res?;
        self.total_runs
            .fetch_add(indices.len() as u64, Ordering::Relaxed);
        Ok(Some(out))
    }
}

/// Resolve model components and adapter references without exposing allocation internals.
pub use crate::raw_weights::{
    COMPOSED_ADAPTER_GRAPH_ASSET, CheckpointResolver, VARENA_PART_ALIGN, base_layer_alias_key,
    canonical_component_tensor_key, describe_checkpoint_read_error, global_pinned_host_budget, resolve_component_tensor,
};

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
            blocks.get(0).unwrap().norm.weight.as_ref().unwrap().key,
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
    fn streamed_blocks_always_arms_varena_plan_and_checks_single_block_physical_fit() {
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;

        // Plan arming is unconditional whenever there is at least 1 block region (never disabled
        // on 32 GB / 80 GB "full resident" GPUs or 6 GB "single slot" GPUs).
        assert!(!should_arm_varena_plan(0));
        assert!(should_arm_varena_plan(1));
        assert!(should_arm_varena_plan(60));

        // 8 blocks of 400 MiB fit on 24 GiB, 32 GiB, 12 GiB, and 4 GiB GPUs alike.
        let blocks_400m = vec![400 * MIB; 8];
        assert!(validate_single_block_fit(24 * GIB, 512 * MIB, GIB, &blocks_400m).is_ok());
        assert!(validate_single_block_fit(32 * GIB, 512 * MIB, GIB, &blocks_400m).is_ok());
        assert!(validate_single_block_fit(4 * GIB, 512 * MIB, 512 * MIB, &blocks_400m).is_ok());

        // 6 GiB GPU with 910 MiB blocks & 2.5 GiB GPU with 1.2 GiB blocks both fit 1 atomic block.
        let blocks_910m = vec![910 * MIB; 8];
        assert!(validate_single_block_fit(6 * GIB, 512 * MIB, GIB, &blocks_910m).is_ok());
        let blocks_1200m = vec![1200 * MIB; 4];
        assert!(validate_single_block_fit(2560 * MIB, 512 * MIB, 512 * MIB, &blocks_1200m).is_ok());

        // Single block larger than physical stream window -> loud Schedule error!
        assert!(validate_single_block_fit(2 * GIB, 512 * MIB, 512 * MIB, &blocks_1200m).is_err());

        // Empty block list is always valid.
        assert!(validate_single_block_fit(2 * GIB, 512 * MIB, 512 * MIB, &[]).is_ok());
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
    fn streamed_blocks_for_each_auto_cpu_dry_run_and_step_verifier() {
        use crate::toolkit::plan::{DevicePrepPlan, MapWorkspaceResolver, StepVerifier};
        let make_blocks = |eng: Arc<Engine>| {
            WeightLoader::synthetic_on(eng, QuantLane::Bf16, 77)
                .streamed_blocks(2, |i| format!("blk_{i}"), |i, l| l.pp(format!("blocks.{i}")).linear("proj", 16, 16))
                .unwrap()
        };

        // 1. CPU: warmup -> capture -> replay via StepCtx::run_step + StreamedBlocks::for_each_auto.
        let cpu_eng = Engine::cpu(SmArch::Sm89);
        let mut blocks = make_blocks(Arc::clone(&cpu_eng));
        let mut ctx = StepCtx::with_engine(cpu_eng, 64 * 1024).unwrap().with_cuda_graphs(true);
        let x = ctx.alloc_persistent([1, 8, 16], DType::Bf16).unwrap();
        let mut calls = 0usize;
        for _ in 0..3 {
            ctx.run_step("denoise", &[&x], |c| blocks.for_each_auto(c, |bc, _, blk| { calls += 1; bc.scope(|s| blk.forward(s, &x).map(|_| ())) })).unwrap();
        }
        assert_eq!(calls, 4);
        let st = ctx.graph_stats().unwrap();
        assert_eq!((st.warmups, st.captures, st.replays), (2, 2, 2));
        ctx.run_step("sparse", &[&x], |c| blocks.for_each_auto(c, |bc, _, blk| { calls += 1; bc.scope(|s| blk.forward(s, &x).map(|_| ())) })).unwrap();
        assert_eq!((calls, ctx.graph_stats().unwrap().invalidations), (6, 2));

        // 2. Engine::dry_run auto-disables graphs and tapes every block op.
        let dry_eng = Engine::dry_run(SmArch::Sm89, 1, 0);
        let mut dry_blocks = make_blocks(Arc::clone(&dry_eng));
        let mut dry_ctx = StepCtx::with_engine(Arc::clone(&dry_eng), 64 * 1024).unwrap().with_cuda_graphs(true);
        assert!(!dry_ctx.cuda_graphs_enabled());
        let dry_x = dry_ctx.alloc_persistent([1, 8, 16], DType::Bf16).unwrap();
        dry_ctx.run_step("denoise", &[&dry_x], |c| dry_blocks.for_each_auto(c, |bc, _, blk| bc.scope(|s| blk.forward(s, &dry_x).map(|_| ())))).unwrap();
        let tape = dry_eng.finish_dry_run_tape().unwrap();
        let plan = DevicePrepPlan::prepare(&tape, &MapWorkspaceResolver::new(), 1);

        // 3. StepVerifier auto-disables graphs while attached, then re-enables warmup->capture->replay!
        let v_eng = Engine::cpu(SmArch::Sm89);
        let mut v_blocks = make_blocks(Arc::clone(&v_eng));
        let mut v_ctx = StepCtx::with_engine(v_eng, 64 * 1024).unwrap().with_cuda_graphs(true);
        let vx = v_ctx.alloc_persistent([1, 8, 16], DType::Bf16).unwrap();
        v_ctx.attach_step_verifier(StepVerifier::strict(&tape, &plan));
        assert!(!v_ctx.cuda_graphs_enabled());
        v_ctx.run_step("denoise", &[&vx], |c| v_blocks.for_each_auto(c, |bc, _, blk| bc.scope(|s| blk.forward(s, &vx).map(|_| ())))).unwrap();
        assert!(v_ctx.finish_step_verification().is_ok() && v_ctx.graph_stats().unwrap().warmups == 0 && v_ctx.cuda_graphs_enabled());
        let mut post_calls = 0usize;
        for _ in 0..3 {
            v_ctx.run_step("denoise", &[&vx], |c| v_blocks.for_each_auto(c, |bc, _, blk| { post_calls += 1; bc.scope(|s| blk.forward(s, &vx).map(|_| ())) })).unwrap();
        }
        let vst = v_ctx.graph_stats().unwrap();
        assert_eq!((post_calls, vst.warmups, vst.captures, vst.replays), (4, 2, 2, 2));
    }

    #[test]
    fn checkpoint_mode_validates_required_and_skips_missing_optional() {
        let ck = CheckpointSpec::from_keys("transformer", vec!["x_embedder.weight".into()])
            .with_lane("proj.weight", QuantLane::Int8ConvRot);
        let w_sm89 = WeightLoader::from_checkpoint(ck.clone(), QuantPolicy::auto())
            .with_target_arch(SmArch::Sm89);
        assert!(w_sm89.linear_no_quant("x_embedder", 16, 32).is_ok());
        assert!(
            w_sm89
                .optional_linear("guidance_embedder", 32, 32)
                .unwrap()
                .is_none()
        );
        assert!(w_sm89.linear("missing_required", 16, 32).is_err());
        assert_eq!(
            w_sm89.linear("proj", 16, 32).unwrap().weight.lane,
            QuantLane::Int8ConvRot
        );

        // Target arch Sm90 / Sm100 preserve Int8ConvRot under QuantPolicy::auto() (WGMMA / tcgen05)
        let w_sm90 = WeightLoader::from_checkpoint(ck.clone(), QuantPolicy::auto())
            .with_target_arch(SmArch::Sm90);
        assert_eq!(
            w_sm90.linear("proj", 16, 32).unwrap().weight.lane,
            QuantLane::Int8ConvRot
        );

        // Target arch Sm103 (B300, no hardware INT8 Tensor Cores) resolves Int8ConvRot -> Bf16
        let w_sm103 =
            WeightLoader::from_checkpoint(ck, QuantPolicy::auto()).with_target_arch(SmArch::Sm103);
        assert_eq!(
            w_sm103.linear("proj", 16, 32).unwrap().weight.lane,
            QuantLane::Bf16
        );
    }

    #[test]
    fn raii_rollback_on_error_and_panic_plus_strict_budget_and_conv2d_validation() {
        let w = WeightLoader::manifest();

        // conv2d rejects out_channels not divisible by groups
        assert!(
            w.conv2d("bad_conv", Conv2dConfig::new(4, 5, (3, 3)).with_groups(2))
                .is_err()
        );

        // Failing pinned_group rolls back partial weights and leaves loader usable
        let err: Result<PinnedModule<()>> = w.pinned_group("bad_pinned", |g| {
            let _ = g.linear("partial_a", 16, 16)?;
            Err(Error::Config("abort pinned".into()))
        });
        assert!(err.is_err());
        assert!(w.finish_manifest().weights.is_empty());
        assert!(w.finish_manifest().groups.is_empty());

        // Panicking pinned_group & sub_phase unwind cleanly without poisoning active_group
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _: Result<PinnedModule<()>> = w.pinned_group("panic_pinned", |g| {
                let _: Result<PhasedWeight<()>> = g.sub_phase("panic_phase", |p| {
                    let _ = p.linear("partial_b", 16, 16)?;
                    panic!("simulated panic in sub_phase");
                });
                Ok(())
            });
        }));
        assert!(panicked.is_err());
        assert!(w.finish_manifest().weights.is_empty());
        assert!(w.finish_manifest().groups.is_empty());

        // Subsequent group succeeds cleanly!
        w.pinned_group("good_pinned", |g| {
            let _ = g.linear("ok", 16, 16)?;
            // Failing sub_phase inside an otherwise good group rolls back only the failed sub_phase!
            let sub_err: Result<PhasedWeight<()>> = g.sub_phase("bad_sub", |p| {
                let _ = p.linear("discarded", 16, 16)?;
                Err(Error::Config("abort sub_phase".into()))
            });
            assert!(sub_err.is_err());
            Ok(())
        })
        .unwrap();
        let m = w.finish_manifest();
        assert_eq!(m.groups.len(), 1);
        assert_eq!(m.weights.len(), 1);
        assert_eq!(m.weights[0].key, "ok.weight");
        assert!(m.groups[0].sub_phases.is_empty());

        // Synthetic mode propagates single-block physical fit errors loudly
        let tiny_vram = WeightLoader::synthetic(QuantLane::Bf16, 1).with_vram_budget(1024, 512);
        let too_large = tiny_vram.streamed_blocks(
            2,
            |i| format!("b{i}"),
            |i, l| l.pp(format!("b.{i}")).linear("big", 512, 512),
        );
        assert!(too_large.is_err());
        assert!(tiny_vram.finish_manifest().groups.is_empty());

        // Large single-block sizes must never overflow single-block physical fit check
        let huge = u64::MAX / 2 + 1024;
        assert!(validate_single_block_fit(u64::MAX, 0, 0, &[huge, huge]).is_ok());
    }

    #[test]
    fn checkpoint_spec_supports_plain_i64_and_ignores_unrequested_unsupported_metadata() {
        use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Location, Metadata, ObjectRef, Tensor as TfsTensor};

        let tensors = vec![
            TfsTensor {
                key: "proj.weight".into(),
                dtype: Dtype::BF16,
                shape: vec![8, 8],
                body: Body::Data(Location {
                    chunk: 0,
                    offset: 0,
                    length: 128,
                }),
            },
            TfsTensor {
                key: "bn.num_batches_tracked".into(),
                dtype: Dtype::I64,
                shape: vec![],
                body: Body::Data(Location {
                    chunk: 0,
                    offset: 4096,
                    length: 8,
                }),
            },
            TfsTensor {
                key: "layers.0.blocks.0.attn.attns.0.relative_position_index".into(),
                dtype: Dtype::I64,
                shape: vec![4, 4],
                body: Body::Data(Location {
                    chunk: 0,
                    offset: 8192,
                    length: 16 * 8,
                }),
            },
            TfsTensor {
                key: "extra.unused_f64_meta".into(),
                dtype: Dtype::F64,
                shape: vec![2],
                body: Body::Data(Location {
                    chunk: 0,
                    offset: 12288,
                    length: 16,
                }),
            },
        ];
        let header = Header::new(
            vec![ObjectRef {
                sha256: "b".repeat(64),
                length: 16384,
            }],
            None,
            vec![Component {
                name: "vae".into(),
                class: ClassRef::new("diffusers", "0.36.0", "AutoencoderKLFlux2"),
                config: Config::new(),
                tensors,
                assets: BTreeMap::new(),
                config_file: None,
            }],
            Metadata::new(),
        )
        .unwrap();

        let spec = CheckpointSpec::from_header(&header, "vae").expect("from_header with I64 and extra F64");
        assert!(spec.contains_key("proj.weight"));
        assert!(spec.contains_key("bn.num_batches_tracked"));
        assert!(spec.contains_key("layers.0.blocks.0.attn.attns.0.relative_position_index"));
        assert!(!spec.contains_key("extra.unused_f64_meta"));
        assert!(spec.unsupported_keys.contains_key("extra.unused_f64_meta"));

        // Loading requested BF16 + scalar I64 + 2D I64 tensors succeeds cleanly without touching unused F64 extra.
        let wl = WeightLoader::from_checkpoint(spec, QuantPolicy::auto());
        wl.pinned_group("shared", |g| {
            let _ = g.linear_no_quant("proj", 8, 8)?;
            let bn = g.tensor_dtype("bn.num_batches_tracked", [], DType::I64)?;
            assert_eq!(bn.dtype, DType::I64);
            assert!(bn.shape.is_empty());
            let rpi = g.tensor_dtype(
                "layers.0.blocks.0.attn.attns.0.relative_position_index",
                [4, 4],
                DType::I64,
            )?;
            assert_eq!(rpi.dtype, DType::I64);
            assert_eq!(rpi.shape.as_slice(), &[4, 4]);
            Ok(())
        })
        .expect("requested I64 tensors must load cleanly");

        // Explicitly requesting the unsupported F64 key must still fail loudly.
        let err = wl.tensor_dtype("extra.unused_f64_meta", [2], DType::F32).unwrap_err();
        assert!(
            err.to_string().contains("unsupported plain dtype F64"),
            "unexpected error: {err}"
        );
    }

    fn adapter_lookup_header(
        exact: Option<CozyDtype>,
        alias: CozyDtype,
        alias_first: bool,
        composed: bool,
    ) -> Header {
        use tensorfs::format::{Component, Location, Metadata, ObjectRef, Tensor as StoredTensor};

        let mut component = Component { name: "transformer".into(), ..Default::default() };
        if composed {
            component.assets.insert(
                COMPOSED_ADAPTER_GRAPH_ASSET.into(),
                ObjectRef { sha256: "c".repeat(64), length: 4 },
            );
        }
        let mut push = |key: &str, dtype: CozyDtype, shape: Vec<u64>| {
            let offset = (component.tensors.len() as u64) * 4096;
            let length = dtype.byte_len(&shape).unwrap();
            component.tensors.push(StoredTensor {
                key: key.into(), dtype, shape,
                body: Body::Data(Location { chunk: 0, offset, length }),
            });
        };
        push("proj.base_layer.weight", alias.clone(), vec![8, 4]);
        push("proj.base_layer.bias", alias, vec![8]);
        if let Some(dtype) = exact {
            push("proj.weight", dtype.clone(), vec![4, 8]);
            push("proj.bias", dtype, vec![4]);
        }
        if !alias_first {
            component.tensors.reverse();
        }
        Header::new(
            vec![ObjectRef { sha256: "b".repeat(64), length: 16384 }],
            None, vec![component], Metadata::new(),
        ).unwrap()
    }

    #[test]
    fn adapter_lookup_exact_tensor_wins_independent_of_storage_order() {
        let engine = Engine::dry_run(SmArch::Sm89, 1, 0);
        for alias_first in [true, false] {
            let header = adapter_lookup_header(Some(CozyDtype::BF16), CozyDtype::F16, alias_first, true);
            let spec = CheckpointSpec::from_header(&header, "transformer").unwrap();
            let dry = WeightLoader::dry_run_component(&header, "transformer", &engine).unwrap();
            for (key, shape) in [("proj.weight", &[4, 8][..]), ("proj.bias", &[4][..])] {
                let stored = resolve_component_tensor(header.component("transformer").unwrap(), key).unwrap();
                assert_eq!(stored.key, key);
                assert_eq!(resolve_header_tensor(&header, "transformer", key), Some(stored));
                assert_eq!(spec.lane_for(key), QuantLane::Bf16);
                let t = dry.dry_run_tensor(key).unwrap();
                assert_eq!(t.shape.as_slice(), shape);
                assert_eq!(t.lane, QuantLane::Bf16);
            }
        }
    }

    #[test]
    fn adapter_lookup_unsupported_error_belongs_only_to_the_selected_tensor() {
        let engine = Engine::dry_run(SmArch::Sm89, 1, 0);
        for (exact, alias) in [(CozyDtype::BF16, CozyDtype::F64), (CozyDtype::F64, CozyDtype::BF16)] {
            let header = adapter_lookup_header(Some(exact.clone()), alias.clone(), true, true);
            let spec = CheckpointSpec::from_header(&header, "transformer").unwrap();
            let dry = WeightLoader::dry_run_component(&header, "transformer", &engine).unwrap();
            for (key, dtype) in [("proj.weight", exact), ("proj.base_layer.weight", alias)] {
                let usable = dtype == CozyDtype::BF16;
                assert_eq!(spec.contains_key(key), usable, "{key}");
                assert_eq!(spec.unsupported_keys.contains_key(key), !usable, "{key}");
                assert_eq!(dry.dry_run_tensor(key).is_ok(), usable, "{key}");
            }
        }
    }

    #[test]
    fn adapter_lookup_fallback_requires_composed_view() {
        let engine = Engine::dry_run(SmArch::Sm89, 1, 0);
        for composed in [false, true] {
            let header = adapter_lookup_header(None, CozyDtype::F16, true, composed);
            let spec = CheckpointSpec::from_header(&header, "transformer").unwrap();
            let dry = WeightLoader::dry_run_component(&header, "transformer", &engine).unwrap();
            for key in ["proj.weight", "proj.bias"] {
                assert_eq!(spec.contains_key(key), composed);
                assert_eq!(dry.dry_run_tensor(key).is_ok(), composed);
                let physical = resolve_header_tensor(&header, "transformer", key);
                assert_eq!(physical, resolve_component_tensor(header.component("transformer").unwrap(), key));
                assert_eq!(physical.is_some(), composed);
                if composed {
                    assert_eq!(physical.unwrap().key, base_layer_alias_key(key).unwrap());
                    assert_eq!(spec.lane_for(key), QuantLane::Fp16);
                }
            }
        }
    }

    #[test]
    fn validate_checkpoint_tensor_numel_catches_shape_mismatch_with_clear_error() {
        let expected_2048 = DimVec::from_slice(&[2048, 24]).unwrap();
        let expected_1024 = DimVec::from_slice(&[1024, 24]).unwrap();

        // Exact element count match succeeds (both for same-dtype and convert_bf16/convert_f32).
        validate_checkpoint_tensor_numel(
            "decoder.proj_in.weight",
            &[2048, 24],
            &expected_2048,
            "F32",
            DType::Bf16,
        )
        .expect("matching element count must succeed");

        // Mismatched [2048, 24] vs [1024, 24] fails loudly with both shapes and element counts.
        let err = validate_checkpoint_tensor_numel(
            "decoder.proj_in.weight",
            &[2048, 24],
            &expected_1024,
            "F32",
            DType::Bf16,
        )
        .expect_err("mismatched element count must fail loudly");
        let msg = err.to_string();
        assert!(
            msg.contains("decoder.proj_in.weight")
                && msg.contains("49152")
                && msg.contains("24576")
                && msg.contains("[2048, 24]")
                && msg.contains("[1024, 24]"),
            "unexpected error: {msg}"
        );

        // Overflowing checkpoint shape fails loudly.
        let ovf = validate_checkpoint_tensor_numel(
            "bad.overflow",
            &[u64::MAX, 2],
            &expected_1024,
            "F32",
            DType::F32,
        )
        .expect_err("overflowing shape must fail");
        assert!(ovf.to_string().contains("overflow"));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn build_cuda_region_layout_rejects_shape_mismatch_on_convert_bf16_and_convert_f32() {
        use std::collections::BTreeMap;
        use tensorfs::format::{
            Body, ClassRef, Component, Config, Dtype, Header, Location, Metadata,
            Tensor as TfsTensor,
        };
        use tensorfs::store::Store;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
        let raw_f32 = vec![0u8; 2048 * 24 * 4];
        let raw_bf16 = vec![0u8; 2048 * 24 * 2];
        let mut chunk = Vec::with_capacity(raw_f32.len() + raw_bf16.len() + 4096);
        chunk.extend_from_slice(&raw_f32);
        let pad = (4096 - (chunk.len() % 4096)) % 4096;
        chunk.resize(chunk.len() + pad, 0);
        let bf16_off = chunk.len() as u64;
        chunk.extend_from_slice(&raw_bf16);
        let chunk_ref = store.put_bytes(&chunk).unwrap();

        let header = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "vae".into(),
                class: ClassRef::new("diffusers", "0.36.0", "AutoencoderKLMiniMaxH3Image"),
                config: Config::new(),
                tensors: vec![
                    TfsTensor {
                        key: "decoder.proj_in.weight".into(),
                        dtype: Dtype::F32,
                        shape: vec![2048, 24],
                        body: Body::Data(Location {
                            chunk: 0,
                            offset: 0,
                            length: raw_f32.len() as u64,
                        }),
                    },
                    TfsTensor {
                        key: "decoder.norm_out.weight".into(),
                        dtype: Dtype::BF16,
                        shape: vec![2048, 24],
                        body: Body::Data(Location {
                            chunk: 0,
                            offset: bf16_off,
                            length: raw_bf16.len() as u64,
                        }),
                    },
                ],
                assets: BTreeMap::new(),
                config_file: None,
            }],
            Metadata::new(),
        )
        .unwrap();
        let ck = Arc::new(
            store
                .checkpoint(&store.put_bytes(&header.to_cbor().unwrap()).unwrap())
                .unwrap(),
        );
        let spec = Arc::new(CheckpointSpec::from_header(ck.header(), "vae").unwrap());
        let mode = LoaderMode::Checkpoint {
            spec,
            policy: QuantPolicy::auto(),
            live_checkpoint: Some(ck),
        };
        let manifest = BlockGroupManifest {
            name: "vae_decoder_pinned".into(),
            kind: BlockGroupKind::PinnedShared,
            logical_bytes: 0,
            aligned_bytes: 0,
            weights: Vec::new(),
            sub_phases: Vec::new(),
            stage_only: false,
        };

        let bad_bf16_entry = ActiveWeightEntry {
            key: "decoder.proj_in.weight".into(),
            shape: DimVec::from_slice(&[1024, 24]).unwrap(),
            dtype: DType::Bf16,
            lane: QuantLane::Bf16,
            logical_bytes: 1024 * 24 * 2,
            concat_group: None,
        };
        let err = build_cuda_region_layout(&manifest, &[bad_bf16_entry], &mode)
            .expect_err("convert_bf16 shape mismatch must fail loudly at layout time");
        assert!(
            err.to_string().contains("2048") && err.to_string().contains("1024"),
            "unexpected error: {err}"
        );

        let bad_f32_entry = ActiveWeightEntry {
            key: "decoder.norm_out.weight".into(),
            shape: DimVec::from_slice(&[1024, 24]).unwrap(),
            dtype: DType::F32,
            lane: QuantLane::Bf16,
            logical_bytes: 1024 * 24 * 4,
            concat_group: None,
        };
        let err = build_cuda_region_layout(&manifest, &[bad_f32_entry], &mode)
            .expect_err("convert_f32 shape mismatch must fail loudly at layout time");
        assert!(
            err.to_string().contains("2048") && err.to_string().contains("1024"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn pinned_module_rejects_temporary_pin_during_step_graph_capture() {
        use crate::v1::graph::{GraphKey, GraphRunOutcome, StepGraph};

        let loader = WeightLoader::synthetic(QuantLane::Bf16, 42);
        let pinned = std::sync::Arc::new(
            loader
                .pinned_group("shared_head", |g| g.linear("proj", 16, 16))
                .expect("pinned group"),
        );

        let mut ctx = StepCtx::new(64 * 1024);
        let mut graph = StepGraph::new(true);
        let key = GraphKey::new(0, 0, 12345);

        // Step 0: warmup runs eagerly (not capturing) -> with_pinned succeeds.
        ctx.begin_step();
        let out = graph
            .run(&mut ctx, key, |c| pinned.with_pinned(c, |_| Ok(())))
            .expect("warmup should allow with_pinned");
        assert_eq!(out, GraphRunOutcome::Warmup);

        // Step 1: capture runs with `c.is_capturing() == true` -> with_pinned MUST be rejected!
        ctx.begin_step();
        let err = graph
            .run(&mut ctx, key, |c| pinned.with_pinned(c, |_| Ok(())))
            .expect_err("with_pinned inside StepGraph capture must be rejected");
        assert!(
            matches!(err, Error::Schedule(ref msg) if msg.contains("shared_head") && msg.contains("StepGraph capture")),
            "unexpected error: {err}"
        );

        // Inside `ctx.no_graph(...)`, `is_capturing()` is false and the thunk runs on every replay,
        // so `with_pinned` is safe and succeeds through capture + replay!
        let pinned_for_thunk = std::sync::Arc::clone(&pinned);
        ctx.begin_step();
        let cap = graph
            .run(&mut ctx, key, |c| {
                let p = std::sync::Arc::clone(&pinned_for_thunk);
                c.no_graph(move |eager_ctx| p.with_pinned(eager_ctx, |_| Ok(())))
            })
            .expect("with_pinned inside ctx.no_graph must succeed during capture");
        assert_eq!(cap, GraphRunOutcome::Captured);

        ctx.begin_step();
        let rep = graph
            .run(&mut ctx, key, |_| unreachable!("replayed"))
            .expect("replay must succeed");
        assert_eq!(rep, GraphRunOutcome::Replayed);
    }

    #[test]
    fn expert_bank_builds_individual_regions_prefetches_runs_and_rolls_back() {
        let loader = WeightLoader::synthetic(QuantLane::Bf16, 7);
        let bank = loader
            .expert_bank(
                2,
                4,
                |l, e| format!("layer_{l}_expert_{e}"),
                |l, e, wl| {
                    let p = wl.pp(format!("model.layers.{l}.mlp.experts.{e}"));
                    let up = p.linear("gate_and_up_proj", 16, 32)?;
                    let down = p.linear("down_proj", 16, 16)?;
                    Ok((up, down))
                },
            )
            .expect("expert_bank");

        assert_eq!(bank.layers(), 2);
        assert_eq!(bank.experts_per_layer(), 4);
        assert_eq!(bank.len(), 8);
        assert!(!bank.is_empty());
        assert_eq!(bank.manifests().len(), 8);
        assert_eq!(bank.manifests()[5].name, "layer_1_expert_1");
        assert_eq!(
            bank.get(1, 2).unwrap().0.weight.key,
            "model.layers.1.mlp.experts.2.gate_and_up_proj.weight"
        );
        assert!(bank.get(2, 0).is_none());

        let manifest = loader.finish_manifest();
        assert_eq!(manifest.groups.len(), 8);
        assert_eq!(manifest.weights.len(), 16);
        assert!(manifest.groups.iter().all(|g| g.kind == BlockGroupKind::StreamedBlock));

        let ctx = StepCtx::new(64 * 1024);
        assert_eq!(bank.prefetch(&ctx, 0, &[1, 3]).unwrap(), 0);
        assert!(bank.prefetch(&ctx, 0, &[4]).is_err());

        let key = bank
            .with_expert(&ctx, 1, 3, |(up, _)| Ok(up.weight.key.clone()))
            .unwrap();
        assert_eq!(key, "model.layers.1.mlp.experts.3.gate_and_up_proj.weight");
        assert_eq!(bank.total_runs(), 1);

        // Cancellation is checked before running an expert.
        ctx.cancel_token().store(true, Ordering::Relaxed);
        assert!(bank.with_expert(&ctx, 0, 0, |_| Ok(())).is_err());

        // Rollback on failure leaves no partial groups/weights.
        let fail_loader = WeightLoader::manifest();
        let err: Result<ExpertBank<LinearWeights>> = fail_loader.expert_bank(
            2,
            2,
            |l, e| format!("l{l}_e{e}"),
            |l, e, wl| {
                if l == 1 && e == 0 {
                    return Err(Error::Config("boom".into()));
                }
                wl.pp(format!("l.{l}.e.{e}")).linear("w", 8, 8)
            },
        );
        assert!(err.is_err());
        assert!(fail_loader.finish_manifest().groups.is_empty());
        assert!(fail_loader.finish_manifest().weights.is_empty());

        // Stage-scoped group records manifest identically and executes inside `with_pinned`.
        let st_loader = WeightLoader::manifest();
        let stage = st_loader
            .stage_group("stage_vae", |wl| wl.pp("vae").linear("proj", 8, 8))
            .unwrap();
        let st_manifest = st_loader.finish_manifest();
        assert_eq!(st_manifest.groups.len(), 1);
        assert_eq!(st_manifest.groups[0].name, "stage_vae");
        assert_eq!(st_manifest.groups[0].kind, BlockGroupKind::PinnedShared);
        assert!(st_manifest.groups[0].stage_only);
        assert_eq!(st_manifest.pinned_bytes(), 0);
        let stage_ctx = StepCtx::new(64 * 1024);
        let k = stage
            .with_pinned(&stage_ctx, |l| Ok(l.weight.key.clone()))
            .unwrap();
        assert_eq!(k, "vae.proj.weight");
    }

    #[test]
    fn expert_bank_full_layer_pin_respects_vram_budget_and_admission() {
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;
        let full_bank = 64 * 72 * MIB; // 4,608 MiB canonical Hunyuan-Image-3 layer
        assert!(!admit_expert_bank_pin(false, 64, false, Some(64), full_bank, 2560 * MIB, 6 * GIB));
        assert!(!admit_expert_bank_pin(false, 64, false, Some(8), full_bank, 18 * GIB, 24 * GIB));
        assert!(admit_expert_bank_pin(false, 64, false, Some(64), full_bank, 18 * GIB, 24 * GIB));
        assert!(admit_expert_bank_pin(false, 64, true, Some(8), full_bank, 0, 6 * GIB));
        assert!(!admit_expert_bank_pin(true, 64, true, Some(64), full_bank, 18 * GIB, 24 * GIB));

        let tight_engine = Engine::cpu_with_vram_budget(SmArch::Sm89, 32 * 1024);
        let loader = WeightLoader::synthetic_on(Arc::clone(&tight_engine), QuantLane::Bf16, 11);
        let _dense = loader.pinned_group("dense", |g| g.linear("proj", 32, 32)).unwrap();
        let bank = loader
            .expert_bank(1, 8, |l, e| format!("l{l}_e{e}"), |l, e, wl| wl.pp(format!("l.{l}.e.{e}")).linear("w", 64, 64))
            .unwrap();
        let full_ids: Vec<usize> = (0..8).collect();
        assert_eq!(bank.layer_bytes(0).unwrap(), 64 * 1024);

        let tight_ctx = StepCtx::with_engine(tight_engine, 8 * 1024).unwrap();
        assert!(!bank.can_pin_full_layer_bank(&tight_ctx, 0, 8).unwrap());
        assert!(bank.try_with_experts_pinned(&tight_ctx, 0, &full_ids, |_| Ok(1usize)).unwrap().is_none());
        assert_eq!(bank.total_runs(), 0);

        let ample_ctx = tight_ctx.with_vram_budget_bytes(8 * MIB);
        assert!(!bank.can_pin_full_layer_bank(&ample_ctx, 0, 2).unwrap());
        assert!(bank.can_pin_full_layer_bank(&ample_ctx, 0, 8).unwrap());
        assert_eq!(bank.try_with_experts_pinned(&ample_ctx, 0, &full_ids, |p| Ok(p.len())).unwrap(), Some(8));
        assert_eq!(bank.total_runs(), 8);
    }

    #[test]
    fn plan_activates_before_loop_on_eager_and_warm_captured_reinvoke_but_never_during_capture() {
        // Eager (graphs disabled): activate before loop when inactive.
        assert!(should_activate_plan_before_loop(false, false, false));
        assert!(!should_activate_plan_before_loop(false, false, true));

        // Graphs enabled, blocks still need warmup/capture (`all_captured_before == false`):
        // MUST stay disabled before loop so lookahead never triggers OOM on eager warmup or races
        // with `varena::enter_capture` (single-block prefetch handles Step 0/1 instead).
        assert!(!should_activate_plan_before_loop(true, false, false));
        assert!(!should_activate_plan_before_loop(true, false, true));

        // Graphs enabled, all blocks already captured at matching (geometry, scratch_gen)
        // (`all_captured_before == true` — warm re-invoke or steady-state replay):
        // MUST activate BEFORE the block loop!
        assert!(should_activate_plan_before_loop(true, true, false));
        assert!(!should_activate_plan_before_loop(true, true, true));
    }

    #[test]
    fn linear_concat_rows_preserves_exact_manifest_bijection_and_lane_packing_flags() {
        let ck = CheckpointSpec::from_keys("transformer", Vec::new())
            .with_lane("layers.0.proj.q.weight", QuantLane::Int8ConvRot)
            .with_lane("layers.0.proj.k.weight", QuantLane::Int8ConvRot)
            .with_lane("layers.0.proj.v.weight", QuantLane::Int8ConvRot)
            .with_lane("layers.0.ff.w3.weight", QuantLane::Nvfp4)
            .with_lane("layers.0.ff.w1.weight", QuantLane::Nvfp4);
        let wl = WeightLoader::from_checkpoint(ck, QuantPolicy::auto())
            .with_target_arch(SmArch::Sm120);

        let (qkv, ff_up_gate) = wl
            .pinned_group("blk0", |g| {
                let b = g.pp("layers.0");
                let qkv = b
                    .pp("proj")
                    .linear_concat_rows(&[("q", 32), ("k", 32), ("v", 32)], 16)?;
                let ff = b
                    .pp("ff")
                    .linear_concat_rows(&[("w3", 48), ("w1", 48)], 16)?;
                Ok((qkv, ff))
            })
            .unwrap()
            .into_inner();

        assert_eq!(qkv.in_features, 16);
        assert_eq!(qkv.out_features, 96);
        assert!(qkv.weight.concat_info().unwrap().is_packed);
        assert_eq!(
            qkv.lora_targets(),
            vec![
                ("layers.0.proj.q", 32),
                ("layers.0.proj.k", 32),
                ("layers.0.proj.v", 32),
            ]
        );

        assert_eq!(ff_up_gate.in_features, 16);
        assert_eq!(ff_up_gate.out_features, 96);
        // Nvfp4 is not row-concatenable -> is_packed must be false (per-member fallback).
        assert!(!ff_up_gate.weight.concat_info().unwrap().is_packed);

        let manifest = wl.finish_manifest();
        let keys: Vec<&str> = manifest.weights.iter().map(|w| w.key.as_str()).collect();
        assert_eq!(
            keys,
            vec![
                "layers.0.proj.q.weight",
                "layers.0.proj.k.weight",
                "layers.0.proj.v.weight",
                "layers.0.ff.w3.weight",
                "layers.0.ff.w1.weight",
            ]
        );
        assert!(keys.iter().all(|k| !k.contains("__concat__")));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn build_cuda_region_layout_packs_concat_group_back_to_back_for_int8_fp8_and_bf16() {
        use std::collections::BTreeMap;
        use tensorfs::format::{
            Body, ClassRef, Component, Config, Dtype, Encoding, Header, Location, Metadata, Part,
            Tensor as TfsTensor,
        };
        use tensorfs::store::Store;

        // 1. Live checkpoint with Int8ConvRot, Fp8Rowwise, and Bf16 concat groups verifying zero
        //    inter-member 256B gaps AND 100% DirectChunkPlan compatibility.
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
        // Use non-256-aligned row byte sizes (out=12, in=16 -> 192 B weight, 48 B scale, 384 B bf16)
        // to prove there is ZERO 256-byte gap inserted between members!
        let mut chunk = vec![0u8; 64 * 1024];
        for (idx, b) in chunk.iter_mut().enumerate() {
            *b = (idx % 251) as u8;
        }
        let chunk_ref = store.put_bytes(&chunk).unwrap();

        let make_enc = |key: &str, scheme: &str, w_dt: Dtype, w_off: u64, s_off: u64| TfsTensor {
            key: key.into(),
            dtype: Dtype::BF16,
            shape: vec![12, 16],
            body: Body::Encoded {
                encoding: if scheme == "int8.convrot" {
                    Encoding::int8_convrot(16)
                } else {
                    Encoding {
                        scheme: scheme.into(),
                        params: BTreeMap::new(),
                    }
                },
                parts: vec![
                    Part {
                        role: "weight".into(),
                        dtype: w_dt,
                        shape: vec![12, 16],
                        chunk: 0,
                        offset: w_off,
                        length: 12 * 16,
                    },
                    Part {
                        role: "scale".into(),
                        dtype: Dtype::F32,
                        shape: vec![12],
                        chunk: 0,
                        offset: s_off,
                        length: 12 * 4,
                    },
                ],
            },
        };
        let make_bf16 = |key: &str, off: u64| TfsTensor {
            key: key.into(),
            dtype: Dtype::BF16,
            shape: vec![12, 16],
            body: Body::Data(Location {
                chunk: 0,
                offset: off,
                length: 12 * 16 * 2,
            }),
        };

        let header = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "transformer".into(),
                class: ClassRef::new("diffusers", "0.37.0", "TestModel"),
                config: Config::new(),
                tensors: vec![
                    make_enc("int8.q.weight", "int8.convrot", Dtype::I8, 0, 4096),
                    make_enc("int8.k.weight", "int8.convrot", Dtype::I8, 8192, 12288),
                    make_enc("int8.v.weight", "int8.convrot", Dtype::I8, 16384, 20480),
                    make_enc("fp8.w3.weight", "fp8.rowwise", Dtype::F8_E4M3, 24576, 28672),
                    make_enc("fp8.w1.weight", "fp8.rowwise", Dtype::F8_E4M3, 32768, 36864),
                    make_bf16("bf16.k.weight", 40960),
                    make_bf16("bf16.v.weight", 45056),
                ],
                assets: BTreeMap::new(),
                config_file: None,
            }],
            Metadata::new(),
        )
        .unwrap();
        let ck = Arc::new(
            store
                .checkpoint(&store.put_bytes(&header.to_cbor().unwrap()).unwrap())
                .unwrap(),
        );
        let spec = Arc::new(CheckpointSpec::from_header(ck.header(), "transformer").unwrap());
        let mode = LoaderMode::Checkpoint {
            spec,
            policy: QuantPolicy::auto(),
            live_checkpoint: Some(Arc::clone(&ck)),
        };
        let manifest = BlockGroupManifest {
            name: "block_0".into(),
            kind: BlockGroupKind::StreamedBlock,
            weights: Vec::new(),
            sub_phases: Vec::new(),
            logical_bytes: 0,
            aligned_bytes: 0,
            stage_only: false,
        };
        let mk_entry = |key: &str, lane: QuantLane, gid: u64| ActiveWeightEntry {
            key: key.into(),
            shape: DimVec::from_slice(&[12, 16]).unwrap(),
            dtype: DType::Bf16,
            lane,
            logical_bytes: 12 * 16 * 2,
            concat_group: Some(gid),
        };
        let entries = vec![
            mk_entry("int8.q.weight", QuantLane::Int8ConvRot, 1),
            mk_entry("int8.k.weight", QuantLane::Int8ConvRot, 1),
            mk_entry("int8.v.weight", QuantLane::Int8ConvRot, 1),
            mk_entry("fp8.w3.weight", QuantLane::Fp8Rowwise, 2),
            mk_entry("fp8.w1.weight", QuantLane::Fp8Rowwise, 2),
            mk_entry("bf16.k.weight", QuantLane::Bf16, 3),
            mk_entry("bf16.v.weight", QuantLane::Bf16, 3),
        ];

        let layout = build_cuda_region_layout(&manifest, &entries, &mode).unwrap();
        assert_eq!(layout.tensors.len(), 7);

        // Int8 group: weights strictly contiguous from 256B-aligned base_w (0, 192, 384)
        // and scales strictly contiguous from 256B-aligned base_s (768, 816, 864)!
        let q_w = &layout.tensors[0].parts[0];
        let k_w = &layout.tensors[1].parts[0];
        let v_w = &layout.tensors[2].parts[0];
        assert_eq!(q_w.region_offset % 256, 0);
        assert_eq!(k_w.region_offset, q_w.region_offset + 192);
        assert_eq!(v_w.region_offset, k_w.region_offset + 192);

        let q_s = &layout.tensors[0].parts[1];
        let k_s = &layout.tensors[1].parts[1];
        let v_s = &layout.tensors[2].parts[1];
        assert_eq!(q_s.region_offset % 256, 0);
        assert!(q_s.region_offset >= v_w.region_offset + 192);
        assert_eq!(k_s.region_offset, q_s.region_offset + 48);
        assert_eq!(v_s.region_offset, k_s.region_offset + 48);

        // Fp8 group: weights contiguous (192B step) and scales contiguous (48B step)!
        let w3_w = &layout.tensors[3].parts[0];
        let w1_w = &layout.tensors[4].parts[0];
        assert_eq!(w3_w.region_offset % 256, 0);
        assert_eq!(w1_w.region_offset, w3_w.region_offset + 192);
        let w3_s = &layout.tensors[3].parts[1];
        let w1_s = &layout.tensors[4].parts[1];
        assert_eq!(w3_s.region_offset % 256, 0);
        assert_eq!(w1_s.region_offset, w3_s.region_offset + 48);

        // Bf16 group: weights contiguous (384B step, NOT padded to 512B)!
        let bk = &layout.tensors[5].parts[0];
        let bv = &layout.tensors[6].parts[0];
        assert_eq!(bk.region_offset % 256, 0);
        assert_eq!(bv.region_offset, bk.region_offset + 384);

        // DirectChunkPlan MUST accept the packed back-to-back region layout cleanly!
        let plan = crate::raw_weights::DirectChunkPlan::try_from_layout(
            ck.header(),
            &layout,
            layout.aligned_bytes as usize,
        )
        .unwrap()
        .expect("packed concat layout must support DirectChunkPlan zero-copy streaming");
        assert_eq!(plan.total_data_bytes, 3 * (192 + 48) + 2 * (192 + 48) + 2 * 384);
    }

    #[test]
    fn linear_concat_rows_rejects_duplicate_members_and_marks_ungrouped_unpacked() {
        let wl = WeightLoader::synthetic(QuantLane::Int8ConvRot, 7);
        let err = wl
            .linear_concat_rows(&[("q", 16), ("k", 16), ("q", 16)], 16)
            .expect_err("duplicate member names must be rejected up front");
        assert!(
            err.to_string().contains("duplicate member"),
            "unexpected error: {err}"
        );
        // No partial registrations should leak on duplicate-member error.
        assert!(wl.finish_manifest().weights.is_empty());

        // Ungrouped linear_concat_rows (outside pinned_group/streamed_group) must set
        // `is_packed = false` because no active GPU block group tagged its entries.
        let wl2 = WeightLoader::synthetic(QuantLane::Int8ConvRot, 9);
        let ungrouped = wl2
            .linear_concat_rows(&[("q", 16), ("k", 16)], 16)
            .unwrap();
        assert!(!ungrouped.weight.concat_info().unwrap().is_packed);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn build_cuda_region_layout_failed_concat_group_packs_all_members_individually_256b_aligned() {
        let manifest = BlockGroupManifest {
            name: "block_fallback".into(),
            kind: BlockGroupKind::StreamedBlock,
            weights: Vec::new(),
            sub_phases: Vec::new(),
            logical_bytes: 0,
            aligned_bytes: 0,
            stage_only: false,
        };
        let mode = LoaderMode::Synthetic {
            lane: QuantLane::Int8ConvRot,
            seed: 42,
        };
        // entries[0] has mismatched dtype (F32) while entries[1..3] are identical Bf16/Int8ConvRot.
        // Previously, falling through with `idx += 1` would re-pack entries[1..3] as a suffix
        // concat group without 256B alignment. All 3 must be packed individually, 256B-aligned.
        let entries = vec![
            ActiveWeightEntry {
                key: "blk.q.weight".into(),
                shape: DimVec::from_slice(&[12, 16]).unwrap(),
                dtype: DType::F32,
                lane: QuantLane::Int8ConvRot,
                logical_bytes: 12 * 16 * 4,
                concat_group: Some(7),
            },
            ActiveWeightEntry {
                key: "blk.k.weight".into(),
                shape: DimVec::from_slice(&[12, 16]).unwrap(),
                dtype: DType::Bf16,
                lane: QuantLane::Int8ConvRot,
                logical_bytes: 12 * 16 * 2,
                concat_group: Some(7),
            },
            ActiveWeightEntry {
                key: "blk.v.weight".into(),
                shape: DimVec::from_slice(&[12, 16]).unwrap(),
                dtype: DType::Bf16,
                lane: QuantLane::Int8ConvRot,
                logical_bytes: 12 * 16 * 2,
                concat_group: Some(7),
            },
        ];

        let layout = build_cuda_region_layout(&manifest, &entries, &mode).unwrap();
        assert_eq!(layout.tensors.len(), 3);
        for t in &layout.tensors {
            assert_eq!(t.parts.len(), 2, "each int8 entry has weight + scale");
            for p in &t.parts {
                assert_eq!(
                    p.region_offset % 256,
                    0,
                    "fallback tensor {} part {} offset {} must be 256B-aligned",
                    t.key,
                    p.role,
                    p.region_offset
                );
            }
        }
        // Verify entries[1] and entries[2] were NOT suffix-packed back-to-back (192B apart):
        let k_w_off = layout.tensors[1].parts[0].region_offset;
        let v_w_off = layout.tensors[2].parts[0].region_offset;
        assert!(
            v_w_off >= k_w_off + 512,
            "k and v must each occupy individually aligned weight+scale slots, got k={k_w_off}, v={v_w_off}"
        );
    }

    fn build_safetensors_buffer(
        entries: &[(&str, &str, &[usize], &[u8])],
        metadata: Option<serde_json::Value>,
    ) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        if let Some(meta) = metadata {
            header.insert("__metadata__".to_owned(), meta);
        }
        let mut payload = Vec::new();
        for &(name, dtype, shape, raw) in entries {
            let start = payload.len();
            payload.extend_from_slice(raw);
            let end = payload.len();
            header.insert(
                name.to_owned(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&payload);
        out
    }

    #[test]
    fn safetensors_roundtrip_f32_bf16_f16_and_linear_forward_on_cpu() {
        use crate::v1::engine::encode_f32_to_bytes;

        // fc1: [2, 4] F32 weight + [2] F16 bias
        // fc2: [2, 2] BF16 weight
        // Plus raw typed tensors (F8_E4M3, I8, I32, U8) to verify exact bit-level preservation.
        let w1_f32 =
            encode_f32_to_bytes(&[1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 3.0, -1.0], DType::F32).unwrap();
        let b1_f16 = encode_f32_to_bytes(&[0.5, -0.25], DType::Fp16).unwrap();
        let w2_bf16 = encode_f32_to_bytes(&[2.0, 0.0, 1.0, 1.0], DType::Bf16).unwrap();
        let fp8_raw = [0x38u8, 0x40, 0x44, 0x48];
        let i8_raw = [(-3i8) as u8, 5u8, 0u8, 127u8];
        let i32_raw: Vec<u8> = [7i32, -42i32]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
        let u8_raw = [10u8, 20, 30];
        let scalar_raw = 3.5f32.to_le_bytes();

        let buf = build_safetensors_buffer(
            &[
                ("empty.zero", "F32", &[0, 4], &[]),
                ("scalar.f32", "F32", &[], &scalar_raw),
                ("fc1.weight", "F32", &[2, 4], &w1_f32),
                ("fc1.bias", "F16", &[2], &b1_f16),
                ("fc2.weight", "BF16", &[2, 2], &w2_bf16),
                ("quant.fp8", "F8_E4M3", &[2, 2], &fp8_raw),
                ("quant.i8", "I8", &[4], &i8_raw),
                ("meta.i32", "I32", &[2], &i32_raw),
                ("meta.u8", "U8", &[3], &u8_raw),
            ],
            Some(serde_json::json!({ "format": "pt", "author": "strassen-test" })),
        );

        let engine = Engine::cpu(SmArch::Sm89);
        let wl = WeightLoader::from_safetensors_bytes(Arc::clone(&engine), &buf).unwrap();
        let model = wl
            .pinned_group("mlp", |g| {
                let fc1 = g.linear_bias("fc1", 4, 2)?;
                let fc2 = g.linear("fc2", 2, 2)?;
                let q_fp8 = g.tensor_dtype("quant.fp8", [2, 2], DType::Fp8E4m3)?;
                let q_i8 = g.tensor_dtype("quant.i8", [4], DType::I8)?;
                let m_i32 = g.tensor_dtype("meta.i32", [2], DType::I32)?;
                let m_u8 = g.tensor_dtype("meta.u8", [3], DType::U8)?;
                let scalar = g.tensor_dtype("scalar.f32", [0usize; 0], DType::F32)?;
                let empty = g.tensor_dtype("empty.zero", [0, 4], DType::F32)?;
                Ok((fc1, fc2, q_fp8, q_i8, m_i32, m_u8, scalar, empty))
            })
            .unwrap();

        assert_eq!(model.2.host_bytes().unwrap(), &fp8_raw);
        assert_eq!(model.3.host_bytes().unwrap(), &i8_raw);
        assert_eq!(model.4.host_bytes().unwrap(), i32_raw.as_slice());
        assert_eq!(model.5.host_bytes().unwrap(), &u8_raw);
        assert!(model.6.shape.is_empty());
        assert_eq!(model.6.host_f32().unwrap(), vec![3.5]);
        assert_eq!(model.7.shape.as_slice(), &[0, 4]);
        assert!(model.7.host_bytes().unwrap().is_empty());

        let ctx = StepCtx::with_engine(engine, 256 * 1024).unwrap();
        ctx.begin_step();
        let x = ctx
            .from_host_f32_as_bf16(&[1.0, 2.0, 3.0, 4.0], [1, 4])
            .unwrap();
        let y = model
            .with_pinned(&ctx, |(fc1, fc2, ..)| {
                let h = fc1.forward(&ctx, &x)?;
                fc2.forward(&ctx, &h)
            })
            .unwrap();
        let vals = ctx.to_host_f32(&y).unwrap();
        // h = [1*1 + 2*2 + 0.5, 3*3 - 1*4 - 0.25] = [5.5, 4.75]
        // y = [2*5.5, 5.5 + 4.75] = [11.0, 10.25]
        assert_eq!(y.shape(), &[1, 2]);
        assert!((vals[0] - 11.0).abs() < 1e-2, "got {:?}", vals);
        assert!((vals[1] - 10.25).abs() < 1e-2, "got {:?}", vals);
    }

    #[test]
    fn safetensors_single_file_and_multi_shard_roundtrip() {
        use crate::v1::engine::encode_f32_to_bytes;

        let dir = tempfile::tempdir().unwrap();
        let w1 = encode_f32_to_bytes(&[1.0, 0.0, 0.0, 2.0], DType::F32).unwrap();
        let b1 = encode_f32_to_bytes(&[0.5, -0.5], DType::Bf16).unwrap();
        let w2 = encode_f32_to_bytes(&[3.0, 1.0], DType::Fp16).unwrap();

        let single_path = dir.path().join("single.safetensors");
        std::fs::write(
            &single_path,
            build_safetensors_buffer(
                &[
                    ("fc1.weight", "F32", &[2, 2], &w1),
                    ("fc1.bias", "BF16", &[2], &b1),
                ],
                None,
            ),
        )
        .unwrap();

        let engine = Engine::cpu(SmArch::Sm89);
        let wl_single = WeightLoader::from_safetensors(Arc::clone(&engine), &single_path).unwrap();
        let fc1_single = wl_single
            .pinned_group("single", |g| g.linear_bias("fc1", 2, 2))
            .unwrap();
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 256 * 1024).unwrap();
        ctx.begin_step();
        let x = ctx.from_host_f32_as_bf16(&[2.0, 3.0], [1, 2]).unwrap();
        let y = fc1_single
            .with_pinned(&ctx, |l| l.forward(&ctx, &x))
            .unwrap();
        let vals = ctx.to_host_f32(&y).unwrap();
        // [1*2 + 0.5, 2*3 - 0.5] = [2.5, 5.5]
        assert!((vals[0] - 2.5).abs() < 1e-2, "got {:?}", vals);
        assert!((vals[1] - 5.5).abs() < 1e-2, "got {:?}", vals);

        // Multi-shard load across two files
        let shard1 = dir.path().join("model-00001-of-00002.safetensors");
        let shard2 = dir.path().join("model-00002-of-00002.safetensors");
        std::fs::write(
            &shard1,
            build_safetensors_buffer(
                &[
                    ("fc1.weight", "F32", &[2, 2], &w1),
                    ("fc1.bias", "BF16", &[2], &b1),
                ],
                None,
            ),
        )
        .unwrap();
        std::fs::write(
            &shard2,
            build_safetensors_buffer(&[("fc2.weight", "F16", &[1, 2], &w2)], None),
        )
        .unwrap();

        let wl_sharded =
            WeightLoader::from_safetensors_files(Arc::clone(&engine), [&shard1, &shard2]).unwrap();
        let net = wl_sharded
            .pinned_group("sharded", |g| {
                Ok((g.linear_bias("fc1", 2, 2)?, g.linear("fc2", 2, 1)?))
            })
            .unwrap();
        let y2 = net
            .with_pinned(&ctx, |(l1, l2)| {
                let h = l1.forward(&ctx, &x)?;
                l2.forward(&ctx, &h)
            })
            .unwrap();
        let out2 = ctx.to_host_f32(&y2).unwrap();
        // 3*2.5 + 1*5.5 = 13.0
        assert_eq!(y2.shape(), &[1, 1]);
        assert!((out2[0] - 13.0).abs() < 1e-2, "got {:?}", out2);

        // Duplicate key across shards must fail with Error::Weights
        let dup_err = WeightLoader::from_safetensors_files(Arc::clone(&engine), [&shard1, &shard1])
            .expect_err("duplicate shard keys must be rejected");
        assert!(matches!(dup_err, Error::Weights(_)));
        assert!(dup_err.to_string().contains("duplicate"));

        // Empty shard list must fail with Error::Weights
        let empty_err =
            WeightLoader::from_safetensors_files(Arc::clone(&engine), std::iter::empty::<&Path>())
                .expect_err("empty shard list must be rejected");
        assert!(matches!(empty_err, Error::Weights(_)));

        // Missing path must fail with Error::Weights
        let missing_err =
            WeightLoader::from_safetensors(engine, dir.path().join("does-not-exist.safetensors"))
                .expect_err("missing file must fail");
        assert!(matches!(missing_err, Error::Weights(_)));
    }

    #[test]
    fn safetensors_rejects_malformed_truncated_oob_overlapping_and_wrong_size() {
        let engine = Engine::cpu(SmArch::Sm89);

        // 1. Truncated buffers (< 8 bytes)
        let truncated: [&[u8]; 2] = [&[], &[1, 2, 3, 4]];
        for bad in truncated {
            let err = WeightLoader::from_safetensors_bytes(Arc::clone(&engine), bad)
                .expect_err("truncated buffer must fail");
            assert!(matches!(err, Error::Weights(_)));
        }

        // 2. Zero header length & header length exceeding MAX_SAFETENSORS_HEADER_BYTES
        for bad_len in [0u64, MAX_SAFETENSORS_HEADER_BYTES + 1, 1024] {
            let mut buf = bad_len.to_le_bytes().to_vec();
            buf.extend_from_slice(b"{}");
            let err = WeightLoader::from_safetensors_bytes(Arc::clone(&engine), &buf)
                .expect_err("invalid header length must fail");
            assert!(matches!(err, Error::Weights(_)));
        }

        // Helper to wrap raw header bytes + payload
        let raw_st = |header: &[u8], payload: &[u8]| {
            let mut buf = (header.len() as u64).to_le_bytes().to_vec();
            buf.extend_from_slice(header);
            buf.extend_from_slice(payload);
            buf
        };

        // 3. Invalid UTF-8 & malformed JSON & non-object JSON
        let bad_headers: [&[u8]; 3] = [&[0xff, 0xfe], b"{not json", b"[]"];
        for bad_hdr in bad_headers {
            let err =
                WeightLoader::from_safetensors_bytes(Arc::clone(&engine), &raw_st(bad_hdr, &[]))
                    .expect_err("malformed header must fail");
            assert!(matches!(err, Error::Weights(_)));
        }

        // 4. Unsupported dtype
        let unsupported = raw_st(
            br#"{"w":{"dtype":"F64","shape":[1],"data_offsets":[0,8]}}"#,
            &[0u8; 8],
        );
        let err = WeightLoader::from_safetensors_bytes(Arc::clone(&engine), &unsupported)
            .expect_err("unsupported dtype must fail");
        assert!(matches!(err, Error::Weights(_)));

        // 5. Reversed offsets (start > end)
        let reversed = raw_st(
            br#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[8,4]}}"#,
            &[0u8; 8],
        );
        let err = WeightLoader::from_safetensors_bytes(Arc::clone(&engine), &reversed)
            .expect_err("start > end must fail");
        assert!(matches!(err, Error::Weights(_)));

        // 6. Out-of-bounds offset (and hostile u64::MAX wraparound attempt)
        let oob = raw_st(
            br#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#,
            &[0u8; 4],
        );
        let err = WeightLoader::from_safetensors_bytes(Arc::clone(&engine), &oob)
            .expect_err("OOB offset must fail");
        assert!(matches!(err, Error::Weights(_)));

        let wrap_hdr = format!(
            r#"{{"w":{{"dtype":"U8","shape":[1],"data_offsets":[{},{}]}}}}"#,
            u64::MAX - 2,
            u64::MAX - 1
        );
        let wrap = raw_st(wrap_hdr.as_bytes(), &[0u8; 4]);
        let err = WeightLoader::from_safetensors_bytes(Arc::clone(&engine), &wrap)
            .expect_err("u64 wraparound offset must fail");
        assert!(matches!(err, Error::Weights(_)));

        // 7. Wrong byte span for (shape, dtype)
        let wrong_size = raw_st(
            br#"{"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,8]}}"#,
            &[0u8; 16],
        );
        let err = WeightLoader::from_safetensors_bytes(Arc::clone(&engine), &wrong_size)
            .expect_err("byte span mismatch must fail");
        assert!(matches!(err, Error::Weights(_)));

        // 8. Overlapping data_offsets
        let overlap = raw_st(
            br#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}"#,
            &[0u8; 12],
        );
        let err = WeightLoader::from_safetensors_bytes(Arc::clone(&engine), &overlap)
            .expect_err("overlapping offsets must fail");
        assert!(matches!(err, Error::Weights(_)));
        assert!(err.to_string().contains("overlapping"));

        // 9. Declaration-time shape mismatch, non-float dtype mismatch, and missing key
        let valid = build_safetensors_buffer(
            &[
                ("w.weight", "F32", &[2, 4], &[0u8; 32]),
                ("q.weight", "I8", &[4], &[0u8; 4]),
            ],
            None,
        );
        let wl = WeightLoader::from_safetensors_bytes(engine, &valid).unwrap();
        let shape_err = wl
            .linear("w", 2, 4) // declares [4, 2] vs stored [2, 4]
            .expect_err("shape mismatch must fail");
        assert!(matches!(shape_err, Error::Weights(_)));

        let dtype_err = wl
            .tensor_dtype("q.weight", [4], DType::Bf16)
            .expect_err("I8 -> Bf16 cast must fail");
        assert!(matches!(dtype_err, Error::Weights(_)));

        let missing_err = wl
            .linear("absent", 4, 2)
            .expect_err("missing required key must fail");
        assert!(matches!(missing_err, Error::Weights(_)));
    }

    #[test]
    fn verify_manifest_bijection_and_family_json_parsing_cover_exact_missing_extra_and_shape() {
        let loader = WeightLoader::manifest();
        let _w = loader.linear("proj", 4, 8).unwrap();
        let _b = loader.tensor("proj.bias", [8]).unwrap();
        let manifest = loader.finish_manifest();

        let json = r#"{
            "components": {
                "transformer": {
                    "keys": [
                        ["proj.weight", [8, 4]],
                        ["proj.bias", [8]]
                    ]
                }
            }
        }"#;
        let parsed = parse_family_component_keys(json, "transformer").unwrap();
        assert_eq!(parsed.len(), 2);
        let matched = manifest
            .verify_bijection("test", parsed.iter().map(|(k, s)| (k.as_str(), s.as_slice())))
            .unwrap();
        assert_eq!(matched, 2);

        // Missing canonical key fails
        assert!(
            manifest
                .verify_bijection("test", [("proj.weight", [8u64, 4].as_slice())])
                .is_err()
        );
        // Shape mismatch fails
        assert!(
            manifest
                .verify_bijection(
                    "test",
                    [
                        ("proj.weight", [4u64, 8].as_slice()),
                        ("proj.bias", [8u64].as_slice()),
                    ],
                )
                .is_err()
        );
        // Duplicate canonical key fails
        assert!(
            manifest
                .verify_bijection(
                    "test",
                    [
                        ("proj.weight", [8u64, 4].as_slice()),
                        ("proj.weight", [8u64, 4].as_slice()),
                    ],
                )
                .is_err()
        );
    }

    #[test]
    fn weight_manifest_to_need_set_and_to_selections_emit_exact_keys_and_side_files() {
        let loader = WeightLoader::manifest();
        let _q = loader.linear("transformer_blocks.0.attn.to_q", 16, 16).unwrap();
        let _n = loader.rms_norm("norm_out.norm", 16, 1e-6).unwrap();
        let manifest = loader.finish_manifest();

        let needs = manifest
            .to_need_set("transformer")
            .with_exclude_patterns(["transformer_blocks.*.adaln_proj.*", "time_embedder.*"])
            .with_include_assets(true)
            .with_repo_files([
                tensorfs::TABLE_INDEX_PATH,
                "tables/adaln_fl2va_default.safetensors",
            ]);

        assert_eq!(needs.component, "transformer");
        assert!(needs.include_keys.contains("transformer_blocks.0.attn.to_q.weight"));
        assert!(needs.include_keys.contains("norm_out.norm.weight"));
        assert_eq!(needs.include_keys.len(), 2);

        let sels = needs.to_selections();
        assert_eq!(sels.len(), 2);
        assert_eq!(
            sels[0],
            Selection::ComponentFilter {
                component: "transformer".into(),
                include: Some(vec![
                    "norm_out.norm.weight".into(),
                    "transformer_blocks.0.attn.to_q.weight".into(),
                ]),
                exclude: vec![
                    "transformer_blocks.*.adaln_proj.*".into(),
                    "time_embedder.*".into(),
                ],
                include_assets: true,
            }
        );
        assert_eq!(
            sels[1],
            Selection::RepoFiles {
                paths: vec![
                    "tables/adaln_fl2va_default.safetensors".into(),
                    tensorfs::TABLE_INDEX_PATH.into(),
                ],
            }
        );
    }

    #[test]
    fn prefetch_needed_and_side_file_table_skip_excluded_adaln_proj_chunks() {
        use tensorfs::format::{
            Body, ClassRef, Component, Dtype as TfsDtype, Location, ObjectRef, TableIndex,
            Tensor as TfsTensor, Tree, TABLE_INDEX_PATH,
        };
        use tensorfs::store::{ObjectFetcher, Store};

        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();

        let attn_bytes = vec![0x11u8; 4096];
        let adaln_bytes = vec![0x22u8; 4096];
        let st_bytes = b"ST_ADALN_TABLE_BYTES".to_vec();
        let meta_bytes = br#"{"final_normalization":{"table_key":"norm_out.table"}}"#.to_vec();

        let c_attn = ObjectRef::of(&attn_bytes);
        let c_adaln = ObjectRef::of(&adaln_bytes);
        let o_table = ObjectRef::of(&st_bytes);
        let o_meta = ObjectRef::of(&meta_bytes);

        let mut idx = TableIndex::new();
        idx.tables.insert(
            "adaln/transformer/default".into(),
            TableEntry {
                file: "tables/adaln_fl2va_default.safetensors".into(),
                meta: Some("tables/adaln_fl2va_default.json".into()),
                component: "transformer".into(),
                replaces: vec!["transformer_blocks.*.adaln_proj.*".into()],
                kind: "adaln_table".into(),
                schedule_fingerprint: Some("fp-h3".into()),
            },
        );
        let idx_bytes = idx.to_bytes().unwrap();
        let o_idx = ObjectRef::of(&idx_bytes);

        let header = Header::new(
            vec![c_attn.clone(), c_adaln.clone()],
            None,
            vec![Component {
                name: "transformer".into(),
                class: ClassRef::new("diffusers", "0", "MiniMaxH3"),
                tensors: vec![
                    TfsTensor {
                        key: "transformer_blocks.0.attn.to_q.weight".into(),
                        dtype: TfsDtype::U8,
                        shape: vec![4096],
                        body: Body::Data(Location { chunk: 0, offset: 0, length: 4096 }),
                    },
                    TfsTensor {
                        key: "transformer_blocks.0.adaln_proj.linear.weight".into(),
                        dtype: TfsDtype::U8,
                        shape: vec![4096],
                        body: Body::Data(Location { chunk: 1, offset: 0, length: 4096 }),
                    },
                ],
                ..Default::default()
            }],
            BTreeMap::new(),
        )
        .unwrap();
        let header_ref = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let mut repo_files = BTreeMap::new();
        repo_files.insert(TABLE_INDEX_PATH.to_owned(), o_idx.clone());
        repo_files.insert("tables/adaln_fl2va_default.safetensors".to_owned(), o_table.clone());
        repo_files.insert("tables/adaln_fl2va_default.json".to_owned(), o_meta.clone());
        let tree_ref = store
            .put_tree(&Tree::of("bf16", header_ref, &repo_files).unwrap())
            .unwrap();

        struct SelectiveMockFetcher {
            store: Store,
            attn_bytes: Vec<u8>,
            idx_bytes: Vec<u8>,
            st_bytes: Vec<u8>,
            meta_bytes: Vec<u8>,
        }
        impl ObjectFetcher for SelectiveMockFetcher {
            fn ensure_component(&self, _: &str, _: Option<&str>, _: &str) -> tensorfs::store::Result<()> {
                panic!("full ensure_component must not be called")
            }
            fn ensure_objects(&self, _: &str, _: &[String]) -> tensorfs::store::Result<()> {
                self.store.put_bytes(&self.attn_bytes)?;
                self.store.put_bytes(&self.idx_bytes)?;
                self.store.put_bytes(&self.st_bytes)?;
                self.store.put_bytes(&self.meta_bytes)?;
                Ok(())
            }
        }

        let ck = store
            .at_checkpoint(&tree_ref)
            .unwrap()
            .with_fetcher(Arc::new(SelectiveMockFetcher {
                store: store.clone(),
                attn_bytes: attn_bytes.clone(),
                idx_bytes: idx_bytes.clone(),
                st_bytes: st_bytes.clone(),
                meta_bytes: meta_bytes.clone(),
            }));

        let needs = TensorNeedSet::new("transformer")
            .with_exclude_patterns(["transformer_blocks.*.adaln_proj.*"])
            .with_repo_files([
                TABLE_INDEX_PATH,
                "tables/adaln_fl2va_default.safetensors",
                "tables/adaln_fl2va_default.json",
            ]);

        let wanted = tensorfs::store::checkpoint::wanted_filtered(
            ck.header(),
            Some(ck.repo_files()),
            &needs.to_selections(),
        )
        .unwrap();
        assert!(wanted.contains(&c_attn));
        assert!(!wanted.contains(&c_adaln), "adaln_proj chunk must be excluded");
        assert!(wanted.contains(&o_table));

        WeightLoader::prefetch_needed(&ck, &needs).unwrap();
        assert!(store.holds(&c_attn));
        assert!(!store.holds(&c_adaln), "excluded adaln_proj chunk must never be downloaded");

        let loaded = SideFileTable::load(&ck, "adaln/transformer/default")
            .unwrap()
            .expect("side-file table must load");
        assert_eq!(loaded.safetensors_bytes, st_bytes);
        assert_eq!(loaded.replaced_patterns(), &["transformer_blocks.*.adaln_proj.*"]);
        let meta = loaded.meta_json().unwrap().expect("meta json");
        assert_eq!(meta["final_normalization"]["table_key"], "norm_out.table");
    }

    #[test]
    fn streamed_blocks_never_bypass_cow_lora_bake_with_prefetched_base_pin() {
        // Without an active LoRA (fp == 0), prefetched base pins are always safe to reuse.
        assert!(should_reuse_prefetched_pin(0, false));
        assert!(should_reuse_prefetched_pin(0, true));

        // With an active LoRA (fp != 0), reusing a prefetched pin is ONLY valid when the block's
        // CoW baked overlay is already active; otherwise we must drop the prefetched base pin and
        // run `acquire_group_pin_with_cow_bake` at the block boundary to avoid leaking baked pins
        // into `cuda.auto_pinned_regions` across streamed blocks.
        assert!(!should_reuse_prefetched_pin(0xCAFE_BABE, false));
        assert!(should_reuse_prefetched_pin(0xCAFE_BABE, true));
    }

    #[test]
    fn shared_weight_provider_serves_zero_copy_slices_and_falls_back_when_unattached() {
        struct MapProvider(BTreeMap<String, Arc<SharedHostWeightMapping>>);
        impl SharedWeightProvider for MapProvider {
            fn resolve_shared_weight(&self, key: &str) -> Option<Arc<SharedHostWeightMapping>> { self.0.get(key).cloned() }
        }
        let backing = Arc::new(vec![0x3Cu8; 16]);
        let ptr = backing.as_ptr() as usize;
        let full = Arc::new(SharedHostWeightMapping::new("slab-1", "sha256:abc", backing, false));
        let sub = Arc::new(full.slice(4, 8).unwrap());
        assert_eq!(sub.backing_addr(), ptr + 4);
        assert!(full.slice(12, 8).is_err());

        let provider: Arc<dyn SharedWeightProvider> = Arc::new(MapProvider(BTreeMap::from([("blk.0.proj.weight".into(), sub)])));
        let loader = WeightLoader::manifest().with_shared_weight_provider(provider);
        let blocks = loader.streamed_blocks(1, |i| format!("blk.{i}"), |i, l| {
            let b = l.pp(format!("blk.{i}"));
            Ok((b.linear("proj", 2, 2)?, b.linear("other", 2, 2)?))
        }).unwrap();
        let (attached, fallback) = blocks.get(0).unwrap();
        assert_eq!(attached.weight.shared_mapping().unwrap().backing_addr(), ptr + 4);
        assert_eq!(attached.weight.host_bytes().unwrap().as_ptr() as usize, ptr + 4);
        assert!(fallback.weight.shared_mapping().is_none());
        assert!(blocks.resolve_shared_block_weight("blk.0.proj.weight").is_some());
        assert!(blocks.resolve_shared_block_weight("blk.0.other.weight").is_none());
    }
}

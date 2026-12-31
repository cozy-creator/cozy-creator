//! Direct in-process `tensorfs` `cozytensors/2` weight resolver and layout planner.
//!
//! Supports Cozy's production weight lanes (`bf16`, `fp16`, `fp8.rowwise`, `fp8.tensorwise`,
//! `int8.convrot`, `nvfp4`, `svdq.nvfp4`, `w4a8.convrot`) and resolves pack-time `cozytensors/2`
//! `component_groups` directly without `DitArchitecture` (`tfs-324` Phase 3). The packed sizes
//! feed the memory planner; `strassen::exec` reads the bytes itself.

use std::collections::BTreeMap;

use cozytensors::ExecLayout;
use cozytensors::format::{Body, Dtype, GroupKind, Header, Location, Tensor, V2_REQUIRED_ERROR};
use serde::{Deserialize, Serialize};

use crate::models::BlockGroupKind;
use crate::{Error, Result};

pub use crate::kernels::QuantLane;

/// Alignment of tensor parts inside a packed `varena` `Region` (matches
/// `varena` pack alignment and CUDA TMA/vectorized load alignment).
pub const VARENA_PART_ALIGN: u64 = 256;

/// Detect and strictly validate the canonical quantization lane from a `cozytensors::format::Tensor`.
///
/// Enforces [`cozytensors::ExecLayout::validate_canonical`] so non-canonical wire encodings (such as
/// ComfyUI NVFP4 with `nibble_order="high_first"` or `scale_layout="cublas_128x4"`, or
/// compressed-tensors `global_scale="divide"`) fail loudly instead of silently corrupting inference.
pub fn quant_lane_from_tensor(tensor: &Tensor) -> Result<QuantLane> {
    match ExecLayout::validate_canonical(tensor).map_err(|e| Error::Weights(e.to_string()))? {
        ExecLayout::Plain(Dtype::BF16) => Ok(QuantLane::Bf16),
        ExecLayout::Plain(Dtype::F16) => Ok(QuantLane::Fp16),
        // small f32 buffers (e.g. norms/bn) ride in unquantized lane
        ExecLayout::Plain(Dtype::F32) => Ok(QuantLane::Bf16),
        // integer index/counter buffers (e.g. relative_position_index, bn.num_batches_tracked) ride verbatim in unquantized lane
        ExecLayout::Plain(Dtype::I64 | Dtype::I32) => Ok(QuantLane::Bf16),
        ExecLayout::Plain(Dtype::F8_E4M3 | Dtype::F8_E5M2) => Ok(QuantLane::Fp8Tensorwise),
        ExecLayout::Plain(other) => Err(Error::Weights(format!(
            "tensor {:?}: unsupported plain dtype {other}",
            tensor.key
        ))),
        ExecLayout::Int8ConvRot => Ok(QuantLane::Int8ConvRot),
        ExecLayout::Fp8Tensorwise => Ok(QuantLane::Fp8Tensorwise),
        ExecLayout::Fp8Rowwise => Ok(QuantLane::Fp8Rowwise),
        ExecLayout::Nvfp4 => Ok(QuantLane::Nvfp4),
        ExecLayout::SvdqNvfp4 => Ok(QuantLane::SvdqNvfp4),
        ExecLayout::W4a8ConvRot => Ok(QuantLane::W4A8ConvRot),
        ExecLayout::Ggml(quant) => Err(Error::Weights(format!(
            "tensor {:?}: {} is a GGML LLM lane, not a Strassen DiT lane",
            tensor.key,
            quant.scheme_name()
        ))),
    }
}

/// One stored byte range belonging to a resolved tensor (plain data or one encoded part).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundPart {
    /// Empty `""` for plain `Body::Data`, or the encoded part's role (`"weight"`, `"scale"`, etc.).
    pub role: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    /// Offset in bytes inside the owning `varena` `Region` (256-byte aligned).
    pub region_offset: u64,
    pub length: u64,
    /// Source location inside the `cozytensors` chunk table.
    pub chunk: u64,
    pub chunk_offset: u64,
}

/// One validated tensor bound into a `varena` `Region`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundTensor {
    pub key: String,
    pub logical_dtype: String,
    pub logical_shape: Vec<u64>,
    pub lane: QuantLane,
    pub stored_bytes: u64,
    pub logical_bytes: u64,
    pub parts: Vec<BoundPart>,
}

/// Packed layout of one `varena` `Region` (either the pinned shared group or one DiT block).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockRegionLayout {
    pub name: String,
    pub kind: BlockGroupKind,
    /// Packed aligned total size in bytes to reserve/map in `varena`.
    pub aligned_bytes: u64,
    pub raw_stored_bytes: u64,
    pub logical_bytes: u64,
    pub dominant_lane: QuantLane,
    pub tensors: Vec<BoundTensor>,
}

/// Complete resolved weight plan for a flagship DiT checkpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedModelWeights {
    pub component: String,
    pub dominant_lane: QuantLane,
    pub total_tensors: usize,
    pub total_stored_bytes: u64,
    pub total_logical_bytes: u64,
    pub pinned: BlockRegionLayout,
    pub blocks: Vec<BlockRegionLayout>,
}

impl ResolvedModelWeights {
    /// Resolve a `cozytensors/2` [`Header`] component directly from its pack-time
    /// `component_groups` metadata and explicit per-tensor `group_id` assignments (`tfs-324`
    /// Phase 3), requiring ZERO `DitArchitecture` or dummy `OpGraph` recording.
    ///
    /// Loudly refuses legacy `cozytensors/1` headers with [`V2_REQUIRED_ERROR`].
    pub fn from_v2_header(header: &Header, component_name: &str) -> Result<Self> {
        if !header.is_v2() {
            return Err(Error::Weights(V2_REQUIRED_ERROR.to_owned()));
        }
        let comp = header.component(component_name).ok_or_else(|| {
            let available: Vec<&str> = header
                .components()
                .iter()
                .map(|c| c.name.as_str())
                .collect();
            Error::Weights(format!(
                "checkpoint missing component {component_name:?} (available components: {available:?})"
            ))
        })?;
        let groups = header.component_groups(component_name).ok_or_else(|| {
            Error::Weights(format!(
                "cozytensors/2 component {component_name:?} missing pack-time group metadata"
            ))
        })?;

        let mut pinned_tensors = Vec::new();
        let mut blocks_by_index: BTreeMap<u32, Vec<BoundTensor>> = BTreeMap::new();
        let mut stage_only_tensors = 0usize;
        let mut stage_only_stored_bytes = 0u64;
        let mut stage_only_logical_bytes = 0u64;
        let mut lane_counts: BTreeMap<QuantLane, usize> = BTreeMap::new();
        let mut pinned_lane_counts: BTreeMap<QuantLane, usize> = BTreeMap::new();

        for tensor in &comp.tensors {
            let gid = header
                .tensor_group_id(component_name, &tensor.key)
                .ok_or_else(|| {
                    Error::Weights(format!(
                        "{component_name}/{}: missing cozytensors/2 group_id",
                        tensor.key
                    ))
                })?;
            let meta = groups.get(&gid).ok_or_else(|| {
                Error::Weights(format!(
                    "{component_name}/{}: group_id {gid} missing in component groups",
                    tensor.key
                ))
            })?;
            let bound = bound_tensor_from_v2(component_name, tensor)?;
            match meta.kind {
                GroupKind::PinnedShared => {
                    if bound.logical_shape.len() == 2 {
                        *pinned_lane_counts.entry(bound.lane).or_insert(0) += 1;
                    }
                    pinned_tensors.push(bound);
                }
                GroupKind::StreamedBlock { index } => {
                    if bound.logical_shape.len() == 2 {
                        *lane_counts.entry(bound.lane).or_insert(0) += 1;
                    }
                    blocks_by_index.entry(index).or_default().push(bound);
                }
                GroupKind::StageOnly => {
                    stage_only_tensors += 1;
                    stage_only_stored_bytes =
                        stage_only_stored_bytes.saturating_add(bound.stored_bytes);
                    stage_only_logical_bytes =
                        stage_only_logical_bytes.saturating_add(bound.logical_bytes);
                }
            }
        }

        let pinned = pack_region("pinned_shared", BlockGroupKind::PinnedShared, pinned_tensors);
        let blocks: Vec<BlockRegionLayout> = blocks_by_index
            .into_iter()
            .map(|(index, tensors)| {
                pack_region(
                    &format!("block_{index}"),
                    BlockGroupKind::StreamedBlock,
                    tensors,
                )
            })
            .collect();

        let dominant_lane = lane_counts
            .into_iter()
            .max_by_key(|(_, count)| *count)
            .or_else(|| {
                pinned_lane_counts
                    .into_iter()
                    .max_by_key(|(_, count)| *count)
            })
            .map(|(lane, _)| lane)
            .unwrap_or(QuantLane::Bf16);

        let total_tensors = pinned.tensors.len()
            + blocks.iter().map(|b| b.tensors.len()).sum::<usize>()
            + stage_only_tensors;
        let total_stored_bytes = pinned.raw_stored_bytes
            + blocks.iter().map(|b| b.raw_stored_bytes).sum::<u64>()
            + stage_only_stored_bytes;
        let total_logical_bytes = pinned.logical_bytes
            + blocks.iter().map(|b| b.logical_bytes).sum::<u64>()
            + stage_only_logical_bytes;

        Ok(Self {
            component: component_name.to_owned(),
            dominant_lane,
            total_tensors,
            total_stored_bytes,
            total_logical_bytes,
            pinned,
            blocks,
        })
    }
}
/// Round `offset` up to the next multiple of `VARENA_PART_ALIGN` (256 bytes).
#[inline]
pub fn align_up_256(offset: u64) -> u64 {
    let mask = VARENA_PART_ALIGN - 1;
    (offset + mask) & !mask
}

fn bound_tensor_from_v2(component: &str, tensor: &Tensor) -> Result<BoundTensor> {
    let lane = quant_lane_from_tensor(tensor)?;
    let logical_bytes = tensor.dtype.byte_len(&tensor.shape).ok_or_else(|| {
        Error::Weights(format!(
            "{component}/{}: invalid logical size for {} {:?}",
            tensor.key, tensor.dtype, tensor.shape
        ))
    })?;

    let mut parts = Vec::new();
    let mut stored_bytes = 0u64;
    match &tensor.body {
        Body::Data(loc) => {
            stored_bytes = loc.length;
            parts.push(part_from_loc("", &tensor.dtype, &tensor.shape, *loc));
        }
        Body::Encoded {
            encoding,
            parts: stored_parts,
        } => {
            for req_role in lane.required_part_roles() {
                if !stored_parts.iter().any(|p| p.role == *req_role) {
                    return Err(Error::Weights(format!(
                        "{component}/{}: encoding {} missing required part role {req_role:?}",
                        tensor.key, encoding.scheme
                    )));
                }
            }
            for p in stored_parts {
                stored_bytes = stored_bytes.saturating_add(p.length);
                parts.push(part_from_loc(&p.role, &p.dtype, &p.shape, p.at()));
            }
        }
    }

    Ok(BoundTensor {
        key: tensor.key.clone(),
        logical_dtype: tensor.dtype.name().to_owned(),
        logical_shape: tensor.shape.clone(),
        lane,
        stored_bytes,
        logical_bytes,
        parts,
    })
}

fn part_from_loc(role: &str, dtype: &Dtype, shape: &[u64], loc: Location) -> BoundPart {
    BoundPart {
        role: role.to_owned(),
        dtype: dtype.name().to_owned(),
        shape: shape.to_vec(),
        region_offset: 0,
        length: loc.length,
        chunk: loc.chunk,
        chunk_offset: loc.offset,
    }
}

fn pack_region(
    name: &str,
    kind: BlockGroupKind,
    mut tensors: Vec<BoundTensor>,
) -> BlockRegionLayout {
    let mut cursor = 0u64;
    let mut raw_stored_bytes = 0u64;
    let mut logical_bytes = 0u64;
    let mut lane_counts: BTreeMap<QuantLane, usize> = BTreeMap::new();

    for t in &mut tensors {
        raw_stored_bytes = raw_stored_bytes.saturating_add(t.stored_bytes);
        logical_bytes = logical_bytes.saturating_add(t.logical_bytes);
        if t.logical_shape.len() == 2 {
            *lane_counts.entry(t.lane).or_insert(0) += 1;
        }
        for part in &mut t.parts {
            cursor = align_up_256(cursor);
            part.region_offset = cursor;
            cursor = cursor.saturating_add(part.length);
        }
    }

    let aligned_bytes = align_up_256(cursor);
    let dominant_lane = lane_counts
        .into_iter()
        .max_by_key(|(_, c)| *c)
        .map(|(l, _)| l)
        .unwrap_or(QuantLane::Bf16);

    BlockRegionLayout {
        name: name.to_owned(),
        kind,
        aligned_bytes,
        raw_stored_bytes,
        logical_bytes,
        dominant_lane,
        tensors,
    }
}

/// Asset filename placed by Cozy's composed adapter view (`cozy_runtime::adapter::compose`) on adapted
/// checkpoint components where base `<path>.weight`/`.bias` tensors were renamed to
/// `<path>.base_layer.weight`/`.bias`.
pub const COMPOSED_ADAPTER_GRAPH_ASSET: &str = "model_adapters.json";

/// Map a canonical base tensor key (`"<path>.weight"` / `"<path>.bias"`) to its composed PEFT
/// adapter-view physical key (`"<path>.base_layer.weight"` / `"<path>.base_layer.bias"`).
pub fn base_layer_alias_key(key: &str) -> Option<String> {
    if let Some(stem) = key.strip_suffix(".weight") {
        if !stem.ends_with(".base_layer") {
            return Some(format!("{stem}.base_layer.weight"));
        }
    } else if let Some(stem) = key.strip_suffix(".bias")
        && !stem.ends_with(".base_layer")
    {
        return Some(format!("{stem}.base_layer.bias"));
    }
    None
}

/// Strip the composed PEFT `.base_layer` infix (`"<path>.base_layer.weight"` -> `"<path>.weight"`,
/// `"<path>.base_layer.bias"` -> `"<path>.bias"`).
pub fn strip_base_layer_alias_key(key: &str) -> Option<String> {
    if let Some(stem) = key.strip_suffix(".base_layer.weight") {
        return Some(format!("{stem}.weight"));
    }
    if let Some(stem) = key.strip_suffix(".base_layer.bias") {
        return Some(format!("{stem}.bias"));
    }
    None
}

/// Always take an exact physical key, including when its encoding is unsupported.
/// Only an absent key can fall back to a composed view's base-layer alias.
fn resolve_with_alias<'a>(
    key: &str,
    lookup: impl Fn(&str) -> Option<&'a Tensor>,
    composed: impl FnOnce() -> bool,
) -> Option<&'a Tensor> {
    lookup(key).or_else(|| {
        if !composed() {
            return None;
        }
        lookup(&base_layer_alias_key(key)?)
    })
}

/// Use the header's existing component and tensor index for checkpoint-backed lookups.
pub(crate) fn resolve_header_tensor<'a>(
    header: &'a Header,
    component: &str,
    key: &str,
) -> Option<&'a Tensor> {
    resolve_with_alias(
        key,
        |k| header.tensor(component, k),
        || header.component(component).is_some_and(|c| c.assets.contains_key(COMPOSED_ADAPTER_GRAPH_ASSET)),
    )
}

/// Component-only lookup for callers without a header, with the same composed-view rules.
pub fn resolve_component_tensor<'a>(
    comp: &'a tensorfs::format::Component,
    key: &str,
) -> Option<&'a tensorfs::format::Tensor> {
    resolve_with_alias(
        key,
        |k| comp.tensors.iter().find(|t| t.key == k),
        || comp.assets.contains_key(COMPOSED_ADAPTER_GRAPH_ASSET),
    )
}

/// Return the canonical base tensor key for `key` inside `comp`, stripping the composed PEFT
/// `.base_layer` infix when `comp` is a Cozy composed adapter view (`model_adapters.json`).
#[inline]
pub fn canonical_component_tensor_key<'a>(
    comp: &tensorfs::format::Component,
    key: &'a str,
) -> std::borrow::Cow<'a, str> {
    if comp.assets.contains_key(COMPOSED_ADAPTER_GRAPH_ASSET)
        && let Some(canonical) = strip_base_layer_alias_key(key)
    {
        return std::borrow::Cow::Owned(canonical);
    }
    std::borrow::Cow::Borrowed(key)
}

/// Format a `tensorfs::store::Error` encountered while reading tensor weight bytes from a
/// checkpoint, attaching the component, tensor key, optional part role / region name, and
/// checkpoint digest while preserving the exact TensorFS object hash for log correlation.
pub fn describe_checkpoint_read_error(
    checkpoint: &tensorfs::store::Checkpoint,
    component: &str,
    region: Option<&str>,
    tensor_key: Option<&str>,
    part_role: Option<&str>,
    err: tensorfs::store::Error,
) -> Error {
    let ck_id = &checkpoint.id().sha256;
    let ck_short = &ck_id[..ck_id.len().min(12)];
    let role_suffix = part_role
        .filter(|r| !r.is_empty())
        .map(|r| format!(" (part {r:?})"))
        .unwrap_or_default();
    let region_suffix = region
        .filter(|r| !r.is_empty())
        .map(|r| format!(" in region {r:?}"))
        .unwrap_or_default();
    let target = match tensor_key {
        Some(key) => format!("component {component:?}, tensor {key:?}{role_suffix}{region_suffix}"),
        None => format!("component {component:?}{region_suffix}"),
    };
    match err {
        tensorfs::store::Error::Absent(sha) => Error::Weights(format!(
            "missing weight chunk for {target} in checkpoint {ck_short} \
             (TensorFS object {sha} is not downloaded locally — check that this model slot/component was fetched)"
        )),
        other => Error::Weights(format!(
            "failed to read weight data for {target} in checkpoint {ck_short}: {other}"
        )),
    }
}

/// Format a `tensorfs::store::Error` encountered while reading a companion asset (such as
/// `tokenizer.json`, `config.json`, or `preprocessor_config.json`) from a checkpoint.
pub fn describe_checkpoint_asset_error(
    checkpoint: &tensorfs::store::Checkpoint,
    component: &str,
    asset_name: &str,
    err: tensorfs::store::Error,
) -> Error {
    let ck_id = &checkpoint.id().sha256;
    let ck_short = &ck_id[..ck_id.len().min(12)];
    match err {
        tensorfs::store::Error::Absent(sha) => Error::Weights(format!(
            "missing companion asset {asset_name:?} in component {component:?} of checkpoint {ck_short} \
             (TensorFS object {sha} is not downloaded locally — check that this model slot/component was fetched)"
        )),
        other => Error::Weights(format!(
            "failed to read companion asset {asset_name:?} in component {component:?} of checkpoint {ck_short}: {other}"
        )),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use tensorfs::format::{
        Body, ClassRef, Component, ComponentV2, Config, Dtype, Encoding, GROUP_PINNED_SHARED,
        GroupKind, GroupMeta, Header, Location, Metadata, ObjectRef, Part, SLAB_ALIGN, Tensor,
        Value,
    };

    use super::*;

    fn align_chunk(offset: u64) -> u64 {
        let align = cozytensors::format::ALIGN;
        (offset + align - 1) & !(align - 1)
    }

    fn align_slab(offset: u64) -> u64 {
        (offset + SLAB_ALIGN - 1) & !(SLAB_ALIGN - 1)
    }

    fn make_v2_test_header_for_lane(blocks: usize, lane: QuantLane) -> Header {
        let mut chunks: Vec<ObjectRef> = Vec::new();
        let mut groups: BTreeMap<u32, GroupMeta> = BTreeMap::new();
        let mut tensors: Vec<Tensor> = Vec::new();
        let mut tensor_groups: Vec<u32> = Vec::new();

        let make_tensor_in_chunk =
            |chunk_idx: u64, cursor: &mut u64, key: String, shape: Vec<u64>, eff_lane: QuantLane| {
                match eff_lane {
                    QuantLane::Bf16 | QuantLane::Fp16 => {
                        *cursor = align_slab(*cursor);
                        let dtype = Dtype::BF16;
                        let len = dtype.byte_len(&shape).unwrap();
                        let loc = Location {
                            chunk: chunk_idx,
                            offset: *cursor,
                            length: len,
                        };
                        *cursor += len;
                        Tensor {
                            key,
                            dtype,
                            shape,
                            body: Body::Data(loc),
                        }
                    }
                    QuantLane::Int8ConvRot => {
                        let rows = shape[0];
                        *cursor = align_slab(*cursor);
                        let w_len = Dtype::I8.byte_len(&shape).unwrap();
                        let w_part = Part {
                            role: "weight".into(),
                            dtype: Dtype::I8,
                            shape: shape.clone(),
                            chunk: chunk_idx,
                            offset: *cursor,
                            length: w_len,
                        };
                        *cursor += w_len;
                        *cursor = align_slab(*cursor);
                        let s_shape = vec![rows];
                        let s_len = Dtype::F32.byte_len(&s_shape).unwrap();
                        let s_part = Part {
                            role: "scale".into(),
                            dtype: Dtype::F32,
                            shape: s_shape,
                            chunk: chunk_idx,
                            offset: *cursor,
                            length: s_len,
                        };
                        *cursor += s_len;
                        let mut params = Metadata::new();
                        params.insert("rotation".into(), Value::Str("kron_regular_h4".into()));
                        params.insert("rotation_size".into(), Value::Int(256));
                        Tensor {
                            key,
                            dtype: Dtype::BF16,
                            shape,
                            body: Body::Encoded {
                                encoding: Encoding {
                                    scheme: "int8.convrot".into(),
                                    params,
                                },
                                parts: vec![w_part, s_part],
                            },
                        }
                    }
                    QuantLane::Fp8Rowwise => {
                        let rows = shape[0];
                        *cursor = align_slab(*cursor);
                        let w_len = Dtype::F8_E4M3.byte_len(&shape).unwrap();
                        let w_part = Part {
                            role: "weight".into(),
                            dtype: Dtype::F8_E4M3,
                            shape: shape.clone(),
                            chunk: chunk_idx,
                            offset: *cursor,
                            length: w_len,
                        };
                        *cursor += w_len;
                        *cursor = align_slab(*cursor);
                        let s_shape = vec![rows];
                        let s_len = Dtype::F32.byte_len(&s_shape).unwrap();
                        let s_part = Part {
                            role: "scale".into(),
                            dtype: Dtype::F32,
                            shape: s_shape,
                            chunk: chunk_idx,
                            offset: *cursor,
                            length: s_len,
                        };
                        *cursor += s_len;
                        Tensor {
                            key,
                            dtype: Dtype::BF16,
                            shape,
                            body: Body::Encoded {
                                encoding: Encoding {
                                    scheme: "fp8.rowwise".into(),
                                    params: Metadata::new(),
                                },
                                parts: vec![w_part, s_part],
                            },
                        }
                    }
                    QuantLane::Nvfp4 => {
                        let rows = shape[0];
                        let cols = shape[1];
                        *cursor = align_slab(*cursor);
                        let w_len = Dtype::F4.byte_len(&shape).unwrap();
                        let w_part = Part {
                            role: "weight".into(),
                            dtype: Dtype::F4,
                            shape: shape.clone(),
                            chunk: chunk_idx,
                            offset: *cursor,
                            length: w_len,
                        };
                        *cursor += w_len;
                        *cursor = align_slab(*cursor);
                        let s_shape = vec![rows, cols / 16];
                        let s_len = Dtype::F8_E4M3.byte_len(&s_shape).unwrap();
                        let s_part = Part {
                            role: "scale".into(),
                            dtype: Dtype::F8_E4M3,
                            shape: s_shape,
                            chunk: chunk_idx,
                            offset: *cursor,
                            length: s_len,
                        };
                        *cursor += s_len;
                        *cursor = align_slab(*cursor);
                        let g_shape = vec![1];
                        let g_len = Dtype::F32.byte_len(&g_shape).unwrap();
                        let g_part = Part {
                            role: "scale_2".into(),
                            dtype: Dtype::F32,
                            shape: g_shape,
                            chunk: chunk_idx,
                            offset: *cursor,
                            length: g_len,
                        };
                        *cursor += g_len;
                        let mut params = Metadata::new();
                        params.insert("block_size".into(), Value::Int(16));
                        params.insert("global_scale".into(), Value::Str("multiply".into()));
                        params.insert("nibble_order".into(), Value::Str("low_first".into()));
                        params.insert("scale_layout".into(), Value::Str("row_major".into()));
                        Tensor {
                            key,
                            dtype: Dtype::BF16,
                            shape,
                            body: Body::Encoded {
                                encoding: Encoding {
                                    scheme: "nvfp4".into(),
                                    params,
                                },
                                parts: vec![w_part, s_part, g_part],
                            },
                        }
                    }
                    QuantLane::W4A8ConvRot => {
                        let rows = shape[0];
                        let cols = shape[1];
                        *cursor = align_slab(*cursor);
                        let w_shape = vec![rows, cols / 2];
                        let w_len = rows * (cols / 2);
                        let w_part = Part {
                            role: "weight".into(),
                            dtype: Dtype::I8,
                            shape: w_shape,
                            chunk: chunk_idx,
                            offset: *cursor,
                            length: w_len,
                        };
                        *cursor += w_len;
                        *cursor = align_slab(*cursor);
                        let gs_shape = vec![rows, cols / 16];
                        let gs_len = Dtype::F8_E4M3.byte_len(&gs_shape).unwrap();
                        let gs_part = Part {
                            role: "group_scale".into(),
                            dtype: Dtype::F8_E4M3,
                            shape: gs_shape,
                            chunk: chunk_idx,
                            offset: *cursor,
                            length: gs_len,
                        };
                        *cursor += gs_len;
                        *cursor = align_slab(*cursor);
                        let s_shape = vec![rows];
                        let s_len = Dtype::F32.byte_len(&s_shape).unwrap();
                        let s_part = Part {
                            role: "scale".into(),
                            dtype: Dtype::F32,
                            shape: s_shape,
                            chunk: chunk_idx,
                            offset: *cursor,
                            length: s_len,
                        };
                        *cursor += s_len;
                        let mut params = Metadata::new();
                        params.insert("group_size".into(), Value::Int(16));
                        params.insert("rotation".into(), Value::Str("kron_regular_h4".into()));
                        params.insert("rotation_size".into(), Value::Int(256));
                        Tensor {
                            key,
                            dtype: Dtype::BF16,
                            shape,
                            body: Body::Encoded {
                                encoding: Encoding {
                                    scheme: "w4a8.convrot".into(),
                                    params,
                                },
                                parts: vec![w_part, gs_part, s_part],
                            },
                        }
                    }
                    other => unreachable!("unexpected test lane {other:?}"),
                }
            };

        // Group 0: PinnedShared
        let mut cursor = 0u64;
        tensors.push(make_tensor_in_chunk(
            0,
            &mut cursor,
            "x_embedder.weight".into(),
            vec![256, 64],
            QuantLane::Bf16,
        ));
        tensor_groups.push(GROUP_PINNED_SHARED);
        let pinned_len = align_chunk(cursor);
        chunks.push(ObjectRef {
            sha256: format!("{:064x}", 1),
            length: pinned_len,
        });
        groups.insert(
            GROUP_PINNED_SHARED,
            GroupMeta {
                kind: GroupKind::PinnedShared,
                aligned_bytes: pinned_len,
            },
        );

        // Groups 1..=blocks: StreamedBlock
        for i in 0..blocks {
            let chunk_idx = (i + 1) as u32;
            let gid = (i + 1) as u32;
            let mut blk_cursor = 0u64;
            for (suffix, shape, quant) in [
                ("attn.to_q.weight", vec![256, 256], true),
                ("attn.to_out.weight", vec![256, 256], true),
                ("norm.weight", vec![256], false),
            ] {
                tensors.push(make_tensor_in_chunk(
                    u64::from(chunk_idx),
                    &mut blk_cursor,
                    format!("blocks.{i}.{suffix}"),
                    shape,
                    if quant { lane } else { QuantLane::Bf16 },
                ));
                tensor_groups.push(gid);
            }
            let blk_len = align_chunk(blk_cursor);
            chunks.push(ObjectRef {
                sha256: format!("{:064x}", i + 2),
                length: blk_len,
            });
            groups.insert(
                gid,
                GroupMeta {
                    kind: GroupKind::StreamedBlock { index: i as u32 },
                    aligned_bytes: blk_len,
                },
            );
        }

        let comp = Component {
            name: "transformer".into(),
            class: ClassRef::new("cozy", "0.30.0", "TestDitModel"),
            config: Config::new(),
            tensors,
            assets: BTreeMap::new(),
            config_file: None,
        };
        Header::new_v2(
            chunks,
            None,
            vec![ComponentV2 {
                component: comp,
                arch: "cozy.test_dit/1".into(),
                groups,
                tensor_groups,
            }],
            Metadata::new(),
        )
        .unwrap()
    }

    fn adapter_lookup_header(
        exact: Option<Dtype>,
        alias: Dtype,
        alias_first: bool,
        composed: bool,
    ) -> Header {
        let mut component = Component { name: "transformer".into(), ..Default::default() };
        if composed {
            component.assets.insert(
                COMPOSED_ADAPTER_GRAPH_ASSET.into(),
                ObjectRef { sha256: "c".repeat(64), length: 4 },
            );
        }
        let mut push = |key: &str, dtype: Dtype, shape: Vec<u64>| {
            let offset = (component.tensors.len() as u64) * 4096;
            let length = dtype.byte_len(&shape).unwrap();
            component.tensors.push(Tensor {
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
    fn adapter_lookup_prefers_the_exact_tensor_and_needs_a_composed_view_to_fall_back() {
        for alias_first in [true, false] {
            let header = adapter_lookup_header(Some(Dtype::BF16), Dtype::F16, alias_first, true);
            for key in ["proj.weight", "proj.bias"] {
                let stored =
                    resolve_component_tensor(header.component("transformer").unwrap(), key).unwrap();
                assert_eq!(stored.key, key);
                assert_eq!(resolve_header_tensor(&header, "transformer", key), Some(stored));
            }
        }
        for composed in [false, true] {
            let header = adapter_lookup_header(None, Dtype::F16, true, composed);
            for key in ["proj.weight", "proj.bias"] {
                let physical = resolve_header_tensor(&header, "transformer", key);
                assert_eq!(
                    physical.map(|t| t.key.clone()),
                    composed.then(|| base_layer_alias_key(key).unwrap())
                );
            }
        }
    }

    #[test]
    fn resolves_v2_header_across_bf16_int8_fp8_nvfp4_and_w4a8_with_256b_alignment() {
        for lane in [
            QuantLane::Bf16,
            QuantLane::Int8ConvRot,
            QuantLane::Fp8Rowwise,
            QuantLane::Nvfp4,
            QuantLane::W4A8ConvRot,
        ] {
            let header = make_v2_test_header_for_lane(8, lane);
            let resolved = ResolvedModelWeights::from_v2_header(&header, "transformer").unwrap();
            assert_eq!(resolved.total_tensors, 1 + 8 * 3);
            assert_eq!(resolved.blocks.len(), 8);
            assert_eq!(resolved.dominant_lane, lane);
            for region in std::iter::once(&resolved.pinned).chain(resolved.blocks.iter()) {
                assert_eq!(region.aligned_bytes % VARENA_PART_ALIGN, 0);
                for t in &region.tensors {
                    for p in &t.parts {
                        assert_eq!(p.region_offset % VARENA_PART_ALIGN, 0);
                    }
                }
            }
            if matches!(lane, QuantLane::Nvfp4 | QuantLane::W4A8ConvRot) {
                assert!(
                    resolved.total_stored_bytes * 3 < resolved.total_logical_bytes,
                    "expected {lane:?} stored bytes ({}) << logical bytes ({})",
                    resolved.total_stored_bytes,
                    resolved.total_logical_bytes
                );
            }
        }
    }

    #[test]
    fn refuses_legacy_v1_header_loudly() {
        let len = Dtype::BF16.byte_len(&[256, 64]).unwrap();
        let comp = Component {
            name: "transformer".into(),
            class: ClassRef::new("diffusers", "0.36.0", "LegacyDit"),
            config: Config::new(),
            tensors: vec![Tensor {
                key: "x_embedder.weight".into(),
                dtype: Dtype::BF16,
                shape: vec![256, 64],
                body: Body::Data(Location {
                    chunk: 0,
                    offset: 0,
                    length: len,
                }),
            }],
            assets: BTreeMap::new(),
            config_file: None,
        };
        let v1 = Header::new(
            vec![ObjectRef {
                sha256: "a".repeat(64),
                length: align_chunk(len),
            }],
            None,
            vec![comp],
            Metadata::new(),
        )
        .unwrap();
        let err = ResolvedModelWeights::from_v2_header(&v1, "transformer").unwrap_err();
        assert!(
            err.to_string().contains(V2_REQUIRED_ERROR),
            "expected v2-required refusal, got: {err}"
        );
    }

    #[test]
    fn w4a8_rejects_an_unsigned_weight_part_before_binding() {
        let header = make_v2_test_header_for_lane(1, QuantLane::W4A8ConvRot);
        let mut wire = header
            .tensor("transformer", "blocks.0.attn.to_q.weight")
            .unwrap()
            .clone();
        assert_eq!(
            quant_lane_from_tensor(&wire).unwrap(),
            QuantLane::W4A8ConvRot
        );
        let Body::Encoded { parts, .. } = &mut wire.body else {
            unreachable!()
        };
        parts
            .iter_mut()
            .find(|part| part.role == "weight")
            .unwrap()
            .dtype = Dtype::U8;
        assert!(quant_lane_from_tensor(&wire).is_err());
    }

    #[test]
    fn refuses_missing_nvfp4_scale2_part() {
        let header = make_v2_test_header_for_lane(1, QuantLane::Nvfp4);
        let mut wire = header
            .tensor("transformer", "blocks.0.attn.to_out.weight")
            .unwrap()
            .clone();
        if let Body::Encoded { parts, .. } = &mut wire.body {
            parts.retain(|p| p.role != "scale_2");
        }
        let err = bound_tensor_from_v2("transformer", &wire).unwrap_err();
        assert!(
            err.to_string().contains("scale_2"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn refuses_non_canonical_comfyui_and_divide_nvfp4_params() {
        for (param_key, bad_val, expect_substr) in [
            ("nibble_order", "high_first", "high_first"),
            ("scale_layout", "cublas_128x4", "cublas_128x4"),
            ("global_scale", "divide", "divide"),
        ] {
            let header = make_v2_test_header_for_lane(1, QuantLane::Nvfp4);
            let mut wire = header
                .tensor("transformer", "blocks.0.attn.to_q.weight")
                .unwrap()
                .clone();
            if let Body::Encoded { encoding, .. } = &mut wire.body {
                encoding
                    .params
                    .insert(param_key.into(), Value::Str(bad_val.into()));
            }
            let err = bound_tensor_from_v2("transformer", &wire).unwrap_err();
            assert!(
                err.to_string().contains(expect_substr),
                "expected {expect_substr} refusal for {param_key}={bad_val}, got: {err}"
            );
        }
    }

    #[test]
    fn refuses_missing_w4a8_group_scale_part() {
        let header = make_v2_test_header_for_lane(1, QuantLane::W4A8ConvRot);
        let mut wire = header
            .tensor("transformer", "blocks.0.attn.to_out.weight")
            .unwrap()
            .clone();
        if let Body::Encoded { parts, .. } = &mut wire.body {
            parts.retain(|p| p.role != "group_scale");
        }
        let err = bound_tensor_from_v2("transformer", &wire).unwrap_err();
        assert!(
            err.to_string().contains("group_scale"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn quant_lane_accepts_plain_i64_and_i32_buffers() {
        let scalar_i64 = Tensor {
            key: "bn.num_batches_tracked".into(),
            dtype: Dtype::I64,
            shape: vec![],
            body: Body::Data(Location {
                chunk: 0,
                offset: 0,
                length: 8,
            }),
        };
        assert_eq!(quant_lane_from_tensor(&scalar_i64).unwrap(), QuantLane::Bf16);

        let index_i64 = Tensor {
            key: "bb.layers.0.blocks.0.attn.relative_position_index".into(),
            dtype: Dtype::I64,
            shape: vec![49, 49],
            body: Body::Data(Location {
                chunk: 0,
                offset: 4096,
                length: 49 * 49 * 8,
            }),
        };
        assert_eq!(quant_lane_from_tensor(&index_i64).unwrap(), QuantLane::Bf16);

        let index_i32 = Tensor {
            key: "pos_idx".into(),
            dtype: Dtype::I32,
            shape: vec![16],
            body: Body::Data(Location {
                chunk: 0,
                offset: 32768,
                length: 16 * 4,
            }),
        };
        assert_eq!(quant_lane_from_tensor(&index_i32).unwrap(), QuantLane::Bf16);

        let unsupported_f64 = Tensor {
            key: "unsupported_extra".into(),
            dtype: Dtype::F64,
            shape: vec![1],
            body: Body::Data(Location {
                chunk: 0,
                offset: 36864,
                length: 8,
            }),
        };
        let err = quant_lane_from_tensor(&unsupported_f64).unwrap_err();
        assert!(
            err.to_string().contains("unsupported plain dtype F64"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn missing_tensorfs_chunk_surfaces_component_tensor_region_and_object_hash() {
        let dir = tempfile::tempdir().unwrap();
        let store = tensorfs::store::Store::shared(dir.path()).unwrap();

        let present_chunk = vec![0u8; 4096];
        let present_obj = store.put_bytes(&present_chunk).unwrap();
        // Absent chunk digest — never written into the local store.
        let missing_sha = "3764057e9d42925dcc58097f7e564fadc5fbb1c7123ad92d097a4e310092b93a";
        let missing_obj = ObjectRef {
            sha256: missing_sha.to_owned(),
            length: 8192,
        };

        let comp = Component {
            name: "transformer".into(),
            class: ClassRef::new("test", "1", "MissingChunkTest"),
            config: Config::default(),
            tensors: vec![
                Tensor {
                    key: "layers.0.norm.weight".into(),
                    dtype: Dtype::BF16,
                    shape: vec![16],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 0,
                        length: 32,
                    }),
                },
                Tensor {
                    key: "layers.0.attention.to_q.weight".into(),
                    dtype: Dtype::BF16,
                    shape: vec![16],
                    body: Body::Data(Location {
                        chunk: 1,
                        offset: 0,
                        length: 32,
                    }),
                },
            ],
            assets: BTreeMap::new(),
            ..Default::default()
        };
        let header = Header::new(
            vec![present_obj, missing_obj],
            None,
            vec![comp],
            Metadata::new(),
        )
        .unwrap();
        let header_ref = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let ck = store.checkpoint_by_digest(&header_ref.sha256).unwrap();

        let key = "layers.0.attention.to_q.weight";
        let err = describe_checkpoint_read_error(
            &ck,
            "transformer",
            Some("block_0"),
            Some(key),
            None,
            ck.read("transformer", key).unwrap_err(),
        )
        .to_string();
        for part in ["transformer", key, "block_0", missing_sha, "not downloaded locally", &header_ref.sha256[..12]] {
            assert!(err.contains(part), "{part:?} is missing from: {err}");
        }
    }

    #[test]
    fn dit_resolver_refuses_ggml_lanes() {
        use cozytensors::{Encoding, GgmlQuant, Part, Tensor};

        for &quant in GgmlQuant::ALL {
            let cols = 512u64;
            let blocks = cols / quant.block_size();
            let len = 4 * blocks * quant.struct_bytes();
            let tensor = Tensor {
                key: format!("blocks.0.attn.to_q.weight.{}", quant.scheme_name()),
                dtype: Dtype::BF16,
                shape: vec![4, cols],
                body: Body::Encoded {
                    encoding: Encoding::ggml(quant),
                    parts: vec![Part {
                        role: "blocks".into(),
                        dtype: Dtype::U8,
                        shape: vec![4, blocks, quant.struct_bytes()],
                        chunk: 0,
                        offset: 0,
                        length: len,
                    }],
                },
            };
            let err = quant_lane_from_tensor(&tensor).unwrap_err();
            assert!(
                err.to_string().contains("not a Strassen DiT lane"),
                "diffusion DiT path must keep GGML out until owner rules, got: {err}"
            );
        }
    }
}

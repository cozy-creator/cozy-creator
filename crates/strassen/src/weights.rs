//! Resolves a `cozytensors` checkpoint against a [`DitArchitecture`].
//!
//! Supports Cozy's production weight lanes (`bf16`, `fp16`, `fp8.rowwise`, `fp8.tensorwise`,
//! `int8.convrot`, `nvfp4`, `svdq.nvfp4`, `w4a8.convrot`) and validates every logical shape,
//! dtype, and encoded part role. The packed sizes feed the memory planner; `strassen::exec` reads
//! the bytes itself.

use std::collections::BTreeMap;

use cozytensors::ExecLayout;
use cozytensors::format::{Body, Dtype, Header, Location, Tensor};
use serde::{Deserialize, Serialize};

use crate::models::{BlockGroupKind, DitArchitecture, ExpectedTensor};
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

/// Round `offset` up to the next multiple of `VARENA_PART_ALIGN` (256 bytes).
#[inline]
pub fn align_up_256(offset: u64) -> u64 {
    let mask = VARENA_PART_ALIGN - 1;
    (offset + mask) & !mask
}

/// Resolves and validates a `tensorfs::format::Header` against a [`DitArchitecture`].
pub struct CheckpointResolver;

impl CheckpointResolver {
    /// Validate every required tensor key, logical shape, dtype, and encoded part role in
    /// `header`, then pack pinned shared weights and per-block weights into 256-byte-aligned
    /// `varena` `Region` layouts.
    pub fn resolve(
        header: &Header,
        arch: &dyn DitArchitecture,
    ) -> Result<ResolvedModelWeights> {
        let component_name = arch.component_name();
        header.component(component_name).ok_or_else(|| {
            let available: Vec<&str> = header.components().iter().map(|c| c.name.as_str()).collect();
            Error::Weights(format!(
                "checkpoint missing component {component_name:?} required by {} (available components: {available:?})",
                arch.variant_name()
            ))
        })?;

        let expected = arch.expected_tensors();
        let expected_by_key: BTreeMap<&str, &ExpectedTensor> =
            expected.iter().map(|e| (e.key.as_str(), e)).collect();

        // Validate every expected tensor exists and matches shape + lane constraints.
        let mut validated: BTreeMap<String, BoundTensor> = BTreeMap::new();
        for exp in &expected {
            let Some(tensor) = resolve_header_tensor(header, component_name, &exp.key) else {
                if exp.optional {
                    continue;
                }
                return Err(Error::Weights(format!(
                    "{component_name}: missing required tensor {:?}",
                    exp.key
                )));
            };
            let bound = validate_tensor(component_name, tensor, exp)?;
            validated.insert(exp.key.clone(), bound);
        }

        // Pack into `BlockRegionLayout`s according to the architecture's block groups.
        let mut pinned_tensors = Vec::new();
        let mut blocks = Vec::new();
        let mut stage_only_tensors = 0usize;
        let mut stage_only_stored_bytes = 0u64;
        let mut stage_only_logical_bytes = 0u64;
        let mut lane_counts: BTreeMap<QuantLane, usize> = BTreeMap::new();

        for group in arch.block_groups() {
            let mut group_tensors = Vec::new();
            for key in &group.tensor_keys {
                if let Some(t) = validated.get(key) {
                    group_tensors.push(t.clone());
                } else if expected_by_key
                    .get(key.as_str())
                    .is_some_and(|e| e.optional)
                {
                    continue;
                } else {
                    return Err(Error::Weights(format!(
                        "internal architecture mismatch: group {:?} references unresolved key {:?}",
                        group.name, key
                    )));
                }
            }
            let layout = pack_region(&group.name, group.kind, group_tensors);
            if group.kind == BlockGroupKind::StreamedBlock {
                for t in &layout.tensors {
                    if t.logical_shape.len() == 2 {
                        *lane_counts.entry(t.lane).or_insert(0) += 1;
                    }
                }
                blocks.push(layout);
            } else if group.stage_only {
                stage_only_tensors += layout.tensors.len();
                stage_only_stored_bytes += layout.raw_stored_bytes;
                stage_only_logical_bytes += layout.logical_bytes;
            } else {
                pinned_tensors.extend(layout.tensors);
            }
        }

        let pinned = pack_region("pinned_shared", BlockGroupKind::PinnedShared, pinned_tensors);
        let dominant_lane = lane_counts
            .into_iter()
            .max_by_key(|(_, count)| *count)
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

        Ok(ResolvedModelWeights {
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

fn validate_tensor(
    component: &str,
    tensor: &Tensor,
    expected: &ExpectedTensor,
) -> Result<BoundTensor> {
    if tensor.shape != expected.shape {
        return Err(Error::Weights(format!(
            "{component}/{}: shape mismatch: found {:?}, expected {:?}",
            tensor.key, tensor.shape, expected.shape
        )));
    }
    let lane = quant_lane_from_tensor(tensor)?;
    if !expected.quantizable && lane != QuantLane::Bf16 && lane != QuantLane::Fp16 {
        return Err(Error::Weights(format!(
            "{component}/{}: non-quantizable tensor must stay unquantized (found {lane:?})",
            tensor.key
        )));
    }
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
        Body::Encoded { encoding, parts: stored_parts } => {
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
        key: expected.key.clone(),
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

#[cfg(unix)]
pub(crate) fn read_exact_at_file_ref(file: &std::fs::File, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(buf, offset)
}

#[cfg(any(windows, test))]
fn read_exact_at_loop(
    mut offset: u64,
    mut buf: &mut [u8],
    mut read_at: impl FnMut(&mut [u8], u64) -> std::io::Result<usize>,
) -> std::io::Result<()> {
    while !buf.is_empty() {
        match read_at(buf, offset) {
            Ok(0) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "failed to fill whole buffer",
                ));
            }
            Ok(n) => {
                buf = &mut buf[n..];
                offset = offset.checked_add(n as u64).ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        "file read offset overflow",
                    )
                })?;
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(windows)]
pub(crate) fn read_exact_at_file_ref(file: &std::fs::File, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    read_exact_at_loop(offset, buf, |chunk, off| file.seek_read(chunk, off))
}

/// Asset filename placed by Cozy's composed adapter view (`engine::adapter::compose`) on adapted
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
        Body, ClassRef, Component, Config, Dtype, Encoding, Header, Location, Metadata, ObjectRef,
        Part, Tensor, Value,
    };

    use super::*;

    use crate::models::{BlockGroupSpec, ExpectedTensor};

    #[test]
    fn windows_seek_read_exact_loop_handles_short_reads_interrupts_and_eof() {
        let backing: Vec<u8> = (0u8..32).collect();
        let mut out = [0u8; 10];
        let mut calls = 0usize;
        read_exact_at_loop(5, &mut out, |chunk, off| {
            calls += 1;
            if calls == 2 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::Interrupted,
                    "retry",
                ));
            }
            let start = off as usize;
            let take = chunk.len().min(3).min(backing.len().saturating_sub(start));
            chunk[..take].copy_from_slice(&backing[start..start + take]);
            Ok(take)
        })
        .expect("short-read + Interrupted sequence must complete");
        assert_eq!(&out, &backing[5..15]);

        let mut short_out = [0u8; 10];
        let err = read_exact_at_loop(28, &mut short_out, |chunk, off| {
            let start = off as usize;
            let take = chunk.len().min(backing.len().saturating_sub(start));
            chunk[..take].copy_from_slice(&backing[start..start + take]);
            Ok(take)
        })
        .expect_err("truncated read must return UnexpectedEof");
        assert_eq!(err.kind(), std::io::ErrorKind::UnexpectedEof);
    }

    struct TestDitArch {
        blocks: usize,
    }

    impl DitArchitecture for TestDitArch {
        fn family(&self) -> &'static str {
            "flux2"
        }

        fn variant_name(&self) -> String {
            "test-dit".into()
        }

        fn component_name(&self) -> &'static str {
            "transformer"
        }

        fn expected_tensors(&self) -> Vec<ExpectedTensor> {
            let mut out = vec![ExpectedTensor {
                key: "x_embedder.weight".into(),
                shape: vec![256, 64],
                quantizable: false,
                optional: false,
            }];
            for i in 0..self.blocks {
                out.push(ExpectedTensor {
                    key: format!("blocks.{i}.attn.to_q.weight"),
                    shape: vec![256, 256],
                    quantizable: true,
                    optional: false,
                });
                out.push(ExpectedTensor {
                    key: format!("blocks.{i}.attn.to_out.weight"),
                    shape: vec![256, 256],
                    quantizable: true,
                    optional: false,
                });
                out.push(ExpectedTensor {
                    key: format!("blocks.{i}.norm.weight"),
                    shape: vec![256],
                    quantizable: false,
                    optional: false,
                });
            }
            out
        }

        fn block_groups(&self) -> Vec<BlockGroupSpec> {
            let mut groups = vec![BlockGroupSpec {
                name: "pinned_shared".into(),
                kind: BlockGroupKind::PinnedShared,
                tensor_keys: vec!["x_embedder.weight".into()],
                stage_only: false,
            }];
            for i in 0..self.blocks {
                groups.push(BlockGroupSpec {
                    name: format!("block_{i}"),
                    kind: BlockGroupKind::StreamedBlock,
                    tensor_keys: vec![
                        format!("blocks.{i}.attn.to_q.weight"),
                        format!("blocks.{i}.attn.to_out.weight"),
                        format!("blocks.{i}.norm.weight"),
                    ],
                    stage_only: false,
                });
            }
            groups
        }
    }

    fn align_chunk(offset: u64) -> u64 {
        let align = cozytensors::format::ALIGN;
        (offset + align - 1) & !(align - 1)
    }

    fn make_test_header_for_lane(model: &TestDitArch, lane: QuantLane) -> Header {
        let mut cursor = 0u64;
        let mut tensors = Vec::new();
        for exp in model.expected_tensors() {
            let eff_lane = if exp.quantizable { lane } else { QuantLane::Bf16 };
            let tensor = match eff_lane {
                QuantLane::Bf16 | QuantLane::Fp16 => {
                    cursor = align_chunk(cursor);
                    let dtype = Dtype::BF16;
                    let len = dtype.byte_len(&exp.shape).unwrap();
                    let loc = Location {
                        chunk: 0,
                        offset: cursor,
                        length: len,
                    };
                    cursor += len;
                    Tensor {
                        key: exp.key,
                        dtype,
                        shape: exp.shape,
                        body: Body::Data(loc),
                    }
                }
                QuantLane::Int8ConvRot => {
                    let rows = exp.shape[0];
                    cursor = align_chunk(cursor);
                    let w_len = Dtype::I8.byte_len(&exp.shape).unwrap();
                    let w_part = Part {
                        role: "weight".into(),
                        dtype: Dtype::I8,
                        shape: exp.shape.clone(),
                        chunk: 0,
                        offset: cursor,
                        length: w_len,
                    };
                    cursor += w_len;
                    cursor = align_chunk(cursor);
                    let s_shape = vec![rows];
                    let s_len = Dtype::F32.byte_len(&s_shape).unwrap();
                    let s_part = Part {
                        role: "scale".into(),
                        dtype: Dtype::F32,
                        shape: s_shape,
                        chunk: 0,
                        offset: cursor,
                        length: s_len,
                    };
                    cursor += s_len;
                    let mut params = Metadata::new();
                    params.insert("rotation".into(), Value::Str("kron_regular_h4".into()));
                    params.insert("rotation_size".into(), Value::Int(256));
                    Tensor {
                        key: exp.key,
                        dtype: Dtype::BF16,
                        shape: exp.shape,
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
                    let rows = exp.shape[0];
                    cursor = align_chunk(cursor);
                    let w_len = Dtype::F8_E4M3.byte_len(&exp.shape).unwrap();
                    let w_part = Part {
                        role: "weight".into(),
                        dtype: Dtype::F8_E4M3,
                        shape: exp.shape.clone(),
                        chunk: 0,
                        offset: cursor,
                        length: w_len,
                    };
                    cursor += w_len;
                    cursor = align_chunk(cursor);
                    let s_shape = vec![rows];
                    let s_len = Dtype::F32.byte_len(&s_shape).unwrap();
                    let s_part = Part {
                        role: "scale".into(),
                        dtype: Dtype::F32,
                        shape: s_shape,
                        chunk: 0,
                        offset: cursor,
                        length: s_len,
                    };
                    cursor += s_len;
                    Tensor {
                        key: exp.key,
                        dtype: Dtype::BF16,
                        shape: exp.shape,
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
                    let rows = exp.shape[0];
                    let cols = exp.shape[1];
                    cursor = align_chunk(cursor);
                    let w_len = Dtype::F4.byte_len(&exp.shape).unwrap();
                    let w_part = Part {
                        role: "weight".into(),
                        dtype: Dtype::F4,
                        shape: exp.shape.clone(),
                        chunk: 0,
                        offset: cursor,
                        length: w_len,
                    };
                    cursor += w_len;
                    cursor = align_chunk(cursor);
                    let s_shape = vec![rows, cols / 16];
                    let s_len = Dtype::F8_E4M3.byte_len(&s_shape).unwrap();
                    let s_part = Part {
                        role: "scale".into(),
                        dtype: Dtype::F8_E4M3,
                        shape: s_shape,
                        chunk: 0,
                        offset: cursor,
                        length: s_len,
                    };
                    cursor += s_len;
                    cursor = align_chunk(cursor);
                    let g_shape = vec![1];
                    let g_len = Dtype::F32.byte_len(&g_shape).unwrap();
                    let g_part = Part {
                        role: "scale_2".into(),
                        dtype: Dtype::F32,
                        shape: g_shape,
                        chunk: 0,
                        offset: cursor,
                        length: g_len,
                    };
                    cursor += g_len;
                    let mut params = Metadata::new();
                    params.insert("block_size".into(), Value::Int(16));
                    params.insert("global_scale".into(), Value::Str("multiply".into()));
                    params.insert("nibble_order".into(), Value::Str("low_first".into()));
                    params.insert("scale_layout".into(), Value::Str("row_major".into()));
                    Tensor {
                        key: exp.key,
                        dtype: Dtype::BF16,
                        shape: exp.shape,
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
                    let rows = exp.shape[0];
                    let cols = exp.shape[1];
                    cursor = align_chunk(cursor);
                    let w_shape = vec![rows, cols / 2];
                    let w_len = rows * (cols / 2);
                    let w_part = Part {
                        role: "weight".into(),
                        // Match the packed part emitted by the W4A8 encoder.
                        dtype: Dtype::I8,
                        shape: w_shape,
                        chunk: 0,
                        offset: cursor,
                        length: w_len,
                    };
                    cursor += w_len;
                    cursor = align_chunk(cursor);
                    let gs_shape = vec![rows, cols / 16];
                    let gs_len = Dtype::F8_E4M3.byte_len(&gs_shape).unwrap();
                    let gs_part = Part {
                        role: "group_scale".into(),
                        dtype: Dtype::F8_E4M3,
                        shape: gs_shape,
                        chunk: 0,
                        offset: cursor,
                        length: gs_len,
                    };
                    cursor += gs_len;
                    cursor = align_chunk(cursor);
                    let s_shape = vec![rows];
                    let s_len = Dtype::F32.byte_len(&s_shape).unwrap();
                    let s_part = Part {
                        role: "scale".into(),
                        dtype: Dtype::F32,
                        shape: s_shape,
                        chunk: 0,
                        offset: cursor,
                        length: s_len,
                    };
                    cursor += s_len;
                    let mut params = Metadata::new();
                    params.insert("group_size".into(), Value::Int(16));
                    params.insert("rotation".into(), Value::Str("kron_regular_h4".into()));
                    params.insert("rotation_size".into(), Value::Int(256));
                    Tensor {
                        key: exp.key,
                        dtype: Dtype::BF16,
                        shape: exp.shape,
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
            };
            tensors.push(tensor);
        }
        cursor = align_chunk(cursor);
        let chunk = ObjectRef {
            sha256: "a".repeat(64),
            length: cursor,
        };
        let comp = Component {
            name: "transformer".into(),
            class: ClassRef::new("diffusers", "0.36.0", "TestDitModel"),
            config: Config::new(),
            tensors,
            assets: BTreeMap::new(),
            config_file: None,
        };
        Header::new(vec![chunk], None, vec![comp], Metadata::new()).unwrap()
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
    fn resolves_dit_across_bf16_int8_fp8_and_nvfp4_with_256b_alignment() {
        let model = TestDitArch { blocks: 8 };
        for lane in [
            QuantLane::Bf16,
            QuantLane::Int8ConvRot,
            QuantLane::Fp8Rowwise,
            QuantLane::Nvfp4,
            QuantLane::W4A8ConvRot,
        ] {
            let header = make_test_header_for_lane(&model, lane);
            let resolved = CheckpointResolver::resolve(&header, &model).unwrap();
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
    fn w4a8_rejects_an_unsigned_weight_part_before_binding() {
        let model = TestDitArch { blocks: 1 };
        let header = make_test_header_for_lane(&model, QuantLane::W4A8ConvRot);
        let mut wire = header.tensor("transformer", "blocks.0.attn.to_q.weight").unwrap().clone();
        assert_eq!(quant_lane_from_tensor(&wire).unwrap(), QuantLane::W4A8ConvRot);
        let Body::Encoded { parts, .. } = &mut wire.body else { unreachable!() };
        parts.iter_mut().find(|part| part.role == "weight").unwrap().dtype = Dtype::U8;
        assert!(quant_lane_from_tensor(&wire).is_err());
    }

    #[test]
    fn refuses_missing_nvfp4_scale2_part() {
        let model = TestDitArch { blocks: 4 };
        let header = make_test_header_for_lane(&model, QuantLane::Nvfp4);
        let mut comp = header.component("transformer").unwrap().clone();
        let target = comp
            .tensors
            .iter_mut()
            .find(|t| t.key == "blocks.0.attn.to_out.weight")
            .unwrap();
        if let Body::Encoded { parts, .. } = &mut target.body {
            parts.retain(|p| p.role != "scale_2");
        }
        let bad = Header::new(header.chunks.clone(), None, vec![comp], Metadata::new()).unwrap();
        let err = CheckpointResolver::resolve(&bad, &model).unwrap_err();
        assert!(err.to_string().contains("scale_2"), "unexpected error: {err}");
    }

    #[test]
    fn refuses_non_canonical_comfyui_and_divide_nvfp4_params() {
        let model = TestDitArch { blocks: 4 };
        for (param_key, bad_val, expect_substr) in [
            ("nibble_order", "high_first", "high_first"),
            ("scale_layout", "cublas_128x4", "cublas_128x4"),
            ("global_scale", "divide", "divide"),
        ] {
            let header = make_test_header_for_lane(&model, QuantLane::Nvfp4);
            let mut comp = header.component("transformer").unwrap().clone();
            let target = comp
                .tensors
                .iter_mut()
                .find(|t| t.key == "blocks.0.attn.to_q.weight")
                .unwrap();
            if let Body::Encoded { encoding, .. } = &mut target.body {
                encoding
                    .params
                    .insert(param_key.into(), Value::Str(bad_val.into()));
            }
            let bad =
                Header::new(header.chunks.clone(), None, vec![comp], Metadata::new()).unwrap();
            let err = CheckpointResolver::resolve(&bad, &model).unwrap_err();
            assert!(
                err.to_string().contains(expect_substr),
                "expected {expect_substr} refusal for {param_key}={bad_val}, got: {err}"
            );
        }
    }

    #[test]
    fn refuses_missing_w4a8_group_scale_part() {
        let model = TestDitArch { blocks: 4 };
        let header = make_test_header_for_lane(&model, QuantLane::W4A8ConvRot);
        let mut comp = header.component("transformer").unwrap().clone();
        let target = comp
            .tensors
            .iter_mut()
            .find(|t| t.key == "blocks.0.attn.to_out.weight")
            .unwrap();
        if let Body::Encoded { parts, .. } = &mut target.body {
            parts.retain(|p| p.role != "group_scale");
        }
        let bad = Header::new(header.chunks.clone(), None, vec![comp], Metadata::new()).unwrap();
        let err = CheckpointResolver::resolve(&bad, &model).unwrap_err();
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

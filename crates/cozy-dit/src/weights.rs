//! Direct in-process `tensorfs` `cozytensors` weight resolver and `varena` `Region` binder.
//!
//! Supports Cozy's production weight lanes (`bf16`, `fp16`, `fp8.rowwise`, `fp8.tensorwise`,
//! `int8.convrot`, `nvfp4`, `svdq.nvfp4`, `w4a8.convrot`), validates every logical shape,
//! dtype, and encoded part role against a [`DitArchitecture`], and packs each block's tensors
//! into 256-byte-aligned `varena` `Region` layouts for zero-copy streaming into stable VAs.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use tensorfs::format::{Body, Dtype, Header, Location, Tensor};

use crate::models::{BlockGroupKind, DitArchitecture, ExpectedTensor};
use crate::{Error, Result};

/// Alignment of tensor parts inside a packed `varena` `Region` (matches
/// `varena_client::Gpu::region_parts` and CUDA TMA/vectorized load alignment).
pub const VARENA_PART_ALIGN: u64 = 256;

/// Supported precision & quantization lanes in `cozytensors/1` headers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantLane {
    Bf16,
    Fp16,
    Fp8Rowwise,
    Fp8Tensorwise,
    Int8ConvRot,
    Nvfp4,
    SvdqNvfp4,
    W4A8ConvRot,
}

impl QuantLane {
    /// Detect lane from a `tensorfs::format::Tensor`.
    pub fn from_tensor(tensor: &Tensor) -> Result<Self> {
        match &tensor.body {
            Body::Data(_) => match tensor.dtype {
                Dtype::BF16 => Ok(Self::Bf16),
                Dtype::F16 => Ok(Self::Fp16),
                Dtype::F32 => Ok(Self::Bf16), // small f32 buffers (e.g. norms/bn) ride in unquantized lane
                Dtype::F8_E4M3 | Dtype::F8_E5M2 => Ok(Self::Fp8Tensorwise),
                ref other => Err(Error::Weights(format!(
                    "tensor {:?}: unsupported plain dtype {other}",
                    tensor.key
                ))),
            },
            Body::Encoded { encoding, .. } => match encoding.scheme.as_str() {
                "int8.convrot" => Ok(Self::Int8ConvRot),
                "fp8.rowwise" => Ok(Self::Fp8Rowwise),
                "fp8.tensorwise" => Ok(Self::Fp8Tensorwise),
                "nvfp4" => Ok(Self::Nvfp4),
                "svdq.nvfp4" => Ok(Self::SvdqNvfp4),
                "w4a8.convrot" => Ok(Self::W4A8ConvRot),
                other => Err(Error::Weights(format!(
                    "tensor {:?}: unsupported quantization scheme {other:?}",
                    tensor.key
                ))),
            },
        }
    }

    /// Canonical `cozytensors` encoding scheme string (`None` for plain BF16/FP16).
    pub fn scheme_name(self) -> Option<&'static str> {
        match self {
            Self::Bf16 | Self::Fp16 => None,
            Self::Fp8Rowwise => Some("fp8.rowwise"),
            Self::Fp8Tensorwise => Some("fp8.tensorwise"),
            Self::Int8ConvRot => Some("int8.convrot"),
            Self::Nvfp4 => Some("nvfp4"),
            Self::SvdqNvfp4 => Some("svdq.nvfp4"),
            Self::W4A8ConvRot => Some("w4a8.convrot"),
        }
    }

    /// Required stored part roles for an encoded tensor of this lane.
    pub fn required_part_roles(self) -> &'static [&'static str] {
        match self {
            Self::Bf16 | Self::Fp16 => &[],
            Self::Fp8Rowwise | Self::Fp8Tensorwise | Self::Int8ConvRot => &["weight", "scale"],
            Self::Nvfp4 => &["weight", "scale", "scale_2"],
            Self::SvdqNvfp4 => &["weight", "scale", "scale_2", "down", "up"],
            Self::W4A8ConvRot => &["weight", "scale", "group_scale"],
        }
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
        let component = header.component(component_name).ok_or_else(|| {
            Error::Weights(format!(
                "checkpoint missing component {component_name:?} required by {}",
                arch.variant_name()
            ))
        })?;

        let by_key: BTreeMap<&str, &Tensor> = component
            .tensors
            .iter()
            .map(|t| (t.key.as_str(), t))
            .collect();

        let expected = arch.expected_tensors();
        let expected_by_key: BTreeMap<&str, &ExpectedTensor> =
            expected.iter().map(|e| (e.key.as_str(), e)).collect();

        // Validate every expected tensor exists and matches shape + lane constraints.
        let mut validated: BTreeMap<String, BoundTensor> = BTreeMap::new();
        for exp in &expected {
            let Some(tensor) = by_key.get(exp.key.as_str()).copied() else {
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

        let total_tensors = pinned.tensors.len() + blocks.iter().map(|b| b.tensors.len()).sum::<usize>();
        let total_stored_bytes =
            pinned.raw_stored_bytes + blocks.iter().map(|b| b.raw_stored_bytes).sum::<u64>();
        let total_logical_bytes =
            pinned.logical_bytes + blocks.iter().map(|b| b.logical_bytes).sum::<u64>();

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
    let lane = QuantLane::from_tensor(tensor)?;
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

#[cfg(feature = "cuda")]
pub mod varena_bind {
    //! Live `varena::Region` binding metadata for `--features cuda` execution.

    use super::BlockRegionLayout;

    /// Stable virtual-address reservation descriptor for one `varena` block region.
    #[derive(Debug, Clone)]
    pub struct BoundBlockRegion {
        pub layout: BlockRegionLayout,
        pub stable_va: u64,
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
    use crate::models::flux2::{Flux2Config, Flux2Model, flux2_tensor_lane};

    fn align_chunk(offset: u64) -> u64 {
        let align = tensorfs::format::layout::ALIGN;
        (offset + align - 1) & !(align - 1)
    }

    fn make_flux2_header_for_lane(lane: QuantLane) -> Header {
        let model = Flux2Model::new(Flux2Config::dev());
        let mut cursor = 0u64;
        let mut tensors = Vec::new();
        for exp in model.expected_tensors() {
            let eff_lane = flux2_tensor_lane(lane, &exp.key);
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
            class: ClassRef::new("diffusers", "0.36.0", "Flux2Transformer2DModel"),
            config: Config::new(),
            tensors,
            assets: BTreeMap::new(),
            config_file: None,
        };
        Header::new(vec![chunk], None, vec![comp], Metadata::new()).unwrap()
    }

    #[test]
    fn resolves_flux2_across_bf16_int8_fp8_and_nvfp4_with_256b_alignment() {
        let model = Flux2Model::dev();
        for lane in [
            QuantLane::Bf16,
            QuantLane::Int8ConvRot,
            QuantLane::Fp8Rowwise,
            QuantLane::Nvfp4,
        ] {
            let header = make_flux2_header_for_lane(lane);
            let resolved = CheckpointResolver::resolve(&header, &model).unwrap();
            assert_eq!(resolved.total_tensors, 331);
            assert_eq!(resolved.blocks.len(), 56);
            assert_eq!(resolved.dominant_lane, lane);
            // Every part inside every region must be 256-byte aligned.
            for region in std::iter::once(&resolved.pinned).chain(resolved.blocks.iter()) {
                assert_eq!(region.aligned_bytes % VARENA_PART_ALIGN, 0);
                for t in &region.tensors {
                    for p in &t.parts {
                        assert_eq!(p.region_offset % VARENA_PART_ALIGN, 0);
                    }
                }
            }
            // Verify NVFP4 compression vs BF16 logical size (~3.4x smaller on FLUX.2 [dev]).
            if lane == QuantLane::Nvfp4 {
                assert!(
                    resolved.total_stored_bytes * 3 < resolved.total_logical_bytes,
                    "expected NVFP4 stored bytes ({}) << logical bytes ({})",
                    resolved.total_stored_bytes,
                    resolved.total_logical_bytes
                );
            }
        }
    }

    #[test]
    fn refuses_missing_nvfp4_scale2_part() {
        let model = Flux2Model::dev();
        let header = make_flux2_header_for_lane(QuantLane::Nvfp4);
        let mut comp = header.component("transformer").unwrap().clone();
        // Corrupt one nvfp4 tensor by stripping its required `scale_2` part.
        let target = comp
            .tensors
            .iter_mut()
            .find(|t| t.key == "single_transformer_blocks.0.attn.to_out.weight")
            .unwrap();
        if let Body::Encoded { parts, .. } = &mut target.body {
            parts.retain(|p| p.role != "scale_2");
        }
        let bad = Header::new(header.chunks.clone(), None, vec![comp], Metadata::new()).unwrap();
        let err = CheckpointResolver::resolve(&bad, &model).unwrap_err();
        assert!(err.to_string().contains("scale_2"), "unexpected error: {err}");
    }
}

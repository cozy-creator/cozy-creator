//! Closed exhaustive execution layout contract (`tfs-315`).
//!
//! Runtime weight loaders (`strassen`, models) MUST validate every tensor through
//! [`ExecLayout::validate_canonical`] before binding raw stored bytes onto a GPU kernel.
//! Non-canonical wire encodings — such as ComfyUI NVFP4 (`nibble_order="high_first"`,
//! `scale_layout="cublas_128x4"`) or compressed-tensors reciprocal NVFP4
//! (`global_scale="divide"`) — are loudly refused instead of silently corrupting inference.

use crate::format::{Body, Dtype, Encoding, Error, Metadata, Part, Result, Tensor, Value};

/// Valid ConvRot power-of-four block sizes (`H_B`, `cozytensors/1` spec §6).
const CONVROT_ROTATION_SIZES: &[u64] = &[4, 16, 64, 256, 1024, 4096, 16384, 65536];

/// Closed exhaustive set of canonical GPU execution weight layouts accepted directly by the
/// native Cozy runtime without offline transcoding.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ExecLayout {
    /// Unencoded row-major little-endian tensor in a known element [`Dtype`].
    Plain(Dtype),
    /// Canonical `int8.convrot` (`rotation="kron_regular_h4"`, power-of-four `rotation_size`).
    Int8ConvRot,
    /// Canonical parameter-free `fp8.rowwise`.
    Fp8Rowwise,
    /// Canonical Cozy `nvfp4`: `block_size=16`, `nibble_order="low_first"`,
    /// `scale_layout="row_major"`, `global_scale="multiply"`.
    Nvfp4,
    /// Canonical Cozy `svdq.nvfp4`: canonical NVFP4 params + `pre_quant_scale` + low-rank branch.
    SvdqNvfp4,
    /// Canonical Cozy `w4a8.convrot`: `group_size=16`, `rotation="kron_regular_h4"`,
    /// power-of-four `rotation_size`.
    W4a8ConvRot,
}

impl ExecLayout {
    /// Validate that `tensor` conforms strictly to one of the closed canonical execution layouts.
    ///
    /// Loudly refuses:
    /// - Unknown plain dtypes (`Dtype::Other`)
    /// - Non-canonical NVFP4 / SVDQ-NVFP4 params (`nibble_order="high_first"`,
    ///   `scale_layout="cublas_128x4"`, `global_scale="divide"`, wrong/missing `block_size`, or
    ///   missing/extra params)
    /// - Non-canonical ConvRot rotation or group sizes
    /// - Missing required encoded parts or mismatched part dtypes
    /// - Unsupported or third-party schemes (`comfy.*`, `bnb.*`, `mxfp8`, `ggml.*`, etc.)
    pub fn validate_canonical(tensor: &Tensor) -> Result<Self> {
        match &tensor.body {
            Body::Data(_) => {
                if let Dtype::Other(name) = &tensor.dtype {
                    return Err(Error::Decode(format!(
                        "tensor {:?}: unknown plain dtype {name:?} is not a canonical execution layout",
                        tensor.key
                    )));
                }
                Ok(Self::Plain(tensor.dtype.clone()))
            }
            Body::Encoded { encoding, parts } => {
                let layout = Self::validate_encoding(&tensor.key, encoding)?;
                layout.validate_parts(&tensor.key, encoding, parts)?;
                Ok(layout)
            }
        }
    }

    /// Validate `encoding` scheme name and canonical parameters without inspecting stored parts.
    pub fn validate_encoding(tensor_key: &str, encoding: &Encoding) -> Result<Self> {
        match encoding.scheme.as_str() {
            "int8.convrot" => {
                validate_convrot_params(tensor_key, "int8.convrot", &encoding.params, false)?;
                Ok(Self::Int8ConvRot)
            }
            "fp8.rowwise" => {
                if !encoding.params.is_empty() {
                    return Err(Error::Decode(format!(
                        "tensor {tensor_key:?}: canonical fp8.rowwise forbids params, found {:?}",
                        encoding.params
                    )));
                }
                Ok(Self::Fp8Rowwise)
            }
            "nvfp4" => {
                validate_canonical_nvfp4_params(tensor_key, "nvfp4", &encoding.params)?;
                Ok(Self::Nvfp4)
            }
            "svdq.nvfp4" => {
                validate_canonical_nvfp4_params(tensor_key, "svdq.nvfp4", &encoding.params)?;
                Ok(Self::SvdqNvfp4)
            }
            "w4a8.convrot" => {
                validate_convrot_params(tensor_key, "w4a8.convrot", &encoding.params, true)?;
                Ok(Self::W4a8ConvRot)
            }
            other => Err(Error::Decode(format!(
                "tensor {tensor_key:?}: unsupported or non-canonical execution scheme {other:?}"
            ))),
        }
    }

    /// The canonical `cozytensors/1` encoding scheme name (`None` for [`ExecLayout::Plain`]).
    pub const fn scheme_name(&self) -> Option<&'static str> {
        match self {
            Self::Plain(_) => None,
            Self::Int8ConvRot => Some("int8.convrot"),
            Self::Fp8Rowwise => Some("fp8.rowwise"),
            Self::Nvfp4 => Some("nvfp4"),
            Self::SvdqNvfp4 => Some("svdq.nvfp4"),
            Self::W4a8ConvRot => Some("w4a8.convrot"),
        }
    }

    /// Required stored part roles for this layout (`&[]` for [`ExecLayout::Plain`]).
    pub const fn required_part_roles(&self) -> &'static [&'static str] {
        match self {
            Self::Plain(_) => &[],
            Self::Int8ConvRot | Self::Fp8Rowwise => &["weight", "scale"],
            Self::Nvfp4 => &["weight", "scale", "scale_2"],
            Self::SvdqNvfp4 => &[
                "weight",
                "scale",
                "scale_2",
                "pre_quant_scale",
                "lowrank_down",
                "lowrank_up",
            ],
            Self::W4a8ConvRot => &["weight", "group_scale", "scale"],
        }
    }

    fn validate_parts(&self, tensor_key: &str, encoding: &Encoding, parts: &[Part]) -> Result<()> {
        for &role in self.required_part_roles() {
            let Some(part) = parts.iter().find(|p| p.role == role) else {
                return Err(Error::Decode(format!(
                    "tensor {tensor_key:?}: encoding {} missing required part role {role:?}",
                    encoding.scheme
                )));
            };
            validate_part_dtype(tensor_key, encoding.scheme.as_str(), part)?;
        }
        Ok(())
    }
}

fn validate_part_dtype(tensor_key: &str, scheme: &str, part: &Part) -> Result<()> {
    let ok = match (scheme, part.role.as_str()) {
        ("int8.convrot", "weight") => part.dtype == Dtype::I8,
        ("int8.convrot", "scale") => matches!(part.dtype, Dtype::F32 | Dtype::BF16 | Dtype::F16),
        ("fp8.rowwise", "weight") => matches!(part.dtype, Dtype::F8_E4M3 | Dtype::F8_E5M2),
        ("fp8.rowwise", "scale") => matches!(part.dtype, Dtype::F32 | Dtype::BF16 | Dtype::F16),
        ("nvfp4" | "svdq.nvfp4", "weight") => part.dtype == Dtype::F4,
        ("nvfp4" | "svdq.nvfp4", "scale") => part.dtype == Dtype::F8_E4M3,
        ("nvfp4" | "svdq.nvfp4", "scale_2") => part.dtype == Dtype::F32,
        ("svdq.nvfp4", "pre_quant_scale" | "lowrank_down" | "lowrank_up") => {
            matches!(part.dtype, Dtype::BF16 | Dtype::F16 | Dtype::F32)
        }
        ("w4a8.convrot", "weight") => matches!(part.dtype, Dtype::I8 | Dtype::U8),
        ("w4a8.convrot", "group_scale") => part.dtype == Dtype::F8_E4M3,
        ("w4a8.convrot", "scale") => part.dtype == Dtype::F32,
        _ => true,
    };
    if !ok {
        return Err(Error::Decode(format!(
            "tensor {tensor_key:?}: {scheme} part {:?} has non-canonical dtype {}",
            part.role, part.dtype
        )));
    }
    Ok(())
}

/// Strictly enforce Cozy's canonical NVFP4 wire contract:
/// - `block_size == 16`
/// - `nibble_order == "low_first"` (loudly refuse `"high_first"`, e.g. ComfyUI)
/// - `scale_layout == "row_major"` (loudly refuse `"cublas_128x4"`, e.g. ComfyUI)
/// - `global_scale == "multiply"` (loudly refuse `"divide"`, e.g. compressed-tensors)
/// - No unknown/extra parameter keys
fn validate_canonical_nvfp4_params(
    tensor_key: &str,
    scheme: &str,
    params: &Metadata,
) -> Result<()> {
    for key in params.keys() {
        if !matches!(
            key.as_str(),
            "block_size" | "global_scale" | "nibble_order" | "scale_layout"
        ) {
            return Err(Error::Decode(format!(
                "tensor {tensor_key:?}: {scheme} has unsupported param {key:?}"
            )));
        }
    }

    match params.get("block_size").and_then(Value::as_u64) {
        Some(16) => {}
        Some(other) => {
            return Err(Error::Decode(format!(
                "tensor {tensor_key:?}: {scheme} non-canonical block_size={other} (canonical requires 16)"
            )));
        }
        None => {
            return Err(Error::Decode(format!(
                "tensor {tensor_key:?}: {scheme} missing required param \"block_size\" (canonical requires 16)"
            )));
        }
    }

    match params.get("nibble_order").and_then(Value::as_str) {
        Some("low_first") => {}
        Some("high_first") => {
            return Err(Error::Decode(format!(
                "tensor {tensor_key:?}: {scheme} refuses non-canonical nibble_order=\"high_first\" \
                 (ComfyUI packing); canonical runtime requires nibble_order=\"low_first\""
            )));
        }
        Some(other) => {
            return Err(Error::Decode(format!(
                "tensor {tensor_key:?}: {scheme} refuses non-canonical nibble_order={other:?} \
                 (canonical requires \"low_first\")"
            )));
        }
        None => {
            return Err(Error::Decode(format!(
                "tensor {tensor_key:?}: {scheme} missing required param \"nibble_order\" \
                 (canonical requires \"low_first\")"
            )));
        }
    }

    match params.get("scale_layout").and_then(Value::as_str) {
        Some("row_major") => {}
        Some("cublas_128x4") => {
            return Err(Error::Decode(format!(
                "tensor {tensor_key:?}: {scheme} refuses non-canonical scale_layout=\"cublas_128x4\" \
                 (ComfyUI cuBLAS tiled scales); canonical runtime requires scale_layout=\"row_major\""
            )));
        }
        Some(other) => {
            return Err(Error::Decode(format!(
                "tensor {tensor_key:?}: {scheme} refuses non-canonical scale_layout={other:?} \
                 (canonical requires \"row_major\")"
            )));
        }
        None => {
            return Err(Error::Decode(format!(
                "tensor {tensor_key:?}: {scheme} missing required param \"scale_layout\" \
                 (canonical requires \"row_major\")"
            )));
        }
    }

    match params.get("global_scale").and_then(Value::as_str) {
        Some("multiply") => {}
        Some("divide") => {
            return Err(Error::Decode(format!(
                "tensor {tensor_key:?}: {scheme} refuses non-canonical global_scale=\"divide\" \
                 (reciprocal compressed-tensors scale); canonical runtime requires global_scale=\"multiply\""
            )));
        }
        Some(other) => {
            return Err(Error::Decode(format!(
                "tensor {tensor_key:?}: {scheme} refuses non-canonical global_scale={other:?} \
                 (canonical requires \"multiply\")"
            )));
        }
        None => {
            return Err(Error::Decode(format!(
                "tensor {tensor_key:?}: {scheme} missing required param \"global_scale\" \
                 (canonical requires \"multiply\")"
            )));
        }
    }

    Ok(())
}

fn validate_convrot_params(
    tensor_key: &str,
    scheme: &str,
    params: &Metadata,
    require_group_16: bool,
) -> Result<()> {
    for key in params.keys() {
        let allowed = if require_group_16 {
            matches!(key.as_str(), "group_size" | "rotation" | "rotation_size")
        } else {
            matches!(key.as_str(), "rotation" | "rotation_size")
        };
        if !allowed {
            return Err(Error::Decode(format!(
                "tensor {tensor_key:?}: {scheme} has unsupported param {key:?}"
            )));
        }
    }

    if require_group_16 {
        match params.get("group_size").and_then(Value::as_u64) {
            Some(16) => {}
            Some(other) => {
                return Err(Error::Decode(format!(
                    "tensor {tensor_key:?}: {scheme} non-canonical group_size={other} (canonical requires 16)"
                )));
            }
            None => {
                return Err(Error::Decode(format!(
                    "tensor {tensor_key:?}: {scheme} missing required param \"group_size\" (canonical requires 16)"
                )));
            }
        }
    }

    match params.get("rotation").and_then(Value::as_str) {
        Some("kron_regular_h4") => {}
        Some(other) => {
            return Err(Error::Decode(format!(
                "tensor {tensor_key:?}: {scheme} non-canonical rotation={other:?} (canonical requires \"kron_regular_h4\")"
            )));
        }
        None => {
            return Err(Error::Decode(format!(
                "tensor {tensor_key:?}: {scheme} missing required param \"rotation\""
            )));
        }
    }

    match params.get("rotation_size").and_then(Value::as_u64) {
        Some(size) if CONVROT_ROTATION_SIZES.contains(&size) => {}
        Some(other) => {
            return Err(Error::Decode(format!(
                "tensor {tensor_key:?}: {scheme} non-canonical rotation_size={other} (must be power of 4 in {CONVROT_ROTATION_SIZES:?})"
            )));
        }
        None => {
            return Err(Error::Decode(format!(
                "tensor {tensor_key:?}: {scheme} missing required param \"rotation_size\""
            )));
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{GlobalScale, Location, NibbleOrder, ScaleLayout};

    fn nvfp4_parts() -> Vec<Part> {
        vec![
            Part {
                role: "weight".into(),
                dtype: Dtype::F4,
                shape: vec![64, 64],
                chunk: 0,
                offset: 0,
                length: 2048,
            },
            Part {
                role: "scale".into(),
                dtype: Dtype::F8_E4M3,
                shape: vec![64, 4],
                chunk: 0,
                offset: 4096,
                length: 256,
            },
            Part {
                role: "scale_2".into(),
                dtype: Dtype::F32,
                shape: vec![1],
                chunk: 0,
                offset: 8192,
                length: 4,
            },
        ]
    }

    fn svdq_parts() -> Vec<Part> {
        let mut parts = nvfp4_parts();
        parts.push(Part {
            role: "pre_quant_scale".into(),
            dtype: Dtype::BF16,
            shape: vec![64],
            chunk: 0,
            offset: 12288,
            length: 128,
        });
        parts.push(Part {
            role: "lowrank_down".into(),
            dtype: Dtype::BF16,
            shape: vec![16, 64],
            chunk: 0,
            offset: 16384,
            length: 2048,
        });
        parts.push(Part {
            role: "lowrank_up".into(),
            dtype: Dtype::BF16,
            shape: vec![64, 16],
            chunk: 0,
            offset: 20480,
            length: 2048,
        });
        parts
    }

    fn make_encoded(scheme: &str, params: Metadata, parts: Vec<Part>) -> Tensor {
        Tensor {
            key: "blocks.0.attn.to_q.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![64, 64],
            body: Body::Encoded {
                encoding: Encoding {
                    scheme: scheme.into(),
                    params,
                },
                parts,
            },
        }
    }

    #[test]
    fn accepts_canonical_plain_and_quantized_layouts() {
        let plain = Tensor {
            key: "norm.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![64],
            body: Body::Data(Location {
                chunk: 0,
                offset: 0,
                length: 128,
            }),
        };
        assert_eq!(
            ExecLayout::validate_canonical(&plain).unwrap(),
            ExecLayout::Plain(Dtype::BF16)
        );

        let nvfp4 = Tensor {
            key: "blocks.0.attn.to_q.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![64, 64],
            body: Body::Encoded {
                encoding: Encoding::nvfp4(
                    GlobalScale::Multiply,
                    NibbleOrder::LowFirst,
                    ScaleLayout::RowMajor,
                ),
                parts: nvfp4_parts(),
            },
        };
        assert_eq!(
            ExecLayout::validate_canonical(&nvfp4).unwrap(),
            ExecLayout::Nvfp4
        );

        let mut svdq_enc = Encoding::nvfp4(
            GlobalScale::Multiply,
            NibbleOrder::LowFirst,
            ScaleLayout::RowMajor,
        );
        svdq_enc.scheme = "svdq.nvfp4".into();
        let svdq = Tensor {
            key: "blocks.0.attn.to_q.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![64, 64],
            body: Body::Encoded {
                encoding: svdq_enc,
                parts: svdq_parts(),
            },
        };
        assert_eq!(
            ExecLayout::validate_canonical(&svdq).unwrap(),
            ExecLayout::SvdqNvfp4
        );

        let int8 = Tensor {
            key: "blocks.0.ff.up.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![64, 256],
            body: Body::Encoded {
                encoding: Encoding::int8_convrot(256),
                parts: vec![
                    Part {
                        role: "weight".into(),
                        dtype: Dtype::I8,
                        shape: vec![64, 256],
                        chunk: 0,
                        offset: 0,
                        length: 16384,
                    },
                    Part {
                        role: "scale".into(),
                        dtype: Dtype::F32,
                        shape: vec![64],
                        chunk: 0,
                        offset: 16384,
                        length: 256,
                    },
                ],
            },
        };
        assert_eq!(
            ExecLayout::validate_canonical(&int8).unwrap(),
            ExecLayout::Int8ConvRot
        );

        let fp8 = Tensor {
            key: "blocks.0.ff.down.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![64, 64],
            body: Body::Encoded {
                encoding: Encoding::fp8_rowwise(),
                parts: vec![
                    Part {
                        role: "weight".into(),
                        dtype: Dtype::F8_E4M3,
                        shape: vec![64, 64],
                        chunk: 0,
                        offset: 0,
                        length: 4096,
                    },
                    Part {
                        role: "scale".into(),
                        dtype: Dtype::F32,
                        shape: vec![64],
                        chunk: 0,
                        offset: 4096,
                        length: 256,
                    },
                ],
            },
        };
        assert_eq!(
            ExecLayout::validate_canonical(&fp8).unwrap(),
            ExecLayout::Fp8Rowwise
        );

        let w4a8 = Tensor {
            key: "blocks.0.ff.gate.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![64, 256],
            body: Body::Encoded {
                encoding: Encoding::w4a8_convrot(256),
                parts: vec![
                    Part {
                        role: "weight".into(),
                        dtype: Dtype::I8,
                        shape: vec![64, 128],
                        chunk: 0,
                        offset: 0,
                        length: 8192,
                    },
                    Part {
                        role: "group_scale".into(),
                        dtype: Dtype::F8_E4M3,
                        shape: vec![64, 16],
                        chunk: 0,
                        offset: 8192,
                        length: 1024,
                    },
                    Part {
                        role: "scale".into(),
                        dtype: Dtype::F32,
                        shape: vec![64],
                        chunk: 0,
                        offset: 12288,
                        length: 256,
                    },
                ],
            },
        };
        assert_eq!(
            ExecLayout::validate_canonical(&w4a8).unwrap(),
            ExecLayout::W4a8ConvRot
        );
    }

    #[test]
    fn loudly_refuses_comfyui_high_first_nvfp4() {
        let comfy = Tensor {
            key: "blocks.0.attn.to_q.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![64, 64],
            body: Body::Encoded {
                encoding: Encoding::nvfp4(
                    GlobalScale::Multiply,
                    NibbleOrder::HighFirst,
                    ScaleLayout::RowMajor,
                ),
                parts: nvfp4_parts(),
            },
        };
        let err = ExecLayout::validate_canonical(&comfy).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("high_first"), "expected high_first refusal, got: {msg}");
    }

    #[test]
    fn loudly_refuses_comfyui_cublas_128x4_nvfp4() {
        let comfy = Tensor {
            key: "blocks.0.attn.to_q.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![64, 64],
            body: Body::Encoded {
                encoding: Encoding::nvfp4(
                    GlobalScale::Multiply,
                    NibbleOrder::LowFirst,
                    ScaleLayout::Cublas128x4,
                ),
                parts: nvfp4_parts(),
            },
        };
        let err = ExecLayout::validate_canonical(&comfy).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("cublas_128x4"),
            "expected cublas_128x4 refusal, got: {msg}"
        );
    }

    #[test]
    fn loudly_refuses_compressed_tensors_divide_global_scale_nvfp4() {
        let ct = Tensor {
            key: "blocks.0.attn.to_q.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![64, 64],
            body: Body::Encoded {
                encoding: Encoding::nvfp4(
                    GlobalScale::Divide,
                    NibbleOrder::LowFirst,
                    ScaleLayout::RowMajor,
                ),
                parts: nvfp4_parts(),
            },
        };
        let err = ExecLayout::validate_canonical(&ct).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("divide"),
            "expected global_scale=\"divide\" refusal, got: {msg}"
        );
    }

    #[test]
    fn loudly_refuses_svdq_non_canonical_and_unknown_schemes() {
        let mut bad_svdq_enc = Encoding::nvfp4(
            GlobalScale::Multiply,
            NibbleOrder::HighFirst,
            ScaleLayout::Cublas128x4,
        );
        bad_svdq_enc.scheme = "svdq.nvfp4".into();
        let bad_svdq = make_encoded("svdq.nvfp4", bad_svdq_enc.params, svdq_parts());
        assert!(ExecLayout::validate_canonical(&bad_svdq).is_err());

        let unknown = make_encoded("comfy.asym_w4a8_int8", Metadata::new(), nvfp4_parts());
        let err = ExecLayout::validate_canonical(&unknown).unwrap_err();
        assert!(err.to_string().contains("comfy.asym_w4a8_int8"));

        let missing_scale_layout = {
            let mut p = Metadata::new();
            p.insert("block_size".into(), Value::Int(16));
            p.insert("global_scale".into(), Value::Str("multiply".into()));
            p.insert("nibble_order".into(), Value::Str("low_first".into()));
            make_encoded("nvfp4", p, nvfp4_parts())
        };
        let err = ExecLayout::validate_canonical(&missing_scale_layout).unwrap_err();
        assert!(err.to_string().contains("scale_layout"));
    }
}

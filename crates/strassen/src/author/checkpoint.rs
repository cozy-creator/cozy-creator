//! Checkpoint tensors in the form [`crate::exec`] runs them: a dense tensor as stored, and a
//! quantized lane with a native GEMM as its packed parts ([`WeightEncoding::quant_layout`]).
//! Nothing here decodes: a quantized weight is never served as its decoded values.

#![forbid(unsafe_code)]

use tensorfs::ExecLayout;
use tensorfs::format::{Body, Dtype, Location, Tensor, Value};
use tensorfs::store::Checkpoint;

use crate::author::net::{AuthorError, AuthorResult};
use crate::exec::executor::ExecError;
use crate::exec::graph::WeightEncoding;

/// The block `quantize_int8_hadamard` rotates the activation in before `gemm_int8_mma`.
const INT8_ROTATION: u64 = 256;

/// The encoding `t` runs in, or `None` for a tensor no op reads as a weight (integer buffers).
/// An encoded lane without a native kernel (`w4a8.convrot`, `svdq.nvfp4`, `fp8.tensorwise`, GGML,
/// E5M2 fp8, a ConvRot rotation other than 256, an nvfp4 `pre_quant_scale`) is refused, not
/// decoded.
pub fn checkpoint_weight_encoding(t: &Tensor) -> AuthorResult<Option<WeightEncoding>> {
    let refuse = |detail: String| AuthorError::InvalidOp {
        op: format!("weight '{}'", t.key),
        detail,
    };
    let (encoding, parts) = match &t.body {
        Body::Data(_) => {
            return Ok(match t.dtype {
                Dtype::BF16 => Some(WeightEncoding::Bf16),
                Dtype::F16 => Some(WeightEncoding::F16),
                Dtype::F32 => Some(WeightEncoding::F32),
                _ => None,
            });
        }
        Body::Encoded { encoding, parts } => (encoding, parts),
    };
    let (weight, roles): (_, &[&str]) = match ExecLayout::validate_canonical(t)
        .map_err(|e| refuse(e.to_string()))?
    {
        ExecLayout::Int8ConvRot => {
            let size = encoding.params.get("rotation_size").and_then(Value::as_u64);
            if size != Some(INT8_ROTATION) {
                return Err(refuse(format!(
                    "int8.convrot rotation_size {size:?}; the int8 GEMM rotates in blocks of {INT8_ROTATION}"
                )));
            }
            (WeightEncoding::Int8, &["weight", "scale"][..])
        }
        ExecLayout::Fp8Rowwise => {
            if t.part("weight").is_none_or(|p| p.dtype != Dtype::F8_E4M3) {
                return Err(refuse("the fp8 GEMM reads F8_E4M3 weights".to_owned()));
            }
            (WeightEncoding::Fp8, &["weight", "scale"][..])
        }
        // `input_scale` is a calibration hint; the GEMM quantizes the activation itself.
        ExecLayout::Nvfp4 => (
            WeightEncoding::NvFp4,
            &["weight", "scale", "scale_2", "input_scale"][..],
        ),
        other => {
            let scheme = other.scheme_name().unwrap_or("this encoding");
            return Err(refuse(format!("{scheme} has no native kernel")));
        }
    };
    if let Some(p) = parts.iter().find(|p| !roles.contains(&p.role.as_str())) {
        return Err(refuse(format!(
            "{weight} part '{}' is not read by its GEMM",
            p.role
        )));
    }
    Ok(Some(weight))
}

/// `component/key` in the layout [`checkpoint_weight_encoding`] names: a dense tensor's stored
/// bytes, or a quantized tensor's parts packed per [`WeightEncoding::quant_layout`], an int8 or
/// fp8 row scale stored as BF16 or F16 widened to the F32 the GEMM reads.
pub fn read_checkpoint_weight(
    ck: &Checkpoint,
    component: &str,
    key: &str,
) -> Result<Vec<u8>, ExecError> {
    let fail = |detail: String| ExecError::Backend {
        context: format!("checkpoint weight {component}/{key}"),
        detail,
    };
    let t = ck.tensor(component, key).map_err(|e| fail(e.to_string()))?;
    let encoding = checkpoint_weight_encoding(t)
        .map_err(|e| fail(e.to_string()))?
        .ok_or_else(|| fail(format!("{} is not a weight dtype", t.dtype)))?;
    let read = |at: &Location| -> Result<Vec<u8>, ExecError> {
        let mut buf = vec![0u8; at.length as usize];
        ck.bytes_into(at, &mut buf)
            .map_err(|e| fail(e.to_string()))?;
        Ok(buf)
    };
    let parts = match &t.body {
        Body::Data(at) => return read(at),
        Body::Encoded { parts, .. } => parts,
    };
    let shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
    let layout = encoding
        .quant_layout(&shape)
        .ok_or_else(|| fail(format!("{encoding} needs an [n, k] matrix, got {shape:?}")))?;
    let mut out = vec![0u8; layout.bytes as usize];
    for slot in layout.parts() {
        let part = parts
            .iter()
            .find(|p| p.role == slot.role)
            .ok_or_else(|| fail(format!("no '{}' part", slot.role)))?;
        let mut bytes = read(&part.at())?;
        if slot.role == "scale" && encoding != WeightEncoding::NvFp4 {
            bytes = widen_to_f32(&bytes, &part.dtype)
                .ok_or_else(|| fail(format!("{} row scales", part.dtype)))?;
        }
        if bytes.len() as u64 != slot.bytes {
            return Err(fail(format!(
                "part '{}' holds {} B; {encoding} {shape:?} needs {} B",
                slot.role,
                bytes.len(),
                slot.bytes
            )));
        }
        out[slot.offset as usize..][..bytes.len()].copy_from_slice(&bytes);
    }
    Ok(out)
}

fn widen_to_f32(bytes: &[u8], dtype: &Dtype) -> Option<Vec<u8>> {
    let widen = |to_f32: fn(u16) -> f32| -> Vec<u8> {
        bytes
            .chunks_exact(2)
            .flat_map(|c| to_f32(u16::from_le_bytes([c[0], c[1]])).to_le_bytes())
            .collect()
    };
    match dtype {
        Dtype::F32 => Some(bytes.to_vec()),
        Dtype::BF16 => Some(widen(crate::toolkit::diffusion::bf16_bits_to_f32)),
        Dtype::F16 => Some(widen(crate::v1::adapter::f16_bits_to_f32)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use tensorfs::format::{
        ClassRef, Component, Encoding, GlobalScale, Header, NibbleOrder, Part, ScaleLayout,
    };
    use tensorfs::store::Store;

    use super::*;

    const PAGE: u64 = 4096;

    fn part(role: &str, dtype: Dtype, shape: &[u64], page: u64, length: u64) -> Part {
        let (chunk, offset) = (0, page * PAGE);
        let (role, shape) = (role.to_owned(), shape.to_vec());
        Part {
            role,
            dtype,
            shape,
            chunk,
            offset,
            length,
        }
    }

    fn encoded(key: &str, shape: &[u64], encoding: Encoding, parts: Vec<Part>) -> Tensor {
        let body = Body::Encoded { encoding, parts };
        let (key, shape) = (key.to_owned(), shape.to_vec());
        Tensor {
            key,
            dtype: Dtype::BF16,
            shape,
            body,
        }
    }

    fn nvfp4() -> Encoding {
        Encoding::nvfp4(
            GlobalScale::Multiply,
            NibbleOrder::LowFirst,
            ScaleLayout::RowMajor,
        )
    }

    #[test]
    fn quantized_tensors_are_served_as_packed_parts_never_decoded() {
        let w: Vec<u8> = (0..512).map(|i| (i % 251) as u8).collect();
        let s: Vec<u8> = [0.5f32, 0.25]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let fw: Vec<u8> = (0..32).collect();
        let (fs, s2, dense) = ([0x38u8, 0x40, 0x30, 0x38], 2.0f32.to_le_bytes(), [7u8; 8]);
        let mut chunk = vec![0u8; 6 * PAGE as usize];
        for (page, bytes) in [
            (0, &w[..]),
            (1, &s[..]),
            (2, &fw[..]),
            (3, &fs[..]),
            (4, &s2[..]),
            (5, &dense[..]),
        ] {
            chunk[page * PAGE as usize..][..bytes.len()].copy_from_slice(bytes);
        }
        let int8_parts = vec![
            part("weight", Dtype::I8, &[2, 256], 0, 512),
            part("scale", Dtype::F32, &[2], 1, 8),
        ];
        let nvfp4_parts = vec![
            part("weight", Dtype::F4, &[2, 32], 2, 32),
            part("scale", Dtype::F8_E4M3, &[2, 2], 3, 4),
            part("scale_2", Dtype::F32, &[1], 4, 4),
        ];
        let at = Location {
            chunk: 0,
            offset: 5 * PAGE,
            length: 8,
        };
        let tensors = vec![
            encoded(
                "a.weight",
                &[2, 256],
                Encoding::int8_convrot(256),
                int8_parts,
            ),
            encoded("b.weight", &[2, 32], nvfp4(), nvfp4_parts),
            Tensor {
                key: "c.weight".into(),
                dtype: Dtype::BF16,
                shape: vec![4],
                body: Body::Data(at),
            },
        ];

        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
        let chunk_ref = store.put_bytes(&chunk).unwrap();
        let class = ClassRef::new("cozy", "1", "Toy");
        let comp = Component {
            name: "transformer".into(),
            class,
            tensors,
            ..Default::default()
        };
        let header = Header::new(vec![chunk_ref], None, vec![comp], BTreeMap::new()).unwrap();
        let header_ref = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let ck = store.checkpoint_by_digest(&header_ref.sha256).unwrap();

        let enc = |key: &str| checkpoint_weight_encoding(ck.tensor("transformer", key).unwrap());
        assert_eq!(enc("a.weight").unwrap(), Some(WeightEncoding::Int8));
        assert_eq!(enc("b.weight").unwrap(), Some(WeightEncoding::NvFp4));
        assert_eq!(enc("c.weight").unwrap(), Some(WeightEncoding::Bf16));

        // int8 [2, 256]: weight at 0, F32 row scales at 512, 768 B in all.
        let a = read_checkpoint_weight(&ck, "transformer", "a.weight").unwrap();
        assert_eq!(
            Some(a.len() as u64),
            WeightEncoding::Int8.device_bytes(&[2, 256])
        );
        assert_eq!((&a[..512], &a[512..520]), (&w[..], &s[..]));
        // The reference decoder hands back 2 * 256 BF16 values instead.
        assert_eq!(ck.read("transformer", "a.weight").unwrap().len(), 1024);

        // nvfp4 [2, 32]: packed weight at 0, E4M3 block scales at 256, scale_2 at 512.
        let b = read_checkpoint_weight(&ck, "transformer", "b.weight").unwrap();
        assert_eq!(
            Some(b.len() as u64),
            WeightEncoding::NvFp4.device_bytes(&[2, 32])
        );
        assert_eq!(
            (&b[..32], &b[256..260], &b[512..516]),
            (&fw[..], &fs[..], &s2[..])
        );

        let c = read_checkpoint_weight(&ck, "transformer", "c.weight").unwrap();
        assert_eq!(c, dense);
    }

    #[test]
    fn lanes_without_a_native_kernel_are_refused_not_decoded() {
        let refusal = |t: Tensor| checkpoint_weight_encoding(&t).unwrap_err().to_string();
        let int8 = |rotation| {
            let parts = vec![
                part("weight", Dtype::I8, &[2, 256], 0, 512),
                part("scale", Dtype::F32, &[2], 1, 8),
            ];
            encoded("w", &[2, 256], Encoding::int8_convrot(rotation), parts)
        };
        assert!(refusal(int8(16)).contains("rotation_size"));

        let e5m2 = vec![
            part("weight", Dtype::F8_E5M2, &[2, 16], 0, 32),
            part("scale", Dtype::F32, &[2], 1, 8),
        ];
        let e5m2 = encoded("w", &[2, 16], Encoding::fp8_rowwise(), e5m2);
        assert!(refusal(e5m2).contains("F8_E4M3"));

        let smoothed = vec![
            part("weight", Dtype::F4, &[2, 32], 0, 32),
            part("scale", Dtype::F8_E4M3, &[2, 2], 1, 4),
            part("scale_2", Dtype::F32, &[1], 2, 4),
            part("pre_quant_scale", Dtype::F32, &[32], 3, 128),
        ];
        assert!(refusal(encoded("w", &[2, 32], nvfp4(), smoothed)).contains("pre_quant_scale"));
    }
}

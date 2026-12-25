//! Each stored tensor of a component in `cozytensors/2`: what it is called, its group, and what it is made from. Planned
//! from the source's names, shapes and encodings, and made one tensor at a time.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;

use super::keys::{
    assign_group_for_arch, flux3_mode_block_index, is_depthwise_conv1d_key, is_training_only_tensor,
    normalize_key_for_arch, strip_wrapper_prefixes,
};
use super::{
    bad, ours, COZY_ARCH_FLUX3_KLEIN_DIT, COZY_ARCH_LORA, COZY_ARCH_MINIMAX_H3_AUDIO_VAE, COZY_ARCH_MINIMAX_H3_DIT,
    COZY_ARCH_MINIMAX_H3_IMAGE_DIT, COZY_ARCH_P_H3_IMAGE_DIT,
};
use crate::format::decode::elem;
use crate::format::{
    self, layout, Body, Component, Dtype, Encoding, GlobalScale, GroupKind, NibbleOrder, PartBytes, ScaleLayout, Tensor,
    Value,
};
use crate::store::{Error, Result};
use crate::writer::{Data, PartData};
use crate::ExecLayout;

/// A component's stored tensors, in order, and the source tensors nothing reads.
#[derive(Debug)]
pub(crate) struct Plan {
    pub tensors: Vec<Out>,
    pub dropped: Vec<String>,
}

#[derive(Debug)]
pub(crate) struct Out {
    pub key: String,
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    pub group: (u32, GroupKind),
    pub make: Make,
}

/// How a tensor is made; each number is a source tensor's place in its component.
#[derive(Debug)]
pub(crate) enum Make {
    /// Its bytes as they are.
    Copy(usize),
    /// An encoded tensor's parts, in the layout its kernels read.
    Parts(usize, Encoding, Vec<Part>),
    /// Rounded to BF16.
    Bf16(usize),
    /// An encoding `cozytensors/2` has no kernel for, decoded.
    Decode(usize),
    /// Weight normalization, folded.
    WeightNorm { g: usize, v: usize },
    /// Joined end to end.
    Join(Vec<usize>),
    /// `ln(-a)` of a state-space decay; or the other, when the values are none.
    DecayLog(usize, Box<Out>),
}

#[derive(Debug)]
pub(crate) struct Part {
    pub role: String,
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    pub read: As,
}

/// What a part's stored bytes become.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum As {
    Stored,
    F32,
    LowNibbleFirst,
    RowMajor,
    Reciprocal,
}

/// A component's bytes, wherever they are.
pub(crate) trait Bytes {
    /// Part `part` (a plain tensor's is 0) of tensor `tensor`, from its first byte.
    fn open(&self, tensor: usize, part: usize) -> Result<Box<dyn Read + '_>>;
}

/// What becomes of a tensor in an encoding no kernel computes with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Foreign {
    /// Stored as its source has it. One that only names a kernel's encoding is decoded.
    Keep,
    Decode,
    Refuse,
}

/// `comp` as `arch`: one not [`ours`] keeps its names and tensors as its source has them.
pub(crate) fn plan(comp: &Component, arch: &str, foreign: Foreign) -> Result<Plan> {
    if !ours(arch) {
        let tensors = (comp.tensors.iter().enumerate())
            .map(|(i, t)| stored(comp, arch, i, t.key.clone(), t.shape.clone(), layout::default_group_for_key(&t.key), foreign))
            .collect::<Result<_>>()?;
        return Ok(Plan { tensors, dropped: Vec::new() });
    }
    let keys: Vec<String> = (comp.tensors.iter())
        .map(|t| {
            let mut key = normalize_key_for_arch(arch, &t.key);
            // `tfs import` calls a GGUF's `ssm_a`, which is `-exp(A_log)`, `A_log`: it is folded below like any `ssm_a`.
            if t.key.ends_with(".linear_attn.A_log") && comp.gguf_values() {
                key.truncate(key.len() - "_log".len());
            }
            key
        })
        .collect();
    let at: BTreeMap<&str, usize> = keys.iter().enumerate().map(|(i, k)| (k.as_str(), i)).collect();
    let has_decoder = comp.tensors.iter().any(|t| strip_wrapper_prefixes(&t.key).starts_with("decoder."));
    // FLUX.3's single blocks are numbered after its mode blocks.
    let mode_blocks = match arch {
        COZY_ARCH_FLUX3_KLEIN_DIT => keys.iter().filter_map(|k| flux3_mode_block_index(k)).max().map_or(0, |m| m + 1),
        _ => 0,
    };
    let group = |key: &str| assign_group_for_arch(arch, key, mode_blocks);
    let weight_norms: BTreeSet<usize> = (keys.iter())
        .filter_map(|k| at.get(format!("{}.weight_g", k.strip_suffix(".weight_v")?).as_str()).copied())
        .collect();
    const QKV_BIAS: &str = "pre_block.attn.qkv.bias";
    let qkv: Option<Vec<usize>> = (arch == COZY_ARCH_MINIMAX_H3_AUDIO_VAE && !at.contains_key(QKV_BIAS))
        .then(|| ["q_bias", "zero_k_bias", "v_bias"].iter().map(|b| at.get(format!("pre_block.attn.{b}").as_str()).copied()).collect())
        .flatten();

    let mut plan = Plan { tensors: Vec::with_capacity(keys.len()), dropped: Vec::new() };
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    for (i, (t, key)) in comp.tensors.iter().zip(&keys).enumerate() {
        if is_training_only_tensor(arch, key, has_decoder) {
            plan.dropped.push(t.key.clone());
            continue;
        }
        if weight_norms.contains(&i) {
            continue;
        }
        let out = if let Some(qkv) = qkv.as_ref().filter(|qkv| qkv.contains(&i)) {
            if i != qkv[0] {
                continue;
            }
            let shape = vec![qkv.iter().map(|b| comp.tensors[*b].shape.iter().product::<u64>()).sum()];
            Out { key: QKV_BIAS.into(), dtype: Dtype::F32, shape, group: group(QKV_BIAS), make: Make::Join(qkv.clone()) }
        } else if let Some((stem, g)) = key.strip_suffix(".weight_v").and_then(|s| Some((s, *at.get(format!("{s}.weight_g").as_str())?))) {
            if t.shape.is_empty() {
                return Err(bad(format!("{}/{}: cannot fold weight_norm on scalar tensor", comp.name, t.key)));
            }
            let key = format!("{stem}.weight");
            Out { group: group(&key), key, dtype: Dtype::F32, shape: t.shape.clone(), make: Make::WeightNorm { g, v: i } }
        } else {
            let mut shape = t.shape.clone();
            if is_depthwise_conv1d_key(key) && shape.len() == 2 {
                shape.insert(1, 1);
            } else if arch == COZY_ARCH_LORA && key.ends_with(".lora_magnitude_vector") && shape.len() == 2 && shape[1] == 1 {
                shape.pop();
            }
            let out = stored(comp, arch, i, key.clone(), shape, group(key), foreign)?;
            let log = format!("{key}_log");
            let decay = (key.ends_with(".ssm_a") || key == "ssm_a")
                && matches!(t.dtype, Dtype::F32 | Dtype::BF16 | Dtype::F16)
                && !at.contains_key(log.as_str());
            match decay {
                true => Out {
                    group: group(&log),
                    key: log,
                    dtype: Dtype::F32,
                    shape: t.shape.clone(),
                    make: Make::DecayLog(i, Box::new(out)),
                },
                false => out,
            }
        };
        if let Some(first) = seen.insert(out.key.clone(), i) {
            return Err(bad(format!(
                "{}: duplicate canonical tensor key {:?} (from {:?} and {:?})",
                comp.name, out.key, comp.tensors[first].key, t.key
            )));
        }
        plan.tensors.push(out);
    }
    Ok(plan)
}

/// Tensor `i` of `comp` by itself, as `key` in `shape`.
fn stored(comp: &Component, arch: &str, i: usize, key: String, shape: Vec<u64>, group: (u32, GroupKind), foreign: Foreign) -> Result<Out> {
    let t = &comp.tensors[i];
    let mut dtype = t.dtype.clone();
    let make = match &t.body {
        Body::Data(_) => {
            if let Dtype::Other(name) = &t.dtype {
                return Err(bad(format!(
                    "{}/{}: unknown plain dtype {name:?} is not allowed in cozytensors/2",
                    comp.name, t.key
                )));
            }
            // The H3 transformer's kernels take 1D norms and biases in BF16.
            let h3 = matches!(arch, COZY_ARCH_MINIMAX_H3_DIT | COZY_ARCH_MINIMAX_H3_IMAGE_DIT | COZY_ARCH_P_H3_IMAGE_DIT);
            if h3
                && shape.len() == 1
                && matches!(t.dtype, Dtype::F32 | Dtype::F16)
                && (key.starts_with("transformer_blocks.") || key.starts_with("token_refiner."))
            {
                dtype = Dtype::BF16;
                Make::Bf16(i)
            } else {
                Make::Copy(i)
            }
        }
        Body::Encoded { encoding, parts } => match canonical(t, encoding, parts) {
            Some((encoding, parts)) => Make::Parts(i, encoding, parts),
            None if foreign == Foreign::Keep && !ExecLayout::computes(&encoding.scheme) => {
                Make::Parts(i, encoding.clone(), converted(t, parts, &|_| As::Stored))
            }
            None if foreign != Foreign::Refuse => Make::Decode(i),
            None => {
                return Err(bad(format!(
                    "{}/{}: non-canonical encoding {encoding} cannot be represented directly in cozytensors/2 (pass \
                     --dequantize-legacy to decode to plain {}, or re-quantize into a canonical ExecLayout)",
                    comp.name, t.key, t.dtype
                )))
            }
        },
    };
    Ok(Out { key, dtype, shape, group, make })
}

/// The parts of `t`, each converted as `read` says.
fn converted(t: &Tensor, parts: &[format::Part], read: &dyn Fn(&format::Part) -> As) -> Vec<Part> {
    (parts.iter())
        .map(|p| {
            let read = read(p);
            let shape = match read {
                As::RowMajor => row_major(&t.shape),
                _ => p.shape.clone(),
            };
            let dtype = if read == As::F32 { Dtype::F32 } else { p.dtype.clone() };
            Part { role: p.role.clone(), dtype, shape, read }
        })
        .collect()
}

/// An encoded tensor in the layout its kernel reads, when one does.
fn canonical(t: &Tensor, encoding: &Encoding, parts: &[format::Part]) -> Option<(Encoding, Vec<Part>)> {
    let each = |read: &dyn Fn(&format::Part) -> As| converted(t, parts, read);
    if ExecLayout::validate_canonical_v2(t).is_ok() {
        return Some((encoding.clone(), each(&|_| As::Stored)));
    }
    let param = |name: &str| encoding.params.get(name);
    let is = |name: &str, value: &str| param(name).and_then(Value::as_str) == Some(value);
    match encoding.scheme.as_str() {
        "int8.convrot" | "fp8.rowwise" | "fp8.tensorwise" | "w4a8.convrot" if ExecLayout::validate_canonical(t).is_ok() => {
            Some((encoding.clone(), each(&|p| if p.role == "scale" { As::F32 } else { As::Stored })))
        }
        scheme @ ("nvfp4" | "svdq.nvfp4") => {
            let mut to = Encoding::nvfp4(GlobalScale::Multiply, NibbleOrder::LowFirst, ScaleLayout::RowMajor);
            to.scheme = scheme.into();
            let (high, tiled, divide) =
                (is("nibble_order", "high_first"), is("scale_layout", "cublas_128x4"), is("global_scale", "divide"));
            Some((to, each(&|p| match p.role.as_str() {
                "weight" if high => As::LowNibbleFirst,
                "scale" if tiled => As::RowMajor,
                "scale_2" | "input_scale" if divide => As::Reciprocal,
                _ => As::Stored,
            })))
        }
        // ComfyUI's form of the same layout.
        "comfy.asym_w4a8_int8"
            if param("group_size").and_then(Value::as_u64) == Some(16)
                && is("rotation", "kron_regular_h4")
                && !parts.iter().any(|p| p.role == "correction")
                && parts.iter().any(|p| p.role == "group_scale" && p.dtype == Dtype::F8_E4M3) =>
        {
            let size = param("rotation_size").and_then(Value::as_u64)?;
            Some((Encoding::w4a8_convrot(size), each(&|_| As::Stored)))
        }
        _ => None,
    }
}

/// Makes `out` from `comp`'s `bytes` and hands it to `put`, with the key, dtype and shape it has.
pub(crate) fn make(
    comp: &Component,
    out: &Out,
    bytes: &dyn Bytes,
    put: &mut dyn FnMut(&Out, Data<'_>) -> Result<()>,
) -> Result<()> {
    let tensor = |i: usize| &comp.tensors[i];
    let floats = |i: usize| Ok::<_, Error>(elem::floats(&tensor(i).dtype, &decoded(tensor(i), i, bytes)?));
    let made = match &out.make {
        Make::Copy(i) => return put(out, Data::Plain(&mut bytes.open(*i, 0)?)),
        Make::Parts(i, encoding, parts) => {
            let mut readers = (parts.iter().enumerate())
                .map(|(n, part)| read_as(tensor(*i), part.read, n, bytes.open(*i, n)?))
                .collect::<Result<Vec<_>>>()?;
            let parts = (parts.iter().zip(&mut readers))
                .map(|(p, reader)| PartData {
                    role: p.role.clone(),
                    dtype: p.dtype.clone(),
                    shape: p.shape.clone(),
                    data: reader,
                })
                .collect();
            return put(out, Data::Encoded { encoding: encoding.clone(), parts });
        }
        Make::Bf16(i) => f32_slice_to_bf16_le_bytes(&floats(*i)?),
        Make::Decode(i) => decoded(tensor(*i), *i, bytes)?,
        Make::WeightNorm { g, v } => {
            let [rows, rest @ ..] = tensor(*v).shape.as_slice() else { unreachable!("planned with a shape") };
            let (rows, inner) = (index(*rows)?, index(rest.iter().product())?);
            f32_slice_to_le_bytes(&fold_weight_norm_dim0(&floats(*g)?, &floats(*v)?, rows, inner)?)
        }
        Make::Join(pieces) => {
            let mut joined = Vec::new();
            for piece in pieces {
                joined.extend(floats(*piece)?);
            }
            f32_slice_to_le_bytes(&joined)
        }
        Make::DecayLog(i, other) => {
            let logs: Vec<f32> = floats(*i)?.iter().map(|v| (-v).ln()).collect();
            if logs.is_empty() || !logs.iter().all(|l| l.is_finite() && l.abs() <= 19.9) {
                return make(comp, other, bytes, put);
            }
            f32_slice_to_le_bytes(&logs)
        }
    };
    put(out, Data::Plain(&mut made.as_slice()))
}

/// Part `n` of `t` as `read` says.
fn read_as<'a>(t: &Tensor, read: As, n: usize, mut stored: Box<dyn Read + 'a>) -> Result<Box<dyn Read + 'a>> {
    if read == As::Stored {
        return Ok(stored);
    }
    let Body::Encoded { parts, .. } = &t.body else { unreachable!("planned from parts") };
    let mut bytes = all(&t.key, &mut stored)?;
    let bytes = match read {
        As::Stored => unreachable!("answered above"),
        As::F32 => f32_slice_to_le_bytes(&elem::floats(&parts[n].dtype, &bytes)),
        As::LowNibbleFirst => {
            bytes.iter_mut().for_each(|b| *b = b.rotate_left(4));
            bytes
        }
        As::RowMajor => untile_cublas_128x4(&bytes, &t.shape, 16)?,
        As::Reciprocal => {
            let inverse: Vec<f32> =
                elem::floats(&parts[n].dtype, &bytes).into_iter().map(|g| if g == 0.0 { 0.0 } else { 1.0 / g }).collect();
            f32_slice_to_le_bytes(&inverse)
        }
    };
    Ok(Box::new(std::io::Cursor::new(bytes)))
}

/// Tensor `t`, the component's `i`th, in its logical dtype.
fn decoded(t: &Tensor, i: usize, bytes: &dyn Bytes) -> Result<Vec<u8>> {
    let Body::Encoded { encoding, parts } = &t.body else { return all(&t.key, &mut bytes.open(i, 0)?) };
    let held = (0..parts.len()).map(|n| all(&t.key, &mut bytes.open(i, n)?)).collect::<Result<Vec<_>>>()?;
    let by_role = (parts.iter().zip(&held))
        .map(|(p, bytes)| (p.role.as_str(), PartBytes { dtype: &p.dtype, shape: p.shape.as_slice(), bytes: bytes.as_slice() }))
        .collect();
    Ok(format::decode(&t.dtype, &t.shape, encoding, &by_role)?)
}

fn all(key: &str, from: &mut dyn Read) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    from.read_to_end(&mut bytes).map_err(|e| Error::Io { op: "read", path: key.into(), source: e })?;
    Ok(bytes)
}

fn index(n: u64) -> Result<usize> {
    usize::try_from(n).map_err(|_| bad(format!("{n} elements are more than this computer can address")))
}

/// NVFP4's block scales in rows: one per 16 columns.
fn row_major(shape: &[u64]) -> Vec<u64> {
    let mut shape = shape.to_vec();
    if let Some(columns) = shape.last_mut() {
        *columns = columns.div_ceil(16);
    }
    shape
}

/// Untile ComfyUI `cublas_128x4` NVFP4 E4M3 scales into canonical `row_major` `[lead..., C/block]`.
/// Matches the exact tile formula in `cozytensors/src/format/decode/grid.rs`.
fn untile_cublas_128x4(
    tiled: &[u8],
    logical_shape: &[u64],
    block_size: usize,
) -> Result<Vec<u8>> {
    if logical_shape.len() < 2 {
        return Err(bad(format!(
            "cublas_128x4 requires rank >= 2, got {logical_shape:?}"
        )));
    }
    let cols = usize::try_from(*logical_shape.last().unwrap())
        .map_err(|_| bad("cublas_128x4 cols overflows usize"))?;
    let height = usize::try_from(logical_shape[logical_shape.len() - 2])
        .map_err(|_| bad("cublas_128x4 height overflows usize"))?;
    let rows: usize = logical_shape[..logical_shape.len() - 1]
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(usize::try_from(d).ok()?))
        .ok_or_else(|| bad("cublas_128x4 rows overflows usize"))?;
    let w = cols.div_ceil(block_size);
    let matrix = height.div_ceil(128) * 128 * w.div_ceil(4) * 4;

    let mut out = vec![0u8; rows * w];
    for i in 0..rows {
        let m = i / height;
        let r = i % height;
        for b in 0..w {
            let tile = (r / 128) * w.div_ceil(4) + (b / 4);
            let src_idx =
                m * matrix + tile * 512 + (r % 32) * 16 + ((r % 128) / 32) * 4 + (b % 4);
            let Some(&val) = tiled.get(src_idx) else {
                return Err(bad(format!(
                    "cublas_128x4 scale index {src_idx} out of range (len {})",
                    tiled.len()
                )));
            };
            out[i * w + b] = val;
        }
    }
    Ok(out)
}

/// Fold PyTorch `weight_norm` along dim 0 using f64 accumulation (matching
/// `minimax_h3::audio_vae::fold_weight_norm_dim0`).
pub(crate) fn fold_weight_norm_dim0(
    weight_g: &[f32],
    weight_v: &[f32],
    dim0: usize,
    inner_stride: usize,
) -> Result<Vec<f32>> {
    let expected_v = dim0
        .checked_mul(inner_stride)
        .ok_or_else(|| bad("fold_weight_norm_dim0 size overflow"))?;
    if weight_g.len() != dim0 || weight_v.len() != expected_v {
        return Err(bad(format!(
            "fold_weight_norm_dim0 len mismatch: g={} (expected {dim0}), v={} (expected {expected_v})",
            weight_g.len(),
            weight_v.len()
        )));
    }
    let mut folded = vec![0.0f32; expected_v];
    for i in 0..dim0 {
        let row = &weight_v[i * inner_stride..(i + 1) * inner_stride];
        let norm = row
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt();
        let scale = if norm > 0.0 {
            f64::from(weight_g[i]) / norm
        } else {
            0.0
        };
        for (dst, &v) in folded[i * inner_stride..(i + 1) * inner_stride]
            .iter_mut()
            .zip(row)
        {
            *dst = (f64::from(v) * scale) as f32;
        }
    }
    Ok(folded)
}

pub(crate) fn f32_slice_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub(crate) fn f32_slice_to_bf16_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&format::decode::bf16(v).to_le_bytes());
    }
    out
}

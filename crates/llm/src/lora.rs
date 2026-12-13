//! PEFT LoRA adapter baking for `cozy-llama` (both LLM weights in [`crate::loader`] and
//! `libmtmd` vision projector weights in [`crate::mmproj`]).
//!
//! Merges low-rank PEFT adapters (`<module>.lora_A.weight` `[r, in]` and
//! `<module>.lora_B.weight` `[out, r]`, scaling `W' = W + (alpha / r) * (B @ A)` or
//! `alpha / sqrt(r)` under `use_rslora`) directly in FP32 during TensorFS -> GGUF
//! transcoding / tensor-fill. Combined with [`crate::gguf_cache`] and [`crate::mmproj`]'s
//! content-addressed disk caches, the merged weights are baked once and reused via `mmap`
//! on every subsequent reload with zero runtime LoRA overhead.

use std::collections::HashMap;
use std::fmt;

use serde_json::Value;
use tensorfs::format::{Component, Dtype};
use tensorfs::sha256::{Sha256, hex as sha256_hex};
use tensorfs::store::{Checkpoint, component_weights_fingerprint};

/// Error produced while loading or baking a PEFT LoRA overlay.
#[derive(Debug)]
pub enum LoraError {
    /// Invalid or missing LoRA metadata / component / tensor structure.
    Metadata(String),
    /// Missing TensorFS object chunk.
    MissingObject(String),
    /// Shape mismatch between base tensor and LoRA factors.
    ShapeMismatch {
        tensor: String,
        expected: Vec<u64>,
        found: Vec<u64>,
    },
    /// Unsupported factor dtype.
    UnsupportedDtype { tensor: String, dtype: Dtype },
}

impl fmt::Display for LoraError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Metadata(msg) => write!(f, "LoRA metadata error: {msg}"),
            Self::MissingObject(msg) => write!(f, "LoRA missing object: {msg}"),
            Self::ShapeMismatch {
                tensor,
                expected,
                found,
            } => write!(
                f,
                "LoRA shape mismatch for `{tensor}`: base={expected:?}, factor={found:?}"
            ),
            Self::UnsupportedDtype { tensor, dtype } => {
                write!(f, "unsupported LoRA factor dtype {dtype} for `{tensor}`")
            }
        }
    }
}

impl std::error::Error for LoraError {}

/// Convenience result alias for [`LoraOverlay`] operations.
pub type Result<T> = std::result::Result<T, LoraError>;

/// One LoRA module factor pair (`lora_A` + `lora_B`) targeting a normalized module path.
#[derive(Clone, Debug)]
struct LoraModuleEntry {
    adapter_idx: usize,
    a_key: String,
    b_key: String,
    rank: usize,
    in_dim: usize,
    out_dim: usize,
    scale: f32,
}

/// One or more TensorFS PEFT LoRA checkpoints baked on top of a base LLM + vision projector.
#[derive(Clone)]
pub struct LoraOverlay {
    adapters: Vec<(Checkpoint, String)>,
    modules: HashMap<String, Vec<LoraModuleEntry>>,
    weights_fingerprint: String,
    total_modules: usize,
}

impl fmt::Debug for LoraOverlay {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoraOverlay")
            .field("adapters", &self.adapters.len())
            .field("total_modules", &self.total_modules)
            .field("weights_fingerprint", &self.weights_fingerprint)
            .finish()
    }
}

/// Normalize a HuggingFace / PEFT / TensorFS tensor or module key into a canonical module path
/// for matching LoRA factors against base weights.
///
/// Strips repeated `base_model.model.` / `model.` prefixes and trailing `.weight` so both:
/// - `base_model.model.model.language_model.layers.0.self_attn.q_proj`
/// - `model.language_model.layers.0.self_attn.q_proj.weight`
/// normalize to `language_model.layers.0.self_attn.q_proj`.
pub fn normalize_lora_module_key(raw: &str) -> String {
    let mut s = raw.trim();
    if let Some(stripped) = s.strip_suffix(".weight") {
        s = stripped;
    }
    loop {
        if let Some(rest) = s.strip_prefix("base_model.model.") {
            s = rest;
        } else if let Some(rest) = s.strip_prefix("model.") {
            s = rest;
        } else {
            break;
        }
    }
    s.to_owned()
}

/// Parse a PEFT LoRA factor tensor key into `(normalized_module_key, kind)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LoraFactorKind {
    A,
    B,
    Alpha,
}

fn parse_peft_factor_key(key: &str) -> Option<(String, LoraFactorKind)> {
    if let Some(stem) = key.strip_suffix(".alpha") {
        return Some((normalize_lora_module_key(stem), LoraFactorKind::Alpha));
    }
    if let Some(stem) = key.strip_suffix(".lora_alpha") {
        return Some((normalize_lora_module_key(stem), LoraFactorKind::Alpha));
    }
    let without_weight = key.strip_suffix(".weight").unwrap_or(key);
    for (suffix, kind) in [
        (".lora_A", LoraFactorKind::A),
        (".lora_down", LoraFactorKind::A),
        (".lora_B", LoraFactorKind::B),
        (".lora_up", LoraFactorKind::B),
    ] {
        if let Some(stem) = without_weight.strip_suffix(suffix) {
            return Some((normalize_lora_module_key(stem), kind));
        }
        // Named PEFT adapter spelling: `<module>.lora_A.<adapter_name>.weight`.
        if let Some((prefix, adapter_name)) = without_weight.rsplit_once('.')
            && !adapter_name.is_empty()
            && let Some(stem) = prefix.strip_suffix(suffix)
        {
            return Some((normalize_lora_module_key(stem), kind));
        }
    }
    None
}

/// Read an optional JSON asset from `ck` (trying bare name and `<component>/<name>`).
fn read_adapter_config_json(ck: &Checkpoint, comp: &Component) -> Option<Value> {
    let qualified = format!("{}/adapter_config.json", comp.name);
    for candidate in ["adapter_config.json", qualified.as_str()] {
        if let Ok(bytes) = ck.asset(&comp.name, candidate)
            && let Ok(val) = serde_json::from_slice::<Value>(&bytes)
        {
            return Some(val);
        }
    }
    None
}

fn resolve_component_lora_config(
    ck: &Checkpoint,
    comp: &Component,
) -> (Option<f64>, bool) {
    let cfg_alpha = comp.config.get("lora_alpha").and_then(Value::as_f64);
    let cfg_rslora = comp.config.get("use_rslora").and_then(Value::as_bool);
    if cfg_alpha.is_some() && cfg_rslora.is_some() {
        return (cfg_alpha, cfg_rslora.unwrap_or(false));
    }
    if let Some(asset) = read_adapter_config_json(ck, comp) {
        let asset_alpha = cfg_alpha.or_else(|| asset.get("lora_alpha").and_then(Value::as_f64));
        let asset_rslora = cfg_rslora
            .or_else(|| asset.get("use_rslora").and_then(Value::as_bool))
            .unwrap_or(false);
        return (asset_alpha, asset_rslora);
    }
    (cfg_alpha, cfg_rslora.unwrap_or(false))
}

fn wrap_lora_store_err(
    ck: &Checkpoint,
    comp: &str,
    key: &str,
    err: tensorfs::store::Error,
) -> LoraError {
    let ck_id = &ck.id().sha256;
    let ck_short = &ck_id[..ck_id.len().min(12)];
    match err {
        tensorfs::store::Error::Absent(sha) => LoraError::MissingObject(format!(
            "missing LoRA chunk for component {comp:?}, tensor {key:?} in checkpoint {ck_short} (object {sha})"
        )),
        other => LoraError::Metadata(format!(
            "failed reading LoRA tensor {key:?} from component {comp:?} in checkpoint {ck_short}: {other}"
        )),
    }
}

fn decode_f32_bytes(dtype: &Dtype, raw: &[u8], tensor_name: &str) -> Result<Vec<f32>> {
    match dtype {
        Dtype::F32 => {
            if !raw.len().is_multiple_of(4) {
                return Err(LoraError::Metadata(format!(
                    "F32 LoRA tensor `{tensor_name}` byte length {} is not a multiple of 4",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect())
        }
        Dtype::BF16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(LoraError::Metadata(format!(
                    "BF16 LoRA tensor `{tensor_name}` byte length {} is not a multiple of 2",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16))
                .collect())
        }
        Dtype::F16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(LoraError::Metadata(format!(
                    "F16 LoRA tensor `{tensor_name}` byte length {} is not a multiple of 2",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| f16_to_f32(u16::from_le_bytes(b)))
                .collect())
        }
        other => Err(LoraError::UnsupportedDtype {
            tensor: tensor_name.to_owned(),
            dtype: other.clone(),
        }),
    }
}

/// IEEE 754 binary16 -> binary32 conversion.
fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127i32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

fn read_scalar_f32(ck: &Checkpoint, comp: &str, key: &str, dtype: &Dtype) -> Result<f32> {
    let raw = ck
        .read(comp, key)
        .map_err(|e| wrap_lora_store_err(ck, comp, key, e))?;
    let vals = decode_f32_bytes(dtype, &raw, key)?;
    vals.first().copied().ok_or_else(|| {
        LoraError::Metadata(format!("empty scalar alpha tensor `{key}` in component {comp:?}"))
    })
}

impl LoraOverlay {
    /// Build a [`LoraOverlay`] from one or more `(checkpoint, optional_component_name)` pairs.
    ///
    /// Returns an error if any adapter checkpoint contains zero valid `(lora_A, lora_B)` module
    /// pairs or malformed shapes/config.
    pub fn from_checkpoints(sources: Vec<(Checkpoint, Option<String>)>) -> Result<Self> {
        if sources.is_empty() {
            return Err(LoraError::Metadata(
                "LoraOverlay::from_checkpoints requires at least one LoRA checkpoint".into(),
            ));
        }

        let mut adapters: Vec<(Checkpoint, String)> = Vec::with_capacity(sources.len());
        let mut modules: HashMap<String, Vec<LoraModuleEntry>> = HashMap::new();
        let mut total_modules = 0usize;
        let mut fp_hasher = Sha256::new();
        fp_hasher.update(b"cozy-llm-lora-overlay-v1\0");

        for (adapter_idx, (ck, requested_comp)) in sources.into_iter().enumerate() {
            let comp = if let Some(ref name) = requested_comp {
                ck.component(name).map_err(|e| {
                    LoraError::Metadata(format!(
                        "LoRA checkpoint {} missing requested component {name:?}: {e}",
                        ck.id().sha256
                    ))
                })?
            } else {
                ck.header()
                    .component("model")
                    .or_else(|| ck.header().component("lora"))
                    .or_else(|| ck.header().components().first())
                    .ok_or_else(|| {
                        LoraError::Metadata(format!(
                            "LoRA checkpoint {} contains no components",
                            ck.id().sha256
                        ))
                    })?
            };
            let comp_name = comp.name.clone();
            let (config_alpha, use_rslora) = resolve_component_lora_config(&ck, comp);

            let comp_fp = component_weights_fingerprint(&ck, &comp_name)
                .unwrap_or_else(|_| ck.id().sha256.clone());
            fp_hasher.update(&(comp_name.len() as u64).to_le_bytes());
            fp_hasher.update(comp_name.as_bytes());
            fp_hasher.update(&(comp_fp.len() as u64).to_le_bytes());
            fp_hasher.update(comp_fp.as_bytes());
            if let Some(a) = config_alpha {
                fp_hasher.update(&[1u8]);
                fp_hasher.update(&a.to_bits().to_le_bytes());
            } else {
                fp_hasher.update(&[0u8]);
            }
            fp_hasher.update(&[u8::from(use_rslora)]);

            let mut a_tensors: HashMap<String, (String, Vec<u64>)> = HashMap::new();
            let mut b_tensors: HashMap<String, (String, Vec<u64>)> = HashMap::new();
            let mut alpha_tensors: HashMap<String, (String, Dtype)> = HashMap::new();

            for t in &comp.tensors {
                let Some((norm_mod, kind)) = parse_peft_factor_key(&t.key) else {
                    continue;
                };
                match kind {
                    LoraFactorKind::A => {
                        a_tensors.insert(norm_mod, (t.key.clone(), t.shape.clone()));
                    }
                    LoraFactorKind::B => {
                        b_tensors.insert(norm_mod, (t.key.clone(), t.shape.clone()));
                    }
                    LoraFactorKind::Alpha => {
                        alpha_tensors.insert(norm_mod, (t.key.clone(), t.dtype.clone()));
                    }
                }
            }

            let mut adapter_modules = 0usize;
            for (norm_mod, (a_key, a_shape)) in a_tensors {
                let Some((b_key, b_shape)) = b_tensors.remove(&norm_mod) else {
                    return Err(LoraError::Metadata(format!(
                        "LoRA module `{norm_mod}` has `{a_key}` without matching lora_B tensor"
                    )));
                };
                if a_shape.len() != 2 || b_shape.len() != 2 {
                    return Err(LoraError::Metadata(format!(
                        "LoRA module `{norm_mod}` requires 2D lora_A/lora_B tensors, got A={a_shape:?}, B={b_shape:?}"
                    )));
                }
                let rank = usize::try_from(a_shape[0]).map_err(|_| {
                    LoraError::Metadata(format!("LoRA rank overflow for `{norm_mod}`"))
                })?;
                let in_dim = usize::try_from(a_shape[1]).map_err(|_| {
                    LoraError::Metadata(format!("LoRA in_dim overflow for `{norm_mod}`"))
                })?;
                let out_dim = usize::try_from(b_shape[0]).map_err(|_| {
                    LoraError::Metadata(format!("LoRA out_dim overflow for `{norm_mod}`"))
                })?;
                let b_rank = usize::try_from(b_shape[1]).map_err(|_| {
                    LoraError::Metadata(format!("LoRA B rank overflow for `{norm_mod}`"))
                })?;
                if rank == 0 || rank != b_rank || in_dim == 0 || out_dim == 0 {
                    return Err(LoraError::Metadata(format!(
                        "invalid LoRA factor dimensions for `{norm_mod}`: A={a_shape:?}, B={b_shape:?}"
                    )));
                }

                let alpha = if let Some((alpha_key, alpha_dtype)) = alpha_tensors.get(&norm_mod) {
                    f64::from(read_scalar_f32(&ck, &comp_name, alpha_key, alpha_dtype)?)
                } else if let Some(a) = config_alpha {
                    a
                } else {
                    rank as f64
                };
                if !alpha.is_finite() {
                    return Err(LoraError::Metadata(format!(
                        "non-finite LoRA alpha {alpha} for `{norm_mod}`"
                    )));
                }
                let denom = if use_rslora {
                    (rank as f64).sqrt()
                } else {
                    rank as f64
                };
                let scale = (alpha / denom) as f32;

                modules.entry(norm_mod).or_default().push(LoraModuleEntry {
                    adapter_idx,
                    a_key,
                    b_key,
                    rank,
                    in_dim,
                    out_dim,
                    scale,
                });
                adapter_modules += 1;
            }

            if !b_tensors.is_empty() {
                let first_orphan = b_tensors.keys().next().cloned().unwrap_or_default();
                return Err(LoraError::Metadata(format!(
                    "LoRA module `{first_orphan}` has lora_B without matching lora_A tensor"
                )));
            }
            if adapter_modules == 0 {
                return Err(LoraError::Metadata(format!(
                    "LoRA checkpoint {} component {comp_name:?} contains zero PEFT lora_A/lora_B pairs",
                    ck.id().sha256
                )));
            }
            total_modules += adapter_modules;
            adapters.push((ck, comp_name));
        }

        Ok(Self {
            adapters,
            modules,
            weights_fingerprint: sha256_hex(&fp_hasher.finish()),
            total_modules,
        })
    }

    /// Content-addressed SHA-256 hex digest of all LoRA adapter weights and scaling factors.
    pub fn weights_fingerprint(&self) -> &str {
        &self.weights_fingerprint
    }

    /// Total number of `(lora_A, lora_B)` module entries across all adapters.
    pub fn total_modules(&self) -> usize {
        self.total_modules
    }

    /// Returns `true` when this overlay has at least one LoRA module targeting `source_key`.
    pub fn matches_key(&self, source_key: &str) -> bool {
        let norm = normalize_lora_module_key(source_key);
        self.modules.contains_key(&norm)
    }

    /// Combine a base model's `weights_fingerprint` with this LoRA overlay's fingerprint so
    /// resident GPU slots, disk-cached GGUFs, and cached `mmproj` files never alias unmodified
    /// base weights.
    pub fn combine_weights_fingerprint(&self, base_weights_fingerprint: &str) -> String {
        let mut h = Sha256::new();
        h.update(b"cozy-llm-base+lora-v1\0");
        h.update(&(base_weights_fingerprint.len() as u64).to_le_bytes());
        h.update(base_weights_fingerprint.as_bytes());
        h.update(&(self.weights_fingerprint.len() as u64).to_le_bytes());
        h.update(self.weights_fingerprint.as_bytes());
        sha256_hex(&h.finish())
    }

    /// Bake all matching LoRA deltas into row-major FP32 `weights` of shape `[out_dim, in_dim]`.
    ///
    /// Returns `Ok(true)` if at least one LoRA delta was applied, or `Ok(false)` if `source_key`
    /// is not adapted by this overlay.
    pub fn apply_delta_f32(
        &self,
        source_key: &str,
        base_shape: &[u64],
        weights: &mut [f32],
    ) -> Result<bool> {
        let norm = normalize_lora_module_key(source_key);
        let Some(entries) = self.modules.get(&norm) else {
            return Ok(false);
        };
        if base_shape.len() != 2 {
            return Err(LoraError::ShapeMismatch {
                tensor: source_key.to_owned(),
                expected: base_shape.to_vec(),
                found: vec![entries[0].out_dim as u64, entries[0].in_dim as u64],
            });
        }
        let rows = usize::try_from(base_shape[0]).map_err(|_| {
            LoraError::Metadata(format!("base rows overflow for `{source_key}`"))
        })?;
        let cols = usize::try_from(base_shape[1]).map_err(|_| {
            LoraError::Metadata(format!("base cols overflow for `{source_key}`"))
        })?;
        let expected_elems = rows.checked_mul(cols).ok_or_else(|| {
            LoraError::Metadata(format!("base numel overflow for `{source_key}`"))
        })?;
        if weights.len() != expected_elems {
            return Err(LoraError::Metadata(format!(
                "base buffer length {} != expected {expected_elems} for `{source_key}`",
                weights.len()
            )));
        }

        for entry in entries {
            if entry.out_dim != rows || entry.in_dim != cols {
                return Err(LoraError::ShapeMismatch {
                    tensor: source_key.to_owned(),
                    expected: vec![rows as u64, cols as u64],
                    found: vec![entry.out_dim as u64, entry.in_dim as u64],
                });
            }
            if entry.scale == 0.0 {
                continue;
            }
            let (ref ck, ref comp_name) = self.adapters[entry.adapter_idx];
            let a_tensor = ck.tensor(comp_name, &entry.a_key).map_err(|e| {
                LoraError::Metadata(format!(
                    "missing LoRA A tensor `{}`: {e}",
                    entry.a_key
                ))
            })?;
            let b_tensor = ck.tensor(comp_name, &entry.b_key).map_err(|e| {
                LoraError::Metadata(format!(
                    "missing LoRA B tensor `{}`: {e}",
                    entry.b_key
                ))
            })?;
            let a_raw = ck
                .read(comp_name, &entry.a_key)
                .map_err(|e| wrap_lora_store_err(ck, comp_name, &entry.a_key, e))?;
            let b_raw = ck
                .read(comp_name, &entry.b_key)
                .map_err(|e| wrap_lora_store_err(ck, comp_name, &entry.b_key, e))?;
            let a_f32 = decode_f32_bytes(&a_tensor.dtype, &a_raw, &entry.a_key)?;
            let b_f32 = decode_f32_bytes(&b_tensor.dtype, &b_raw, &entry.b_key)?;
            let expected_a = entry.rank.checked_mul(cols).ok_or_else(|| {
                LoraError::Metadata(format!("LoRA A element count overflow for `{}`", entry.a_key))
            })?;
            let expected_b = rows.checked_mul(entry.rank).ok_or_else(|| {
                LoraError::Metadata(format!("LoRA B element count overflow for `{}`", entry.b_key))
            })?;
            if a_f32.len() != expected_a {
                return Err(LoraError::Metadata(format!(
                    "LoRA A `{}` decoded {} elements, expected {expected_a} ([{}, {cols}])",
                    entry.a_key,
                    a_f32.len(),
                    entry.rank
                )));
            }
            if b_f32.len() != expected_b {
                return Err(LoraError::Metadata(format!(
                    "LoRA B `{}` decoded {} elements, expected {expected_b} ([{rows}, {}])",
                    entry.b_key,
                    b_f32.len(),
                    entry.rank
                )));
            }

            add_scaled_low_rank_f32(
                weights,
                &b_f32,
                &a_f32,
                rows,
                cols,
                entry.rank,
                entry.scale,
            );
        }

        Ok(true)
    }
}

/// Compute `W += scale * (B @ A)` where `W` is `[rows, cols]`, `B` is `[rows, rank]`,
/// and `A` is `[rank, cols]`, parallelized across output rows.
fn add_scaled_low_rank_f32(
    w: &mut [f32],
    b: &[f32],
    a: &[f32],
    rows: usize,
    cols: usize,
    rank: usize,
    scale: f32,
) {
    let flops = rows
        .saturating_mul(cols)
        .saturating_mul(rank);
    let max_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(32);
    let threads = if flops >= 2_000_000 {
        max_threads.min(rows).max(1)
    } else {
        1
    };

    let apply_chunk = |w_chunk: &mut [f32], b_chunk: &[f32]| {
        for (w_row, b_row) in w_chunk.chunks_exact_mut(cols).zip(b_chunk.chunks_exact(rank)) {
            for (j, &b_val) in b_row.iter().enumerate() {
                let s_b = scale * b_val;
                if s_b == 0.0 {
                    continue;
                }
                let a_row = &a[j * cols..(j + 1) * cols];
                for (dst, &a_val) in w_row.iter_mut().zip(a_row.iter()) {
                    *dst += s_b * a_val;
                }
            }
        }
    };

    if threads <= 1 {
        apply_chunk(w, b);
    } else {
        let rows_per_thread = rows.div_ceil(threads);
        std::thread::scope(|s| {
            let mut w_rem = w;
            let mut b_rem = b;
            while !w_rem.is_empty() {
                let take_rows = rows_per_thread.min(w_rem.len() / cols);
                let (w_head, w_tail) = w_rem.split_at_mut(take_rows * cols);
                let (b_head, b_tail) = b_rem.split_at(take_rows * rank);
                w_rem = w_tail;
                b_rem = b_tail;
                s.spawn(move || apply_chunk(w_head, b_head));
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use tensorfs::format::{Body, ClassRef, Component, Config, Header, Location, Tensor};
    use tensorfs::store::Store;

    fn write_f32_tensor(buf: &mut Vec<u8>, vals: &[f32]) -> Location {
        let align = 4096usize;
        let pad = (align - (buf.len() % align)) % align;
        buf.resize(buf.len() + pad, 0);
        let offset = buf.len() as u64;
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        Location {
            chunk: 0,
            offset,
            length: (vals.len() * 4) as u64,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn make_lora_checkpoint(
        dir: &std::path::Path,
        lora_alpha: f64,
        use_rslora: bool,
        a_key: &str,
        b_key: &str,
        a_vals: &[f32],
        a_shape: Vec<u64>,
        b_vals: &[f32],
        b_shape: Vec<u64>,
    ) -> Checkpoint {
        let store = Store::open(dir).expect("open store");
        let mut chunk = Vec::new();
        let loc_a = write_f32_tensor(&mut chunk, a_vals);
        let loc_b = write_f32_tensor(&mut chunk, b_vals);
        let chunk_ref = store.put_bytes(&chunk).expect("put chunk");

        let mut cfg = Config::new();
        cfg.insert("peft_type".into(), serde_json::json!("LORA"));
        cfg.insert("r".into(), serde_json::json!(a_shape[0]));
        cfg.insert("lora_alpha".into(), serde_json::json!(lora_alpha));
        if use_rslora {
            cfg.insert("use_rslora".into(), serde_json::json!(true));
        }

        let header = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "model".into(),
                class: ClassRef::default(),
                config_file: Some("adapter_config.json".into()),
                config: cfg,
                tensors: vec![
                    Tensor {
                        key: a_key.into(),
                        dtype: Dtype::F32,
                        shape: a_shape,
                        body: Body::Data(loc_a),
                    },
                    Tensor {
                        key: b_key.into(),
                        dtype: Dtype::F32,
                        shape: b_shape,
                        body: Body::Data(loc_b),
                    },
                ],
                assets: BTreeMap::new(),
            }],
            BTreeMap::new(),
        )
        .expect("build header");
        let header_ref = store
            .put_bytes(&header.to_cbor().expect("encode header"))
            .expect("put header");
        store.checkpoint(&header_ref).expect("open checkpoint")
    }

    #[test]
    fn normalize_key_matches_ideogram_4_6_llm_and_vision_modules() {
        assert_eq!(
            normalize_lora_module_key(
                "base_model.model.model.language_model.layers.0.self_attn.q_proj"
            ),
            "language_model.layers.0.self_attn.q_proj"
        );
        assert_eq!(
            normalize_lora_module_key("model.language_model.layers.0.self_attn.q_proj.weight"),
            "language_model.layers.0.self_attn.q_proj"
        );
        assert_eq!(
            normalize_lora_module_key("base_model.model.model.visual.blocks.26.attn.qkv"),
            "visual.blocks.26.attn.qkv"
        );
        assert_eq!(
            normalize_lora_module_key("model.visual.blocks.26.attn.qkv.weight"),
            "visual.blocks.26.attn.qkv"
        );
        assert_eq!(
            normalize_lora_module_key(
                "base_model.model.model.visual.deepstack_merger_list.2.linear_fc2"
            ),
            "visual.deepstack_merger_list.2.linear_fc2"
        );
        assert_eq!(
            normalize_lora_module_key("model.visual.deepstack_merger_list.2.linear_fc2.weight"),
            "visual.deepstack_merger_list.2.linear_fc2"
        );
    }

    #[test]
    fn lora_overlay_bakes_exact_scaled_low_rank_delta() {
        let dir = tempfile::tempdir().unwrap();
        // r = 2, alpha = 32 -> scale = 16.0 (or test r=4, alpha=1 -> scale=0.25 like Ideogram 32/128)
        // A: [2, 3], B: [2, 2], scale = 0.25 (alpha = 0.5, r = 2)
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = vec![2.0, 0.5, -1.0, 3.0];
        let ck = make_lora_checkpoint(
            dir.path(),
            0.5,
            false,
            "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight",
            "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight",
            &a,
            vec![2, 3],
            &b,
            vec![2, 2],
        );

        let overlay = LoraOverlay::from_checkpoints(vec![(ck, None)]).expect("build overlay");
        assert_eq!(overlay.total_modules(), 1);
        assert!(overlay.matches_key("model.language_model.layers.0.self_attn.q_proj.weight"));
        assert!(!overlay.matches_key("model.language_model.layers.0.self_attn.k_proj.weight"));

        // Base W: [2, 3] = [[10, 20, 30], [40, 50, 60]]
        // B @ A:
        //   row 0: 2*[1,2,3] + 0.5*[4,5,6] = [4, 6.5, 9] -> * 0.25 = [1.0, 1.625, 2.25]
        //   row 1: -1*[1,2,3] + 3*[4,5,6] = [11, 13, 15] -> * 0.25 = [2.75, 3.25, 3.75]
        let mut w = vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
        let applied = overlay
            .apply_delta_f32(
                "model.language_model.layers.0.self_attn.q_proj.weight",
                &[2, 3],
                &mut w,
            )
            .expect("apply delta");
        assert!(applied);
        let expected = [11.0, 21.625, 32.25, 42.75, 53.25, 63.75];
        for (got, exp) in w.iter().zip(expected.iter()) {
            assert!((got - exp).abs() < 1e-6, "got={got}, exp={exp}");
        }

        // Combined fingerprint differs from base fingerprint.
        let combined = overlay.combine_weights_fingerprint("base_fp_abc");
        assert_ne!(combined, "base_fp_abc");
        assert_eq!(combined.len(), 64);
    }

    #[test]
    fn lora_overlay_supports_rslora_scaling_and_rejects_shape_mismatch() {
        let dir = tempfile::tempdir().unwrap();
        // r = 4, alpha = 8, use_rslora = true -> scale = 8 / sqrt(4) = 4.0
        let a = vec![1.0; 4 * 2];
        let b = vec![0.5; 3 * 4];
        let ck = make_lora_checkpoint(
            dir.path(),
            8.0,
            true,
            "model.visual.blocks.0.attn.qkv.lora_A.weight",
            "model.visual.blocks.0.attn.qkv.lora_B.weight",
            &a,
            vec![4, 2],
            &b,
            vec![3, 4],
        );
        let overlay = LoraOverlay::from_checkpoints(vec![(ck, None)]).expect("build overlay");
        let mut w = vec![0.0; 3 * 2];
        overlay
            .apply_delta_f32("model.visual.blocks.0.attn.qkv.weight", &[3, 2], &mut w)
            .unwrap();
        // Each entry of (B @ A) is 4 * 0.5 * 1.0 = 2.0; * scale 4.0 = 8.0.
        for &val in &w {
            assert!((val - 8.0).abs() < 1e-6, "got {val}");
        }

        let mut bad_w = vec![0.0; 2 * 2];
        let err = overlay
            .apply_delta_f32("model.visual.blocks.0.attn.qkv.weight", &[2, 2], &mut bad_w)
            .unwrap_err();
        assert!(matches!(err, LoraError::ShapeMismatch { .. }));

        // Zero in_dim / out_dim must be rejected at load time.
        let dir_zero = tempfile::tempdir().unwrap();
        let ck_zero = make_lora_checkpoint(
            dir_zero.path(),
            8.0,
            false,
            "model.visual.blocks.0.attn.qkv.lora_A.weight",
            "model.visual.blocks.0.attn.qkv.lora_B.weight",
            &[],
            vec![4, 0],
            &[0.0; 12],
            vec![3, 4],
        );
        assert!(matches!(
            LoraOverlay::from_checkpoints(vec![(ck_zero, None)]),
            Err(LoraError::Metadata(_))
        ));
    }
}

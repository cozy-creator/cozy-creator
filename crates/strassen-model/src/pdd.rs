//! Unified Parallel Decoding Distillation (PDD) helpers serving `qwen-image-2` and `minimax-h3`.
#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::{Arc, atomic::{AtomicU64, Ordering}};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use strassen::{
    Engine, PinnedModule, StepCtx, WeightLoader, adapter::f16_bits_to_f32,
    diffusion::{bf16_bits_to_f32, shifted_linear_schedule},
    nn::{Linear, add_in_place, copy_into, scale_in_place, to_dtype}, tensor::{DType, DimVec, Tensor},
};
use tensorfs::store::Checkpoint;
use crate::error::{ModelError, Result};

static NEXT_PDD_BANK_ID: AtomicU64 = AtomicU64::new(1);
fn inv(msg: impl Into<String>) -> ModelError { ModelError::InvalidInput(msg.into()) }
fn wt(msg: impl Into<String>) -> ModelError { ModelError::Weights(msg.into()) }

/// Format a finite `f32` in Python `float(f32_val).hex()` IEEE-754 hexadecimal format.
pub fn format_f32_hex(v: f32) -> Result<String> {
    if !v.is_finite() { return Err(inv(format!("non-finite f32 hex value {v}"))); }
    let bits = f64::from(v).to_bits();
    let (sign, exp, frac) = (if (bits >> 63) != 0 { "-" } else { "" }, ((bits >> 52) & 0x7ff) as i32, bits & 0x000f_ffff_ffff_ffff);
    if exp == 0 && frac == 0 { return Ok(format!("{sign}0x0.0p+0")); }
    let (lead, u) = if exp == 0 { (0u8, -1022) } else { (1u8, exp - 1023) };
    Ok(format!("{sign}0x{lead}.{frac:013x}p{}{u}", if u >= 0 { "+" } else { "" }))
}

/// Parse an exact IEEE-754 hexadecimal float string into a finite exact `f32`.
pub fn parse_f32_hex(s: &str) -> Result<f32> {
    let t = s.trim();
    let (neg, rest) = t.strip_prefix('-').map(|r| (true, r)).or_else(|| t.strip_prefix('+').map(|r| (false, r))).unwrap_or((false, t));
    let rest = rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X")).ok_or_else(|| inv(format!("expected hex float, got {s:?}")))?;
    let (mant, exp_s) = rest.split_once(['p', 'P']).ok_or_else(|| inv(format!("missing exponent in {s:?}")))?;
    let exp: i32 = exp_s.parse().map_err(|_| inv(format!("invalid exponent in {s:?}")))?;
    let (int_s, frac_s) = mant.split_once('.').unwrap_or((mant, ""));
    if (int_s.is_empty() && frac_s.is_empty()) || !int_s.bytes().chain(frac_s.bytes()).all(|b| b.is_ascii_hexdigit()) { return Err(inv("invalid hex mantissa")); }
    let combined = format!("{int_s}{frac_s}");
    let trimmed = combined.trim_start_matches('0');
    if trimmed.is_empty() { return Ok(if neg { -0.0 } else { 0.0 }); }
    let sig = trimmed.trim_end_matches('0');
    if sig.len() > 30 { return Err(inv("hex exceeds f32 precision")); }
    let acc = u128::from_str_radix(sig, 16).map_err(|_| inv("bad hex"))?;
    if 128 - acc.leading_zeros() - acc.trailing_zeros() > 24 { return Err(inv("hex > 24-bit f32 significand")); }
    let sh = i32::try_from(trimmed.len() - sig.len()).unwrap_or(i32::MAX).saturating_sub(i32::try_from(frac_s.len()).unwrap_or(i32::MAX));
    let vf64 = (acc as f64) * 2.0_f64.powi(exp.checked_add(sh.saturating_mul(4)).ok_or_else(|| inv("hex exponent overflow"))?) * if neg { -1.0 } else { 1.0 };
    let vf32 = vf64 as f32;
    if !vf64.is_finite() || !vf32.is_finite() || f64::from(vf32) != vf64 { return Err(inv("hex not exact f32")); }
    Ok(vf32)
}
fn canonical_hex_key(raw: &str) -> Result<String> { let v = parse_f32_hex(raw)?; format_f32_hex(if v == 0.0 { 0.0 } else { v }) }

/// Exact PDD head-collapse matrix `[num_steps / block_size, num_steps]`.
pub fn pdd_head_plan(shift: f64, num_steps: usize, block_size: usize) -> Result<Vec<Vec<f64>>> {
    if !shift.is_finite() || shift <= 0.0 || num_steps == 0 || block_size == 0 || !num_steps.is_multiple_of(block_size) { return Err(inv("invalid pdd_head_plan args")); }
    let grid: Vec<f64> = (0..=num_steps).map(|i| { let s = 1.0 - (i as f64) / (num_steps as f64); 1.0 - shift * s / (1.0 + (shift - 1.0) * s) }).collect();
    let diffs: Vec<f64> = grid.windows(2).map(|w| w[1] - w[0]).collect();
    let mut plan = vec![vec![0.0_f64; num_steps]; num_steps / block_size];
    for (b, row) in plan.iter_mut().enumerate() {
        let (s, e) = (b * block_size, (b + 1) * block_size);
        let span: f64 = diffs[s..e].iter().sum();
        for i in s..e { row[i] = diffs[i] / span; }
    }
    Ok(plan)
}

/// Unified Parallel Decoding Distillation schedule and per-step head selection plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PddPlan {
    pub steps: usize, pub shift: Option<f64>, pub sigmas: Vec<f64>,
    pub block_size: usize, pub head_indices: Vec<usize>, pub heads_shape: Option<[usize; 3]>,
}
impl PddPlan {
    pub fn from_json_bytes(raw: &[u8]) -> Result<Self> {
        fn one() -> usize { 1 }
        #[derive(Deserialize)]
        struct Raw {
            #[serde(alias = "pdd_num_steps")] steps: usize, #[serde(default, alias = "pdd_shift")] shift: Option<f64>,
            #[serde(default, alias = "pdd_sigmas")] sigmas: Option<Vec<f64>>, #[serde(default = "one", alias = "pdd_block_size")] block_size: usize,
            #[serde(default)] head_indices: Option<Vec<usize>>, #[serde(default)] heads_shape: Option<[usize; 3]>,
        }
        let r: Raw = serde_json::from_slice(raw).map_err(|e| inv(format!("invalid PDD plan JSON: {e}")))?;
        if r.steps == 0 || r.block_size == 0 { return Err(inv("PDD plan requires positive steps and block_size")); }
        let sigmas = match (r.sigmas, r.shift) {
            (Some(s), _) => s, (None, Some(sh)) if sh.is_finite() && sh > 0.0 => shifted_linear_schedule(r.steps, sh),
            _ => return Err(inv("PDD plan requires sigmas or positive shift")),
        };
        if sigmas.len() != r.steps + 1 || sigmas.iter().any(|v| !v.is_finite()) { return Err(inv("PDD plan sigmas invalid")); }
        let head_indices = r.head_indices.unwrap_or_else(|| (0..r.steps).collect());
        if head_indices.len() != r.steps { return Err(inv("PDD plan head_indices len != steps")); }
        Ok(Self { steps: r.steps, shift: r.shift, sigmas, block_size: r.block_size, head_indices, heads_shape: r.heads_shape })
    }
    pub fn from_shift(shift: f64, num_intervals: usize, block_size: usize) -> Result<Self> {
        let _ = pdd_head_plan(shift, num_intervals, block_size)?;
        let (steps, full) = (num_intervals / block_size, shifted_linear_schedule(num_intervals, shift));
        let sigmas = (0..steps).map(|s| full[s * block_size]).chain(std::iter::once(0.0)).collect();
        Ok(Self { steps, shift: Some(shift), sigmas, block_size, head_indices: (0..steps).collect(), heads_shape: None })
    }
    pub fn from_checkpoint(ck: &Checkpoint, component: &str) -> Result<Self> {
        let scoped = format!("{component}/pdd_config.json");
        for c in std::iter::once(component).chain(ck.components().iter().map(|c| c.name.as_str())) {
            for a in ["pdd_config.json", scoped.as_str()] { if let Ok(raw) = ck.asset(c, a) { return Self::from_json_bytes(&raw); } }
        }
        Err(wt(format!("checkpoint missing pdd_config.json for {component:?}")))
    }
    pub fn head_index(&self, step_idx: usize) -> Result<usize> { self.head_indices.get(step_idx).copied().ok_or_else(|| inv("PDD step out of range")) }
}

fn decode_floats_le(dtype: &str, raw: &[u8], expected: usize) -> Result<Vec<f32>> {
    match dtype {
        "F32" | "f32" if raw.len() == expected * 4 => Ok(raw.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect()),
        "BF16" | "bf16" if raw.len() == expected * 2 => Ok(raw.as_chunks::<2>().0.iter().map(|&c| bf16_bits_to_f32(u16::from_le_bytes(c))).collect()),
        "F16" | "f16" if raw.len() == expected * 2 => Ok(raw.as_chunks::<2>().0.iter().map(|&c| f16_bits_to_f32(u16::from_le_bytes(c))).collect()),
        _ => Err(wt(format!("unsupported dtype {dtype:?} or byte len {} for {expected}", raw.len()))),
    }
}
fn read_safetensors_f32(bytes: &[u8], key: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    let hlen = u64::from_le_bytes(bytes.get(..8).ok_or_else(|| wt("truncated safetensors"))?.try_into().unwrap()) as usize;
    let off = 8usize.checked_add(hlen).filter(|&e| e <= bytes.len()).ok_or_else(|| wt("header OOB"))?;
    let hdr: Value = serde_json::from_slice(&bytes[8..off]).map_err(|e| wt(format!("bad header: {e}")))?;
    let ent = hdr.get(key).and_then(Value::as_object).ok_or_else(|| wt(format!("missing {key:?}")))?;
    let dtype = ent.get("dtype").and_then(Value::as_str).ok_or_else(|| wt("missing dtype"))?;
    let shape: Vec<usize> = ent.get("shape").and_then(Value::as_array).ok_or_else(|| wt("missing shape"))?.iter()
        .map(|v| v.as_u64().and_then(|n| usize::try_from(n).ok()).ok_or_else(|| wt("bad dim"))).collect::<Result<_>>()?;
    let offs = ent.get("data_offsets").and_then(Value::as_array).filter(|a| a.len() == 2).ok_or_else(|| wt("missing offsets"))?;
    let (s, e, payload) = (offs[0].as_u64().unwrap_or(u64::MAX) as usize, offs[1].as_u64().unwrap_or(u64::MAX) as usize, &bytes[off..]);
    if s > e || e > payload.len() { return Err(wt("offsets OOB")); }
    let elems = shape.iter().try_fold(1usize, |a, &d| a.checked_mul(d)).ok_or_else(|| wt("shape overflow"))?;
    Ok((shape, decode_floats_le(dtype, &payload[s..e], elems)?))
}

/// Strict-FP32 per-step PDD output head bank (`[steps, out_dim, hidden_dim]` + optional `[steps, out_dim]` bias).
#[derive(Debug, Clone, PartialEq)]
pub struct PddOutputHeadBank {
    pub name: String, pub steps: usize, pub out_dim: usize, pub hidden_dim: usize,
    pub weights: Vec<f32>, pub bias: Option<Vec<f32>>,
}
impl PddOutputHeadBank {
    pub fn new(name: impl Into<String>, steps: usize, out_dim: usize, hidden_dim: usize, weights: Vec<f32>, bias: Option<Vec<f32>>) -> Result<Self> {
        let exp_b = steps.checked_mul(out_dim).filter(|&v| v > 0).ok_or_else(|| inv("bad head dims"))?;
        let exp_w = exp_b.checked_mul(hidden_dim).filter(|&v| v > 0).ok_or_else(|| inv("bad head dims"))?;
        if weights.len() != exp_w || weights.iter().any(|v| !v.is_finite()) { return Err(wt("invalid PDD weights")); }
        if let Some(ref b) = bias && (b.len() != exp_b || b.iter().any(|v| !v.is_finite())) { return Err(wt("invalid PDD bias")); }
        Ok(Self { name: name.into(), steps, out_dim, hidden_dim, weights, bias })
    }
    fn from_reader(wkey: &str, bkey: Option<&str>, read: impl Fn(&str) -> Result<(Vec<usize>, Vec<f32>)>) -> Result<Self> {
        let (ws, w) = read(wkey)?;
        if ws.len() != 3 { return Err(wt(format!("{wkey:?}: expected 3D weight, got {ws:?}"))); }
        let bias = bkey.map(|bk| { let (bs, b) = read(bk)?; if bs != [ws[0], ws[1]] { return Err(wt("bias shape mismatch")); } Ok(b) }).transpose()?;
        Self::new(wkey, ws[0], ws[1], ws[2], w, bias)
    }
    pub fn from_safetensors_bytes(bytes: &[u8], weight_key: &str, bias_key: Option<&str>) -> Result<Self> { Self::from_reader(weight_key, bias_key, |k| read_safetensors_f32(bytes, k)) }
    pub fn from_checkpoint(ck: &Checkpoint, comp: &str, weight_key: &str, bias_key: Option<&str>) -> Result<Self> {
        let c = ck.component(comp).map_err(|e| wt(format!("missing component {comp:?}: {e}")))?;
        Self::from_reader(weight_key, bias_key, |k| {
            let meta = c.tensors.iter().find(|t| t.key == k).ok_or_else(|| wt(format!("{comp:?} missing {k:?}")))?;
            let shape: Vec<usize> = meta.shape.iter().map(|&d| d as usize).collect();
            decode_floats_le(meta.dtype.name(), &ck.read(comp, k).map_err(|e| wt(e.to_string()))?, shape.iter().product()).map(|v| (shape, v))
        })
    }
    pub fn collapse_from_intervals(name: impl Into<String>, weights: &[f32], bias: Option<&[f32]>, plan: &[Vec<f64>], out_dim: usize, hidden_dim: usize) -> Result<Self> {
        let (steps, intervals, ws) = (plan.len(), plan.first().map_or(0, Vec::len), out_dim * hidden_dim);
        if steps == 0 || intervals == 0 || plan.iter().any(|r| r.len() != intervals) || weights.len() != intervals * ws || bias.is_some_and(|b| b.len() != intervals * out_dim) { return Err(inv("invalid interval bank/plan")); }
        let (mut ow, mut ob) = (vec![0.0_f32; steps * ws], bias.map(|_| vec![0.0_f32; steps * out_dim]));
        for (p, coeffs) in plan.iter().enumerate() {
            for (n, &cf) in coeffs.iter().enumerate().filter(|&(_, &c)| c != 0.0) {
                let c = cf as f32;
                for (d, &s) in ow[p * ws..(p + 1) * ws].iter_mut().zip(&weights[n * ws..(n + 1) * ws]) { *d += c * s; }
                if let (Some(dst), Some(src)) = (ob.as_mut(), bias) { for (d, &s) in dst[p * out_dim..(p + 1) * out_dim].iter_mut().zip(&src[n * out_dim..(n + 1) * out_dim]) { *d += c * s; } }
            }
        }
        Self::new(name, steps, out_dim, hidden_dim, ow, ob)
    }
    pub fn head_params(&self, step_idx: usize) -> Result<(&[f32], Option<&[f32]>)> {
        if step_idx >= self.steps { return Err(inv("step out of range")); }
        let ws = self.out_dim * self.hidden_dim;
        Ok((&self.weights[step_idx * ws..(step_idx + 1) * ws], self.bias.as_deref().map(|b| &b[step_idx * self.out_dim..(step_idx + 1) * self.out_dim])))
    }
    pub fn project_step_host_f32(&self, step_idx: usize, hidden: &[f32], rows: usize) -> Result<Vec<f32>> {
        if hidden.len() != rows * self.hidden_dim { return Err(inv("hidden len mismatch")); }
        let ((w, bias), mut out) = (self.head_params(step_idx)?, vec![0.0_f32; rows * self.out_dim]);
        for r in 0..rows {
            let x = &hidden[r * self.hidden_dim..(r + 1) * self.hidden_dim];
            for o in 0..self.out_dim { out[r * self.out_dim + o] = (bias.map_or(0.0, |b| f64::from(b[o])) + x.iter().zip(&w[o * self.hidden_dim..(o + 1) * self.hidden_dim]).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum::<f64>()) as f32; }
        }
        Ok(out)
    }
    pub fn bind_on_engine(&self, engine: Arc<Engine>) -> Result<BoundPddOutputHeadBank> {
        let to_le = |s: &[f32]| s.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
        let (ws, bs, mut map) = (DimVec::from_slice(&[self.out_dim, self.hidden_dim])?, DimVec::from_slice(&[self.out_dim])?, BTreeMap::new());
        for step in 0..self.steps {
            let (w, b) = self.head_params(step)?;
            map.insert(format!("{}.{step}.weight", self.name), (to_le(w), ws, DType::F32));
            if let Some(bv) = b { map.insert(format!("{}.{step}.bias", self.name), (to_le(bv), bs, DType::F32)); }
        }
        let group = format!("pdd_bank_{}_{}", self.name, NEXT_PDD_BANK_ID.fetch_add(1, Ordering::Relaxed));
        let heads = WeightLoader::from_host_bytes_on_engine(Arc::clone(&engine), map)?.pinned_group(&group, |g| (0..self.steps).map(|step| {
            let p = g.pp(format!("{}.{step}", self.name));
            Ok(Linear { weight: p.tensor_dtype("weight", [self.out_dim, self.hidden_dim], DType::F32)?, bias: if self.bias.is_some() { Some(p.tensor_dtype("bias", [self.out_dim], DType::F32)?) } else { None }, in_features: self.hidden_dim, out_features: self.out_dim, quantizable: false, lora_target: format!("__pdd_bank_{}_{step}", self.name) })
        }).collect())?;
        let token = engine.mark_weight_group(&group);
        Ok(BoundPddOutputHeadBank { name: self.name.clone(), steps: self.steps, out_dim: self.out_dim, hidden_dim: self.hidden_dim, heads, engine, group, token })
    }
}

/// Engine-bound pinned strict-FP32 per-step PDD output head bank.
#[derive(Debug)]
pub struct BoundPddOutputHeadBank {
    pub name: String, pub steps: usize, pub out_dim: usize, pub hidden_dim: usize,
    heads: PinnedModule<Vec<Linear>>, engine: Arc<Engine>, group: String, token: u64,
}
impl Drop for BoundPddOutputHeadBank { fn drop(&mut self) { self.engine.release_weight_group_if_token(&self.group, self.token); } }
impl BoundPddOutputHeadBank {
    pub fn project_step_f32(&self, ctx: &StepCtx, step_idx: usize, hidden_f32: &Tensor) -> Result<Tensor> {
        if ctx.is_capturing() { return Err(ModelError::Execution("BoundPddOutputHeadBank must run outside StepGraph capture".into())); }
        if step_idx >= self.steps { return Err(inv("step out of range")); }
        hidden_f32.validate_live()?;
        if hidden_f32.ndim() == 0 || hidden_f32.dim(-1)? != self.hidden_dim { return Err(inv("PDD head input dim mismatch")); }
        let mut out_shape = hidden_f32.dim_vec();
        out_shape.as_mut_slice()[hidden_f32.ndim() - 1] = self.out_dim;
        self.heads.with_pinned(ctx, |h| ctx.scoped_out(out_shape, DType::F32, |s, out| { let x = to_dtype(s, hidden_f32, DType::F32)?; h[step_idx].forward_into(s, &x, out) })).map_err(ModelError::from)
    }
}

/// Execute one strict-FP32 Flow-Matching Euler update in-place: `latent += dt * pred`.
pub fn pdd_euler_step_f32_in_place(ctx: &StepCtx, latent: &mut Tensor, pred: &Tensor, dt: f32) -> Result<()> {
    if !dt.is_finite() || latent.dtype() != DType::F32 || pred.dtype() != DType::F32 { return Err(inv("requires finite dt and F32 tensors")); }
    ctx.scope(|s| { let mut sc = s.alloc_like(pred)?; copy_into(s, pred, &mut sc)?; scale_in_place(s, &mut sc, dt)?; add_in_place(s, latent, &sc) }).map_err(ModelError::from)
}

/// Host-resident pruned AdaLN modulation tables keyed by `(step_hex, modality_tag)`.
#[derive(Debug, Clone, PartialEq)]
pub struct AdalnPrunedHostTables {
    pub hidden_size: usize, pub rows_per_block: usize, pub rows_norm_out: usize,
    block_index: BTreeMap<(String, u8), usize>, timestep_index: BTreeMap<String, usize>,
    block_tables: Vec<Vec<f32>>, norm_out_table: Vec<f32>,
}
impl AdalnPrunedHostTables {
    pub fn from_tables(hidden_size: usize, rows_per_block: usize, rows_norm_out: usize, block_keys: &[(String, u8)], timestep_keys: &[String], block_tables: Vec<Vec<f32>>, norm_out_table: Vec<f32>) -> Result<Self> {
        if hidden_size == 0 || rows_per_block == 0 || block_keys.is_empty() || timestep_keys.is_empty() { return Err(inv("empty AdaLN dims/keys")); }
        let (mut bi, mut ti) = (BTreeMap::new(), BTreeMap::new());
        for (i, (h, tag)) in block_keys.iter().enumerate() { if bi.insert((canonical_hex_key(h)?, *tag), i).is_some() { return Err(inv("dup block key")); } }
        for (i, h) in timestep_keys.iter().enumerate() { if ti.insert(canonical_hex_key(h)?, i).is_some() { return Err(inv("dup timestep key")); } }
        if block_tables.iter().any(|t| t.len() != block_keys.len() * rows_per_block * hidden_size) || norm_out_table.len() != timestep_keys.len() * rows_norm_out * hidden_size { return Err(inv("AdaLN buffer mismatch")); }
        Ok(Self { hidden_size, rows_per_block, rows_norm_out, block_index: bi, timestep_index: ti, block_tables, norm_out_table })
    }
    pub fn lookup_block_row(&self, block_idx: usize, step_hex: &str, modality_tag: u8) -> Result<&[f32]> {
        let tbl = self.block_tables.get(block_idx).ok_or_else(|| inv("block_idx OOB"))?;
        let &row = self.block_index.get(&(canonical_hex_key(step_hex)?, modality_tag)).ok_or_else(|| inv("AdaLN key missing"))?;
        let st = self.rows_per_block * self.hidden_size;
        Ok(&tbl[row * st..(row + 1) * st])
    }
    pub fn lookup_block_row_f32(&self, block_idx: usize, timestep: f32, modality_tag: u8) -> Result<&[f32]> { self.lookup_block_row(block_idx, &format_f32_hex(timestep)?, modality_tag) }
    pub fn lookup_norm_out_row(&self, step_hex: &str) -> Result<&[f32]> {
        let &row = self.timestep_index.get(&canonical_hex_key(step_hex)?).ok_or_else(|| inv("AdaLN norm_out missing"))?;
        let st = self.rows_norm_out * self.hidden_size;
        Ok(&self.norm_out_table[row * st..(row + 1) * st])
    }
}

/// Memory-bounded FP32 LoRA/PDD delta accumulation: `out += scale * (x @ down^T) @ up^T` in `chunk_rows` tiles.
#[allow(clippy::too_many_arguments)]
pub fn chunked_lora_accumulate_f32(x: &[f32], out: &mut [f32], rows: usize, in_features: usize, out_features: usize, rank: usize, down: &[f32], up: &[f32], scale: f32, chunk_rows: usize) -> Result<()> {
    if chunk_rows == 0 || rank == 0 || in_features == 0 || out_features == 0 || !scale.is_finite()
        || x.len() != rows * in_features || out.len() != rows * out_features || down.len() != rank * in_features || up.len() != out_features * rank { return Err(inv("invalid LoRA dims/shapes")); }
    let (sf64, mut mid, mut start) = (f64::from(scale), vec![0.0_f64; chunk_rows * rank], 0usize);
    while start < rows {
        let count = (rows - start).min(chunk_rows);
        for r in 0..count {
            let xr = &x[(start + r) * in_features..(start + r + 1) * in_features];
            for ri in 0..rank { mid[r * rank + ri] = xr.iter().zip(&down[ri * in_features..(ri + 1) * in_features]).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum::<f64>() * sf64; }
            for (o, slot) in out[(start + r) * out_features..(start + r + 1) * out_features].iter_mut().enumerate() { *slot = (f64::from(*slot) + mid[r * rank..(r + 1) * rank].iter().zip(&up[o * rank..(o + 1) * rank]).map(|(&m, &b)| m * f64::from(b)).sum::<f64>()) as f32; }
        }
        start += count;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use strassen::SmArch;

    #[test]
    fn pdd_hex_plan_heads_euler_adaln_and_chunked_lora() {
        assert_eq!((format_f32_hex(0.0).unwrap(), format_f32_hex(1.0).unwrap()), ("0x0.0p+0".into(), "0x1.0000000000000p+0".into()));
        assert_eq!(parse_f32_hex(&format_f32_hex(0.999_f32).unwrap()).unwrap(), 0.999_f32);
        assert!(format_f32_hex(f32::NAN).is_err() && parse_f32_hex("0x1.0000001p+0").is_err());
        let plan = PddPlan::from_json_bytes(br#"{"pdd_num_steps":4,"pdd_sigmas":[1.0,0.7,0.4,0.1,0.0]}"#).unwrap();
        assert_eq!((plan.steps, plan.block_size, plan.head_index(3).unwrap()), (4, 1, 3));
        assert!(PddPlan::from_json_bytes(br#"{"pdd_num_steps":4,"pdd_sigmas":[1.0,0.0]}"#).is_err());
        let m = pdd_head_plan(12.0, 32, 4).unwrap();
        assert_eq!((m.len(), m[0].len(), PddPlan::from_shift(12.0, 32, 4).unwrap().steps), (8, 32, 8));
        assert!(m.iter().enumerate().all(|(b, r)| (r.iter().sum::<f64>() - 1.0).abs() < 1e-12 && r[..b * 4].iter().all(|&v| v == 0.0)));
        let (w, b) = ([1.0_f32, 2.0, -1.0, 0.5, 0.25, -0.5, 2.0, 1.0, -0.5, 0.5, 1.0, -1.0], [0.1_f32, -0.2, 0.3, 0.4]);
        let (wb, bb): (Vec<u8>, Vec<u8>) = (w.iter().flat_map(|v| v.to_le_bytes()).collect(), b.iter().flat_map(|v| v.to_le_bytes()).collect());
        let hdr = serde_json::to_vec(&serde_json::json!({"w":{"dtype":"F32","shape":[2,2,3],"data_offsets":[0,wb.len()]},"b":{"dtype":"F32","shape":[2,2],"data_offsets":[wb.len(),wb.len()+bb.len()]}})).unwrap();
        let st = [&(hdr.len() as u64).to_le_bytes()[..], &hdr, &wb, &bb].concat();
        let bank = PddOutputHeadBank::from_safetensors_bytes(&st, "w", Some("b")).unwrap();
        assert_eq!(PddOutputHeadBank::collapse_from_intervals("c", &w, Some(&b), &pdd_head_plan(1.0, 2, 2).unwrap(), 2, 3).unwrap().steps, 1);
        let (x, engine) = ([1.0_f32, -0.5, 2.0, 0.25, 0.75, -1.0], Engine::cpu(SmArch::Sm89));
        let (expected, bound, ctx) = (bank.project_step_host_f32(1, &x, 2).unwrap(), bank.bind_on_engine(Arc::clone(&engine)).unwrap(), StepCtx::with_engine(engine, 1 << 20).unwrap());
        let y_t = bound.project_step_f32(&ctx, 1, &ctx.from_host_f32(&x, [2, 3]).unwrap()).unwrap();
        assert!(ctx.to_host_f32(&y_t).unwrap().iter().zip(&expected).all(|(a, b)| (a - b).abs() < 1e-5));
        let mut lat = ctx.from_host_f32(&[1.0_f32, 2.0], [2]).unwrap();
        pdd_euler_step_f32_in_place(&ctx, &mut lat, &ctx.from_host_f32(&[4.0_f32, -2.0], [2]).unwrap(), -0.25).unwrap();
        assert_eq!(ctx.to_host_f32(&lat).unwrap(), vec![0.0, 2.5]);
        let hex = format_f32_hex(0.5).unwrap();
        let adaln = AdalnPrunedHostTables::from_tables(2, 2, 1, &[(hex.clone(), 0)], std::slice::from_ref(&hex), vec![vec![1.0, 2.0, 3.0, 4.0]], vec![9.0, 8.0]).unwrap();
        assert_eq!((adaln.lookup_block_row_f32(0, 0.5, 0).unwrap(), adaln.lookup_norm_out_row(&hex).unwrap()), (&[1.0, 2.0, 3.0, 4.0][..], &[9.0, 8.0][..]));
        assert!(adaln.lookup_block_row(0, &hex, 1).is_err());
        let (mut oc, mut ou, down, up) = (vec![1.0_f32; 4], vec![1.0_f32; 4], [0.5_f32; 6], [-0.25_f32; 4]);
        chunked_lora_accumulate_f32(&x, &mut oc, 2, 3, 2, 2, &down, &up, 0.5, 1).unwrap();
        chunked_lora_accumulate_f32(&x, &mut ou, 2, 3, 2, 2, &down, &up, 0.5, 2).unwrap();
        assert_eq!(oc, ou);
    }
}

//! Native runtime PEFT LoRA adapters for `qwen-lm` (`cr-401`, `cr-418`).
//!
//! Loads PEFT LoRA weights (`lora_A`/`lora_B`, `alpha`/`rank`, `use_rslora`, and Cozy
//! `cozy.model.lora/1` composed views — including `ideogram-ai/ideogram-4-6-magic-prompt-lora@0.1.0`)
//! directly from `.cozytensors` checkpoints or `.safetensors` bytes into Strassen device tensors,
//! applying `out += scale * (x @ A^T) @ B^T` in FP32/BF16 without re-quantizing GGML base weights.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use cozytensors::Checkpoint as CozyCheckpoint;
use serde::Deserialize;
use serde_json::Value as Json;
use strassen::adapter::{LoraTensorRole, parse_lora_key};
use strassen::ctx::StepCtx;
use strassen::nn::{add_in_place, bmm_nt_f32, scale_in_place, to_dtype};
use strassen::tensor::{DType, Tensor};
use strassen::{Error, Result};

use crate::vision::{decode_cozy_float_bytes, decode_gguf_float_bytes};

/// Asset filename stored by Cozy composed adapter views (`cozy.model.lora/1`).
pub const COMPOSED_ADAPTER_GRAPH_ASSET: &str = "model_adapters.json";

const GGML_TO_HF_LAYER: &[(&str, &str)] = &[
    ("attn_q", "self_attn.q_proj"), ("attn_k", "self_attn.k_proj"),
    ("attn_v", "self_attn.v_proj"), ("attn_output", "self_attn.o_proj"),
    ("ffn_gate", "mlp.gate_proj"), ("ffn_up", "mlp.up_proj"), ("ffn_down", "mlp.down_proj"),
    ("attn_qkv", "linear_attn.in_proj_qkv"), ("ssm_in", "linear_attn.in_proj_qkv"),
    ("attn_gate", "linear_attn.in_proj_z"), ("ssm_z", "linear_attn.in_proj_z"),
    ("ssm_out", "linear_attn.out_proj"),
];

/// Canonicalize HF (`model.layers.{i}.self_attn.{q,k,v,o}_proj`, `mlp.{gate,up,down}_proj`),
/// PEFT (`base_model.model.model.language_model.*`), composed (`.base_layer`), and GGML
/// (`blk.{i}.attn_{q,k,v,output}`, `ffn_{gate,up,down}`) target names.
pub fn canonicalize_llm_lora_target_key(raw: &str) -> String {
    let mut s = raw.trim().strip_suffix(".weight").unwrap_or(raw.trim());
    s = s.strip_suffix(".base_layer").unwrap_or(s);
    while let Some(r) = s.strip_prefix("base_model.model.").or_else(|| s.strip_prefix("model.")).or_else(|| s.strip_prefix("language_model.")) { s = r; }
    match s { "token_embd" => return "embed_tokens".into(), "output" => return "lm_head".into(), _ => {} }
    if let Some((idx, tail)) = s.strip_prefix("blk.").and_then(|r| r.split_once('.'))
        && let Some(&(_, hf)) = GGML_TO_HF_LAYER.iter().find(|&&(gg, _)| gg == tail)
    {
        return format!("layers.{idx}.{hf}");
    }
    s.to_owned()
}

/// Map a canonical or HF LLM target key to its GGML (`blk.{i}.*`) equivalent when one exists.
pub fn hf_to_ggml_lora_target_key(raw: &str) -> Option<String> {
    let canon = canonicalize_llm_lora_target_key(raw);
    match canon.as_str() { "embed_tokens" => return Some("token_embd".into()), "lm_head" => return Some("output".into()), _ => {} }
    let (idx, tail) = canon.strip_prefix("layers.")?.split_once('.')?;
    GGML_TO_HF_LAYER.iter().find(|&&(_, hf)| hf == tail).map(|&(gg, _)| format!("blk.{idx}.{gg}"))
}

/// Device-resident low-rank factor pair `(A [rank, in], B [out, rank])` for one projection.
#[derive(Debug, Clone)]
pub struct LlmLoraModule {
    pub lora_a: Tensor, pub lora_b: Tensor, pub rank: usize,
    pub in_features: usize, pub out_features: usize, pub alpha: f32, pub use_rslora: bool, pub scale: f32,
}

impl LlmLoraModule {
    #[allow(clippy::too_many_arguments)]
    pub fn from_host_f32(
        ctx: &StepCtx, a: &[f32], b: &[f32], rank: usize, in_features: usize,
        out_features: usize, alpha: f32, use_rslora: bool, module_strength: f32,
    ) -> Result<Self> {
        if rank == 0 || in_features == 0 || out_features == 0 || !alpha.is_finite() || !module_strength.is_finite()
            || a.len() != rank * in_features || b.len() != out_features * rank
        {
            return Err(Error::Weights("LlmLoraModule invalid dimensions or non-finite scale".into()));
        }
        let denom = if use_rslora { (rank as f64).sqrt() } else { rank as f64 };
        let scale = ((f64::from(alpha) / denom) * f64::from(module_strength)) as f32;
        Ok(Self {
            lora_a: ctx.from_host_f32(a, [rank, in_features])?, lora_b: ctx.from_host_f32(b, [out_features, rank])?,
            rank, in_features, out_features, alpha, use_rslora, scale,
        })
    }
}

#[derive(Deserialize)]
struct ComposedGraph { format: String, #[serde(default)] layers: Vec<ComposedLayer> }
#[derive(Deserialize)]
struct ComposedLayer {
    component: String, target: String, adapter: String, rank: u64, alpha: f64, strength: f64,
    #[serde(default)] dora: bool, #[serde(default)] kron: Option<Json>,
}

/// One loaded runtime PEFT LoRA adapter resident in Strassen device tensors.
#[derive(Debug, Clone)]
pub struct LlmLoraAdapter {
    pub name: String, pub strength: f32, pub use_rslora: bool,
    modules: BTreeMap<String, Vec<LlmLoraModule>>,
}

type FactorSlot = (Option<(Vec<f32>, Vec<usize>)>, Option<(Vec<f32>, Vec<usize>)>, Option<f32>);

trait LoraSource {
    fn header(&self) -> &cozytensors::Header;
    fn components(&self) -> &[cozytensors::format::Component];
    fn component(&self, n: &str) -> Result<&cozytensors::format::Component>;
    fn asset(&self, c: &str, n: &str) -> Result<Vec<u8>>;
    fn tensor(&self, c: &str, k: &str) -> Result<&cozytensors::format::Tensor>;
    fn read(&self, c: &str, k: &str) -> Result<Vec<u8>>;
}
macro_rules! impl_lora_source { ($ty:ty) => { impl LoraSource for $ty {
    fn header(&self) -> &cozytensors::Header { self.header() }
    fn components(&self) -> &[cozytensors::format::Component] { self.components() }
    fn component(&self, n: &str) -> Result<&cozytensors::format::Component> { self.component(n).map_err(|e| Error::Weights(format!("LoRA missing `{n}`: {e}"))) }
    fn asset(&self, c: &str, n: &str) -> Result<Vec<u8>> { self.asset(c, n).map_err(|e| Error::Weights(e.to_string())) }
    fn tensor(&self, c: &str, k: &str) -> Result<&cozytensors::format::Tensor> { self.tensor(c, k).map_err(|e| Error::Weights(e.to_string())) }
    fn read(&self, c: &str, k: &str) -> Result<Vec<u8>> { self.read(c, k).map_err(|e| Error::Weights(format!("read LoRA `{k}`: {e}"))) }
}};}
impl_lora_source!(CozyCheckpoint);
impl_lora_source!(tensorfs::store::Checkpoint);

impl LlmLoraAdapter {
    /// Load a PEFT LoRA adapter from `.cozytensors` (standalone PEFT or `cozy.model.lora/1` composed view).
    pub fn from_cozytensors(ctx: &StepCtx, ck: &CozyCheckpoint, comp_name: Option<&str>, strength: f32) -> Result<Self> { Self::from_source(ctx, ck, comp_name, strength) }
    /// Load a PEFT LoRA adapter from a `tensorfs` checkpoint (standalone PEFT or composed view).
    pub fn from_tensorfs_checkpoint(ctx: &StepCtx, ck: &tensorfs::store::Checkpoint, comp_name: Option<&str>, strength: f32) -> Result<Self> { Self::from_source(ctx, ck, comp_name, strength) }

    fn from_source(ctx: &StepCtx, ck: &dyn LoraSource, comp_name: Option<&str>, strength: f32) -> Result<Self> {
        let comp = if let Some(n) = comp_name { ck.component(n)? } else {
            ck.header().component("model").or_else(|| ck.header().component("lora"))
                .or_else(|| ck.header().component("prompt_upsampler")).or_else(|| ck.components().first())
                .ok_or_else(|| Error::Weights("LoRA checkpoint has no components".into()))?
        };
        if comp.assets.contains_key(COMPOSED_ADAPTER_GRAPH_ASSET) { return Self::from_composed_cozytensors(ctx, ck, &comp.name, strength); }
        let aj = ["adapter_config.json".into(), format!("{}/adapter_config.json", comp.name)].into_iter()
            .find_map(|k| ck.asset(&comp.name, &k).ok()).and_then(|b| serde_json::from_slice::<Json>(&b).ok());
        let alpha = comp.config.get("lora_alpha").and_then(Json::as_f64).or_else(|| aj.as_ref()?.get("lora_alpha")?.as_f64()).map(|v| v as f32);
        let rslora = comp.config.get("use_rslora").and_then(Json::as_bool).or_else(|| aj.as_ref()?.get("use_rslora")?.as_bool()).unwrap_or(false);
        let mut pairs = BTreeMap::<String, FactorSlot>::new();
        for t in &comp.tensors {
            let Some(p) = parse_lora_key(&t.key) else { continue };
            let b = ck.read(&comp.name, &t.key)?;
            record_factor(&mut pairs, canonicalize_llm_lora_target_key(&p.target_module), p.role, decode_cozy_float_bytes(&t.dtype, &b, &t.key)?, t.shape.iter().map(|&d| d as usize).collect());
        }
        build_adapter_from_pairs(ctx, comp.name.clone(), pairs, alpha, rslora, strength)
    }

    fn from_composed_cozytensors(ctx: &StepCtx, ck: &dyn LoraSource, comp_name: &str, strength: f32) -> Result<Self> {
        let graph: ComposedGraph = serde_json::from_slice(&ck.asset(comp_name, COMPOSED_ADAPTER_GRAPH_ASSET)?)
            .map_err(|e| Error::Weights(format!("parse `{COMPOSED_ADAPTER_GRAPH_ASSET}`: {e}")))?;
        if graph.format != "cozy.model.lora/1" { return Err(Error::Weights(format!("unsupported format `{}`", graph.format))); }
        let mut modules: BTreeMap<String, Vec<LlmLoraModule>> = BTreeMap::new();
        for l in graph.layers.into_iter().filter(|l| l.component == comp_name) {
            if l.dora || l.kron.is_some() { return Err(Error::Unsupported(format!("DoRA/LoKr unsupported for `{}`", l.target))); }
            let (ak, bk) = (format!("{}.lora_A.{}.weight", l.target, l.adapter), format!("{}.lora_B.{}.weight", l.target, l.adapter));
            let (at, bt) = (ck.tensor(comp_name, &ak)?, ck.tensor(comp_name, &bk)?);
            if at.shape.len() != 2 || bt.shape.len() != 2 || at.shape[0] != l.rank || bt.shape[1] != l.rank { return Err(Error::Weights(format!("invalid composed LoRA shapes for `{}`", l.target))); }
            let av = decode_cozy_float_bytes(&at.dtype, &ck.read(comp_name, &ak)?, &ak)?;
            let bv = decode_cozy_float_bytes(&bt.dtype, &ck.read(comp_name, &bk)?, &bk)?;
            let m = LlmLoraModule::from_host_f32(ctx, &av, &bv, l.rank as usize, at.shape[1] as usize, bt.shape[0] as usize, l.alpha as f32, false, l.strength as f32)?;
            modules.entry(canonicalize_llm_lora_target_key(&l.target)).or_default().push(m);
        }
        if modules.is_empty() { return Err(Error::Weights("composed adapter view contains zero LoRA layers".into())); }
        Ok(Self { name: comp_name.to_owned(), strength, use_rslora: false, modules })
    }

    /// Load a PEFT LoRA adapter directly from raw `.safetensors` bytes into Strassen tensors.
    pub fn from_safetensors_bytes(ctx: &StepCtx, name: impl Into<String>, bytes: &[u8], default_alpha: Option<f32>, use_rslora: bool, strength: f32) -> Result<Self> {
        if bytes.len() < 8 { return Err(Error::Weights("safetensors buffer truncated".into())); }
        let start = 8usize.checked_add(u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize).filter(|&e| e <= bytes.len()).ok_or_else(|| Error::Weights("safetensors header OOB".into()))?;
        let hdr: serde_json::Map<String, Json> = serde_json::from_slice(&bytes[8..start]).map_err(|e| Error::Weights(format!("safetensors JSON: {e}")))?;
        let (data, mut pairs) = (&bytes[start..], BTreeMap::<String, FactorSlot>::new());
        for (k, meta) in hdr {
            if k == "__metadata__" { continue; }
            let Some(p) = parse_lora_key(&k) else { continue };
            let ty = match meta.get("dtype").and_then(Json::as_str) { Some("F32") => 0, Some("F16") => 1, Some("BF16") => 30, o => return Err(Error::Weights(format!("unsupported dtype `{o:?}` for `{k}`"))) };
            let shape: Vec<usize> = meta.get("shape").and_then(Json::as_array).ok_or_else(|| Error::Weights(format!("`{k}` missing shape")))?
                .iter().map(|v| v.as_u64().map(|n| n as usize).ok_or_else(|| Error::Weights("bad shape".into()))).collect::<Result<_>>()?;
            let offs = meta.get("data_offsets").and_then(Json::as_array).filter(|a| a.len() == 2).ok_or_else(|| Error::Weights(format!("`{k}` missing data_offsets")))?;
            let (s, e) = (offs[0].as_u64().unwrap_or(u64::MAX) as usize, offs[1].as_u64().unwrap_or(u64::MAX) as usize);
            if s > e || e > data.len() { return Err(Error::Weights(format!("`{k}` offsets OOB"))); }
            record_factor(&mut pairs, canonicalize_llm_lora_target_key(&p.target_module), p.role, decode_gguf_float_bytes(ty, &data[s..e], &k)?, shape);
        }
        build_adapter_from_pairs(ctx, name.into(), pairs, default_alpha, use_rslora, strength)
    }

    pub fn has_target(&self, target_key: &str) -> bool { self.modules.contains_key(&canonicalize_llm_lora_target_key(target_key)) }
    pub fn total_modules(&self) -> usize { self.modules.values().map(Vec::len).sum() }
}

fn record_factor(pairs: &mut BTreeMap<String, FactorSlot>, canon: String, role: LoraTensorRole, vals: Vec<f32>, shape: Vec<usize>) {
    let slot = pairs.entry(canon).or_default();
    match role { LoraTensorRole::Down => slot.0 = Some((vals, shape)), LoraTensorRole::Up => slot.1 = Some((vals, shape)), LoraTensorRole::Alpha => slot.2 = vals.first().copied(), _ => {} }
}

fn build_adapter_from_pairs(ctx: &StepCtx, name: String, pairs: BTreeMap<String, FactorSlot>, default_alpha: Option<f32>, use_rslora: bool, strength: f32) -> Result<LlmLoraAdapter> {
    let mut modules: BTreeMap<String, Vec<LlmLoraModule>> = BTreeMap::new();
    for (canon, (a_opt, b_opt, alpha_opt)) in pairs {
        let (av, as_) = a_opt.ok_or_else(|| Error::Weights(format!("LoRA `{canon}` missing lora_A")))?;
        let (bv, bs) = b_opt.ok_or_else(|| Error::Weights(format!("LoRA `{canon}` missing lora_B")))?;
        if as_.len() != 2 || bs.len() != 2 || as_[0] != bs[1] { return Err(Error::Weights(format!("LoRA `{canon}` bad shapes A={as_:?} B={bs:?}"))); }
        let alpha = alpha_opt.or(default_alpha).unwrap_or(as_[0] as f32);
        modules.entry(canon).or_default().push(LlmLoraModule::from_host_f32(ctx, &av, &bv, as_[0], as_[1], bs[0], alpha, use_rslora, 1.0)?);
    }
    if modules.is_empty() { return Err(Error::Weights(format!("LoRA `{name}` has zero lora_A/lora_B pairs"))); }
    Ok(LlmLoraAdapter { name, strength, use_rslora, modules })
}

/// Active runtime [`LlmLoraAdapter`] collection applied dynamically to LLM/VLM projections.
#[derive(Debug, Clone, Default)]
pub struct LlmLoraSet { adapters: Vec<LlmLoraAdapter> }

impl LlmLoraSet {
    pub fn new() -> Self { Self::default() }
    pub fn with_adapter(mut self, adapter: LlmLoraAdapter) -> Self { self.adapters.push(adapter); self }
    pub fn push(&mut self, adapter: LlmLoraAdapter) { self.adapters.push(adapter); }
    pub fn is_empty(&self) -> bool { self.adapters.is_empty() }
    pub fn len(&self) -> usize { self.adapters.len() }
    pub fn has_target(&self, target_key: &str) -> bool { self.adapters.iter().any(|a| a.has_target(target_key)) }

    /// Apply all matching LoRA deltas in-place: `out += sum_i (scale_i * (x @ A_i^T) @ B_i^T)`.
    pub fn apply_delta(&self, ctx: &StepCtx, target_key: &str, x: &Tensor, out: &mut Tensor) -> Result<bool> {
        let canon = canonicalize_llm_lora_target_key(target_key);
        let matches: Vec<(f32, &LlmLoraModule)> = self.adapters.iter()
            .filter_map(|a| a.modules.get(&canon).map(|ms| ms.iter().map(move |m| (a.strength, m)))).flatten().collect();
        if matches.is_empty() { return Ok(false); }
        if x.ndim() < 2 || x.ndim() != out.ndim() || x.shape()[..x.ndim() - 1] != out.shape()[..out.ndim() - 1] {
            return Err(Error::Config(format!("LlmLoraSet::apply_delta shape mismatch: x={:?}, out={:?}", x.shape(), out.shape())));
        }
        let (in_f, out_f, rows, out_shape, out_dtype) = (x.dim(-1)?, out.dim(-1)?, x.numel() / x.dim(-1)?.max(1), out.shape().to_vec(), out.dtype());
        ctx.scope(|s| {
            let x_f32 = if x.dtype() == DType::F32 { x.clone() } else { to_dtype(s, x, DType::F32)? };
            let x_2d = x_f32.view([rows, in_f])?;
            let mut acc: Option<Tensor> = None;
            for (strength, m) in matches {
                if m.in_features != in_f || m.out_features != out_f {
                    return Err(Error::Config(format!("LlmLoraSet `{canon}` dim mismatch: ({}->{}) vs ({in_f}->{out_f})", m.in_features, m.out_features)));
                }
                let eff = m.scale * strength;
                if eff == 0.0 { continue; }
                let mut delta = bmm_nt_f32(s, &bmm_nt_f32(s, &x_2d, &m.lora_a)?, &m.lora_b)?;
                scale_in_place(s, &mut delta, eff)?;
                match &mut acc { Some(a) => add_in_place(s, a, &delta)?, None => acc = Some(delta) }
            }
            if let Some(d2) = acc {
                let ds = d2.view(out_shape)?;
                let dc = if out_dtype == DType::F32 { ds } else { to_dtype(s, &ds, out_dtype)? };
                add_in_place(s, out, &dc)?;
            }
            Ok(true)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cozytensors::format::Config;
    use strassen::engine::Engine;
    use strassen::SmArch;
    use crate::vision::write_test_cozy_folder;

    fn build_safetensors(tensors: &[(&str, Vec<usize>, &[f32])]) -> Vec<u8> {
        let (mut hdr, mut data) = (serde_json::Map::new(), Vec::new());
        for (k, shape, vals) in tensors {
            let s = data.len();
            for &v in *vals { data.extend_from_slice(&v.to_le_bytes()); }
            hdr.insert((*k).into(), serde_json::json!({ "dtype": "F32", "shape": shape, "data_offsets": [s, data.len()] }));
        }
        let hb = serde_json::to_vec(&hdr).unwrap();
        let mut out = (hb.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(&hb);
        out.extend_from_slice(&data);
        out
    }

    #[test]
    fn hf_ggml_key_mapping_covers_ideogram_46_magic_prompt_targets() {
        for (hf, gg) in [
            ("base_model.model.model.language_model.layers.3.self_attn.q_proj.base_layer.weight", "blk.3.attn_q.weight"),
            ("model.layers.3.self_attn.k_proj", "blk.3.attn_k"), ("model.layers.3.self_attn.v_proj.weight", "blk.3.attn_v"),
            ("model.layers.3.self_attn.o_proj", "blk.3.attn_output"), ("model.layers.3.mlp.gate_proj", "blk.3.ffn_gate"),
            ("model.layers.3.mlp.up_proj", "blk.3.ffn_up"), ("model.layers.3.mlp.down_proj", "blk.3.ffn_down"),
        ] {
            assert_eq!(canonicalize_llm_lora_target_key(hf), canonicalize_llm_lora_target_key(gg));
            assert_eq!(hf_to_ggml_lora_target_key(hf).as_deref(), Some(gg.trim_end_matches(".weight")));
        }
    }

    #[test]
    fn apply_delta_matches_explicit_math_standard_rslora_and_cozytensors_views() {
        let ctx = StepCtx::with_engine(Engine::cpu(SmArch::Sm89), 4 * 1024 * 1024).unwrap();
        let (rows, in_f, rank, out_f) = (2, 4, 4, 3);
        let (x_vals, base) = ([0.5, -1.0, 2.0, 0.25, -0.75, 1.5, -0.5, 1.0], [1.0, -2.0, 0.5, 0.25, 1.5, -0.5]);
        let a_vals: Vec<f32> = (0..rank * in_f).map(|i| ((i as f32) - 7.0) * 0.1).collect();
        let b_vals: Vec<f32> = (0..out_f * rank).map(|i| ((i as f32) - 5.0) * 0.15).collect();
        for (rslora, alpha, scale) in [(false, 8.0_f32, 2.0_f32), (true, 8.0_f32, 4.0_f32)] {
            let st = build_safetensors(&[
                ("base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight", vec![rank, in_f], &a_vals),
                ("base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight", vec![out_f, rank], &b_vals),
            ]);
            let set = LlmLoraSet::new().with_adapter(LlmLoraAdapter::from_safetensors_bytes(&ctx, "magic", &st, Some(alpha), rslora, 1.0).unwrap());
            let mut ref_d = vec![0.0_f32; rows * out_f];
            for m in 0..rows {
                let xa: Vec<f32> = (0..rank).map(|k| (0..in_f).map(|i| x_vals[m * in_f + i] * a_vals[k * in_f + i]).sum()).collect();
                for o in 0..out_f { ref_d[m * out_f + o] = scale * (0..rank).map(|k| xa[k] * b_vals[o * rank + k]).sum::<f32>(); }
            }
            let x_t = ctx.from_host_f32(&x_vals, [rows, in_f]).unwrap();
            let mut out_f32 = ctx.from_host_f32(&base, [rows, out_f]).unwrap();
            assert!(set.apply_delta(&ctx, "blk.0.attn_q", &x_t, &mut out_f32).unwrap());
            for (g, (b0, d)) in ctx.to_host_f32(&out_f32).unwrap().into_iter().zip(base.iter().zip(&ref_d)) { assert!((g - (b0 + d)).abs() < 1e-5); }
            let x_bf = to_dtype(&ctx, &x_t.view([1, rows, in_f]).unwrap(), DType::Bf16).unwrap();
            let mut out_bf = to_dtype(&ctx, &ctx.from_host_f32(&base, [1, rows, out_f]).unwrap(), DType::Bf16).unwrap();
            assert!(set.apply_delta(&ctx, "model.layers.0.self_attn.q_proj", &x_bf, &mut out_bf).unwrap());
            for (g, (b0, d)) in ctx.to_host_f32(&out_bf).unwrap().into_iter().zip(base.iter().zip(&ref_d)) { assert!((g - (b0 + d)).abs() < 5e-2); }
            assert!(!set.apply_delta(&ctx, "blk.1.attn_q", &x_t, &mut out_f32).unwrap());
        }
        let mut peft_cfg = Config::new();
        peft_cfg.insert("lora_alpha".into(), serde_json::json!(4.0));
        peft_cfg.insert("use_rslora".into(), serde_json::json!(true));
        let (d1, ck1) = write_test_cozy_folder("lora_peft", peft_cfg, &[
            ("model.layers.0.mlp.down_proj.lora_A.weight", vec![4, 2], &[1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
            ("model.layers.0.mlp.down_proj.lora_B.weight", vec![2, 4], &[0.5, -0.5, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0]),
        ], &[]);
        let adp1 = LlmLoraAdapter::from_cozytensors(&ctx, &ck1, Some("model"), 1.0).unwrap();
        assert!(adp1.use_rslora && adp1.has_target("blk.0.ffn_down"));
        let graph = serde_json::to_vec(&serde_json::json!({
            "format": "cozy.model.lora/1",
            "layers": [{ "component": "model", "target": "model.layers.0.mlp.down_proj", "adapter": "magic", "rank": 2, "alpha": 4.0, "strength": 0.5 }]
        })).unwrap();
        let (d2, ck2) = write_test_cozy_folder("lora_comp", Config::new(), &[
            ("model.layers.0.mlp.down_proj.lora_A.magic.weight", vec![2, 2], &[1.0, 0.0, 0.0, 1.0]),
            ("model.layers.0.mlp.down_proj.lora_B.magic.weight", vec![2, 2], &[0.5, -0.5, 1.0, 2.0]),
        ], &[(COMPOSED_ADAPTER_GRAPH_ASSET, &graph)]);
        let set = LlmLoraSet::new().with_adapter(LlmLoraAdapter::from_cozytensors(&ctx, &ck2, Some("model"), 1.0).unwrap());
        let (x, mut out) = (ctx.from_host_f32(&[2.0, -4.0], [1, 2]).unwrap(), ctx.from_host_f32(&[0.0, 0.0], [1, 2]).unwrap());
        assert!(set.apply_delta(&ctx, "blk.0.ffn_down", &x, &mut out).unwrap());
        let got = ctx.to_host_f32(&out).unwrap();
        assert!((got[0] - 3.0).abs() < 1e-5 && (got[1] - (-6.0)).abs() < 1e-5);
        let _ = (std::fs::remove_dir_all(&d1), std::fs::remove_dir_all(&d2));
    }
}

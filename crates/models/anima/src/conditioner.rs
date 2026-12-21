//! Executable `AnimaTextConditioner` (118-tensor LLM adapter) authored directly on
//! `strassen::author::Net` + `strassen::exec::CudaExecBackend` + `OomStepDownRunner`.
//!
//! Maps Qwen3-0.6B `FinalNorm` hidden states (`[1, S_src, 1024]`) and T5 Unigram token IDs
//! (`[S_t5]`) into Cosmos text conditioning embeddings (`[1, max(S_t5, 512), 1024]`):
//! 1. Gather `embed[t5_input_ids]` (`32128 × 1024`) on host → `[1, S_t5, target_dim]`.
//! 2. Optional `in_proj` when `model_dim != target_dim` (identity on Anima Base 1.0).
//! 3. 1D SplitHalf RoPE (`dim = head_dim = 64, theta = 10000`) for BOTH `pos_t` (`0..S_t5`,
//!    applied to self-attn Q/K and cross-attn Q) and `pos_s` (`0..S_src`, applied to cross-attn K).
//! 4. 6 `AnimaTextConditionerBlock` layers: pre-norm self-attn + pre-norm cross-attn (both with
//!    per-head `RMSNorm(eps=1e-6)` QK norm + SplitHalf RoPE) + pre-norm MLP (`1024 -> 4096 ->
//!    1024`, bias=True, exact `GeluErf`).
//! 5. `out_proj` (`bias=True`) + `RMSNorm(target_dim, eps=1e-6)`.
//! 6. Right zero-pad along sequence dim to `max(S_t5, min_sequence_length)` (`>= 512`).

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, RwLock};

use strassen::DType;
use strassen::adapter::LoraSet;
use strassen::author::{
    AuthorResult, MemoryWeightResolver, Net, Value, WeightResolver, WeightSlot, decode_f32_slice,
    encode_f32_slice,
};
use strassen::engine::Engine;
use strassen::exec::{
    AttentionMask, AttentionParams, CudaExecBackend, ExecBackend, HardwareBudget,
    LiveBackendConfig, OomStepDownRunner, OpGraph, OpKind, PlanLadder, TensorDesc,
    WeightByteSource, compile_plan_ladder,
};
use strassen::models::ExpectedTensor;
use strassen::{Error, Result};
use tensorfs::format::Dtype as CozyDtype;
use tensorfs::store::Checkpoint;

use crate::config::{ANIMA_CONDITIONER_COMPONENT, AnimaTextConditionerConfig};
use crate::model::{
    AnimaWeightSource, ManifestProbeResolver, build_component_weight_source, default_hw_budget,
    encoding_for_dtype, map_author_err, map_exec_err, map_plan_err, synthetic_tensor_values,
};

// ============================================================================
// 1D SplitHalf RoPE & Pure `strassen::author::Net` Conditioner Forward
// ============================================================================

/// Compute exact 1D SplitHalf RoPE `(cos, sin)` FP32 arrays (`[seq_len, head_dim / 2]`).
pub fn compute_1d_rope_cos_sin_f32(
    seq_len: usize,
    head_dim: usize,
    theta: f64,
) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let inv_freq: Vec<f64> = (0..half)
        .map(|i| 1.0 / theta.powf((2 * i) as f64 / (head_dim as f64)))
        .collect();
    let mut cos = Vec::with_capacity(seq_len * half);
    let mut sin = Vec::with_capacity(seq_len * half);
    for pos in 0..seq_len {
        let p = pos as f64;
        for &freq in &inv_freq {
            let angle = p * freq;
            cos.push(angle.cos() as f32);
            sin.push(angle.sin() as f32);
        }
    }
    (cos, sin)
}

fn encode_1d_rope_f32(seq_len: usize, head_dim: usize, theta: f64) -> Result<(Vec<u8>, Vec<u8>)> {
    let (cos, sin) = compute_1d_rope_cos_sin_f32(seq_len, head_dim, theta);
    Ok((
        encode_f32_slice(&cos, DType::F32).map_err(map_author_err)?,
        encode_f32_slice(&sin, DType::F32).map_err(map_author_err)?,
    ))
}

fn cond_norm<'p>(
    net: &Net<'p>,
    name: &str,
    x: Value<'p>,
    eps: f32,
    use_layer_norm: bool,
) -> AuthorResult<Value<'p>> {
    if use_layer_norm {
        net.layer_norm(name, x, eps, true)
    } else {
        net.rms_norm_weighted(name, x, eps)
    }
}

#[allow(clippy::too_many_arguments)]
fn conditioner_block<'p>(
    blk: &Net<'p>,
    mut hidden: Value<'p>,
    source: Value<'p>,
    cos_t: Value<'p>,
    sin_t: Value<'p>,
    cos_s: Value<'p>,
    sin_s: Value<'p>,
    cfg: &AnimaTextConditionerConfig,
) -> AuthorResult<Value<'p>> {
    let s_t5 = blk.shape(hidden)?[1];
    let s_src = blk.shape(source)?[1];
    let (md, heads, hd, mlp_h, eps) = (
        cfg.model_dim,
        cfg.num_attention_heads,
        cfg.head_dim(),
        cfg.mlp_hidden_dim(),
        cfg.rms_norm_eps,
    );

    if cfg.use_self_attention {
        let h_norm = cond_norm(blk, "norm_self_attn", hidden, eps, cfg.use_layer_norm)?;
        let sa = blk.sub("self_attn");
        let q = sa.reshape(sa.linear("q_proj", h_norm, md)?, [1, s_t5, heads, hd])?;
        let k = sa.reshape(sa.linear("k_proj", h_norm, md)?, [1, s_t5, heads, hd])?;
        let v = sa.reshape(sa.linear("v_proj", h_norm, md)?, [1, s_t5, heads, hd])?;
        let (q, k) = sa.qk_norm_rope_named(q, k, cos_t, sin_t, "q_norm", "k_norm", eps, false)?;
        let out = sa.attention(
            q,
            k,
            v,
            AttentionParams {
                heads,
                kv_heads: heads,
                head_dim: hd,
                mask: AttentionMask::Dense,
                scale: None,
            },
        )?;
        let delta = sa.linear("o_proj", sa.reshape(out, [1, s_t5, md])?, md)?;
        hidden = blk.add(hidden, delta)?;
    }

    {
        let h_norm = cond_norm(blk, "norm_cross_attn", hidden, eps, cfg.use_layer_norm)?;
        let ca = blk.sub("cross_attn");
        let q = ca.reshape(ca.linear("q_proj", h_norm, md)?, [1, s_t5, heads, hd])?;
        let k = ca.reshape(ca.linear("k_proj", source, md)?, [1, s_src, heads, hd])?;
        let v = ca.reshape(ca.linear("v_proj", source, md)?, [1, s_src, heads, hd])?;
        let q = ca.rope(
            ca.rms_norm_weighted("q_norm", q, eps)?,
            cos_t,
            sin_t,
            false,
            cfg.rope_theta as f32,
        )?;
        let k = ca.rope(
            ca.rms_norm_weighted("k_norm", k, eps)?,
            cos_s,
            sin_s,
            false,
            cfg.rope_theta as f32,
        )?;
        let out = ca.attention(
            q,
            k,
            v,
            AttentionParams {
                heads,
                kv_heads: heads,
                head_dim: hd,
                mask: AttentionMask::Dense,
                scale: None,
            },
        )?;
        let delta = ca.linear("o_proj", ca.reshape(out, [1, s_t5, md])?, md)?;
        hidden = blk.add(hidden, delta)?;
    }

    {
        let h_norm = cond_norm(blk, "norm_mlp", hidden, eps, cfg.use_layer_norm)?;
        let mlp = blk.sub("mlp");
        let up = mlp.linear_bias("0", h_norm, mlp_h)?;
        let act = mlp.gelu_erf(up)?;
        let delta = mlp.linear_bias("2", act, md)?;
        hidden = blk.add(hidden, delta)?;
    }

    Ok(hidden)
}

/// Complete `AnimaTextConditioner` forward on `strassen::author::Net` (post-embedding gather,
/// pre-right-zero-pad).
#[allow(clippy::too_many_arguments)]
pub fn anima_conditioner_forward<'p>(
    net: &Net<'p>,
    cfg: &AnimaTextConditionerConfig,
    embedded: Value<'p>,
    source_hidden: Value<'p>,
    cos_t: Value<'p>,
    sin_t: Value<'p>,
    cos_s: Value<'p>,
    sin_s: Value<'p>,
) -> AuthorResult<Value<'p>> {
    let mut h = if cfg.model_dim != cfg.target_dim {
        net.linear_bias("in_proj", embedded, cfg.model_dim)?
    } else {
        embedded
    };
    for idx in 0..cfg.num_layers {
        h = net.block(idx, "blocks", |blk| {
            conditioner_block(blk, h, source_hidden, cos_t, sin_t, cos_s, sin_s, cfg)
        })?;
    }
    let proj = net.linear_bias("out_proj", h, cfg.target_dim)?;
    net.rms_norm_weighted("norm", proj, cfg.rms_norm_eps)
}

/// Record [`anima_conditioner_forward`] into an immutable [`OpGraph`].
pub fn record_anima_conditioner_graph(
    cfg: &AnimaTextConditionerConfig,
    s_t5: usize,
    s_src: usize,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let half_hd = cfg.head_dim() / 2;
    let descs = [
        ("embedded", TensorDesc::contiguous(vec![1, s_t5, cfg.target_dim], dtype)),
        ("source_hidden", TensorDesc::contiguous(vec![1, s_src, cfg.source_dim], dtype)),
        ("cos_t", TensorDesc::contiguous(vec![s_t5, half_hd], DType::F32)),
        ("sin_t", TensorDesc::contiguous(vec![s_t5, half_hd], DType::F32)),
        ("cos_s", TensorDesc::contiguous(vec![s_src, half_hd], DType::F32)),
        ("sin_s", TensorDesc::contiguous(vec![s_src, half_hd], DType::F32)),
    ];
    Net::record(&descs, resolver, |net, ins| {
        anima_conditioner_forward(net, cfg, ins[0], ins[1], ins[2], ins[3], ins[4], ins[5])
    })
}

/// Derive the exact 118-tensor manifest directly from `embed.weight` + ONE recording of
/// [`anima_conditioner_forward`].
pub fn derive_conditioner_manifest_from_author_forward(
    cfg: &AnimaTextConditionerConfig,
) -> Result<Vec<ExpectedTensor>> {
    cfg.validate()?;
    let graph = record_anima_conditioner_graph(cfg, 1, 1, DType::Bf16, &ManifestProbeResolver)
        .map_err(|e| Error::Config(e.to_string()))?;

    let (mut shapes, mut keys, mut seen) = (BTreeMap::new(), Vec::new(), BTreeSet::new());
    let mut record = |key: &str, shape: Vec<u64>| {
        if seen.insert(key.to_owned()) {
            keys.push(key.to_owned());
            shapes.insert(key.to_owned(), shape);
        }
    };
    record(
        "embed.weight",
        vec![cfg.target_vocab_size as u64, cfg.target_dim as u64],
    );
    for node in &graph.nodes {
        match &node.op {
            OpKind::Linear {
                in_features,
                out_features,
                weight,
                bias,
            } => {
                record(&weight.key, vec![*out_features as u64, *in_features as u64]);
                if let Some(b) = bias {
                    record(&b.key, vec![*out_features as u64]);
                }
            }
            OpKind::RmsNorm {
                weight: Some(w), ..
            } => {
                let dim = graph
                    .value_desc(node.inputs[0])
                    .and_then(|d| d.shape.last().copied())
                    .unwrap_or(0);
                record(&w.key, vec![dim as u64]);
            }
            OpKind::LayerNorm { weight, bias, .. } => {
                let dim = graph
                    .value_desc(node.inputs[0])
                    .and_then(|d| d.shape.last().copied())
                    .unwrap_or(0);
                if let Some(w) = weight {
                    record(&w.key, vec![dim as u64]);
                }
                if let Some(b) = bias {
                    record(&b.key, vec![dim as u64]);
                }
            }
            OpKind::QkNormRope {
                head_dim,
                q_weight,
                k_weight,
                ..
            } => {
                record(&q_weight.key, vec![*head_dim as u64]);
                record(&k_weight.key, vec![*head_dim as u64]);
            }
            _ => {}
        }
    }

    Ok(keys
        .into_iter()
        .map(|key| ExpectedTensor {
            shape: shapes.remove(&key).expect("shape recorded"),
            quantizable: false,
            optional: false,
            key,
        })
        .collect())
}

// ============================================================================
// Executable `AnimaTextConditioner` Backed by `CudaExecBackend`
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct CondPlanKey {
    s_t5: usize,
    s_src: usize,
    dtype: DType,
    usable_vram_bytes: u64,
    vram_cap_bytes: Option<u64>,
}

/// Executable `AnimaTextConditioner` (118 canonical tensors) backed by `strassen::author::Net` +
/// `CudaExecBackend` + `OomStepDownRunner`.
///
/// Field declaration order ensures `backend` drops BEFORE `engine`.
pub struct AnimaTextConditioner {
    pub config: AnimaTextConditionerConfig,
    pub activation_dtype: DType,
    embed_bytes: Vec<u8>,
    embed_dtype: DType,
    resolver: MemoryWeightResolver,
    backend: CudaExecBackend,
    loras: Arc<RwLock<Arc<LoraSet>>>,
    plan_cache: HashMap<CondPlanKey, (OpGraph, PlanLadder)>,
    hw_budget: HardwareBudget,
    engine: Arc<Engine>,
}

impl AnimaTextConditioner {
    pub fn from_checkpoint(
        engine: Arc<Engine>,
        checkpoint: Arc<Checkpoint>,
        loras: Arc<RwLock<Arc<LoraSet>>>,
        hw_budget: HardwareBudget,
    ) -> Result<Self> {
        let comp = checkpoint
            .component(ANIMA_CONDITIONER_COMPONENT)
            .map_err(|e| Error::Config(format!("checkpoint missing `text_conditioner`: {e}")))?;
        let cfg = AnimaTextConditionerConfig::from_component(comp)?;
        let embed_t = checkpoint
            .tensor(ANIMA_CONDITIONER_COMPONENT, "embed.weight")
            .map_err(|e| Error::Config(format!("text_conditioner missing `embed.weight`: {e}")))?;
        let embed_dtype = match &embed_t.dtype {
            CozyDtype::BF16 => DType::Bf16,
            CozyDtype::F16 => DType::Fp16,
            CozyDtype::F32 => DType::F32,
            other => {
                return Err(Error::Config(format!(
                    "unsupported text_conditioner embed.weight dtype {other:?}"
                )));
            }
        };
        let embed_bytes = checkpoint
            .read(ANIMA_CONDITIONER_COMPONENT, "embed.weight")
            .map_err(|e| Error::Config(format!("read text_conditioner.embed.weight: {e}")))?;

        let (resolver, source) = build_component_weight_source(
            checkpoint,
            ANIMA_CONDITIONER_COMPONENT,
            Arc::clone(&loras),
        )?;
        let mut backend = CudaExecBackend::with_config(
            Arc::clone(&engine),
            LiveBackendConfig {
                enable_cuda_graphs: false,
                oom_limit_bytes: None,
            },
        );
        backend.bind_weight_source(source);
        Ok(Self {
            config: cfg,
            activation_dtype: DType::Bf16,
            embed_bytes,
            embed_dtype,
            resolver,
            backend,
            loras,
            plan_cache: HashMap::new(),
            hw_budget,
            engine,
        })
    }

    /// Strict host-bytes-map loader (zero synthetic fallback) for parity & bijection testing.
    pub fn from_bytes_map(
        engine: Arc<Engine>,
        config: AnimaTextConditionerConfig,
        map: BTreeMap<String, Vec<u8>>,
        weight_dtype: DType,
        loras: Arc<RwLock<Arc<LoraSet>>>,
    ) -> Result<Self> {
        config.validate()?;
        let expected = derive_conditioner_manifest_from_author_forward(&config)?;
        let encoding = encoding_for_dtype(weight_dtype)?;
        let embed_bytes = map
            .get("embed.weight")
            .cloned()
            .ok_or_else(|| Error::Config("AnimaTextConditioner missing `embed.weight`".into()))?;
        let (mut resolver, mut encodings) = (MemoryWeightResolver::new(), BTreeMap::new());
        for exp in expected {
            if !map.contains_key(&exp.key) {
                return Err(Error::Config(format!(
                    "AnimaTextConditioner strict bytes map missing tensor '{}'",
                    exp.key
                )));
            }
            let shape: Vec<usize> = exp.shape.iter().map(|&d| d as usize).collect();
            resolver
                .insert_shaped(WeightSlot::DEFAULT, &exp.key, shape, encoding)
                .map_err(map_author_err)?;
            encodings.insert(exp.key, encoding);
        }
        let source: Arc<dyn WeightByteSource> =
            Arc::new(AnimaWeightSource::from_memory(map, encodings, Arc::clone(&loras)));
        let hw_budget = default_hw_budget(&engine, None, None);
        let mut backend = CudaExecBackend::with_config(
            Arc::clone(&engine),
            LiveBackendConfig {
                enable_cuda_graphs: false,
                oom_limit_bytes: None,
            },
        );
        backend.bind_weight_source(source);
        Ok(Self {
            config,
            activation_dtype: weight_dtype,
            embed_bytes,
            embed_dtype: weight_dtype,
            resolver,
            backend,
            loras,
            plan_cache: HashMap::new(),
            hw_budget,
            engine,
        })
    }

    pub fn synthetic(
        engine: Arc<Engine>,
        config: AnimaTextConditionerConfig,
        seed: u64,
        dtype: DType,
        loras: Arc<RwLock<Arc<LoraSet>>>,
    ) -> Result<Self> {
        config.validate()?;
        let expected = derive_conditioner_manifest_from_author_forward(&config)?;
        let mut map = BTreeMap::new();
        for (idx, exp) in expected.iter().enumerate() {
            let numel: usize = exp.shape.iter().map(|&d| d as usize).product();
            let vals = synthetic_tensor_values(&exp.key, idx, numel, seed);
            map.insert(
                exp.key.clone(),
                encode_f32_slice(&vals, dtype).map_err(map_author_err)?,
            );
        }
        Self::from_bytes_map(engine, config, map, dtype, loras)
    }

    pub fn set_hw_budget(&mut self, hw_budget: HardwareBudget) {
        self.hw_budget = hw_budget;
    }

    pub fn set_loras(&mut self, loras: Arc<LoraSet>) {
        let _ = self.engine.sync_compute();
        *self.loras.write().unwrap_or_else(|e| e.into_inner()) = loras;
        self.backend.drain_and_release_ephemeral();
    }

    pub fn drain_ephemeral(&mut self) {
        let _ = self.engine.sync_compute();
        self.backend.drain_and_release_ephemeral();
    }

    /// Run `AnimaTextConditioner` on Qwen3 `FinalNorm` hidden states (`[s_src, source_dim]` BF16)
    /// and T5 Unigram token IDs (`&[u32]`), returning `(bytes, out_seq)` where `bytes` has shape
    /// `[1, out_seq, target_dim]` in `self.activation_dtype` with `out_seq = max(s_t5, min_seq)`.
    pub fn forward_bytes(
        &mut self,
        source_hidden_bf16: &[u8],
        s_src: usize,
        target_input_ids: &[u32],
    ) -> Result<(Vec<u8>, usize)> {
        if target_input_ids.is_empty() {
            return Err(Error::Config(
                "AnimaTextConditioner requires at least one T5 token ID".into(),
            ));
        }
        let expected_src = s_src * self.config.source_dim * 2;
        if source_hidden_bf16.len() != expected_src {
            return Err(Error::Config(format!(
                "Anima Qwen3 hidden bytes {} != expected {} ({s_src}x{} BF16)",
                source_hidden_bf16.len(),
                expected_src,
                self.config.source_dim
            )));
        }
        for &id in target_input_ids {
            if (id as usize) >= self.config.target_vocab_size {
                return Err(Error::Config(format!(
                    "AnimaTextConditioner token id {id} out of vocab range 0..{}",
                    self.config.target_vocab_size
                )));
            }
        }

        let s_t5 = target_input_ids.len();
        let act_dtype = self.activation_dtype;
        let embedded_bytes = self.gather_embeddings_bytes(target_input_ids, act_dtype)?;
        let source_bytes = if act_dtype == DType::Bf16 {
            source_hidden_bf16.to_vec()
        } else {
            let vals =
                decode_f32_slice(source_hidden_bf16, DType::Bf16).map_err(map_author_err)?;
            encode_f32_slice(&vals, act_dtype).map_err(map_author_err)?
        };

        let hd = self.config.head_dim();
        let (cos_t, sin_t) = encode_1d_rope_f32(s_t5, hd, self.config.rope_theta)?;
        let (cos_s, sin_s) = encode_1d_rope_f32(s_src, hd, self.config.rope_theta)?;

        let hw_budget = self.hw_budget;
        let key = CondPlanKey {
            s_t5,
            s_src,
            dtype: act_dtype,
            usable_vram_bytes: hw_budget.usable_vram_bytes,
            vram_cap_bytes: hw_budget.vram_cap_bytes,
        };
        if !self.plan_cache.contains_key(&key) {
            let graph = record_anima_conditioner_graph(
                &self.config,
                s_t5,
                s_src,
                act_dtype,
                &self.resolver,
            )
            .map_err(map_author_err)?;
            let ladder =
                compile_plan_ladder(&graph, self.backend.target(), &hw_budget).map_err(map_plan_err)?;
            self.plan_cache.insert(key.clone(), (graph, ladder));
        }
        let (graph, ladder) = &self.plan_cache[&key];
        let mut ins = BTreeMap::new();
        for (&vid, b) in graph.inputs.iter().zip([
            embedded_bytes,
            source_bytes,
            cos_t,
            sin_t,
            cos_s,
            sin_s,
        ]) {
            ins.insert(vid, b);
        }
        let (exec_out, _) =
            OomStepDownRunner::run(graph, ladder, &mut self.backend, &ins).map_err(map_exec_err)?;
        let mut out_bytes = exec_out.outputs[&graph.outputs[0]].clone();

        let out_seq = s_t5.max(self.config.min_sequence_length);
        if s_t5 < out_seq {
            let pad_bytes = (out_seq - s_t5) * self.config.target_dim * act_dtype.byte_size();
            out_bytes.resize(out_bytes.len() + pad_bytes, 0);
        }
        Ok((out_bytes, out_seq))
    }

    fn gather_embeddings_bytes(&self, ids: &[u32], target_dtype: DType) -> Result<Vec<u8>> {
        let td = self.config.target_dim;
        let src_row_bytes = td * self.embed_dtype.byte_size();
        if self.embed_dtype == target_dtype {
            let mut out = Vec::with_capacity(ids.len() * src_row_bytes);
            for &id in ids {
                let start = (id as usize) * src_row_bytes;
                out.extend_from_slice(&self.embed_bytes[start..start + src_row_bytes]);
            }
            return Ok(out);
        }
        let mut vals = Vec::with_capacity(ids.len() * td);
        for &id in ids {
            let start = (id as usize) * src_row_bytes;
            let row = decode_f32_slice(
                &self.embed_bytes[start..start + src_row_bytes],
                self.embed_dtype,
            )
            .map_err(map_author_err)?;
            vals.extend_from_slice(&row);
        }
        encode_f32_slice(&vals, target_dtype).map_err(map_author_err)
    }
}

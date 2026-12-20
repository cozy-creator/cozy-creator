//! Qwen3.5/3.6 NextN. The single suffix block reuses the ordinary decoder
//! stack, including its gated GQA, RoPE and packed routed/shared experts.
//! Only the input projection and shifted target-state cache fill are special.
use super::*;
use crate::config::QwenArch;
use strassen::weights::WeightLoader;

/// Tokens per NextN catch-up chunk (16 launches at 16K vs 64 at 256, ~4-8 MiB/chunk).
pub(crate) const NEXTN_INGEST_CHUNK: usize = 1024;

fn chunk_previous_hidden(
    ctx: &StepCtx, hidden_2d: &Tensor, final_norm: Option<&RMSNorm>,
    preceding: &[f32], start: usize, n: usize, d: usize,
) -> Result<Tensor> {
    let norm_slice = |s: &StepCtx, row_start: usize, row_len: usize| -> Result<Tensor> {
        let slice = hidden_2d.narrow(0, row_start, row_len)?;
        let f32_slice = if slice.dtype() == DType::F32 { slice } else { to_dtype(s, &slice, DType::F32)? };
        match final_norm {
            Some(norm) => rms_norm_f32(s, norm, &f32_slice),
            None => Ok(f32_slice),
        }
    };
    if start > 0 {
        norm_slice(ctx, start - 1, n)
    } else {
        let first = ctx.from_host_f32(preceding, [1, d])?;
        if n == 1 { Ok(first) } else { cat(ctx, &[&first, &norm_slice(ctx, 0, n - 1)?], 0) }
    }
}

pub(crate) fn supported(cfg: &QwenLmConfig) -> bool {
    matches!(cfg.arch, QwenArch::Qwen35 | QwenArch::Qwen35Moe)
}

fn attention(cfg: &QwenLmConfig) -> Result<LayerAttentionKind> {
    cfg.layer_attention
        .iter()
        .rev()
        .find(|a| {
            matches!(
                a,
                LayerAttentionKind::FullAttention {
                    shared_kv_source_layer: None,
                    sliding_window: None,
                    ..
                }
            )
        })
        .cloned()
        .ok_or_else(|| Error::Config("NextN requires full-attention geometry".into()))
}

/// Include the independent draft KV slot in fixed-VA planning. Device prefix
/// snapshots consequently copy the draft rows together with target rows.
pub(super) fn cache_layout(cfg: &QwenLmConfig, active: bool) -> Result<QwenLmConfig> {
    let mut layout = cfg.clone();
    if active && supported(cfg) && cfg.mtp.is_some() {
        layout.layer_attention.push(attention(cfg)?);
        layout.layer_ffn.push(
            cfg.layer_ffn
                .last()
                .ok_or_else(|| Error::Config("NextN requires a base FFN".into()))?
                .clone(),
        );
        layout.num_hidden_layers += 1;
    }
    Ok(layout)
}

#[derive(Debug)]
pub(crate) struct NextnBlock {
    pub(crate) model: QwenLmModel,
    pub(crate) bank: GgmlWeightBank,
    base_layers: usize,
}

impl NextnBlock {
    pub(crate) fn load(target: &QwenLmModel, source: &GgmlWeightBank) -> Result<Self> {
        let mut cfg = target.config.clone();
        let base_layers = cfg.num_hidden_layers;
        let prefix = format!("model.layers.{base_layers}.");
        let mut bank = GgmlWeightBank::new();
        bank.projected_nextn = true;
        if !supported(&cfg) || cfg.mtp.is_none() {
            return Err(Error::Unsupported(
                "NextN requires a Qwen3.5/3.6 checkpoint with MTP metadata".into(),
            ));
        }
        for (key, tensor) in &source.weights {
            if key.ends_with(".nextn.eh_proj.weight") && !key.starts_with(&prefix) {
                return Err(Error::Unsupported(
                    "expected one NextN block at the target boundary".into(),
                ));
            }
            if let Some(suffix) = key.strip_prefix(&prefix) {
                let dst = if suffix.starts_with("nextn.") {
                    suffix.to_owned()
                } else {
                    format!("model.layers.0.{suffix}")
                };
                bank.weights.insert(dst, tensor.clone());
            }
        }
        let d = cfg.hidden_size;
        for (dst, own, fallback) in [
            (
                "model.embed_tokens.weight",
                "nextn.embed_tokens.weight",
                "model.embed_tokens.weight",
            ),
            (
                "model.norm.weight",
                "nextn.shared_head_norm.weight",
                "model.norm.weight",
            ),
            (
                "lm_head.weight",
                "nextn.shared_head_head.weight",
                "lm_head.weight",
            ),
        ] {
            let entry = bank
                .get(own)
                .or_else(|| source.get(fallback))
                .or_else(|| {
                    (dst == "lm_head.weight")
                        .then(|| source.get("model.embed_tokens.weight"))
                        .flatten()
                })
                .ok_or_else(|| Error::Weights(format!("missing NextN weight {dst}")))?;
            bank.weights.insert(dst.into(), entry.clone());
        }
        let require = |key: &str, shape: &[usize]| -> Result<()> {
            match bank.get(key) {
                Some(t) if t.logical_shape == shape => Ok(()),
                _ => Err(Error::Weights(format!(
                    "NextN missing or incompatible {key}, expected {shape:?}"
                ))),
            }
        };
        for key in [
            "nextn.enorm.weight",
            "nextn.hnorm.weight",
            "model.norm.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.post_attention_layernorm.weight",
        ] {
            require(key, &[d])?;
        }
        require("model.embed_tokens.weight", &[cfg.vocab_size, d])?;
        require("lm_head.weight", &[cfg.vocab_size, d])?;
        require("nextn.eh_proj.weight", &[d, 2 * d])?;
        let attn = attention(&cfg)?;
        let q = cfg.num_attention_heads * cfg.head_dim;
        let kv = cfg.num_key_value_heads * cfg.head_dim;
        for (name, rows, cols) in [("q", 2 * q, d), ("k", kv, d), ("v", kv, d), ("o", d, q)] {
            require(
                &format!("model.layers.0.self_attn.{name}_proj.weight"),
                &[rows, cols],
            )?;
        }
        for name in ["q", "k"] {
            require(
                &format!("model.layers.0.self_attn.{name}_norm.weight"),
                &[cfg.head_dim],
            )?;
        }
        let ffn = if cfg.arch == QwenArch::Qwen35Moe {
            let Some(LayerFfnKind::MoeSwiGlu {
                num_experts,
                top_k,
                expert_intermediate_size,
                ..
            }) = cfg
                .layer_ffn
                .iter()
                .find(|f| matches!(f, LayerFfnKind::MoeSwiGlu { .. }))
                .cloned()
            else {
                return Err(Error::Config("missing NextN expert geometry".into()));
            };
            require("model.layers.0.mlp.gate.weight", &[num_experts, d])?;
            let h = expert_intermediate_size;
            for (key, r, c) in [("gate", h, d), ("up", h, d), ("down", d, h)] {
                let name = format!("model.layers.0.mlp.experts.{key}_proj.weight");
                require(&name, &[num_experts, r, c])?;
                if bank.get_ggml_moe_stack(&name, num_experts, r, c)?.is_none() {
                    return Err(Error::Weights(format!("NextN requires packed experts {name}")));
                }
            }
            let shared = bank
                .get("model.layers.0.mlp.shared_expert.up_proj.weight")
                .and_then(|t| t.logical_shape.first().copied());
            if let Some(h) = shared {
                require("model.layers.0.mlp.shared_expert_gate.weight", &[1, d])?;
                for (key, r, c) in [("gate", h, d), ("up", h, d), ("down", d, h)] {
                    require(
                        &format!("model.layers.0.mlp.shared_expert.{key}_proj.weight"),
                        &[r, c],
                    )?;
                }
            }
            LayerFfnKind::MoeSwiGlu {
                num_experts,
                top_k,
                expert_intermediate_size,
                shared_expert_intermediate_size: shared,
            }
        } else {
            let h = cfg.intermediate_size;
            for (key, r, c) in [("gate", h, d), ("up", h, d), ("down", d, h)] {
                require(&format!("model.layers.0.mlp.{key}_proj.weight"), &[r, c])?;
            }
            LayerFfnKind::DenseSwiGlu { intermediate_size: h }
        };
        cfg.layer_attention = vec![attn];
        cfg.layer_ffn = vec![ffn];
        cfg.num_hidden_layers = 1;
        cfg.output_gated_attention = true;
        cfg.use_qk_norm = true;
        cfg.use_qkv_bias = false;
        cfg.has_lm_head = true;
        cfg.vision = None;
        cfg.ple = None;
        let loader = WeightLoader::from_persistent_tensors(bank.plain_tensors_map());
        let model = QwenLmModel::load(cfg, &loader)?;
        Ok(Self {
            model,
            bank,
            base_layers,
        })
    }

    fn project(&self, ctx: &StepCtx, tokens: &[u32], previous: &Tensor) -> Result<Tensor> {
        let cfg = &self.model.config;
        let d = cfg.hidden_size;
        let n = tokens.len();
        let weight = |key: &str| {
            self.bank
                .get(key)
                .map(|t| &t.tensor)
                .ok_or_else(|| Error::Weights(format!("missing {key}")))
        };
        let emb = if let Some((w, ty, _)) =
            self.bank
                .get_ggml_matrix("model.embed_tokens.weight", cfg.vocab_size, d)?
        {
            let ids = ctx.from_host_i32(&tokens.iter().map(|&i| i as i32).collect::<Vec<_>>(), [n])?;
            let mut out = ctx.alloc([n, d], DType::F32)?;
            ggml_get_rows(ctx, w, ty, &ids, &mut out, d)?;
            out
        } else {
            to_dtype(ctx, &self.model.embed_tokens_forward(ctx, tokens)?, DType::F32)?.view([n, d])?
        };
        let norm = |x: &Tensor, w: &str| {
            crate::mtp::rms_norm_tensor_f32(
                ctx,
                x,
                Some(weight(w)?),
                cfg.rms_norm_eps,
                cfg.zero_centered_rmsnorm,
            )
        };
        let e = norm(&emb, "nextn.enorm.weight")?;
        let h = norm(previous, "nextn.hnorm.weight")?;
        let input = cat(ctx, &[&e, &h], 1)?;
        let name = "nextn.eh_proj.weight";
        if let Some((w, ty, _)) = self.bank.get_ggml_matrix(name, d, 2 * d)? {
            if n == 1 {
                let mut dst = ctx.alloc([1, d], DType::F32)?;
                let x = strassen::nn::ggml_quantize_q8_1(ctx, &input)?;
                ggml_mmvq_into(ctx, w, ty, &x, &mut dst, d, 2 * d, 1, None)?;
                return Ok(dst);
            }
            return ggml_mmq(ctx, w, ty, &input, d, 2 * d, None);
        }
        strassen::nn::bmm_nt_f32(ctx, &input, &to_dtype(ctx, weight(name)?, DType::F32)?)
    }

    fn ingest_kv_pre_rope(&self, s: &StepCtx, ids: &[u32], prev: &Tensor) -> Result<(Tensor, Tensor)> {
        let n = ids.len();
        let layer = &self.model.layers[0];
        let DecoderAttention::Full(full) = &layer.attention else {
            return Err(Error::Config("expected NextN GQA".into()));
        };
        let x = self.project(s, ids, prev)?;
        let input = rms_norm_f32(s, &layer.input_layernorm, &x)?;
        let proj = |name: &str, linear: &Option<Linear>| -> Result<Tensor> {
            let w = linear.as_ref().ok_or_else(|| Error::Weights("missing NextN KV projection".into()))?;
            let y = prefill_linear_proj(s, Some(&self.bank), &format!("model.layers.0.self_attn.{name}_proj.weight"), w, &input)?;
            to_dtype(s, &y, DType::F32)?.view([1, n, full.num_kv_heads, full.head_dim])
        };
        let k = proj("k", &full.k_proj)?;
        let v = proj("v", &full.v_proj)?;
        let k_norm = full.k_norm.as_ref().ok_or_else(|| Error::Weights("missing NextN K norm".into()))?;
        Ok((rms_norm_f32(s, k_norm, &k)?, v))
    }

    // Ingest (target h[p-1], token[p]) for committed positions. The KV inputs
    // precede self-attention, so catch-up does not require attention or the FFN.
    // Casts BF16/arbitrary-dtype hidden states to F32 and applies `final_norm`
    // per 1024-token chunk inside `ctx.scope` to avoid full-sequence F32 spikes.
    pub(super) fn ingest(
        &self,
        ctx: &StepCtx,
        cache: &mut DeviceKvCache,
        base: usize,
        tokens: &[u32],
        preceding: &[f32],
        hidden: &Tensor,
        final_norm: Option<&RMSNorm>,
    ) -> Result<()> {
        let d = self.model.config.hidden_size;
        if tokens.is_empty()
            || preceding.len() != d
            || hidden.numel() != tokens.len() * d
            || base.saturating_add(tokens.len()) > cache.kv_capacity()
        {
            return Err(Error::Config("invalid NextN catch-up batch".into()));
        }
        let hidden_2d = hidden.view([tokens.len(), d])?;
        let DecoderAttention::Full(full) = &self.model.layers[0].attention else {
            return Err(Error::Config("expected NextN GQA".into()));
        };
        for (chunk, ids) in tokens.chunks(NEXTN_INGEST_CHUNK).enumerate() {
            let start = chunk * NEXTN_INGEST_CHUNK;
            ctx.scope(|s| {
                let n = ids.len();
                let prev =
                    chunk_previous_hidden(s, &hidden_2d, final_norm, preceding, start, n, d)?;
                let (mut k, v) = self.ingest_kv_pre_rope(s, ids, &prev)?;
                let cfg = &self.model.config;
                let mode = rope_mode_for_config(cfg.mrope_layout, cfg.mrope_section);
                let mut rope = GgmlRopeParams::contiguous(
                    mode,
                    full.head_dim,
                    full.num_kv_heads,
                    n,
                    1,
                    full.rotary_dim,
                    cfg.max_position_embeddings,
                    full.rope_theta as f32,
                );
                rope.sections = [
                    cfg.mrope_section[0] as i32,
                    cfg.mrope_section[1] as i32,
                    cfg.mrope_section[2] as i32,
                    0,
                ];
                rope.inplace = true;
                let positions = (base + start..base + start + n)
                    .map(|p| p as i32)
                    .collect::<Vec<_>>()
                    .repeat(4);
                let pos = s.from_host_i32(&positions, [4 * n])?;
                ggml_rope_mrope_in_place(s, &mut k, &pos, None, &rope)?;
                let ty = cache.kv_dtype().ggml_type();
                let cap = cache.kv_capacity();
                let (kc, vc) = cache.layer_kv_mut(self.base_layers)?;
                ggml_kv_scatter(
                    s,
                    &k,
                    &v,
                    &pos,
                    kc,
                    vc,
                    ty,
                    1,
                    n,
                    full.num_kv_heads,
                    full.head_dim,
                    cap,
                    false,
                )
            })?;
        }
        Ok(())
    }
}

pub(crate) struct Proposer {
    head: std::sync::Arc<NextnBlock>,
    kv: DeviceKvCache,
    bufs: DecodeGraphBuffers,
    pos: usize,
}

impl Proposer {
    pub(crate) fn propose(
        &mut self,
        ctx: &StepCtx,
        previous: &[f32],
        anchor: u32,
        k: usize,
    ) -> Result<Vec<u32>> {
        let d = self.head.model.config.hidden_size;
        if previous.len() != d || self.pos.saturating_add(k) > self.kv.kv_capacity() {
            return Err(Error::Config("invalid NextN draft position or carry".into()));
        }
        let mut token = anchor;
        let mut drafts = Vec::with_capacity(k);
        for i in 0..k {
            ctx.scope(|s| {
                let carry = if i == 0 {
                    s.from_host_f32(previous, [1, d])?
                } else {
                    self.bufs.d_norm.clone()
                };
                let projected = self.head.project(s, &[token], &carry)?;
                copy_into(s, &projected, &mut self.bufs.d_hidden)?;
                self.bufs
                    .upload_step_inputs(s, &[token], &[(self.pos + i) as i32])?;
                record_cuda_whole_token_decode_graph_inner(
                    s,
                    &self.head.model,
                    &self.head.bank,
                    &mut self.kv,
                    &mut self.bufs,
                    None,
                    None,
                )?;
                let data = s.to_host_bytes(&self.bufs.d_argmax_id)?;
                token = u32::from_le_bytes(
                    data.as_slice()
                        .try_into()
                        .map_err(|_| Error::Runtime("NextN sampler returned invalid ID".into()))?,
                );
                drafts.push(token);
                Ok(())
            })?;
        }
        Ok(drafts)
    }
}

impl QwenDecodeSession {
    /// Pre-load and cache [`NextnBlock`] on this session so prefills never rebuild it inside TTFT.
    pub fn warm_nextn(&mut self, model: &QwenLmModel, bank: Option<&GgmlWeightBank>) -> Result<()> {
        if let Some(bank) = bank { let _ = self.nextn(model, bank)?; }
        Ok(())
    }

    /// Reset KV position, recurrent/conv/PLE history, and host decode state to `0` while keeping
    /// fixed-VA persistent KV/decode buffers, captured CUDA graphs, and cached [`NextnBlock`].
    pub fn reset(&mut self, ctx: &StepCtx, model: &QwenLmModel, grammar: Option<GrammarState>) -> Result<()> {
        if ctx.is_capturing() || !std::sync::Arc::ptr_eq(&self.engine, ctx.engine()) {
            return Err(Error::Config("QwenDecodeSession::reset requires the owning engine outside capture".into()));
        }
        let state_cfg = decode_state_config_from_model(&model.config, self.session.decode.step_mode, self.kv_cache.kv_capacity());
        let sm = DecodeStateMachine::new(state_cfg, grammar)
            .map_err(|e| Error::Config(format!("DecodeStateMachine reset failed: {e}")))?;
        self.kv_cache.reset(ctx)?;
        self.buffers_by_m.get_mut(&1)
            .ok_or_else(|| Error::Config("QwenDecodeSession::reset: missing m=1 buffers".into()))?
            .clear_history(ctx)?;
        self.session = ChatSessionState::new(self.session.session_id.clone(), sm);
        self.last_committed_token = None;
        Ok(())
    }

    pub(super) fn nextn(
        &mut self,
        model: &QwenLmModel,
        bank: &GgmlWeightBank,
    ) -> Result<Option<std::sync::Arc<NextnBlock>>> {
        if self.kv_cache.plan().layers.len() == model.config.num_hidden_layers {
            return Ok(None);
        }
        if self.nextn.is_none() {
            self.nextn = Some(std::sync::Arc::new(NextnBlock::load(model, bank)?));
        }
        Ok(self.nextn.clone())
    }

    pub(crate) fn proposer(&mut self, model: &QwenLmModel, bank: &GgmlWeightBank) -> Result<Proposer> {
        let head = self.nextn(model, bank)?.ok_or_else(|| {
            Error::Unsupported("trained NextN requires CUDA and a session with a draft slot".into())
        })?;
        Ok(Proposer {
            kv: self.kv_cache.draft_view(head.base_layers)?,
            head,
            bufs: self.buffers_by_m[&1].clone(),
            pos: self.session.decode.pos_c,
        })
    }

    pub(super) fn catch_up(
        &mut self,
        ctx: &StepCtx,
        model: &QwenLmModel,
        bank: Option<&GgmlWeightBank>,
        tokens: &[u32],
        rows: &[Vec<f32>],
    ) -> Result<()> {
        if let Some(bank) = bank
            && let Some(head) = self.nextn(model, bank)?
        {
            let n = tokens.len();
            let hidden = rows
                .get(..n)
                .ok_or_else(|| Error::Config("missing target NextN rows".into()))?;
            let previous = &self.session.decode.mtp.pending_h;
            let start = self.session.decode.pos_c;
            ctx.scope(|s| {
                let h = s.from_host_f32(&hidden.concat(), [n, model.config.hidden_size])?;
                head.ingest(s, &mut self.kv_cache, start, tokens, previous, &h, None)
            })?;
        }
        Ok(())
    }

    pub(super) fn append_nextn(
        &mut self,
        ctx: &StepCtx,
        model: &QwenLmModel,
        bank: &GgmlWeightBank,
        tokens: &[u32],
    ) -> Result<Vec<f32>> {
        let mut logits = Vec::new();
        for &token in tokens {
            let pos = self.session.decode.pos_c;
            if pos >= self.session.decode.capacity {
                return Err(Error::Config("NextN context full".into()));
            }
            let mut b = self.buffers_by_m[&1].clone();
            b.upload_step_inputs(ctx, &[token], &[pos as i32])?;
            ctx.scope(|s| {
                record_cuda_whole_token_decode_graph_inner(
                    s,
                    model,
                    bank,
                    &mut self.kv_cache,
                    &mut b,
                    None,
                    None,
                )
            })?;
            let row = ctx.to_host_f32(&b.d_norm)?;
            self.catch_up(ctx, model, Some(bank), &[token], std::slice::from_ref(&row))?;
            self.session
                .decode
                .step_undrafted_device_token(token, Some(row))
                .map_err(|e| Error::Runtime(e.to_string()))?;
            self.last_committed_token = Some(token);
            self.kv_cache.set_seq_len_host_only(pos + 1)?;
        }
        if !tokens.is_empty() {
            logits = ctx.to_host_f32(&self.buffers_by_m[&1].d_logits)?;
        }
        self.kv_cache.update_seq_len(ctx, self.session.decode.pos_c)?;
        Ok(logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::MtpConfig;
    use strassen::{QuantLane, SmArch, engine::Engine};

    fn synthetic_nextn_fixture(max_pos: usize) -> (StepCtx, QwenLmModel, GgmlWeightBank) {
        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(engine.clone(), 4 * 1024 * 1024).unwrap();
        let mut cfg = QwenLmConfig::tiny_for_arch(QwenArch::Qwen35);
        cfg.max_position_embeddings = max_pos;
        cfg.mtp = Some(MtpConfig {
            max_draft_tokens: 2, hidden_size: cfg.hidden_size, head_dim: cfg.head_dim,
            num_heads: cfg.num_attention_heads, num_kv_heads: cfg.num_key_value_heads,
            indexer_dim: 0, pool_size: 1, head_identity: "nextn-test".into(),
        });
        let model = QwenLmModel::load(
            cfg.clone(), &WeightLoader::synthetic_on(engine, QuantLane::Bf16, 17),
        ).unwrap();
        let (d, q, kv, h) = (
            cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim,
            cfg.num_key_value_heads * cfg.head_dim, cfg.intermediate_size,
        );
        let pfx = format!("model.layers.{}.", cfg.num_hidden_layers);
        let (mut bank, mut seed) = (GgmlWeightBank::new(), 1u32);
        let mut add = |name: String, shape: Vec<usize>| {
            let vals: Vec<f32> = (0..shape.iter().product::<usize>()).map(|i| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (((seed >> 16) as i16) as f32 / 32768.0) * 0.1 + ((i % 7) as f32) * 0.01
            }).collect();
            let mut dev = ctx.alloc_persistent(shape.as_slice(), DType::F32).unwrap();
            ctx.upload_f32_into(&mut dev, &vals).unwrap();
            bank.register_plain_tensor(name, shape, dev).unwrap();
        };
        for (name, shape) in [
            ("model.embed_tokens.weight".into(), vec![cfg.vocab_size, d]),
            ("model.norm.weight".into(), vec![d]),
            ("lm_head.weight".into(), vec![cfg.vocab_size, d]),
            (format!("{pfx}nextn.enorm.weight"), vec![d]),
            (format!("{pfx}nextn.hnorm.weight"), vec![d]),
            (format!("{pfx}input_layernorm.weight"), vec![d]),
            (format!("{pfx}post_attention_layernorm.weight"), vec![d]),
            (format!("{pfx}nextn.eh_proj.weight"), vec![d, 2 * d]),
            (format!("{pfx}self_attn.q_proj.weight"), vec![2 * q, d]),
            (format!("{pfx}self_attn.k_proj.weight"), vec![kv, d]),
            (format!("{pfx}self_attn.v_proj.weight"), vec![kv, d]),
            (format!("{pfx}self_attn.o_proj.weight"), vec![d, q]),
            (format!("{pfx}self_attn.q_norm.weight"), vec![cfg.head_dim]),
            (format!("{pfx}self_attn.k_norm.weight"), vec![cfg.head_dim]),
            (format!("{pfx}mlp.gate_proj.weight"), vec![h, d]),
            (format!("{pfx}mlp.up_proj.weight"), vec![h, d]),
            (format!("{pfx}mlp.down_proj.weight"), vec![d, h]),
        ] {
            add(name, shape);
        }
        (ctx, model, bank)
    }

    #[test]
    fn chunked_bf16_norm_matches_full_sequence_bit_exact() {
        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(engine, 2 * 1024 * 1024).unwrap();
        let d = 32usize;
        for (w_dtype, zero_center) in [(DType::F32, true), (DType::Bf16, false)] {
            let mut w_f32 = ctx.alloc_persistent([d], DType::F32).unwrap();
            ctx.upload_f32_into(&mut w_f32, &(0..d).map(|i| 0.05 * (i as f32) - 0.7).collect::<Vec<_>>()).unwrap();
            let w_tensor = if w_dtype == DType::F32 {
                w_f32
            } else {
                let mut dev = ctx.alloc_persistent([d], w_dtype).unwrap();
                copy_into(&ctx, &to_dtype(&ctx, &w_f32, w_dtype).unwrap(), &mut dev).unwrap();
                dev
            };
            let loader = WeightLoader::from_persistent_tensors(
                BTreeMap::from([("n.weight".into(), w_tensor)]),
            );
            let norm = loader.rms_norm_dtype("n", d, 1e-6, w_dtype).unwrap().with_zero_center(zero_center);

            for &seq_len in &[1usize, 257, 1024, 1025, 2050] {
                let raw: Vec<f32> = (0..seq_len * d)
                    .map(|i| (((i * 37 + 13) % 997) as f32) * 0.01 - 5.0).collect();
                let preceding: Vec<f32> = (0..d).map(|i| (i as f32) * 0.125 - 1.5).collect();
                let last_h_bf16 = to_dtype(&ctx, &ctx.from_host_f32(&raw, [1, seq_len, d]).unwrap(), DType::Bf16).unwrap();

                let full_ctx = StepCtx::with_engine(ctx.engine().clone(), 64 * 1024).unwrap();
                full_ctx.begin_step();
                let full_f32 = to_dtype(&full_ctx, &last_h_bf16, DType::F32).unwrap().view([seq_len, d]).unwrap();
                let full_norm = full_ctx.to_host_f32(&rms_norm_f32(&full_ctx, &norm, &full_f32).unwrap()).unwrap();

                let hidden_2d = last_h_bf16.view([seq_len, d]).unwrap();
                let mut chunked_rows = Vec::with_capacity(seq_len * d);
                let tokens: Vec<u32> = (0..seq_len as u32).collect();
                let chunk_ctx = StepCtx::with_engine(ctx.engine().clone(), 64 * 1024).unwrap();
                chunk_ctx.begin_step();
                for (chunk, ids) in tokens.chunks(NEXTN_INGEST_CHUNK).enumerate() {
                    let out = chunk_ctx.scope(|s| {
                        let prev = chunk_previous_hidden(
                            s, &hidden_2d, Some(&norm), &preceding, chunk * NEXTN_INGEST_CHUNK, ids.len(), d,
                        )?;
                        s.to_host_f32(&prev)
                    }).unwrap();
                    chunked_rows.extend_from_slice(&out);
                }
                if seq_len > NEXTN_INGEST_CHUNK * 2 {
                    assert!(chunk_ctx.telemetry().scratch_high_water_bytes < full_ctx.telemetry().scratch_high_water_bytes);
                }
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(chunked_rows.len(), seq_len * d);
                assert_eq!(bits(&chunked_rows[..d]), bits(&preceding));
                for p in 1..seq_len {
                    assert_eq!(bits(&chunked_rows[p * d..(p + 1) * d]), bits(&full_norm[(p - 1) * d..p * d]));
                }
            }
        }
    }

    #[test]
    fn nextn_ingest_bf16_matches_pre_normalized_kv_bit_exact() {
        let (ctx, model, bank) = synthetic_nextn_fixture(1280);
        let head = NextnBlock::load(&model, &bank).unwrap();
        let d = model.config.hidden_size;
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();

        for &seq_len in &[1usize, 257, 1025] {
            let tokens: Vec<u32> = (0..seq_len).map(|i| ((i * 7 + 3) % model.config.vocab_size) as u32).collect();
            let raw: Vec<f32> = (0..seq_len * d).map(|i| (((i * 29 + 11) % 311) as f32) * 0.02 - 3.0).collect();
            let preceding: Vec<f32> = (0..d).map(|i| (i as f32) * 0.05 - 0.3).collect();
            let h_bf16 = to_dtype(&ctx, &ctx.from_host_f32(&raw, [1, seq_len, d]).unwrap(), DType::Bf16).unwrap();
            let normalized = rms_norm_f32(&ctx, &model.final_norm, &to_dtype(&ctx, &h_bf16, DType::F32).unwrap().view([seq_len, d]).unwrap()).unwrap();
            let hidden_2d = h_bf16.view([seq_len, d]).unwrap();

            for (chunk, ids) in tokens.chunks(NEXTN_INGEST_CHUNK).enumerate() {
                let start = chunk * NEXTN_INGEST_CHUNK;
                let run_chunk = |src: &Tensor, norm: Option<&RMSNorm>| ctx.scope(|s| {
                    let prev = chunk_previous_hidden(s, src, norm, &preceding, start, ids.len(), d)?;
                    let (k, v) = head.ingest_kv_pre_rope(s, ids, &prev)?;
                    Ok((s.to_host_f32(&k)?, s.to_host_f32(&v)?))
                }).unwrap();
                let (kr, vr) = run_chunk(&normalized, None);
                let (kc, vc) = run_chunk(&hidden_2d, Some(&model.final_norm));
                assert_eq!((bits(&kr), bits(&vr)), (bits(&kc), bits(&vc)));
            }
        }
    }

    #[test]
    fn session_caches_nextn_handle_across_warm_and_reset() {
        let (ctx, model, bank) = synthetic_nextn_fixture(256);
        let mut session = QwenDecodeSession::new(
            &ctx, &model, "nextn-cache", 77, DecodeStepMode::HostSyncMtp { draft_len: 2 },
            KvDType::F16, 256, None, false,
        ).unwrap();
        let layout = cache_layout(&model.config, true).unwrap();
        session.kv_cache = DeviceKvCache::allocate(
            &ctx, KvCachePlan::from_config(&layout, KvDType::F16, 256, 3, 1).unwrap(),
        ).unwrap();
        let fp_before = session.kv_cache.va_fingerprint();

        session.warm_nextn(&model, Some(&bank)).unwrap();
        let first = session.nextn(&model, &bank).unwrap().expect("cached NextnBlock");
        assert!(std::sync::Arc::ptr_eq(&first, &session.nextn(&model, &bank).unwrap().unwrap()));

        session.kv_cache.update_seq_len(&ctx, 12).unwrap();
        session.reset(&ctx, &model, None).unwrap();
        assert_eq!((session.kv_cache.va_fingerprint(), session.kv_cache.seq_len(), session.kv_cache.stale_rows()), (fp_before, 0, 12));
        assert!(std::sync::Arc::ptr_eq(&first, &session.nextn(&model, &bank).unwrap().unwrap()));
    }
}

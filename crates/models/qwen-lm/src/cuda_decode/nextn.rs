//! Qwen3.5/3.6 NextN. The single suffix block reuses the ordinary decoder
//! stack, including its gated GQA, RoPE and packed routed/shared experts.
//! Only the input projection and shifted target-state cache fill are special.
use super::*;
use crate::config::QwenArch;
use strassen::weights::WeightLoader;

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

    // Ingest (target h[p-1], token[p]) for committed positions. The KV inputs
    // precede self-attention, so catch-up does not require attention or the FFN.
    pub(super) fn ingest(
        &self,
        ctx: &StepCtx,
        cache: &mut DeviceKvCache,
        base: usize,
        tokens: &[u32],
        preceding: &[f32],
        normalized: &Tensor,
    ) -> Result<()> {
        let d = self.model.config.hidden_size;
        if tokens.is_empty()
            || preceding.len() != d
            || normalized.numel() != tokens.len() * d
            || base.saturating_add(tokens.len()) > cache.kv_capacity()
        {
            return Err(Error::Config("invalid NextN catch-up batch".into()));
        }
        let layer = &self.model.layers[0];
        let DecoderAttention::Full(full) = &layer.attention else {
            return Err(Error::Config("expected NextN GQA".into()));
        };
        for (chunk, ids) in tokens.chunks(256).enumerate() {
            let start = chunk * 256;
            ctx.scope(|s| {
                let n = ids.len();
                let prev = if start > 0 {
                    normalized.narrow(0, start - 1, n)?
                } else {
                    let first = s.from_host_f32(preceding, [1, d])?;
                    if n == 1 {
                        first
                    } else {
                        cat(s, &[&first, &normalized.narrow(0, 0, n - 1)?], 0)?
                    }
                };
                let x = self.project(s, ids, &prev)?;
                let input = rms_norm_f32(s, &layer.input_layernorm, &x)?;
                let proj = |name: &str, linear: &Option<Linear>| -> Result<Tensor> {
                    let w = linear
                        .as_ref()
                        .ok_or_else(|| Error::Weights("missing NextN KV projection".into()))?;
                    let y = prefill_linear_proj(
                        s,
                        Some(&self.bank),
                        &format!("model.layers.0.self_attn.{name}_proj.weight"),
                        w,
                        &input,
                    )?;
                    to_dtype(s, &y, DType::F32)?.view([1, n, full.num_kv_heads, full.head_dim])
                };
                let k = proj("k", &full.k_proj)?;
                let v = proj("v", &full.v_proj)?;
                let mut k = rms_norm_f32(
                    s,
                    full.k_norm
                        .as_ref()
                        .ok_or_else(|| Error::Weights("missing NextN K norm".into()))?,
                    &k,
                )?;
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
                head.ingest(s, &mut self.kv_cache, start, tokens, previous, &h)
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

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
    matches!(
        cfg.arch,
        QwenArch::Qwen35 | QwenArch::Qwen35Moe | QwenArch::Qwen4Exp
    )
}

fn attention(cfg: &QwenLmConfig) -> Result<LayerAttentionKind> {
    if cfg.arch == QwenArch::Qwen4Exp {
        if let Some(qsa) = cfg
            .layer_attention
            .iter()
            .rev()
            .find(|a| matches!(a, LayerAttentionKind::QsaSparseAttention { .. }))
            .cloned()
        {
            return Ok(qsa);
        }
    }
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
        .ok_or_else(|| Error::Config("NextN requires full-attention or QSA geometry".into()))
}

/// Include the independent draft KV (and QSA indexer for Qwen4Exp) slot in fixed-VA planning.
/// Device prefix snapshots consequently copy the draft rows together with target rows.
pub(super) fn cache_layout(cfg: &QwenLmConfig, active: bool) -> Result<QwenLmConfig> {
    let mut layout = cfg.clone();
    if active && supported(cfg) {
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
    /// Index of the draft QSA cache slot inside `DecodeGraphBuffers::d_qsa_{key_caches,pooled_keys}`
    /// (`Some(target_qsa_count)` for Qwen4Exp QSA draft blocks, `None` for non-QSA draft blocks).
    pub(crate) draft_qsa_slot: Option<usize>,
}

impl NextnBlock {
    pub(crate) fn load(target: &QwenLmModel, source: &GgmlWeightBank) -> Result<Self> {
        Self::load_from_banks(target, source, None)
    }

    /// Load a single-layer trained NextN block from either an embedded `blk.{n_layer}.*` suffix in
    /// `target_bank` OR a separate `--mtp-only` draft GGUF bank (`draft_bank`).
    pub(crate) fn load_from_banks(
        target: &QwenLmModel,
        target_bank: &GgmlWeightBank,
        draft_bank: Option<&GgmlWeightBank>,
    ) -> Result<Self> {
        let mut cfg = target.config.clone();
        let base_layers = cfg.num_hidden_layers;
        let expected_prefix = format!("model.layers.{base_layers}.");
        let draft_src = draft_bank.unwrap_or(target_bank);
        let mut bank = GgmlWeightBank::new();
        bank.projected_nextn = true;
        if !supported(&cfg) {
            return Err(Error::Unsupported(
                "NextN requires a Qwen3.5/3.6/Qwen4Exp checkpoint".into(),
            ));
        }
        if draft_bank.is_none() && cfg.mtp.is_none() {
            return Err(Error::Unsupported(
                "NextN requires MTP metadata or an explicit --draft-model bank".into(),
            ));
        }

        // Locate the single NextN layer prefix (`model.layers.{base_layers}.`, or `model.layers.0.`
        // when loaded from a standalone `--mtp-only` draft bank).
        let eh_keys: Vec<&String> = draft_src
            .weights
            .keys()
            .filter(|k| k.ends_with(".nextn.eh_proj.weight"))
            .collect();
        if eh_keys.len() > 1 {
            return Err(Error::Unsupported(
                "expected one NextN block at the target boundary".into(),
            ));
        }
        let prefix = if let Some(k) = eh_keys.first() {
            let pfx = k
                .strip_suffix("nextn.eh_proj.weight")
                .expect("checked suffix");
            if pfx != expected_prefix && !(draft_bank.is_some() && pfx == "model.layers.0.") {
                return Err(Error::Unsupported(
                    "expected one NextN block at the target boundary".into(),
                ));
            }
            pfx.to_owned()
        } else {
            expected_prefix
        };

        for (key, tensor) in &draft_src.weights {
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
        let has_hc = cfg.has_hyper_connections();
        let hc = cfg.hyper_connection_count.max(1);
        let hc_lr = cfg.hyper_connection_low_rank;
        let hc_dim = hc * d;

        for (dst, own, fallback) in [
            (
                "model.embed_tokens.weight",
                "nextn.embed_tokens.weight",
                "model.embed_tokens.weight",
            ),
            (
                "lm_head.weight",
                "nextn.shared_head_head.weight",
                "lm_head.weight",
            ),
        ] {
            let entry = bank
                .get(own)
                .or_else(|| draft_src.get(fallback))
                .or_else(|| target_bank.get(fallback))
                .or_else(|| {
                    (dst == "lm_head.weight")
                        .then(|| {
                            draft_src
                                .get("model.embed_tokens.weight")
                                .or_else(|| target_bank.get("model.embed_tokens.weight"))
                        })
                        .flatten()
                })
                .ok_or_else(|| Error::Weights(format!("missing NextN weight {dst}")))?;
            bank.weights.insert(dst.into(), entry.clone());
        }
        if !has_hc {
            let entry = bank
                .get("nextn.shared_head_norm.weight")
                .or_else(|| draft_src.get("model.norm.weight"))
                .or_else(|| target_bank.get("model.norm.weight"))
                .ok_or_else(|| Error::Weights("missing NextN weight model.norm.weight".into()))?;
            bank.weights.insert("model.norm.weight".into(), entry.clone());
        } else {
            // Alias `nextn.hc_head_{norm,down,up}.weight` onto `model.output_hc.{norm,down,up}.weight`
            // so `QwenLmModel::load` builds the exact Qwen4Exp MTP output head (`qwen4exp.cpp:678`).
            for (src_k, dst_k) in [
                ("nextn.hc_head_norm.weight", "model.output_hc.norm.weight"),
                ("nextn.hc_head_down.weight", "model.output_hc.down.weight"),
                ("nextn.hc_head_up.weight", "model.output_hc.up.weight"),
            ] {
                let entry = bank.get(src_k).ok_or_else(|| {
                    Error::Weights(format!("NextN missing Qwen4Exp HC head tensor {src_k}"))
                })?;
                bank.weights.insert(dst_k.into(), entry.clone());
            }
        }

        let require = |key: &str, shape: &[usize]| -> Result<()> {
            match bank.get(key) {
                Some(t) if t.logical_shape == shape => Ok(()),
                _ => Err(Error::Weights(format!(
                    "NextN missing or incompatible {key}, expected {shape:?}"
                ))),
            }
        };
        require("model.embed_tokens.weight", &[cfg.vocab_size, d])?;
        require("lm_head.weight", &[cfg.vocab_size, d])?;
        require("nextn.enorm.weight", &[d])?;
        require("nextn.hnorm.weight", &[hc_dim])?;
        require("nextn.eh_proj.weight", &[d, 2 * d])?;

        if has_hc {
            require("model.output_hc.norm.weight", &[hc_dim])?;
            require("model.output_hc.down.weight", &[hc_lr, hc_dim])?;
            require("model.output_hc.up.weight", &[hc_dim, hc_lr])?;
            for blk in ["hc_attn", "hc_ffn"] {
                require(&format!("model.layers.0.{blk}.norm.weight"), &[hc_dim])?;
                require(&format!("model.layers.0.{blk}.up.weight"), &[hc_dim, hc_lr])?;
                let di_key = format!("model.layers.0.{blk}.down_inject.weight");
                if bank.get(&di_key).is_some() {
                    require(&di_key, &[hc_lr + hc, hc_dim])?;
                } else {
                    require(&format!("model.layers.0.{blk}.down.weight"), &[hc_lr, hc_dim])?;
                    require(&format!("model.layers.0.{blk}.inject.weight"), &[hc, hc_dim])?;
                }
            }
        } else {
            for key in [
                "model.norm.weight",
                "model.layers.0.input_layernorm.weight",
                "model.layers.0.post_attention_layernorm.weight",
            ] {
                require(key, &[d])?;
            }
        }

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
        let target_qsa_count = target
            .config
            .layer_attention
            .iter()
            .filter(|a| matches!(a, LayerAttentionKind::QsaSparseAttention { .. }))
            .count();
        let draft_qsa_slot = if let LayerAttentionKind::QsaSparseAttention {
            indexer_num_heads,
            indexer_dim,
            ..
        } = attn
        {
            require(
                "model.layers.0.self_attn.indexer_q_proj.weight",
                &[indexer_num_heads * indexer_dim, d],
            )?;
            require(
                "model.layers.0.self_attn.indexer_k_proj.weight",
                &[indexer_dim, d],
            )?;
            require("model.layers.0.self_attn.indexer_q_norm.weight", &[indexer_dim])?;
            require("model.layers.0.self_attn.indexer_k_norm.weight", &[indexer_dim])?;
            Some(target_qsa_count)
        } else {
            None
        };

        let mut unpacked_plain_experts: Vec<(String, Vec<usize>, Tensor)> = Vec::new();
        let ffn = if matches!(cfg.arch, QwenArch::Qwen35Moe | QwenArch::Qwen4Exp)
            && let Some(LayerFfnKind::MoeSwiGlu {
                num_experts,
                top_k,
                expert_intermediate_size,
                ..
            }) = cfg
                .layer_ffn
                .iter()
                .find(|f| matches!(f, LayerFfnKind::MoeSwiGlu { .. }))
                .cloned()
        {
            require("model.layers.0.mlp.gate.weight", &[num_experts, d])?;
            let h = expert_intermediate_size;
            let has_per_expert_plain = (0..num_experts).all(|e| {
                bank.get_plain_matrix(&format!("model.layers.0.mlp.experts.{e}.gate_proj.weight"), h, d)
                    .ok()
                    .flatten()
                    .is_some()
                    && bank
                        .get_plain_matrix(&format!("model.layers.0.mlp.experts.{e}.up_proj.weight"), h, d)
                        .ok()
                        .flatten()
                        .is_some()
                    && bank
                        .get_plain_matrix(&format!("model.layers.0.mlp.experts.{e}.down_proj.weight"), d, h)
                        .ok()
                        .flatten()
                        .is_some()
            });
            if !has_per_expert_plain {
                for (key, r, c) in [("gate", h, d), ("up", h, d), ("down", d, h)] {
                    let name = format!("model.layers.0.mlp.experts.{key}_proj.weight");
                    require(&name, &[num_experts, r, c])?;
                    if bank.get_ggml_moe_stack(&name, num_experts, r, c)?.is_none() {
                        let stacked = bank
                            .get(&name)
                            .filter(|w| matches!(w.format, LoadedWeightFormat::Plain { .. }))
                            .map(|w| w.tensor.clone())
                            .ok_or_else(|| {
                                Error::Weights(format!("NextN requires packed experts {name}"))
                            })?;
                        for e in 0..num_experts {
                            let slice = stacked.narrow(0, e, 1)?.view([r, c])?;
                            unpacked_plain_experts.push((
                                format!("model.layers.0.mlp.experts.{e}.{key}_proj.weight"),
                                vec![r, c],
                                slice,
                            ));
                        }
                    }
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
        for (k, shape, slice) in unpacked_plain_experts {
            bank.register_plain_tensor(k, shape, slice)?;
        }
        let loader = WeightLoader::from_persistent_tensors(bank.plain_tensors_map());
        let model = QwenLmModel::load(cfg, &loader)?;
        Ok(Self {
            model,
            bank,
            base_layers,
            draft_qsa_slot,
        })
    }

    pub(crate) fn project(&self, ctx: &StepCtx, tokens: &[u32], previous: &Tensor) -> Result<Tensor> {
        let cfg = &self.model.config;
        let d = cfg.hidden_size;
        let n = tokens.len();
        let has_hc = cfg.has_hyper_connections();
        let hc = cfg.hyper_connection_count.max(1);
        let hc_dim = hc * d;
        let weight = |key: &str| {
            self.bank
                .get(key)
                .map(|t| &t.tensor)
                .ok_or_else(|| Error::Weights(format!("missing {key}")))
        };
        let emb = if has_ggml_ops(ctx)
            && let Some((w, ty, _)) =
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
        let (input, rows_total) = if has_hc {
            // Single `RMSNorm_{hc*d}` over `previous`, then repeat `e_norm` across `hc` streams
            // (`qwen4exp.cpp:642-653`).
            let h = norm(&previous.view([n, hc_dim])?, "nextn.hnorm.weight")?.view([n, hc, d])?;
            let e_hc = hc_init_streams(ctx, &e.view([1, n, d])?, hc)?;
            let eh_in = cat(ctx, &[&e_hc, &h], 2)?.view([n * hc, 2 * d])?;
            (eh_in, n * hc)
        } else {
            let h = norm(previous, "nextn.hnorm.weight")?;
            (cat(ctx, &[&e, &h], 1)?, n)
        };
        let name = "nextn.eh_proj.weight";
        let proj = if has_ggml_ops(ctx)
            && let Some((w, ty, _)) = self.bank.get_ggml_matrix(name, d, 2 * d)?
        {
            if rows_total <= GGML_MMVQ_MAX_BATCH_SIZE {
                let mut dst = ctx.alloc([rows_total, d], DType::F32)?;
                let x = strassen::nn::ggml_quantize_q8_1(ctx, &input)?;
                ggml_mmvq_into(ctx, w, ty, &x, &mut dst, d, 2 * d, rows_total, None)?;
                dst
            } else {
                ggml_mmq(ctx, w, ty, &input, d, 2 * d, None)?
            }
        } else {
            strassen::nn::bmm_nt_f32(ctx, &input, &to_dtype(ctx, weight(name)?, DType::F32)?)?
        };
        if has_hc {
            proj.view([n, hc, d])
        } else {
            Ok(proj)
        }
    }

    fn ingest_pre_attn_input(&self, s: &StepCtx, ids: &[u32], prev: &Tensor) -> Result<Tensor> {
        let n = ids.len();
        let cfg = &self.model.config;
        let d = cfg.hidden_size;
        let layer = &self.model.layers[0];
        let x = self.project(s, ids, prev)?;
        if cfg.has_hyper_connections() {
            let hc_attn = layer
                .hc_attn
                .as_ref()
                .ok_or_else(|| Error::Config("Qwen4Exp NextN missing hc_attn".into()))?;
            let (mixed, _) = prefill_hc_mix_cuda(
                s,
                &self.bank,
                "model.layers.0.hc_attn",
                hc_attn,
                &x,
                cfg.rms_norm_eps,
                cfg.zero_centered_rmsnorm,
            )?;
            to_dtype(s, &mixed.view([n, d])?, DType::F32)
        } else {
            rms_norm_f32(s, &layer.input_layernorm, &x)
        }
    }

    #[cfg(test)]
    fn ingest_kv_pre_rope(&self, s: &StepCtx, ids: &[u32], prev: &Tensor) -> Result<(Tensor, Tensor)> {
        let input = self.ingest_pre_attn_input(s, ids, prev)?;
        self.kv_pre_rope_from_input(s, &input)
    }

    fn kv_pre_rope_from_input(&self, s: &StepCtx, input: &Tensor) -> Result<(Tensor, Tensor)> {
        let n = input.dim(0)?;
        let layer = &self.model.layers[0];
        let full = match &layer.attention {
            DecoderAttention::Full(f) => f.as_ref(),
            DecoderAttention::Qsa(q) => &q.full,
            DecoderAttention::GatedDeltaNet(_) => {
                return Err(Error::Config("expected NextN Full or QSA attention".into()));
            }
        };
        let proj = |name: &str, linear: &Option<Linear>| -> Result<Tensor> {
            let w = linear.as_ref().ok_or_else(|| Error::Weights("missing NextN KV projection".into()))?;
            let y = prefill_linear_proj(s, Some(&self.bank), &format!("model.layers.0.self_attn.{name}_proj.weight"), w, input)?;
            to_dtype(s, &y, DType::F32)?.view([1, n, full.num_kv_heads, full.head_dim])
        };
        let k = proj("k", &full.k_proj)?;
        let v = proj("v", &full.v_proj)?;
        let k_norm = full.k_norm.as_ref().ok_or_else(|| Error::Weights("missing NextN K norm".into()))?;
        Ok((rms_norm_f32(s, k_norm, &k)?, v))
    }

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
        self.ingest_with_qsa(ctx, cache, None, None, base, tokens, preceding, hidden, final_norm)
    }

    // Ingest (target h[p-1], token[p]) for committed positions into both draft KV cache and
    // (for Qwen4Exp) the independent draft QSA indexer key cache + pooled keys.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn ingest_with_qsa(
        &self,
        ctx: &StepCtx,
        cache: &mut DeviceKvCache,
        mut qsa_key_caches: Option<&mut [Tensor]>,
        mut qsa_pooled_keys: Option<&mut [Tensor]>,
        base: usize,
        tokens: &[u32],
        preceding: &[f32],
        hidden: &Tensor,
        final_norm: Option<&RMSNorm>,
    ) -> Result<()> {
        let cfg = &self.model.config;
        let carry_dim = cfg.mtp_carry_dim();
        if tokens.is_empty()
            || preceding.len() != carry_dim
            || hidden.numel() != tokens.len() * carry_dim
            || base.saturating_add(tokens.len()) > cache.kv_capacity()
        {
            return Err(Error::Config("invalid NextN catch-up batch".into()));
        }
        let hidden_2d = hidden.view([tokens.len(), carry_dim])?;
        let full = match &self.model.layers[0].attention {
            DecoderAttention::Full(f) => f.as_ref(),
            DecoderAttention::Qsa(q) => &q.full,
            DecoderAttention::GatedDeltaNet(_) => {
                return Err(Error::Config("expected NextN Full or QSA attention".into()));
            }
        };
        for (chunk, ids) in tokens.chunks(NEXTN_INGEST_CHUNK).enumerate() {
            let start = chunk * NEXTN_INGEST_CHUNK;
            ctx.scope(|s| {
                let n = ids.len();
                let prev = chunk_previous_hidden(
                    s, &hidden_2d, final_norm, preceding, start, n, carry_dim,
                )?;
                let input = self.ingest_pre_attn_input(s, ids, &prev)?;
                let (mut k, v) = self.kv_pre_rope_from_input(s, &input)?;
                let positions_1d: Vec<i32> = (base + start..base + start + n)
                    .map(|p| p as i32)
                    .collect();
                let pos4_vec = positions_1d.repeat(4);
                let pos = s.from_host_i32(&pos4_vec, [4 * n])?;
                if has_ggml_ops(s) {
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
                    ggml_rope_mrope_in_place(s, &mut k, &pos, None, &rope)?;
                } else {
                    let pos_i64: Vec<i64> = positions_1d.iter().map(|&p| i64::from(p)).collect();
                    let pos3 = [pos_i64.clone(), pos_i64.clone(), pos_i64];
                    let layout = if cfg.rope_is_neox { RopeLayout::SplitHalf } else { RopeLayout::Interleaved };
                    let rt = build_layer_rope_table_with_layout(
                        s, n, full.head_dim, full.rotary_dim, full.rope_theta, false,
                        cfg.mrope_layout, cfg.mrope_section, Some(&pos3), layout,
                    )?;
                    rt.apply_in_place(s, &mut k, None)?;
                }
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
                )?;

                if let DecoderAttention::Qsa(qsa) = &self.model.layers[0].attention
                    && let (Some(slot), Some(kcs), Some(pks)) = (
                        self.draft_qsa_slot,
                        qsa_key_caches.as_deref_mut(),
                        qsa_pooled_keys.as_deref_mut(),
                    )
                    && slot < kcs.len()
                    && slot < pks.len()
                {
                    let idx_dim = qsa.indexer_dim;
                    let kpool = qsa.pool_size.max(1);
                    let idx_rotary_dim = full.rotary_dim.min(idx_dim) & !1;
                    let ik = to_dtype(
                        s,
                        &prefill_linear_proj(
                            s,
                            Some(&self.bank),
                            "model.layers.0.self_attn.indexer_k_proj.weight",
                            &qsa.indexer_k_proj,
                            &input,
                        )?,
                        DType::F32,
                    )?;
                    let kv_pos = i32_slice_to_tensor(s, &positions_1d, [n])?;
                    let mut new_pool_scratch = s.alloc([n, idx_dim], DType::F32)?;
                    let mut new_pool_ids = s.alloc([n], DType::I32)?;
                    let mut new_pool_pos4 = s.alloc([4 * n], DType::I32)?;
                    ggml_qsa_scatter_and_pool_norm(
                        s,
                        &ik,
                        &kv_pos,
                        qsa.indexer_k_norm.weight.as_ref().map(|w| w.as_tensor()),
                        cfg.rms_norm_eps,
                        cfg.zero_centered_rmsnorm,
                        &mut kcs[slot],
                        &mut new_pool_scratch,
                        &mut new_pool_ids,
                        &mut new_pool_pos4,
                        kpool,
                    )?;
                    apply_qsa_rope_in_place(
                        s,
                        &mut new_pool_scratch.view([n, 1, idx_dim])?,
                        &new_pool_pos4,
                        None,
                        cfg,
                        idx_dim,
                        1,
                        idx_rotary_dim,
                        full.rope_theta,
                    )?;
                    ggml_qsa_scatter_pooled(s, &new_pool_scratch, &new_pool_ids, &mut pks[slot])?;
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    /// Populate real draft KV (`mtp_k`, `mtp_v`) and draft QSA indexer keys (`mtp_indexer_k`) on
    /// CPU [`VerifyPositionOutput`] rows so CPU sessions exercise identical isolated draft KV &
    /// draft QSA caching (and clean prefix snapshots/rollbacks) as the CUDA path.
    pub(super) fn populate_cpu_verify_outputs(
        &self,
        ctx: &StepCtx,
        base_pos: usize,
        tokens: &[u32],
        initial_pending_h: &[f32],
        outputs: &mut [VerifyTokenOutputs],
    ) -> Result<()> {
        let n = tokens.len().min(outputs.len());
        if n == 0 {
            return Ok(());
        }
        let cfg = &self.model.config;
        let d = cfg.hidden_size;
        let carry_dim = cfg.mtp_carry_dim();
        let has_hc = cfg.has_hyper_connections();
        let eps = cfg.rms_norm_eps;
        let add_one = cfg.zero_centered_rmsnorm;
        let layer = &self.model.layers[0];
        let full = match &layer.attention {
            DecoderAttention::Full(f) => f.as_ref(),
            DecoderAttention::Qsa(q) => &q.full,
            DecoderAttention::GatedDeltaNet(_) => {
                return Err(Error::Config("NextN CPU ingest expects Full or QSA attention".into()));
            }
        };
        let kp = full
            .k_proj
            .as_ref()
            .ok_or_else(|| Error::Config("NextN missing k_proj".into()))?;
        let vp = full
            .v_proj
            .as_ref()
            .ok_or_else(|| Error::Config("NextN missing v_proj".into()))?;
        let nkv = full.num_kv_heads;
        let hd = full.head_dim;

        let mut prev_h = if initial_pending_h.len() == carry_dim {
            initial_pending_h.to_vec()
        } else {
            vec![0.0_f32; carry_dim]
        };

        for i in 0..n {
            let tok = tokens[i];
            let pos = base_pos + i;
            let next_carry = outputs[i].mtp_next_pending_h.clone();
            let (k_vals, v_vals, idx_k_vals) = ctx.scope(|s| {
                let prev_t = s.from_host_f32(&prev_h, [1, carry_dim])?;
                let projected = self.project(s, &[tok], &prev_t)?;
                let x_norm = if has_hc {
                    let hc_attn = layer
                        .hc_attn
                        .as_ref()
                        .ok_or_else(|| Error::Config("NextN HC layer missing hc_attn".into()))?;
                    let (mixed, _inject) = hc_mix_plain(s, &projected, hc_attn, eps, add_one)?;
                    mixed
                } else {
                    rms_norm_match_weight_dtype(s, &layer.input_layernorm, &projected.view([1, 1, d])?)?
                };
                let x_2d = x_norm.view([1, d])?;
                let mut k_4d =
                    linear_forward_match_weight_dtype(s, kp, &x_2d)?.view([1, 1, nkv, hd])?;
                let v_4d =
                    linear_forward_match_weight_dtype(s, vp, &x_2d)?.view([1, 1, nkv, hd])?;
                if let Some(ref kn) = full.k_norm {
                    k_4d = rms_norm_match_weight_dtype(s, kn, &k_4d)?;
                }
                let mut k_vals = s.to_host_f32(&k_4d)?;
                apply_rope_host_at_positions(
                    &mut k_vals,
                    1,
                    nkv,
                    hd,
                    full.rotary_dim,
                    full.rope_theta,
                    false,
                    cfg.rope_is_neox,
                    pos,
                    cfg.mrope_layout,
                    cfg.mrope_section,
                    None,
                );
                let v_vals = s.to_host_f32(&v_4d)?;
                let idx_k_vals = if let DecoderAttention::Qsa(qsa) = &layer.attention {
                    let ik = to_dtype(
                        s,
                        &linear_forward_match_weight_dtype(s, &qsa.indexer_k_proj, &x_2d)?,
                        DType::F32,
                    )?;
                    s.to_host_f32(&ik)?
                } else {
                    Vec::new()
                };
                Ok((k_vals, v_vals, idx_k_vals))
            })?;
            outputs[i].mtp_k = k_vals;
            outputs[i].mtp_v = v_vals;
            if !idx_k_vals.is_empty() {
                outputs[i].mtp_indexer_k = idx_k_vals;
            }
            if next_carry.len() == carry_dim {
                prev_h = next_carry;
            }
        }
        Ok(())
    }

    /// Execute one CPU draft step (reading/updating ONLY a scratch [`MtpBlockState`]), returning
    /// `(draft_token, next_carry_row)`. Used on CPU so deterministic tests exercise the full
    /// faithful Qwen4Exp MTP 1-layer HC + QSA + MoE block with isolated draft KV & draft QSA cache.
    fn step_cpu(
        &self,
        ctx: &StepCtx,
        token: u32,
        previous: &[f32],
        pos: usize,
        mtp_state: &mut crate::state_machine::MtpBlockState,
    ) -> Result<(u32, Vec<f32>)> {
        let cfg = &self.model.config;
        let d = cfg.hidden_size;
        let has_hc = cfg.has_hyper_connections();
        let carry_dim = cfg.mtp_carry_dim();
        let eps = cfg.rms_norm_eps;
        let add_one = cfg.zero_centered_rmsnorm;
        let layer = &self.model.layers[0];

        let prev_t = ctx.from_host_f32(previous, [1, carry_dim])?;
        let projected = self.project(ctx, &[token], &prev_t)?;
        let (mut res_hc_opt, mut h_opt) = if has_hc {
            (Some(projected), None)
        } else {
            (None, Some(projected.view([1, 1, d])?))
        };

        // 1. Pre-attention mix (`hc_attn` or `input_layernorm`).
        let (x_norm, attn_inject) = if let Some(ref res_hc) = res_hc_opt {
            let hc_attn = layer
                .hc_attn
                .as_ref()
                .ok_or_else(|| Error::Config("NextN HC layer missing hc_attn".into()))?;
            let (mixed, inject) = hc_mix_plain(ctx, res_hc, hc_attn, eps, add_one)?;
            (mixed, Some(inject))
        } else {
            (
                rms_norm_match_weight_dtype(ctx, &layer.input_layernorm, h_opt.as_ref().unwrap())?,
                None,
            )
        };
        let x_2d = x_norm.view([1, d])?;

        // 2. Draft attention (Full or QSA) using ONLY `mtp_state` KV & `mtp_state.mtp_indexer`!
        let full = match &layer.attention {
            DecoderAttention::Full(f) => f.as_ref(),
            DecoderAttention::Qsa(q) => &q.full,
            DecoderAttention::GatedDeltaNet(_) => {
                return Err(Error::Config("NextN CPU draft expects Full or QSA attention".into()));
            }
        };
        let mut qsa_allowed_row: Option<Vec<bool>> = None;
        let mut draft_idx_k = vec![0.0_f32; mtp_state.mtp_indexer.indexer_dim];
        if let DecoderAttention::Qsa(qsa) = &layer.attention {
            let idim = qsa.indexer_dim;
            let n_idx_h = qsa.indexer_num_heads;
            let kpool = qsa.pool_size.max(1);
            let idx_rotary_dim = full.rotary_dim.min(idim) & !1;
            let iq_raw = to_dtype(
                ctx,
                &linear_forward_match_weight_dtype(ctx, &qsa.indexer_q_proj, &x_2d)?,
                DType::F32,
            )?;
            let ik_raw = to_dtype(
                ctx,
                &linear_forward_match_weight_dtype(ctx, &qsa.indexer_k_proj, &x_2d)?,
                DType::F32,
            )?;
            draft_idx_k = ctx.to_host_f32(&ik_raw)?;
            let mut scratch_idx = mtp_state.mtp_indexer.clone();
            scratch_idx
                .append_position(std::slice::from_ref(&draft_idx_k))
                .map_err(|e| Error::Runtime(format!("NextN draft QSA update failed: {e}")))?;
            let n_pools = scratch_idx.pooled_keys[0].len();
            if n_pools > 0 {
                let kv_len = pos + 1;
                let mut pooled_flat = Vec::with_capacity(n_pools * idim);
                for pk in &scratch_idx.pooled_keys[0] {
                    pooled_flat.extend_from_slice(pk);
                }
                let pooled_mean = ctx.from_host_f32(&pooled_flat, [1, n_pools, 1, idim])?;
                let mut pooled_norm =
                    rms_norm_match_weight_dtype(ctx, &qsa.indexer_k_norm, &pooled_mean)?
                        .view([n_pools, 1, idim])?;
                let pool_pos_i64: Vec<i64> = (0..n_pools).map(|p| (p * kpool) as i64).collect();
                let pool_pos4_i32: Vec<i32> = pool_pos_i64.iter().map(|&p| p as i32).collect::<Vec<_>>().repeat(4);
                let d_pool_pos4 = i32_slice_to_tensor(ctx, &pool_pos4_i32, [4 * n_pools])?;
                apply_qsa_rope_in_place(
                    ctx, &mut pooled_norm, &d_pool_pos4, Some(&pool_pos_i64),
                    cfg, idim, 1, idx_rotary_dim, full.rope_theta,
                )?;
                let pooled_2d = pooled_norm.view([n_pools, idim])?;
                let iq_4d = rms_norm_match_weight_dtype(
                    ctx, &qsa.indexer_q_norm, &iq_raw.view([1, 1, n_idx_h, idim])?,
                )?;
                let mut iq_vals = ctx.to_host_f32(&iq_4d)?;
                apply_rope_host_at_positions(
                    &mut iq_vals, 1, n_idx_h, idim, idx_rotary_dim, full.rope_theta,
                    false, cfg.rope_is_neox, pos, cfg.mrope_layout, cfg.mrope_section, None,
                );
                let iq_3d = ctx.from_host_f32(&iq_vals, [1, n_idx_h, idim])?;
                let d_pos = i32_slice_to_tensor(ctx, &[pos as i32], [1])?;
                let mut scores = ctx.alloc([1, n_pools], DType::F32)?;
                ggml_lightning_indexer(ctx, &iq_3d, &pooled_2d, &d_pos, &mut scores, kpool)?;
                let mut topk_ids = ctx.alloc([1, n_pools], DType::I32)?;
                qsa_argsort_descending_i32(ctx, &scores, &mut topk_ids)?;
                let mut mask = ctx.alloc([1, kv_len], DType::F32)?;
                ggml_qsa_build_mask_from_topk(
                    ctx, &topk_ids, &scores, &d_pos, &mut mask, qsa.top_k_blocks.max(1), kpool,
                )?;
                let mask_vals = ctx.to_host_f32(&mask)?;
                qsa_allowed_row = Some(mask_vals.iter().map(|&v| v > f32::NEG_INFINITY).collect());
            }
        }

        // Project Q/K/V + QK-norm + RoPE at `pos`, attend against `mtp_state.{k,v}_cache` + current token.
        let nh = full.num_heads;
        let nkv = full.num_kv_heads;
        let hd = full.head_dim;
        let gqa_group = nh / nkv;
        let q_lin = linear_forward_match_weight_dtype(ctx, &full.q_proj, &x_2d)?;
        let qg = q_lin.view([1, nh, hd * 2])?;
        let mut q_4d = contiguous(ctx, &qg.narrow(2, 0, hd)?)?.view([1, 1, nh, hd])?;
        let attn_gate = contiguous(ctx, &qg.narrow(2, hd, hd)?)?.view([1, 1, nh * hd])?;
        if let Some(ref qn) = full.q_norm {
            q_4d = rms_norm_match_weight_dtype(ctx, qn, &q_4d)?;
        }
        let mut q_vals = ctx.to_host_f32(&q_4d)?;
        apply_rope_host_at_positions(
            &mut q_vals, 1, nh, hd, full.rotary_dim, full.rope_theta,
            false, cfg.rope_is_neox, pos, cfg.mrope_layout, cfg.mrope_section, None,
        );
        let kp = full.k_proj.as_ref().ok_or_else(|| Error::Config("NextN missing k_proj".into()))?;
        let vp = full.v_proj.as_ref().ok_or_else(|| Error::Config("NextN missing v_proj".into()))?;
        let mut k_4d = linear_forward_match_weight_dtype(ctx, kp, &x_2d)?.view([1, 1, nkv, hd])?;
        let v_4d = linear_forward_match_weight_dtype(ctx, vp, &x_2d)?.view([1, 1, nkv, hd])?;
        if let Some(ref kn) = full.k_norm {
            k_4d = rms_norm_match_weight_dtype(ctx, kn, &k_4d)?;
        }
        let mut k_vals = ctx.to_host_f32(&k_4d)?;
        apply_rope_host_at_positions(
            &mut k_vals, 1, nkv, hd, full.rotary_dim, full.rope_theta,
            false, cfg.rope_is_neox, pos, cfg.mrope_layout, cfg.mrope_section, None,
        );
        let v_vals = ctx.to_host_f32(&v_4d)?;

        let scale = 1.0_f32 / (hd as f32).sqrt();
        let mut out_vals = vec![0.0_f32; nh * hd];
        let past_len = mtp_state.k_cache.len().min(pos);
        for h_q in 0..nh {
            let h_kv = h_q / gqa_group;
            let q_vec = &q_vals[h_q * hd..(h_q + 1) * hd];
            let mut scores = Vec::with_capacity(past_len + 1);
            let mut max_sc = f32::NEG_INFINITY;
            for p_idx in 0..=past_len {
                if let Some(ref allowed) = qsa_allowed_row
                    && !allowed.get(p_idx).copied().unwrap_or(false)
                {
                    continue;
                }
                let k_row = if p_idx < past_len {
                    &mtp_state.k_cache[p_idx][h_kv * hd..(h_kv + 1) * hd]
                } else {
                    &k_vals[h_kv * hd..(h_kv + 1) * hd]
                };
                let dot: f32 = q_vec.iter().zip(k_row).map(|(&a, &b)| a * b).sum();
                let sc = dot * scale;
                if sc > max_sc {
                    max_sc = sc;
                }
                scores.push((p_idx, sc));
            }
            let mut sum = 0.0_f32;
            let mut ws = Vec::with_capacity(scores.len());
            for (p_idx, sc) in scores {
                let e = (sc - max_sc).exp();
                sum += e;
                ws.push((p_idx, e));
            }
            let inv = if sum > 0.0 { 1.0_f32 / sum } else { 0.0_f32 };
            let dst = &mut out_vals[h_q * hd..(h_q + 1) * hd];
            for (p_idx, w) in ws {
                let v_row = if p_idx < past_len {
                    &mtp_state.v_cache[p_idx][h_kv * hd..(h_kv + 1) * hd]
                } else {
                    &v_vals[h_kv * hd..(h_kv + 1) * hd]
                };
                for di in 0..hd {
                    dst[di] += (w * inv) * v_row[di];
                }
            }
        }
        let attn_gated = sigmoid_mul(
            ctx,
            &ctx.from_host_f32(&out_vals, [1, 1, nh * hd])?,
            &to_dtype(ctx, &attn_gate, DType::F32)?,
        )?;
        let o_out = to_dtype(
            ctx,
            &linear_forward_match_weight_dtype(ctx, &full.o_proj, &attn_gated.view([1, nh * hd])?)?,
            DType::F32,
        )?
        .view([1, 1, d])?;

        if let (Some(res_hc), Some(inject)) = (res_hc_opt.as_mut(), attn_inject.as_ref()) {
            hc_combine_in_place(ctx, res_hc, &o_out, inject)?;
        } else if let Some(h) = h_opt.as_mut() {
            add_in_place(ctx, h, &o_out)?;
        }

        // 3. FFN (`hc_ffn` or `post_attention_layernorm` + Dense/MoE).
        let (x_ffn, ffn_inject) = if let Some(ref res_hc) = res_hc_opt {
            let hc_ffn = layer
                .hc_ffn
                .as_ref()
                .ok_or_else(|| Error::Config("NextN HC layer missing hc_ffn".into()))?;
            let (mixed, inject) = hc_mix_plain(ctx, res_hc, hc_ffn, eps, add_one)?;
            (mixed, Some(inject))
        } else {
            (
                rms_norm_match_weight_dtype(
                    ctx, &layer.post_attention_layernorm, h_opt.as_ref().unwrap(),
                )?,
                None,
            )
        };
        let ffn_out = match &layer.ffn {
            DecoderFfn::Dense(dense) => incremental_dense_mlp(ctx, 0, dense, &x_ffn, 1, d, None)?,
            DecoderFfn::Moe(moe) => incremental_moe_mlp(ctx, moe, &x_ffn, 1, d)?,
        };
        if let (Some(res_hc), Some(inject)) = (res_hc_opt.as_mut(), ffn_inject.as_ref()) {
            hc_combine_in_place(ctx, res_hc, &ffn_out, inject)?;
        } else if let Some(h) = h_opt.as_mut() {
            add_in_place(ctx, h, &ffn_out)?;
        }

        // 4. Carry row BEFORE output HC head + logits via `output_hc` (or `final_norm`) -> `lm_head`.
        let (h_final_2d, next_carry) = if let Some(ref res_hc) = res_hc_opt {
            let carry = ctx.to_host_f32(&res_hc.view([1, carry_dim])?)?;
            let ohc = self
                .model
                .output_hc
                .as_ref()
                .ok_or_else(|| Error::Config("NextN HC missing output_hc".into()))?;
            let h_final = hc_head_mix_plain(ctx, res_hc, ohc, eps, add_one)?.view([1, d])?;
            (h_final, carry)
        } else {
            let h_final = rms_norm_match_weight_dtype(
                ctx, &self.model.final_norm, h_opt.as_ref().unwrap(),
            )?
            .view([1, d])?;
            let carry = ctx.to_host_f32(&h_final)?;
            (h_final, carry)
        };
        let logits_t = self.model.lm_head_forward(ctx, &h_final_2d)?;
        let logits = ctx.to_host_f32(&logits_t)?;
        let mut best_id = 0u32;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate().take(cfg.vocab_size) {
            if v > best_v {
                best_v = v;
                best_id = i as u32;
            }
        }
        mtp_state
            .append_token(k_vals, v_vals, draft_idx_k, next_carry.clone())
            .map_err(|e| Error::Runtime(format!("NextN CPU scratch state append failed: {e}")))?;
        Ok((best_id, next_carry))
    }
}

enum ProposerBackend {
    Cuda {
        kv: DeviceKvCache,
        bufs: DecodeGraphBuffers,
    },
    Cpu {
        mtp_state: crate::state_machine::MtpBlockState,
    },
}

pub(crate) struct Proposer {
    head: std::sync::Arc<NextnBlock>,
    backend: ProposerBackend,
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
        let cfg = &self.head.model.config;
        let has_hc = cfg.has_hyper_connections();
        let carry_dim = cfg.mtp_carry_dim();
        if previous.len() != carry_dim {
            return Err(Error::Config("invalid NextN draft carry length".into()));
        }
        match &mut self.backend {
            ProposerBackend::Cuda { kv, bufs } => {
                if self.pos.saturating_add(k) > kv.kv_capacity() {
                    return Err(Error::Config("invalid NextN draft position".into()));
                }
                let mut token = anchor;
                let mut drafts = Vec::with_capacity(k);
                for i in 0..k {
                    ctx.scope(|s| {
                        let carry = if i == 0 {
                            s.from_host_f32(previous, [1, carry_dim])?
                        } else if has_hc {
                            bufs.d_res_hc
                                .as_ref()
                                .ok_or_else(|| Error::Config("NextN HC missing d_res_hc".into()))?
                                .view([1, carry_dim])?
                        } else {
                            bufs.d_norm.clone()
                        };
                        let projected = self.head.project(s, &[token], &carry)?;
                        if has_hc {
                            let res_hc = bufs
                                .d_res_hc
                                .as_mut()
                                .ok_or_else(|| Error::Config("NextN HC missing d_res_hc".into()))?;
                            copy_into(s, &projected, res_hc)?;
                        } else {
                            copy_into(s, &projected, &mut bufs.d_hidden)?;
                        }
                        bufs.upload_step_inputs(s, &[token], &[(self.pos + i) as i32])?;
                        record_cuda_whole_token_decode_graph_inner(
                            s,
                            &self.head.model,
                            &self.head.bank,
                            kv,
                            bufs,
                            None,
                            None,
                        )?;
                        let data = s.to_host_bytes(&bufs.d_argmax_id)?;
                        token = u32::from_le_bytes(
                            data.as_slice().try_into().map_err(|_| {
                                Error::Runtime("NextN sampler returned invalid ID".into())
                            })?,
                        );
                        drafts.push(token);
                        Ok(())
                    })?;
                }
                Ok(drafts)
            }
            ProposerBackend::Cpu { mtp_state } => {
                let mut token = anchor;
                let mut carry = previous.to_vec();
                let mut drafts = Vec::with_capacity(k);
                for i in 0..k {
                    let (next_tok, next_carry) = ctx.scope(|s| {
                        self.head.step_cpu(s, token, &carry, self.pos + i, mtp_state)
                    })?;
                    drafts.push(next_tok);
                    token = next_tok;
                    carry = next_carry;
                }
                Ok(drafts)
            }
        }
    }
}

impl QwenDecodeSession {
    /// Pre-load and cache [`NextnBlock`] on this session so prefills never rebuild it inside TTFT.
    pub fn warm_nextn(&mut self, model: &QwenLmModel, bank: Option<&GgmlWeightBank>) -> Result<()> {
        self.warm_nextn_with_draft(model, bank, None)
    }

    /// Pre-load and cache [`NextnBlock`] from either embedded tensors in `target_bank` OR a
    /// separate `--mtp-only` `draft_bank`.
    pub fn warm_nextn_with_draft(
        &mut self,
        model: &QwenLmModel,
        target_bank: Option<&GgmlWeightBank>,
        draft_bank: Option<&GgmlWeightBank>,
    ) -> Result<()> {
        if let Some(target_bank) = target_bank {
            let _ = self.nextn_with_draft(model, target_bank, draft_bank)?;
        }
        Ok(())
    }

    /// Reset KV position, recurrent/conv/PLE history, and host decode state to `0` while keeping
    /// fixed-VA persistent KV/decode buffers, captured CUDA graphs, and cached [`NextnBlock`].
    pub fn reset(&mut self, ctx: &StepCtx, model: &QwenLmModel, grammar: Option<GrammarState>) -> Result<()> {
        if ctx.is_capturing() || !std::sync::Arc::ptr_eq(&self.engine, ctx.engine()) {
            return Err(Error::Config("QwenDecodeSession::reset requires the owning engine outside capture".into()));
        }
        let state_cfg = decode_state_config_from_model(&model.config, self.session.decode.step_mode, self.kv_cache.kv_capacity());
        let mut sm = DecodeStateMachine::new(state_cfg, grammar)
            .map_err(|e| Error::Config(format!("DecodeStateMachine reset failed: {e}")))?;
        if let Some(ref ple) = model.config.ple {
            sm.set_ple_exact_params(ple);
        }
        self.kv_cache.reset(ctx)?;
        self.buffers_by_m.get_mut(&1)
            .ok_or_else(|| Error::Config("QwenDecodeSession::reset: missing m=1 buffers".into()))?
            .clear_history(ctx)?;
        self.session = ChatSessionState::new(self.session.session_id.clone(), sm);
        self.last_committed_token = None;
        self.decode_rope_pos_delta = 0;
        Ok(())
    }

    pub(super) fn nextn(
        &mut self,
        model: &QwenLmModel,
        bank: &GgmlWeightBank,
    ) -> Result<Option<std::sync::Arc<NextnBlock>>> {
        self.nextn_with_draft(model, bank, None)
    }

    pub(super) fn nextn_with_draft(
        &mut self,
        model: &QwenLmModel,
        target_bank: &GgmlWeightBank,
        draft_bank: Option<&GgmlWeightBank>,
    ) -> Result<Option<std::sync::Arc<NextnBlock>>> {
        if let Some(ref cached) = self.nextn {
            return Ok(Some(cached.clone()));
        }
        let has_cuda_slot =
            self.engine.is_cuda() && self.kv_cache.plan().layers.len() > model.config.num_hidden_layers;
        let can_load_cpu = !self.engine.is_cuda()
            && self.session.decode.step_mode.draft_len() > 0
            && supported(&model.config)
            && (model.config.mtp.is_some() || draft_bank.is_some());
        if !has_cuda_slot && !can_load_cpu {
            return Ok(None);
        }
        self.nextn = Some(std::sync::Arc::new(NextnBlock::load_from_banks(
            model,
            target_bank,
            draft_bank,
        )?));
        Ok(self.nextn.clone())
    }

    pub(crate) fn proposer_with_draft(
        &mut self,
        model: &QwenLmModel,
        target_bank: &GgmlWeightBank,
        draft_bank: Option<&GgmlWeightBank>,
    ) -> Result<Proposer> {
        let head = self.nextn_with_draft(model, target_bank, draft_bank)?.ok_or_else(|| {
            Error::Unsupported("trained NextN requires a session with a draft slot".into())
        })?;
        let has_cuda_slot =
            self.engine.is_cuda() && self.kv_cache.plan().layers.len() > model.config.num_hidden_layers;
        let backend = if has_cuda_slot {
            let mut bufs = self.buffers_by_m[&1].clone();
            if let Some(slot) = head.draft_qsa_slot {
                if slot >= bufs.d_qsa_key_caches.len() || slot >= bufs.d_qsa_pooled_keys.len() {
                    return Err(Error::Config(format!(
                        "NextN missing draft QSA cache slot {slot} (allocated {})",
                        bufs.d_qsa_key_caches.len()
                    )));
                }
                bufs.d_qsa_key_caches = vec![bufs.d_qsa_key_caches[slot].clone()];
                bufs.d_qsa_pooled_keys = vec![bufs.d_qsa_pooled_keys[slot].clone()];
                bufs.qsa_pool_sizes = vec![bufs.qsa_pool_sizes[slot]];
            }
            ProposerBackend::Cuda {
                kv: self.kv_cache.draft_view(head.base_layers)?,
                bufs,
            }
        } else {
            ProposerBackend::Cpu {
                mtp_state: self.session.decode.mtp.clone(),
            }
        };
        Ok(Proposer {
            head,
            backend,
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
        if self.kv_cache.plan().layers.len() <= model.config.num_hidden_layers {
            return Ok(());
        }
        if let Some(bank) = bank
            && let Some(head) = self.nextn(model, bank)?
        {
            let n = tokens.len();
            let carry_dim = model.config.mtp_carry_dim();
            let hidden = rows
                .get(..n)
                .ok_or_else(|| Error::Config("missing target NextN rows".into()))?;
            let previous = &self.session.decode.mtp.pending_h;
            let start = self.session.decode.pos_c;
            let b1 = self
                .buffers_by_m
                .get_mut(&1)
                .ok_or_else(|| Error::Config("catch_up: missing m=1 buffers".into()))?;
            ctx.scope(|s| {
                let h = s.from_host_f32(&hidden.concat(), [n, carry_dim])?;
                head.ingest_with_qsa(
                    s,
                    &mut self.kv_cache,
                    Some(&mut b1.d_qsa_key_caches),
                    Some(&mut b1.d_qsa_pooled_keys),
                    start,
                    tokens,
                    previous,
                    &h,
                    None,
                )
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
            let row = if let Some(ref res_hc) = b.d_res_hc {
                ctx.to_host_f32(&res_hc.view([1, model.config.mtp_carry_dim()])?)?
            } else {
                ctx.to_host_f32(&b.d_norm)?
            };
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
        session.decode_rope_pos_delta = 17;
        session.reset(&ctx, &model, None).unwrap();
        assert_eq!(session.decode_rope_pos_delta, 0);
        assert_eq!(session.decode_pos_offset(), 0);
        assert_eq!((session.kv_cache.va_fingerprint(), session.kv_cache.seq_len(), session.kv_cache.stale_rows()), (fp_before, 0, 12));
        assert!(std::sync::Arc::ptr_eq(&first, &session.nextn(&model, &bank).unwrap().unwrap()));
    }

    fn build_qwen4exp_mtp_banks(
        ctx: &StepCtx,
        model: &QwenLmModel,
    ) -> (GgmlWeightBank, GgmlWeightBank, GgmlWeightBank) {
        let cfg = &model.config;
        let d = cfg.hidden_size;
        let hc = cfg.hyper_connection_count;
        let hc_dim = hc * d;
        let lr = cfg.hyper_connection_low_rank;
        let nextn_idx = cfg.num_hidden_layers;
        let pfx = format!("model.layers.{nextn_idx}.");

        let mut target_only = GgmlWeightBank::new();
        let emb_shape = model.embed_tokens.as_tensor().shape().to_vec();
        let emb_vals = ctx.to_host_f32(model.embed_tokens.as_tensor()).unwrap();
        let mut emb_dev = ctx.alloc_persistent(emb_shape.as_slice(), DType::F32).unwrap();
        ctx.upload_f32_into(&mut emb_dev, &emb_vals).unwrap();
        target_only
            .register_plain_tensor("model.embed_tokens.weight", emb_shape, emb_dev)
            .unwrap();
        if let Some(ref lh) = model.lm_head {
            let lh_shape = lh.weight.as_tensor().shape().to_vec();
            let lh_vals = ctx.to_host_f32(lh.weight.as_tensor()).unwrap();
            let mut lh_dev = ctx.alloc_persistent(lh_shape.as_slice(), DType::F32).unwrap();
            ctx.upload_f32_into(&mut lh_dev, &lh_vals).unwrap();
            target_only
                .register_plain_tensor("lm_head.weight", lh_shape, lh_dev)
                .unwrap();
        } else {
            target_only.tie_lm_head_to_embed_tokens_if_missing();
        }

        let num_heads = cfg.num_attention_heads;
        let LayerAttentionKind::QsaSparseAttention {
            num_kv_heads,
            head_dim,
            indexer_num_heads,
            indexer_dim,
            ..
        } = cfg.layer_attention[1]
        else {
            panic!("expected QSA at layer 1 of tiny Qwen4Exp");
        };
        let LayerFfnKind::MoeSwiGlu {
            num_experts,
            expert_intermediate_size,
            shared_expert_intermediate_size,
            ..
        } = cfg.layer_ffn[1]
        else {
            panic!("expected MoE at layer 1 of tiny Qwen4Exp");
        };
        let sh_inter = shared_expert_intermediate_size.unwrap();

        let mut draft_specs: Vec<(String, Vec<usize>)> = vec![
            (format!("{pfx}nextn.enorm.weight"), vec![d]),
            (format!("{pfx}nextn.hnorm.weight"), vec![hc_dim]),
            (format!("{pfx}nextn.eh_proj.weight"), vec![d, 2 * d]),
            (format!("{pfx}nextn.hc_head_norm.weight"), vec![hc_dim]),
            (format!("{pfx}nextn.hc_head_down.weight"), vec![lr, hc_dim]),
            (format!("{pfx}nextn.hc_head_up.weight"), vec![hc_dim, lr]),
            (format!("{pfx}hc_attn.norm.weight"), vec![hc_dim]),
            (format!("{pfx}hc_attn.down_inject.weight"), vec![lr + hc, hc_dim]),
            (format!("{pfx}hc_attn.up.weight"), vec![hc_dim, lr]),
            (format!("{pfx}hc_ffn.norm.weight"), vec![hc_dim]),
            (format!("{pfx}hc_ffn.down.weight"), vec![lr, hc_dim]),
            (format!("{pfx}hc_ffn.inject.weight"), vec![hc, hc_dim]),
            (format!("{pfx}hc_ffn.up.weight"), vec![hc_dim, lr]),
            (format!("{pfx}self_attn.q_proj.weight"), vec![num_heads * head_dim * 2, d]),
            (format!("{pfx}self_attn.k_proj.weight"), vec![num_kv_heads * head_dim, d]),
            (format!("{pfx}self_attn.v_proj.weight"), vec![num_kv_heads * head_dim, d]),
            (format!("{pfx}self_attn.o_proj.weight"), vec![d, num_heads * head_dim]),
            (format!("{pfx}self_attn.q_norm.weight"), vec![head_dim]),
            (format!("{pfx}self_attn.k_norm.weight"), vec![head_dim]),
            (format!("{pfx}self_attn.indexer_q_proj.weight"), vec![indexer_num_heads * indexer_dim, d]),
            (format!("{pfx}self_attn.indexer_k_proj.weight"), vec![indexer_dim, d]),
            (format!("{pfx}self_attn.indexer_q_norm.weight"), vec![indexer_dim]),
            (format!("{pfx}self_attn.indexer_k_norm.weight"), vec![indexer_dim]),
            (format!("{pfx}mlp.gate.weight"), vec![num_experts, d]),
            (format!("{pfx}mlp.experts.gate_proj.weight"), vec![num_experts, expert_intermediate_size, d]),
            (format!("{pfx}mlp.experts.up_proj.weight"), vec![num_experts, expert_intermediate_size, d]),
            (format!("{pfx}mlp.experts.down_proj.weight"), vec![num_experts, d, expert_intermediate_size]),
            (format!("{pfx}mlp.shared_expert.gate_proj.weight"), vec![sh_inter, d]),
            (format!("{pfx}mlp.shared_expert.up_proj.weight"), vec![sh_inter, d]),
            (format!("{pfx}mlp.shared_expert.down_proj.weight"), vec![d, sh_inter]),
            (format!("{pfx}mlp.shared_expert_gate.weight"), vec![1, d]),
        ];

        let mut draft_only = GgmlWeightBank::new();
        let mut embedded = GgmlWeightBank::new();
        for key in target_only.keys() {
            let w = target_only.get(key).unwrap();
            embedded
                .register_plain_tensor(key.to_owned(), w.logical_shape.clone(), w.tensor.clone())
                .unwrap();
        }
        for (idx, (name, shape)) in draft_specs.drain(..).enumerate() {
            let n: usize = shape.iter().product();
            let is_norm = name.contains("norm");
            let vals: Vec<f32> = (0..n)
                .map(|j| {
                    let s = ((idx * 131 + j * 17 + 5) as f32 * 0.13).sin();
                    if is_norm { 0.9 + 0.15 * s } else { 0.12 * s }
                })
                .collect();
            let mut dev = ctx.alloc_persistent(shape.as_slice(), DType::F32).unwrap();
            ctx.upload_f32_into(&mut dev, &vals).unwrap();
            draft_only.register_plain_tensor(name.clone(), shape.clone(), dev.clone()).unwrap();
            embedded.register_plain_tensor(name, shape, dev).unwrap();
        }
        (target_only, draft_only, embedded)
    }

    #[test]
    fn pr_l3b_qwen4exp_embedded_and_separate_mtp_only_draft_bank_parity_and_qsa_isolation() {
        use crate::mtp::{MtpDisableReason, MtpGenerateRequest, MtpSpeculativeDecoder};
        use crate::moe_stream::MemoryRegime;

        let engine = Engine::cpu(SmArch::Sm120);
        let mut ctx = StepCtx::with_engine(engine.clone(), 8 * 1024 * 1024).unwrap();
        let cfg = QwenLmConfig::tiny_for_arch(QwenArch::Qwen4Exp);
        assert!(supported(&cfg), "Qwen4Exp must be enabled in nextn::supported");
        let model = QwenLmModel::load(
            cfg.clone(),
            &WeightLoader::synthetic_on(engine, QuantLane::Bf16, 909),
        )
        .unwrap();
        let (target_only, draft_only, embedded) = build_qwen4exp_mtp_banks(&ctx, &model);
        let draft_arc = std::sync::Arc::new(draft_only);

        // 1. Verify embedded AND separate `--mtp-only` draft loading + clean disable when absent.
        let head_emb = NextnBlock::load_from_banks(&model, &embedded, None).expect("embedded Qwen4Exp NextnBlock");
        let head_sep = NextnBlock::load_from_banks(&model, &target_only, Some(draft_arc.as_ref()))
            .expect("separate --mtp-only Qwen4Exp NextnBlock");
        assert_eq!(head_emb.draft_qsa_slot, head_sep.draft_qsa_slot);
        assert!(head_emb.draft_qsa_slot.is_some(), "Qwen4Exp NextN must reserve its own draft QSA slot");

        let dec_absent = MtpSpeculativeDecoder::new(&model, Some(&target_only), 2, MemoryRegime::Resident).unwrap();
        assert!(!dec_absent.is_enabled());
        assert_eq!(dec_absent.disabled_reason(), Some(MtpDisableReason::NoMtpWeightsInCheckpoint));

        let mut dec_emb = MtpSpeculativeDecoder::new(&model, Some(&embedded), 2, MemoryRegime::Resident).unwrap();
        assert!(dec_emb.is_enabled() && dec_emb.disabled_reason().is_none() && dec_emb.active_steps() == 2);

        let mut dec_sep = MtpSpeculativeDecoder::new_with_draft(
            &model,
            Some(&target_only),
            Some(std::sync::Arc::clone(&draft_arc)),
            2,
            MemoryRegime::Resident,
        )
        .unwrap();
        assert!(dec_sep.is_enabled() && dec_sep.disabled_reason().is_none() && dec_sep.active_steps() == 2);

        // 2. Verify faithful `NextnBlock::project` math (`RMSNorm_{hc*d}(hnorm)` + repeated `enorm` -> `eh_proj`).
        let d = cfg.hidden_size;
        let hc = cfg.hyper_connection_count;
        let hc_dim = cfg.mtp_carry_dim();
        let prev_h: Vec<f32> = (0..hc_dim).map(|i| ((i as f32) * 0.23).sin() * 0.7).collect();
        let prev_t = ctx.from_host_f32(&prev_h, [1, hc_dim]).unwrap();
        let proj_emb = ctx.to_host_f32(&head_emb.project(&ctx, &[5], &prev_t).unwrap()).unwrap();
        let proj_sep = ctx.to_host_f32(&head_sep.project(&ctx, &[5], &prev_t).unwrap()).unwrap();
        assert_eq!(proj_emb, proj_sep, "embedded vs separate --mtp-only project() must be bit-identical");

        // Exact scalar reference for `NextnBlock::project` (`qwen4exp.cpp:649-658`).
        let eps = f64::from(cfg.rms_norm_eps);
        let add_one = if cfg.zero_centered_rmsnorm { 1.0_f64 } else { 0.0_f64 };
        let w_enorm = ctx.to_host_f32(&head_emb.bank.get("nextn.enorm.weight").unwrap().tensor).unwrap();
        let w_hnorm = ctx.to_host_f32(&head_emb.bank.get("nextn.hnorm.weight").unwrap().tensor).unwrap();
        let w_eh = ctx.to_host_f32(&head_emb.bank.get("nextn.eh_proj.weight").unwrap().tensor).unwrap();
        let emb_all = ctx.to_host_f32(model.embed_tokens.as_tensor()).unwrap();
        let emb_row = &emb_all[5 * d..6 * d];
        let e_ms: f64 = emb_row.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / d as f64;
        let e_rrms = 1.0 / (e_ms + eps).sqrt();
        let e_norm: Vec<f64> = (0..d)
            .map(|c| f64::from(emb_row[c]) * e_rrms * (f64::from(w_enorm[c]) + add_one))
            .collect();
        // Single RMS across the ENTIRE `hc * d` residual (`qwen4exp.cpp:331` / `649`)!
        let h_ms: f64 = prev_h.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / hc_dim as f64;
        let h_rrms = 1.0 / (h_ms + eps).sqrt();
        let mut ref_proj = vec![0.0_f32; hc_dim];
        for s in 0..hc {
            let mut cat_eh = Vec::with_capacity(2 * d);
            cat_eh.extend_from_slice(&e_norm);
            for c in 0..d {
                let idx = s * d + c;
                cat_eh.push(f64::from(prev_h[idx]) * h_rrms * (f64::from(w_hnorm[idx]) + add_one));
            }
            for o in 0..d {
                let dot: f64 = (0..2 * d).map(|k| cat_eh[k] * f64::from(w_eh[o * 2 * d + k])).sum();
                ref_proj[s * d + o] = dot as f32;
            }
        }
        let max_diff = proj_emb.iter().zip(&ref_proj).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-5, "NextnBlock::project != scalar RMSNorm_{{hc*d}} + eh_proj ref: {max_diff}");

        // 3. Speculative verify & rollback parity vs undrafted greedy, PLUS draft QSA cache isolation
        //    AND clean prefix snapshot/restore!
        let prompt = vec![1u32, 3, 5, 7, 9, 11]; // 6 tokens > kpool=4 so pool 0 is completed!
        let gen_len = 8usize;

        // (A) Undrafted greedy baseline.
        let mut base_sess = QwenDecodeSession::new(
            &ctx, &model, "q4-base", 901, DecodeStepMode::SingleStepOverlap, KvDType::F16, 64, None, false,
        ).unwrap();
        let mut base_logits = base_sess.prefill_prompt(&ctx, &model, Some(&target_only), &prompt).unwrap();
        let mut base_tokens = Vec::new();
        for _ in 0..gen_len {
            let (s, nl) = base_sess
                .step_from_logits(&mut ctx, &model, Some(&target_only), &base_logits, SamplingParams::greedy(), None, None)
                .unwrap();
            base_tokens.extend_from_slice(&s.committed_tokens);
            base_logits = nl;
        }

        // (B) Embedded Qwen4Exp MTP speculative decode (`k = 2`).
        let mut emb_sess = QwenDecodeSession::new(
            &ctx, &model, "q4-emb-mtp", 902, DecodeStepMode::HostSyncMtp { draft_len: 2 }, KvDType::F16, 64, None, false,
        ).unwrap();
        let emb_req = MtpGenerateRequest {
            max_new_tokens: gen_len,
            sampling: SamplingParams::greedy(),
            ..MtpGenerateRequest::default()
        };
        let emb_report = dec_emb
            .generate(&mut ctx, &mut emb_sess, &model, Some(&embedded), &prompt, &emb_req)
            .unwrap();
        assert_eq!(emb_report.generated_tokens, base_tokens, "embedded Qwen4Exp MTP greedy MUST match undrafted baseline");
        assert!(dec_emb.stats().total_drafts_proposed > 0, "embedded MTP must actually propose drafts");

        // (C) Separate `--mtp-only` draft bank MTP speculative decode (`k = 2`) + QSA isolation + prefix snapshot!
        let mut sep_sess = QwenDecodeSession::new(
            &ctx, &model, "q4-sep-mtp", 903, DecodeStepMode::HostSyncMtp { draft_len: 2 }, KvDType::F16, 64, None, false,
        ).unwrap();
        sep_sess.warm_nextn_with_draft(&model, Some(&target_only), Some(draft_arc.as_ref())).unwrap();
        let sep_logits = sep_sess.prefill_prompt(&ctx, &model, Some(&target_only), &prompt).unwrap();

        // Draft QSA indexer cache MUST be populated AND strictly isolated from target QSA indexer cache!
        assert_eq!(sep_sess.session.decode.mtp.mtp_indexer.key_cache[0].len(), prompt.len());
        assert_eq!(sep_sess.session.decode.mtp.mtp_indexer.pooled_keys[0].len(), prompt.len() / 4);
        assert_ne!(
            sep_sess.session.decode.mtp.mtp_indexer.key_cache[0][0],
            sep_sess.session.decode.qsa_indexer.key_cache[0][0],
            "draft QSA indexer keys MUST be isolated from target QSA indexer keys"
        );

        // Capture prefix snapshot at pos=6, advance speculative steps, restore snapshot, and verify exact bit restore!
        let snap = sep_sess
            .capture_prefix_snapshot(crate::tests::sample_chat_prefix_key(prompt.clone()))
            .unwrap();
        let snap_draft_raw = sep_sess.session.decode.mtp.mtp_indexer.key_cache[0].clone();
        let snap_draft_pooled = sep_sess.session.decode.mtp.mtp_indexer.pooled_keys[0].clone();
        let snap_pending_h = sep_sess.session.decode.mtp.pending_h.clone();

        let mut cur_logits = sep_logits;
        let mut sep_tokens = Vec::new();
        while sep_tokens.len() < gen_len {
            let (st, nl) = dec_sep
                .step_from_logits(&mut ctx, &mut sep_sess, &model, Some(&target_only), &cur_logits, SamplingParams::greedy(), None, None)
                .unwrap();
            for &t in &st.committed_tokens {
                if sep_tokens.len() < gen_len {
                    sep_tokens.push(t);
                }
            }
            cur_logits = nl;
        }
        assert_eq!(sep_tokens, base_tokens, "separate --mtp-only Qwen4Exp MTP greedy MUST match undrafted baseline");
        assert!(dec_sep.stats().total_drafts_proposed > 0, "separate draft bank must propose drafts");
        assert!(sep_sess.session.decode.mtp.mtp_indexer.key_cache[0].len() > prompt.len());

        // Restore prefix snapshot and confirm draft KV, draft QSA cache, and pending_h all revert cleanly!
        sep_sess.restore_prefix_snapshot(&ctx, &snap).unwrap();
        assert_eq!(sep_sess.session.decode.pos_c, prompt.len());
        assert_eq!(sep_sess.session.decode.mtp.mtp_indexer.key_cache[0], snap_draft_raw);
        assert_eq!(sep_sess.session.decode.mtp.mtp_indexer.pooled_keys[0], snap_draft_pooled);
        assert_eq!(sep_sess.session.decode.mtp.pending_h, snap_pending_h);
    }
}

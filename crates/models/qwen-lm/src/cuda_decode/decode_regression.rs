use super::*;
use crate::config::QwenArch;
use strassen::{QuantLane, SmArch, engine::Engine, weights::WeightLoader};

#[test]
fn ring_keeps_rows_needed_by_earliest_verify_query() {
    let mut cfg = QwenLmConfig::tiny_for_arch(QwenArch::Gemma4);
    for attn in &mut cfg.layer_attention {
        if let LayerAttentionKind::FullAttention {
            sliding_window: Some(w),
            ..
        } = attn
        {
            *w = 128;
        }
    }
    let plan = KvCachePlan::from_config(&cfg, KvDType::F16, 512, 4, 1).unwrap();
    let sl = plan.slot_for_layer(0).unwrap();
    // At query 127 the earliest key is still 0. Scatter of 128..130 must not overwrite it.
    let rows: BTreeSet<_> = (0..131).map(|p| sl.physical_slot_for(p).unwrap()).collect();
    assert_eq!(rows.len(), 131);
}

#[test]
fn unequal_recurrent_dimensions_are_invalid() {
    let mut cfg = QwenLmConfig::tiny_for_arch(QwenArch::Qwen4Exp);
    if let LayerAttentionKind::GatedDeltaNet { value_head_dim, .. } = &mut cfg.layer_attention[0] {
        *value_head_dim *= 2;
    }
    assert!(cfg.validate().is_err());
}

#[test]
fn empty_prefix_reset_clears_dirty_history_without_moving_it() {
    let engine = Engine::cpu(SmArch::Sm89);
    let ctx = StepCtx::with_engine(engine.clone(), 1 << 22).unwrap();
    let model = QwenLmModel::load(
        QwenLmConfig::tiny_for_arch(QwenArch::Qwen4Exp),
        &WeightLoader::synthetic_on(engine, QuantLane::Bf16, 3),
    )
    .unwrap();
    let mut session = QwenDecodeSession::new(
        &ctx,
        &model,
        "history",
        4,
        DecodeStepMode::HostSyncMtp { draft_len: 2 },
        KvDType::F16,
        128,
        None,
        false,
    )
    .unwrap();
    let empty = session
        .capture_prefix_snapshot(crate::tests::sample_chat_prefix_key(vec![]))
        .unwrap();
    let b = session.buffers_by_m.get_mut(&1).unwrap();
    let mut histories = b
        .d_gdn_states
        .iter()
        .chain(&b.d_gdn_conv_states)
        .chain(&b.d_ple_conv_history)
        .cloned()
        .collect::<Vec<_>>();
    assert_eq!(histories.len(), 3);
    for tensor in &mut histories {
        ctx.upload_f32_into(tensor, &vec![42.; tensor.numel()])
            .unwrap();
    }
    session.restore_prefix_snapshot(&ctx, &empty).unwrap();
    for tensor in histories {
        assert!(ctx.to_host_f32(&tensor).unwrap().iter().all(|&v| v == 0.0));
    }
}

#[test]
fn bulk_prefill_must_not_drop_past_kv_or_sparse_attention() {
    let engine = Engine::cpu(SmArch::Sm89);
    let ctx = StepCtx::with_engine(engine.clone(), 1 << 22).unwrap();
    for (arch, pos) in [(QwenArch::Qwen3, 3), (QwenArch::Qwen4Exp, 0)] {
        let model = QwenLmModel::load(
            QwenLmConfig::tiny_for_arch(arch),
            &WeightLoader::synthetic_on(engine.clone(), QuantLane::Bf16, 4),
        )
        .unwrap();
        let result = prefill_cuda_impl(
            &ctx,
            &model,
            &GgmlWeightBank::new(),
            &[3, 4],
            model.layers.len(),
            pos,
            true,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        );
        assert!(
            matches!(result, Err(Error::Unsupported(ref reason)) if reason.contains("incremental")),
            "bulk prefill at {pos} for {arch:?} must require the incremental path"
        );
    }
}

#[test]
fn physical_mask_wraps_across_row_zero() {
    let cfg = QwenLmConfig::tiny_for_arch(QwenArch::Gemma4);
    let ctx = StepCtx::with_engine(Engine::cpu(SmArch::Sm89), 1 << 20).unwrap();
    let plan = KvCachePlan::from_config(&cfg, KvDType::F16, 384, 2, 1).unwrap();
    let mut b = DecodeGraphBuffers::allocate(&ctx, &cfg, &plan, 2).unwrap();
    b.upload_step_inputs(&ctx, &[3, 4], &[128, 129]).unwrap();
    let (mask, bound) = &b.ring_masks[&4];
    assert_eq!(ctx.to_host_bytes(bound).unwrap(), 128i32.to_le_bytes());
    let bits = ctx.to_host_bytes(mask).unwrap();
    for (i, row) in bits.chunks_exact(256).enumerate() {
        let live = row
            .as_chunks::<2>()
            .0
            .iter()
            .enumerate()
            .filter_map(|(p, b)| (u16::from_le_bytes(*b) == 0).then_some(p))
            .collect::<Vec<_>>();
        assert_eq!(
            live,
            if i == 0 {
                vec![0, 125, 126, 127]
            } else {
                vec![0, 1, 126, 127]
            }
        );
    }
}

#[test]
fn malformed_gdn_and_missing_routed_weights_fail_before_launch() {
    let mut cfg = QwenLmConfig::tiny_for_arch(QwenArch::Qwen4Exp);
    let bank = GgmlWeightBank::new();
    for (dim, conv, k_heads, v_heads) in [(16, 5, 2, 4), (16, 4, 1, 1), (8, 4, 4, 8)] {
        cfg.layer_attention[0] = LayerAttentionKind::GatedDeltaNet {
            num_k_heads: k_heads,
            num_v_heads: v_heads,
            key_head_dim: dim,
            value_head_dim: dim,
            conv_kernel_size: conv,
        };
        assert!(matches!(
            validate_decode_layers(&cfg, &bank, true),
            Err(Error::Unsupported(_))
        ));
    }
    cfg.layer_attention[0] = LayerAttentionKind::GatedDeltaNet {
        num_k_heads: 2,
        num_v_heads: 4,
        key_head_dim: 16,
        value_head_dim: 16,
        conv_kernel_size: 4,
    };
    validate_decode_layers(&cfg, &bank, true).unwrap();
    assert!(matches!(
        validate_decode_layers(&cfg, &bank, false),
        Err(Error::Weights(_))
    ));
    assert!(needs_incremental_prefill(&cfg, 0));
    let dense = QwenLmConfig::tiny_for_arch(QwenArch::Qwen3);
    assert!(!needs_incremental_prefill(&dense, 0));
    assert!(needs_incremental_prefill(&dense, 1));
}

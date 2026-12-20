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

fn prefix_fixture(seed: u64, name: &str, id: u64, mode: DecodeStepMode) -> (StepCtx, QwenDecodeSession) {
    let engine = Engine::cpu(SmArch::Sm89);
    let ctx = StepCtx::with_engine(engine.clone(), 1 << 22).unwrap();
    let model = QwenLmModel::load(
        QwenLmConfig::tiny_for_arch(QwenArch::Qwen4Exp),
        &WeightLoader::synthetic_on(engine, QuantLane::Bf16, seed),
    ).unwrap();
    let session = QwenDecodeSession::new(
        &ctx, &model, name, id, mode, KvDType::F16, 128, None, false,
    ).unwrap();
    (ctx, session)
}

#[test]
fn empty_prefix_reset_clears_dirty_history_without_moving_it() {
    let (ctx, mut session) = prefix_fixture(3, "history", 4, DecodeStepMode::HostSyncMtp { draft_len: 2 });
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
    for (arch, pos) in [(QwenArch::Qwen3, 3), (QwenArch::Qwen4Exp, 3)] {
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
            Default::default(),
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
    for (i, row) in bits.as_chunks::<256>().0.iter().enumerate() {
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
    // Qwen4Exp QSA now supports tiled bulk prefill at `base_pos == 0` (`qwen4exp.cpp:895-1214`),
    // while any non-zero `base_pos` still requires the incremental path so past KV isn't dropped.
    assert!(!needs_incremental_prefill(&cfg, 0));
    assert!(needs_incremental_prefill(&cfg, 1));
    let dense = QwenLmConfig::tiny_for_arch(QwenArch::Qwen3);
    assert!(!needs_incremental_prefill(&dense, 0));
    assert!(needs_incremental_prefill(&dense, 1));
}

#[test]
fn restore_reinstates_device_gdn_conv_ple_and_completed_indexer_pool() {
    let (ctx, mut session) = prefix_fixture(4, "prefix", 9, DecodeStepMode::SingleStepOverlap);
    for token in 1..=4 {
        session
            .session
            .decode
            .step_undrafted_device_token(token, None)
            .unwrap();
    }
    session.kv_cache.update_seq_len(&ctx, 4).unwrap();
    let b = &session.buffers_by_m[&1];
    let mut views = vec![
        b.d_gdn_states[0].clone(),
        b.d_gdn_conv_states[0].clone(),
        b.d_ple_conv_history.clone().unwrap(),
        b.d_qsa_key_caches[0].narrow(0, 0, 4).unwrap(),
        b.d_qsa_pooled_keys[0].narrow(0, 0, 1).unwrap(),
    ];
    let fill = |dst: &mut Tensor, value| {
        let src = ctx
            .from_host_f32(&vec![value; dst.numel()], dst.shape())
            .unwrap();
        copy_into(&ctx, &src, dst).unwrap();
    };
    for (i, dst) in views.iter_mut().enumerate() {
        fill(dst, i as f32 + 1.);
    }
    let snapshot = session
        .capture_prefix_snapshot(crate::tests::sample_chat_prefix_key(vec![1, 2, 3, 4]))
        .unwrap();
    for dst in &mut views {
        fill(dst, -5.);
    }
    session.model_id = 10;
    assert!(session.restore_prefix_snapshot(&ctx, &snapshot).is_err());
    assert!(
        ctx.to_host_f32(&views[0])
            .unwrap()
            .iter()
            .all(|&v| v == -5.)
    );
    session.model_id = 9;
    session.restore_prefix_snapshot(&ctx, &snapshot).unwrap();
    session.session.decode.mark_overrun(2);
    // Destroying the view inventory makes any attempt at readback fail first.
    session.buffers_by_m.remove(&1);
    assert!(matches!(
        session.capture_prefix_snapshot(crate::tests::sample_chat_prefix_key(vec![])),
        Err(StateMachineError::CannotSnapshotOverrun { .. })
    ));
    for (i, view) in views.iter().enumerate() {
        assert!(
            ctx.to_host_f32(view)
                .unwrap()
                .iter()
                .all(|&v| v == i as f32 + 1.)
        );
    }
}

#[test]
fn cr417_ring_zero_accept_preserves_all_committed_rows() {
    let mut cfg = QwenLmConfig::tiny_for_arch(QwenArch::Gemma4);
    for width in 1..=4 {
        let window = 129 - width;
        for attn in &mut cfg.layer_attention {
            if let LayerAttentionKind::FullAttention { sliding_window: Some(w), .. } = attn {
                *w = window;
            }
        }
        let plan = KvCachePlan::from_config(&cfg, KvDType::F16, 512, width, 1).unwrap();
        let slot = plan.slot_for_layer(0).unwrap();
        let committed: BTreeSet<_> = slot.visible_range(256).map(|i| slot.physical_slot_for(i).unwrap()).collect();
        for draft in 256..256+width {
            assert!(!committed.contains(&slot.physical_slot_for(draft).unwrap()));
        }
    }
}

#[test]
fn packed_recurrent_snapshot_keeps_independent_views_and_widths() -> Result<()> {
    let cfg = QwenLmConfig::tiny_for_arch(QwenArch::Qwen35);
    let ctx = StepCtx::with_engine(Engine::cpu(SmArch::Sm89), 1 << 22)?;
    let plan = KvCachePlan::from_config(&cfg, KvDType::F16, 128, 3, 1)?;
    let mut owner = DecodeGraphBuffers::allocate(&ctx, &cfg, &plan, 1)?;
    let mut sibling = DecodeGraphBuffers::allocate_with_shared_state(
        &ctx, &cfg, &plan, 3, Some(&owner.shared_state()),
    )?;
    let (live, saved) = owner.recurrent_pair.as_ref().expect("missing recurrent storage");
    assert_ne!(persistent_id(live)?, persistent_id(saved)?);
    for (i, t) in sibling.d_gdn_states.iter_mut().chain(&mut sibling.d_gdn_conv_states).enumerate() {
        assert_eq!(persistent_id(t)?, persistent_id(live)?);
        assert!(ctx.to_host_f32(t)?.iter().all(|x| *x == 0.0));
        ctx.upload_f32_into(t, &vec![i as f32 + 1.0; t.numel()])?;
    }
    owner.backup_gdn_states(&ctx)?;
    sibling.clear_history(&ctx)?;
    owner.restore_gdn_states(&ctx)?;
    for (i, t) in sibling.d_gdn_states.iter().chain(&sibling.d_gdn_conv_states).enumerate() {
        assert!(ctx.to_host_f32(t)?.iter().all(|x| *x == i as f32 + 1.0));
    }
    Ok(())
}

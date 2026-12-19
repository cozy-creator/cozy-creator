use super::*;

#[test]
fn cr401_qwen4_rejects_dense_projection_only_mtp() {
    let (engine, model) = load_tiny_model(QwenArch::Qwen4Exp, 101);
    let ctx = cpu_ctx(&engine);
    let d = model.config.hidden_size;
    let mut bank = GgmlWeightBank::new();
    bank.register_plain_tensor(
        "mtp.fc.weight",
        vec![d, 2 * d],
        ctx.alloc_persistent([d, 2 * d], DType::F32).unwrap(),
    )
    .unwrap();
    let decoder = crate::mtp::MtpSpeculativeDecoder::new(
        &model,
        Some(&bank),
        2,
        crate::moe_stream::MemoryRegime::Resident,
    );
    assert!(decoder.is_err() || !decoder.unwrap().is_enabled());
}

#[test]
fn cr401_ple_fp8_row_scales_apply_in_prefill_and_decode() {
    let ctx = cpu_ctx(&cpu_engine());
    let mut data = vec![0x38u8; 64 * 64]; // E4M3FN 1.0
    data[64] = 0xc0; // -2.0
    for i in 1..=64 {
        data.extend((i as f32).to_le_bytes());
    }
    let header = Header::new(
        vec![ObjectRef::of(&data)],
        None,
        vec![Component {
            name: "llm".into(),
            class: ClassRef::new("cozy", "1", "Qwen4"),
            config: WireConfig::new(),
            assets: BTreeMap::new(),
            config_file: None,
            tensors: vec![WireTensor {
                key: "per_layer_token_embd.weight".into(),
                dtype: WireDtype::BF16,
                shape: vec![64, 64],
                body: WireBody::Encoded {
                    encoding: Encoding::fp8_rowwise(),
                    parts: vec![
                        Part {
                            role: "weight".into(),
                            dtype: WireDtype::F8_E4M3,
                            shape: vec![64, 64],
                            chunk: 0,
                            offset: 0,
                            length: 4096,
                        },
                        Part {
                            role: "scale".into(),
                            dtype: WireDtype::F32,
                            shape: vec![64],
                            chunk: 0,
                            offset: 4096,
                            length: 256,
                        },
                    ],
                },
            }],
        }],
        Metadata::new(),
    )
    .unwrap();
    let bank = GgmlWeightBank::load_from_cozytensors_with_regime(
        &ctx,
        &header,
        "llm",
        false,
        false,
        |loc, dst| {
            let start = loc.offset as usize;
            dst.copy_from_slice(&data[start..start + dst.len()]);
            Ok(())
        },
    )
    .unwrap();
    let table = bank
        .host_ple()
        .expect("FP8 PLE must stage only active rows");
    let ids = [vec![1, 3], vec![1, 5]];
    let (unique, remap) = table.stage_unique_for_prefill(&ctx, &ids).unwrap();
    let unique = ctx.to_host_f32(&unique).unwrap();
    let mut staged = ctx.alloc_persistent([4, 64], DType::F32).unwrap();
    let mut hash = ctx.alloc_persistent([2, 2], DType::I32).unwrap();
    table
        .stage_for_decode_step(&ctx, &ids, &mut staged, &mut hash)
        .unwrap();
    let staged = ctx.to_host_f32(&staged).unwrap();
    let index = ctx.to_host_bytes(&remap).unwrap();
    for (i, expected) in [-4., 4., -4., 6.].into_iter().enumerate() {
        let row = u32::from_le_bytes(index[i * 4..i * 4 + 4].try_into().unwrap()) as usize;
        assert_eq!(unique[row * 64], expected);
        assert_eq!(staged[i * 64], expected);
    }
}

#[test]
fn cr401_device_verify_only_advances_accepted_rows() {
    for accepted in 0..=3 {
        let mut state = DecodeStateMachine::new(
            tiny_state_config(DecodeStepMode::HostSyncMtp { draft_len: 3 }),
            None,
        )
        .unwrap();
        state.step_undrafted_device_token(4, None).unwrap();
        let pre = state.ple_window.clone();
        let drafts = [8, 9, 10];
        state.begin_draft(&drafts).unwrap();
        let mut expected = drafts[..accepted].to_vec();
        expected.push(20);
        let one_pass = pre.hash_candidates(&expected);
        assert_eq!(
            pre.hash_after(&drafts[..accepted], &[20])[0],
            one_pass[accepted]
        );
        state.verify_draft(accepted, Some(20)).unwrap();
        let hidden: Vec<_> = (0..4)
            .map(|i| vec![i as f32 + 5.; state.mtp.hidden_dim])
            .collect();
        assert!(state.commit_device_verified(&[]).is_err());
        assert_eq!(state.pos_c, 1);
        assert_eq!(state.commit_device_verified(&hidden).unwrap(), expected);
        assert_eq!(state.pos_c, accepted + 2);
        assert_eq!(state.mtp.pending_h, hidden[accepted]);
        assert!(
            state
                .kv
                .k_cache
                .iter()
                .chain(&state.kv.v_cache)
                .all(Vec::is_empty)
        );
        assert!(state.qsa_indexer.key_cache.iter().all(Vec::is_empty));
        assert!(state.mtp.k_cache.is_empty());
        assert_eq!(state.qsa_indexer.seq_len(), state.pos_c);
        assert_eq!(state.ple_conv.pos_r, state.pos_c);
        assert!(
            state
                .gdn_layers
                .iter()
                .all(|g| g.pos_r == state.pos_c && g.n_keep == 0)
        );
    }
}

#[test]
fn cr401_disjoint_top_two_prefill_fits_two_slots() {
    use crate::moe_stream::{HostExpertStore, StreamedExpertPlan, StreamedExpertRuntime};
    use strassen::nn::moe_route_topk;
    let (engine, model) = load_tiny_model(QwenArch::Qwen4Exp, 417);
    let ctx = cpu_ctx(&engine);
    let store = HostExpertStore::from_model_f32(&ctx, &model).unwrap();
    let size = store.max_device_slot_bytes();
    let plan = StreamedExpertPlan::compute(
        &model.config,
        0,
        0,
        store.total_host_bytes(),
        size,
        0,
        Some(2 * size),
    )
    .unwrap();
    let mut rt = StreamedExpertRuntime::new(&ctx, plan, store).unwrap();
    let crate::model::DecoderFfn::Moe(moe) = &model.layers[0].ffn else {
        panic!("missing MoE")
    };
    let d = model.config.hidden_size;
    // Opposite input vectors invert all four router logits, forcing disjoint top-2 sets.
    let inputs = (0..d).map(|i| i as f32 * 0.013 + 0.1).collect::<Vec<_>>();
    let negative = inputs.iter().map(|x| -x).collect::<Vec<_>>();
    let x = ctx
        .from_host_f32(&[inputs, negative].concat(), [2, d])
        .unwrap();
    let routing = moe_route_topk(&ctx, &x, &moe.router_weight, 2).unwrap();
    assert_eq!(routing.active_experts().len(), 4);
    let actual = rt
        .execute_moe_layer_streamed(&ctx, 0, moe, &x, 2, d)
        .unwrap();
    assert_eq!(rt.stats().misses, 4);
    assert!(rt.stats().peak_slot_pool_bytes <= 2 * size);
    let mut expected = Vec::new();
    for i in 0..2 {
        let row = x.narrow(0, i, 1).unwrap();
        let single = rt
            .execute_moe_layer_streamed(&ctx, 0, moe, &row, 1, d)
            .unwrap();
        expected.extend(ctx.to_host_f32(&single).unwrap());
    }
    assert_eq!(ctx.to_host_f32(&actual).unwrap(), expected);
}

#[test]
fn cr401_device_indexer_tracks_positions_without_host_placeholders() {
    let mut state = DecodeStateMachine::new(
        tiny_state_config(DecodeStepMode::HostSyncMtp { draft_len: 3 }),
        None,
    )
    .unwrap();
    for tok in 0..12 {
        state.step_undrafted_device_token(tok, None).unwrap();
    }
    assert_eq!(state.qsa_indexer.seq_len(), 12);
    assert!(state.qsa_indexer.key_cache.iter().all(Vec::is_empty));
    assert!(state.mtp.mtp_indexer.key_cache.iter().all(Vec::is_empty));
}

#[test]
fn cr401_device_carry_width_mismatch_rejected_before_commit() {
    let mut state = DecodeStateMachine::new(
        tiny_state_config(DecodeStepMode::HostSyncMtp { draft_len: 3 }),
        None,
    )
    .unwrap();
    let width = state.mtp.hidden_dim;
    assert!(
        state
            .step_undrafted_device_token(1, Some(vec![4.; width + 1]))
            .is_err()
    );
    assert_eq!(state.pos_c, 0);
    assert_eq!(state.kv.kv_seq_len, 0);
    let (engine, model) = load_tiny_model(QwenArch::Qwen3, 17);
    let ctx = cpu_ctx(&engine);
    let d = model.config.hidden_size;
    let weights = crate::mtp::MtpWeights::from_plain_tensors(
        ctx.from_host_f32(&vec![1.; d * 2 * d], [d, 2 * d]).unwrap(),
        None,
        None,
        None,
        1e-6,
        false,
    )
    .unwrap();
    assert!(
        weights
            .predict_drafts(&ctx, &model, None, &vec![1.; d + 1], 1, 1)
            .is_err()
    );
}

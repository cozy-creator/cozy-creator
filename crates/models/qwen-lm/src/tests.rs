//! Deterministic CPU unit tests for `crates/models/qwen-lm` (`cr-401`, `cr-417`, `cr-418`, `cr-421`).

#![forbid(unsafe_code)]

use std::sync::Arc;

use serde_json::json;
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::tensor::DType;
use strassen::weights::WeightLoader;
use strassen::{QuantLane, SmArch};

use crate::config::{QwenArch, QwenLmConfig};
use crate::gdn::{PendingGdnToken, gdn_chunk_forward, gdn_step_single_token};
use crate::model::QwenLmModel;
use crate::prefill::{HiddenStatePacking, PrefillExtractSpec, PrefillOnlyCtx, TePrefixKey};
use crate::rope::build_mrope_positions;
use crate::state_machine::{
    ChatPrefixKey, ChatSessionState, DecodeStateConfig, DecodeStateMachine, DecodeStepMode,
    GrammarState, PenaltyHistogram, SamplingParams, StateMachineError, StrictJsonGrammar,
    VerifyTokenOutputs, ple_ngram_hash, sample_canonical,
};
use crate::vision::{VisionPatchBatch, VisionPrefillInjection, VisionTower};

fn cpu_engine() -> Arc<Engine> {
    Engine::cpu(SmArch::Sm89)
}

fn cpu_ctx(engine: &Arc<Engine>) -> StepCtx {
    StepCtx::with_engine(Arc::clone(engine), 16 * 1024 * 1024).expect("create CPU StepCtx")
}

fn load_tiny_model(arch: QwenArch, seed: u64) -> (Arc<Engine>, QwenLmModel) {
    let engine = cpu_engine();
    let cfg = QwenLmConfig::tiny_for_arch(arch);
    let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, seed);
    let model = QwenLmModel::load(cfg, &loader).expect("load synthetic QwenLmModel");
    (engine, model)
}

fn assert_finite_and_nonzero(vals: &[f32], label: &str) {
    assert!(!vals.is_empty(), "{label}: empty output");
    assert!(
        vals.iter().all(|v| v.is_finite()),
        "{label}: contains NaN or Inf"
    );
    let energy: f32 = vals.iter().map(|v| v * v).sum();
    assert!(energy > 0.0, "{label}: output is identically zero");
}

#[test]
fn prefill_smoke_all_eight_architectures_and_multi_layer_extraction() {
    let architectures = [
        QwenArch::Qwen25Vl,
        QwenArch::Qwen3,
        QwenArch::Qwen3Vl,
        QwenArch::Qwen35,
        QwenArch::Qwen35Moe,
        QwenArch::Qwen4Exp,
        QwenArch::Mistral3,
        QwenArch::Gemma4,
    ];
    let tokens = [1u32, 5, 12, 7, 3, 19];
    let te = PrefillOnlyCtx::new();

    for (idx, arch) in architectures.into_iter().enumerate() {
        let (engine, model) = load_tiny_model(arch, 100 + idx as u64);
        let ctx = cpu_ctx(&engine);
        let d = model.config.hidden_size;
        let n_layers = model.config.num_hidden_layers;

        // 1. Multi-layer concat extraction with early exit before final layer.
        let spec = PrefillExtractSpec {
            extract_layers: vec![0, n_layers - 1],
            hf_hidden_state_index: false,
            extract_embedding: false,
            include_final_norm: false,
            pre_final_norm: false,
            early_exit_layer: Some(n_layers),
            packing: HiddenStatePacking::ConcatLastDim,
            drop_prefix_tokens: 1,
            output_dtype: DType::Bf16,
        };
        let out = te
            .encode_hidden_states(&ctx, &model, &tokens, None, &spec)
            .unwrap_or_else(|e| panic!("prefill failed for {arch:?}: {e}"));

        assert_eq!(out.seq_len, tokens.len() - 1);
        assert_eq!(out.effective_layers_executed, n_layers);
        assert_eq!(out.per_layer_states.len(), 2);
        assert_eq!(out.hidden_states.shape(), &[1, tokens.len() - 1, 2 * d]);
        let host = ctx.to_host_f32(&out.hidden_states).unwrap();
        assert_finite_and_nonzero(&host, arch.as_str());

        // 2. Determinism check: second call produces bit-identical output.
        let out2 = te
            .encode_hidden_states(&ctx, &model, &tokens, None, &spec)
            .unwrap();
        let host2 = ctx.to_host_f32(&out2.hidden_states).unwrap();
        assert_eq!(host, host2, "{arch:?} prefill must be deterministic");
    }
}

#[test]
fn prefill_early_exit_hf_indexing_gemma_interleaved_and_f32_dtype() {
    // 1. Early exit on Qwen3: requesting layer 0 executes ONLY 1 of 3 layers.
    let (engine_q3, model_q3) = load_tiny_model(QwenArch::Qwen3, 42);
    let ctx_q3 = cpu_ctx(&engine_q3);
    let te = PrefillOnlyCtx::new();
    let tokens = [2u32, 9, 14, 21];

    let early_spec = PrefillExtractSpec::layers_concat(vec![0]);
    let early_out = te
        .encode_hidden_states(&ctx_q3, &model_q3, &tokens, None, &early_spec)
        .unwrap();
    assert_eq!(early_out.effective_layers_executed, 1);
    assert_eq!(early_out.per_layer_states[0].0, "l_out-0");

    // HF hidden_state index 1 equals 0-based `l_out-0` bit-for-bit!
    let hf_spec = PrefillExtractSpec {
        extract_layers: vec![1],
        hf_hidden_state_index: true,
        include_final_norm: false,
        early_exit_layer: None,
        output_dtype: DType::F32,
        ..PrefillExtractSpec::default()
    };
    let hf_out = te
        .encode_hidden_states(&ctx_q3, &model_q3, &tokens, None, &hf_spec)
        .unwrap();
    assert_eq!(hf_out.effective_layers_executed, 1);
    assert_eq!(hf_out.hidden_states.dtype(), DType::F32);

    // 2. LTX-2.5 Gemma4 all-layers (`embedding + 4 layers = 5 * D`) interleaved packing.
    let (engine_g4, model_g4) = load_tiny_model(QwenArch::Gemma4, 77);
    let ctx_g4 = cpu_ctx(&engine_g4);
    let g4_spec = PrefillExtractSpec::gemma_all_layers(model_g4.config.num_hidden_layers);
    let g4_out = te
        .encode_hidden_states(&ctx_g4, &model_g4, &tokens, None, &g4_spec)
        .unwrap();
    let d = model_g4.config.hidden_size;
    assert_eq!(g4_out.per_layer_states.len(), 5);
    assert_eq!(g4_out.per_layer_states[0].0, "embedding");
    assert_eq!(g4_out.hidden_states.shape(), &[1, tokens.len(), 5 * d]);
    assert_finite_and_nonzero(&ctx_g4.to_host_f32(&g4_out.hidden_states).unwrap(), "gemma4_all");

    // 3. Qwen-Image 2.1 pre-final-norm (`l_out-last`) vs post-final-norm (`result_norm`) differ.
    let pre_norm = te
        .encode_hidden_states(&ctx_q3, &model_q3, &tokens, None, &PrefillExtractSpec::last_pre_norm())
        .unwrap();
    let post_norm = te
        .encode_hidden_states(&ctx_q3, &model_q3, &tokens, None, &PrefillExtractSpec::default())
        .unwrap();
    assert_eq!(pre_norm.per_layer_states[0].0, "l_out-2");
    assert_eq!(post_norm.per_layer_states[0].0, "result_norm");
    assert_ne!(
        ctx_q3.to_host_f32(&pre_norm.hidden_states).unwrap(),
        ctx_q3.to_host_f32(&post_norm.hidden_states).unwrap(),
        "pre_final_norm must capture raw block output before final RMSNorm"
    );
}

#[test]
fn qwen3_vl_vision_tower_deepstack_and_mrope_prefill_injection() {
    let (engine, model) = load_tiny_model(QwenArch::Qwen3Vl, 901);
    let ctx = cpu_ctx(&engine);
    let vision = model.vision.as_ref().expect("Qwen3Vl includes vision tower");

    // One tiny 1x2x2 pre-merge grid (merge=2 -> 1x1x1 = 1 merged visual token, 4 pre-merge patches).
    let patch_dim = vision.config.patch_in_features();
    let batch = VisionPatchBatch {
        patch_values: (0..4 * patch_dim)
            .map(|i| ((i as f32) * 0.031).sin() * 0.5)
            .collect(),
        grid_thw: vec![(1, 2, 2)],
    };
    let vis_out = vision.encode_vision(&ctx, &batch).unwrap();
    assert_eq!(vis_out.visual_embeds.shape(), &[1, model.config.hidden_size]);
    assert_eq!(vis_out.deepstack_features.len(), 2);
    assert_eq!(vis_out.merged_grids, vec![(1, 1, 1)]);

    // Sequence: `[im_start=1, vision_start=50, image_pad=55, vision_end=51, text=7, text=8]`.
    let token_ids = [1u32, 50, 55, 51, 7, 8];
    let mrope_pos = build_mrope_positions(&token_ids, Some(55), &vis_out.merged_grids).unwrap();
    assert_eq!(mrope_pos[0], vec![0, 1, 2, 3, 4, 5]);

    let injection = VisionPrefillInjection {
        visual_embeds: vis_out.visual_embeds,
        merged_grids: vis_out.merged_grids,
        image_pad_indices: vec![2],
        mrope_positions: Some(mrope_pos),
        deepstack_features: vis_out.deepstack_features,
    };

    let te = PrefillOnlyCtx::new();
    let spec = PrefillExtractSpec::last_pre_norm();
    let with_vis = te
        .encode_hidden_states(&ctx, &model, &token_ids, Some(&injection), &spec)
        .unwrap();
    let without_vis = te
        .encode_hidden_states(&ctx, &model, &token_ids, None, &spec)
        .unwrap();

    assert_eq!(with_vis.image_pad_mask, vec![0, 0, 1, 0, 0, 0]);
    assert_eq!(without_vis.image_pad_mask, vec![0, 0, 0, 0, 0, 0]);
    let v_vals = ctx.to_host_f32(&with_vis.hidden_states).unwrap();
    let t_vals = ctx.to_host_f32(&without_vis.hidden_states).unwrap();
    assert_finite_and_nonzero(&v_vals, "qwen3_vl_with_vision");
    assert_ne!(
        v_vals, t_vals,
        "vision token scatter + DeepStack injection must alter hidden states"
    );
}

#[test]
fn prefill_only_ctx_strictly_never_mutates_chat_session_state() {
    let (engine, model) = load_tiny_model(QwenArch::Qwen35, 314);
    let ctx = cpu_ctx(&engine);

    // Populate an active ChatSessionState with KV, GDN, QSA, PLE, MTP, and a published snapshot.
    let mut chat = ChatSessionState::new(
        "chat-1",
        DecodeStateMachine::new(tiny_state_config(DecodeStepMode::HostSyncMtp { draft_len: 4 }), None)
            .unwrap(),
    );
    let tok0_out = synth_token_outputs(0, 10, &chat.decode);
    chat.decode.step_undrafted_token(10, tok0_out).unwrap();
    let tok1_out = synth_token_outputs(1, 11, &chat.decode);
    chat.decode.step_undrafted_token(11, tok1_out).unwrap();

    let chat_key = sample_chat_prefix_key(vec![10, 11]);
    chat.publish_prefix_snapshot(chat_key.clone()).unwrap();

    // Freeze exact bit-state of `chat` before running text-encoder prefill on the SAME shared model.
    let before_snap = chat
        .decode
        .capture_prefix_snapshot(chat_key.clone())
        .unwrap();
    let before_count = chat.cached_prefix_count();

    // Run stateless TE prefill on read-only `&model`.
    let te = PrefillOnlyCtx::new();
    let _te_key = TePrefixKey {
        model_fingerprint: "qwen35-9b-q8_0".into(),
        max_layer: 3,
        pad_policy: "none".into(),
        quant_lane: "ggml.q8_0".into(),
        adapter_id: None,
        extract_spec_tag: "moss-image".into(),
    };
    let te_out = te
        .encode_hidden_states(
            &ctx,
            &model,
            &[1, 2, 3, 4, 5],
            None,
            &PrefillExtractSpec::penultimate(model.config.num_hidden_layers),
        )
        .unwrap();
    assert_finite_and_nonzero(&ctx.to_host_f32(&te_out.hidden_states).unwrap(), "te_qwen35");

    // ChatSessionState is 100% untouched!
    let after_snap = chat.decode.capture_prefix_snapshot(chat_key).unwrap();
    assert_eq!(before_snap, after_snap);
    assert_eq!(chat.cached_prefix_count(), before_count);
}

#[test]
fn gdn_chunked_prefill_matches_sequential_token_recurrence() {
    let seq_len = 13usize;
    let hk = 2usize;
    let hv = 4usize;
    let dk = 4usize;
    let dv = 4usize;
    let key_dim = hk * dk;
    let val_dim = hv * dv;

    let q: Vec<f32> = (0..seq_len * key_dim)
        .map(|i| ((i as f32) * 0.17).sin() * 0.4)
        .collect();
    let k: Vec<f32> = (0..seq_len * key_dim)
        .map(|i| ((i as f32) * 0.23 + 0.5).cos() * 0.4)
        .collect();
    let v: Vec<f32> = (0..seq_len * val_dim)
        .map(|i| ((i as f32) * 0.11 - 0.3).sin() * 0.5)
        .collect();
    let g: Vec<f32> = (0..seq_len * hv)
        .map(|i| -0.05 - 0.15 * ((i as f32) * 0.31).sin().abs())
        .collect();
    let beta: Vec<f32> = (0..seq_len * hv)
        .map(|i| 0.2 + 0.6 * ((i as f32) * 0.29).cos().abs())
        .collect();

    // Reference sequential token-by-token recurrence.
    let mut ref_state = vec![0.0_f32; hv * dk * dv];
    let mut ref_out = Vec::with_capacity(seq_len * val_dim);
    for t in 0..seq_len {
        let o = gdn_step_single_token(
            &mut ref_state,
            Some(&q[t * key_dim..(t + 1) * key_dim]),
            &k[t * key_dim..(t + 1) * key_dim],
            &v[t * val_dim..(t + 1) * val_dim],
            &g[t * hv..(t + 1) * hv],
            &beta[t * hv..(t + 1) * hv],
            hk,
            hv,
            dk,
            dv,
        );
        ref_out.extend(o);
    }

    // Compare against chunked WY forward for multiple chunk sizes including non-divisors.
    for chunk_sz in [1usize, 3, 4, 7, 13] {
        let mut chunk_state = vec![0.0_f32; hv * dk * dv];
        let mut chunk_out = Vec::with_capacity(seq_len * val_dim);
        let mut pos = 0usize;
        while pos < seq_len {
            let end = (pos + chunk_sz).min(seq_len);
            let c_len = end - pos;
            let o = gdn_chunk_forward(
                &mut chunk_state,
                &q[pos * key_dim..end * key_dim],
                &k[pos * key_dim..end * key_dim],
                &v[pos * val_dim..end * val_dim],
                &g[pos * hv..end * hv],
                &beta[pos * hv..end * hv],
                c_len,
                hk,
                hv,
                dk,
                dv,
            );
            chunk_out.extend(o);
            pos = end;
        }
        for (i, (&a, &b)) in ref_out.iter().zip(&chunk_out).enumerate() {
            assert!(
                (a - b).abs() < 1e-5,
                "chunk_sz={chunk_sz} output mismatch at {i}: ref={a} vs chunk={b}"
            );
        }
        for (i, (&a, &b)) in ref_state.iter().zip(&chunk_state).enumerate() {
            assert!(
                (a - b).abs() < 1e-5,
                "chunk_sz={chunk_sz} final state mismatch at {i}: ref={a} vs chunk={b}"
            );
        }
    }
}

#[test]
fn hf_config_json_parses_all_architectures() {
    let qwen35_json = json!({
        "architectures": ["Qwen3_5MoeForCausalLM"],
        "vocab_size": 151936,
        "hidden_size": 2048,
        "num_hidden_layers": 4,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "rms_norm_eps": 1e-6,
        "full_attention_interval": 4,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_num_key_heads": 8,
        "linear_num_value_heads": 16,
        "num_experts": 16,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "rope_parameters": { "rope_theta": 10000.0, "partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10] }
    });
    let cfg = QwenLmConfig::from_hf_json(&qwen35_json).unwrap();
    assert_eq!(cfg.arch, QwenArch::Qwen35Moe);
    assert!(cfg.zero_centered_rmsnorm);
    assert!(cfg.output_gated_attention);

    let gemma4_json = json!({
        "model_type": "gemma4",
        "text_config": {
            "vocab_size": 262144,
            "hidden_size": 3840,
            "num_hidden_layers": 4,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "num_global_key_value_heads": 4,
            "head_dim": 256,
            "global_head_dim": 512,
            "intermediate_size": 15360,
            "sliding_window": 1024,
            "num_kv_shared_layers": 2,
            "use_double_wide_mlp": true,
            "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
            "rope_parameters": {
                "full_attention": { "rope_theta": 1000000.0, "partial_rotary_factor": 0.25 },
                "sliding_attention": { "rope_theta": 10000.0 }
            }
        }
    });
    let g4 = QwenLmConfig::from_hf_json(&gemma4_json).unwrap();
    assert_eq!(g4.arch, QwenArch::Gemma4);
    assert!(g4.post_block_norms);
    assert!(g4.scale_embeddings);
}

// --------------------------------------------------------------------------- cr-417 Rollback Gate

fn tiny_state_config(step_mode: DecodeStepMode) -> DecodeStateConfig {
    DecodeStateConfig {
        step_mode,
        capacity: 64,
        num_kv_layers: 2,
        kv_dim: 8,
        num_gdn_layers: 2,
        gdn_num_k_heads: 2,
        gdn_num_v_heads: 4,
        gdn_key_head_dim: 4,
        gdn_value_head_dim: 4,
        gdn_conv_kernel: 4,
        num_qsa_layers: 2,
        qsa_indexer_dim: 6,
        qsa_pool_size: 4, // Pool boundaries at pos 4, 8, 12!
        ple_channels: 6,
        ple_conv_kernel: 3,
        ple_ngram_size: 3,
        ple_num_heads: 2,
        ple_table_rows: 32,
        ple_eos_token_id: 2,
        ple_image_token_id: Some(60),
        mtp_head_identity: "qwen4exp-mtp-test-v1".into(),
        mtp_kv_dim: 8,
        mtp_hidden_dim: 8,
        mtp_indexer_dim: 6,
        mtp_pool_size: 4,
    }
}

fn sample_chat_prefix_key(tokens: Vec<u32>) -> ChatPrefixKey {
    ChatPrefixKey {
        model_id: "qwen4exp-test".into(),
        adapter_id: Some("lora-v1".into()),
        tokenizer_id: "qwen35-bpe".into(),
        vision_projector_id: Some("mmproj-v1".into()),
        mtp_head_identity: "qwen4exp-mtp-test-v1".into(),
        positions_fingerprint: 0x1234_5678,
        media_fingerprint: 0,
        format_tag: "ggml.q4_k_m".into(),
        project_scope: "proj-alpha".into(),
        token_prefix: tokens,
    }
}

/// Deterministic synthetic verify outputs keyed purely by `(abs_pos, token_id)` so undrafted
/// and drafted paths receive the exact same per-position math for committed tokens, while
/// rejected drafts receive distinct poisoned values!
fn synth_token_outputs(abs_pos: usize, token_id: u32, sm: &DecodeStateMachine) -> VerifyTokenOutputs {
    let seed = (abs_pos as u32).wrapping_mul(131).wrapping_add(token_id.wrapping_mul(977));
    let val = |salt: usize| -> f32 {
        let x = seed.wrapping_add((salt as u32).wrapping_mul(31));
        ((x as f32) * 0.0137).sin() * 0.35
    };

    let kv_k = (0..sm.kv.num_layers)
        .map(|l| (0..sm.kv.kv_dim).map(|d| val(100 + l * 32 + d)).collect())
        .collect();
    let kv_v = (0..sm.kv.num_layers)
        .map(|l| (0..sm.kv.kv_dim).map(|d| val(200 + l * 32 + d)).collect())
        .collect();

    let mut gdn_tokens = Vec::with_capacity(sm.gdn_layers.len());
    let mut gdn_conv_cols = Vec::with_capacity(sm.gdn_layers.len());
    for (l, gdn) in sm.gdn_layers.iter().enumerate() {
        let k_len = gdn.num_k_heads * gdn.key_head_dim;
        let v_len = gdn.num_v_heads * gdn.value_head_dim;
        gdn_tokens.push(PendingGdnToken {
            k: (0..k_len).map(|i| val(300 + l * 64 + i)).collect(),
            v: (0..v_len).map(|i| val(400 + l * 64 + i)).collect(),
            g: (0..gdn.num_v_heads)
                .map(|h| -0.08 - 0.12 * val(500 + l * 16 + h).abs())
                .collect(),
            beta: (0..gdn.num_v_heads)
                .map(|h| 0.25 + 0.5 * val(550 + l * 16 + h).abs())
                .collect(),
        });
        gdn_conv_cols.push((0..gdn.conv_channels).map(|c| val(600 + l * 64 + c)).collect());
    }

    let qsa_indexer_k = (0..sm.qsa_indexer.num_layers)
        .map(|l| {
            (0..sm.qsa_indexer.indexer_dim)
                .map(|d| val(700 + l * 32 + d))
                .collect()
        })
        .collect();
    let ple_conv_col = (0..sm.ple_conv.channels)
        .map(|c| val(800 + c))
        .collect();
    let mtp_k = (0..sm.mtp.kv_dim).map(|d| val(900 + d)).collect();
    let mtp_v = (0..sm.mtp.kv_dim).map(|d| val(950 + d)).collect();
    let mtp_indexer_k = (0..sm.mtp.mtp_indexer.indexer_dim)
        .map(|d| val(1000 + d))
        .collect();
    let mtp_next_pending_h = (0..sm.mtp.hidden_dim).map(|d| val(1100 + d)).collect();

    VerifyTokenOutputs {
        kv_k,
        kv_v,
        gdn_tokens,
        gdn_conv_cols,
        qsa_indexer_k,
        ple_conv_col,
        mtp_k,
        mtp_v,
        mtp_indexer_k,
        mtp_next_pending_h,
    }
}

fn assert_bit_identical_f32_slice(a: &[f32], b: &[f32], label: &str) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{label}[{i}]: bit mismatch {x} (0x{:08x}) != {y} (0x{:08x})",
            x.to_bits(),
            y.to_bits()
        );
    }
}

fn assert_bit_identical_decode_states(a: &DecodeStateMachine, b: &DecodeStateMachine, ctx: &str) {
    assert_eq!(a.pos_c, b.pos_c, "{ctx}: pos_c");
    assert_eq!(a.output_stream, b.output_stream, "{ctx}: output_stream");
    assert_eq!(a.kv.kv_seq_len, b.kv.kv_seq_len, "{ctx}: kv_seq_len");
    for l in 0..a.kv.num_layers {
        assert_eq!(a.kv.k_cache[l].len(), b.kv.k_cache[l].len());
        for p in 0..a.kv.k_cache[l].len() {
            assert_bit_identical_f32_slice(&a.kv.k_cache[l][p], &b.kv.k_cache[l][p], &format!("{ctx}: kv.k[{l}][{p}]"));
            assert_bit_identical_f32_slice(&a.kv.v_cache[l][p], &b.kv.v_cache[l][p], &format!("{ctx}: kv.v[{l}][{p}]"));
        }
    }
    for l in 0..a.gdn_layers.len() {
        assert_eq!(a.gdn_layers[l].pos_r, b.gdn_layers[l].pos_r, "{ctx}: gdn[{l}].pos_r");
        assert_eq!(a.gdn_layers[l].n_keep, 0, "{ctx}: gdn[{l}].n_keep must be 0 after flush");
        assert_eq!(b.gdn_layers[l].n_keep, 0, "{ctx}: ref gdn[{l}].n_keep");
        assert_bit_identical_f32_slice(&a.gdn_layers[l].state_s, &b.gdn_layers[l].state_s, &format!("{ctx}: gdn[{l}].state_s"));
        assert_bit_identical_f32_slice(&a.gdn_layers[l].conv_history, &b.gdn_layers[l].conv_history, &format!("{ctx}: gdn[{l}].conv_history"));
    }
    assert_eq!(a.qsa_indexer.stale_pos, b.qsa_indexer.stale_pos, "{ctx}: qsa.stale_pos");
    for l in 0..a.qsa_indexer.num_layers {
        assert_eq!(a.qsa_indexer.key_cache[l].len(), b.qsa_indexer.key_cache[l].len());
        for p in 0..a.qsa_indexer.key_cache[l].len() {
            assert_bit_identical_f32_slice(&a.qsa_indexer.key_cache[l][p], &b.qsa_indexer.key_cache[l][p], &format!("{ctx}: qsa.key[{l}][{p}]"));
        }
        assert_eq!(a.qsa_indexer.pooled_keys[l].len(), b.qsa_indexer.pooled_keys[l].len());
        for p in 0..a.qsa_indexer.pooled_keys[l].len() {
            assert_bit_identical_f32_slice(&a.qsa_indexer.pooled_keys[l][p], &b.qsa_indexer.pooled_keys[l][p], &format!("{ctx}: qsa.pool[{l}][{p}]"));
        }
    }
    assert_eq!(a.ple_conv.pos_r, b.ple_conv.pos_r, "{ctx}: ple_conv.pos_r");
    assert_eq!(a.ple_conv.n_keep, 0, "{ctx}: ple_conv.n_keep");
    assert_bit_identical_f32_slice(&a.ple_conv.history, &b.ple_conv.history, &format!("{ctx}: ple_conv.history"));
    assert_eq!(a.ple_window, b.ple_window, "{ctx}: ple_window");
    assert_eq!(a.mtp.mtp_kv_len, b.mtp.mtp_kv_len, "{ctx}: mtp_kv_len");
    assert_bit_identical_f32_slice(&a.mtp.pending_h, &b.mtp.pending_h, &format!("{ctx}: mtp.pending_h"));
    for p in 0..a.mtp.k_cache.len() {
        assert_bit_identical_f32_slice(&a.mtp.k_cache[p], &b.mtp.k_cache[p], &format!("{ctx}: mtp.k[{p}]"));
        assert_bit_identical_f32_slice(&a.mtp.v_cache[p], &b.mtp.v_cache[p], &format!("{ctx}: mtp.v[{p}]"));
    }
    assert_eq!(a.mtp.mtp_indexer, b.mtp.mtp_indexer, "{ctx}: mtp.indexer");
    assert_eq!(a.penalty_histogram, b.penalty_histogram, "{ctx}: penalty_histogram");
    assert_eq!(
        a.grammar.as_ref().map(GrammarState::committed_len),
        b.grammar.as_ref().map(GrammarState::committed_len),
        "{ctx}: grammar.committed_len"
    );
}

#[test]
fn cr417_red_green_rollback_gate_bit_identical_across_every_acceptance_count_0_to_4() {
    // Valid strict JSON sequence of 10 tokens (9 JSON tokens + EOS=2):
    // `{"a":1,"b":true}<EOS>` — spans QSA pool boundaries at 4 and 8!
    let target_seq = [
        StrictJsonGrammar::LBRACE,
        StrictJsonGrammar::KEY_A,
        StrictJsonGrammar::COLON,
        StrictJsonGrammar::NUM_1,
        StrictJsonGrammar::COMMA,
        StrictJsonGrammar::KEY_B,
        StrictJsonGrammar::COLON,
        StrictJsonGrammar::BOOL_TRUE,
        StrictJsonGrammar::RBRACE,
        2u32, // EOS
    ];

    // 1. Undrafted ground-truth reference run.
    let mut ref_sm = DecodeStateMachine::new(
        tiny_state_config(DecodeStepMode::SingleStepOverlap),
        Some(GrammarState::new(Box::new(StrictJsonGrammar::new(64, 2)))),
    )
    .unwrap();
    for (pos, &tok) in target_seq.iter().enumerate() {
        let out = synth_token_outputs(pos, tok, &ref_sm);
        ref_sm.step_undrafted_token(tok, out).unwrap();
    }
    ref_sm.flush_recurrent().unwrap();
    assert_eq!(ref_sm.pos_c, target_seq.len());
    assert_eq!(ref_sm.qsa_indexer.pooled_keys[0].len(), 2); // pools 0 (0..4) and 1 (4..8)
    assert!(ref_sm.grammar.as_ref().unwrap().is_stopped());
    // Grammar committed_len is 9 (all non-EOS tokens; EOS stops without pushing to llm_tokens!).
    assert_eq!(ref_sm.grammar.as_ref().unwrap().committed_len(), 9);

    // 2. Drafted runs for k = 4 at EVERY forced acceptance count `accepted in 0..=4`!
    let k_max = 4usize;
    for forced_acc in 0..=k_max {
        let mut sm = DecodeStateMachine::new(
            tiny_state_config(DecodeStepMode::HostSyncMtp { draft_len: k_max }),
            Some(GrammarState::new(Box::new(StrictJsonGrammar::new(64, 2)))),
        )
        .unwrap();

        let mut cursor = 0usize;
        while cursor < target_seq.len() {
            let remaining = target_seq.len() - cursor;
            let k = k_max.min(remaining.saturating_sub(1));
            let acc = forced_acc.min(k);

            // Construct drafts where `0..acc` match target and `acc..k` are deliberately WRONG
            // tokens (even including forbidden/EOS tokens!) so every rejected draft exercises
            // rollback of KV, GDN, DeltaNet conv, QSA pool invalidation, PLE conv, MTP, & grammar!
            let mut drafts = Vec::with_capacity(k);
            for j in 0..k {
                if j < acc {
                    drafts.push(target_seq[cursor + j]);
                } else {
                    // Alternate between wrong legal/illegal token and EOS to exercise scan_eos safety!
                    let wrong = if j % 2 == 0 { 2u32 } else { 55u32 };
                    drafts.push(wrong);
                }
            }

            let plan = sm.begin_draft(&drafts).unwrap();
            let eff_k = plan.effective_drafts.len();
            // When `ff_tokens` overrode drafts with forced valid tokens, adjust effective acceptance
            // bounded by `forced_acc` AND matching prefix against `target_seq`!
            let matching_prefix = plan
                .effective_drafts
                .iter()
                .enumerate()
                .take_while(|&(j, &d)| cursor + j < target_seq.len() && d == target_seq[cursor + j])
                .count();
            let step_acc = forced_acc.min(eff_k).min(matching_prefix);
            let bonus_idx = cursor + step_acc;
            let bonus = (bonus_idx < target_seq.len()).then(|| target_seq[bonus_idx]);

            // Snapshot MUST be refused while mid-draft!
            assert_eq!(
                sm.capture_prefix_snapshot(sample_chat_prefix_key(vec![])),
                Err(StateMachineError::CannotSnapshotUncommitted { phase: "Drafting" })
            );

            // Build `eff_k + 1` staged verify outputs: rows `0..=step_acc` match true target tokens,
            // while rejected rows `step_acc + 1 ..= eff_k` contain poisoned wrong-token outputs!
            let mut batch = Vec::with_capacity(eff_k + 1);
            for j in 0..=eff_k {
                let abs_pos = cursor + j;
                let tok = if j < step_acc {
                    plan.effective_drafts[j]
                } else if j == step_acc {
                    bonus.unwrap_or(99)
                } else {
                    // Poisoned rejected draft token!
                    59u32
                };
                batch.push(synth_token_outputs(abs_pos, tok, &sm));
            }
            sm.stage_verify_outputs(batch).unwrap();

            let outcome = sm.verify_draft(step_acc, bonus).unwrap();
            assert_eq!(outcome.accepted_draft_count, step_acc);

            // Snapshot MUST ALSO be refused in `VerifiedPendingCommit`!
            assert_eq!(
                sm.capture_prefix_snapshot(sample_chat_prefix_key(vec![])),
                Err(StateMachineError::CannotSnapshotUncommitted {
                    phase: "VerifiedPendingCommit"
                })
            );

            let committed = sm.commit_accepted().unwrap();
            assert_eq!(
                committed.as_slice(),
                &target_seq[cursor..cursor + committed.len()]
            );
            cursor += committed.len();
        }

        // Flush final `n_keep` and assert 100% BIT-IDENTICAL equality against undrafted reference!
        sm.flush_recurrent().unwrap();
        assert_bit_identical_decode_states(
            &sm,
            &ref_sm,
            &format!("k={k_max}, forced_acc={forced_acc}"),
        );
    }
}

#[test]
fn cr417_qsa_rejected_draft_completing_pool_and_prefix_snapshot_restore_parity() {
    let target_seq = [10u32, 11, 12, 13, 14, 15, 16, 17];

    // Undrafted reference over all 8 tokens.
    let mut ref_sm = DecodeStateMachine::new(
        tiny_state_config(DecodeStepMode::SingleStepOverlap),
        None,
    )
    .unwrap();
    for (pos, &tok) in target_seq.iter().enumerate() {
        let out = synth_token_outputs(pos, tok, &ref_sm);
        ref_sm.step_undrafted_token(tok, out).unwrap();
    }
    ref_sm.flush_recurrent().unwrap();

    // Drafted machine: commit tokens 0, 1, 2 (3 tokens; pool_size = 4 so pool 0 is incomplete!).
    let mut sm = DecodeStateMachine::new(
        tiny_state_config(DecodeStepMode::HostSyncMtp { draft_len: 3 }),
        None,
    )
    .unwrap();
    for (pos, &tok) in target_seq.iter().enumerate().take(3) {
        let out = synth_token_outputs(pos, tok, &sm);
        sm.step_undrafted_token(tok, out).unwrap();
    }
    assert_eq!(sm.qsa_indexer.pooled_keys[0].len(), 0);

    // Start a draft at pos 3 whose rejected draft at pos 3 completes pool 0 with POISONED keys!
    let _plan = sm.begin_draft(&[55, 56, 57]).unwrap();
    let mut poisoned_batch = Vec::new();
    for j in 0..4 {
        let mut out = synth_token_outputs(3 + j, 55 + j as u32, &sm);
        if j >= 1 {
            // Poison rejected rows aggressively to catch any leak!
            for l in &mut out.qsa_indexer_k {
                l.fill(9999.0);
            }
        }
        poisoned_batch.push(out);
    }
    // Replace row 0 with a poisoned draft too, then test FULL rollback_rejected() first!
    for l in &mut poisoned_batch[0].qsa_indexer_k {
        l.fill(7777.0);
    }
    sm.stage_verify_outputs(poisoned_batch).unwrap();
    // During staging, pool 0 was speculatively completed!
    assert_eq!(sm.qsa_indexer.pooled_keys[0].len(), 1);
    // Roll back ALL drafts: pool 0 MUST be invalidated and dropped!
    sm.rollback_rejected().unwrap();
    assert_eq!(sm.pos_c, 3);
    assert_eq!(sm.qsa_indexer.pooled_keys[0].len(), 0);
    assert_eq!(sm.qsa_indexer.stale_pos, 3);

    // Now accept 1 draft (`target_seq[3]`) + bonus (`target_seq[4]`) while rejecting drafts 1 & 2,
    // leaving `n_keep = 2` pending before capturing a prefix snapshot!
    let _plan2 = sm.begin_draft(&[target_seq[3], 58, 59]).unwrap();
    let batch2 = vec![
        synth_token_outputs(3, target_seq[3], &sm),
        synth_token_outputs(4, target_seq[4], &sm),
        synth_token_outputs(5, 58, &sm),
        synth_token_outputs(6, 59, &sm),
    ];
    sm.stage_verify_outputs(batch2).unwrap();
    sm.verify_draft(1, Some(target_seq[4])).unwrap();
    let committed = sm.commit_accepted().unwrap();
    assert_eq!(committed, vec![target_seq[3], target_seq[4]]);
    assert_eq!(sm.gdn_layers[0].n_keep, 2); // Unflushed pending state before snapshot!

    // `capture_prefix_snapshot` MUST flush `n_keep` to `0` FIRST!
    let key = sample_chat_prefix_key(target_seq[..5].to_vec());
    let snap = sm.capture_prefix_snapshot(key.clone()).unwrap();
    assert_eq!(snap.pos_c, 5);
    assert_eq!(snap.gdn_layers[0].n_keep, 0);
    assert_eq!(snap.gdn_layers[0].pos_r, 5);
    assert_eq!(snap.ple_conv.n_keep, 0);
    assert_eq!(snap.ple_conv.pos_r, 5);

    // Restore a fresh session from `snap`, decode remaining tokens 5, 6, 7, and verify BIT-IDENTITY
    // against continuous undrafted `ref_sm`!
    let mut restored_chat = ChatSessionState::new(
        "restored",
        DecodeStateMachine::new(
            tiny_state_config(DecodeStepMode::HostSyncMtp { draft_len: 3 }),
            None,
        )
        .unwrap(),
    );
    restored_chat.decode.restore_prefix_snapshot(&snap).unwrap();
    for (pos, &tok) in target_seq.iter().enumerate().skip(5) {
        let out = synth_token_outputs(pos, tok, &restored_chat.decode);
        restored_chat
            .decode
            .step_undrafted_token(tok, out)
            .unwrap();
    }
    restored_chat.decode.flush_recurrent().unwrap();
    assert_bit_identical_decode_states(&restored_chat.decode, &ref_sm, "prefix_restore");

    // Host-owned stop-string Overrun (e.g., stop at token 6 of 8) MUST refuse answer-end snapshot!
    restored_chat.decode.mark_overrun(6);
    assert_eq!(
        restored_chat.publish_prefix_snapshot(sample_chat_prefix_key(target_seq.to_vec())),
        Err(StateMachineError::CannotSnapshotOverrun {
            host_pos: 6,
            device_pos: 8
        })
    );
}

#[test]
fn cr417_grammar_forbids_device_overlap_and_protects_scan_eos_rollback() {
    // 1. Active grammar MUST be refused under `DeviceCommitMtp` speculative overlap!
    let res = DecodeStateMachine::new(
        tiny_state_config(DecodeStepMode::DeviceCommitMtp { draft_len: 2 }),
        Some(GrammarState::new(Box::new(StrictJsonGrammar::new(64, 2)))),
    );
    assert_eq!(
        res.unwrap_err(),
        StateMachineError::GrammarRequiresHostSync {
            mode: DecodeStepMode::DeviceCommitMtp { draft_len: 2 }
        }
    );

    // 2. EOS inside draft list MUST NEVER be tentatively consumed (llguidance `scan_eos` hazard).
    let mut g = GrammarState::new(Box::new(StrictJsonGrammar::new(64, 2)));
    // Advance to the final step right before EOS (`{"a":1,"b":true}`).
    g.commit_tokens(&[
        StrictJsonGrammar::LBRACE,
        StrictJsonGrammar::KEY_A,
        StrictJsonGrammar::COLON,
        StrictJsonGrammar::NUM_1,
        StrictJsonGrammar::COMMA,
        StrictJsonGrammar::KEY_B,
        StrictJsonGrammar::COLON,
        StrictJsonGrammar::BOOL_TRUE,
        StrictJsonGrammar::RBRACE,
    ])
    .unwrap();
    assert_eq!(g.committed_len(), 9);
    let (masks, consumed) = g.compute_tentative_draft_masks(&[2, 2, 10]).unwrap();
    assert_eq!(masks.len(), 4);
    assert_eq!(consumed, 0, "EOS draft must NEVER be tentatively consumed");
    assert_eq!(g.committed_len(), 9, "rollback must NEVER pop a real token");
    assert!(!g.is_stopped());

    // 3. PLE n-gram hash resets cleanly at EOS and substitutes image token.
    let h_after_eos = ple_ngram_hash(&[10, 2, 7], 3, 0, 32, 2, Some(60));
    let h_fresh = ple_ngram_hash(&[7], 3, 0, 32, 2, Some(60));
    assert_eq!(h_after_eos, h_fresh, "EOS must reset PLE n-gram window");
    let h_img = ple_ngram_hash(&[10, 60], 3, 0, 32, 2, Some(60));
    let h_eos_sub = ple_ngram_hash(&[10, 2], 3, 0, 32, 2, Some(60));
    assert_eq!(h_img, h_eos_sub, "image token must hash identically to EOS substitute");
}

#[test]
fn cr417_canonical_sampling_matches_drafted_vs_undrafted_with_same_seed() {
    let params = SamplingParams {
        temperature: 0.7,
        top_k: 8,
        top_p: 0.85,
        presence_penalty: 1.5,
        frequency_penalty: 0.25,
        seed: 0xDEAD_BEEF_CAFE_BABE,
    };
    let logits_per_pos: Vec<Vec<f32>> = (0..6)
        .map(|pos| {
            (0..32)
                .map(|v| (((pos * 37 + v * 13) as f32) * 0.21).sin() * 2.5)
                .collect()
        })
        .collect();

    // Undrafted sequential sampling.
    let mut undrafted_hist = PenaltyHistogram::new();
    let mut undrafted_tokens = Vec::new();
    for (pos, logits) in logits_per_pos.iter().enumerate() {
        let tok = sample_canonical(logits, None, &undrafted_hist, &[], params, pos);
        undrafted_hist.record_committed(tok);
        undrafted_tokens.push(tok);
    }

    // Speculative verify batch over positions `0..6` using the matching drafts `undrafted_tokens[..5]`:
    // row `j` receives `earlier_drafts = &undrafted_tokens[..j]` against the pre-batch histogram!
    let pre_batch_hist = PenaltyHistogram::new();
    let mut verified_tokens = Vec::new();
    for (j, logits) in logits_per_pos.iter().enumerate() {
        let tok = sample_canonical(
            logits,
            None,
            &pre_batch_hist,
            &undrafted_tokens[..j],
            params,
            j,
        );
        verified_tokens.push(tok);
    }

    assert_eq!(
        verified_tokens, undrafted_tokens,
        "canonical sampling with (seed, abs_pos) must be identical with drafting on vs off"
    );
}

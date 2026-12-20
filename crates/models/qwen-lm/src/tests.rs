//! Deterministic CPU unit tests for `crates/models/qwen-lm` (`cr-401`, `cr-417`, `cr-418`, `cr-421`).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use cozytensors::format::{
    ALIGN, Body as WireBody, ClassRef, Component, Config as WireConfig, Dtype as WireDtype,
    Encoding, Header, Location, Metadata, ObjectRef, Part, Tensor as WireTensor,
};
use cozytensors::{DirectReaderConfig, GgmlQuant};
use serde_json::json;
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::graph::GraphRunOutcome;
use strassen::tensor::DType;
use strassen::toolkit::graph_cache::GraphLookupOutcome;
use strassen::weights::WeightLoader;
use strassen::{QuantLane, SmArch};
use strassen_model::{TextEncodeRequest, TextEncoderService};

use crate::config::{QwenArch, QwenLmConfig};
use crate::cuda_decode::{
    DecodeGenerateRequest, DecodeGraphBuffers, DecodeGraphCache, DecodeGraphKey, GgmlWeightBank,
    LoadedWeightFormat, QwenDecodeSession, record_cuda_whole_token_decode_graph,
};
use crate::gdn::{PendingGdnToken, gdn_chunk_forward, gdn_step_single_token};
use crate::kv_cache::{DeviceKvCache, KV_VMM_CHUNK_BYTES, KvCachePlan, KvDType, KvLayerRole};
use crate::model::QwenLmModel;
use crate::prefill::{HiddenStatePacking, PrefillExtractSpec, PrefillOnlyCtx, TePrefixKey};
use crate::rope::build_mrope_positions;
use crate::state_machine::{
    ChatPrefixKey, ChatSessionState, DecodeStateConfig, DecodeStateMachine, DecodeStepMode,
    GrammarState, PenaltyHistogram, SamplingParams, StateMachineError,
    VerifyTokenOutputs, ple_ngram_hash, sample_canonical,
};
use crate::te_service::{
    ChatTemplateMode, DeterministicHashTokenizer, NativeTextEncoderConfig,
    NativeTextEncoderService,
};
use crate::vision::{VisionPatchBatch, VisionPrefillInjection, VisionTower};

mod speculation;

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

mod probe_token {
    pub(super) const LBRACE: u32 = 10;
    pub(super) const KEY_A: u32 = 11;
    pub(super) const COLON: u32 = 12;
    pub(super) const NUM_1: u32 = 13;
    pub(super) const NUM_2: u32 = 14;
    pub(super) const COMMA: u32 = 15;
    pub(super) const KEY_B: u32 = 16;
    pub(super) const BOOL_TRUE: u32 = 17;
    pub(super) const BOOL_FALSE: u32 = 18;
    pub(super) const RBRACE: u32 = 19;
}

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

pub(crate) fn sample_chat_prefix_key(tokens: Vec<u32>) -> ChatPrefixKey {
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
        probe_token::LBRACE,
        probe_token::KEY_A,
        probe_token::COLON,
        probe_token::NUM_1,
        probe_token::COMMA,
        probe_token::KEY_B,
        probe_token::COLON,
        probe_token::BOOL_TRUE,
        probe_token::RBRACE,
        2u32, // EOS
    ];

    // 1. Undrafted ground-truth reference run.
    let mut ref_sm = DecodeStateMachine::new(
        tiny_state_config(DecodeStepMode::SingleStepOverlap),
        Some(GrammarState::json_probe(None, 64, 2).unwrap()),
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
            Some(GrammarState::json_probe(None, 64, 2).unwrap()),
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
        Some(GrammarState::json_probe(None, 64, 2).unwrap()),
    );
    assert_eq!(
        res.unwrap_err(),
        StateMachineError::GrammarRequiresHostSync {
            mode: DecodeStepMode::DeviceCommitMtp { draft_len: 2 }
        }
    );

    // 2. EOS inside draft list MUST NEVER be tentatively consumed (llguidance `scan_eos` hazard).
    let mut g = GrammarState::json_probe(None, 64, 2).unwrap();
    // Advance to the final step right before EOS (`{"a":1,"b":true}`).
    g.commit_tokens(&[
        probe_token::LBRACE,
        probe_token::KEY_A,
        probe_token::COLON,
        probe_token::NUM_1,
        probe_token::COMMA,
        probe_token::KEY_B,
        probe_token::COLON,
        probe_token::BOOL_TRUE,
        probe_token::RBRACE,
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

// --------------------------------------------------------------------------- cr-401 M2B Runtime

fn make_ggml_wire_tensor(
    key: &str,
    quant: GgmlQuant,
    shape: Vec<u64>,
    offset: u64,
) -> (WireTensor, usize, usize) {
    let row_elems = *shape.last().expect("non-empty shape");
    let block = quant.block_size();
    let struct_bytes = quant.struct_bytes();
    let blocks_per_row = row_elems / block;
    let lead: Vec<u64> = shape[..shape.len() - 1].to_vec();
    let total_rows: u64 = lead.iter().product();
    let data_bytes = (total_rows * blocks_per_row * struct_bytes) as usize;
    let tail_bytes = quant.row_tail_bytes(row_elems).unwrap_or(0) as usize;
    let mut part_shape = lead;
    part_shape.push(blocks_per_row);
    part_shape.push(struct_bytes);

    let wire = WireTensor {
        key: key.into(),
        dtype: WireDtype::F16,
        shape,
        body: WireBody::Encoded {
            encoding: Encoding::ggml(quant),
            parts: vec![Part {
                role: "blocks".into(),
                dtype: WireDtype::U8,
                shape: part_shape,
                chunk: 0,
                offset,
                length: data_bytes as u64,
            }],
        },
    };
    (wire, data_bytes, data_bytes + tail_bytes)
}

#[test]
fn m2b_ggml_weight_bank_validates_row_tail_padding_moe_stride_and_direct_reader() {
    let engine = cpu_engine();
    let ctx = cpu_ctx(&engine);
    let mut bank = GgmlWeightBank::new();

    // 1. Validate all 6 canonical GGML quant variants (`ne0 = 256` requires non-zero 512-elem row tail!).
    for &quant in GgmlQuant::ALL {
        let key = format!("model.layers.0.proj_{}.weight", quant.scheme_name());
        let (wire, data_bytes, alloc_bytes) = make_ggml_wire_tensor(&key, quant, vec![4, 256], 0);
        assert!(
            alloc_bytes > data_bytes,
            "{quant:?} ne0=256 must require non-zero 512-elem row tail"
        );

        // Non-zero byte inside the 512-element row tail MUST fail loudly!
        let mut bad_tail = vec![0u8; alloc_bytes];
        bad_tail[..data_bytes].fill(0x5A);
        bad_tail[data_bytes] = 0x01;
        assert!(
            bank.register_ggml_tensor(&ctx, &wire, &bad_tail).is_err(),
            "{quant:?}: non-zero row tail must be rejected"
        );

        // Truncated buffer missing row tail MUST fail loudly!
        assert!(
            bank.register_ggml_tensor(&ctx, &wire, &bad_tail[..data_bytes])
                .is_err(),
            "{quant:?}: truncated buffer without row tail must be rejected"
        );

        // Properly zeroed row tail succeeds and preserves exact placement & >=512B device guard tail.
        bad_tail[data_bytes..alloc_bytes].fill(0);
        bank.register_ggml_tensor(&ctx, &wire, &bad_tail).unwrap();
        let (dev_t, gtype, placement) = bank
            .get_ggml_matrix(&key, 4, 256)
            .unwrap()
            .expect("registered GGML matrix");
        assert_eq!(gtype, crate::ggml_quant_to_type(quant));
        assert_eq!(placement.data_bytes as usize, data_bytes);
        assert_eq!(placement.alloc_bytes as usize, alloc_bytes);
        assert!(dev_t.byte_len() >= alloc_bytes);
        assert!(dev_t.byte_len() >= data_bytes + 512);
    }

    // 2. Unaligned `ne0 = 300` for Q4K (block_size = 256) MUST fail loudly.
    let bad_wire = WireTensor {
        key: "bad.q4k.weight".into(),
        dtype: WireDtype::F16,
        shape: vec![4, 300],
        body: WireBody::Encoded {
            encoding: Encoding::ggml(GgmlQuant::Q4K),
            parts: vec![Part {
                role: "blocks".into(),
                dtype: WireDtype::U8,
                shape: vec![4, 1, 144],
                chunk: 0,
                offset: 0,
                length: 4 * 144,
            }],
        },
    };
    assert!(bank.register_ggml_tensor(&ctx, &bad_wire, &vec![0u8; 4096]).is_err());

    // 3. Stacked 3D MoE expert tensor `[E=4, N=16, K=256]` validates uniform expert stride (`tfs-315` Q4).
    let (moe_wire, moe_data, moe_alloc) = make_ggml_wire_tensor(
        "model.layers.0.mlp.experts.gate_proj.weight",
        GgmlQuant::Q4K,
        vec![4, 16, 256],
        0,
    );
    let mut moe_bytes = vec![0u8; moe_alloc];
    for (i, b) in moe_bytes[..moe_data].iter_mut().enumerate() {
        *b = (i % 251) as u8;
    }
    bank.register_ggml_tensor(&ctx, &moe_wire, &moe_bytes).unwrap();
    let (_moe_t, _moe_ty, moe_pl) = bank
        .get_ggml_moe_stack("model.layers.0.mlp.experts.gate_proj.weight", 4, 16, 256)
        .unwrap()
        .expect("registered stacked MoE tensor");
    let stack = moe_pl.moe_experts.expect("MoE expert stack metadata");
    assert_eq!(stack.expert_count, 4);
    assert_eq!(stack.rows_per_expert, 16);
    assert_eq!(stack.expert_stride_bytes, 16 * 144);
    assert_eq!(stack.expert_stride_blocks, 16);

    // 4. End-to-end `cozytensors::DirectReader` streaming load (GGML Q4K + Plain BF16, zero GGUF transcoding).
    let (q4k_wire, q4k_data, _q4k_alloc) =
        make_ggml_wire_tensor("model.layers.0.self_attn.q_proj.weight", GgmlQuant::Q4K, vec![8, 512], 0);
    let plain_offset = (q4k_data as u64).next_multiple_of(ALIGN);
    let plain_bytes_len = 16usize * 2; // BF16 [16]
    let plain_wire = WireTensor {
        key: "model.layers.0.input_layernorm.weight".into(),
        dtype: WireDtype::BF16,
        shape: vec![16],
        body: WireBody::Data(Location {
            chunk: 0,
            offset: plain_offset,
            length: plain_bytes_len as u64,
        }),
    };

    let chunk_len = (plain_offset as usize + plain_bytes_len).next_multiple_of(ALIGN as usize);
    let mut chunk_data = vec![0u8; chunk_len];
    for (i, b) in chunk_data[..q4k_data].iter_mut().enumerate() {
        *b = ((i * 7 + 3) % 253) as u8;
    }
    for i in 0..16usize {
        let bf16_one = 0x3F80u16.to_le_bytes();
        let off = plain_offset as usize + i * 2;
        chunk_data[off..off + 2].copy_from_slice(&bf16_one);
    }

    let tmp_dir = std::env::temp_dir().join(format!("qwen_lm_m2b_direct_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let chunk_file = tmp_dir.join("chunk0.bin");
    std::fs::write(&chunk_file, &chunk_data).unwrap();

    let header = Header::new(
        vec![ObjectRef::of(&chunk_data)],
        None,
        vec![Component {
            name: "llm".into(),
            class: ClassRef::new("cozy", "1", "Qwen3"),
            config: WireConfig::new(),
            tensors: vec![q4k_wire, plain_wire],
            assets: BTreeMap::new(),
            config_file: None,
        }],
        Metadata::new(),
    )
    .unwrap();

    let streamed_bank = GgmlWeightBank::load_from_cozytensors_header(
        &ctx,
        &header,
        "llm",
        |idx| {
            assert_eq!(idx, 0);
            Ok(chunk_file.clone())
        },
        DirectReaderConfig {
            threads: 2,
            window_bytes: 64 * 1024,
            direct_io: false,
        },
    )
    .unwrap();
    let _ = std::fs::remove_dir_all(&tmp_dir);

    assert_eq!(streamed_bank.len(), 2);
    let loaded_q = streamed_bank
        .get("model.layers.0.self_attn.q_proj.weight")
        .unwrap();
    assert!(matches!(loaded_q.format, LoadedWeightFormat::Ggml { quant: GgmlQuant::Q4K, .. }));
    let dev_q_bytes = ctx.to_host_bytes(&loaded_q.tensor).unwrap();
    assert_eq!(&dev_q_bytes[..q4k_data], &chunk_data[..q4k_data]);
    assert!(dev_q_bytes[q4k_data..].iter().all(|&b| b == 0));

    let loaded_norm = streamed_bank
        .get("model.layers.0.input_layernorm.weight")
        .unwrap();
    assert_eq!(
        loaded_norm.format,
        LoadedWeightFormat::Plain { dtype: DType::Bf16 }
    );
    let norm_f32 = ctx.to_host_f32(&loaded_norm.tensor).unwrap();
    assert_eq!(norm_f32, vec![1.0_f32; 16]);
}

#[test]
fn m2b_cozytensors_header_maps_gguf_keys_splits_moe_and_inverts_ssm_a() {
    use strassen::nn::GgmlType;

    let engine = cpu_engine();
    let ctx = cpu_ctx(&engine);

    // Build a native GGUF-keyed `.cozytensors` chunk packing:
    // 1. `token_embd.weight` (GGML Q8_0 `[16, 64]`) -> `model.embed_tokens.weight`
    // 2. `blk.0.attn_q.weight` (GGML Q4K `[8, 256]`) -> `model.layers.0.self_attn.q_proj.weight`
    // 3. `blk.0.ffn_gate_up_exps.weight` (GGML Q8_0 `[2, 8, 64]`) -> split into
    //    `model.layers.0.mlp.experts.{gate_proj,up_proj}.weight` `[2, 4, 64]`
    // 4. `blk.0.attn_norm.weight` (Plain BF16 `[16]`) -> `model.layers.0.input_layernorm.weight`
    // 5. `blk.0.ffn_norm.weight` (Plain BF16 `[16]`) -> `model.layers.0.post_attention_layernorm.weight`
    // 6. `output_norm.weight` (Plain BF16 `[16]`) -> `model.norm.weight`
    // 7. `blk.0.ffn_gate_inp_shexp.weight` (Plain F32 `[8]`) -> squeezed `[1, 8]` `...shared_expert_gate.weight`
    // 8. `blk.0.ssm_conv1d.weight` (Plain F32 `[4, 1, 3]`) -> `[4, 3]` `...linear_attn.conv1d.weight`
    // 9. `blk.0.ssm_a` (Plain F32 `[4]` negative `-exp(A_log)`) -> inverted `...linear_attn.A_log`
    let mut chunk_data = Vec::new();
    let push_aligned = |buf: &mut Vec<u8>, bytes: &[u8]| -> u64 {
        let off = buf.len().next_multiple_of(ALIGN as usize);
        buf.resize(off, 0);
        buf.extend_from_slice(bytes);
        off as u64
    };

    // 1. token_embd.weight (Q8_0 `[16, 64]`)
    let (mut emb_wire, emb_data_len, _) =
        make_ggml_wire_tensor("token_embd.weight", GgmlQuant::Q8_0, vec![16, 64], 0);
    let emb_payload: Vec<u8> = (0..emb_data_len).map(|i| ((i * 11 + 5) % 251) as u8).collect();
    let emb_off = push_aligned(&mut chunk_data, &emb_payload);
    if let WireBody::Encoded { ref mut parts, .. } = emb_wire.body {
        parts[0].offset = emb_off;
    }

    // 2. blk.0.attn_q.weight (Q4K `[8, 256]`)
    let (mut q_wire, q_data_len, _) =
        make_ggml_wire_tensor("blk.0.attn_q.weight", GgmlQuant::Q4K, vec![8, 256], 0);
    let q_payload: Vec<u8> = (0..q_data_len).map(|i| ((i * 7 + 1) % 241) as u8).collect();
    let q_off = push_aligned(&mut chunk_data, &q_payload);
    if let WireBody::Encoded { ref mut parts, .. } = q_wire.body {
        parts[0].offset = q_off;
    }

    // 3. blk.0.ffn_gate_up_exps.weight (Q8_0 `[E=2, 2*inter=8, cols=64]`)
    let (mut moe_wire, moe_data_len, _) = make_ggml_wire_tensor(
        "blk.0.ffn_gate_up_exps.weight",
        GgmlQuant::Q8_0,
        vec![2, 8, 64],
        0,
    );
    let row_bytes_q8 = GgmlQuant::Q8_0.struct_bytes() as usize * (64 / GgmlQuant::Q8_0.block_size() as usize);
    let half_exp_bytes = 4 * row_bytes_q8;
    let full_exp_bytes = 8 * row_bytes_q8;
    assert_eq!(moe_data_len, 2 * full_exp_bytes);
    let mut moe_payload = vec![0u8; moe_data_len];
    // Mark gate vs up halves distinctively per expert so split can be verified byte-for-byte.
    moe_payload[0..half_exp_bytes].fill(0x11);
    moe_payload[half_exp_bytes..full_exp_bytes].fill(0x22);
    moe_payload[full_exp_bytes..full_exp_bytes + half_exp_bytes].fill(0x33);
    moe_payload[full_exp_bytes + half_exp_bytes..2 * full_exp_bytes].fill(0x44);
    let moe_off = push_aligned(&mut chunk_data, &moe_payload);
    if let WireBody::Encoded { ref mut parts, .. } = moe_wire.body {
        parts[0].offset = moe_off;
    }

    // 4-6. Plain BF16 norms (`attn_norm`, `ffn_norm`, `output_norm`)
    let mut bf16_ones = Vec::with_capacity(32);
    for _ in 0..16 {
        bf16_ones.extend_from_slice(&0x3F80u16.to_le_bytes());
    }
    let attn_norm_off = push_aligned(&mut chunk_data, &bf16_ones);
    let attn_norm_wire = WireTensor {
        key: "blk.0.attn_norm.weight".into(),
        dtype: WireDtype::BF16,
        shape: vec![16],
        body: WireBody::Data(Location {
            chunk: 0,
            offset: attn_norm_off,
            length: bf16_ones.len() as u64,
        }),
    };
    let ffn_norm_off = push_aligned(&mut chunk_data, &bf16_ones);
    let ffn_norm_wire = WireTensor {
        key: "blk.0.ffn_norm.weight".into(),
        dtype: WireDtype::BF16,
        shape: vec![16],
        body: WireBody::Data(Location {
            chunk: 0,
            offset: ffn_norm_off,
            length: bf16_ones.len() as u64,
        }),
    };
    let out_norm_off = push_aligned(&mut chunk_data, &bf16_ones);
    let out_norm_wire = WireTensor {
        key: "output_norm.weight".into(),
        dtype: WireDtype::BF16,
        shape: vec![16],
        body: WireBody::Data(Location {
            chunk: 0,
            offset: out_norm_off,
            length: bf16_ones.len() as u64,
        }),
    };

    // 7. blk.0.ffn_gate_inp_shexp.weight (`[8]` -> `[1, 8]`)
    let shexp_vals: Vec<f32> = (0..8).map(|i| 0.25 * (i as f32 + 1.0)).collect();
    let shexp_bytes: Vec<u8> = shexp_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let shexp_off = push_aligned(&mut chunk_data, &shexp_bytes);
    let shexp_wire = WireTensor {
        key: "blk.0.ffn_gate_inp_shexp.weight".into(),
        dtype: WireDtype::F32,
        shape: vec![8],
        body: WireBody::Data(Location {
            chunk: 0,
            offset: shexp_off,
            length: shexp_bytes.len() as u64,
        }),
    };

    // 8. blk.0.ssm_conv1d.weight (`[4, 1, 3]` -> `[4, 3]`)
    let conv_vals: Vec<f32> = (0..12).map(|i| (i as f32) * 0.1).collect();
    let conv_bytes: Vec<u8> = conv_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let conv_off = push_aligned(&mut chunk_data, &conv_bytes);
    let conv_wire = WireTensor {
        key: "blk.0.ssm_conv1d.weight".into(),
        dtype: WireDtype::F32,
        shape: vec![4, 1, 3],
        body: WireBody::Data(Location {
            chunk: 0,
            offset: conv_off,
            length: conv_bytes.len() as u64,
        }),
    };

    // 9. blk.0.ssm_a (`-exp(A_log)` -> `A_log`)
    let expected_a_log = [-1.5_f32, -0.5, 0.25, 1.0];
    let ssm_a_bytes: Vec<u8> = expected_a_log
        .iter()
        .flat_map(|&a| (-a.exp()).to_le_bytes())
        .collect();
    let ssm_a_off = push_aligned(&mut chunk_data, &ssm_a_bytes);
    let ssm_a_wire = WireTensor {
        key: "blk.0.ssm_a".into(),
        dtype: WireDtype::F32,
        shape: vec![4],
        body: WireBody::Data(Location {
            chunk: 0,
            offset: ssm_a_off,
            length: ssm_a_bytes.len() as u64,
        }),
    };

    let final_len = chunk_data.len().next_multiple_of(ALIGN as usize);
    chunk_data.resize(final_len, 0);

    let tmp_dir = std::env::temp_dir().join(format!(
        "qwen_lm_m2b_gguf_cozytensors_{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let chunk_file = tmp_dir.join("chunk0.bin");
    std::fs::write(&chunk_file, &chunk_data).unwrap();

    let header = Header::new(
        vec![ObjectRef::of(&chunk_data)],
        None,
        vec![Component {
            name: "llm".into(),
            class: ClassRef::new("cozy", "1", "Qwen3"),
            config: WireConfig::new(),
            tensors: vec![
                emb_wire,
                q_wire,
                moe_wire,
                attn_norm_wire,
                ffn_norm_wire.clone(),
                out_norm_wire,
                shexp_wire,
                conv_wire,
                ssm_a_wire,
            ],
            assets: BTreeMap::new(),
            config_file: None,
        }],
        Metadata::new(),
    )
    .unwrap();

    let bank = GgmlWeightBank::load_from_cozytensors_header(
        &ctx,
        &header,
        "llm",
        |idx| {
            assert_eq!(idx, 0);
            Ok(chunk_file.clone())
        },
        DirectReaderConfig {
            threads: 2,
            window_bytes: 64 * 1024,
            direct_io: false,
        },
    )
    .unwrap();

    // Verify mapped GGUF keys (and that raw unmapped GGUF keys are NOT stored).
    assert!(bank.get("token_embd.weight").is_none());
    assert!(bank.get("blk.0.attn_q.weight").is_none());
    assert!(bank.get("blk.0.ffn_gate_up_exps.weight").is_none());

    let (emb_t, emb_ty, _) = bank
        .get_ggml_matrix("model.embed_tokens.weight", 16, 64)
        .unwrap()
        .expect("token_embd.weight must map to model.embed_tokens.weight");
    assert_eq!(emb_ty, GgmlType::Q8_0);
    assert_eq!(&ctx.to_host_bytes(emb_t).unwrap()[..emb_data_len], &emb_payload[..]);

    let (q_t, q_ty, _) = bank
        .get_ggml_matrix("model.layers.0.self_attn.q_proj.weight", 8, 256)
        .unwrap()
        .expect("blk.0.attn_q.weight must map to model.layers.0.self_attn.q_proj.weight");
    assert_eq!(q_ty, GgmlType::Q4K);
    assert_eq!(&ctx.to_host_bytes(q_t).unwrap()[..q_data_len], &q_payload[..]);

    // Verify fused MoE split `[2, 8, 64]` -> gate `[2, 4, 64]` + up `[2, 4, 64]`.
    let (gate_t, gate_ty, _) = bank
        .get_ggml_moe_stack("model.layers.0.mlp.experts.gate_proj.weight", 2, 4, 64)
        .unwrap()
        .expect("gate_proj split from ffn_gate_up_exps");
    let (up_t, up_ty, _) = bank
        .get_ggml_moe_stack("model.layers.0.mlp.experts.up_proj.weight", 2, 4, 64)
        .unwrap()
        .expect("up_proj split from ffn_gate_up_exps");
    assert_eq!(gate_ty, GgmlType::Q8_0);
    assert_eq!(up_ty, GgmlType::Q8_0);
    let gate_host = ctx.to_host_bytes(gate_t).unwrap();
    let up_host = ctx.to_host_bytes(up_t).unwrap();
    assert!(gate_host[..half_exp_bytes].iter().all(|&b| b == 0x11));
    assert!(gate_host[half_exp_bytes..2 * half_exp_bytes].iter().all(|&b| b == 0x33));
    assert!(up_host[..half_exp_bytes].iter().all(|&b| b == 0x22));
    assert!(up_host[half_exp_bytes..2 * half_exp_bytes].iter().all(|&b| b == 0x44));

    assert!(bank.get("model.layers.0.input_layernorm.weight").is_some());
    assert!(bank.get("model.layers.0.post_attention_layernorm.weight").is_some());
    assert!(bank.get("model.norm.weight").is_some());

    let shexp = bank
        .get("model.layers.0.mlp.shared_expert_gate.weight")
        .expect("shared_expert_gate mapped");
    assert_eq!(shexp.logical_shape, vec![1, 8]);
    assert_eq!(shexp.tensor.shape(), &[1, 8]);

    let conv = bank
        .get("model.layers.0.linear_attn.conv1d.weight")
        .expect("conv1d mapped");
    assert_eq!(conv.logical_shape, vec![4, 3]);
    assert_eq!(conv.tensor.shape(), &[4, 3]);

    let a_log = bank
        .get("model.layers.0.linear_attn.A_log")
        .expect("ssm_a mapped to A_log");
    let a_log_vals = ctx.to_host_f32(&a_log.tensor).unwrap();
    for (got, want) in a_log_vals.iter().zip(expected_a_log.iter()) {
        assert!(
            (got - want).abs() < 1e-5,
            "ssm_a inversion mismatch: got {got}, want {want}"
        );
    }

    // Verify Gemma4 4-norm auto-detection: when `.post_ffw_norm.weight` is present,
    // `blk.0.ffn_norm.weight` maps to `pre_feedforward_layernorm.weight` instead.
    let post_ffw_wire = WireTensor {
        key: "blk.0.post_ffw_norm.weight".into(),
        dtype: WireDtype::BF16,
        shape: vec![16],
        body: WireBody::Data(Location {
            chunk: 0,
            offset: ffn_norm_off,
            length: bf16_ones.len() as u64,
        }),
    };
    let g4_header = Header::new(
        vec![ObjectRef::of(&chunk_data)],
        None,
        vec![Component {
            name: "llm".into(),
            class: ClassRef::new("cozy", "1", "Gemma4"),
            config: WireConfig::new(),
            tensors: vec![ffn_norm_wire, post_ffw_wire],
            assets: BTreeMap::new(),
            config_file: None,
        }],
        Metadata::new(),
    )
    .unwrap();
    let g4_bank = GgmlWeightBank::load_from_cozytensors_header(
        &ctx,
        &g4_header,
        "llm",
        |_| Ok(chunk_file.clone()),
        DirectReaderConfig {
            threads: 1,
            window_bytes: 64 * 1024,
            direct_io: false,
        },
    )
    .unwrap();
    let _ = std::fs::remove_dir_all(&tmp_dir);

    assert!(g4_bank.get("model.layers.0.pre_feedforward_layernorm.weight").is_some());
    assert!(g4_bank.get("model.layers.0.post_feedforward_layernorm.weight").is_some());
    assert!(g4_bank.get("model.layers.0.post_attention_layernorm.weight").is_none());
}

#[test]
fn m2b_kv_cache_plan_fixed_va_codecs_sliding_window_and_gemma4_shared_kv() {
    let engine = cpu_engine();
    let ctx = cpu_ctx(&engine);

    // 1. All 5 vendored `fattn-vec` KV storage codecs round-trip accurately at `head_dim = 64`.
    let head_dim = 64usize;
    let sample_row: Vec<f32> = (0..head_dim)
        .map(|i| ((i as f32) * 0.27 - 1.1).sin() * 2.5)
        .collect();
    for (dtype, max_err) in [
        (KvDType::F16, 0.01_f32),
        (KvDType::Bf16, 0.03_f32),
        (KvDType::Q8_0, 0.04_f32),
        (KvDType::Q4_0, 0.45_f32),
        (KvDType::Fp8E4m3, 0.25_f32),
    ] {
        let encoded = dtype.encode_f32_row(&sample_row).unwrap();
        assert_eq!(encoded.len(), dtype.row_bytes(head_dim).unwrap());
        let decoded = dtype.decode_row_to_f32(&encoded, head_dim).unwrap();
        assert_eq!(decoded.len(), head_dim);
        let worst = sample_row
            .iter()
            .zip(&decoded)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            worst <= max_err,
            "KvDType::{dtype:?} round-trip max err {worst} > {max_err}"
        );
    }

    // 2. Gemma4 shared-KV aliasing (4 layers: 0=SWA, 1=Full, 2=alias->0, 3=alias->1) + SWA ring!
    let g4_cfg = QwenLmConfig::tiny_for_arch(QwenArch::Gemma4);
    let plan = KvCachePlan::from_config(&g4_cfg, KvDType::F16, 300, 4, 1).unwrap();
    assert_eq!(plan.kv_capacity, 384); // align_up(300, 128)
    assert_eq!(plan.owned_slot_count(), 2); // ONLY layers 0 & 1 own VRAM; 2 & 3 alias!
    assert!(plan.saved_by_shared_kv_bytes > 0);
    assert!(plan.saved_by_sliding_window_bytes > 0);
    assert!(matches!(plan.layers[2].role, KvLayerRole::Aliased { source_layer: 0, kv_slot_idx: 0 }));
    assert!(matches!(plan.layers[3].role, KvLayerRole::Aliased { source_layer: 1, kv_slot_idx: 1 }));
    // Layer 0 has sliding_window=4 -> physical_capacity=128 (< 384), wraps modulo 128!
    let swa_slot = plan.slot_for_layer(0).unwrap();
    assert_eq!(swa_slot.physical_capacity, 128);
    assert_eq!(swa_slot.physical_slot_for(130).unwrap(), 2);
    assert_eq!(swa_slot.visible_range(10), 6..10);

    // 3. Fixed-VA stability + 2 MiB VMM chunk growth + device KV_max/causal-mask update!
    let mut kv = DeviceKvCache::allocate(&ctx, plan).unwrap();
    let initial_va_fp = kv.va_fingerprint();
    assert_eq!(kv.layer_va_anchors(0), kv.layer_va_anchors(2));
    assert_eq!(kv.layer_va_anchors(1), kv.layer_va_anchors(3));
    assert_ne!(kv.layer_va_anchors(0), kv.layer_va_anchors(1));

    // Write into owned layer 0 at pos 5; aliased layer 2 MUST read back identical K/V!
    let k0: Vec<f32> = (0..16).map(|i| (i as f32) * 0.125).collect();
    let v0: Vec<f32> = (0..16).map(|i| -1.0 + (i as f32) * 0.25).collect();
    kv.scatter_kv_token(&ctx, 0, 5, &k0, &v0).unwrap();
    let (rk2, rv2) = kv.read_kv_f32(&ctx, 2, 5).unwrap();
    assert_eq!(rk2, k0);
    assert_eq!(rv2, v0);

    // Grow seq_len 1 -> 129 -> 256 and roll back to 64: VA fingerprint MUST NEVER MOVE!
    for &len in &[1usize, 64, 129, 256] {
        kv.update_seq_len(&ctx, len).unwrap();
        kv.refresh_kv_max_on_device(&ctx, 1).unwrap();
        assert_eq!(
            kv.va_fingerprint(),
            initial_va_fp,
            "KV base VA must never change as seq_len grows to {len}"
        );
        let growth = kv.plan().vmm_growth_plan(len);
        assert_eq!(growth.active_physical_bytes, growth.active_chunks_2m * KV_VMM_CHUNK_BYTES);
        assert!(growth.active_physical_bytes <= growth.total_reserved_va_bytes);

        let kv_max_bytes = ctx.to_host_bytes(&kv.d_kv_max).unwrap();
        let kv_max_0 = i32::from_le_bytes([
            kv_max_bytes[0],
            kv_max_bytes[1],
            kv_max_bytes[2],
            kv_max_bytes[3],
        ]);
        let expected_aligned = (len.div_ceil(128) * 128) as i32;
        assert_eq!(kv_max_0, expected_aligned);
    }
    kv.truncate(&ctx, 64).unwrap();
    assert_eq!(kv.seq_len(), 64);
    assert_eq!(kv.va_fingerprint(), initial_va_fp);
}

#[test]
fn m2b_decode_graph_key_zero_recapture_across_seq_growth_and_key_discrimination() {
    let engine = cpu_engine();
    let mut ctx = cpu_ctx(&engine);
    let q3_cfg = QwenLmConfig::tiny_for_arch(QwenArch::Qwen3);
    let plan = KvCachePlan::from_config(&q3_cfg, KvDType::F16, 256, 4, 1).unwrap();
    let mut kv = DeviceKvCache::allocate(&ctx, plan).unwrap();
    let mut cache = DecodeGraphCache::new(4, true);

    let base_key = DecodeGraphKey {
        model_id: 777,
        batch_m: 1,
        kv_capacity: kv.kv_capacity(),
        has_mtp: false,
        kv_dtype: KvDType::F16,
        workspace_va_fingerprint: kv.va_fingerprint(),
        scratch_gen: ctx.engine().graph_scratch_generation(),
    };

    // Simulate 12 decode tokens where `seq_len` grows 1..=12:
    // Step 1 -> Warmup (cache Captured), Step 2 -> Captured (cache Hit), Steps 3..=12 -> Replayed (cache Hit)!
    // ZERO graph invalidations or re-captures across the entire sequence growth!
    for seq_len in 1..=12usize {
        ctx.begin_step();
        kv.update_seq_len(&ctx, seq_len).unwrap();
        let step_key = DecodeGraphKey {
            workspace_va_fingerprint: kv.va_fingerprint(),
            ..base_key
        };
        assert_eq!(step_key, base_key);

        let out = cache
            .run_whole_token_graph(&mut ctx, &step_key, |c| kv.refresh_kv_max_on_device(c, 1))
            .unwrap();
        match seq_len {
            1 => {
                assert!(matches!(out.cache_outcome, GraphLookupOutcome::Captured { .. }));
                assert_eq!(out.step_outcome, GraphRunOutcome::Warmup);
            }
            2 => {
                assert!(matches!(out.cache_outcome, GraphLookupOutcome::Hit { .. }));
                assert_eq!(out.step_outcome, GraphRunOutcome::Captured);
            }
            _ => {
                assert!(matches!(out.cache_outcome, GraphLookupOutcome::Hit { .. }));
                assert_eq!(out.step_outcome, GraphRunOutcome::Replayed);
            }
        }
    }
    let st = cache.stats();
    assert_eq!(st.cache.captures, 1);
    assert_eq!(st.cache.hits, 11);
    assert_eq!(st.step.warmups, 1);
    assert_eq!(st.step.captures, 1);
    assert_eq!(st.step.replays, 10);
    assert_eq!(st.step.invalidations, 0);

    // Distinct `batch_m`, `kv_capacity`, `has_mtp`, `kv_dtype`, or `model_id` MUST produce distinct keys!
    let k_base = base_key.to_graph_key().unwrap();
    let variants = [
        DecodeGraphKey { batch_m: 4, ..base_key },
        DecodeGraphKey { kv_capacity: 512, ..base_key },
        DecodeGraphKey { has_mtp: true, ..base_key },
        DecodeGraphKey { kv_dtype: KvDType::Q8_0, ..base_key },
        DecodeGraphKey { model_id: 778, ..base_key },
    ];
    for v in variants {
        let kv_key = v.to_graph_key().unwrap();
        assert_ne!(kv_key, k_base);
        assert_ne!(kv_key.fingerprint(), k_base.fingerprint());
    }
}

#[test]
fn m2b_e2e_dense_qwen3_greedy_and_seeded_mtp_speculative_decode_matches_undrafted() {
    let (engine, model) = load_tiny_model(QwenArch::Qwen3, 2026);
    let mut ctx = cpu_ctx(&engine);
    let prompt = [3u32, 7, 11, 15];

    for sampling in [
        SamplingParams::default(), // greedy
        SamplingParams {
            temperature: 0.75,
            top_k: 8,
            top_p: 0.9,
            presence_penalty: 0.6,
            frequency_penalty: 0.2,
            seed: 0x1234_5678_9ABC_DEF0,
        },
    ] {
        // 1. Undrafted reference (`SingleStepOverlap`).
        let mut ref_sess = QwenDecodeSession::new(
            &ctx,
            &model,
            "q3-ref",
            101,
            DecodeStepMode::SingleStepOverlap,
            KvDType::F16,
            128,
            None,
            true,
        )
        .unwrap();
        let ref_va = ref_sess.kv_cache.va_fingerprint();
        let ref_out = ref_sess
            .generate(
                &mut ctx,
                &model,
                None,
                &prompt,
                &DecodeGenerateRequest {
                    max_new_tokens: 7,
                    sampling,
                    eos_token_id: None,
                    stop_sequence: None,
                    draft_override: None,
                },
            )
            .unwrap();
        assert_eq!(ref_out.generated_tokens.len(), 7);
        assert_eq!(ref_sess.kv_cache.va_fingerprint(), ref_va);
        assert_eq!(ref_out.graph_stats.step.invalidations, 0);

        // 2. Speculative MTP (`HostSyncMtp { draft_len: 3 }`) with mixed exact + deliberately wrong
        //    drafts exercising 0, 1, 2, and 3 acceptance counts!
        let g = &ref_out.generated_tokens;
        let mixed_drafts = vec![
            vec![(g[0] + 1) % 64, 1, 2],       // 0 accepted (reject at pos 0 -> bonus g[0])
            vec![g[1], g[2], (g[3] + 1) % 64], // 2 accepted + bonus g[3] (commits 3 tokens!)
            vec![g[4], g[5], g[6]],            // remaining tokens accepted!
        ];
        let mut mtp_sess = QwenDecodeSession::new(
            &ctx,
            &model,
            "q3-mtp",
            101,
            DecodeStepMode::HostSyncMtp { draft_len: 3 },
            KvDType::F16,
            128,
            None,
            true,
        )
        .unwrap();
        let mtp_va = mtp_sess.kv_cache.va_fingerprint();
        let mtp_out = mtp_sess
            .generate(
                &mut ctx,
                &model,
                None,
                &prompt,
                &DecodeGenerateRequest {
                    max_new_tokens: 7,
                    sampling,
                    eos_token_id: None,
                    stop_sequence: None,
                    draft_override: Some(mixed_drafts),
                },
            )
            .unwrap();

        assert_eq!(mtp_out.generated_tokens, ref_out.generated_tokens);
        assert!(mtp_out.total_accepted_drafts >= 2);
        assert!(mtp_out.total_rejected_drafts >= 1);
        assert_eq!(mtp_sess.kv_cache.va_fingerprint(), mtp_va);

        // Verify bit-identical `cr-417` DecodeStateMachine state when not overrun!
        if !mtp_sess.session.decode.is_overrun() {
            assert_bit_identical_decode_states(
                &mtp_sess.session.decode,
                &ref_sess.session.decode,
                "qwen3_mtp_vs_undrafted",
            );
        }
    }
}

#[test]
fn cr417_stop_on_final_commit() {
    let (engine, model) = load_tiny_model(QwenArch::Qwen3, 7);
    let mut ctx = cpu_ctx(&engine);
    let session = || QwenDecodeSession::new(
        &cpu_ctx(&engine), &model, "test", 1, DecodeStepMode::SingleStepOverlap,
        KvDType::F16, 128, None, false,
    ).unwrap();
    let mut req = DecodeGenerateRequest {
        max_new_tokens: 4,
        draft_override: Some(vec![]),
        ..Default::default()
    };
    let tokens = session()
        .generate(&mut ctx, &model, None, &[1], &req)
        .unwrap()
        .generated_tokens;
    req.stop_sequence = Some(tokens[..2].to_vec());
    let actual = session()
        .generate(&mut ctx, &model, None, &[1], &req)
        .unwrap();
    assert_eq!(actual.generated_tokens, tokens[..2]);
}

#[test]
fn cr417_mtp_stop_on_final_commit() {
    use crate::{MemoryRegime, MtpGenerateRequest, MtpSpeculativeDecoder};

    let (engine, model) = load_tiny_model(QwenArch::Qwen3, 7);
    let mut ctx = cpu_ctx(&engine);
    let mut decoder =
        MtpSpeculativeDecoder::with_synthetic_carry_fallback(1, MemoryRegime::Resident).unwrap();
    let mode = decoder.recommended_step_mode();
    let session = || QwenDecodeSession::new(
        &cpu_ctx(&engine), &model, "mtp-stop", 1, mode, KvDType::F16, 128, None, false,
    ).unwrap();
    let mut req = MtpGenerateRequest {
        max_new_tokens: 4,
        draft_override: Some(vec![vec![]; 4]),
        ..Default::default()
    };
    let tokens = decoder.generate(&mut ctx, &mut session(), &model, None, &[1], &req)
        .unwrap().generated_tokens;
    // Force a matching draft so the stop sequence ends exactly at the batch boundary.
    req.draft_override = Some(vec![vec![tokens[1]]]);
    req.stop_sequence = Some(tokens[..2].to_vec());
    let mut active = session();
    let result = decoder.generate(&mut ctx, &mut active, &model, None, &[1], &req).unwrap();
    assert_eq!(result.generated_tokens, tokens[..2]);
    assert_eq!(result.stats.total_steps, 1);
    assert_eq!(result.stats.total_drafts_accepted, 1);
    assert_eq!(active.session.decode.pos_c, 3);
    assert!(active.session.decode.is_committed());
    assert!(!result.stopped_on_eos && !result.stopped_on_overrun);
}

#[test]
fn cr417_device_only_commits_preserve_real_kv() {
    let (engine, model) = load_tiny_model(QwenArch::Qwen3, 42);
    let ctx = cpu_ctx(&engine);
    let session = |mode| QwenDecodeSession::new(
        &ctx, &model, "test", 101, mode, KvDType::F16, 128, None, false,
    ).unwrap();
    let mut original = session(DecodeStepMode::HostSyncMtp { draft_len: 3 });
    let slots = original.kv_cache.plan().slots.clone();
    for sl in &slots {
        let row = vec![sl.owner_layer as f32 + 1.; sl.num_kv_heads * sl.head_dim];
        original
            .kv_cache
            .scatter_kv_token(&ctx, sl.owner_layer, 0, &row, &row)
            .unwrap();
    }
    original
        .session
        .decode
        .step_undrafted_device_token(7, None)
        .unwrap();
    original.kv_cache.update_seq_len(&ctx, 1).unwrap();
    let budget = strassen::weights::GlobalPinnedHostBudget::with_limit(1);
    let key = || sample_chat_prefix_key(vec![7]);
    assert!(original.capture_with_budget(key(), &budget).is_err());
    assert_eq!(budget.used_bytes(), 0);
    budget.set_limit_bytes(4096);
    let snap = original.capture_with_budget(key(), &budget).unwrap();
    let weak = std::sync::Arc::downgrade(snap.device.as_ref().unwrap());
    budget.set_limit_bytes(budget.used_bytes());
    assert!(original.capture_with_budget(key(), &budget).is_err());
    let mut restored = session(DecodeStepMode::SingleStepOverlap);
    let mut bad = snap.clone();
    bad.mtp.mtp_kv_len = 0;
    assert!(restored.restore_prefix_snapshot(&ctx, &bad).is_err());
    assert_eq!(restored.kv_cache.seq_len(), 0);
    assert!(restored.session.decode.is_committed());
    restored.restore_prefix_snapshot(&ctx, &snap).unwrap();
    for sl in &slots {
        let row = vec![sl.owner_layer as f32 + 1.; sl.num_kv_heads * sl.head_dim];
        assert_eq!(
            restored
                .kv_cache
                .read_kv_f32(&ctx, sl.owner_layer, 0)
                .unwrap(),
            (row.clone(), row)
        );
    }
    drop(snap);
    assert!(weak.upgrade().is_some());
    drop(bad);
    assert!(weak.upgrade().is_none());
    assert_eq!(budget.used_bytes(), 0);
    assert!(restored.prefill_prompt(&ctx, &model, None, &[8]).is_err());
}

#[test]
fn m2b_e2e_qwen4exp_json_grammar_mtp_rollback_and_prefix_snapshot_restore() {
    let (engine, model) = load_tiny_model(QwenArch::Qwen4Exp, 4040);
    let mut ctx = cpu_ctx(&engine);
    let prompt = [1u32, 4, 9];
    let eos = 2u32;

    // 1. Undrafted Qwen4Exp (GDN + QSA + MoE + PLE + MTP) constrained to JSON Schema!
    let mut ref_sess = QwenDecodeSession::new(
        &ctx,
        &model,
        "q4-ref",
        401,
        DecodeStepMode::SingleStepOverlap,
        KvDType::Bf16,
        128,
        Some(GrammarState::json_probe(None, 64, eos).unwrap()),
        true,
    )
    .unwrap();
    let ref_out = ref_sess
        .generate(
            &mut ctx,
            &model,
            None,
            &prompt,
            &DecodeGenerateRequest {
                max_new_tokens: 16,
                sampling: SamplingParams::default(),
                eos_token_id: Some(eos),
                stop_sequence: None,
                draft_override: None,
            },
        )
        .unwrap();

    // Must produce an exact 10-token valid JSON Schema sequence ending with EOS=2!
    assert_eq!(ref_out.generated_tokens.len(), 10);
    assert_eq!(ref_out.generated_tokens[0], probe_token::LBRACE);
    assert_eq!(ref_out.generated_tokens[1], probe_token::KEY_A);
    assert_eq!(ref_out.generated_tokens[2], probe_token::COLON);
    assert!(matches!(
        ref_out.generated_tokens[3],
        probe_token::NUM_1 | probe_token::NUM_2
    ));
    assert_eq!(ref_out.generated_tokens[4], probe_token::COMMA);
    assert_eq!(ref_out.generated_tokens[5], probe_token::KEY_B);
    assert_eq!(ref_out.generated_tokens[6], probe_token::COLON);
    assert!(matches!(
        ref_out.generated_tokens[7],
        probe_token::BOOL_TRUE | probe_token::BOOL_FALSE
    ));
    assert_eq!(ref_out.generated_tokens[8], probe_token::RBRACE);
    assert_eq!(ref_out.generated_tokens[9], eos);
    assert!(ref_out.stopped_on_eos);
    assert!(ref_sess.session.decode.grammar.as_ref().unwrap().is_stopped());

    // 2. Speculative MTP (`HostSyncMtp { draft_len: 4 }`) on Qwen4Exp + JSON Schema
    //    with adversarial drafts (including wrong values, forbidden tokens, AND EOS to stress
    //    `scan_eos` rollback safety + QSA pool invalidation at pos 4 and 8 + GDN/PLE replay!).
    let adversarial_drafts = vec![
        vec![55, 56, 57, eos], // overridden by ff_tokens `[LBRACE, KEY_A, COLON]`!
        vec![eos, 59, 60, 61], // rejected at pos 3 (NUM_1|NUM_2) -> bonus + rollback!
        vec![50, 51, 52, 53],  // overridden by ff_tokens `[COMMA, KEY_B, COLON]`!
        vec![eos, eos, 62, 63], // rejected at pos 7 (BOOL) + scan_eos guard!
        vec![probe_token::RBRACE, eos, 42, 43], // final RBRACE + EOS!
    ];
    let mut mtp_sess = QwenDecodeSession::new(
        &ctx,
        &model,
        "q4-mtp",
        401,
        DecodeStepMode::HostSyncMtp { draft_len: 4 },
        KvDType::Bf16,
        128,
        Some(GrammarState::json_probe(None, 64, eos).unwrap()),
        true,
    )
    .unwrap();
    let mtp_va_before = mtp_sess.kv_cache.va_fingerprint();
    let mtp_out = mtp_sess
        .generate(
            &mut ctx,
            &model,
            None,
            &prompt,
            &DecodeGenerateRequest {
                max_new_tokens: 16,
                sampling: SamplingParams::default(),
                eos_token_id: Some(eos),
                stop_sequence: None,
                draft_override: Some(adversarial_drafts),
            },
        )
        .unwrap();

    assert_eq!(mtp_out.generated_tokens, ref_out.generated_tokens);
    assert!(mtp_out.stopped_on_eos);
    assert!(mtp_out.total_accepted_drafts >= 4);
    assert_eq!(mtp_sess.kv_cache.va_fingerprint(), mtp_va_before);

    // Full `cr-417` atomic state (KV, GDN state_s & conv, QSA indexer & pooled keys, PLE conv &
    // window, MTP KV + indexer + pending_h, penalty histogram, grammar) MUST be BIT-IDENTICAL!
    assert_bit_identical_decode_states(
        &mtp_sess.session.decode,
        &ref_sess.session.decode,
        "qwen4exp_json_mtp_vs_undrafted",
    );

    // 3. Prefix snapshot capture (at mid-sequence after prompt + 4 tokens) & restore into a brand
    //    new `QwenDecodeSession` -> continue to EOS and verify bit-identical final state!
    let mut split_sess = QwenDecodeSession::new(
        &ctx,
        &model,
        "q4-split",
        401,
        DecodeStepMode::HostSyncMtp { draft_len: 3 },
        KvDType::Bf16,
        128,
        Some(GrammarState::json_probe(None, 64, eos).unwrap()),
        true,
    )
    .unwrap();
    let mut logits = split_sess.prefill_prompt(&ctx, &model, None, &prompt).unwrap();
    // Run one speculative step (`ff_tokens` commits `{ "a" : NUM` = 4 tokens at once!).
    let (step0, next_l) = split_sess
        .step_from_logits(&mut ctx, &model, None, &logits, SamplingParams::default(), Some(eos), None)
        .unwrap();
    assert_eq!(step0.committed_tokens.len(), 4);
    logits = next_l;
    let snap_key = sample_chat_prefix_key(split_sess.session.decode.output_stream.clone());
    let snap = split_sess.capture_prefix_snapshot(snap_key).unwrap();
    assert_eq!(snap.gdn_layers[0].n_keep, 0); // Must flush before snapshot!

    let mut restored_sess = QwenDecodeSession::new(
        &ctx,
        &model,
        "q4-restored",
        401,
        DecodeStepMode::SingleStepOverlap,
        KvDType::Bf16,
        128,
        Some(GrammarState::json_probe(None, 64, eos).unwrap()),
        true,
    )
    .unwrap();
    let restored_va = restored_sess.kv_cache.va_fingerprint();
    restored_sess.restore_prefix_snapshot(&ctx, &snap).unwrap();
    assert_eq!(restored_sess.kv_cache.va_fingerprint(), restored_va);
    assert_eq!(
        restored_sess.session.decode.grammar.as_ref().unwrap().committed_len(),
        step0.committed_tokens.len()
    );

    let mut cur_logits = logits;
    loop {
        let (s, nl) = restored_sess
            .step_from_logits(
                &mut ctx,
                &model,
                None,
                &cur_logits,
                SamplingParams::default(),
                Some(eos),
                None,
            )
            .unwrap();
        cur_logits = nl;
        if s.hit_eos {
            break;
        }
    }
    restored_sess.session.decode.flush_recurrent().unwrap();
    assert_bit_identical_decode_states(
        &restored_sess.session.decode,
        &ref_sess.session.decode,
        "qwen4exp_prefix_restore_continuation",
    );
}

#[test]
fn m2b_native_text_encoder_service_implements_trait_with_zero_chat_kv_mutation() {
    let (engine, model_raw) = load_tiny_model(QwenArch::Qwen35, 8080);
    let model = Arc::new(model_raw);
    let mut ctx = cpu_ctx(&engine);

    // 1. Start an active `QwenDecodeSession` sharing the EXACT same `Arc<QwenLmModel>`!
    let mut chat_sess = QwenDecodeSession::new(
        &ctx,
        &model,
        "chat-isolated",
        909,
        DecodeStepMode::SingleStepOverlap,
        KvDType::F16,
        128,
        None,
        true,
    )
    .unwrap();
    let _gen = chat_sess
        .generate(
            &mut ctx,
            &model,
            None,
            &[2, 5, 9],
            &DecodeGenerateRequest {
                max_new_tokens: 3,
                ..DecodeGenerateRequest::default()
            },
        )
        .unwrap();
    let chat_key = sample_chat_prefix_key(chat_sess.session.decode.output_stream.clone());
    let chat_snap_before = chat_sess.capture_prefix_snapshot(chat_key.clone()).unwrap();
    let kv_seq_before = chat_sess.kv_cache.seq_len();
    let kv_va_before = chat_sess.kv_cache.va_fingerprint();

    // 2. Construct `NativeTextEncoderService` as a `Box<dyn TextEncoderService>` over the SAME model!
    let tokenizer = Arc::new(
        DeterministicHashTokenizer::new(model.config.vocab_size).with_padding(0, false),
    );
    let te_cfg = NativeTextEncoderConfig {
        chat_template: ChatTemplateMode::QwenChatMl {
            default_system_prompt: Some("Describe visual details.".into()),
        },
        include_pooled_last_token: true,
        ..NativeTextEncoderConfig::default()
    };
    let svc: Box<dyn TextEncoderService> = Box::new(NativeTextEncoderService::new(
        Arc::clone(&engine),
        Arc::clone(&model),
        tokenizer,
        te_cfg,
    ));
    assert!(svc.supports_layer_extraction());

    // Default encode request.
    let req_default = TextEncodeRequest::new("a red fox in snowy mountains", 64);
    let out1 = svc.encode(&req_default).unwrap();
    let out2 = svc.encode(&req_default).unwrap();
    assert_eq!(out1, out2, "NativeTextEncoderService must be deterministic");
    assert_eq!(out1.shape[0], 1);
    assert_eq!(out1.shape[1], out1.token_count);
    assert_eq!(out1.shape[2], model.config.hidden_size);
    assert_finite_and_nonzero(&out1.hidden_states, "native_te_default");
    assert_eq!(
        out1.pooled.as_ref().map(Vec::len),
        Some(model.config.hidden_size)
    );

    // Multi-layer extraction with BOTH positive and negative Python-style layer indices!
    let req_layers =
        TextEncodeRequest::new("cyberpunk skyline at dusk", 64).with_layer_indices(vec![0, -2, -1]);
    let out_layers = svc.encode(&req_layers).unwrap();
    assert_eq!(out_layers.shape[2], 3 * model.config.hidden_size);
    assert_finite_and_nonzero(&out_layers.hidden_states, "native_te_multilayer");

    // 3. Active chat session KV cache + `DecodeStateMachine` are 100% UNTOUCHED!
    let chat_snap_after = chat_sess.capture_prefix_snapshot(chat_key).unwrap();
    assert_eq!(chat_snap_before, chat_snap_after);
    assert_eq!(chat_sess.kv_cache.seq_len(), kv_seq_before);
    assert_eq!(chat_sess.kv_cache.va_fingerprint(), kv_va_before);
}

#[test]
fn monolithic_decode_graph_zero_no_graph_escapes_across_all_architectures() {
    let engine = Engine::cpu(SmArch::Sm120);
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 8 * 1024 * 1024).unwrap();

    for arch in [
        QwenArch::Qwen3,
        QwenArch::Qwen35,
        QwenArch::Qwen35Moe,
        QwenArch::Gemma4,
        QwenArch::Qwen4Exp,
    ] {
        let cfg = QwenLmConfig::tiny_for_arch(arch);
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 77);
        let model = QwenLmModel::load(cfg.clone(), &loader).unwrap();
        let bank = GgmlWeightBank::new();

        let kv_plan = KvCachePlan::from_config(&cfg, KvDType::F16, 128, 2, 1).unwrap();
        let mut kv_cache = DeviceKvCache::allocate(&ctx, kv_plan).unwrap();
        let mut bufs = DecodeGraphBuffers::allocate(&ctx, &cfg, kv_cache.plan(), 1).unwrap();
        let mut graph_cache = DecodeGraphCache::new(4, true);

        let key = DecodeGraphKey {
            model_id: 401,
            batch_m: 1,
            kv_capacity: kv_cache.kv_capacity(),
            has_mtp: false,
            kv_dtype: KvDType::F16,
            workspace_va_fingerprint: kv_cache.va_fingerprint() ^ bufs.va_fingerprint(),
            scratch_gen: engine.graph_scratch_generation(),
        };

        let ple_win = cfg.ple.as_ref().map(|p| {
            crate::state_machine::PleTokenWindow::new(
                p.ngram_size,
                p.num_heads,
                p.table_rows,
                p.eos_token_id,
                p.image_token_id,
            )
        });

        for step in 0..6usize {
            ctx.begin_step();
            kv_cache.update_seq_len(&ctx, step + 1).unwrap();
            let tok = [((step + 3) % cfg.vocab_size) as u32];
            bufs.upload_step_inputs(&ctx, &tok, &[step as i32]).unwrap();
            if let Some(ref win) = ple_win {
                let rows = win.hash_candidates(&tok);
                bufs.upload_ple_hash_rows(&ctx, &rows).unwrap();
            }
            let out = graph_cache
                .run_whole_token_graph(&mut ctx, &key, |c| {
                    record_cuda_whole_token_decode_graph(c, &model, &bank, &mut kv_cache, &mut bufs)
                })
                .unwrap();
            let expected = match step {
                0 => strassen::graph::GraphRunOutcome::Warmup,
                1 => strassen::graph::GraphRunOutcome::Captured,
                _ => strassen::graph::GraphRunOutcome::Replayed,
            };
            assert_eq!(
                out.step_outcome, expected,
                "arch={arch:?} step={step}: unexpected graph outcome"
            );
            assert_eq!(
                ctx.scratch().cursor(),
                0,
                "arch={arch:?} step={step}: scratch cursor leaked"
            );
        }

        let stats = graph_cache.stats();
        assert_eq!(
            stats.step.captures, 1,
            "arch={arch:?}: must capture exactly ONCE across growing seq_len"
        );
        assert_eq!(
            stats.step.replays, 4,
            "arch={arch:?}: must replay 4 times with zero recapture"
        );
        assert_eq!(
            stats.step.invalidations, 0,
            "arch={arch:?}: zero invalidations as seq_len advances"
        );
        assert_eq!(
            stats.max_captured_segments, 1,
            "arch={arch:?}: monolithic decode graph MUST have exactly 1 unbroken segment"
        );
        assert!(
            !stats.any_eager_segments,
            "arch={arch:?}: monolithic decode graph MUST have ZERO ctx.no_graph eager escapes"
        );
    }
}

#[test]
fn gdn_decay_gate_numerical_parity_vs_f64_reference_and_extremes() {
    use strassen::nn::{UnaryOp, gdn_decay_gate, unary};

    let engine = Engine::cpu(SmArch::Sm120);
    let ctx = StepCtx::with_engine(Arc::clone(&engine), 1024 * 1024).unwrap();

    let rows = 3usize;
    let hv = 11usize;
    let a_vals: Vec<f32> = [
        -1000.0_f32, -50.0, -25.0, -20.0, -1.5, 0.0, 1.5, 20.0, 25.0, 50.0, 1000.0,
        -20.5, -19.5, -0.25, 0.25, 3.0, 19.5, 20.5, 100.0, -100.0, 7.25, -7.25,
        0.001, -0.001, 10.0, -10.0, 19.99, -19.99, 20.01, -20.01, 42.0, -42.0, 5.5,
    ]
    .to_vec();
    let b_vals: Vec<f32> = a_vals.iter().map(|&v| v * 0.25).collect();
    let a_log_f32: Vec<f32> = vec![-25.0, -20.0, -5.0, -1.0, 0.0, 0.5, 1.0, 2.0, 5.0, 20.0, 25.0];
    let dt_bias_f32: Vec<f32> = vec![-3.0, -1.0, -0.5, 0.0, 0.1, 0.5, 1.0, 2.0, 4.0, -2.0, 0.25];

    // Exact f64 overflow-safe softplus reference.
    let softplus_f64 = |x: f64| -> f64 {
        if x > 30.0 {
            x
        } else if x < -30.0 {
            x.exp()
        } else {
            x.exp().ln_1p()
        }
    };

    // 1. Standalone `UnaryOp::Softplus` check on extremes.
    let a_t = ctx.from_host_f32(&a_vals, [rows, hv]).unwrap();
    let sp_t = unary(&ctx, &a_t, UnaryOp::Softplus).unwrap();
    let sp_out = ctx.to_host_f32(&sp_t).unwrap();
    for (&x, &y) in a_vals.iter().zip(sp_out.iter()) {
        assert!(y.is_finite(), "softplus({x}) produced non-finite {y}");
        let expected = softplus_f64(f64::from(x)) as f32;
        let tol = 1e-5_f32.max(expected.abs() * 1e-5);
        assert!(
            (y - expected).abs() <= tol,
            "softplus({x}): got {y}, expected {expected}"
        );
    }

    // 2. Fused `gdn_decay_gate` across F32, BF16, and FP16 `a_log`/`dt_bias` + fused `beta = sigmoid(b)`.
    let b_t = ctx.from_host_f32(&b_vals, [rows, hv]).unwrap();
    for param_dt in [DType::F32, DType::Bf16, DType::Fp16] {
        let a_log_raw = strassen::nn::to_dtype(
            &ctx,
            &ctx.from_host_f32(&a_log_f32, [hv]).unwrap(),
            param_dt,
        )
        .unwrap();
        let dt_bias_raw = strassen::nn::to_dtype(
            &ctx,
            &ctx.from_host_f32(&dt_bias_f32, [hv]).unwrap(),
            param_dt,
        )
        .unwrap();
        let a_log_q = ctx.to_host_f32(&a_log_raw).unwrap();
        let dt_bias_q = ctx.to_host_f32(&dt_bias_raw).unwrap();

        let mut g_out = ctx.alloc([1, rows, hv], DType::F32).unwrap();
        let mut beta_out = ctx.alloc([1, rows, hv], DType::F32).unwrap();
        gdn_decay_gate(
            &ctx,
            &a_t,
            &a_log_raw,
            &dt_bias_raw,
            Some(&b_t),
            &mut g_out,
            Some(&mut beta_out),
        )
        .unwrap();

        let g_got = ctx.to_host_f32(&g_out).unwrap();
        let beta_got = ctx.to_host_f32(&beta_out).unwrap();
        for r in 0..rows {
            for h in 0..hv {
                let idx = r * hv + h;
                assert!(g_got[idx].is_finite(), "g non-finite at ({r},{h}) {param_dt:?}");
                assert!(g_got[idx] <= 0.0, "g must be <= 0, got {}", g_got[idx]);
                let al = f64::from(a_log_q[h]).clamp(-20.0, 20.0);
                let g_ref = -(al.exp()) * softplus_f64(f64::from(a_vals[idx]) + f64::from(dt_bias_q[h]));
                let g_ref_f32 = g_ref as f32;
                let tol = 1e-4_f32.max(g_ref_f32.abs() * 2e-5);
                assert!(
                    (g_got[idx] - g_ref_f32).abs() <= tol,
                    "g mismatch ({param_dt:?}) at ({r},{h}): got {}, expected {g_ref_f32}",
                    g_got[idx]
                );

                let b_ref = (1.0 / (1.0 + (-f64::from(b_vals[idx])).exp())) as f32;
                assert!(
                    (beta_got[idx] - b_ref).abs() <= 1e-6,
                    "beta mismatch at ({r},{h}): got {}, expected {b_ref}",
                    beta_got[idx]
                );
            }
        }
    }
}

#[test]
fn ggml_kv_scatter_bounds_ring_strided_layout_and_all_five_formats() {
    use strassen::nn::ggml_kv_scatter;

    let engine = Engine::cpu(SmArch::Sm120);
    let ctx = StepCtx::with_engine(Arc::clone(&engine), 2 * 1024 * 1024).unwrap();

    let n_seqs = 2usize;
    let n_q = 3usize;
    let n_head_kv = 4usize;
    let head_dim = 64usize;
    let kv_cap = 8usize;

    let total_src = n_seqs * n_q * n_head_kv * head_dim;
    let k_data: Vec<f32> = (0..total_src)
        .map(|i| ((i as f32 * 0.137).sin()) * 3.5)
        .collect();
    let v_data: Vec<f32> = (0..total_src)
        .map(|i| ((i as f32 * 0.271).cos()) * 2.5)
        .collect();
    let k_src = ctx
        .from_host_f32(&k_data, [n_seqs, n_q, n_head_kv, head_dim])
        .unwrap();
    let v_src = ctx
        .from_host_f32(&v_data, [n_seqs, n_q, n_head_kv, head_dim])
        .unwrap();

    // Linear mode with valid, negative, and OOB positions: seq0=[1, -1, 99], seq1=[0, 7, 8].
    let pos_linear = ctx.from_host_i32(&[1, -1, 99, 0, 7, 8], [n_seqs, n_q]).unwrap();
    // Ring mode wrapping around kv_cap=8: seq0=[0, 9 (->1), 15 (->7)], seq1=[8 (->0), -2 (skip), 22 (->6)].
    let pos_ring = ctx.from_host_i32(&[0, 9, 15, 8, -2, 22], [n_seqs, n_q]).unwrap();

    for kv_dtype in [
        KvDType::F16,
        KvDType::Bf16,
        KvDType::Fp8E4m3,
        KvDType::Q8_0,
        KvDType::Q4_0,
    ] {
        let storage_dt = kv_dtype.storage_dtype();
        let row_elems = kv_dtype.row_storage_elems(head_dim).unwrap();
        let row_bytes = kv_dtype.row_bytes(head_dim).unwrap();
        let sentinel = vec![0x5Au8; n_seqs * n_head_kv * kv_cap * row_bytes];

        // 1. Linear bounds-checked scatter.
        let mut k_cache = ctx
            .alloc_persistent([n_seqs, n_head_kv, kv_cap, row_elems], storage_dt)
            .unwrap();
        let mut v_cache = ctx
            .alloc_persistent([n_seqs, n_head_kv, kv_cap, row_elems], storage_dt)
            .unwrap();
        let sent_t = strassen::tensor::Tensor::from_host_bytes(
            sentinel.clone(),
            [n_seqs, n_head_kv, kv_cap, row_elems],
            storage_dt,
        )
        .unwrap();
        strassen::nn::copy_into(&ctx, &sent_t, &mut k_cache).unwrap();
        strassen::nn::copy_into(&ctx, &sent_t, &mut v_cache).unwrap();

        ggml_kv_scatter(
            &ctx,
            &k_src,
            &v_src,
            &pos_linear,
            &mut k_cache,
            &mut v_cache,
            kv_dtype.ggml_type(),
            n_seqs,
            n_q,
            n_head_kv,
            head_dim,
            kv_cap,
            false,
        )
        .unwrap();

        let kb = ctx.to_host_bytes(&k_cache).unwrap();
        let vb = ctx.to_host_bytes(&v_cache).unwrap();
        let valid_pairs = [(0usize, 0usize, 1usize), (1, 0, 0), (1, 1, 7)];
        for &(s, t, phys) in &valid_pairs {
            for h in 0..n_head_kv {
                let src_off = ((s * n_q + t) * n_head_kv + h) * head_dim;
                let dst_off = ((s * n_head_kv + h) * kv_cap + phys) * row_bytes;
                let exp_k = kv_dtype.encode_f32_row(&k_data[src_off..src_off + head_dim]).unwrap();
                let exp_v = kv_dtype.encode_f32_row(&v_data[src_off..src_off + head_dim]).unwrap();
                assert_eq!(
                    &kb[dst_off..dst_off + row_bytes],
                    exp_k.as_slice(),
                    "K scatter mismatch for {kv_dtype:?} at (s={s},h={h},pos={phys})"
                );
                assert_eq!(
                    &vb[dst_off..dst_off + row_bytes],
                    exp_v.as_slice(),
                    "V scatter mismatch for {kv_dtype:?} at (s={s},h={h},pos={phys})"
                );
            }
        }
        // Untouched slots (e.g. s=0, pos=0 and pos=2) MUST keep sentinel 0x5A bytes!
        for h in 0..n_head_kv {
            let untouched_off = (h * kv_cap + 2) * row_bytes;
            assert!(
                kb[untouched_off..untouched_off + row_bytes].iter().all(|&b| b == 0x5A),
                "OOB/negative pos corrupted untouched slot for {kv_dtype:?}"
            );
        }

        // 2. Sliding-window ring-modulo scatter (`is_ring = true`).
        strassen::nn::copy_into(&ctx, &sent_t, &mut k_cache).unwrap();
        strassen::nn::copy_into(&ctx, &sent_t, &mut v_cache).unwrap();
        ggml_kv_scatter(
            &ctx,
            &k_src,
            &v_src,
            &pos_ring,
            &mut k_cache,
            &mut v_cache,
            kv_dtype.ggml_type(),
            n_seqs,
            n_q,
            n_head_kv,
            head_dim,
            kv_cap,
            true,
        )
        .unwrap();
        let kb_r = ctx.to_host_bytes(&k_cache).unwrap();
        for &(s, t, phys) in &[
            (0usize, 0usize, 0usize),
            (0, 1, 1),
            (0, 2, 7),
            (1, 0, 0),
            (1, 2, 6),
        ] {
            for h in 0..n_head_kv {
                let src_off = ((s * n_q + t) * n_head_kv + h) * head_dim;
                let dst_off = ((s * n_head_kv + h) * kv_cap + phys) * row_bytes;
                let exp_k = kv_dtype.encode_f32_row(&k_data[src_off..src_off + head_dim]).unwrap();
                assert_eq!(
                    &kb_r[dst_off..dst_off + row_bytes],
                    exp_k.as_slice(),
                    "ring K scatter mismatch for {kv_dtype:?} at (s={s},h={h},phys={phys})"
                );
            }
        }
    }
}

#[test]
fn qsa_sparse_mask_ple_gather_conv_and_moe_weighted_sum_parity() {
    use strassen::nn::{ggml_qsa_sparse_mask, moe_weighted_sum_f32, ple_gather_conv_f32};

    let engine = Engine::cpu(SmArch::Sm120);
    let ctx = StepCtx::with_engine(Arc::clone(&engine), 2 * 1024 * 1024).unwrap();

    // 1. QSA sparse indexer mask parity vs `QsaIndexerState`!
    let kv_cap = 16usize;
    let idim = 4usize;
    let pool_size = 4usize;
    let top_k_blocks = 1usize;
    let num_pools = kv_cap.div_ceil(pool_size);
    let mut d_kc = ctx.alloc_persistent([kv_cap, idim], DType::F32).unwrap();
    let mut d_pk = ctx.alloc_persistent([num_pools, idim], DType::F32).unwrap();
    let mut d_mask = ctx.alloc_persistent([1, 2, kv_cap], DType::Fp16).unwrap();

    // Prefill 8 positions (completes pool 0 = [1,0,0,0] and pool 1 = [0,1,0,0]).
    let mut ik_pre = vec![0.0_f32; 8 * idim];
    for pos in 0..4 {
        ik_pre[pos * idim] = 1.0;
    }
    for pos in 4..8 {
        ik_pre[pos * idim + 1] = 2.0;
    }
    let ik_pre_t = ctx.from_host_f32(&ik_pre, [8, idim]).unwrap();
    let pos_pre_t = ctx.from_host_i32(&[0, 1, 2, 3, 4, 5, 6, 7], [8]).unwrap();
    ggml_qsa_sparse_mask(
        &ctx,
        None,
        &ik_pre_t,
        &pos_pre_t,
        &mut d_kc,
        &mut d_pk,
        None,
        8,
        idim,
        pool_size,
        top_k_blocks,
        kv_cap,
    )
    .unwrap();

    // Decode m=2 tokens at positions 8 and 9: token 0 prefers pool 0, token 1 prefers pool 1!
    let iq_dec = ctx
        .from_host_f32(&[10.0, 0.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0], [2, idim])
        .unwrap();
    let ik_dec = ctx.from_host_f32(&vec![0.5_f32; 2 * idim], [2, idim]).unwrap();
    let pos_dec = ctx.from_host_i32(&[8, 9], [2]).unwrap();
    ggml_qsa_sparse_mask(
        &ctx,
        Some(&iq_dec),
        &ik_dec,
        &pos_dec,
        &mut d_kc,
        &mut d_pk,
        Some(&mut d_mask),
        2,
        idim,
        pool_size,
        top_k_blocks,
        kv_cap,
    )
    .unwrap();
    let mask_raw = ctx.to_host_bytes(&d_mask).unwrap();
    let allowed = |t: usize, k: usize| -> bool {
        let off = (t * kv_cap + k) * 2;
        u16::from_le_bytes([mask_raw[off], mask_raw[off + 1]]) == 0x0000
    };
    // Token 0 (pos=8, my_pool=2): pool 0 (0..4) + causal my_pool (8..=8) allowed; pool 1 (4..8) and future (9..16) masked!
    for k in 0..kv_cap {
        let exp = (k < 4) || (k == 8);
        assert_eq!(allowed(0, k), exp, "QSA token 0 mask mismatch at k={k}");
    }
    // Token 1 (pos=9, my_pool=2): pool 1 (4..8) + causal my_pool (8..=9) allowed; pool 0 (0..4) and future (10..16) masked!
    for k in 0..kv_cap {
        let exp = (4..=9).contains(&k);
        assert_eq!(allowed(1, k), exp, "QSA token 1 mask mismatch at k={k}");
    }

    // 2. PLE gather + dilated causal Conv1d parity vs `PleConvHistory`!
    let table_rows = 8usize;
    let d_ple = 4usize;
    let num_heads = 2usize;
    let k_size = 3usize;
    let dilation = 2usize;
    let hist_w = (k_size - 1) * dilation;
    let table_vals: Vec<f32> = (0..table_rows * d_ple)
        .map(|i| (i as f32 + 1.0) * 0.25)
        .collect();
    let conv_w_vals: Vec<f32> = (0..d_ple * k_size)
        .map(|i| (i as f32) * 0.3 - 0.5)
        .collect();
    let hist_init: Vec<f32> = (0..d_ple * hist_w).map(|i| (i as f32) * 0.1).collect();
    let hash_rows = [1i32, 3, 2, 5, 0, 7]; // m = 3, num_heads = 2

    let table_t = ctx.from_host_f32(&table_vals, [table_rows, d_ple]).unwrap();
    let conv_w_t = ctx.from_host_f32(&conv_w_vals, [d_ple, k_size]).unwrap();
    let hist_in_t = ctx.from_host_f32(&hist_init, [d_ple, hist_w]).unwrap();
    let hash_t = ctx.from_host_i32(&hash_rows, [3, num_heads]).unwrap();
    let mut conved_out = ctx.alloc([3, d_ple], DType::F32).unwrap();
    let mut hist_out = ctx.alloc([d_ple, hist_w], DType::F32).unwrap();
    ple_gather_conv_f32(
        &ctx,
        &table_t,
        &hash_t,
        &conv_w_t,
        Some(&hist_in_t),
        &mut conved_out,
        Some(&mut hist_out),
        k_size,
        dilation,
    )
    .unwrap();

    // Sequential reference matching `incremental_ple_step`.
    let mut ref_hist = hist_init.clone();
    let mut ref_out = vec![0.0_f32; 3 * d_ple];
    for t in 0..3 {
        let mut col = vec![0.0_f32; d_ple];
        for h in 0..num_heads {
            let row = hash_rows[t * num_heads + h] as usize;
            for c in 0..d_ple {
                col[c] += table_vals[row * d_ple + c] * 0.5;
            }
        }
        for c in 0..d_ple {
            let mut acc = 0.0_f32;
            for tap in 0..k_size {
                let lag = (k_size - 1 - tap) * dilation;
                let sample = if lag == 0 {
                    col[c]
                } else {
                    ref_hist[c * hist_w + (hist_w - lag)]
                };
                acc += sample * conv_w_vals[c * k_size + tap];
            }
            ref_out[t * d_ple + c] = acc;
            let sl = &mut ref_hist[c * hist_w..(c + 1) * hist_w];
            sl.copy_within(1..hist_w, 0);
            sl[hist_w - 1] = col[c];
        }
    }
    let got_out = ctx.to_host_f32(&conved_out).unwrap();
    let got_hist = ctx.to_host_f32(&hist_out).unwrap();
    for (i, (&g, &r)) in got_out.iter().zip(ref_out.iter()).enumerate() {
        assert!((g - r).abs() < 1e-5, "PLE conved mismatch at {i}: {g} vs {r}");
    }
    for (i, (&g, &r)) in got_hist.iter().zip(ref_hist.iter()).enumerate() {
        assert!((g - r).abs() < 1e-5, "PLE hist_out mismatch at {i}: {g} vs {r}");
    }

    // 3. `moe_weighted_sum_f32` (routed combine + accumulated gated shared expert)!
    let exp_out = ctx
        .from_host_f32(&[1.0, 2.0, 3.0, 10.0, 20.0, 30.0, 2.0, 4.0, 6.0, 5.0, 5.0, 5.0], [2, 2, 3])
        .unwrap();
    let weights = ctx.from_host_f32(&[0.25, 0.75, 0.5, 0.5], [2, 2]).unwrap();
    let mut dst = ctx.alloc([2, 3], DType::F32).unwrap();
    moe_weighted_sum_f32(&ctx, &exp_out, &weights, &mut dst, false).unwrap();
    let shared = ctx.from_host_f32(&[4.0, 4.0, 4.0, 8.0, 8.0, 8.0], [2, 1, 3]).unwrap();
    let shared_gate = ctx.from_host_f32(&[0.5, 0.25], [2, 1]).unwrap();
    moe_weighted_sum_f32(&ctx, &shared, &shared_gate, &mut dst, true).unwrap();
    let combined = ctx.to_host_f32(&dst).unwrap();
    let expected = [
        0.25 * 1.0 + 0.75 * 10.0 + 0.5 * 4.0,
        0.25 * 2.0 + 0.75 * 20.0 + 0.5 * 4.0,
        0.25 * 3.0 + 0.75 * 30.0 + 0.5 * 4.0,
        0.5 * 2.0 + 0.5 * 5.0 + 0.25 * 8.0,
        0.5 * 4.0 + 0.5 * 5.0 + 0.25 * 8.0,
        0.5 * 6.0 + 0.5 * 5.0 + 0.25 * 8.0,
    ];
    for (i, (&g, &e)) in combined.iter().zip(expected.iter()).enumerate() {
        assert!((g - e).abs() < 1e-6, "MoE weighted sum mismatch at {i}: {g} vs {e}");
    }
}

// ============================================================================
// cr-401 M2D: Fused RMSNorm+Q8_1, Device Greedy Argmax, Standalone GGUF BPE
// ============================================================================

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = mant;
            let mut e = 127i32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            f32::from_bits(sign | ((e as u32) << 23) | (m << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7f80_0000 | (mant << 13))
    } else {
        let e = exp + (127 - 15);
        f32::from_bits(sign | (e << 23) | (mant << 13))
    }
}

fn f32_to_f16_bits_rn(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (14 - e);
        return sign | ((m + 1) >> 1) as u16;
    }
    let rounded = mant + 0x0000_0fff + ((mant >> 13) & 1);
    if (rounded & 0x0080_0000) != 0 {
        sign | (((e + 1) as u16) << 10)
    } else {
        sign | ((e as u16) << 10) | ((rounded >> 13) as u16)
    }
}

#[test]
fn m2d_fused_rms_norm_q8_1_numerical_parity_f64() {
    use strassen::nn::{
        GGML_BLOCK_Q8_1_BYTES, GGML_QK8_1, GgmlType, ggml_rms_norm_q8_1_into, to_dtype,
    };

    let engine = cpu_engine();
    let ctx = cpu_ctx(&engine);

    for &(nrows, ncols) in &[(3usize, 96usize), (2usize, 512usize)] {
        let x_vals: Vec<f32> = (0..nrows * ncols)
            .map(|i| ((i as f32 * 0.37).sin() * 2.5) + ((i % 7) as f32 - 3.0) * 0.15)
            .collect();
        let w_f32_vals: Vec<f32> = (0..ncols)
            .map(|i| 0.8 + ((i as f32 * 0.19).cos() * 0.35))
            .collect();
        let x = ctx.from_host_f32(&x_vals, [nrows, ncols]).unwrap();
        let w_f32 = ctx.from_host_f32(&w_f32_vals, [ncols]).unwrap();
        let w_f16 = to_dtype(&ctx, &w_f32, DType::Fp16).unwrap();
        let w_bf16 = to_dtype(&ctx, &w_f32, DType::Bf16).unwrap();
        let eps = 1e-6_f32;

        for (label, w_opt) in [
            ("f32", Some(&w_f32)),
            ("fp16", Some(&w_f16)),
            ("bf16", Some(&w_bf16)),
            ("none", None),
        ] {
            let eff_w_f64: Vec<f64> = match w_opt {
                Some(wt) => ctx
                    .to_host_f32(wt)
                    .unwrap()
                    .into_iter()
                    .map(f64::from)
                    .collect(),
                None => vec![1.0_f64; ncols],
            };

            for add_one_offset in [false, true] {
                for write_norm in [true, false] {
                    let row_q8_bytes = GgmlType::q8_1_row_bytes(ncols);
                    let mut dst_q8 = ctx.alloc([nrows * row_q8_bytes], DType::U8).unwrap();
                    let mut dst_norm = ctx.alloc([nrows, ncols], DType::F32).unwrap();
                    ggml_rms_norm_q8_1_into(
                        &ctx,
                        &x,
                        w_opt,
                        eps,
                        add_one_offset,
                        &mut dst_q8,
                        if write_norm {
                            Some(&mut dst_norm)
                        } else {
                            None
                        },
                    )
                    .unwrap();

                    let q8_bytes = ctx.to_host_bytes(&dst_q8).unwrap();
                    let norm_got = if write_norm {
                        Some(ctx.to_host_f32(&dst_norm).unwrap())
                    } else {
                        None
                    };

                    let real_blocks = ncols / GGML_QK8_1;
                    let padded_blocks = row_q8_bytes / GGML_BLOCK_Q8_1_BYTES;
                    for r in 0..nrows {
                        let row_x = &x_vals[r * ncols..(r + 1) * ncols];
                        let mean_sq: f64 =
                            row_x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>()
                                / (ncols as f64);
                        let inv_rms = 1.0_f64 / (mean_sq + f64::from(eps)).sqrt();

                        let mut ref_norm = vec![0.0_f64; ncols];
                        for c in 0..ncols {
                            let w = if w_opt.is_some() && add_one_offset {
                                eff_w_f64[c] + 1.0
                            } else {
                                eff_w_f64[c]
                            };
                            ref_norm[c] = f64::from(row_x[c]) * inv_rms * w;
                            if let Some(ref ng) = norm_got {
                                let diff = (f64::from(ng[r * ncols + c]) - ref_norm[c]).abs();
                                assert!(
                                    diff < 1e-5,
                                    "dst_norm mismatch ({label}, add_one={add_one_offset}, ncols={ncols}) at ({r},{c}): got {} vs ref {}",
                                    ng[r * ncols + c],
                                    ref_norm[c]
                                );
                            }
                        }

                        // Verify every real block_q8_1 (d, s, qs[32]) against exact f64 reference!
                        for blk in 0..real_blocks {
                            let base = r * row_q8_bytes + blk * GGML_BLOCK_Q8_1_BYTES;
                            let d_got =
                                f16_bits_to_f32(u16::from_le_bytes([q8_bytes[base], q8_bytes[base + 1]]));
                            let s_got = f16_bits_to_f32(u16::from_le_bytes([
                                q8_bytes[base + 2],
                                q8_bytes[base + 3],
                            ]));

                            let slice = &ref_norm[blk * GGML_QK8_1..(blk + 1) * GGML_QK8_1];
                            let amax = slice.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
                            let d_ref_f32 = (amax / 127.0_f64) as f32;
                            let d_ref_h = f16_bits_to_f32(f32_to_f16_bits_rn(d_ref_f32));
                            assert!(
                                (d_got - d_ref_h).abs() <= 1e-3 * d_ref_h.abs().max(1e-3),
                                "Q8_1 d mismatch ({label}, add_one={add_one_offset}) row={r} blk={blk}: {d_got} vs {d_ref_h}"
                            );

                            let mut q_sum_ref = 0i32;
                            let mut q_sum_got = 0i32;
                            for j in 0..GGML_QK8_1 {
                                let q_got = q8_bytes[base + 4 + j] as i8;
                                let q_ref = if d_ref_f32 > 0.0 {
                                    (slice[j] / f64::from(d_ref_f32)).round().clamp(-127.0, 127.0)
                                        as i8
                                } else {
                                    0i8
                                };
                                assert!(
                                    (i32::from(q_got) - i32::from(q_ref)).abs() <= 1,
                                    "Q8_1 q mismatch ({label}, add_one={add_one_offset}) row={r} blk={blk} j={j}: {q_got} vs {q_ref}"
                                );
                                q_sum_ref += i32::from(q_ref);
                                q_sum_got += i32::from(q_got);
                            }
                            let s_ref = d_got * (q_sum_got as f32);
                            let s_ref_h = f16_bits_to_f32(f32_to_f16_bits_rn(s_ref));
                            assert!(
                                (s_got - s_ref_h).abs() <= 2e-2 * s_ref_h.abs().max(1e-2) + 1e-3,
                                "Q8_1 s mismatch ({label}, add_one={add_one_offset}) row={r} blk={blk}: got {s_got} vs ref {s_ref_h} (q_sum_ref={q_sum_ref}, q_sum_got={q_sum_got})"
                            );
                        }

                        // Verify MATRIX_ROW_PADDING tail blocks are strictly zeroed!
                        for blk in real_blocks..padded_blocks {
                            let base = r * row_q8_bytes + blk * GGML_BLOCK_Q8_1_BYTES;
                            assert!(
                                q8_bytes[base..base + GGML_BLOCK_Q8_1_BYTES]
                                    .iter()
                                    .all(|&b| b == 0),
                                "Q8_1 padding tail block {blk} must be strictly zeroed"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn m2d_argmax_f32_numerical_parity() {
    use strassen::nn::argmax_f32_into;

    let engine = cpu_engine();
    let ctx = cpu_ctx(&engine);

    let run_case = |logits: &[f32]| -> i32 {
        let t = ctx.from_host_f32(logits, [1, logits.len()]).unwrap();
        let mut dst = ctx.alloc([1], DType::I32).unwrap();
        argmax_f32_into(&ctx, &t, &mut dst).unwrap();
        let b = ctx.to_host_bytes(&dst).unwrap();
        i32::from_le_bytes([b[0], b[1], b[2], b[3]])
    };

    // Non-multiple-of-4 tail & exact lowest-index tie breaking.
    assert_eq!(run_case(&[3.5, 3.5, 3.5, 1.0, 2.0, 3.5, 0.0]), 0);
    assert_eq!(run_case(&[1.0, 5.0, 5.0, 4.9, 5.0]), 1);
    assert_eq!(run_case(&[-100.0, -0.5, -2.0, -0.5]), 1);
    assert_eq!(run_case(&[f32::NAN, f32::NEG_INFINITY, -3.0, f32::NAN]), 2);
    assert_eq!(run_case(&[f32::NAN, f32::NAN]), 0);

    // Multi-stride + scalar tail (4097) and full Qwen3.5/Qwen4 vocab size (248_320)!
    let mut medium = vec![-1.0_f32; 4097];
    medium[4096] = 7.25;
    assert_eq!(run_case(&medium), 4096);

    let mut qwen_vocab = vec![-4.0_f32; 248_320];
    qwen_vocab[151_645] = 12.5;
    qwen_vocab[248_319] = 12.5; // tie -> lowest index wins!
    let got = run_case(&qwen_vocab);
    assert_eq!(got, 151_645);
    let host_canon = sample_canonical(
        &qwen_vocab,
        None,
        &PenaltyHistogram::new(),
        &[],
        SamplingParams::greedy(),
        0,
    );
    assert_eq!(got as u32, host_canon);
}

#[test]
fn m2d_monolithic_graph_fused_rmsnorm_and_device_greedy_argmax() {
    for arch in [QwenArch::Qwen3, QwenArch::Qwen35, QwenArch::Qwen4Exp] {
        let (engine, model) = load_tiny_model(arch, 2026);
        let mut ctx = cpu_ctx(&engine);

        // 1. Direct monolithic graph capture & replay: 1 segment, 0 eager breaks, d_argmax_id parity!
        let kv_plan = KvCachePlan::from_config(&model.config, KvDType::F16, 64, 1, 1).unwrap();
        let mut kv_cache = DeviceKvCache::allocate(&ctx, kv_plan).unwrap();
        let mut bufs = DecodeGraphBuffers::allocate(&ctx, &model.config, kv_cache.plan(), 1).unwrap();
        let bank = GgmlWeightBank::new();
        let mut cache = DecodeGraphCache::new(4, true);

        let key = DecodeGraphKey {
            model_id: 99,
            batch_m: 1,
            kv_capacity: kv_cache.kv_capacity(),
            has_mtp: false,
            kv_dtype: KvDType::F16,
            workspace_va_fingerprint: bufs.va_fingerprint(),
            scratch_gen: ctx.engine().graph_scratch_generation(),
        };
        for step in 0..4usize {
            ctx.begin_step();
            kv_cache.update_seq_len(&ctx, step + 1).unwrap();
            bufs.upload_step_inputs(&ctx, &[3 + step as u32], &[step as i32])
                .unwrap();
            if let Some(ref ple) = model.config.ple {
                bufs.upload_ple_hash_rows(&ctx, &[vec![0usize; ple.num_heads.max(1)]])
                    .unwrap();
            }
            let _ = cache
                .run_whole_token_graph(&mut ctx, &key, |c| {
                    record_cuda_whole_token_decode_graph(c, &model, &bank, &mut kv_cache, &mut bufs)
                })
                .unwrap();

            // `d_argmax_id` produced inside the monolithic graph tail MUST match host argmax of `d_logits`!
            let logits = ctx.to_host_f32(&bufs.d_logits).unwrap();
            let id_bytes = ctx.to_host_bytes(&bufs.d_argmax_id).unwrap();
            let dev_argmax =
                i32::from_le_bytes([id_bytes[0], id_bytes[1], id_bytes[2], id_bytes[3]]) as u32;
            let host_argmax = sample_canonical(
                &logits,
                None,
                &PenaltyHistogram::new(),
                &[],
                SamplingParams::greedy(),
                step,
            );
            assert_eq!(dev_argmax, host_argmax, "{arch:?} step {step} d_argmax_id mismatch");
        }
        let stats = cache.stats();
        assert_eq!(stats.max_captured_segments, 1, "{arch:?} must be 1-segment monolithic graph");
        assert!(
            !stats.any_eager_segments,
            "{arch:?} must have zero eager/no_graph escapes"
        );
        assert_eq!(stats.step.captures, 1);
        assert!(stats.step.replays >= 2);

        // 2. End-to-end `QwenDecodeSession`: greedy fast path (`step_greedy_token`) MUST match
        //    explicit `step_from_logits` token-for-token!
        let prompt = [1u32, 4, 7, 2];
        let mut sess_greedy = QwenDecodeSession::new(
            &ctx,
            &model,
            "m2d-greedy",
            501,
            DecodeStepMode::SingleStepOverlap,
            KvDType::F16,
            64,
            None,
            true,
        )
        .unwrap();
        assert!(sess_greedy.can_use_device_greedy_argmax(SamplingParams::greedy()));
        assert!(!sess_greedy.can_use_device_greedy_argmax(SamplingParams {
            temperature: 0.7,
            ..SamplingParams::greedy()
        }));
        assert!(!sess_greedy.can_use_device_greedy_argmax(SamplingParams {
            presence_penalty: 0.2,
            ..SamplingParams::greedy()
        }));
        assert!(!sess_greedy.can_use_device_greedy_argmax(SamplingParams {
            frequency_penalty: 0.1,
            ..SamplingParams::greedy()
        }));

        let out_greedy = sess_greedy
            .generate(
                &mut ctx,
                &model,
                None,
                &prompt,
                &DecodeGenerateRequest {
                    max_new_tokens: 6,
                    sampling: SamplingParams::greedy(),
                    eos_token_id: None,
                    stop_sequence: None,
                    draft_override: None,
                },
            )
            .unwrap();
        assert_eq!(out_greedy.generated_tokens.len(), 6);
        assert_eq!(out_greedy.graph_stats.max_captured_segments, 1);
        assert!(!out_greedy.graph_stats.any_eager_segments);

        // Reference explicit `step_from_logits` loop.
        let mut sess_ref = QwenDecodeSession::new(
            &ctx,
            &model,
            "m2d-ref",
            502,
            DecodeStepMode::SingleStepOverlap,
            KvDType::F16,
            64,
            None,
            true,
        )
        .unwrap();
        let mut cur_logits = sess_ref.prefill_prompt(&ctx, &model, None, &prompt).unwrap();
        let mut ref_toks = Vec::new();
        for _ in 0..6 {
            let (sum, next_l) = sess_ref
                .step_from_logits(
                    &mut ctx,
                    &model,
                    None,
                    &cur_logits,
                    SamplingParams::greedy(),
                    None,
                    None,
                )
                .unwrap();
            ref_toks.extend_from_slice(&sum.committed_tokens);
            cur_logits = next_l;
        }
        assert_eq!(
            out_greedy.generated_tokens, ref_toks,
            "{arch:?} greedy fast path must match step_from_logits bit-for-bit"
        );

        // 3. `step_undrafted_device_token` preserves all DecodeStateMachine invariants in O(1)!
        let sm_cfg = crate::cuda_decode::decode_state_config_from_model(
            &model.config,
            DecodeStepMode::SingleStepOverlap,
            64,
        );
        let mut sm = DecodeStateMachine::new(sm_cfg, None).unwrap();
        for tok in [10u32, 11, 12, 13, 14] {
            sm.step_undrafted_device_token(tok, None).unwrap();
        }
        assert_eq!(sm.pos_c, 5);
        assert_eq!(sm.output_stream, vec![10, 11, 12, 13, 14]);
        sm.flush_recurrent().unwrap();
    }
}

fn build_synthetic_qwen_gguf_v3_bytes() -> Vec<u8> {
    // Authentic GPT-2 byte-to-unicode table covering all 256 byte values.
    let mut byte_to_char = ['\0'; 256];
    let mut next_cp = 0x0100u32;
    for b in 0u16..=255 {
        let is_direct = (0x21..=0x7E).contains(&b)
            || (0xA1..=0xAC).contains(&b)
            || (0xAE..=0xFF).contains(&b);
        if is_direct {
            byte_to_char[b as usize] = char::from(b as u8);
        } else {
            byte_to_char[b as usize] = char::from_u32(next_cp).unwrap();
            next_cp += 1;
        }
    }
    let encode_piece = |s: &str| -> String {
        s.as_bytes()
            .iter()
            .map(|&b| byte_to_char[b as usize])
            .collect()
    };

    let mut tokens: Vec<String> = (0..256).map(|b| byte_to_char[b].to_string()).collect();
    let mut token_types: Vec<i32> = vec![1; 256]; // NORMAL
    let mut merges: Vec<String> = Vec::new();

    // Add realistic BPE merges for ASCII words + space prefix + CJK ("你好")!
    let mut add_merge = |a: &str, b: &str| {
        merges.push(format!("{a} {b}"));
        tokens.push(format!("{a}{b}"));
        token_types.push(1);
    };
    let sp = byte_to_char[b' ' as usize].to_string();
    add_merge("H", "e");
    add_merge("He", "l");
    add_merge("Hel", "l");
    add_merge("Hell", "o");
    add_merge(&sp, "w");
    add_merge(&format!("{sp}w"), "o");
    add_merge(&format!("{sp}wo"), "r");
    add_merge(&format!("{sp}wor"), "l");
    add_merge(&format!("{sp}worl"), "d");
    add_merge("'", "m");

    // Multi-byte UTF-8 merge for CJK character '你' (E4 BD A0).
    let ni_b = "你".as_bytes();
    let n0 = byte_to_char[ni_b[0] as usize].to_string();
    let n1 = byte_to_char[ni_b[1] as usize].to_string();
    let n2 = byte_to_char[ni_b[2] as usize].to_string();
    add_merge(&n0, &n1);
    add_merge(&format!("{n0}{n1}"), &n2);
    assert_eq!(tokens.last().unwrap(), &encode_piece("你"));

    // Qwen2 / Qwen3 / Qwen4 special & user-defined tokens.
    let eos_id = tokens.len() as u32;
    tokens.push("<|endoftext|>".to_owned());
    token_types.push(3); // CONTROL
    let im_start_id = tokens.len() as u32;
    tokens.push("<|im_start|>".to_owned());
    token_types.push(3); // CONTROL
    let im_end_id = tokens.len() as u32;
    tokens.push("<|im_end|>".to_owned());
    token_types.push(3); // CONTROL
    tokens.push("<think>".to_owned());
    token_types.push(4); // USER_DEFINED
    tokens.push("</think>".to_owned());
    token_types.push(4); // USER_DEFINED

    let mut buf = Vec::new();
    let write_str = |b: &mut Vec<u8>, s: &str| {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    };

    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes()); // v3
    buf.extend_from_slice(&0u64.to_le_bytes()); // 0 tensors
    buf.extend_from_slice(&9u64.to_le_bytes()); // 9 KV entries

    // 1. tokenizer.ggml.model = "gpt2"
    write_str(&mut buf, "tokenizer.ggml.model");
    buf.extend_from_slice(&8u32.to_le_bytes());
    write_str(&mut buf, "gpt2");

    // 2. tokenizer.ggml.pre = "qwen2"
    write_str(&mut buf, "tokenizer.ggml.pre");
    buf.extend_from_slice(&8u32.to_le_bytes());
    write_str(&mut buf, "qwen2");

    // 3. tokenizer.ggml.tokens (STRING array)
    write_str(&mut buf, "tokenizer.ggml.tokens");
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
    for t in &tokens {
        write_str(&mut buf, t);
    }

    // 4. tokenizer.ggml.merges (STRING array)
    write_str(&mut buf, "tokenizer.ggml.merges");
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&(merges.len() as u64).to_le_bytes());
    for m in &merges {
        write_str(&mut buf, m);
    }

    // 5. tokenizer.ggml.token_type (I32 array)
    write_str(&mut buf, "tokenizer.ggml.token_type");
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&5u32.to_le_bytes());
    buf.extend_from_slice(&(token_types.len() as u64).to_le_bytes());
    for &tt in &token_types {
        buf.extend_from_slice(&tt.to_le_bytes());
    }

    // 6. tokenizer.ggml.bos_token_id
    write_str(&mut buf, "tokenizer.ggml.bos_token_id");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&im_start_id.to_le_bytes());

    // 7. tokenizer.ggml.eos_token_id
    write_str(&mut buf, "tokenizer.ggml.eos_token_id");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&im_end_id.to_le_bytes());

    // 8. tokenizer.ggml.add_bos_token = false
    write_str(&mut buf, "tokenizer.ggml.add_bos_token");
    buf.extend_from_slice(&7u32.to_le_bytes());
    buf.push(0u8);

    // 9. tokenizer.chat_template
    write_str(&mut buf, "tokenizer.chat_template");
    buf.extend_from_slice(&8u32.to_le_bytes());
    write_str(
        &mut buf,
        "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}",
    );

    let _ = eos_id;
    buf
}

#[test]
fn m2d_standalone_gguf_embedded_bpe_tokenizer_and_tensor_mapping() {
    use std::io::Cursor;

    use crate::te_service::PromptTokenizer;
    use crate::tokenizer::{
        QwenTokenizer, map_gguf_tensor_name, map_gguf_tensor_name_with_options, parse_gguf_header,
    };

    // 1. Parse real GGUF v3 binary header and construct `QwenTokenizer` with ZERO `tokenizer.json`!
    let bytes = build_synthetic_qwen_gguf_v3_bytes();
    let mut cursor = Cursor::new(bytes);
    let header = parse_gguf_header(&mut cursor).unwrap();
    assert_eq!(header.version, 3);
    let tok = QwenTokenizer::from_gguf_kv(&header.kv).unwrap();
    assert_eq!(tok.gguf_pre(), Some("qwen2"));
    assert!(tok.chat_template().unwrap().contains("<|im_start|>"));
    assert_eq!(tok.bos_token_id(), tok.token_to_id("<|im_start|>"));
    assert_eq!(tok.eos_token_id(), tok.token_to_id("<|im_end|>"));
    assert!(tok.eos_token_ids().contains(&tok.token_to_id("<|endoftext|>").unwrap()));

    // Verify special/user-defined tokens tokenize atomically + byte-level UTF-8 (CJK + emoji) roundtrips!
    let sample = "<|im_start|>user\nHello world! I'm 2026 你好 🚀<|im_end|>\n<|im_start|>assistant\n<think>ok</think>Hello world<|im_end|>";
    let ids = tok.encode(sample);
    let im_start = tok.token_to_id("<|im_start|>").unwrap();
    let im_end = tok.token_to_id("<|im_end|>").unwrap();
    let think_open = tok.token_to_id("<think>").unwrap();
    let think_close = tok.token_to_id("</think>").unwrap();
    assert_eq!(ids[0], im_start);
    assert!(ids.contains(&im_end));
    assert!(ids.contains(&think_open));
    assert!(ids.contains(&think_close));
    // Merged "Hello" and " world" and "你" must collapse into single BPE tokens!
    assert_eq!(tok.decode(&ids, false), sample);
    // Stripping CONTROL special tokens removes `<|im_start|>`/`<|im_end|>` while keeping content!
    let stripped = tok.decode(&ids, true);
    assert!(!stripped.contains("<|im_start|>"));
    assert!(!stripped.contains("<|im_end|>"));
    assert!(stripped.contains("Hello world! I'm 2026 你好 🚀"));
    assert!(stripped.contains("<think>ok</think>"));

    // Verify `PromptTokenizer` trait implementation works standalone!
    let prompt_out = tok.tokenize("Hello world 你好", 128).unwrap();
    assert!(!prompt_out.input_ids.is_empty());
    assert_eq!(prompt_out.input_ids.len(), prompt_out.attention_mask.len());

    // 2. Verify `tokenizer.ggml.pre` mapping covers all major 2026 LLM families.
    for pre in ["qwen2", "qwen35", "llama-bpe", "deepseek-llm", "tekken"] {
        assert!(
            QwenTokenizer::pre_tokenizer_regex(pre).is_some(),
            "expected pre-tokenizer regex for {pre:?}"
        );
    }
    // SentencePiece / Gemma uses Metaspace (None regex).
    assert!(QwenTokenizer::pre_tokenizer_regex("gemma").is_none());

    // 3. Complete GGUF `blk.N.*` tensor name mapping across Dense Qwen3, Hybrid GDN Qwen3.5,
    //    MoE + QSA + PLE Qwen4Exp, and 4-norm Gemma4!
    let expected_mappings = [
        ("token_embd.weight", "model.embed_tokens.weight"),
        ("output_norm.weight", "model.norm.weight"),
        ("output.weight", "lm_head.weight"),
        ("per_layer_token_embd.weight", "model.ple_embed.weight"),
        // Dense Qwen3
        ("blk.0.attn_norm.weight", "model.layers.0.input_layernorm.weight"),
        ("blk.0.ffn_norm.weight", "model.layers.0.post_attention_layernorm.weight"),
        ("blk.0.attn_q.weight", "model.layers.0.self_attn.q_proj.weight"),
        ("blk.0.attn_k.weight", "model.layers.0.self_attn.k_proj.weight"),
        ("blk.0.attn_v.weight", "model.layers.0.self_attn.v_proj.weight"),
        ("blk.0.attn_output.weight", "model.layers.0.self_attn.o_proj.weight"),
        ("blk.0.attn_q_norm.weight", "model.layers.0.self_attn.q_norm.weight"),
        ("blk.0.attn_k_norm.weight", "model.layers.0.self_attn.k_norm.weight"),
        ("blk.0.ffn_gate.weight", "model.layers.0.mlp.gate_proj.weight"),
        ("blk.0.ffn_up.weight", "model.layers.0.mlp.up_proj.weight"),
        ("blk.0.ffn_down.weight", "model.layers.0.mlp.down_proj.weight"),
        // Hybrid GDN Qwen3.5 / Qwen4
        ("blk.1.attn_qkv.weight", "model.layers.1.linear_attn.in_proj_qkv.weight"),
        ("blk.1.ssm_in.weight", "model.layers.1.linear_attn.in_proj_qkv.weight"),
        ("blk.1.attn_gate.weight", "model.layers.1.linear_attn.in_proj_z.weight"),
        ("blk.1.ssm_alpha.weight", "model.layers.1.linear_attn.in_proj_a.weight"),
        ("blk.1.ssm_beta.weight", "model.layers.1.linear_attn.in_proj_b.weight"),
        ("blk.1.ssm_a", "model.layers.1.linear_attn.A_log"),
        ("blk.1.ssm_dt.bias", "model.layers.1.linear_attn.dt_bias"),
        ("blk.1.ssm_conv1d.weight", "model.layers.1.linear_attn.conv1d.weight"),
        ("blk.1.ssm_norm.weight", "model.layers.1.linear_attn.norm.weight"),
        ("blk.1.ssm_out.weight", "model.layers.1.linear_attn.out_proj.weight"),
        // MoE + QSA + PLE Qwen4Exp
        ("blk.2.ffn_gate_inp.weight", "model.layers.2.mlp.gate.weight"),
        ("blk.2.ffn_gate_exps.weight", "model.layers.2.mlp.experts.gate_proj.weight"),
        ("blk.2.ffn_up_exps.weight", "model.layers.2.mlp.experts.up_proj.weight"),
        ("blk.2.ffn_down_exps.weight", "model.layers.2.mlp.experts.down_proj.weight"),
        ("blk.2.ffn_gate_up_exps.weight", "model.layers.2.mlp.experts.gate_up_proj.weight"),
        ("blk.2.ffn_gate_shexp.weight", "model.layers.2.mlp.shared_expert.gate_proj.weight"),
        ("blk.2.ffn_up_shexp.weight", "model.layers.2.mlp.shared_expert.up_proj.weight"),
        ("blk.2.ffn_down_shexp.weight", "model.layers.2.mlp.shared_expert.down_proj.weight"),
        ("blk.2.ffn_gate_inp_shexp.weight", "model.layers.2.mlp.shared_expert_gate.weight"),
        ("blk.2.attn_indexer_q.weight", "model.layers.2.self_attn.indexer_q_proj.weight"),
        ("blk.2.attn_indexer_k.weight", "model.layers.2.self_attn.indexer_k_proj.weight"),
        ("blk.2.ple_conv.weight", "model.layers.2.ple.conv.weight"),
        ("blk.2.ple_gate.weight", "model.layers.2.ple.gate_proj.weight"),
        ("blk.2.ple_out.weight", "model.layers.2.ple.out_proj.weight"),
    ];
    for (gguf, expected) in expected_mappings {
        assert_eq!(map_gguf_tensor_name(gguf), expected, "GGUF map mismatch for {gguf}");
    }
    // Gemma4 4-norm mode
    assert_eq!(
        map_gguf_tensor_name_with_options("blk.3.ffn_norm.weight", true),
        "model.layers.3.pre_feedforward_layernorm.weight"
    );
    assert_eq!(
        map_gguf_tensor_name_with_options("blk.3.post_attention_norm.weight", true),
        "model.layers.3.post_attention_layernorm.weight"
    );
    assert_eq!(
        map_gguf_tensor_name_with_options("blk.3.post_ffw_norm.weight", true),
        "model.layers.3.post_feedforward_layernorm.weight"
    );
}

#[test]
fn rms_norm_match_weight_dtype_f32_weights_bf16_activations_and_zero_center() {
    use crate::model::rms_norm_match_weight_dtype;
    use strassen::nn::{RMSNorm, copy_into, to_dtype};
    use strassen::weights::WeightLoader;

    let engine = Engine::cpu(SmArch::Sm120);
    let ctx = StepCtx::with_engine(Arc::clone(&engine), 1024 * 1024).unwrap();
    let d = 16usize;

    // 1. Real-GGUF layout: F32 1D norm weight + BF16 activations (both standard and zero-centered).
    let w_vals: Vec<f32> = (0..d).map(|i| 0.75 + 0.05 * (i as f32)).collect();
    let mut w_f32 = ctx.alloc_persistent([d], DType::F32).unwrap();
    copy_into(&ctx, &ctx.from_host_f32(&w_vals, [d]).unwrap(), &mut w_f32).unwrap();

    let mut map = BTreeMap::new();
    map.insert("norm.weight".to_owned(), w_f32);
    let loader = WeightLoader::from_persistent_tensors(map);
    let w_wt = loader.tensor("norm.weight", [d]).unwrap();
    assert_eq!(w_wt.dtype, DType::F32);

    let x_vals: Vec<f32> = (0..2 * 3 * d)
        .map(|i| ((i as f32) * 0.13 - 1.7).sin() * 2.5)
        .collect();
    let x_f32 = ctx.from_host_f32(&x_vals, [2, 3, d]).unwrap();
    let x_bf16 = to_dtype(&ctx, &x_f32, DType::Bf16).unwrap();

    for zero_center in [false, true] {
        let norm = RMSNorm {
            weight: Some(w_wt.clone()),
            dim: d,
            eps: 1e-6,
            zero_center,
        };
        let out_bf16 = rms_norm_match_weight_dtype(&ctx, &norm, &x_bf16).unwrap();
        assert_eq!(
            out_bf16.dtype(),
            DType::Bf16,
            "rms_norm_match_weight_dtype must preserve caller activation dtype"
        );
        assert_eq!(out_bf16.shape(), &[2, 3, d]);

        // Exact FP32 reference on the same BF16-quantized input values.
        let x_bf16_as_f32 = to_dtype(&ctx, &x_bf16, DType::F32).unwrap();
        let ref_f32 = norm.forward(&ctx, &x_bf16_as_f32).unwrap();
        let ref_bf16_vals = ctx
            .to_host_f32(&to_dtype(&ctx, &ref_f32, DType::Bf16).unwrap())
            .unwrap();
        let actual_vals = ctx.to_host_f32(&out_bf16).unwrap();
        for (idx, (&a, &r)) in actual_vals.iter().zip(ref_bf16_vals.iter()).enumerate() {
            assert!(
                (a - r).abs() <= 1e-5,
                "zero_center={zero_center} idx={idx}: got {a}, expected {r}"
            );
        }
    }

    // 2. Inverse mismatch: BF16 norm weight + F32 activations (e.g. decode / incremental FP32 path).
    let w_bf16_src = to_dtype(&ctx, &ctx.from_host_f32(&w_vals, [d]).unwrap(), DType::Bf16).unwrap();
    let mut w_bf16 = ctx.alloc_persistent([d], DType::Bf16).unwrap();
    copy_into(&ctx, &w_bf16_src, &mut w_bf16).unwrap();
    let mut map_bf = BTreeMap::new();
    map_bf.insert("norm.weight".to_owned(), w_bf16);
    let loader_bf = WeightLoader::from_persistent_tensors(map_bf);
    let norm_bf = RMSNorm {
        weight: Some(loader_bf.tensor("norm.weight", [d]).unwrap()),
        dim: d,
        eps: 1e-6,
        zero_center: false,
    };
    let out_f32 = rms_norm_match_weight_dtype(&ctx, &norm_bf, &x_f32).unwrap();
    assert_eq!(out_f32.dtype(), DType::F32);
    let out_vals = ctx.to_host_f32(&out_f32).unwrap();
    assert!(out_vals.iter().all(|v| v.is_finite()));
}

#[test]
fn linear_forward_match_weight_dtype_mixed_precision_and_bias() {
    use crate::model::linear_forward_match_weight_dtype;
    use strassen::nn::{copy_into, to_dtype};
    use strassen::weights::WeightLoader;

    let engine = Engine::cpu(SmArch::Sm120);
    let ctx = StepCtx::with_engine(Arc::clone(&engine), 1024 * 1024).unwrap();
    let (m, k, n) = (3usize, 16usize, 8usize);

    let w_vals: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.17).cos() * 0.25).collect();
    let b_vals: Vec<f32> = (0..n).map(|i| (i as f32) * 0.1 - 0.3).collect();
    let x_vals: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.23).sin() * 1.5).collect();

    // Case A: F16 weight + F32 bias + BF16 activations (real GGUF QKV / SSM projection pattern).
    let w_f16_tmp = to_dtype(&ctx, &ctx.from_host_f32(&w_vals, [n, k]).unwrap(), DType::Fp16).unwrap();
    let mut w_f16 = ctx.alloc_persistent([n, k], DType::Fp16).unwrap();
    copy_into(&ctx, &w_f16_tmp, &mut w_f16).unwrap();
    let mut b_f32 = ctx.alloc_persistent([n], DType::F32).unwrap();
    copy_into(&ctx, &ctx.from_host_f32(&b_vals, [n]).unwrap(), &mut b_f32).unwrap();

    let mut map = BTreeMap::new();
    map.insert("proj.weight".to_owned(), w_f16);
    map.insert("proj.bias".to_owned(), b_f32);
    let loader = WeightLoader::from_persistent_tensors(map);
    let lin = loader.linear_bias_no_quant("proj", k, n).unwrap();
    assert_eq!(lin.weight.dtype, DType::Fp16);
    assert_eq!(lin.bias.as_ref().unwrap().dtype, DType::F32);

    let x_f32 = ctx.from_host_f32(&x_vals, [m, k]).unwrap();
    let x_bf16 = to_dtype(&ctx, &x_f32, DType::Bf16).unwrap();
    let y_bf16 = linear_forward_match_weight_dtype(&ctx, &lin, &x_bf16).unwrap();
    assert_eq!(y_bf16.dtype(), DType::Bf16);
    assert_eq!(y_bf16.shape(), &[m, n]);

    // Compare against explicit f32 matmul + bias.
    let y_got = ctx.to_host_f32(&y_bf16).unwrap();
    for row in 0..m {
        for col in 0..n {
            let mut acc = b_vals[col];
            for j in 0..k {
                acc += x_vals[row * k + j] * w_vals[col * k + j];
            }
            assert!(
                (y_got[row * n + col] - acc).abs() < 5e-2,
                "row={row} col={col}: got {}, expected {acc}",
                y_got[row * n + col]
            );
        }
    }

    // Case B: F32 weight + BF16 input (real GGUF `ssm_alpha`/`ssm_beta` stored in F32).
    let mut w_f32 = ctx.alloc_persistent([n, k], DType::F32).unwrap();
    copy_into(&ctx, &ctx.from_host_f32(&w_vals, [n, k]).unwrap(), &mut w_f32).unwrap();
    let mut map_f32 = BTreeMap::new();
    map_f32.insert("a.weight".to_owned(), w_f32);
    let lin_f32 = WeightLoader::from_persistent_tensors(map_f32)
        .linear_no_quant("a", k, n)
        .unwrap();
    let y_a = linear_forward_match_weight_dtype(&ctx, &lin_f32, &x_bf16).unwrap();
    assert_eq!(y_a.dtype(), DType::Bf16);
    assert_eq!(y_a.shape(), &[m, n]);
    assert!(ctx.to_host_f32(&y_a).unwrap().iter().all(|v| v.is_finite()));
}

#[test]
fn ggml_weight_bank_tied_embeddings_and_f32_norm_prefill_e2e() {
    use crate::prefill_hidden_states_cuda;
    use strassen::nn::{GgmlType, copy_into, to_dtype};
    use strassen::tensor::Tensor;
    use strassen::weights::WeightLoader;

    let engine = Engine::cpu(SmArch::Sm120);
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 8 * 1024 * 1024).unwrap();

    // 1. Quantized tied embeddings: `lm_head.weight` aliases `model.embed_tokens.weight` with ZERO extra VRAM.
    let mut q_bank = GgmlWeightBank::new();
    let row_bytes = GgmlType::Q8_0.row_bytes(32).unwrap();
    let raw_q8 = vec![0u8; 8 * row_bytes];
    q_bank
        .register_ggml_raw(&ctx, "model.embed_tokens.weight", vec![8, 32], GgmlType::Q8_0, &raw_q8)
        .unwrap();
    let bytes_before = q_bank.total_device_bytes();
    assert!(q_bank.tie_lm_head_to_embed_tokens_if_missing());
    assert!(
        !q_bank.tie_lm_head_to_embed_tokens_if_missing(),
        "second tie call must be a no-op once lm_head.weight exists"
    );
    assert_eq!(
        q_bank.total_device_bytes(),
        bytes_before,
        "tied lm_head.weight must share persistent device handle with zero extra VRAM"
    );
    let (lm_t, lm_type, _) = q_bank
        .get_ggml_matrix("lm_head.weight", 8, 32)
        .unwrap()
        .expect("lm_head.weight must resolve in GgmlWeightBank");
    assert_eq!(lm_type, GgmlType::Q8_0);
    assert_eq!(
        lm_t.byte_len(),
        q_bank.get("model.embed_tokens.weight").unwrap().tensor.byte_len()
    );

    // 2. End-to-end Qwen3 model with real-GGUF mixed dtypes:
    //    - ALL 1D norm weights (`attn_norm`, `ffn_norm`, `q_norm`, `k_norm`, `final_norm`) in `F32`
    //    - ALL 2D projection & embedding weights in `Bf16`
    //    - `lm_head.weight` omitted from bank -> tied to `model.embed_tokens.weight` while `has_lm_head = true`
    let mut cfg = QwenLmConfig::tiny_for_arch(QwenArch::Qwen3);
    cfg.has_lm_head = true;
    cfg.zero_centered_rmsnorm = false;

    let synth_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 123);
    let synth_model = QwenLmModel::load(cfg.clone(), &synth_loader).unwrap();
    let mut bank = GgmlWeightBank::new();

    let mut reg = |key: &str, t: &Tensor, dt: DType| {
        let cast = to_dtype(&ctx, t, dt).unwrap();
        let shape = cast.shape().to_vec();
        let mut dev = ctx.alloc_persistent(shape.as_slice(), dt).unwrap();
        copy_into(&ctx, &cast, &mut dev).unwrap();
        bank.register_plain_tensor(key.to_owned(), shape, dev).unwrap();
    };

    reg("model.embed_tokens.weight", synth_model.embed_tokens.as_tensor(), DType::Bf16);
    reg(
        "model.norm.weight",
        synth_model.final_norm.weight.as_ref().unwrap().as_tensor(),
        DType::F32,
    );
    for (i, layer) in synth_model.layers.iter().enumerate() {
        let p = format!("model.layers.{i}");
        reg(
            &format!("{p}.input_layernorm.weight"),
            layer.input_layernorm.weight.as_ref().unwrap().as_tensor(),
            DType::F32,
        );
        reg(
            &format!("{p}.post_attention_layernorm.weight"),
            layer
                .post_attention_layernorm
                .weight
                .as_ref()
                .unwrap()
                .as_tensor(),
            DType::F32,
        );
        if let crate::model::DecoderAttention::Full(ref full) = layer.attention {
            reg(&format!("{p}.self_attn.q_proj.weight"), full.q_proj.weight.as_tensor(), DType::Bf16);
            reg(
                &format!("{p}.self_attn.k_proj.weight"),
                full.k_proj.as_ref().unwrap().weight.as_tensor(),
                DType::Bf16,
            );
            reg(
                &format!("{p}.self_attn.v_proj.weight"),
                full.v_proj.as_ref().unwrap().weight.as_tensor(),
                DType::Bf16,
            );
            reg(&format!("{p}.self_attn.o_proj.weight"), full.o_proj.weight.as_tensor(), DType::Bf16);
            if let Some(ref qn) = full.q_norm {
                reg(
                    &format!("{p}.self_attn.q_norm.weight"),
                    qn.weight.as_ref().unwrap().as_tensor(),
                    DType::F32,
                );
            }
            if let Some(ref kn) = full.k_norm {
                reg(
                    &format!("{p}.self_attn.k_norm.weight"),
                    kn.weight.as_ref().unwrap().as_tensor(),
                    DType::F32,
                );
            }
        }
        if let crate::model::DecoderFfn::Dense(ref dense) = layer.ffn {
            reg(&format!("{p}.mlp.gate_proj.weight"), dense.gate_proj.weight.as_tensor(), DType::Bf16);
            reg(&format!("{p}.mlp.up_proj.weight"), dense.up_proj.weight.as_tensor(), DType::Bf16);
            reg(&format!("{p}.mlp.down_proj.weight"), dense.down_proj.weight.as_tensor(), DType::Bf16);
        }
    }
    // Deliberately omit `lm_head.weight` and rely on tying to `model.embed_tokens.weight`.
    let bytes_before_tie = bank.total_device_bytes();
    assert!(bank.tie_lm_head_to_embed_tokens_if_missing());
    assert_eq!(bank.total_device_bytes(), bytes_before_tie);

    let loader = WeightLoader::from_persistent_tensors(bank.plain_tensors_map());
    let model = QwenLmModel::load(cfg.clone(), &loader).unwrap();
    assert_eq!(model.final_norm.weight.as_ref().unwrap().dtype, DType::F32);
    assert_eq!(model.embed_tokens.dtype, DType::Bf16);
    assert_eq!(model.lm_head.as_ref().unwrap().weight.dtype, DType::Bf16);

    let prompt = [1u32, 4, 7, 11];
    // Test PrefillOnlyCtx (BF16 activations + F32 norm weights including final_norm).
    let mut prefill_spec = PrefillExtractSpec::last_pre_norm();
    prefill_spec.include_final_norm = true;
    let prefill_out = PrefillOnlyCtx::new()
        .encode_hidden_states(&ctx, &model, &prompt, None, &prefill_spec)
        .unwrap();
    let pf_vals = ctx.to_host_f32(&prefill_out.hidden_states).unwrap();
    assert!(pf_vals.iter().all(|v| v.is_finite()));

    // Test prefill_hidden_states_cuda (with per-layer scratch scoping + F32 norms + BF16 weights).
    let hs = prefill_hidden_states_cuda(&ctx, &model, &bank, &prompt, model.layers.len()).unwrap();
    assert_eq!(hs.len(), model.layers.len());
    assert!(ctx.to_host_f32(hs.last().unwrap()).unwrap().iter().all(|v| v.is_finite()));

    // Test QwenDecodeSession prefill + decode step using tied `lm_head.weight`.
    let mut sess = QwenDecodeSession::new(
        &ctx,
        &model,
        "tied-f32-norm-test",
        99,
        DecodeStepMode::SingleStepOverlap,
        KvDType::F16,
        128,
        None,
        false,
    )
    .unwrap();
    let logits0 = sess.prefill_prompt(&ctx, &model, Some(&bank), &prompt).unwrap();
    assert_eq!(logits0.len(), cfg.vocab_size);
    assert!(logits0.iter().all(|v| v.is_finite()));
    let (summary, logits1) = sess
        .step_from_logits(&mut ctx, &model, Some(&bank), &logits0, SamplingParams::default(), None, None)
        .unwrap();
    assert_eq!(summary.committed_tokens.len(), 1);
    assert_eq!(logits1.len(), cfg.vocab_size);
    assert!(logits1.iter().all(|v| v.is_finite()));
}

#[test]
fn m2e_fuse_qkv_projections_layout_zero_tail_and_vram_neutral() {
    use crate::{LayerAttentionKind, LayerFfnKind};
    use strassen::nn::{GGML_MATRIX_ROW_PADDING, GgmlType};

    let engine = Engine::cpu(SmArch::Sm120);
    let ctx = StepCtx::with_engine(Arc::clone(&engine), 4 * 1024 * 1024).unwrap();

    // 1. Qwen3-VL (2 FullAttention layers, no QKV bias -> both layers fuse!).
    let mut cfg = QwenLmConfig::tiny_for_arch(QwenArch::Qwen3Vl);
    cfg.hidden_size = 64;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 32;
    cfg.num_hidden_layers = 2;
    cfg.layer_attention = vec![
        LayerAttentionKind::FullAttention {
            head_dim: 32,
            num_kv_heads: 2,
            sliding_window: None,
            rope_theta: 5_000_000.0,
            rotary_dim: 32,
            proportional_rope: false,
            shared_kv_source_layer: None,
        };
        2
    ];
    cfg.layer_ffn = vec![LayerFfnKind::DenseSwiGlu { intermediate_size: 128 }; 2];

    let d = cfg.hidden_size;
    let q_dim = cfg.num_attention_heads * cfg.head_dim; // 128
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim; // 64
    let row_bytes = GgmlType::Q8_0.row_bytes(d).unwrap();

    let mut bank = GgmlWeightBank::new();
    let mut expected_payloads = Vec::new();
    for layer_idx in 0..2usize {
        let sa = format!("model.layers.{layer_idx}.self_attn");
        let q_raw: Vec<u8> = (0..q_dim * row_bytes)
            .map(|i| ((i + layer_idx * 17 + 1) % 251) as u8)
            .collect();
        let k_raw: Vec<u8> = (0..kv_dim * row_bytes)
            .map(|i| ((i + layer_idx * 29 + 7) % 241) as u8)
            .collect();
        let v_raw: Vec<u8> = (0..kv_dim * row_bytes)
            .map(|i| ((i + layer_idx * 43 + 13) % 239) as u8)
            .collect();
        bank.register_ggml_raw(&ctx, format!("{sa}.q_proj.weight"), vec![q_dim, d], GgmlType::Q8_0, &q_raw)
            .unwrap();
        bank.register_ggml_raw(&ctx, format!("{sa}.k_proj.weight"), vec![kv_dim, d], GgmlType::Q8_0, &k_raw)
            .unwrap();
        bank.register_ggml_raw(&ctx, format!("{sa}.v_proj.weight"), vec![kv_dim, d], GgmlType::Q8_0, &v_raw)
            .unwrap();
        let mut concat = Vec::with_capacity((q_dim + 2 * kv_dim) * row_bytes);
        concat.extend_from_slice(&q_raw);
        concat.extend_from_slice(&k_raw);
        concat.extend_from_slice(&v_raw);
        expected_payloads.push(concat);
    }

    let bytes_before = bank.total_device_bytes();
    let fused_count = bank.fuse_qkv_projections(&ctx, &cfg).unwrap();
    assert_eq!(fused_count, 2);
    assert_eq!(bank.fused_qkv_layer_count(&cfg), 2);
    assert_eq!(
        bank.total_device_bytes(),
        bytes_before - 2 * 2 * GGML_MATRIX_ROW_PADDING,
        "fusing drops 2 redundant GGML_MATRIX_ROW_PADDING tails per layer (<= 0 steady-state overhead)"
    );
    // Idempotent second call keeps fused count == 2.
    assert_eq!(bank.fuse_qkv_projections(&ctx, &cfg).unwrap(), 2);

    for (layer_idx, expected) in expected_payloads.iter().enumerate() {
        let sa = format!("model.layers.{layer_idx}.self_attn");
        assert!(bank.get(&format!("{sa}.q_proj.weight")).is_none());
        assert!(bank.get(&format!("{sa}.k_proj.weight")).is_none());
        assert!(bank.get(&format!("{sa}.v_proj.weight")).is_none());
        let (fused_t, gtype, pl) = bank
            .get_ggml_matrix(&format!("{sa}.qkv_proj.weight"), q_dim + 2 * kv_dim, d)
            .unwrap()
            .expect("fused qkv_proj must exist");
        assert_eq!(gtype, GgmlType::Q8_0);
        assert_eq!(pl.data_bytes as usize, expected.len());
        assert_eq!(pl.zeroed_tail_bytes as usize, GGML_MATRIX_ROW_PADDING);
        let raw_dev = ctx.to_host_bytes(fused_t).unwrap();
        assert_eq!(raw_dev.len(), expected.len() + GGML_MATRIX_ROW_PADDING);
        assert_eq!(&raw_dev[..expected.len()], expected.as_slice());
        assert!(
            raw_dev[expected.len()..].iter().all(|&b| b == 0),
            "trailing GGML_MATRIX_ROW_PADDING must be zeroed"
        );
    }

    // 2. Models with QKV bias (e.g. Qwen2.5-VL) must skip fusion cleanly.
    let mut bias_cfg = cfg.clone();
    bias_cfg.use_qkv_bias = true;
    let mut bias_bank = GgmlWeightBank::new();
    bias_bank
        .register_ggml_raw(
            &ctx,
            "model.layers.0.self_attn.q_proj.weight",
            vec![q_dim, d],
            GgmlType::Q8_0,
            &vec![1u8; q_dim * row_bytes],
        )
        .unwrap();
    assert_eq!(bias_bank.fuse_qkv_projections(&ctx, &bias_cfg).unwrap(), 0);
}

#[test]
fn m2e_fused_add_rms_norm_q8_1_bit_exact_parity() {
    use strassen::nn::{
        GGML_BLOCK_Q8_1_BYTES, GGML_QK8_1, GgmlType, add_in_place, ggml_add_rms_norm_q8_1_into,
        ggml_rms_norm_q8_1_into, to_dtype,
    };

    let engine = Engine::cpu(SmArch::Sm120);
    let ctx = StepCtx::with_engine(Arc::clone(&engine), 4 * 1024 * 1024).unwrap();

    for (nrows, ncols) in [(1usize, 64usize), (3usize, 96usize)] {
        let h_vals: Vec<f32> = (0..nrows * ncols)
            .map(|i| ((i as f32) * 0.23 - 1.7).sin() * 1.4)
            .collect();
        let r_vals: Vec<f32> = (0..nrows * ncols)
            .map(|i| ((i as f32) * 0.37 + 0.5).cos() * 0.9)
            .collect();
        let w_vals: Vec<f32> = (0..ncols)
            .map(|i| 0.75 + ((i as f32) * 0.13).sin() * 0.3)
            .collect();
        let q8_bytes = nrows * GgmlType::q8_1_row_bytes(ncols);
        let padded_k = GgmlType::padded_k(ncols);
        let tail_blocks = (padded_k - ncols) / GGML_QK8_1;

        for w_dtype in [None, Some(DType::F32), Some(DType::Fp16), Some(DType::Bf16)] {
            let w_t = w_dtype.map(|dt| {
                let wf32 = ctx.from_host_f32(&w_vals, [ncols]).unwrap();
                if dt == DType::F32 {
                    wf32
                } else {
                    to_dtype(&ctx, &wf32, dt).unwrap()
                }
            });
            for add_one in [false, true] {
                for emit_norm in [false, true] {
                    // Reference: separate `add_in_place` + `ggml_rms_norm_q8_1_into`.
                    let mut h_ref = ctx.from_host_f32(&h_vals, [nrows, ncols]).unwrap();
                    let r_t = ctx.from_host_f32(&r_vals, [nrows, ncols]).unwrap();
                    add_in_place(&ctx, &mut h_ref, &r_t).unwrap();
                    let mut q8_ref = ctx.alloc([q8_bytes], DType::U8).unwrap();
                    let mut norm_ref = ctx.alloc([nrows, ncols], DType::F32).unwrap();
                    ggml_rms_norm_q8_1_into(
                        &ctx,
                        &h_ref,
                        w_t.as_ref(),
                        1e-6,
                        add_one,
                        &mut q8_ref,
                        if emit_norm { Some(&mut norm_ref) } else { None },
                    )
                    .unwrap();

                    // Fused: single `ggml_add_rms_norm_q8_1_into`.
                    let mut h_fused = ctx.from_host_f32(&h_vals, [nrows, ncols]).unwrap();
                    let mut q8_fused = ctx.alloc([q8_bytes], DType::U8).unwrap();
                    let mut norm_fused = ctx.alloc([nrows, ncols], DType::F32).unwrap();
                    ggml_add_rms_norm_q8_1_into(
                        &ctx,
                        &mut h_fused,
                        &r_t,
                        w_t.as_ref(),
                        1e-6,
                        add_one,
                        &mut q8_fused,
                        if emit_norm { Some(&mut norm_fused) } else { None },
                    )
                    .unwrap();

                    assert_eq!(
                        ctx.to_host_f32(&h_fused).unwrap(),
                        ctx.to_host_f32(&h_ref).unwrap(),
                        "hidden_inout mismatch (nrows={nrows}, ncols={ncols}, dt={w_dtype:?}, add_one={add_one})"
                    );
                    let fused_q8_bytes = ctx.to_host_bytes(&q8_fused).unwrap();
                    let ref_q8_bytes = ctx.to_host_bytes(&q8_ref).unwrap();
                    assert_eq!(
                        fused_q8_bytes, ref_q8_bytes,
                        "Q8_1 bytes mismatch (nrows={nrows}, ncols={ncols}, dt={w_dtype:?}, add_one={add_one})"
                    );
                    if tail_blocks > 0 {
                        let row_bytes = GgmlType::q8_1_row_bytes(ncols);
                        let valid_bytes = (ncols / GGML_QK8_1) * GGML_BLOCK_Q8_1_BYTES;
                        for row in 0..nrows {
                            let tail = &fused_q8_bytes[row * row_bytes + valid_bytes..(row + 1) * row_bytes];
                            assert!(tail.iter().all(|&b| b == 0), "padding tail must be zeroed");
                        }
                    }
                    if emit_norm {
                        assert_eq!(
                            ctx.to_host_f32(&norm_fused).unwrap(),
                            ctx.to_host_f32(&norm_ref).unwrap()
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn m2e_multi_block_argmax_f32_ties_and_nans() {
    use strassen::nn::argmax_f32_into;

    let engine = Engine::cpu(SmArch::Sm120);
    let ctx = StepCtx::with_engine(Arc::clone(&engine), 4 * 1024 * 1024).unwrap();
    let mut dst = ctx.alloc_persistent([1], DType::I32).unwrap();

    // Vocab size > 256 * 8 = 2048 (multi-block Stage 1 + Stage 2) with non-multiple-of-4 tail!
    let vocab = 10_003usize;
    let mut logits = vec![-5.0_f32; vocab];
    logits[2047] = 9.5; // block 0
    logits[2048] = 9.5; // block 1 exact tie -> block 0 (2047) must win lowest-index tiebreak!
    logits[6144] = f32::NAN;
    logits[9999] = 9.5; // later block exact tie -> 2047 still wins!
    let t = ctx.from_host_f32(&logits, [1, vocab]).unwrap();
    argmax_f32_into(&ctx, &t, &mut dst).unwrap();
    let b = ctx.to_host_bytes(&dst).unwrap();
    assert_eq!(i32::from_le_bytes([b[0], b[1], b[2], b[3]]), 2047);

    // Winner at very last non-multiple-of-4 scalar tail element (`vocab - 1 = 10_002`).
    logits[vocab - 1] = 10.25;
    let t2 = ctx.from_host_f32(&logits, [1, vocab]).unwrap();
    argmax_f32_into(&ctx, &t2, &mut dst).unwrap();
    let b2 = ctx.to_host_bytes(&dst).unwrap();
    assert_eq!(i32::from_le_bytes([b2[0], b2[1], b2[2], b2[3]]), (vocab - 1) as i32);
}

#[test]
fn m2e_coalesced_step_meta_upload_and_profile_smoke() {
    let (engine, model) = load_tiny_model(QwenArch::Qwen3Vl, 777);
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 8 * 1024 * 1024).unwrap();
    let mut sess = QwenDecodeSession::new(
        &ctx,
        &model,
        "m2e-profile-smoke",
        777,
        DecodeStepMode::SingleStepOverlap,
        KvDType::F16,
        128,
        None,
        false,
    )
    .unwrap();
    let bank = GgmlWeightBank::new();
    let _ = sess.prefill_prompt(&ctx, &model, Some(&bank), &[1, 2, 3]).unwrap();

    // Verify coalesced `d_step_meta` populates `d_token_ids`, 4-axis `d_pos`, and `d_seq_len` in 1 upload!
    let mut bufs = DecodeGraphBuffers::allocate(&ctx, &model.config, sess.kv_cache.plan(), 1).unwrap();
    bufs.upload_step_inputs_with_seq_len(&ctx, &[42], &[7], 8).unwrap();
    let tok_b = ctx.to_host_bytes(&bufs.d_token_ids).unwrap();
    let pos_b = ctx.to_host_bytes(&bufs.d_pos).unwrap();
    let seq_b = ctx.to_host_bytes(&bufs.d_seq_len).unwrap();
    assert_eq!(i32::from_le_bytes(tok_b[0..4].try_into().unwrap()), 42);
    for axis in 0..4 {
        assert_eq!(
            i32::from_le_bytes(pos_b[axis * 4..(axis + 1) * 4].try_into().unwrap()),
            7
        );
    }
    assert_eq!(i32::from_le_bytes(seq_b[0..4].try_into().unwrap()), 8);

    // Verify opt-in eager profiling runs cleanly and reports valid positive total_us + layer counts.
    let prof = sess.profile_eager_decode_step(&mut ctx, &model, &bank, 42).unwrap();
    assert_eq!(prof.total_layers, model.layers.len());
    assert!(prof.total_us >= 0.0 && prof.total_us.is_finite());
}

// ============================================================================
// cr-401 M2F + cr-417 + cr-421 Tests: Qwen4-35B-A3B MoE, Host-PLE, MTP, Streamed Experts, D3 Selector
// ============================================================================

#[test]
fn m2f_qwen4exp_and_qwen35moe_gguf_metadata_and_mixed_quant_fusion() {
    use strassen::nn::GgmlType;

    use crate::config::{LayerAttentionKind, LayerFfnKind};
    use crate::cuda_decode::canonicalize_qwen_tensor_key;
    use crate::tokenizer::{GgufTensorMeta, GgufValue};

    // 1. Canonical tensor key normalization for real qwen35moe / qwen4exp / MTP / PLE / HF-VL keys.
    assert_eq!(
        canonicalize_qwen_tensor_key("model.language_model.layers.3.self_attn.q_proj.weight", false),
        "model.layers.3.self_attn.q_proj.weight"
    );
    assert_eq!(
        canonicalize_qwen_tensor_key("blk.2.ssm_ba.weight", false),
        "model.layers.2.linear_attn.in_proj_ba.weight"
    );
    assert_eq!(
        canonicalize_qwen_tensor_key("blk.2.ssm_beta_alpha.weight", false),
        "model.layers.2.linear_attn.in_proj_ba.weight"
    );
    assert_eq!(
        canonicalize_qwen_tensor_key("per_layer_token_embd.weight", false),
        "model.ple_embed.weight"
    );
    assert_eq!(
        canonicalize_qwen_tensor_key("per_layer_token_embd.scale", false),
        "model.ple_embed.scale"
    );
    assert_eq!(
        canonicalize_qwen_tensor_key("mtp.fc.weight", false),
        "mtp.fc.weight"
    );
    assert_eq!(
        canonicalize_qwen_tensor_key("model.mtp.pre_fc_norm_embedding.weight", false),
        "mtp.pre_fc_norm_embedding.weight"
    );
    assert_eq!(
        canonicalize_qwen_tensor_key("nextn.eh_proj.weight", false),
        "mtp.fc.weight"
    );

    // 2. `QwenLmConfig::from_gguf_kv` parses real `qwen4exp` metadata with hybrid GDN + Full/QSA,
    //    256 routed experts + shared expert, PLE, and MTP detection.
    let mut kv = BTreeMap::new();
    kv.insert("general.architecture".into(), GgufValue::Str("qwen4exp".into()));
    kv.insert("qwen4exp.block_count".into(), GgufValue::U32(4));
    kv.insert("qwen4exp.embedding_length".into(), GgufValue::U32(64));
    kv.insert("qwen4exp.attention.head_count".into(), GgufValue::U32(4));
    kv.insert(
        "qwen4exp.attention.head_count_kv".into(),
        GgufValue::I32Array(vec![0, 2, 0, 2]),
    );
    kv.insert("qwen4exp.attention.key_length".into(), GgufValue::U32(16));
    kv.insert("qwen4exp.feed_forward_length".into(), GgufValue::U32(128));
    kv.insert("qwen4exp.expert_count".into(), GgufValue::U32(8));
    kv.insert("qwen4exp.expert_used_count".into(), GgufValue::U32(2));
    kv.insert("qwen4exp.expert_feed_forward_length".into(), GgufValue::U32(32));
    kv.insert("qwen4exp.expert_shared_feed_forward_length".into(), GgufValue::U32(32));
    kv.insert("qwen4exp.ssm.conv_kernel".into(), GgufValue::U32(4));
    kv.insert("qwen4exp.ssm.state_size".into(), GgufValue::U32(16));
    kv.insert("qwen4exp.ssm.group_count".into(), GgufValue::U32(2));
    kv.insert("qwen4exp.ssm.time_step_rank".into(), GgufValue::U32(4));
    kv.insert("qwen4exp.ssm.inner_size".into(), GgufValue::U32(64));
    kv.insert("qwen4exp.ple.ngram_size".into(), GgufValue::U32(3));
    kv.insert("qwen4exp.ple.head_count".into(), GgufValue::U32(4));
    kv.insert("tokenizer.ggml.eos_token_id".into(), GgufValue::U32(255));

    let tensors = vec![
        GgufTensorMeta { name: "token_embd.weight".into(), dims_ggml: vec![64, 256], ggml_type: 12, offset: 0 },
        GgufTensorMeta { name: "output.weight".into(), dims_ggml: vec![64, 256], ggml_type: 14, offset: 0 },
        GgufTensorMeta { name: "per_layer_token_embd.weight".into(), dims_ggml: vec![32, 128], ggml_type: 40, offset: 0 },
        GgufTensorMeta { name: "blk.0.ssm_conv1d.weight".into(), dims_ggml: vec![4, 128], ggml_type: 0, offset: 0 },
        GgufTensorMeta { name: "blk.0.ffn_gate_exps.weight".into(), dims_ggml: vec![64, 32, 8], ggml_type: 12, offset: 0 },
        GgufTensorMeta { name: "blk.1.attn_q.weight".into(), dims_ggml: vec![64, 128], ggml_type: 12, offset: 0 },
        GgufTensorMeta { name: "blk.1.attn_indexer_q.weight".into(), dims_ggml: vec![64, 16], ggml_type: 8, offset: 0 },
        GgufTensorMeta { name: "blk.1.ffn_gate_exps.weight".into(), dims_ggml: vec![64, 32, 8], ggml_type: 12, offset: 0 },
        GgufTensorMeta { name: "blk.2.ssm_conv1d.weight".into(), dims_ggml: vec![4, 128], ggml_type: 0, offset: 0 },
        GgufTensorMeta { name: "blk.2.ffn_gate_exps.weight".into(), dims_ggml: vec![64, 32, 8], ggml_type: 12, offset: 0 },
        GgufTensorMeta { name: "blk.3.attn_q.weight".into(), dims_ggml: vec![64, 128], ggml_type: 12, offset: 0 },
        GgufTensorMeta { name: "blk.3.ffn_gate_exps.weight".into(), dims_ggml: vec![64, 32, 8], ggml_type: 12, offset: 0 },
        GgufTensorMeta { name: "blk.0.ple_conv.weight".into(), dims_ggml: vec![4, 32], ggml_type: 0, offset: 0 },
        GgufTensorMeta { name: "mtp.fc.weight".into(), dims_ggml: vec![128, 64], ggml_type: 8, offset: 0 },
    ];
    let cfg = QwenLmConfig::from_gguf_kv(&kv, &tensors).expect("parse qwen4exp GGUF KV");
    assert_eq!(cfg.arch, QwenArch::Qwen4Exp);
    assert!(cfg.output_gated_attention);
    assert!(cfg.ple.is_some());
    assert!(cfg.mtp.is_some(), "must detect mtp.* tensors into cfg.mtp");
    assert!(matches!(cfg.layer_attention[0], LayerAttentionKind::GatedDeltaNet { .. }));
    assert!(matches!(cfg.layer_attention[1], LayerAttentionKind::QsaSparseAttention { .. }));
    assert!(matches!(cfg.layer_attention[3], LayerAttentionKind::FullAttention { .. }));
    assert!(matches!(
        cfg.layer_ffn[0],
        LayerFfnKind::MoeSwiGlu {
            num_experts: 8,
            top_k: 2,
            expert_intermediate_size: 32,
            shared_expert_intermediate_size: Some(32),
        }
    ));

    // 3. Verify mixed-precision Q4_K_M fusion (`q`/`k` = Q4_K, `v` = Q6_K -> `qk_proj.weight` +
    //    GDN `in_proj_qkv` + `in_proj_z` = Q4_K -> `in_proj_qkvz.weight`, `a`+`b` F32 -> `in_proj_ab.weight`).
    let engine = Engine::cpu(SmArch::Sm120);
    let ctx = StepCtx::with_engine(Arc::clone(&engine), 8 * 1024 * 1024).unwrap();
    let mut cfg_fuse = cfg.clone();
    cfg_fuse.hidden_size = 256;
    cfg_fuse.num_hidden_layers = 2;
    cfg_fuse.layer_attention = vec![
        LayerAttentionKind::GatedDeltaNet {
            num_k_heads: 2,
            num_v_heads: 4,
            key_head_dim: 16,
            value_head_dim: 16,
            conv_kernel_size: 4,
        },
        LayerAttentionKind::FullAttention {
            head_dim: 64,
            num_kv_heads: 2,
            sliding_window: None,
            rope_theta: 1_000_000.0,
            rotary_dim: 64,
            proportional_rope: false,
            shared_kv_source_layer: None,
        },
    ];
    cfg_fuse.layer_ffn = vec![
        LayerFfnKind::DenseSwiGlu { intermediate_size: 512 },
        LayerFfnKind::DenseSwiGlu { intermediate_size: 512 },
    ];
    let mut bank = GgmlWeightBank::new();
    let q4k_row = GgmlType::Q4K.row_bytes(256).unwrap();
    let q6k_row = GgmlType::Q6K.row_bytes(256).unwrap();
    // Layer 0 (GDN): qkv + z in Q4_K, a + b in F32
    bank.register_ggml_raw(&ctx, "model.layers.0.linear_attn.in_proj_qkv.weight", vec![128, 256], GgmlType::Q4K, &vec![0u8; 128 * q4k_row]).unwrap();
    bank.register_ggml_raw(&ctx, "model.layers.0.linear_attn.in_proj_z.weight", vec![64, 256], GgmlType::Q4K, &vec![0u8; 64 * q4k_row]).unwrap();
    let a_dev = ctx.from_host_f32(&vec![0.1_f32; 4 * 256], [4, 256]).unwrap();
    let b_dev = ctx.from_host_f32(&vec![0.2_f32; 4 * 256], [4, 256]).unwrap();
    let mut a_p = ctx.alloc_persistent([4, 256], DType::F32).unwrap();
    let mut b_p = ctx.alloc_persistent([4, 256], DType::F32).unwrap();
    strassen::nn::copy_into(&ctx, &a_dev, &mut a_p).unwrap();
    strassen::nn::copy_into(&ctx, &b_dev, &mut b_p).unwrap();
    bank.register_plain_tensor("model.layers.0.linear_attn.in_proj_a.weight", vec![4, 256], a_p).unwrap();
    bank.register_plain_tensor("model.layers.0.linear_attn.in_proj_b.weight", vec![4, 256], b_p).unwrap();
    // Layer 1 (FullAttn): q + k in Q4_K, v in Q6_K -> must fuse q+k into `qk_proj.weight`!
    bank.register_ggml_raw(&ctx, "model.layers.1.self_attn.q_proj.weight", vec![512, 256], GgmlType::Q4K, &vec![0u8; 512 * q4k_row]).unwrap();
    bank.register_ggml_raw(&ctx, "model.layers.1.self_attn.k_proj.weight", vec![128, 256], GgmlType::Q4K, &vec![0u8; 128 * q4k_row]).unwrap();
    bank.register_ggml_raw(&ctx, "model.layers.1.self_attn.v_proj.weight", vec![128, 256], GgmlType::Q6K, &vec![0u8; 128 * q6k_row]).unwrap();

    let fused_count = bank.fuse_qkv_projections(&ctx, &cfg_fuse).unwrap();
    assert_eq!(fused_count, 2);
    assert!(bank.get("model.layers.0.linear_attn.in_proj_qkvz.weight").is_some());
    assert!(bank.get("model.layers.0.linear_attn.in_proj_ab.weight").is_some());
    assert!(bank.get("model.layers.1.self_attn.qk_proj.weight").is_some());
    assert!(bank.get("model.layers.1.self_attn.v_proj.weight").is_some());
    assert!(bank.get("model.layers.1.self_attn.q_proj.weight").is_none());
}

#[test]
fn cr421_host_ple_matches_resident_ple_bit_for_bit_and_tracks_transfers() {
    use crate::moe_stream::{HostPleDType, HostPleTable, MemoryRegime};

    let (engine, model) = load_tiny_model(QwenArch::Qwen4Exp, 2026);
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 8 * 1024 * 1024).unwrap();
    let ple_cfg = model.config.ple.as_ref().expect("Qwen4Exp has PLE");
    let ple_vals = ctx.to_host_f32(model.ple_table.as_ref().unwrap().as_tensor()).unwrap();
    let host_ple = HostPleTable::from_f32_slice(ple_cfg.table_rows, ple_cfg.embd_dim, &ple_vals).unwrap();
    let mut bank_host_ple = GgmlWeightBank::new();
    bank_host_ple.set_host_ple(host_ple);
    assert_eq!(bank_host_ple.memory_regime(), MemoryRegime::HostPle);

    let prompt = [3u32, 7, 11, 15, 19];
    let mut res_sess = QwenDecodeSession::new(
        &ctx,
        &model,
        "ple-resident",
        1,
        DecodeStepMode::SingleStepOverlap,
        KvDType::F16,
        64,
        None,
        false,
    )
    .unwrap();
    let mut host_sess = QwenDecodeSession::new(
        &ctx,
        &model,
        "ple-host",
        2,
        DecodeStepMode::SingleStepOverlap,
        KvDType::F16,
        64,
        None,
        false,
    )
    .unwrap();

    let mut l_res = res_sess.prefill_prompt(&ctx, &model, None, &prompt).unwrap();
    let mut l_host = host_sess
        .prefill_prompt(&ctx, &model, Some(&bank_host_ple), &prompt)
        .unwrap();
    assert_eq!(l_res, l_host, "HostPle prefill must match Resident PLE bit-for-bit");

    for _ in 0..4 {
        let (s_res, nl_res) = res_sess
            .step_from_logits(&mut ctx, &model, None, &l_res, SamplingParams::greedy(), None, None)
            .unwrap();
        let (s_host, nl_host) = host_sess
            .step_from_logits(
                &mut ctx,
                &model,
                Some(&bank_host_ple),
                &l_host,
                SamplingParams::greedy(),
                None,
                None,
            )
            .unwrap();
        assert_eq!(s_res.committed_tokens, s_host.committed_tokens);
        assert_eq!(nl_res, nl_host, "HostPle decode must match Resident PLE bit-for-bit");
        l_res = nl_res;
        l_host = nl_host;
    }

    let st = bank_host_ple.host_ple().unwrap().stats();
    assert!(st.gathers >= 5);
    assert!(st.rows_transferred > 0);
    assert_eq!(
        st.bytes_transferred,
        st.rows_transferred * (ple_cfg.embd_dim as u64) * 4
    );

    // Verify FP8 E4M3 + scale and BF16 row decoders directly.
    let fp8_bytes = vec![0x38u8, 0x3C, 0xB8, 0x00]; // 1.0, 1.5, -1.0, 0.0 in FP8 E4M3FN
    let fp8_tbl = HostPleTable::new(1, 4, HostPleDType::Fp8E4m3, 2.0, fp8_bytes).unwrap();
    let mut decoded = [0.0_f32; 4];
    fp8_tbl.decode_row_into_f32(0, &mut decoded).unwrap();
    assert_eq!(decoded, [2.0, 3.0, -2.0, 0.0]);

    let bf16_vals = [1.5_f32, -0.5, 4.0, 0.25];
    let mut bf16_bytes = Vec::new();
    for v in bf16_vals {
        let hi = (v.to_bits() >> 16) as u16;
        bf16_bytes.extend_from_slice(&hi.to_le_bytes());
    }
    let bf16_tbl = HostPleTable::new(1, 4, HostPleDType::Bf16, 1.0, bf16_bytes).unwrap();
    bf16_tbl.decode_row_into_f32(0, &mut decoded).unwrap();
    assert_eq!(decoded, bf16_vals);
}

#[test]
fn cr417_streamed_experts_lru_accounting_vram_cap_and_resident_bit_equivalence() {
    use crate::moe_stream::{
        HostExpertStore, MemoryRegime, StreamedExpertPlan, StreamedExpertRuntime,
    };

    let (engine, model) = load_tiny_model(QwenArch::Qwen4Exp, 417);
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 8 * 1024 * 1024).unwrap();
    let store = HostExpertStore::from_model_f32(&ctx, &model).unwrap();
    let slot_bytes = store.max_device_slot_bytes();
    assert!(slot_bytes > 0);

    // Tight budget holding strictly `top_k = 2` expert slots across all MoE layers!
    let top_k = 2usize;
    let tight_budget = slot_bytes * top_k;
    let plan = StreamedExpertPlan::compute(
        &model.config,
        0,
        0,
        store.total_host_bytes(),
        slot_bytes,
        0,
        Some(tight_budget),
    )
    .unwrap();
    assert_eq!(plan.regime, MemoryRegime::StreamedExperts);
    assert!(!plan.mtp_allowed, "StreamedExperts MUST auto-disable MTP per cr-421");
    assert!(plan.expected_graph_segments > 1);
    assert_eq!(plan.max_cached_expert_slots, top_k);
    assert!(plan.expert_slot_budget_bytes <= tight_budget);

    // Reject budget strictly below `top_k` active slots (must fail loudly, never silently OOM).
    assert!(
        StreamedExpertPlan::compute(
            &model.config,
            0,
            0,
            store.total_host_bytes(),
            slot_bytes,
            0,
            Some(slot_bytes - 1),
        )
        .is_err()
    );

    // Verify deterministic LRU hit/miss/eviction accounting & intra-layer pinning when slots == top_k.
    let mut lru_rt = StreamedExpertRuntime::new(&ctx, plan.clone(), store.clone()).unwrap();
    let m1 = lru_rt.materialize_layer_experts(&ctx, 0, &[0, 1]).unwrap();
    assert_eq!(m1.len(), 2);
    assert_eq!(lru_rt.stats().misses, 2);
    assert_eq!(lru_rt.stats().hits, 0);
    assert_eq!(lru_rt.stats().evictions, 0);
    assert_eq!(lru_rt.stats().bytes_transferred, (2 * slot_bytes) as u64);

    // Repeat same experts -> 2 hits, 0 misses, 0 extra bytes transferred!
    let _ = lru_rt.materialize_layer_experts(&ctx, 0, &[0, 1]).unwrap();
    assert_eq!(lru_rt.stats().hits, 2);
    assert_eq!(lru_rt.stats().misses, 2);

    // Request `[1, 2]` -> expert 1 hits & stays pinned while expert 0 is evicted for expert 2!
    let m3 = lru_rt.materialize_layer_experts(&ctx, 0, &[1, 2]).unwrap();
    assert_eq!(m3.len(), 2);
    assert_eq!(lru_rt.stats().hits, 3);
    assert_eq!(lru_rt.stats().misses, 3);
    assert_eq!(lru_rt.stats().evictions, 1);
    assert!(lru_rt.stats().peak_slot_pool_bytes <= plan.expert_slot_budget_bytes);

    // End-to-end bit-exact equivalence between `MemoryRegime::Resident` and `MemoryRegime::StreamedExperts`!
    let mut rt = StreamedExpertRuntime::new(&ctx, plan, store).unwrap();
    let prompt = [2u32, 5, 9, 13];
    let mut res_sess = QwenDecodeSession::new(
        &ctx,
        &model,
        "res-moe",
        10,
        DecodeStepMode::SingleStepOverlap,
        KvDType::F16,
        64,
        None,
        false,
    )
    .unwrap();
    let mut str_sess = QwenDecodeSession::new(
        &ctx,
        &model,
        "str-moe",
        11,
        DecodeStepMode::SingleStepOverlap,
        KvDType::F16,
        64,
        None,
        false,
    )
    .unwrap();

    let mut r_logits = res_sess.prefill_prompt(&ctx, &model, None, &prompt).unwrap();
    let mut s_logits = str_sess
        .prefill_prompt_with_regime(&ctx, &model, None, &prompt, None, Some(&mut rt))
        .unwrap();
    assert_eq!(r_logits, s_logits, "StreamedExperts prefill must be bit-exact with Resident");

    rt.reset_stats(false);
    for _ in 0..4 {
        let tok = sample_canonical(
            &r_logits,
            None,
            &res_sess.session.decode.penalty_histogram,
            &[],
            SamplingParams::greedy(),
            res_sess.session.decode.pos_c,
        );
        let (r_sum, r_next) = res_sess
            .step_from_logits(&mut ctx, &model, None, &r_logits, SamplingParams::greedy(), None, None)
            .unwrap();
        let (s_sum, s_next) = str_sess
            .step_streamed_token(&mut ctx, &model, None, &mut rt, tok, None)
            .unwrap();
        assert_eq!(r_sum.committed_tokens, vec![s_sum.committed_token]);
        assert_eq!(r_next, s_next, "StreamedExperts decode must be bit-exact with Resident");
        assert!(
            s_sum.graph_segments > 1,
            "StreamedExperts MUST report graph_segments > 1 honestly (got {})",
            s_sum.graph_segments
        );
        r_logits = r_next;
        s_logits = s_next;
    }
    let _ = s_logits;
    let final_st = rt.stats();
    assert!(final_st.graph_segments > 1);
    assert!(final_st.peak_slot_pool_bytes <= final_st.slot_budget_bytes);
    assert!(final_st.hits + final_st.misses > 0);
}

#[test]
fn cr417_cr421_mtp_speculative_decoder_weights_disable_rules_and_bit_exact_parity() {
    use strassen::tensor::Tensor;

    use crate::moe_stream::MemoryRegime;
    use crate::mtp::{MtpDisableReason, MtpSpeculativeDecoder, MtpWeights};

    let (engine, model_dense) = load_tiny_model(QwenArch::Qwen3, 901);
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 8 * 1024 * 1024).unwrap();

    // 1. Gracefully disabled when checkpoint has no `mtp.*` weights.
    let empty_bank = GgmlWeightBank::new();
    let dec_none = MtpSpeculativeDecoder::new(
        &model_dense,
        Some(&empty_bank),
        2,
        MemoryRegime::Resident,
    )
    .unwrap();
    assert!(!dec_none.is_enabled());
    assert_eq!(
        dec_none.disabled_reason(),
        Some(MtpDisableReason::NoMtpWeightsInCheckpoint)
    );

    // 2. Loads real `mtp.*` weights (`mtp.fc`, `enorm`, `hnorm`, `norm`) from `GgmlWeightBank`!
    let d = model_dense.config.hidden_size;
    let mut bank_with_mtp = GgmlWeightBank::new();
    let make_persist = |vals: Vec<f32>, shape: &[usize]| -> Tensor {
        let mut dev = ctx.alloc_persistent(shape, DType::F32).unwrap();
        let host = ctx.from_host_f32(&vals, shape).unwrap();
        strassen::nn::copy_into(&ctx, &host, &mut dev).unwrap();
        dev
    };
    let fc_vals: Vec<f32> = (0..d * 2 * d)
        .map(|i| (((i * 17 + 3) as f32) * 0.03).sin() * 0.2)
        .collect();
    bank_with_mtp
        .register_plain_tensor("mtp.fc.weight", vec![d, 2 * d], make_persist(fc_vals, &[d, 2 * d]))
        .unwrap();
    bank_with_mtp
        .register_plain_tensor(
            "mtp.pre_fc_norm_embedding.weight",
            vec![d],
            make_persist(vec![1.0; d], &[d]),
        )
        .unwrap();
    bank_with_mtp
        .register_plain_tensor(
            "mtp.pre_fc_norm_hidden.weight",
            vec![d],
            make_persist(vec![1.0; d], &[d]),
        )
        .unwrap();
    bank_with_mtp
        .register_plain_tensor("mtp.norm.weight", vec![d], make_persist(vec![1.0; d], &[d]))
        .unwrap();

    let loaded_w = MtpWeights::try_load_from_bank(&model_dense, &bank_with_mtp)
        .unwrap()
        .expect("must detect & load mtp.* weights");
    assert_eq!(loaded_w.loaded_keys.len(), 4);

    // 3. Automatically disabled under `MemoryRegime::StreamedExperts` EVEN when real `mtp.*` weights exist!
    let dec_streamed = MtpSpeculativeDecoder::new(
        &model_dense,
        Some(&bank_with_mtp),
        2,
        MemoryRegime::StreamedExperts,
    )
    .unwrap();
    assert!(!dec_streamed.is_enabled());
    assert_eq!(
        dec_streamed.disabled_reason(),
        Some(MtpDisableReason::DisabledForStreamedExperts)
    );

    // 4. Bit-exact greedy parity (`k = 1, 2, 3`) using real loaded `mtp.*` weights on dense Qwen3!
    for k in 1..=3 {
        let mut dec = MtpSpeculativeDecoder::new(
            &model_dense,
            Some(&bank_with_mtp),
            k,
            MemoryRegime::Resident,
        )
        .unwrap();
        assert!(dec.is_enabled());
        let cmp = dec
            .verify_greedy_parity_against_baseline(
                &mut ctx,
                &model_dense,
                None,
                &[1, 2, 3, 4],
                10,
                None,
                None,
                KvDType::F16,
                64,
                false,
            )
            .unwrap();
        assert!(
            cmp.mtp_greedy_matches_baseline,
            "k={k} MTP tokens {:?} != baseline {:?}",
            cmp.mtp_tokens, cmp.baseline_tokens
        );
        assert!(cmp.stats.total_drafts_proposed > 0);
    }

    // 5. Bit-exact greedy parity on full hybrid Qwen4Exp (GDN + QSA + MoE + PLE + JSON Schema)!
    let (engine_q4, model_q4) = load_tiny_model(QwenArch::Qwen4Exp, 902);
    let mut ctx_q4 = StepCtx::with_engine(Arc::clone(&engine_q4), 8 * 1024 * 1024).unwrap();
    let eos_id = (model_q4.config.vocab_size - 1) as u32;
    let grammar = GrammarState::json_probe(None, model_q4.config.vocab_size, eos_id).unwrap();
    let mut dec_q4 =
        MtpSpeculativeDecoder::with_synthetic_carry_fallback(2, MemoryRegime::HostPle).unwrap();
    let cmp_q4 = dec_q4
        .verify_greedy_parity_against_baseline(
            &mut ctx_q4,
            &model_q4,
            None,
            &[2, 5, 8],
            12,
            Some(eos_id),
            Some(grammar),
            KvDType::F16,
            64,
            false,
        )
        .unwrap();
    assert!(
        cmp_q4.mtp_greedy_matches_baseline,
        "Qwen4Exp+Grammar MTP tokens {:?} != baseline {:?}",
        cmp_q4.mtp_tokens, cmp_q4.baseline_tokens
    );
    assert_eq!(cmp_q4.mtp_tokens.len(), 10);
    assert_eq!(cmp_q4.mtp_tokens[0], probe_token::LBRACE);
    assert_eq!(cmp_q4.mtp_tokens[9], eos_id);
}

#[test]
fn d3_defaults_require_proof() {
    let selector = crate::NativeLlmSelector::default();
    assert!(selector.cells().is_empty());
    for os in [crate::TargetPlatform::LinuxCuda, crate::TargetPlatform::WindowsCuda] {
        for arch in ["Sm89", "Sm90", "Sm120"] {
            let key = crate::QualificationKey { os, gpu_arch: arch.into(), ..d3_key() };
            let d = selector.select(&key);
            assert_eq!(d.backend, crate::LlmBackendChoice::CozyLlamaFallback);
            assert!(!d.meets_d3_gate);
        }
    }
}

fn d3_key() -> crate::QualificationKey {
    crate::QualificationKey {
        model_revision: "Qwen3-8B@rev1".into(),
        weight_encoding: "q8_0".into(),
        draft_identity: None,
        gpu_arch: "Sm120".into(),
        os: crate::TargetPlatform::LinuxCuda,
        memory_regime: crate::MemoryRegime::Resident,
        execution_impl: crate::selector::ExecutionImpl { mode: crate::DecodeStepMode::HostSyncMtp { draft_len: 1 }, kv_dtype: crate::KvDType::F16, checkpoint_has_mtp: true },
    }
}

#[test]
fn d3_native_llm_selector_policy_and_proof_promotion_gates() {
    use crate::selector::*;
    let mut selector = NativeLlmSelector::default();
    let key = d3_key();
    let stock = |prompt_tokens| StockContext {
        prompt_tokens, generated_tokens: 129,
        prompt_ids_sha256: "a".repeat(64), generated_ids_sha256: "b".repeat(64),
        decode_tok_s: 175.0, streamed_ttft: true, ttft_ms: 85.0, peak_vram_mib: 5120.0,
    };
    let context = |prompt_tokens| ContextProof {
        generated_tokens: 129, prompt_ids_sha256: "a".repeat(64), generated_ids_sha256: "b".repeat(64),
        prompt_tokens, decode_tok_s: 175.0, prefill_tok_s: 320.0, streamed_ttft: true, ttft_ms: 85.0,
        peak_vram_mib: 5120.0, graph_segments: 1, graph_has_eager_segments: false,
        graph_max_abs_diff: 0.0, graph_mean_abs_diff: 0.0,
        graph_replays_by_width: [(2, 2)].into(), timed_replays_by_width: [(2, 1)].into(),
    };
    let proof = D3QualificationProof {
        baseline: StockBaseline {
            key: key.clone(),
            llama_commit: "6790357d4f99d81e3ead72b4e7f64e33467d6066".into(),
            mtp_enabled: true, ctx_1k: stock(1024), ctx_16k: stock(16384),
        },
        ctx_1k: context(1024), ctx_16k: context(16384), verify_width: 2,
        mtp_greedy_parity_verified: true, boundary_parity_verified: true,
        json_grammar_verified: true, vram_cap_verified: true,
        measured_commit_sha: "a".repeat(40),
    };
    let mut bad = proof.clone();
    bad.ctx_16k.decode_tok_s = 159.0;
    assert!(selector.record_qualification_proof(&key, bad).is_err());
    let mut bad = proof.clone();
    bad.ctx_1k.graph_replays_by_width.insert(1, 0);
    assert!(!bad.meets_d3_cutover_gate());
    let mut bad = proof.clone();
    bad.mtp_greedy_parity_verified = false;
    assert!(!bad.meets_d3_cutover_gate());
    let mut bad = proof.clone();
    bad.ctx_1k.graph_mean_abs_diff = f64::NAN;
    assert!(!bad.meets_d3_cutover_gate());
    let mut bad = proof.clone();
    bad.measured_commit_sha = "qualify:Qwen3-8B".into();
    assert!(!bad.meets_d3_cutover_gate());
    let mut rates_only = serde_json::to_value(&proof.baseline).unwrap();
    rates_only["ctx_1k"].as_object_mut().unwrap().remove("ttft_ms");
    assert!(serde_json::from_value::<StockBaseline>(rates_only).is_err());
    let cases: &[fn(&mut D3QualificationProof)] = &[
        |p| p.baseline.ctx_1k.ttft_ms -= 1.0,
        |p| p.baseline.ctx_1k.streamed_ttft = false,
        |p| p.ctx_16k.streamed_ttft = false,
        |p| p.baseline.ctx_16k.peak_vram_mib -= 1.0,
        |p| p.baseline.ctx_16k.ttft_ms = f64::INFINITY,
        |p| p.baseline.ctx_1k.generated_tokens -= 1,
        |p| p.baseline.ctx_16k.prompt_ids_sha256 = "c".repeat(64),
        |p| p.baseline.ctx_1k.generated_ids_sha256 = "f".repeat(64),
        |p| p.baseline.mtp_enabled = false,
        |p| p.baseline.key.execution_impl.mode = crate::DecodeStepMode::SingleStepOverlap,
    ];
    for change in cases {
        let mut rejected = proof.clone();
        change(&mut rejected);
        assert!(!rejected.meets_d3_cutover_gate());
    }
    assert_eq!(selector.record_qualification_proof(&key, proof.clone()).unwrap(), LlmBackendChoice::NativeStrassen);
    assert!(selector.select(&key).meets_d3_gate);
    let mut dense = proof.clone();
    dense.baseline.mtp_enabled = false;
    dense.baseline.key.execution_impl.mode = crate::DecodeStepMode::SingleStepOverlap;
    dense.verify_width = 1;
    dense.mtp_greedy_parity_verified = false;
    for ctx in [&mut dense.ctx_1k, &mut dense.ctx_16k] {
        ctx.graph_replays_by_width = [(1, 2)].into();
        ctx.timed_replays_by_width = [(1, 1)].into();
    }
    assert!(!dense.meets_d3_cutover_gate(), "turning off an available head must not qualify");
    dense.baseline.key.execution_impl.checkpoint_has_mtp = false;
    assert!(dense.meets_d3_cutover_gate(), "no-head dense model must be eligible");
    let dense_key = dense.baseline.key.clone();
    selector.record_qualification_proof(&dense_key, dense.clone()).unwrap();
    assert!(selector.select(&dense_key).meets_d3_gate);
    dense.baseline.mtp_enabled = true;
    assert!(!dense.meets_d3_cutover_gate());
    for different in [
        QualificationKey { model_revision: "Qwen3-8B@rev2".into(), ..key.clone() },
        QualificationKey { weight_encoding: "q4_k_m".into(), ..key.clone() },
        QualificationKey { draft_identity: Some(format!("sha256:{}", "1".repeat(64))), ..key.clone() },
        QualificationKey { gpu_arch: "Sm90".into(), ..key.clone() },
        QualificationKey { os: TargetPlatform::WindowsCuda, ..key.clone() },
        QualificationKey { memory_regime: crate::MemoryRegime::HostPle, ..key.clone() },
        QualificationKey { execution_impl: ExecutionImpl { mode: crate::DecodeStepMode::HostSyncMtp { draft_len: 2 }, ..key.execution_impl }, ..key.clone() },
    ] {
        assert!(selector.record_qualification_proof(&different, proof.clone()).is_err());
        let d = selector.select(&different);
        assert_eq!(d.backend, LlmBackendChoice::CozyLlamaFallback);
        assert!(!d.meets_d3_gate);
    }

    // Q2: changing ONLY external draft_identity invalidates prior D3 evidence!
    let draft_a = QualificationKey { draft_identity: Some(format!("sha256:{}", "a".repeat(64))), ..key.clone() };
    let mut proof_a = proof.clone();
    proof_a.baseline.key = draft_a.clone();
    assert_eq!(selector.record_qualification_proof(&draft_a, proof_a.clone()).unwrap(), LlmBackendChoice::NativeStrassen);
    assert!(selector.select(&draft_a).meets_d3_gate);
    let draft_b = QualificationKey { draft_identity: Some(format!("sha256:{}", "b".repeat(64))), ..draft_a.clone() };
    assert!(!selector.select(&draft_b).meets_d3_gate);
    assert_eq!(selector.select(&draft_b).backend, LlmBackendChoice::CozyLlamaFallback);
    assert!(selector.record_qualification_proof(&draft_b, proof_a).is_err());
    // Empty or synthetic draft_identity must be rejected!
    for bad_draft in ["", "   ", "synthetic:draft"] {
        let mut bad_p = proof.clone();
        bad_p.baseline.key.draft_identity = Some(bad_draft.into());
        assert!(!bad_p.meets_d3_cutover_gate(), "draft_identity={bad_draft:?} must not qualify");
    }
}

#[test]
fn greedy_verify_fast_path_matches_masked_sort_including_ties() {
    let scores = [f32::NEG_INFINITY, -0.0, 0.0, 11.0, 11.0, 5.0, 20.0, f32::INFINITY];
    let params = SamplingParams::greedy();
    let mut histogram = PenaltyHistogram::new();
    histogram.record_committed(3);
    for n in 1..=scores.len() {
        let mask = crate::state_machine::TokenMask::allow_all(n);
        let f = |m| sample_canonical(&scores[..n], m, &histogram, &[4], params, n);
        assert_eq!(f(None), f(Some(&mask)));
    }
}

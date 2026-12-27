//! Targeted integration tests for `cr-672` Audit 5 fixes (`qwen-lm`):
//! - `[P1-2]` GGUF `mmproj` `clip.use_gelu = true` builds tanh `ElementwiseOp::Gelu` in ViT FFN
//!   blocks while keeping `ElementwiseOp::GeluErf` in PatchMerger / DeepStack projectors.
//! - `[P1-5]` Qwen3.5 GDN prefill keeps `q`, `k`, `gate`, and `beta` in strict `F32` (never
//!   downcasting `ssm_dt.bias` / `ssm_a` to BF16), binds cleanly on `Sm89` and `Sm120` for both
//!   prefill and decode, and matches token-by-token decode parity on both HF and GGUF schemas.

#![forbid(unsafe_code)]

use std::future::IntoFuture;
use std::pin::pin;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};

use qwen_lm::{qwen3_5, qwen3_vl};
use serde_json::json;
use strassen::author::facade::{SessionRequestHost, with_request};
use strassen::author::llm::recorded_step;
use strassen::author::net::MemoryWeightResolver;
use strassen::author::{
    AuthorSession, CheckpointWeightStore, OperationId, Ops, RequestSpec, SegKind, SeqLayout,
};
use strassen::exec::graph::{DType, ElementwiseOp, OpKind, TensorDesc, WeightEncoding};
use strassen::exec::planner::{HardwareBudget, compile_plan_ladder_prepared};
use strassen::exec::{ExecTarget, bind_cuda_plan, verify_schedule};
use strassen::llm::prelude::{GenerateOptions, PatchGrid, Patches, Sampling, Tokens};
use strassen::tokenizer::Tokenizer;
use strassen::{Engine, SmArch};

fn block_on<F: IntoFuture>(future: F) -> F::Output {
    struct Unpark(std::thread::Thread);
    impl Wake for Unpark {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
    }
    let waker = Waker::from(Arc::new(Unpark(std::thread::current())));
    let mut future = pin!(future.into_future());
    loop {
        if let Poll::Ready(value) = future.as_mut().poll(&mut Context::from_waker(&waker)) {
            return value;
        }
        std::thread::park();
    }
}

fn budget() -> HardwareBudget {
    HardwareBudget {
        usable_vram_bytes: 1 << 30,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 1.0,
    }
}

#[test]
fn vision_tower_tanh_gelu_and_patch_merger_gelu_erf_graph_ops() {
    // cr-672 [P1-2]: Verify `vision_tower` with `use_gelu_erf = false` (the resolved state for
    // GGUF `mmproj` `clip.use_gelu = true` and HF `gelu_pytorch_tanh`) emits tanh `Gelu` in ViT
    // blocks while keeping `GeluErf` in PatchMerger & DeepStack projectors.
    let store = CheckpointWeightStore::new();
    let (hidden, inter, out_hidden) = (16usize, 32usize, 16usize);
    let merged = 4 * hidden;
    let put = |key: &str, shape: &[usize]| {
        let n: usize = shape.iter().product();
        store
            .insert_f32("model", key, shape.to_vec(), &vec![0.0; n])
            .unwrap();
    };
    put("v.patch_embd.weight", &[hidden, 3, 16, 16]);
    put("v.patch_embd.weight.1", &[hidden, 3, 16, 16]);
    put("v.patch_embd.bias", &[hidden]);
    put("v.position_embd.weight", &[16, hidden]);
    put("v.blk.0.ln1.weight", &[hidden]);
    put("v.blk.0.ln1.bias", &[hidden]);
    put("v.blk.0.attn_qkv.weight", &[3 * hidden, hidden]);
    put("v.blk.0.attn_qkv.bias", &[3 * hidden]);
    put("v.blk.0.attn_out.weight", &[hidden, hidden]);
    put("v.blk.0.attn_out.bias", &[hidden]);
    put("v.blk.0.ln2.weight", &[hidden]);
    put("v.blk.0.ln2.bias", &[hidden]);
    put("v.blk.0.ffn_up.weight", &[inter, hidden]);
    put("v.blk.0.ffn_up.bias", &[inter]);
    put("v.blk.0.ffn_down.weight", &[hidden, inter]);
    put("v.blk.0.ffn_down.bias", &[hidden]);
    put("v.deepstack.0.norm.weight", &[merged]);
    put("v.deepstack.0.norm.bias", &[merged]);
    put("v.deepstack.0.fc1.weight", &[merged, merged]);
    put("v.deepstack.0.fc1.bias", &[merged]);
    put("v.deepstack.0.fc2.weight", &[out_hidden, merged]);
    put("v.deepstack.0.fc2.bias", &[out_hidden]);
    put("v.post_ln.weight", &[hidden]);
    put("v.post_ln.bias", &[hidden]);
    put("mm.fc1.weight", &[merged, merged]);
    put("mm.fc1.bias", &[merged]);
    put("mm.fc2.weight", &[out_hidden, merged]);
    put("mm.fc2.bias", &[out_hidden]);

    let mut vcfg = qwen3_vl::Qwen3VlVisionConfig::default_layout_config();
    vcfg.hidden_size = hidden;
    vcfg.out_hidden_size = out_hidden;
    vcfg.depth = 1;
    vcfg.num_heads = 2;
    vcfg.intermediate_size = inter;
    vcfg.num_position_embeddings = 16;
    vcfg.deepstack_visual_indexes = vec![0];
    assert!(!vcfg.use_gelu_erf);

    let n_patches = 4usize;
    let vis_seq_layout = SeqLayout::new().seg("vision", n_patches, SegKind::Dense);
    let g = Ops::record_multi(
        &[
            (
                "vis_pixels",
                TensorDesc::contiguous(vec![2, 3, 32, 32], DType::F32),
            ),
            (
                "vis_pos",
                TensorDesc::contiguous(vec![4, n_patches], DType::I32),
            ),
        ],
        &store,
        |ops, xs| {
            let valid = ops.seq(&vis_seq_layout);
            let rows = qwen3_vl::vision_tower_with_config(
                ops,
                &vcfg,
                &Patches {
                    data: xs[0],
                    positions: xs[1],
                    grid: PatchGrid {
                        temporal: 1,
                        height: 2,
                        width: 2,
                    },
                    valid,
                },
            )?;
            let mut outs = vec![rows.primary];
            for (_, ds) in rows.deepstack {
                outs.push(ds);
            }
            Ok(outs)
        },
    )
    .expect("record vision_tower");

    let has_blk_gelu = g.nodes.iter().any(|n| {
        n.name.contains("v.blk.0") && matches!(n.op, OpKind::Elementwise(ElementwiseOp::Gelu))
    });
    let has_blk_gelu_erf = g.nodes.iter().any(|n| {
        n.name.contains("v.blk.0") && matches!(n.op, OpKind::Elementwise(ElementwiseOp::GeluErf))
    });
    let has_mm_gelu_erf = g.nodes.iter().any(|n| {
        n.name.contains("mm.") && matches!(n.op, OpKind::Elementwise(ElementwiseOp::GeluErf))
    });
    let has_ds_gelu_erf = g.nodes.iter().any(|n| {
        n.name.contains("v.deepstack.0")
            && matches!(n.op, OpKind::Elementwise(ElementwiseOp::GeluErf))
    });
    assert!(has_blk_gelu, "ViT block FFN must emit tanh Gelu");
    assert!(
        !has_blk_gelu_erf,
        "ViT block FFN must NOT emit GeluErf for gelu_pytorch_tanh / clip.use_gelu=true"
    );
    assert!(has_mm_gelu_erf, "PatchMerger projector must keep GeluErf");
    assert!(has_ds_gelu_erf, "DeepStack projector must keep GeluErf");
}

#[test]
fn qwen3_5_gdn_prefill_keeps_f32_gate_beta_qk_binds_cuda_and_matches_decode_parity() {
    // cr-672 [P1-5]: Build a 1-layer BF16 Qwen3.5 GDN model (both HF `ssm_a_log` and GGUF `ssm_a`),
    // verify `DeltaNet` receives strictly `F32` `(q, k, gate, beta)` with no BF16 downcast of
    // `ssm_dt.bias` or `ssm_a`, verify `bind_cuda_plan` on `Sm89` and `Sm120` for prefill & decode,
    // and verify prefill (12 tokens) vs token-by-token incremental decode produces identical logits!
    let (vocab, hidden, inter) = (32usize, 16usize, 32usize);
    let (hk, hv, d, conv_k) = (2usize, 4usize, 16usize, 4usize);
    let key_dim = hk * d;
    let val_dim = hv * d;
    let qkv_dim = 2 * key_dim + val_dim;

    for is_gguf in [false, true] {
        let store = Arc::new(CheckpointWeightStore::new());
        let seed = std::cell::Cell::new(42u64 + u64::from(is_gguf) * 999);
        let next_f32 = |scale: f32| -> f32 {
            let s = seed
                .get()
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed.set(s);
            let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 2.0 * scale
        };
        let put_bf16 = |key: &str, shape: &[usize], scale: f32| {
            let n: usize = shape.iter().product();
            let vals: Vec<f32> = (0..n).map(|_| next_f32(scale)).collect();
            store
                .insert_bf16("m", key, shape.to_vec(), &vals)
                .unwrap();
        };
        put_bf16("token_embd.weight", &[vocab, hidden], 0.5);
        put_bf16("output.weight", &[vocab, hidden], 0.25);
        store
            .insert_f32("m", "output_norm.weight", [hidden], &vec![1.0; hidden])
            .unwrap();
        store
            .insert_f32("m", "blk.0.attn_norm.weight", [hidden], &vec![1.0; hidden])
            .unwrap();
        store
            .insert_f32("m", "blk.0.ffn_norm.weight", [hidden], &vec![1.0; hidden])
            .unwrap();
        put_bf16("blk.0.attn_qkv.weight", &[qkv_dim, hidden], 0.2);
        put_bf16("blk.0.attn_gate.weight", &[val_dim, hidden], 0.2);
        put_bf16("blk.0.ssm_beta.weight", &[hv, hidden], 0.3);
        put_bf16("blk.0.ssm_alpha.weight", &[hv, hidden], 0.3);
        store
            .insert_f32(
                "m",
                "blk.0.ssm_conv1d.weight",
                [qkv_dim, 1, 1, conv_k],
                &(0..qkv_dim * conv_k)
                    .map(|_| next_f32(0.25))
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        store
            .insert_f32("m", "blk.0.ssm_norm.weight", [d], &vec![1.0; d])
            .unwrap();
        put_bf16("blk.0.ssm_out.weight", &[hidden, val_dim], 0.2);
        put_bf16("blk.0.ffn_gate.weight", &[inter, hidden], 0.2);
        put_bf16("blk.0.ffn_up.weight", &[inter, hidden], 0.2);
        put_bf16("blk.0.ffn_down.weight", &[hidden, inter], 0.2);

        let a_log = [-1.3512_f32, -0.4537, 0.2519, 0.8543];
        let dt_bias = [0.1371_f32, -0.4193, 0.7237, -0.1819];
        store
            .insert_f32("m", "blk.0.ssm_dt.bias", [hv], &dt_bias)
            .unwrap();
        if is_gguf {
            let ssm_a: Vec<f32> = a_log.iter().map(|x| -x.exp()).collect();
            store.insert_f32("m", "blk.0.ssm_a", [hv], &ssm_a).unwrap();
        } else {
            store
                .insert_f32("m", "blk.0.ssm_a_log", [hv], &a_log)
                .unwrap();
        }

        let cfg = json!({
            "vocab_size": vocab,
            "hidden_size": hidden,
            "trunk_layers": 1,
            "full_attention_interval": 4,
            "heads": 2,
            "kv_heads": 1,
            "head_dim": 16,
            "partial_rotary_dim": 8,
            "mrope_sections": [2, 1, 1, 0],
            "intermediate_size": inter,
            "delta_net_k_heads": hk,
            "delta_net_v_heads": hv,
            "delta_net_head_dim": d,
            "conv_kernel": conv_k,
            "zero_centered_rmsnorm": !is_gguf,
            "gdn_repeat_interleave": !is_gguf,
            "max_position_embeddings": 128,
        });

        let spec = RequestSpec::new(1, OperationId::new("test", "cr672_gdn"), budget());
        let mut session = AuthorSession::new(Engine::cpu(SmArch::Sm120), spec);
        session.rebind_weights(Arc::clone(&store));
        let vocab_owned: Vec<String> = (0..vocab).map(|i| format!("t{i}")).collect();
        let vocab_refs: Vec<&str> = vocab_owned.iter().map(String::as_str).collect();
        let tok = Tokenizer::from_whitespace_vocab(&vocab_refs);
        let mut host = SessionRequestHost::new(&mut session)
            .with_resolver(store.as_ref())
            .with_slot_config("m", &cfg)
            .unwrap()
            .with_tokenizer("m", tok);

        // 1. Inspect recorded prefill (rows=12) & decode (rows=1) graphs and bind on Sm89 + Sm120.
        for (label, rows) in [("prefill", 12usize), ("decode", 1usize)] {
            let g = recorded_step(&mut host, "m", &qwen3_5::MODEL, rows, 32).unwrap();
            let dn = g
                .nodes
                .iter()
                .find(|n| matches!(n.op, OpKind::DeltaNet { .. }))
                .expect("DeltaNet node");
            assert_eq!(
                g.value_desc(dn.inputs[0]).unwrap().dtype,
                DType::F32,
                "is_gguf={is_gguf} {label} q must be F32"
            );
            assert_eq!(
                g.value_desc(dn.inputs[1]).unwrap().dtype,
                DType::F32,
                "is_gguf={is_gguf} {label} k must be F32"
            );
            assert_eq!(
                g.value_desc(dn.inputs[2]).unwrap().dtype,
                DType::Bf16,
                "is_gguf={is_gguf} {label} v stays Bf16"
            );
            assert_eq!(
                g.value_desc(dn.inputs[3]).unwrap().dtype,
                DType::F32,
                "is_gguf={is_gguf} {label} gate g must be F32"
            );
            assert_eq!(
                g.value_desc(dn.inputs[4]).unwrap().dtype,
                DType::F32,
                "is_gguf={is_gguf} {label} beta must be F32"
            );
            if is_gguf {
                for wc in g.nodes.iter().filter(|n| {
                    matches!(
                        &n.op,
                        OpKind::WeightConst { weight }
                            if weight.key.ends_with("ssm_dt.bias") || weight.key.ends_with("ssm_a")
                    )
                }) {
                    assert_eq!(
                        g.value_desc(wc.outputs[0]).unwrap().dtype,
                        DType::F32,
                        "GGUF {} must stay F32 (never downcast to BF16)",
                        wc.name
                    );
                }
            }
            for target in [ExecTarget::Sm89, ExecTarget::Sm120] {
                let ladder =
                    compile_plan_ladder_prepared(&g, target, &budget(), |_, _| Ok(1 << 20))
                        .unwrap();
                let plan = ladder.primary().unwrap();
                verify_schedule(&g, plan).unwrap_or_else(|e| {
                    panic!("is_gguf={is_gguf} {label} verify_schedule({target:?}) failed: {e}")
                });
                assert_eq!(
                    plan.segment_opts[0]
                        .plan
                        .decode_fusions
                        .fused_gdn_decay_beta
                        .len(),
                    1,
                    "is_gguf={is_gguf} {label} ({target:?}): Pass F_GDN_DECAY must fire after F32 cast unwrap"
                );
                bind_cuda_plan(&g, plan).unwrap_or_else(|e| {
                    panic!("is_gguf={is_gguf} {label} bind_cuda_plan({target:?}) failed: {e}")
                });
            }
        }

        // 2. End-to-end prefill (all 12 tokens at once) vs 1-token-at-a-time incremental step parity!
        let prompt_ids: Vec<u32> = (1..=12).map(|i| (i * 3) % (vocab as u32)).collect();
        let (bulk_gen, step_gen) = with_request(&mut host, |req| {
            let opts = GenerateOptions {
                max_tokens: 4,
                sampling: Sampling::Greedy,
                ..GenerateOptions::default()
            };
            let opts_step = GenerateOptions {
                max_tokens: 0,
                sampling: Sampling::Greedy,
                ..GenerateOptions::default()
            };
            let mut s_bulk = req.session("m");
            let full_prompt = Tokens::from_ids(&prompt_ids);
            let out_bulk = block_on(req.generate(
                &mut s_bulk,
                &full_prompt,
                &qwen3_5::MODEL,
                &opts,
            ))
            .unwrap();

            let mut s_inc = req.session("m");
            for len in 1..prompt_ids.len() {
                let prefix = Tokens::from_ids(&prompt_ids[..len]);
                block_on(req.generate(
                    &mut s_inc,
                    &prefix,
                    &qwen3_5::MODEL,
                    &opts_step,
                ))
                .unwrap();
            }
            let out_inc = block_on(req.generate(
                &mut s_inc,
                &full_prompt,
                &qwen3_5::MODEL,
                &opts,
            ))
            .unwrap();
            (out_bulk.tokens, out_inc.tokens)
        });
        assert_eq!(
            bulk_gen, step_gen,
            "is_gguf={is_gguf}: bulk prefill vs 1-by-1 decode must produce identical greedy tokens"
        );
    }

    // 3. 1-layer GGML HF `ssm_a_log` (`rows = 1`) check: verify BOTH `Pass F_GDN_DECAY` and
    //    `Pass F_GDN_F32` (`f32_gdn_layers.len() == 1`) fire, pass `verify_schedule`, and bind
    //    cleanly on `Sm89` and `Sm120`.
    let (ggml_vocab, ggml_hidden, ggml_inter) = (256usize, 256usize, 256usize);
    let (ggml_hk, ggml_hv, ggml_d, ggml_conv_k) = (2usize, 4usize, 64usize, 4usize);
    let ggml_key_dim = ggml_hk * ggml_d;
    let ggml_val_dim = ggml_hv * ggml_d;
    let ggml_qkv_dim = 2 * ggml_key_dim + ggml_val_dim;

    let mut r = MemoryWeightResolver::new();
    let mut put = |key: &str, enc: WeightEncoding, shape: &[usize]| {
        r.insert_shaped("m", key, shape.to_vec(), enc).unwrap();
    };
    put("token_embd.weight", WeightEncoding::GgmlQ8_0, &[ggml_vocab, ggml_hidden]);
    put("output.weight", WeightEncoding::GgmlQ8_0, &[ggml_vocab, ggml_hidden]);
    put("output_norm.weight", WeightEncoding::F32, &[ggml_hidden]);
    put("blk.0.attn_norm.weight", WeightEncoding::F32, &[ggml_hidden]);
    put("blk.0.ffn_norm.weight", WeightEncoding::F32, &[ggml_hidden]);
    put("blk.0.attn_qkv.weight", WeightEncoding::GgmlQ8_0, &[ggml_qkv_dim, ggml_hidden]);
    put("blk.0.attn_gate.weight", WeightEncoding::GgmlQ8_0, &[ggml_val_dim, ggml_hidden]);
    put("blk.0.ssm_beta.weight", WeightEncoding::Bf16, &[ggml_hv, ggml_hidden]);
    put("blk.0.ssm_alpha.weight", WeightEncoding::Bf16, &[ggml_hv, ggml_hidden]);
    put("blk.0.ssm_conv1d.weight", WeightEncoding::F32, &[ggml_qkv_dim, 1, 1, ggml_conv_k]);
    put("blk.0.ssm_a_log", WeightEncoding::F32, &[ggml_hv]);
    put("blk.0.ssm_dt.bias", WeightEncoding::F32, &[ggml_hv]);
    put("blk.0.ssm_norm.weight", WeightEncoding::F32, &[ggml_d]);
    put("blk.0.ssm_out.weight", WeightEncoding::GgmlQ8_0, &[ggml_hidden, ggml_val_dim]);
    put("blk.0.ffn_gate.weight", WeightEncoding::GgmlQ8_0, &[ggml_inter, ggml_hidden]);
    put("blk.0.ffn_up.weight", WeightEncoding::GgmlQ8_0, &[ggml_inter, ggml_hidden]);
    put("blk.0.ffn_down.weight", WeightEncoding::GgmlQ8_0, &[ggml_hidden, ggml_inter]);

    let ggml_cfg = json!({
        "vocab_size": ggml_vocab,
        "hidden_size": ggml_hidden,
        "trunk_layers": 1,
        "full_attention_interval": 4,
        "heads": 4,
        "kv_heads": 2,
        "head_dim": 64,
        "partial_rotary_dim": 32,
        "mrope_sections": [8, 4, 4, 0],
        "intermediate_size": ggml_inter,
        "delta_net_k_heads": ggml_hk,
        "delta_net_v_heads": ggml_hv,
        "delta_net_head_dim": ggml_d,
        "conv_kernel": ggml_conv_k,
        "zero_centered_rmsnorm": true,
        "gdn_repeat_interleave": true,
        "max_position_embeddings": 128,
    });
    let mut ggml_session = AuthorSession::new(
        Engine::cpu(SmArch::Sm120),
        RequestSpec::new(2, OperationId::new("test", "cr672_gdn_ggml_hf"), budget()),
    );
    let mut ggml_host = SessionRequestHost::new(&mut ggml_session)
        .with_resolver(&r)
        .with_slot_config("m", &ggml_cfg)
        .unwrap();
    let g_ggml = recorded_step(&mut ggml_host, "m", &qwen3_5::MODEL, 1, 32).unwrap();
    for target in [ExecTarget::Sm89, ExecTarget::Sm120] {
        let ladder =
            compile_plan_ladder_prepared(&g_ggml, target, &budget(), |_, _| Ok(1 << 20)).unwrap();
        let plan = ladder.primary().unwrap();
        verify_schedule(&g_ggml, plan).unwrap_or_else(|e| {
            panic!("GGML HF ssm_a_log decode verify_schedule({target:?}) failed: {e}")
        });
        let df = &plan.segment_opts[0].plan.decode_fusions;
        assert_eq!(
            df.fused_gdn_decay_beta.len(),
            1,
            "GGML HF ssm_a_log decode ({target:?}): Pass F_GDN_DECAY must fire"
        );
        assert_eq!(
            df.f32_gdn_layers.len(),
            1,
            "GGML HF ssm_a_log decode ({target:?}): Pass F_GDN_F32 must fire"
        );
        bind_cuda_plan(&g_ggml, plan).unwrap_or_else(|e| {
            panic!("GGML HF ssm_a_log decode bind_cuda_plan({target:?}) failed: {e}")
        });
    }
}

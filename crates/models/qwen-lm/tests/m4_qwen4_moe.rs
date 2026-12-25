//! End-to-end deterministic CPU integration proof suite for native Strassen `qwen4` (`qwen4exp`,
//! `cl-1454` Phase 2):
//! - Hybrid Hyper-Connections (`hc_count = 2`, `hc_lowrank = 8`, `hc_{attn,ffn}`, `output_hc`)
//! - Host-resident 64-bit prime Per-Layer Embedding (`PLE` at layer 1, `per_layer_token_embd.weight`
//!   + `per_layer_token_embd.scale` + signed-sqrt gate + dilated causal `Conv1d` + `SiLU`)
//! - Gated DeltaNet recurrent attention with `sigmoid(z)` gate (layer 0)
//! - QSA lightning-indexer sparse attention with pool completion & top-k pruning (layer 1)
//! - Packed-3D MoE (`experts = 4, top_k = 2, norm_topk_prob`) + sigmoid-gated shared expert
//! - Independent step-by-step F32 mathematical reference verification across 5-token prefill + 3
//!   greedy decode steps
//! - Session `fork()` isolation & prefix-cache reuse across QSA/PLE/GDN/KV states
//! - Headless `encode_text` HC stream-mean taps & optional `ShiftedOwnKv` MTP speculative decode
//!
//! Strict author-boundary discipline: `mod user_pkg` imports **ONLY `strassen::prelude::*` and
//! `qwen_lm::qwen4`**.

#![forbid(unsafe_code)]

use std::future::{Future, IntoFuture};
use std::pin::pin;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};
use std::thread::Thread;

use strassen::author::facade::{SessionRequestHost, with_request};
use strassen::author::{AuthorSession, CheckpointWeightStore, OperationId, RequestSpec};
use strassen::prelude::{
    DraftPolicy, GenerateOptions, Sampling,
};
use qwen_lm::qwen4::ple_ngram_hash_exact_u64;
use strassen::tokenizer::Tokenizer;
use strassen::{Engine, HardwareBudget, SmArch};
use qwen_lm::qwen4::{Qwen4Config, Qwen4PleConfig, Qwen4QsaConfig};

// ============================================================================
// Prelude-Only User Package Module (proves ZERO backend/scheduler leaks!)
// ============================================================================

mod user_pkg {
    use strassen::prelude::*;
    use qwen_lm::qwen4;

    pub(super) async fn run_generate_ids(
        req: &mut Request<'_>,
        ids: &[u32],
        opts: &GenerateOptions,
    ) -> Result<Generated> {
        let toks = Tokens::from_ids(ids);
        let mut s = req.session("qwen4");
        req.generate(&mut s, &toks, &qwen4::MODEL, opts).await
    }

    pub(super) async fn run_fork_and_prefix_reuse(
        req: &mut Request<'_>,
        prefix: &[u32],
        branch_a: &[u32],
        branch_b: &[u32],
    ) -> Result<(Generated, Generated, Generated)> {
        let opts_1 = GenerateOptions {
            sampling: Sampling::Greedy,
            max_tokens: 1,
            ..GenerateOptions::default()
        };
        let opts_3 = GenerateOptions {
            sampling: Sampling::Greedy,
            max_tokens: 3,
            ..GenerateOptions::default()
        };

        let shared = Tokens::from_ids(prefix);
        let mut parent = req.session("qwen4").reusable();
        let _ = req.generate(&mut parent, &shared, &qwen4::MODEL, &opts_1).await?;
        let mut child = parent.fork()?;

        let mut pa = prefix.to_vec();
        pa.extend_from_slice(branch_a);
        let _ = req
            .generate(&mut parent, &Tokens::from_ids(&pa), &qwen4::MODEL, &opts_3)
            .await?;

        let mut pb = prefix.to_vec();
        pb.extend_from_slice(branch_b);
        let pb_toks = Tokens::from_ids(&pb);
        let child_out = req.generate(&mut child, &pb_toks, &qwen4::MODEL, &opts_3).await?;

        // Fresh uncached session running `prefix + branch_b` from scratch.
        let mut fresh = req.session("qwen4");
        let fresh_out = req.generate(&mut fresh, &pb_toks, &qwen4::MODEL, &opts_3).await?;

        // Separate reusable session hitting prefix cache for `prefix` then extending with `branch_b`.
        let mut reused = req.session("qwen4").reusable();
        let reused_out = req.generate(&mut reused, &pb_toks, &qwen4::MODEL, &opts_3).await?;

        Ok((child_out, fresh_out, reused_out))
    }

    pub(super) async fn run_headless_encode(
        req: &mut Request<'_>,
        text: &str,
    ) -> Result<(Vec<usize>, Vec<Vec<usize>>, Vec<f32>)> {
        let spec = TextEncode::raw(&qwen4::MODEL, text)
            .with_taps(Taps::new(vec![Tap::BlockOut(0), Tap::FinalNorm], LayerPack::Concat));
        let enc = req.encode_text("qwen4", &spec).await?;
        let h = req.readback(&enc.hidden).await?.to_f32()?;
        let lshapes = enc.layers.iter().map(|t| t.shape().to_vec()).collect();
        Ok((enc.hidden.shape().to_vec(), lshapes, h))
    }
}

// ============================================================================
// Deterministic Fixtures & Weight Bank
// ============================================================================

struct ThreadWake(Thread);
impl Wake for ThreadWake {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}

fn block_on<F: IntoFuture>(fut: F) -> F::Output {
    let waker = Waker::from(Arc::new(ThreadWake(std::thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut fut = pin!(fut.into_future());
    loop {
        if let Poll::Ready(v) = fut.as_mut().poll(&mut cx) {
            return v;
        }
        std::thread::park();
    }
}

fn det_w(seed: usize, len: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let h = ((seed.wrapping_mul(131) + i.wrapping_mul(37) + 19) % 97) as f32 - 48.0;
            h * scale
        })
        .collect()
}

fn make_tokenizer() -> Tokenizer {
    let mut vocab: Vec<String> = [
        "<unk>",
        "<|endoftext|>",
        "alpha",
        "beta",
        "gamma",
        "delta",
        "epsilon",
        "zeta",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    for i in vocab.len()..32 {
        vocab.push(format!("t{i}"));
    }
    let refs: Vec<&str> = vocab.iter().map(String::as_str).collect();
    Tokenizer::from_whitespace_vocab(&refs)
}

fn tiny_qwen4_config(has_mtp_draft: bool) -> Qwen4Config {
    Qwen4Config {
        vocab_size: 32,
        hidden_size: 16,
        trunk_layers: 2,
        full_attention_interval: 2,
        layer_is_recurrent: vec![true, false],
        heads: 2,
        kv_heads: 2,
        head_dim: 8,
        partial_rotary_dim: 4,
        mrope_sections: [0, 0, 0, 0],
        rope_theta: 10_000.0,
        rms_norm_eps: 1e-6,
        zero_centered_rmsnorm: false,
        gdn_repeat_interleave: false,
        conv_kernel: 2,
        delta_net_k_heads: 2,
        delta_net_v_heads: 2,
        delta_net_head_dim: 8,
        hc_count: 2,
        hc_lowrank: 8,
        num_experts: 4,
        num_experts_per_tok: 2,
        moe_intermediate_size: 8,
        shared_expert_intermediate_size: 8,
        norm_topk_prob: true,
        ple: Some(Qwen4PleConfig {
            layers: vec![1],
            ngram_size: 3,
            heads_per_ngram: 2,
            embd_dim: 4,
            conv_kernel: 2,
            dilation: Some(2),
            eos_token_id: 1,
            image_token_id: None,
            layer_multipliers: vec![3, 5, 7],
            head_offsets: vec![0, 8, 16, 24],
            head_vocab_sizes: vec![8, 8, 8, 8],
        }),
        qsa: Some(Qwen4QsaConfig {
            indexer_heads: 2,
            indexer_dim: 8,
            kpool: 2,
            top_k_tokens: 2, // top_k_blocks = 1 -> sparse pruning activates at 5+ tokens!
            rotary_dim: 4,
        }),
        tie_word_embeddings: false,
        has_mtp_draft,
        max_position_embeddings: Some(64),
        vision: None,
    }
}

struct TinyQwen4Weights {
    token_embd: Vec<f32>,
    ple_table: Vec<f32>,
    ple_scale: f32,
    // Layer 0 (GDN) + Layer 1 (PLE + QSA)
    hc_attn_norm: [Vec<f32>; 2],
    hc_attn_di: [Vec<f32>; 2],
    hc_attn_up: [Vec<f32>; 2],
    hc_ffn_norm: [Vec<f32>; 2],
    hc_ffn_di: [Vec<f32>; 2],
    hc_ffn_up: [Vec<f32>; 2],
    // Layer 0 GDN
    gdn_qkv_gate: Vec<f32>,
    gdn_ba: Vec<f32>,
    gdn_conv: Vec<f32>,
    gdn_a: Vec<f32>,
    gdn_dt_bias: Vec<f32>,
    gdn_norm: Vec<f32>,
    gdn_out: Vec<f32>,
    // Layer 1 PLE
    ple_key: Vec<f32>,
    ple_value: Vec<f32>,
    ple_norm_key: Vec<f32>,
    ple_norm_query: Vec<f32>,
    ple_norm_conv: Vec<f32>,
    ple_conv1d: Vec<f32>,
    // Layer 1 QSA + Full Attn
    idx_q_proj: Vec<f32>,
    idx_k_proj: Vec<f32>,
    idx_q_norm: Vec<f32>,
    idx_k_norm: Vec<f32>,
    attn_q: Vec<f32>,
    attn_k: Vec<f32>,
    attn_v: Vec<f32>,
    attn_q_norm: Vec<f32>,
    attn_k_norm: Vec<f32>,
    attn_out: Vec<f32>,
    // MoE + Shared Expert (per layer)
    moe_router: [Vec<f32>; 2],
    moe_gate: [Vec<f32>; 2],
    moe_up: [Vec<f32>; 2],
    moe_down: [Vec<f32>; 2],
    sh_gate: [Vec<f32>; 2],
    sh_up: [Vec<f32>; 2],
    sh_down: [Vec<f32>; 2],
    sh_gate_inp: [Vec<f32>; 2],
    // Head
    out_hc_norm: Vec<f32>,
    out_hc_down: Vec<f32>,
    out_hc_up: Vec<f32>,
    lm_head: Vec<f32>,
}

fn populate_qwen4_store(cfg: &Qwen4Config) -> (Arc<CheckpointWeightStore>, TinyQwen4Weights) {
    let store = Arc::new(CheckpointWeightStore::new());
    let slot = "qwen4";
    let d = cfg.hidden_size;
    let hc = cfg.hc_count;
    let hc_dim = hc * d;
    let lr = cfg.hc_lowrank;
    let ple = cfg.ple.as_ref().unwrap();
    let qsa = cfg.qsa.as_ref().unwrap();
    let ple_in = ple.num_heads() * ple.embd_dim;
    let ple_rows: usize = ple.head_vocab_sizes.iter().sum::<u64>() as usize;
    let key_dim = cfg.delta_net_k_heads * cfg.delta_net_head_dim;
    let val_dim = cfg.delta_net_v_heads * cfg.delta_net_head_dim;
    let qkv_dim = 2 * key_dim + val_dim;
    let q_dim = cfg.heads * cfg.head_dim;
    let kv_dim = cfg.kv_heads * cfg.head_dim;
    let e_cnt = cfg.num_experts;
    let hid = cfg.moe_intermediate_size;
    let sh_hid = cfg.shared_expert_intermediate_size;

    let w = TinyQwen4Weights {
        token_embd: det_w(11, cfg.vocab_size * d, 0.04),
        ple_table: det_w(13, ple_rows * ple.embd_dim, 0.05),
        ple_scale: 0.75,
        hc_attn_norm: [
            (0..hc_dim).map(|i| 0.9 + 0.005 * i as f32).collect(),
            (0..hc_dim).map(|i| 1.05 - 0.004 * i as f32).collect(),
        ],
        hc_attn_di: [
            det_w(21, (lr + hc) * hc_dim, 0.02),
            det_w(22, (lr + hc) * hc_dim, 0.02),
        ],
        hc_attn_up: [det_w(23, hc_dim * lr, 0.02), det_w(24, hc_dim * lr, 0.02)],
        hc_ffn_norm: [
            (0..hc_dim).map(|i| 0.95 + 0.003 * i as f32).collect(),
            (0..hc_dim).map(|i| 1.02 - 0.002 * i as f32).collect(),
        ],
        hc_ffn_di: [
            det_w(25, (lr + hc) * hc_dim, 0.02),
            det_w(26, (lr + hc) * hc_dim, 0.02),
        ],
        hc_ffn_up: [det_w(27, hc_dim * lr, 0.02), det_w(28, hc_dim * lr, 0.02)],
        gdn_qkv_gate: det_w(31, (qkv_dim + val_dim) * d, 0.02),
        gdn_ba: det_w(32, 2 * cfg.delta_net_v_heads * d, 0.02),
        gdn_conv: det_w(33, qkv_dim * cfg.conv_kernel, 0.03),
        gdn_a: vec![-0.45, -0.65],
        gdn_dt_bias: vec![0.1, -0.15],
        gdn_norm: vec![1.0; cfg.delta_net_head_dim],
        gdn_out: det_w(35, d * val_dim, 0.02),
        ple_key: det_w(41, hc_dim * ple_in, 0.02),
        ple_value: det_w(42, d * ple_in, 0.02),
        ple_norm_key: (0..hc_dim).map(|i| 0.9 + 0.004 * i as f32).collect(),
        ple_norm_query: (0..hc_dim).map(|i| 1.1 - 0.003 * i as f32).collect(),
        ple_norm_conv: (0..hc_dim).map(|i| 1.0 + 0.002 * i as f32).collect(),
        ple_conv1d: det_w(43, hc_dim * ple.conv_kernel, 0.025),
        idx_q_proj: det_w(51, qsa.indexer_heads * qsa.indexer_dim * d, 0.02),
        idx_k_proj: det_w(52, qsa.indexer_dim * d, 0.02),
        idx_q_norm: vec![1.0; qsa.indexer_dim],
        idx_k_norm: (0..qsa.indexer_dim).map(|i| 0.95 + 0.02 * i as f32).collect(),
        attn_q: det_w(53, 2 * q_dim * d, 0.02),
        attn_k: det_w(54, kv_dim * d, 0.02),
        attn_v: det_w(55, kv_dim * d, 0.02),
        attn_q_norm: vec![1.0; cfg.head_dim],
        attn_k_norm: vec![1.0; cfg.head_dim],
        attn_out: det_w(56, d * q_dim, 0.02),
        moe_router: [det_w(61, e_cnt * d, 0.04), det_w(62, e_cnt * d, 0.04)],
        moe_gate: [det_w(63, e_cnt * hid * d, 0.02), det_w(64, e_cnt * hid * d, 0.02)],
        moe_up: [det_w(65, e_cnt * hid * d, 0.02), det_w(66, e_cnt * hid * d, 0.02)],
        moe_down: [det_w(67, e_cnt * d * hid, 0.02), det_w(68, e_cnt * d * hid, 0.02)],
        sh_gate: [det_w(71, sh_hid * d, 0.02), det_w(72, sh_hid * d, 0.02)],
        sh_up: [det_w(73, sh_hid * d, 0.02), det_w(74, sh_hid * d, 0.02)],
        sh_down: [det_w(75, d * sh_hid, 0.02), det_w(76, d * sh_hid, 0.02)],
        sh_gate_inp: [det_w(77, d, 0.03), det_w(78, d, 0.03)],
        out_hc_norm: (0..hc_dim).map(|i| 1.0 + 0.003 * i as f32).collect(),
        out_hc_down: det_w(81, lr * hc_dim, 0.02),
        out_hc_up: det_w(82, hc_dim * lr, 0.02),
        lm_head: det_w(83, cfg.vocab_size * d, 0.04),
    };

    store.insert_f32(slot, "token_embd.weight", [cfg.vocab_size, d], &w.token_embd).unwrap();
    store
        .insert_f32(slot, "per_layer_token_embd.weight", [ple_rows, ple.embd_dim], &w.ple_table)
        .unwrap();
    store
        .insert_f32(slot, "per_layer_token_embd.scale", [1], &[w.ple_scale])
        .unwrap();
    for i in 0..2 {
        store.insert_f32(slot, format!("blk.{i}.hc_attn_norm.weight"), [hc_dim], &w.hc_attn_norm[i]).unwrap();
        store.insert_f32(slot, format!("blk.{i}.hc_attn_down_inject.weight"), [lr + hc, hc_dim], &w.hc_attn_di[i]).unwrap();
        store.insert_f32(slot, format!("blk.{i}.hc_attn_up.weight"), [hc_dim, lr], &w.hc_attn_up[i]).unwrap();
        store.insert_f32(slot, format!("blk.{i}.hc_ffn_norm.weight"), [hc_dim], &w.hc_ffn_norm[i]).unwrap();
        store.insert_f32(slot, format!("blk.{i}.hc_ffn_down_inject.weight"), [lr + hc, hc_dim], &w.hc_ffn_di[i]).unwrap();
        store.insert_f32(slot, format!("blk.{i}.hc_ffn_up.weight"), [hc_dim, lr], &w.hc_ffn_up[i]).unwrap();
        store.insert_f32(slot, format!("blk.{i}.ffn_gate_inp.weight"), [e_cnt, d], &w.moe_router[i]).unwrap();
        store.insert_f32(slot, format!("blk.{i}.ffn_gate_exps.weight"), [e_cnt, hid, d], &w.moe_gate[i]).unwrap();
        store.insert_f32(slot, format!("blk.{i}.ffn_up_exps.weight"), [e_cnt, hid, d], &w.moe_up[i]).unwrap();
        store.insert_f32(slot, format!("blk.{i}.ffn_down_exps.weight"), [e_cnt, d, hid], &w.moe_down[i]).unwrap();
        store.insert_f32(slot, format!("blk.{i}.ffn_gate_shexp.weight"), [sh_hid, d], &w.sh_gate[i]).unwrap();
        store.insert_f32(slot, format!("blk.{i}.ffn_up_shexp.weight"), [sh_hid, d], &w.sh_up[i]).unwrap();
        store.insert_f32(slot, format!("blk.{i}.ffn_down_shexp.weight"), [d, sh_hid], &w.sh_down[i]).unwrap();
        // 1D weight matching shipped GGUF `ffn_gate_inp_shexp.weight`!
        store.insert_f32(slot, format!("blk.{i}.ffn_gate_inp_shexp.weight"), [d], &w.sh_gate_inp[i]).unwrap();
    }
    // Layer 0 GDN
    store.insert_f32(slot, "blk.0.attn_qkv_gate.weight", [qkv_dim + val_dim, d], &w.gdn_qkv_gate).unwrap();
    store.insert_f32(slot, "blk.0.ssm_beta_alpha.weight", [2 * cfg.delta_net_v_heads, d], &w.gdn_ba).unwrap();
    store.insert_f32(slot, "blk.0.ssm_conv1d.weight", [qkv_dim, 1, cfg.conv_kernel], &w.gdn_conv).unwrap();
    store.insert_f32(slot, "blk.0.ssm_a", [cfg.delta_net_v_heads], &w.gdn_a).unwrap();
    store.insert_f32(slot, "blk.0.ssm_dt.bias", [cfg.delta_net_v_heads], &w.gdn_dt_bias).unwrap();
    store.insert_f32(slot, "blk.0.ssm_norm.weight", [cfg.delta_net_head_dim], &w.gdn_norm).unwrap();
    store.insert_f32(slot, "blk.0.ssm_out.weight", [d, val_dim], &w.gdn_out).unwrap();
    // Layer 1 PLE + QSA
    store.insert_f32(slot, "blk.1.ple_key.weight", [hc_dim, ple_in], &w.ple_key).unwrap();
    store.insert_f32(slot, "blk.1.ple_value.weight", [d, ple_in], &w.ple_value).unwrap();
    store.insert_f32(slot, "blk.1.ple_norm_key.weight", [hc_dim], &w.ple_norm_key).unwrap();
    store.insert_f32(slot, "blk.1.ple_norm_query.weight", [hc_dim], &w.ple_norm_query).unwrap();
    store.insert_f32(slot, "blk.1.ple_norm_conv.weight", [hc_dim], &w.ple_norm_conv).unwrap();
    // GGUF stores depthwise `ple_conv1d.weight` as 2D `[hc_dim, conv_kernel]`.
    store.insert_f32(slot, "blk.1.ple_conv1d.weight", [hc_dim, ple.conv_kernel], &w.ple_conv1d).unwrap();
    store.insert_f32(slot, "blk.1.indexer.q_proj.weight", [qsa.indexer_heads * qsa.indexer_dim, d], &w.idx_q_proj).unwrap();
    store.insert_f32(slot, "blk.1.indexer.k_proj.weight", [qsa.indexer_dim, d], &w.idx_k_proj).unwrap();
    store.insert_f32(slot, "blk.1.indexer.q_norm.weight", [qsa.indexer_dim], &w.idx_q_norm).unwrap();
    store.insert_f32(slot, "blk.1.indexer.k_norm.weight", [qsa.indexer_dim], &w.idx_k_norm).unwrap();
    store.insert_f32(slot, "blk.1.attn_q.weight", [2 * q_dim, d], &w.attn_q).unwrap();
    store.insert_f32(slot, "blk.1.attn_k.weight", [kv_dim, d], &w.attn_k).unwrap();
    store.insert_f32(slot, "blk.1.attn_v.weight", [kv_dim, d], &w.attn_v).unwrap();
    store.insert_f32(slot, "blk.1.attn_q_norm.weight", [cfg.head_dim], &w.attn_q_norm).unwrap();
    store.insert_f32(slot, "blk.1.attn_k_norm.weight", [cfg.head_dim], &w.attn_k_norm).unwrap();
    store.insert_f32(slot, "blk.1.attn_output.weight", [d, q_dim], &w.attn_out).unwrap();
    // Output HC + LM Head
    store.insert_f32(slot, "output_hc_norm.weight", [hc_dim], &w.out_hc_norm).unwrap();
    store.insert_f32(slot, "output_hc_down.weight", [lr, hc_dim], &w.out_hc_down).unwrap();
    store.insert_f32(slot, "output_hc_up.weight", [hc_dim, lr], &w.out_hc_up).unwrap();
    store.insert_f32(slot, "output.weight", [cfg.vocab_size, d], &w.lm_head).unwrap();

    if cfg.has_mtp_draft {
        // Optional MTP layer `blk.2.*` (reusing layer-1 QSA + MoE + HC structure).
        let m = cfg.trunk_layers;
        store.insert_f32(slot, format!("blk.{m}.nextn.enorm.weight"), [d], &vec![1.0; d]).unwrap();
        store.insert_f32(slot, format!("blk.{m}.nextn.hnorm.weight"), [hc_dim], &vec![1.0; hc_dim]).unwrap();
        store.insert_f32(slot, format!("blk.{m}.nextn.eh_proj.weight"), [d, 2 * d], &det_w(91, d * 2 * d, 0.02)).unwrap();
        store.insert_f32(slot, format!("blk.{m}.nextn.hc_head_norm.weight"), [hc_dim], &w.out_hc_norm).unwrap();
        store.insert_f32(slot, format!("blk.{m}.nextn.hc_head_down.weight"), [lr, hc_dim], &det_w(92, lr * hc_dim, 0.02)).unwrap();
        store.insert_f32(slot, format!("blk.{m}.nextn.hc_head_up.weight"), [hc_dim, lr], &det_w(93, hc_dim * lr, 0.02)).unwrap();
        store.insert_f32(slot, format!("blk.{m}.hc_attn_norm.weight"), [hc_dim], &w.hc_attn_norm[1]).unwrap();
        store.insert_f32(slot, format!("blk.{m}.hc_attn_down_inject.weight"), [lr + hc, hc_dim], &w.hc_attn_di[1]).unwrap();
        store.insert_f32(slot, format!("blk.{m}.hc_attn_up.weight"), [hc_dim, lr], &w.hc_attn_up[1]).unwrap();
        store.insert_f32(slot, format!("blk.{m}.hc_ffn_norm.weight"), [hc_dim], &w.hc_ffn_norm[1]).unwrap();
        store.insert_f32(slot, format!("blk.{m}.hc_ffn_down_inject.weight"), [lr + hc, hc_dim], &w.hc_ffn_di[1]).unwrap();
        store.insert_f32(slot, format!("blk.{m}.hc_ffn_up.weight"), [hc_dim, lr], &w.hc_ffn_up[1]).unwrap();
        store.insert_f32(slot, format!("blk.{m}.indexer.q_proj.weight"), [qsa.indexer_heads * qsa.indexer_dim, d], &w.idx_q_proj).unwrap();
        store.insert_f32(slot, format!("blk.{m}.indexer.k_proj.weight"), [qsa.indexer_dim, d], &w.idx_k_proj).unwrap();
        store.insert_f32(slot, format!("blk.{m}.indexer.q_norm.weight"), [qsa.indexer_dim], &w.idx_q_norm).unwrap();
        store.insert_f32(slot, format!("blk.{m}.indexer.k_norm.weight"), [qsa.indexer_dim], &w.idx_k_norm).unwrap();
        store.insert_f32(slot, format!("blk.{m}.attn_q.weight"), [2 * q_dim, d], &w.attn_q).unwrap();
        store.insert_f32(slot, format!("blk.{m}.attn_k.weight"), [kv_dim, d], &w.attn_k).unwrap();
        store.insert_f32(slot, format!("blk.{m}.attn_v.weight"), [kv_dim, d], &w.attn_v).unwrap();
        store.insert_f32(slot, format!("blk.{m}.attn_q_norm.weight"), [cfg.head_dim], &w.attn_q_norm).unwrap();
        store.insert_f32(slot, format!("blk.{m}.attn_k_norm.weight"), [cfg.head_dim], &w.attn_k_norm).unwrap();
        store.insert_f32(slot, format!("blk.{m}.attn_output.weight"), [d, q_dim], &w.attn_out).unwrap();
        store.insert_f32(slot, format!("blk.{m}.ffn_gate_inp.weight"), [e_cnt, d], &w.moe_router[1]).unwrap();
        store.insert_f32(slot, format!("blk.{m}.ffn_gate_exps.weight"), [e_cnt, hid, d], &w.moe_gate[1]).unwrap();
        store.insert_f32(slot, format!("blk.{m}.ffn_up_exps.weight"), [e_cnt, hid, d], &w.moe_up[1]).unwrap();
        store.insert_f32(slot, format!("blk.{m}.ffn_down_exps.weight"), [e_cnt, d, hid], &w.moe_down[1]).unwrap();
        store.insert_f32(slot, format!("blk.{m}.ffn_gate_shexp.weight"), [sh_hid, d], &w.sh_gate[1]).unwrap();
        store.insert_f32(slot, format!("blk.{m}.ffn_up_shexp.weight"), [sh_hid, d], &w.sh_up[1]).unwrap();
        store.insert_f32(slot, format!("blk.{m}.ffn_down_shexp.weight"), [d, sh_hid], &w.sh_down[1]).unwrap();
        store.insert_f32(slot, format!("blk.{m}.ffn_gate_inp_shexp.weight"), [d], &w.sh_gate_inp[1]).unwrap();
    }

    (store, w)
}

// ============================================================================
// Independent Step-by-Step Pure-Rust F32 Mathematical Reference
// ============================================================================

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}
fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}
fn matvec(w: &[f32], x: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    (0..out_dim)
        .map(|r| {
            w[r * in_dim..(r + 1) * in_dim]
                .iter()
                .zip(x)
                .map(|(a, b)| a * b)
                .sum()
        })
        .collect()
}
fn rms_norm_vec(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ms: f32 = x.iter().map(|v| v * v).sum::<f32>() / (x.len() as f32);
    let inv = 1.0 / (ms + eps).sqrt();
    x.iter().zip(w).map(|(v, wt)| v * inv * wt).collect()
}
fn grouped_rms_ref(x_hc: &[Vec<f32>], w: &[f32], eps: f32) -> Vec<Vec<f32>> {
    let d = x_hc[0].len();
    x_hc.iter()
        .enumerate()
        .map(|(s, row)| rms_norm_vec(row, &w[s * d..(s + 1) * d], eps))
        .collect()
}
fn hc_mix_ref(
    res_hc: &[Vec<f32>],
    norm_w: &[f32],
    di_w: &[f32],
    up_w: &[f32],
    lr: usize,
    eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    let hc = res_hc.len();
    let d = res_hc[0].len();
    let hc_dim = hc * d;
    let inv_hc = 1.0 / (hc as f32);
    let xn = grouped_rms_ref(res_hc, norm_w, eps);
    let flat: Vec<f32> = xn.iter().flat_map(|v| v.iter().copied()).collect();
    let lo_inj: Vec<f32> = matvec(di_w, &flat, lr + hc, hc_dim)
        .into_iter()
        .map(|v| v * inv_hc)
        .collect();
    let lo: Vec<f32> = lo_inj[..lr].iter().map(|&v| silu(v)).collect();
    let inj = lo_inj[lr..].to_vec();
    let gate = matvec(up_w, &lo, hc_dim, lr);
    let mut mixed = vec![0.0_f32; d];
    for s in 0..hc {
        for c in 0..d {
            mixed[c] += xn[s][c] * sigmoid(gate[s * d + c]) * inv_hc;
        }
    }
    (mixed, inj)
}
fn hc_combine_ref(res_hc: &mut [Vec<f32>], blk_out: &[f32], inj: &[f32]) {
    for (s, stream) in res_hc.iter_mut().enumerate() {
        let g = 2.0 * sigmoid(inj[s]);
        for (dst, &v) in stream.iter_mut().zip(blk_out) {
            *dst += v * g;
        }
    }
}
fn rope_neox_ref(v: &mut [f32], pos: usize, rot_dim: usize, theta: f32) {
    let half = rot_dim / 2;
    let th = f64::from(theta);
    for i in 0..half {
        let freq = 1.0 / th.powf((2 * i) as f64 / (rot_dim as f64));
        let ang = (pos as f64) * freq;
        let (c, s) = (ang.cos() as f32, ang.sin() as f32);
        let (x0, x1) = (v[i], v[half + i]);
        v[i] = x0 * c - x1 * s;
        v[half + i] = x0 * s + x1 * c;
    }
}
fn moe_ref(cfg: &Qwen4Config, w: &TinyQwen4Weights, layer: usize, x: &[f32]) -> Vec<f32> {
    let (e_cnt, top_k, d, hid, sh_hid) = (
        cfg.num_experts,
        cfg.num_experts_per_tok,
        cfg.hidden_size,
        cfg.moe_intermediate_size,
        cfg.shared_expert_intermediate_size,
    );
    let logits = matvec(&w.moe_router[layer], x, e_cnt, d);
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = logits.iter().map(|l| (l - max_l).exp()).collect();
    let psum: f32 = probs.iter().sum();
    for p in &mut probs {
        *p /= psum;
    }
    let mut ord: Vec<usize> = (0..e_cnt).collect();
    ord.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then_with(|| a.cmp(&b)));
    let chosen: Vec<(usize, f32)> = ord.into_iter().take(top_k).map(|e| (e, probs[e])).collect();
    let csum: f32 = chosen.iter().map(|(_, p)| *p).sum();
    let mut out = vec![0.0_f32; d];
    for (e, pw) in chosen {
        let wt = pw / csum;
        let g = matvec(&w.moe_gate[layer][e * hid * d..(e + 1) * hid * d], x, hid, d);
        let u = matvec(&w.moe_up[layer][e * hid * d..(e + 1) * hid * d], x, hid, d);
        let act: Vec<f32> = g.iter().zip(&u).map(|(&gv, &uv)| silu(gv) * uv).collect();
        let dn = matvec(&w.moe_down[layer][e * d * hid..(e + 1) * d * hid], &act, d, hid);
        for (dst, &v) in out.iter_mut().zip(&dn) {
            *dst += wt * v;
        }
    }
    // Shared expert with sigmoid scalar gate.
    let sg = matvec(&w.sh_gate[layer], x, sh_hid, d);
    let su = matvec(&w.sh_up[layer], x, sh_hid, d);
    let sact: Vec<f32> = sg.iter().zip(&su).map(|(&gv, &uv)| silu(gv) * uv).collect();
    let sdn = matvec(&w.sh_down[layer], &sact, d, sh_hid);
    let sgate = sigmoid(w.sh_gate_inp[layer].iter().zip(x).map(|(a, b)| a * b).sum());
    for (dst, &v) in out.iter_mut().zip(&sdn) {
        *dst += v * sgate;
    }
    out
}

/// Independent pure-Rust F32 reference over the full token sequence `seq`, returning logits for
/// EVERY position `[seq.len()][vocab_size]`.
fn reference_qwen4_full_logits(cfg: &Qwen4Config, w: &TinyQwen4Weights, seq: &[u32]) -> Vec<Vec<f32>> {
    let d = cfg.hidden_size;
    let hc = cfg.hc_count;
    let hc_dim = hc * d;
    let lr = cfg.hc_lowrank;
    let eps = cfg.rms_norm_eps;
    let ple = cfg.ple.as_ref().unwrap();
    let qsa = cfg.qsa.as_ref().unwrap();
    let (hk, hv, gd) = (cfg.delta_net_k_heads, cfg.delta_net_v_heads, cfg.delta_net_head_dim);
    let (key_dim, val_dim) = (hk * gd, hv * gd);
    let qkv_dim = 2 * key_dim + val_dim;

    // Persistent recurrent / KV / QSA states across sequence positions.
    let mut gdn_conv_hist: Vec<Vec<f32>> = vec![vec![0.0; qkv_dim]; cfg.conv_kernel - 1];
    let mut gdn_state = vec![vec![0.0_f32; gd * gd]; hv]; // [v_head][k_dim * v_dim]
    let ple_keep = (ple.conv_kernel - 1) * ple.effective_dilation();
    let mut ple_conv_hist: Vec<Vec<f32>> = vec![vec![0.0; hc_dim]; ple_keep];
    let mut qsa_kc: Vec<Vec<f32>> = Vec::new();
    let mut qsa_pk: Vec<Vec<f32>> = Vec::new();
    let mut kv_k: Vec<Vec<Vec<f32>>> = Vec::new(); // [pos][kv_head][head_dim]
    let mut kv_v: Vec<Vec<Vec<f32>>> = Vec::new();

    let mut all_logits = Vec::with_capacity(seq.len());
    for (pos, &tok) in seq.iter().enumerate() {
        let emb = w.token_embd[(tok as usize) * d..(tok as usize + 1) * d].to_vec();
        let mut res_hc: Vec<Vec<f32>> = (0..hc).map(|_| emb.clone()).collect();

        // ---------------- Layer 0: HC + GDN (sigmoid gate) + HC + MoE ----------------
        let (a0_in, a0_inj) = hc_mix_ref(&res_hc, &w.hc_attn_norm[0], &w.hc_attn_di[0], &w.hc_attn_up[0], lr, eps);
        let qkvz = matvec(&w.gdn_qkv_gate, &a0_in, qkv_dim + val_dim, d);
        let raw_qkv = qkvz[..qkv_dim].to_vec();
        let z = &qkvz[qkv_dim..];
        let ba = matvec(&w.gdn_ba, &a0_in, 2 * hv, d);
        let beta: Vec<f32> = ba[..hv].iter().map(|&x| sigmoid(x)).collect();
        let gate: Vec<f32> = (0..hv)
            .map(|h| w.gdn_a[h] * softplus(ba[hv + h] + w.gdn_dt_bias[h]))
            .collect();
        // Causal depthwise Conv1d + SiLU on raw_qkv.
        let mut conv_in = gdn_conv_hist.clone();
        conv_in.push(raw_qkv);
        let mut qkv_act = vec![0.0_f32; qkv_dim];
        for ch in 0..qkv_dim {
            let mut acc = 0.0_f32;
            for k in 0..cfg.conv_kernel {
                acc += conv_in[k][ch] * w.gdn_conv[ch * cfg.conv_kernel + k];
            }
            qkv_act[ch] = silu(acc);
        }
        gdn_conv_hist = conv_in[1..].to_vec();
        // L2-norm Q/K per head + scale Q by 1/sqrt(gd) + DeltaNet recurrence.
        let mut gdn_y = vec![0.0_f32; val_dim];
        for h in 0..hv {
            let qh_raw = &qkv_act[h * gd..(h + 1) * gd];
            let kh_raw = &qkv_act[key_dim + h * gd..key_dim + (h + 1) * gd];
            let vh = &qkv_act[2 * key_dim + h * gd..2 * key_dim + (h + 1) * gd];
            let qn = (qh_raw.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
            let kn = (kh_raw.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
            let q_scale = 1.0 / (gd as f32).sqrt();
            let qh: Vec<f32> = qh_raw.iter().map(|v| (v / qn) * q_scale).collect();
            let kh: Vec<f32> = kh_raw.iter().map(|v| v / kn).collect();
            let decay = gate[h].exp();
            let st = &mut gdn_state[h];
            for v in st.iter_mut() {
                *v *= decay;
            }
            // kv_mem[j] = sum_i S[i, j] * k[i]
            let mut kv_mem = vec![0.0_f32; gd];
            for i in 0..gd {
                for j in 0..gd {
                    kv_mem[j] += st[i * gd + j] * kh[i];
                }
            }
            for i in 0..gd {
                for j in 0..gd {
                    st[i * gd + j] += kh[i] * ((vh[j] - kv_mem[j]) * beta[h]);
                }
            }
            let mut yh = vec![0.0_f32; gd];
            for i in 0..gd {
                for j in 0..gd {
                    yh[j] += st[i * gd + j] * qh[i];
                }
            }
            let yh_norm = rms_norm_vec(&yh, &w.gdn_norm, eps);
            for j in 0..gd {
                // Qwen4 uses sigmoid(z)!
                gdn_y[h * gd + j] = yh_norm[j] * sigmoid(z[h * gd + j]);
            }
        }
        let a0_out = matvec(&w.gdn_out, &gdn_y, d, val_dim);
        hc_combine_ref(&mut res_hc, &a0_out, &a0_inj);
        let (f0_in, f0_inj) = hc_mix_ref(&res_hc, &w.hc_ffn_norm[0], &w.hc_ffn_di[0], &w.hc_ffn_up[0], lr, eps);
        let f0_out = moe_ref(cfg, w, 0, &f0_in);
        hc_combine_ref(&mut res_hc, &f0_out, &f0_inj);

        // ---------------- Layer 1: PLE + HC + QSA Sparse Attn + HC + MoE ----------------
        let rows = ple_ngram_hash_exact_u64(
            &seq[..=pos],
            ple.ngram_size,
            ple.heads_per_ngram,
            ple.eos_token_id,
            &ple.layer_multipliers,
            &ple.head_offsets,
            &ple.head_vocab_sizes,
        );
        let mut ple_emb = Vec::with_capacity(ple.num_heads() * ple.embd_dim);
        for &r in &rows {
            for &v in &w.ple_table[r * ple.embd_dim..(r + 1) * ple.embd_dim] {
                ple_emb.push(v * w.ple_scale);
            }
        }
        let ple_k_raw = matvec(&w.ple_key, &ple_emb, hc_dim, ple_emb.len());
        let ple_k_streams: Vec<Vec<f32>> = (0..hc).map(|s| ple_k_raw[s * d..(s + 1) * d].to_vec()).collect();
        let ple_v = matvec(&w.ple_value, &ple_emb, d, ple_emb.len());
        let ple_k = grouped_rms_ref(&ple_k_streams, &w.ple_norm_key, eps);
        let ple_q = grouped_rms_ref(&res_hc, &w.ple_norm_query, eps);
        let mut ple_gated = vec![vec![0.0_f32; d]; hc];
        for s in 0..hc {
            let dot: f32 = ple_k[s].iter().zip(&ple_q[s]).map(|(a, b)| a * b).sum();
            let sc = dot / (d as f32).sqrt();
            let g = sigmoid(sc.signum() * sc.abs().max(1e-6).sqrt());
            for c in 0..d {
                ple_gated[s][c] = ple_v[c] * g;
            }
        }
        let ple_normed = grouped_rms_ref(&ple_gated, &w.ple_norm_conv, eps);
        let ple_flat: Vec<f32> = ple_normed.iter().flat_map(|v| v.iter().copied()).collect();
        let mut pconv_in = ple_conv_hist.clone();
        pconv_in.push(ple_flat);
        let dil = ple.effective_dilation();
        let mut ple_conv_out = vec![0.0_f32; hc_dim];
        for ch in 0..hc_dim {
            let mut acc = 0.0_f32;
            for k in 0..ple.conv_kernel {
                acc += pconv_in[k * dil][ch] * w.ple_conv1d[ch * ple.conv_kernel + k];
            }
            ple_conv_out[ch] = silu(acc);
        }
        ple_conv_hist = pconv_in[1..].to_vec();
        for s in 0..hc {
            for c in 0..d {
                res_hc[s][c] += ple_gated[s][c] + ple_conv_out[s * d + c];
            }
        }

        // QSA sparse attention
        let (a1_in, a1_inj) = hc_mix_ref(&res_hc, &w.hc_attn_norm[1], &w.hc_attn_di[1], &w.hc_attn_up[1], lr, eps);
        let iq_raw = matvec(&w.idx_q_proj, &a1_in, qsa.indexer_heads * qsa.indexer_dim, d);
        let mut iq_heads = Vec::with_capacity(qsa.indexer_heads);
        for ih in 0..qsa.indexer_heads {
            let mut v = rms_norm_vec(&iq_raw[ih * qsa.indexer_dim..(ih + 1) * qsa.indexer_dim], &w.idx_q_norm, eps);
            rope_neox_ref(&mut v, pos, qsa.rotary_dim, cfg.rope_theta);
            iq_heads.push(v);
        }
        let ik_raw = matvec(&w.idx_k_proj, &a1_in, qsa.indexer_dim, d);
        qsa_kc.push(ik_raw);
        if (pos + 1).is_multiple_of(qsa.kpool) {
            let p = pos / qsa.kpool;
            let start = p * qsa.kpool;
            let mut mean = vec![0.0_f32; qsa.indexer_dim];
            for j in 0..qsa.kpool {
                for c in 0..qsa.indexer_dim {
                    mean[c] += qsa_kc[start + j][c] / (qsa.kpool as f32);
                }
            }
            let mut normed = rms_norm_vec(&mean, &w.idx_k_norm, eps);
            rope_neox_ref(&mut normed, start, qsa.rotary_dim, cfg.rope_theta);
            qsa_pk.push(normed);
        }
        let vis_pools = (pos + 1) / qsa.kpool;
        let mut mask = vec![f32::NEG_INFINITY; pos + 1];
        if vis_pools > 0 {
            let inv_sd = 1.0 / (qsa.indexer_dim as f32).sqrt();
            let mut scores: Vec<(usize, f32)> = (0..vis_pools)
                .map(|p| {
                    let mut sc = 0.0_f32;
                    for qh in &iq_heads {
                        let dot: f32 = qh.iter().zip(&qsa_pk[p]).map(|(a, b)| a * b).sum();
                        if dot > 0.0 {
                            sc += dot * inv_sd;
                        }
                    }
                    (p, sc)
                })
                .collect();
            scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for &(p, _) in scores.iter().take(qsa.top_k_blocks()) {
                for j in 0..qsa.kpool {
                    mask[p * qsa.kpool + j] = 0.0;
                }
            }
        }
        for k in 0..((pos + 1) % qsa.kpool) {
            mask[pos - k] = 0.0;
        }

        // Gated full attention with QSA additive mask.
        let qg = matvec(&w.attn_q, &a1_in, 2 * cfg.heads * cfg.head_dim, d);
        let k_raw = matvec(&w.attn_k, &a1_in, cfg.kv_heads * cfg.head_dim, d);
        let v_raw = matvec(&w.attn_v, &a1_in, cfg.kv_heads * cfg.head_dim, d);
        let mut cur_k = Vec::with_capacity(cfg.kv_heads);
        let mut cur_v = Vec::with_capacity(cfg.kv_heads);
        for h in 0..cfg.kv_heads {
            let mut kh = rms_norm_vec(&k_raw[h * cfg.head_dim..(h + 1) * cfg.head_dim], &w.attn_k_norm, eps);
            rope_neox_ref(&mut kh, pos, cfg.partial_rotary_dim, cfg.rope_theta);
            cur_k.push(kh);
            cur_v.push(v_raw[h * cfg.head_dim..(h + 1) * cfg.head_dim].to_vec());
        }
        kv_k.push(cur_k);
        kv_v.push(cur_v);

        let scale = 1.0 / (cfg.head_dim as f32).sqrt();
        let mut attn_cat = Vec::with_capacity(cfg.heads * cfg.head_dim);
        for h in 0..cfg.heads {
            let base = h * 2 * cfg.head_dim;
            let mut qh = rms_norm_vec(&qg[base..base + cfg.head_dim], &w.attn_q_norm, eps);
            rope_neox_ref(&mut qh, pos, cfg.partial_rotary_dim, cfg.rope_theta);
            let gh = &qg[base + cfg.head_dim..base + 2 * cfg.head_dim];
            let kvh = h / (cfg.heads / cfg.kv_heads);
            let mut logits = vec![0.0_f32; pos + 1];
            for kp in 0..=pos {
                let dot: f32 = qh.iter().zip(&kv_k[kp][kvh]).map(|(a, b)| a * b).sum();
                logits[kp] = dot * scale + mask[kp];
            }
            let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut exps: Vec<f32> = logits.iter().map(|l| (l - max_l).exp()).collect();
            let esum: f32 = exps.iter().sum();
            for e in &mut exps {
                *e /= esum;
            }
            for c in 0..cfg.head_dim {
                let yv: f32 = (0..=pos).map(|kp| exps[kp] * kv_v[kp][kvh][c]).sum();
                attn_cat.push(yv * sigmoid(gh[c]));
            }
        }
        let a1_out = matvec(&w.attn_out, &attn_cat, d, cfg.heads * cfg.head_dim);
        hc_combine_ref(&mut res_hc, &a1_out, &a1_inj);
        let (f1_in, f1_inj) = hc_mix_ref(&res_hc, &w.hc_ffn_norm[1], &w.hc_ffn_di[1], &w.hc_ffn_up[1], lr, eps);
        let f1_out = moe_ref(cfg, w, 1, &f1_in);
        hc_combine_ref(&mut res_hc, &f1_out, &f1_inj);

        // ---------------- Output HC head + LM Head ----------------
        let xn_head = grouped_rms_ref(&res_hc, &w.out_hc_norm, eps);
        let flat_h: Vec<f32> = xn_head.iter().flat_map(|v| v.iter().copied()).collect();
        let inv_hc = 1.0 / (hc as f32);
        let lo_h: Vec<f32> = matvec(&w.out_hc_down, &flat_h, lr, hc_dim)
            .into_iter()
            .map(|v| silu(v * inv_hc))
            .collect();
        let gate_h = matvec(&w.out_hc_up, &lo_h, hc_dim, lr);
        let mut h_head = vec![0.0_f32; d];
        for s in 0..hc {
            for c in 0..d {
                h_head[c] += xn_head[s][c] * sigmoid(gate_h[s * d + c]) * inv_hc;
            }
        }
        all_logits.push(matvec(&w.lm_head, &h_head, cfg.vocab_size, d));
    }
    all_logits
}

fn greedy_argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i as u32)
        .unwrap()
}

// ============================================================================
// Tests
// ============================================================================

fn open_cpu_session(store: Arc<CheckpointWeightStore>) -> AuthorSession {
    let engine = Engine::cpu(SmArch::Sm120);
    let budget = HardwareBudget {
        usable_vram_bytes: 1024 * 1024 * 1024,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 1.0,
    };
    let spec = RequestSpec::new(1, OperationId::new("strassen-llm-test", "m4-qwen4"), budget);
    let mut session = AuthorSession::new(engine, spec);
    session.rebind_weights(store);
    session
}

#[test]
fn qwen4_moe_prefill_and_decode_match_independent_f32_reference() {
    let cfg = tiny_qwen4_config(false);
    let (store, weights) = populate_qwen4_store(&cfg);
    let mut session = open_cpu_session(Arc::clone(&store));
    let mut host = SessionRequestHost::new(&mut session)
        .with_resolver(store.as_ref())
        .with_slot_config("qwen4", &cfg)
        .unwrap()
        .with_tokenizer("qwen4", make_tokenizer());

    // 5 prompt tokens trigger:
    // - GDN sigmoid recurrence over 5 steps (layer 0)
    // - PLE host-resident table gather + signed-sqrt gate + dilated conv (keep=2) (layer 1)
    // - QSA pool completion (pools 0 & 1) + sparse top_k_blocks=1 pruning at token 4 (layer 1)
    // - HC multi-stream mix/combine + packed-3D MoE + sigmoid-gated shared expert
    let prompt = vec![2u32, 3, 4, 5, 6];
    let opts = GenerateOptions {
        sampling: Sampling::Greedy,
        max_tokens: 3,
        ..GenerateOptions::default()
    };
    let generated = with_request(&mut host, |req| {
        block_on(user_pkg::run_generate_ids(req, &prompt, &opts))
    })
    .expect("Qwen4 MoE CPU prefill + decode must succeed");

    // Step through the independent F32 mathematical reference greedily for 3 tokens.
    let mut ref_seq = prompt.clone();
    let mut ref_gen = Vec::new();
    for _ in 0..3 {
        let all_logits = reference_qwen4_full_logits(&cfg, &weights, &ref_seq);
        let next_tok = greedy_argmax(all_logits.last().unwrap());
        ref_gen.push(next_tok);
        ref_seq.push(next_tok);
    }

    assert_eq!(
        generated.tokens, ref_gen,
        "native Strassen Qwen4-MoE greedy tokens must match independent F32 reference"
    );
}

#[test]
fn qwen4_moe_fork_isolation_and_prefix_reuse_match_fresh_oracle() {
    let cfg = tiny_qwen4_config(false);
    let (store, _weights) = populate_qwen4_store(&cfg);
    let mut session = open_cpu_session(Arc::clone(&store));
    let mut host = SessionRequestHost::new(&mut session)
        .with_resolver(store.as_ref())
        .with_slot_config("qwen4", &cfg)
        .unwrap()
        .with_tokenizer("qwen4", make_tokenizer());

    let prefix = [2u32, 3, 4, 5, 6];
    let branch_a = [7u32, 8];
    let branch_b = [9u32, 10];
    let (child_out, fresh_out, reused_out) = with_request(&mut host, |req| {
        block_on(user_pkg::run_fork_and_prefix_reuse(
            req, &prefix, &branch_a, &branch_b,
        ))
    })
    .expect("Qwen4 fork isolation + prefix cache reuse must succeed");

    assert_eq!(
        child_out.tokens, fresh_out.tokens,
        "forked Qwen4 session (QSA + PLE + GDN + KV) must be isolated from parent branch A"
    );
    assert_eq!(
        reused_out.tokens, fresh_out.tokens,
        "prefix-cached Qwen4 session must match fresh uncached generation token-for-token"
    );
    assert!(
        reused_out.usage.cached >= prefix.len() as u32,
        "expected prefix cache hit >= {}, got {}",
        prefix.len(),
        reused_out.usage.cached
    );
}

#[test]
fn qwen4_moe_headless_encode_text_and_mtp_draft_match_greedy_target() {
    let cfg = tiny_qwen4_config(true);
    let (store, _weights) = populate_qwen4_store(&cfg);
    let mut session = open_cpu_session(Arc::clone(&store));
    let mut host = SessionRequestHost::new(&mut session)
        .with_resolver(store.as_ref())
        .with_slot_config("qwen4", &cfg)
        .unwrap()
        .with_tokenizer("qwen4", make_tokenizer())
        .with_speculative_vram_headroom_bytes(Some(4 << 30));

    // 1. Headless `encode_text` exposes `[1, T, d]` HC stream-mean block taps and final norm
    //    (packed with `LayerPack::Concat` -> `[1, 5, 32]`).
    let (h_shape, l_shapes, h_vals) = with_request(&mut host, |req| {
        block_on(user_pkg::run_headless_encode(req, "alpha beta gamma delta epsilon"))
    })
    .expect("Qwen4 headless encode_text succeeds");
    assert_eq!(h_shape, vec![1, 5, 32]);
    assert_eq!(l_shapes, vec![vec![1, 5, 16], vec![1, 5, 16]]);
    assert!(h_vals.iter().all(|v| v.is_finite()));

    // 2. Optional `ShiftedOwnKv` MTP speculative decode (`DraftPolicy::Force(2)`) produces
    //    bit-identical tokens to `DraftPolicy::Off`.
    let prompt = vec![2u32, 3, 4, 5, 6];
    let opts_off = GenerateOptions {
        sampling: Sampling::Greedy,
        max_tokens: 4,
        draft: DraftPolicy::Off,
        ..GenerateOptions::default()
    };
    let opts_mtp = GenerateOptions {
        sampling: Sampling::Greedy,
        max_tokens: 4,
        draft: DraftPolicy::Force(2),
        ..GenerateOptions::default()
    };
    let opts_auto = GenerateOptions {
        draft: DraftPolicy::Auto,
        ..opts_off.clone()
    };
    let (off_out, mtp_out, auto_out) = with_request(&mut host, |req| {
        let a = block_on(user_pkg::run_generate_ids(req, &prompt, &opts_off))?;
        let b = block_on(user_pkg::run_generate_ids(req, &prompt, &opts_mtp))?;
        let c = block_on(user_pkg::run_generate_ids(req, &prompt, &opts_auto))?;
        Ok::<_, strassen::author::AuthorError>((a, b, c))
    })
    .expect("Qwen4 ShiftedOwnKv MTP speculative decode succeeds");
    assert_eq!(off_out.tokens, mtp_out.tokens);
    assert_eq!(auto_out.tokens, off_out.tokens);
    for out in [&mtp_out, &auto_out] {
        assert!(out.usage.drafted > 0, "a model with a draft head drafts");
    }

    // 3. The head drafts with its own final mix, not with the model's.
    let (store, _) = populate_qwen4_store(&cfg);
    let hc_dim = cfg.hc_count * cfg.hidden_size;
    store.insert_f32("qwen4", "blk.2.nextn.hc_head_norm.weight", [hc_dim], &vec![f32::NAN; hc_dim]).unwrap();
    let mut session = open_cpu_session(Arc::clone(&store));
    let mut host = SessionRequestHost::new(&mut session)
        .with_resolver(store.as_ref())
        .with_slot_config("qwen4", &cfg)
        .unwrap()
        .with_tokenizer("qwen4", make_tokenizer())
        .with_speculative_vram_headroom_bytes(Some(4 << 30));
    let broken = with_request(&mut host, |req| block_on(user_pkg::run_generate_ids(req, &prompt, &opts_mtp)));
    assert!(broken.is_err(), "{:?}", broken.map(|out| out.tokens));
}

#[test]
fn qwen4_forward_refuses_undeclared_ple_or_indexer_weights() {
    let full_cfg = tiny_qwen4_config(false);
    let (store, _) = populate_qwen4_store(&full_cfg);
    let prompt = vec![2u32, 3, 4];
    let opts = GenerateOptions {
        sampling: Sampling::Greedy,
        max_tokens: 1,
        ..GenerateOptions::default()
    };

    // 1. Weights have PLE table + blk.1.ple_* while config drops `ple` -> fails loudly.
    let mut no_ple = full_cfg.clone();
    no_ple.ple = None;
    let mut session = open_cpu_session(Arc::clone(&store));
    let mut host = SessionRequestHost::new(&mut session)
        .with_resolver(store.as_ref())
        .with_slot_config("qwen4", &no_ple)
        .unwrap()
        .with_tokenizer("qwen4", make_tokenizer());
    let err = with_request(&mut host, |req| block_on(user_pkg::run_generate_ids(req, &prompt, &opts)))
        .expect_err("must refuse undeclared PLE weights")
        .to_string();
    assert!(err.contains("per-layer embedding") || err.contains("ple"), "got: {err}");

    // 2. Weights have blk.1.indexer.* while config drops `qsa` -> fails loudly.
    let mut no_qsa = full_cfg.clone();
    no_qsa.qsa = None;
    let mut session = open_cpu_session(Arc::clone(&store));
    let mut host = SessionRequestHost::new(&mut session)
        .with_resolver(store.as_ref())
        .with_slot_config("qwen4", &no_qsa)
        .unwrap()
        .with_tokenizer("qwen4", make_tokenizer());
    let err = with_request(&mut host, |req| block_on(user_pkg::run_generate_ids(req, &prompt, &opts)))
        .expect_err("must refuse undeclared QSA indexer weights")
        .to_string();
    assert!(err.contains("indexer") && err.contains("qsa"), "got: {err}");

    // 3. Weights have PLE table while `ple.layers` is empty -> fails loudly (P1-6).
    let mut empty_ple_layers = full_cfg.clone();
    empty_ple_layers.ple.as_mut().unwrap().layers.clear();
    let mut session = open_cpu_session(Arc::clone(&store));
    let mut host = SessionRequestHost::new(&mut session)
        .with_resolver(store.as_ref())
        .with_slot_config("qwen4", &empty_ple_layers)
        .unwrap()
        .with_tokenizer("qwen4", make_tokenizer());
    let err = with_request(&mut host, |req| block_on(user_pkg::run_generate_ids(req, &prompt, &opts)))
        .expect_err("must refuse empty ple.layers when PLE table exists")
        .to_string();
    assert!(err.contains("empty layers") || err.contains("ple"), "got: {err}");

    // 4. Partial PLE weights (`ple_value.weight` without `ple_key.weight`) -> fails loudly (P1-6).
    let (partial_ple_store, _) = populate_qwen4_store(&full_cfg);
    assert!(partial_ple_store.remove_override("qwen4", "blk.1.ple_key.weight"));
    let mut session = open_cpu_session(Arc::clone(&partial_ple_store));
    let mut host = SessionRequestHost::new(&mut session)
        .with_resolver(partial_ple_store.as_ref())
        .with_slot_config("qwen4", &full_cfg)
        .unwrap()
        .with_tokenizer("qwen4", make_tokenizer());
    let err = with_request(&mut host, |req| block_on(user_pkg::run_generate_ids(req, &prompt, &opts)))
        .expect_err("must refuse partial PLE weights")
        .to_string();
    assert!(err.contains("partial") && err.contains("ple_key.weight"), "got: {err}");

    // 5. Partial QSA indexer weights (`indexer.q_proj.weight` without `indexer.k_proj.weight`) -> fails loudly (P1-6).
    let (partial_idx_store, _) = populate_qwen4_store(&full_cfg);
    assert!(partial_idx_store.remove_override("qwen4", "blk.1.indexer.k_proj.weight"));
    let mut session = open_cpu_session(Arc::clone(&partial_idx_store));
    let mut host = SessionRequestHost::new(&mut session)
        .with_resolver(partial_idx_store.as_ref())
        .with_slot_config("qwen4", &full_cfg)
        .unwrap()
        .with_tokenizer("qwen4", make_tokenizer());
    let err = with_request(&mut host, |req| block_on(user_pkg::run_generate_ids(req, &prompt, &opts)))
        .expect_err("must refuse partial QSA indexer weights")
        .to_string();
    assert!(err.contains("partial") && err.contains("indexer"), "got: {err}");

    // 6. Single-stream (`hc_count = 1`) with PLE declared/present must NOT silently drop PLE (P1-6).
    let mut no_hc_ple = full_cfg;
    no_hc_ple.hc_count = 1;
    let mut session = open_cpu_session(Arc::clone(&store));
    let mut host = SessionRequestHost::new(&mut session)
        .with_resolver(store.as_ref())
        .with_slot_config("qwen4", &no_hc_ple)
        .unwrap()
        .with_tokenizer("qwen4", make_tokenizer());
    let err = with_request(&mut host, |req| block_on(user_pkg::run_generate_ids(req, &prompt, &opts)))
        .expect_err("must refuse PLE in !has_hc() branch instead of dropping it")
        .to_string();
    assert!(err.contains("hc_count > 1"), "got: {err}");
}

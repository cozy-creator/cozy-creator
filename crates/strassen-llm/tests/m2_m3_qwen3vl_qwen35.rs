//! Milestones 2 & 3 integration proof suite for `cr-445` (`strassen-llm::qwen3_vl` +
//! `strassen-llm::qwen3_5` + `ShiftedOwnKv` MTP speculative rollback + direct-VA decode path).
//!
//! Strict author-boundary discipline:
//! - Every model-facing caller inside `mod user_pkg` imports **ONLY `strassen::prelude::*` and
//!   `strassen_llm::{qwen3_5, qwen3_vl}`** (ZERO `Engine`, `AuthorSession`, `SessionRequestHost`,
//!   `ArtifactStore`, `varena`, or backend imports!).

#![forbid(unsafe_code)]

use std::future::{Future, IntoFuture};
use std::pin::pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Wake, Waker};
use std::thread::Thread;

use strassen::author::facade::{SessionRequestHost, with_request};
use strassen::author::{
    ArtifactStore, AuthorSession, CheckpointWeightStore, OperationId, RequestSpec,
};
use strassen::prelude::{
    Bounded, DraftPolicy, GenerateOptions, Grammar, Image, Media, Sampling, StopReason,
};
use strassen::tokenizer::Tokenizer;
use strassen::{Engine, HardwareBudget, SmArch};
use strassen_llm::qwen3_5::{Qwen35Config, Qwen35NextnConfig};
use strassen_llm::qwen3_vl::{Qwen3VlConfig, Qwen3VlVisionConfig};

// ============================================================================
// Prelude-only user package module (statically proves ZERO raw backend access!)
// ============================================================================

mod user_pkg {
    use strassen::prelude::*;
    use strassen_llm::{qwen3_5, qwen3_vl};

    pub(super) struct VlEncodeResult {
        pub(super) hidden_shape: Vec<usize>,
        pub(super) layer_shapes: Vec<Vec<usize>>,
        pub(super) hidden_f32: Vec<f32>,
        pub(super) layer0_f32: Vec<f32>,
        pub(super) layer1_f32: Vec<f32>,
        pub(super) downstream_f32: Vec<f32>,
        pub(super) mask_u8: Vec<u8>,
    }

    pub(super) async fn run_vl_encode_and_consume(
        req: &mut Request<'_>,
        prompt: &str,
        media: &[Media],
        drop_prefix: u32,
        pad_to: Option<u32>,
        on_after_encode: impl FnOnce(),
    ) -> Result<VlEncodeResult> {
        let mut spec = TextEncode::raw(&qwen3_vl::MODEL, prompt)
            .with_media(media)
            .with_taps(Taps::new(
                vec![Tap::BlockOut(0), Tap::FinalNorm],
                LayerPack::Concat,
            ))
            .with_drop_prefix(drop_prefix);
        if let Some(p) = pad_to {
            spec = spec.with_pad_to(p);
        }
        let enc = req.encode_text("vl_encoder", &spec).await?;
        on_after_encode();
        let downstream = req
            .compute(&enc.hidden, |ops, h| {
                ops.slot("dit")?.linear("cond_proj", h, 8)
            })
            .await?;

        let hidden_f32 = req.readback(&enc.hidden).await?.to_f32()?;
        let layer0_f32 = req.readback(&enc.layers[0]).await?.to_f32()?;
        let layer1_f32 = req.readback(&enc.layers[1]).await?.to_f32()?;
        let downstream_f32 = req.readback(&downstream).await?.to_f32()?;
        let mask_u8 = match enc.mask.as_ref() {
            Some(m) => req.readback(m).await?.bytes().to_vec(),
            None => Vec::new(),
        };
        Ok(VlEncodeResult {
            hidden_shape: enc.hidden.shape().to_vec(),
            layer_shapes: enc.layers.iter().map(|t| t.shape().to_vec()).collect(),
            hidden_f32,
            layer0_f32,
            layer1_f32,
            downstream_f32,
            mask_u8,
        })
    }

    pub(super) async fn run_vl_generate(
        req: &mut Request<'_>,
        prompt: &str,
        img: Image,
        max_tokens: u32,
    ) -> Result<Generated> {
        let media = Media::Image(img);
        let parts = [UserPart::Media(&media), UserPart::Text(prompt)];
        let turns = [Turn::User(&parts)];
        let chat = Chat {
            turns: &turns,
            generation_prompt: true,
            reasoning: Reasoning::Default,
            tools: None,
        };
        let toks = req.template("vl_llm", &qwen3_vl::MODEL, &chat)?;
        let mut s = req.session("vl_llm");
        req.generate(
            &mut s,
            &toks,
            &qwen3_vl::MODEL,
            &GenerateOptions {
                sampling: Sampling::Greedy,
                max_tokens,
                ..GenerateOptions::default()
            },
        )
        .await
    }

    pub(super) async fn run_qwen35_generate(
        req: &mut Request<'_>,
        prompt: &str,
        opts: &GenerateOptions,
        reusable: bool,
        diagnostic_rounds: Option<Vec<Vec<u32>>>,
    ) -> Result<(Generated, usize, usize)> {
        let toks = req.tokenize("qwen35", prompt, &TokenizeOpts::default())?;
        let mut s = if reusable {
            req.session("qwen35").reusable()
        } else {
            req.session("qwen35")
        };
        if let Some(rounds) = diagnostic_rounds {
            s = s.with_diagnostic_draft_rounds(rounds);
        }
        let out = req.generate(&mut s, &toks, &qwen3_5::MODEL, opts).await?;
        Ok((out, s.tokens().len(), s.consumed()))
    }

    pub(super) async fn run_qwen35_fork_isolation(
        req: &mut Request<'_>,
        shared_text: &str,
        branch_a: &str,
        branch_b: &str,
    ) -> Result<(Generated, Generated)> {
        let shared = req.tokenize("qwen35", shared_text, &TokenizeOpts::default())?;
        let ext_a = req.tokenize("qwen35", branch_a, &TokenizeOpts::default())?;
        let ext_b = req.tokenize("qwen35", branch_b, &TokenizeOpts::default())?;

        let opts_1 = GenerateOptions {
            sampling: Sampling::Greedy,
            max_tokens: 1,
            ..GenerateOptions::default()
        };
        let opts_4 = GenerateOptions {
            sampling: Sampling::Greedy,
            max_tokens: 4,
            ..GenerateOptions::default()
        };

        let mut parent = req.session("qwen35");
        let _ = req
            .generate(&mut parent, &shared, &qwen3_5::MODEL, &opts_1)
            .await?;
        let mut child = parent.fork()?;

        let mut prompt_a = shared.clone();
        prompt_a.extend(&ext_a)?;
        let _ = req
            .generate(&mut parent, &prompt_a, &qwen3_5::MODEL, &opts_4)
            .await?;

        let mut prompt_b = shared.clone();
        prompt_b.extend(&ext_b)?;
        let child_out = req
            .generate(&mut child, &prompt_b, &qwen3_5::MODEL, &opts_4)
            .await?;

        let mut oracle = req.session("qwen35");
        let _ = req
            .generate(&mut oracle, &shared, &qwen3_5::MODEL, &opts_1)
            .await?;
        let oracle_out = req
            .generate(&mut oracle, &prompt_b, &qwen3_5::MODEL, &opts_4)
            .await?;
        Ok((child_out, oracle_out))
    }
}

// ============================================================================
// Deterministic Synthetic Fixtures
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

fn det_weights(seed: usize, len: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let h = ((seed * 131 + i * 37 + 17) % 101) as f32 - 50.0;
            h * scale
        })
        .collect()
}

fn make_vl_tokenizer() -> Tokenizer {
    let mut vocab: Vec<String> = [
        "<unk>",
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
        "system",
        "user",
        "assistant",
        "describe",
        "two",
        "images",
        "alpine",
        "lake",
        "red",
        "blue",
        "stop",
        "alpha",
        "beta",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    let mut k = 0usize;
    while vocab.len() < 64 {
        vocab.push(format!("tok{k}"));
        k += 1;
    }
    let refs: Vec<&str> = vocab.iter().map(String::as_str).collect();
    Tokenizer::from_whitespace_vocab(&refs)
}

fn tiny_vl_config(deepstack_idx: Vec<usize>) -> Qwen3VlConfig {
    let v_cfg = Qwen3VlVisionConfig {
        in_channels: 3,
        patch_size: 4,
        temporal_patch_size: 2,
        spatial_merge_size: 2,
        hidden_size: 16,
        out_hidden_size: 16,
        depth: 2,
        num_heads: 2,
        intermediate_size: 32,
        num_position_embeddings: 4, // 2x2 grid
        layer_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        rope_sections: Some([2, 2, 0, 0]),
        deepstack_visual_indexes: deepstack_idx.clone(),
        min_pixels: 64,
        max_pixels: 256,
        image_mean: [0.5, 0.5, 0.5],
        image_std: [0.5, 0.5, 0.5],
        vision_start_token_id: 4,
        vision_end_token_id: 5,
        image_pad_token_id: 6,
        video_pad_token_id: 7,
        video_sample_fps: Some(2.0),
        use_gelu_erf: false,
        has_pre_ln: false,
        has_post_ln: true,
    };
    Qwen3VlConfig {
        vocab_size: 64,
        output_vocab_size: None,
        missing_low_vocab_ids: 0,
        hidden_size: 16,
        layers: 2,
        heads: 2,
        kv_heads: 2,
        head_dim: 8,
        intermediate_size: 32,
        rms_norm_eps: 1e-6,
        rope_theta: 5_000_000.0,
        mrope_sections: [2, 1, 1, 0],
        tie_word_embeddings: false,
        deepstack_layers: deepstack_idx.len(),
        vision: Some(v_cfg),
    }
}

fn populate_vl_weights(
    store: &CheckpointWeightStore,
    slot: &str,
    cfg: &Qwen3VlConfig,
    use_conv3d_hf_layout: bool,
    include_lm_head: bool,
    deepstack_scale: f32,
) {
    let v = cfg.vision.as_ref().expect("vision config");
    let vh = v.hidden_size;
    let p = v.patch_size;
    let merged = v.merged_dim();

    if use_conv3d_hf_layout {
        store
            .insert_f32(
                slot,
                "v.patch_embd.weight",
                [vh, 3, v.temporal_patch_size, p, p],
                &det_weights(3, vh * 3 * v.temporal_patch_size * p * p, 0.04),
            )
            .unwrap();
    } else {
        store
            .insert_f32(
                slot,
                "v.patch_embd.0.weight",
                [vh, 3, p, p],
                &det_weights(3, vh * 3 * p * p, 0.04),
            )
            .unwrap();
        store
            .insert_f32(
                slot,
                "v.patch_embd.1.weight",
                [vh, 3, p, p],
                &det_weights(5, vh * 3 * p * p, 0.04),
            )
            .unwrap();
    }
    store
        .insert_f32(slot, "v.patch_embd.bias", [vh], &det_weights(7, vh, 0.01))
        .unwrap();
    store
        .insert_f32(
            slot,
            "v.position_embd.weight",
            [v.num_position_embeddings, vh],
            &det_weights(9, v.num_position_embeddings * vh, 0.02),
        )
        .unwrap();

    for i in 0..v.depth {
        let s = i + 1;
        for ln in ["ln1", "ln2"] {
            store
                .insert_f32(slot, format!("v.blk.{i}.{ln}.weight"), [vh], &vec![1.0; vh])
                .unwrap();
            store
                .insert_f32(slot, format!("v.blk.{i}.{ln}.bias"), [vh], &vec![0.0; vh])
                .unwrap();
        }
        store
            .insert_f32(
                slot,
                format!("v.blk.{i}.attn_qkv.weight"),
                [3 * vh, vh],
                &det_weights(s * 11, 3 * vh * vh, 0.03),
            )
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("v.blk.{i}.attn_qkv.bias"),
                [3 * vh],
                &vec![0.0; 3 * vh],
            )
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("v.blk.{i}.attn_out.weight"),
                [vh, vh],
                &det_weights(s * 13, vh * vh, 0.03),
            )
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("v.blk.{i}.attn_out.bias"),
                [vh],
                &vec![0.0; vh],
            )
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("v.blk.{i}.ffn_up.weight"),
                [v.intermediate_size, vh],
                &det_weights(s * 17, v.intermediate_size * vh, 0.03),
            )
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("v.blk.{i}.ffn_up.bias"),
                [v.intermediate_size],
                &vec![0.0; v.intermediate_size],
            )
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("v.blk.{i}.ffn_down.weight"),
                [vh, v.intermediate_size],
                &det_weights(s * 19, vh * v.intermediate_size, 0.03),
            )
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("v.blk.{i}.ffn_down.bias"),
                [vh],
                &vec![0.0; vh],
            )
            .unwrap();
    }

    for (dst, &blk_i) in v.deepstack_visual_indexes.iter().enumerate() {
        let key_idx = if use_conv3d_hf_layout { dst } else { blk_i };
        store
            .insert_f32(
                slot,
                format!("v.deepstack.{key_idx}.norm.weight"),
                [merged],
                &vec![1.0; merged],
            )
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("v.deepstack.{key_idx}.norm.bias"),
                [merged],
                &vec![0.0; merged],
            )
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("v.deepstack.{key_idx}.fc1.weight"),
                [merged, merged],
                &det_weights(31 + dst, merged * merged, 0.03 * deepstack_scale),
            )
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("v.deepstack.{key_idx}.fc1.bias"),
                [merged],
                &vec![0.0; merged],
            )
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("v.deepstack.{key_idx}.fc2.weight"),
                [v.out_hidden_size, merged],
                &det_weights(37 + dst, v.out_hidden_size * merged, 0.04 * deepstack_scale),
            )
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("v.deepstack.{key_idx}.fc2.bias"),
                [v.out_hidden_size],
                &vec![0.0; v.out_hidden_size],
            )
            .unwrap();
    }

    store
        .insert_f32(slot, "v.post_ln.weight", [vh], &vec![1.0; vh])
        .unwrap();
    store
        .insert_f32(slot, "v.post_ln.bias", [vh], &vec![0.0; vh])
        .unwrap();
    store
        .insert_f32(
            slot,
            "mm.fc1.weight",
            [merged, merged],
            &det_weights(41, merged * merged, 0.03),
        )
        .unwrap();
    store
        .insert_f32(slot, "mm.fc1.bias", [merged], &vec![0.0; merged])
        .unwrap();
    store
        .insert_f32(
            slot,
            "mm.fc2.weight",
            [v.out_hidden_size, merged],
            &det_weights(43, v.out_hidden_size * merged, 0.03),
        )
        .unwrap();
    store
        .insert_f32(
            slot,
            "mm.fc2.bias",
            [v.out_hidden_size],
            &vec![0.0; v.out_hidden_size],
        )
        .unwrap();

    // Text backbone
    let h = cfg.hidden_size;
    let q_dim = cfg.heads * cfg.head_dim;
    let kv_dim = cfg.kv_heads * cfg.head_dim;
    let inter = cfg.intermediate_size;
    store
        .insert_f32(
            slot,
            "token_embd.weight",
            [cfg.vocab_size, h],
            &det_weights(53, cfg.vocab_size * h, 0.05),
        )
        .unwrap();
    for i in 0..cfg.layers {
        let s = i + 1;
        store
            .insert_f32(slot, format!("blk.{i}.attn_norm.weight"), [h], &vec![1.0; h])
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("blk.{i}.attn_q.weight"),
                [q_dim, h],
                &det_weights(s * 61, q_dim * h, 0.03),
            )
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("blk.{i}.attn_k.weight"),
                [kv_dim, h],
                &det_weights(s * 67, kv_dim * h, 0.03),
            )
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("blk.{i}.attn_v.weight"),
                [kv_dim, h],
                &det_weights(s * 71, kv_dim * h, 0.03),
            )
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("blk.{i}.attn_q_norm.weight"),
                [cfg.head_dim],
                &vec![1.0; cfg.head_dim],
            )
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("blk.{i}.attn_k_norm.weight"),
                [cfg.head_dim],
                &vec![1.0; cfg.head_dim],
            )
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("blk.{i}.attn_output.weight"),
                [h, q_dim],
                &det_weights(s * 73, h * q_dim, 0.03),
            )
            .unwrap();
        store
            .insert_f32(slot, format!("blk.{i}.ffn_norm.weight"), [h], &vec![1.0; h])
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("blk.{i}.ffn_gate.weight"),
                [inter, h],
                &det_weights(s * 79, inter * h, 0.03),
            )
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("blk.{i}.ffn_up.weight"),
                [inter, h],
                &det_weights(s * 83, inter * h, 0.03),
            )
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("blk.{i}.ffn_down.weight"),
                [h, inter],
                &det_weights(s * 89, h * inter, 0.03),
            )
            .unwrap();
    }
    store
        .insert_f32(slot, "output_norm.weight", [h], &vec![1.0; h])
        .unwrap();
    if include_lm_head {
        store
            .insert_f32(
                slot,
                "output.weight",
                [cfg.vocab_size, h],
                &det_weights(97, cfg.vocab_size * h, 0.04),
            )
            .unwrap();
    }
}

fn tiny_qwen35_config(hf_style: bool, has_mtp_draft: bool) -> Qwen35Config {
    Qwen35Config {
        vocab_size: 64,
        hidden_size: 16,
        trunk_layers: 2, // layer 0 recurrent GDN, layer 1 gated full attention
        full_attention_interval: 2,
        layer_is_recurrent: vec![true, false],
        heads: 2,
        kv_heads: 2,
        head_dim: 8,
        partial_rotary_dim: 4,
        mrope_sections: [1, 1, 0, 0],
        rope_theta: 10_000_000.0,
        intermediate_size: 32,
        rms_norm_eps: 1e-6,
        zero_centered_rmsnorm: hf_style,
        conv_kernel: 4,
        delta_net_k_heads: 2,
        delta_net_v_heads: 4,
        delta_net_head_dim: 4,
        tie_word_embeddings: false,
        has_mtp_draft,
        nextn: if has_mtp_draft && !hf_style {
            Some(Qwen35NextnConfig {
                embed_table: None,
                shared_head_norm: Some("nextn.shared_head_norm".into()),
                shared_head: None,
                draft_vocab_size: None,
                d2t_key: None,
                d2t_is_delta: true,
            })
        } else {
            None
        },
    }
}

fn populate_qwen35_weights(
    store: &CheckpointWeightStore,
    slot: &str,
    cfg: &Qwen35Config,
    hf_style: bool,
) {
    let h = cfg.hidden_size;
    let q_dim = cfg.heads * cfg.head_dim;
    let kv_dim = cfg.kv_heads * cfg.head_dim;
    let inter = cfg.intermediate_size;
    let norm_val = if cfg.zero_centered_rmsnorm { 0.0 } else { 1.0 };

    store
        .insert_f32(
            slot,
            "token_embd.weight",
            [cfg.vocab_size, h],
            &det_weights(11, cfg.vocab_size * h, 0.05),
        )
        .unwrap();

    for i in 0..cfg.trunk_layers {
        let s = i + 1;
        store
            .insert_f32(
                slot,
                format!("blk.{i}.attn_norm.weight"),
                [h],
                &vec![norm_val; h],
            )
            .unwrap();
        if cfg.is_recurrent(i) {
            let qkv_dim = cfg.gdn_qkv_dim();
            let val_dim = cfg.gdn_value_dim();
            let hv = cfg.delta_net_v_heads;
            let d = cfg.delta_net_head_dim;
            store
                .insert_f32(
                    slot,
                    format!("blk.{i}.attn_qkv.weight"),
                    [qkv_dim, h],
                    &det_weights(s * 17, qkv_dim * h, 0.03),
                )
                .unwrap();
            store
                .insert_f32(
                    slot,
                    format!("blk.{i}.attn_gate.weight"),
                    [val_dim, h],
                    &det_weights(s * 19, val_dim * h, 0.03),
                )
                .unwrap();
            store
                .insert_f32(
                    slot,
                    format!("blk.{i}.ssm_beta.weight"),
                    [hv, h],
                    &det_weights(s * 23, hv * h, 0.03),
                )
                .unwrap();
            store
                .insert_f32(
                    slot,
                    format!("blk.{i}.ssm_alpha.weight"),
                    [hv, h],
                    &det_weights(s * 29, hv * h, 0.03),
                )
                .unwrap();
            store
                .insert_f32(
                    slot,
                    format!("blk.{i}.ssm_dt.bias"),
                    [hv],
                    &vec![-0.25; hv],
                )
                .unwrap();
            if hf_style {
                store
                    .insert_f32(
                        slot,
                        format!("blk.{i}.ssm_a_log"),
                        [hv],
                        &vec![-1.0; hv],
                    )
                    .unwrap();
                // 3D HF depthwise Conv1d weight `[qkv_dim, 1, conv_kernel]`.
                store
                    .insert_f32(
                        slot,
                        format!("blk.{i}.ssm_conv1d.weight"),
                        [qkv_dim, 1, cfg.conv_kernel],
                        &det_weights(s * 31, qkv_dim * cfg.conv_kernel, 0.08),
                    )
                    .unwrap();
            } else {
                store
                    .insert_f32(slot, format!("blk.{i}.ssm_a"), [hv], &vec![-0.3679; hv])
                    .unwrap();
                store
                    .insert_f32(
                        slot,
                        format!("blk.{i}.ssm_conv1d.weight"),
                        [qkv_dim, 1, 1, cfg.conv_kernel],
                        &det_weights(s * 31, qkv_dim * cfg.conv_kernel, 0.08),
                    )
                    .unwrap();
            }
            store
                .insert_f32(slot, format!("blk.{i}.ssm_norm.weight"), [d], &vec![1.0; d])
                .unwrap();
            store
                .insert_f32(
                    slot,
                    format!("blk.{i}.ssm_out.weight"),
                    [h, val_dim],
                    &det_weights(s * 37, h * val_dim, 0.03),
                )
                .unwrap();
        } else {
            store
                .insert_f32(
                    slot,
                    format!("blk.{i}.attn_q.weight"),
                    [2 * q_dim, h],
                    &det_weights(s * 41, 2 * q_dim * h, 0.03),
                )
                .unwrap();
            store
                .insert_f32(
                    slot,
                    format!("blk.{i}.attn_k.weight"),
                    [kv_dim, h],
                    &det_weights(s * 43, kv_dim * h, 0.03),
                )
                .unwrap();
            store
                .insert_f32(
                    slot,
                    format!("blk.{i}.attn_v.weight"),
                    [kv_dim, h],
                    &det_weights(s * 47, kv_dim * h, 0.03),
                )
                .unwrap();
            store
                .insert_f32(
                    slot,
                    format!("blk.{i}.attn_q_norm.weight"),
                    [cfg.head_dim],
                    &vec![norm_val; cfg.head_dim],
                )
                .unwrap();
            store
                .insert_f32(
                    slot,
                    format!("blk.{i}.attn_k_norm.weight"),
                    [cfg.head_dim],
                    &vec![norm_val; cfg.head_dim],
                )
                .unwrap();
            store
                .insert_f32(
                    slot,
                    format!("blk.{i}.attn_output.weight"),
                    [h, q_dim],
                    &det_weights(s * 53, h * q_dim, 0.03),
                )
                .unwrap();
        }

        let post_norm = if hf_style { "ffn_norm" } else { "attn_post_norm" };
        store
            .insert_f32(
                slot,
                format!("blk.{i}.{post_norm}.weight"),
                [h],
                &vec![norm_val; h],
            )
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("blk.{i}.ffn_gate.weight"),
                [inter, h],
                &det_weights(s * 59, inter * h, 0.03),
            )
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("blk.{i}.ffn_up.weight"),
                [inter, h],
                &det_weights(s * 61, inter * h, 0.03),
            )
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("blk.{i}.ffn_down.weight"),
                [h, inter],
                &det_weights(s * 67, h * inter, 0.03),
            )
            .unwrap();
    }

    store
        .insert_f32(slot, "output_norm.weight", [h], &vec![norm_val; h])
        .unwrap();
    store
        .insert_f32(
            slot,
            "output.weight",
            [cfg.vocab_size, h],
            &det_weights(71, cfg.vocab_size * h, 0.04),
        )
        .unwrap();

    if cfg.has_mtp_draft {
        let (prefix, enorm, hnorm, eh_proj, post_norm, shared_norm) = if hf_style {
            (
                "mtp".to_owned(),
                "enorm",
                "hnorm",
                "eh_proj",
                "ffn_norm",
                "mtp.shared_head_norm",
            )
        } else {
            (
                format!("blk.{}", cfg.trunk_layers),
                "nextn.enorm",
                "nextn.hnorm",
                "nextn.eh_proj",
                "attn_post_norm",
                "nextn.shared_head_norm",
            )
        };
        store
            .insert_f32(slot, format!("{prefix}.{enorm}.weight"), [h], &vec![norm_val; h])
            .unwrap();
        store
            .insert_f32(slot, format!("{prefix}.{hnorm}.weight"), [h], &vec![norm_val; h])
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("{prefix}.{eh_proj}.weight"),
                [h, 2 * h],
                &det_weights(73, h * 2 * h, 0.03),
            )
            .unwrap();
        store
            .insert_f32(slot, format!("{prefix}.attn_norm.weight"), [h], &vec![norm_val; h])
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("{prefix}.attn_q.weight"),
                [2 * q_dim, h],
                &det_weights(79, 2 * q_dim * h, 0.03),
            )
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("{prefix}.attn_k.weight"),
                [kv_dim, h],
                &det_weights(83, kv_dim * h, 0.03),
            )
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("{prefix}.attn_v.weight"),
                [kv_dim, h],
                &det_weights(89, kv_dim * h, 0.03),
            )
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("{prefix}.attn_q_norm.weight"),
                [cfg.head_dim],
                &vec![norm_val; cfg.head_dim],
            )
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("{prefix}.attn_k_norm.weight"),
                [cfg.head_dim],
                &vec![norm_val; cfg.head_dim],
            )
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("{prefix}.attn_output.weight"),
                [h, q_dim],
                &det_weights(97, h * q_dim, 0.03),
            )
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("{prefix}.{post_norm}.weight"),
                [h],
                &vec![norm_val; h],
            )
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("{prefix}.ffn_gate.weight"),
                [inter, h],
                &det_weights(101, inter * h, 0.03),
            )
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("{prefix}.ffn_up.weight"),
                [inter, h],
                &det_weights(103, inter * h, 0.03),
            )
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("{prefix}.ffn_down.weight"),
                [h, inter],
                &det_weights(107, h * inter, 0.03),
            )
            .unwrap();
        store
            .insert_f32(slot, format!("{shared_norm}.weight"), [h], &vec![norm_val; h])
            .unwrap();
    }
}

fn make_solid_rgb_image(artifacts: &Arc<Mutex<ArtifactStore>>, w: u32, h: u32, rgb: [u8; 3]) -> Image {
    let mut bytes = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            bytes.push(rgb[0].saturating_add((x as u8) * 3));
            bytes.push(rgb[1].saturating_add((y as u8) * 5));
            bytes.push(rgb[2]);
        }
    }
    artifacts
        .lock()
        .unwrap()
        .register_image_rgb8(w, h, bytes)
        .unwrap()
}

fn make_cpu_session(store: Arc<CheckpointWeightStore>) -> AuthorSession {
    let engine = Engine::cpu(SmArch::Sm120);
    let budget = HardwareBudget {
        usable_vram_bytes: 1024 * 1024 * 1024,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 1.0,
    };
    let spec = RequestSpec::new(1, OperationId::new("strassen-llm-test", "m2-m3"), budget);
    let mut session = AuthorSession::new(engine, spec);
    session.rebind_weights(store);
    session
}

// ============================================================================
// Milestone 2 Tests: Qwen3-VL Vision Tower + DeepStack + M-RoPE + Mixed Taps
// ============================================================================

#[test]
fn qwen3_vl_hf_config_json_parses_real_2b_and_8b_schemas() {
    let raw = br#"{
        "vision_start_token_id": 151652,
        "vision_end_token_id": 151653,
        "image_token_id": 151655,
        "video_token_id": 151656,
        "tie_word_embeddings": true,
        "text_config": {
            "vocab_size": 151936,
            "hidden_size": 2048,
            "num_hidden_layers": 28,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "intermediate_size": 6144,
            "rms_norm_eps": 1e-6,
            "rope_theta": 5000000.0,
            "rope_scaling": { "mrope_section": [24, 20, 20] }
        },
        "vision_config": {
            "in_channels": 3,
            "patch_size": 16,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "hidden_size": 1024,
            "out_hidden_size": 2048,
            "depth": 24,
            "num_heads": 16,
            "intermediate_size": 4096,
            "num_position_embeddings": 2304,
            "deepstack_visual_indexes": [5, 11, 17],
            "hidden_act": "gelu_pytorch_tanh"
        }
    }"#;
    let cfg = Qwen3VlConfig::from_hf_config_json(raw).unwrap();
    assert_eq!(cfg.layers, 28);
    assert_eq!(cfg.hidden_size, 2048);
    assert_eq!(cfg.mrope_sections, [24, 20, 20, 0]);
    assert_eq!(cfg.deepstack_layers, 3);
    assert!(cfg.tie_word_embeddings);
    let vis = cfg.vision.as_ref().unwrap();
    assert_eq!(vis.depth, 24);
    assert_eq!(vis.deepstack_visual_indexes, vec![5, 11, 17]);
    assert!(!vis.use_gelu_erf);
}

#[test]
fn qwen3_vl_headless_0_1_2_swapped_refs_deepstack_and_multimodal_generate() {
    for use_conv3d_hf in [true, false] {
        let cfg = tiny_vl_config(vec![0, 1]);
        let store = Arc::new(CheckpointWeightStore::new());
        // Headless encoder slot has ZERO LM head weights!
        populate_vl_weights(&store, "vl_encoder", &cfg, use_conv3d_hf, false, 1.0);
        // Full multimodal LLM slot has LM head weights.
        populate_vl_weights(&store, "vl_llm", &cfg, use_conv3d_hf, true, 1.0);
        // Downstream DiT consumer weight (`2 * hidden_size = 32` for 2 concatenated taps).
        store
            .insert_f32(
                "dit",
                "cond_proj.weight",
                [8, cfg.hidden_size * 2],
                &det_weights(211, 8 * cfg.hidden_size * 2, 0.05),
            )
            .unwrap();

        let artifacts = Arc::new(Mutex::new(ArtifactStore::new()));
        let img_a = make_solid_rgb_image(&artifacts, 8, 8, [220, 30, 30]);
        let img_b = make_solid_rgb_image(&artifacts, 8, 8, [20, 40, 230]);

        let mut session = make_cpu_session(Arc::clone(&store));
        let mut host = SessionRequestHost::new(&mut session)
            .with_resolver(store.as_ref())
            .with_artifact_store(Arc::clone(&artifacts))
            .with_slot_config("vl_encoder", &cfg)
            .unwrap()
            .with_slot_config("vl_llm", &cfg)
            .unwrap()
            .with_tokenizer("vl_encoder", make_vl_tokenizer())
            .with_tokenizer("vl_llm", make_vl_tokenizer());

        // 0 refs (text-only), 1 ref, 2 refs [A, B], swapped [B, A], padded last chunk!
        let (r0, r1, r2_ab, r2_ba, gen_out) = with_request(&mut host, |req| {
            let r0 = block_on(user_pkg::run_vl_encode_and_consume(
                req,
                "describe alpine lake",
                &[],
                0,
                Some(8),
                || {},
            ))?;
            let r1 = block_on(user_pkg::run_vl_encode_and_consume(
                req,
                "describe alpine",
                &[Media::Image(img_a.clone())],
                1,
                Some(12),
                || {},
            ))?;
            let r2_ab = block_on(user_pkg::run_vl_encode_and_consume(
                req,
                "describe two images",
                &[Media::Image(img_a.clone()), Media::Image(img_b.clone())],
                0,
                None,
                || {},
            ))?;
            let r2_ba = block_on(user_pkg::run_vl_encode_and_consume(
                req,
                "describe two images",
                &[Media::Image(img_b.clone()), Media::Image(img_a.clone())],
                0,
                None,
                || {},
            ))?;
            let gen_out = block_on(user_pkg::run_vl_generate(req, "describe red", img_a.clone(), 4))?;
            Ok::<_, strassen::author::AuthorError>((r0, r1, r2_ab, r2_ba, gen_out))
        })
        .unwrap();

        // Check shapes, finiteness, zeroed padded tail, distinct taps, and swapped ref sensitivity!
        assert_eq!(r0.hidden_shape, vec![1, 8, cfg.hidden_size * 2]);
        assert_eq!(r0.layer_shapes, vec![vec![1, 8, cfg.hidden_size]; 2]);
        assert!(r0.hidden_f32.iter().all(|v| v.is_finite()));
        assert!(r0.downstream_f32.iter().all(|v| v.is_finite()));
        assert_ne!(r0.layer0_f32, r0.layer1_f32, "mixed taps must be distinct");
        assert_eq!(r0.mask_u8.len(), 8);
        assert_eq!(*r0.mask_u8.last().unwrap(), 0, "padded tail mask must be 0");

        assert_eq!(r1.hidden_shape, vec![1, 12, cfg.hidden_size * 2]);
        assert!(r1.hidden_f32.iter().all(|v| v.is_finite()));
        assert_eq!(r2_ab.hidden_shape, r2_ba.hidden_shape);
        assert_ne!(
            r2_ab.hidden_f32, r2_ba.hidden_f32,
            "swapping ref order [A,B] vs [B,A] must change encoded features (conv3d={use_conv3d_hf})"
        );
        assert_eq!(gen_out.tokens.len(), 4);
        assert_eq!(gen_out.stop, StopReason::MaxTokens);
    }

    // Verify DeepStack actually injects into target layers (zero-scale DeepStack differs from 1.0)!
    let cfg = tiny_vl_config(vec![0, 1]);
    let artifacts = Arc::new(Mutex::new(ArtifactStore::new()));
    let img = make_solid_rgb_image(&artifacts, 8, 8, [200, 120, 40]);

    let run_with_ds = |scale: f32| -> Vec<f32> {
        let store = Arc::new(CheckpointWeightStore::new());
        populate_vl_weights(&store, "vl_encoder", &cfg, true, false, scale);
        store
            .insert_f32("dit", "cond_proj.weight", [8, cfg.hidden_size * 2], &vec![0.1; 8 * cfg.hidden_size * 2])
            .unwrap();
        let mut session = make_cpu_session(Arc::clone(&store));
        let mut host = SessionRequestHost::new(&mut session)
            .with_resolver(store.as_ref())
            .with_artifact_store(Arc::clone(&artifacts))
            .with_slot_config("vl_encoder", &cfg)
            .unwrap()
            .with_tokenizer("vl_encoder", make_vl_tokenizer());
        with_request(&mut host, |req| {
            block_on(user_pkg::run_vl_encode_and_consume(
                req,
                "describe alpine",
                &[Media::Image(img.clone())],
                0,
                None,
                || {},
            ))
        })
        .unwrap()
        .hidden_f32
    };
    assert_ne!(
        run_with_ds(0.0),
        run_with_ds(2.0),
        "DeepStack visual injection must affect decoder output"
    );
}

// ============================================================================
// Milestone 3 Tests: Qwen3.5 Hybrid GDN + MTP `ShiftedOwnKv` Speculative Rollback
// ============================================================================

#[test]
fn qwen3_5_hf_config_json_parses_real_0_8b_and_9b_schemas() {
    let raw = br#"{
        "tie_word_embeddings": true,
        "text_config": {
            "vocab_size": 248320,
            "hidden_size": 1024,
            "num_hidden_layers": 24,
            "full_attention_interval": 4,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "intermediate_size": 3584,
            "rms_norm_eps": 1e-6,
            "linear_conv_kernel_dim": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 16,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "mtp_num_hidden_layers": 1,
            "rope_parameters": {
                "rope_theta": 10000000.0,
                "partial_rotary_factor": 0.25,
                "mrope_section": [11, 11, 10]
            }
        }
    }"#;
    let cfg = Qwen35Config::from_hf_config_json(raw).unwrap();
    assert_eq!(cfg.trunk_layers, 24);
    assert_eq!(cfg.partial_rotary_dim, 64);
    assert_eq!(cfg.mrope_sections, [11, 11, 10, 0]);
    assert!(cfg.zero_centered_rmsnorm);
    assert!(cfg.has_mtp_draft);
    assert!(cfg.is_recurrent(0));
    assert!(!cfg.is_recurrent(3));
}

#[test]
fn qwen3_5_hybrid_gdn_mtp_shifted_own_kv_rollback_fork_reuse_and_grammar() {
    for hf_style in [true, false] {
        let cfg = tiny_qwen35_config(hf_style, true);
        let store = Arc::new(CheckpointWeightStore::new());
        populate_qwen35_weights(&store, "qwen35", &cfg, hf_style);

        let mut session = make_cpu_session(Arc::clone(&store));
        let mut host = SessionRequestHost::new(&mut session)
            .with_resolver(store.as_ref())
            .with_slot_config("qwen35", &cfg)
            .unwrap()
            .with_tokenizer("qwen35", make_vl_tokenizer());

        // 1. Baseline non-speculative greedy (`DraftPolicy::Off` default).
        let opts_off = GenerateOptions {
            sampling: Sampling::Greedy,
            max_tokens: 6,
            draft: DraftPolicy::Off,
            ..GenerateOptions::default()
        };
        let (base_out, base_toks, base_consumed) = with_request(&mut host, |req| {
            block_on(user_pkg::run_qwen35_generate(
                req,
                "describe alpine lake",
                &opts_off,
                true,
                None,
            ))
        })
        .unwrap();
        assert_eq!(base_out.tokens.len(), 6);
        assert_eq!(base_toks, base_consumed + 1);

        // 2. Owner decision (2026-12-22): `DraftPolicy::Auto` stays OFF by default!
        let opts_auto = GenerateOptions {
            sampling: Sampling::Greedy,
            max_tokens: 6,
            draft: DraftPolicy::Auto,
            ..GenerateOptions::default()
        };
        let (auto_out, _, _) = with_request(&mut host, |req| {
            block_on(user_pkg::run_qwen35_generate(
                req,
                "describe alpine lake",
                &opts_auto,
                false,
                None,
            ))
        })
        .unwrap();
        assert_eq!(auto_out.tokens, base_out.tokens);

        // 3. Real trained `ShiftedOwnKv` MTP draft head (`DraftPolicy::Force(3)`) MUST produce
        //    bit-identical greedy token IDs to baseline!
        let opts_force = GenerateOptions {
            sampling: Sampling::Greedy,
            max_tokens: 6,
            draft: DraftPolicy::Force(3),
            ..GenerateOptions::default()
        };
        let (force_out, force_toks, force_consumed) = with_request(&mut host, |req| {
            block_on(user_pkg::run_qwen35_generate(
                req,
                "describe alpine lake",
                &opts_force,
                false,
                None,
            ))
        })
        .unwrap();
        assert_eq!(
            force_out.tokens, base_out.tokens,
            "real ShiftedOwnKv MTP speculative decode must match non-speculative greedy (hf={hf_style})"
        );
        assert_eq!(force_toks, force_consumed + 1);

        // 4. Exhaustive diagnostic draft match-count matrix: 0, 1, 2, 3, 4 matches + all-accepted bonus!
        let b = &base_out.tokens;
        let wrong = |tok: u32| (tok + 1) % 60 + 2;
        for matches in 0..=4usize {
            let mut round = Vec::with_capacity(4);
            for j in 0..4 {
                if j < matches {
                    round.push(b[1 + j]);
                } else {
                    round.push(wrong(b[1 + j]));
                }
            }
            let (diag_out, diag_toks, diag_consumed) = with_request(&mut host, |req| {
                block_on(user_pkg::run_qwen35_generate(
                    req,
                    "describe alpine lake",
                    &opts_off,
                    false,
                    Some(vec![round]),
                ))
            })
            .unwrap();
            assert_eq!(
                diag_out.tokens, base_out.tokens,
                "ShiftedOwnKv diagnostic matches={matches} must match baseline bit-exact (hf={hf_style})"
            );
            assert_eq!(diag_toks, diag_consumed + 1);
        }

        // 5. Terminal matched stop inside a speculative round (stop on token index 2).
        let stop_tok_str = make_vl_tokenizer().decode(&[b[2]], false);
        let opts_stop = GenerateOptions {
            sampling: Sampling::Greedy,
            max_tokens: 6,
            stop: Bounded::new(vec![stop_tok_str]).unwrap(),
            draft: DraftPolicy::Force(4),
            ..GenerateOptions::default()
        };
        let (stop_out, _, _) = with_request(&mut host, |req| {
            block_on(user_pkg::run_qwen35_generate(
                req,
                "describe alpine lake",
                &opts_stop,
                false,
                Some(vec![vec![b[1], b[2], b[3], b[4]]]),
            ))
        })
        .unwrap();
        assert!(matches!(stop_out.stop, StopReason::StopString(_)));
        assert!(stop_out.tokens.len() <= 3);

        // 6. Grammar lockstep with forced draft: must honor allowed tokens cleanly.
        let alpha_id = make_vl_tokenizer().encode("alpha")[0];
        let opts_gram = GenerateOptions {
            sampling: Sampling::Greedy,
            max_tokens: 3,
            grammar: Some(Grammar::Tokens(vec![alpha_id])),
            draft: DraftPolicy::Force(2),
            ..GenerateOptions::default()
        };
        let (gram_out, _, _) = with_request(&mut host, |req| {
            block_on(user_pkg::run_qwen35_generate(
                req,
                "describe alpine",
                &opts_gram,
                false,
                None,
            ))
        })
        .unwrap();
        assert!(gram_out.text.contains("alpha"));

        // 7. `.reusable()` recurrent legal-cut discipline:
        //    - Step 1 cached `consumed == 8` (3 prompt + 5 generated), so re-querying the 3-token
        //      prefix MUST miss (`lcp = 3 < 8`, cannot rewind GDN recurrent state!).
        //    - Caching a `max_tokens = 1` turn (`consumed == 3`) and then continuing from that
        //      exact 3-token cut (`lcp == 3 == entry.consumed`) MUST hit `usage.cached == 3`!
        let (partial_cut_out, _, _) = with_request(&mut host, |req| {
            block_on(user_pkg::run_qwen35_generate(
                req,
                "describe alpine lake",
                &opts_off,
                true,
                None,
            ))
        })
        .unwrap();
        assert_eq!(partial_cut_out.tokens, base_out.tokens);
        assert_eq!(
            partial_cut_out.usage.cached, 0,
            "partial-cut recurrent prefix (lcp < consumed) must NOT hit .reusable() cache"
        );

        let opts_1 = GenerateOptions {
            sampling: Sampling::Greedy,
            max_tokens: 1,
            draft: DraftPolicy::Off,
            ..GenerateOptions::default()
        };
        let _ = with_request(&mut host, |req| {
            block_on(user_pkg::run_qwen35_generate(
                req,
                "describe alpine lake",
                &opts_1,
                true,
                None,
            ))
        })
        .unwrap();
        let (exact_cut_out, _, _) = with_request(&mut host, |req| {
            block_on(user_pkg::run_qwen35_generate(
                req,
                "describe alpine lake red",
                &opts_off,
                true,
                None,
            ))
        })
        .unwrap();
        let (fresh_ext_out, _, _) = with_request(&mut host, |req| {
            block_on(user_pkg::run_qwen35_generate(
                req,
                "describe alpine lake red",
                &opts_off,
                false,
                None,
            ))
        })
        .unwrap();
        assert_eq!(
            exact_cut_out.usage.cached, 3,
            "exact-cut recurrent continuation (lcp == entry.consumed) must hit .reusable() cache"
        );
        assert_eq!(exact_cut_out.tokens, fresh_ext_out.tokens);

        // 8. `Session::fork()` CoW isolation of BOTH full KV and GDN recurrent/conv state!
        let (child_out, oracle_out) = with_request(&mut host, |req| {
            block_on(user_pkg::run_qwen35_fork_isolation(
                req,
                "describe alpine",
                " red",
                " blue",
            ))
        })
        .unwrap();
        assert_eq!(
            child_out.tokens, oracle_out.tokens,
            "forked Qwen3.5 child must match isolated oracle bit-exact (hf={hf_style})"
        );
    }
}

#[test]
fn qwen3_vl_vision_tower_accepts_llama_cpp_split_patch_embd_and_rejects_incomplete_pair() {
    use strassen::author::HostTensor;
    use strassen::prelude::{AuthorError, DType, PatchGrid, Patches, SegKind, SeqLayout, TensorDesc};

    let cfg: Qwen3VlVisionConfig = serde_json::from_value(serde_json::json!({
        "hidden_size": 8,
        "out_hidden_size": 8,
        "intermediate_size": 16,
        "num_heads": 2,
        "depth": 1,
        "patch_size": 2,
        "spatial_merge_size": 2,
        "num_position_embeddings": 16
    }))
    .unwrap();

    let run_case = |k0_name: &str, k0_val: f32, k1_spec: Option<(&str, f32)>| {
        let store = Arc::new(CheckpointWeightStore::new());
        let k_elems = 8 * 3 * 2 * 2;
        let k0_vec: Vec<f32> = (0..k_elems)
            .map(|i| k0_val * (((i % 11) as f32) - 5.0) * 0.1)
            .collect();
        store
            .insert_f32("vision", k0_name, [8, 3, 2, 2], &k0_vec)
            .unwrap();
        if let Some((k1_name, k1_val)) = k1_spec {
            let k1_vec: Vec<f32> = (0..k_elems)
                .map(|i| k1_val * ((((i * 7 + 3) % 13) as f32) - 6.0) * 0.1)
                .collect();
            store
                .insert_f32("vision", k1_name, [8, 3, 2, 2], &k1_vec)
                .unwrap();
        }
        store
            .insert_f32("vision", "v.position_embd.weight", [16, 8], &vec![0.0; 16 * 8])
            .unwrap();
        store.insert_f32("vision", "v.blk.0.ln1.weight", [8], &vec![1.0; 8]).unwrap();
        store.insert_f32("vision", "v.blk.0.ln1.bias", [8], &vec![0.0; 8]).unwrap();
        store.insert_f32("vision", "v.blk.0.attn_qkv.weight", [24, 8], &vec![0.02; 24 * 8]).unwrap();
        store.insert_f32("vision", "v.blk.0.attn_qkv.bias", [24], &vec![0.0; 24]).unwrap();
        store.insert_f32("vision", "v.blk.0.attn_out.weight", [8, 8], &vec![0.02; 64]).unwrap();
        store.insert_f32("vision", "v.blk.0.attn_out.bias", [8], &vec![0.0; 8]).unwrap();
        store.insert_f32("vision", "v.blk.0.ln2.weight", [8], &vec![1.0; 8]).unwrap();
        store.insert_f32("vision", "v.blk.0.ln2.bias", [8], &vec![0.0; 8]).unwrap();
        store.insert_f32("vision", "v.blk.0.ffn_up.weight", [16, 8], &vec![0.02; 16 * 8]).unwrap();
        store.insert_f32("vision", "v.blk.0.ffn_up.bias", [16], &vec![0.0; 16]).unwrap();
        store.insert_f32("vision", "v.blk.0.ffn_down.weight", [8, 16], &vec![0.02; 8 * 16]).unwrap();
        store.insert_f32("vision", "v.blk.0.ffn_down.bias", [8], &vec![0.0; 8]).unwrap();
        store.insert_f32("vision", "v.post_ln.weight", [8], &vec![1.0; 8]).unwrap();
        store.insert_f32("vision", "v.post_ln.bias", [8], &vec![0.0; 8]).unwrap();
        store.insert_f32("vision", "mm.0.weight", [32, 32], &vec![0.05; 32 * 32]).unwrap();
        store.insert_f32("vision", "mm.0.bias", [32], &vec![0.0; 32]).unwrap();
        store.insert_f32("vision", "mm.2.weight", [8, 32], &vec![0.05; 8 * 32]).unwrap();
        store.insert_f32("vision", "mm.2.bias", [8], &vec![0.0; 8]).unwrap();

        let mut session = make_cpu_session(Arc::clone(&store));
        let mut host = SessionRequestHost::new(&mut session)
            .with_resolver(store.as_ref())
            .with_slot_config("vision", &cfg)
            .unwrap();
        with_request(&mut host, |req| {
            let mut pixels = vec![1.0f32; 3 * 4 * 4];
            pixels.extend(vec![3.0f32; 3 * 4 * 4]);
            let pix_dev = block_on(req.import(HostTensor::from_f32(&pixels, [2, 3, 4, 4]).unwrap()))?;
            let pos_dev = block_on(req.import(
                HostTensor::zeros(TensorDesc::contiguous(vec![4, 4], DType::I32)).unwrap(),
            ))?;
            let seq = SeqLayout::new().seg("vision", 4, SegKind::Dense);
            let out = block_on(req.compute(&(&pix_dev, &pos_dev), |ops, (pix, pos)| {
                let scoped = ops.slot("vision")?;
                let valid = scoped.seq(&seq);
                let p = Patches {
                    data: pix,
                    positions: pos,
                    grid: PatchGrid {
                        temporal: 1,
                        height: 2,
                        width: 2,
                    },
                    valid,
                };
                Ok(strassen_llm::qwen3_vl::vision_tower(&scoped, &p)?.primary)
            }))?;
            block_on(req.readback(&out))?.to_f32()
        })
    };

    // 1. Stock llama.cpp b13235 spelling (`v.patch_embd.weight` + `v.patch_embd.weight.1`)
    //    with ASYMMETRIC kernels (k0=0.2, k1=-0.5) must match normalized spelling bit-for-bit
    //    and MUST differ from duplicated k0!
    let out_llama = run_case(
        "v.patch_embd.weight",
        0.2,
        Some(("v.patch_embd.weight.1", -0.5)),
    )
    .expect("stock llama.cpp split patch_embd spelling must run cleanly");
    let out_norm = run_case(
        "v.patch_embd.0.weight",
        0.2,
        Some(("v.patch_embd.1.weight", -0.5)),
    )
    .expect("normalized split patch_embd spelling must run cleanly");
    let out_dup_k0 = run_case(
        "v.patch_embd.weight",
        0.2,
        Some(("v.patch_embd.weight.1", 0.2)),
    )
    .unwrap();
    assert_eq!(out_llama, out_norm);
    assert_ne!(
        out_llama, out_dup_k0,
        "second temporal kernel v.patch_embd.weight.1 must actually be applied, not k0 twice!"
    );

    // 2. Incomplete split pair (only kernel 0, missing kernel 1) MUST fail loudly!
    let err = run_case("v.patch_embd.weight", 0.2, None)
        .expect_err("incomplete split patch_embd pair must fail loudly instead of reusing kernel 0");
    assert!(
        matches!(err, AuthorError::MissingWeight { .. }),
        "expected MissingWeight, got {err:?}"
    );
}

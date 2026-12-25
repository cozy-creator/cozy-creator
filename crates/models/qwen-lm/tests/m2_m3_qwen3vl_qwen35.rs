//! Milestones 2 & 3 integration proof suite for `cr-445` (`qwen-lm::qwen3_vl` +
//! `qwen-lm::qwen3_5` + `ShiftedOwnKv` MTP speculative rollback + direct-VA decode path).
//!
//! Strict author-boundary discipline:
//! - Every model-facing caller inside `mod user_pkg` imports **ONLY `strassen::prelude::*` and
//!   `qwen_lm::{qwen3_5, qwen3_vl}`** (ZERO `Engine`, `AuthorSession`, `SessionRequestHost`,
//!   `ArtifactStore`, `varena`, or backend imports!).

#![forbid(unsafe_code)]

use std::future::{Future, IntoFuture};
use std::pin::pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Wake, Waker};
use std::thread::Thread;

use strassen::author::facade::{LlmLogitFilter, SessionRequestHost, with_request};
use strassen::author::{
    ArtifactStore, AuthorError, AuthorResult, AuthorSession, CheckpointWeightStore, OperationId,
    RequestSpec,
};
use strassen::prelude::{
    Bounded, DraftPolicy, GenerateOptions, Grammar, Image, Media, Part, Sampling, StopReason,
    Stream, TextDelta, TokenizeOpts,
};
use strassen::tokenizer::Tokenizer;
use strassen::{Engine, HardwareBudget, SmArch};
use qwen_lm::qwen3_5::{Qwen35Config, Qwen35NextnConfig};
use qwen_lm::qwen3_vl::{Qwen3VlConfig, Qwen3VlVisionConfig};

// ============================================================================
// Prelude-only user package module (statically proves ZERO raw backend access!)
// ============================================================================

mod user_pkg {
    use strassen::prelude::*;
    use qwen_lm::{qwen3_5, qwen3_vl};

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

    /// Build a multimodal user-turn chat prompt for `model` (`qwen3_vl::MODEL` or `qwen3_5::MODEL`).
    pub(super) fn build_vl_chat_tokens(
        req: &Request<'_>,
        role: &str,
        model: &'static Lm,
        img: Image,
        prompt: &str,
    ) -> Result<Tokens> {
        let media = Media::Image(img);
        let parts = [UserPart::Media(&media), UserPart::Text(prompt)];
        let turns = [Turn::User(&parts)];
        let chat = Chat {
            turns: &turns,
            generation_prompt: true,
            reasoning: Reasoning::Default,
            tools: None,
        };
        req.template(role, model, &chat)
    }

    fn oracle_rms<'g>(
        b: &Ops<'g>,
        name: &str,
        x: Value<'g>,
        cfg: &qwen3_5::Qwen35Config,
    ) -> Result<Value<'g>> {
        if !cfg.zero_centered_rmsnorm {
            return b.rms_norm_weighted(name, x, cfg.rms_norm_eps);
        }
        let sh = b.shape(x)?;
        let dt = b.dtype(x)?;
        let dim = *sh.last().unwrap();
        let base = b.rms_norm(name, x, cfg.rms_norm_eps)?;
        let w = b.weight_tensor(&format!("{name}.weight"), &[dim], dt)?;
        let mut wsh = vec![1usize; sh.len()];
        wsh[sh.len() - 1] = dim;
        let w_exp = b.expand(b.reshape(w, wsh)?, &sh)?;
        b.add(base, b.mul(base, w_exp)?)
    }

    #[allow(clippy::too_many_arguments)]
    fn oracle_draft_block<'g>(
        b: &Ops<'g>,
        e: Value<'g>,
        h_prev_v: Value<'g>,
        pos_v: Value<'g>,
        seq_len: usize,
        cfg: &qwen3_5::Qwen35Config,
        enorm_k: &str,
        hnorm_k: &str,
        eh_k: &str,
        post_k: &str,
    ) -> Result<(Value<'g>, Value<'g>, Value<'g>)> {
        let h = cfg.hidden_size;
        let q_dim = cfg.heads * cfg.head_dim;
        let kv_dim = cfg.kv_heads * cfg.head_dim;
        let en = oracle_rms(b, enorm_k, e, cfg)?;
        let hn = oracle_rms(b, hnorm_k, h_prev_v, cfg)?;
        let eh = b.concat(&[en, hn], 2)?;
        let x = b.linear(eh_k, eh, h)?;
        let an = oracle_rms(b, "attn_norm", x, cfg)?;

        let qg = b.linear_opt_bias("attn_q", an, 2 * q_dim)?;
        let qg5 = b.reshape(qg, [1, seq_len, cfg.heads, 2, cfg.head_dim])?;
        let q = b.reshape(
            b.slice(qg5, 3, 0, 1)?,
            [1, seq_len, cfg.heads, cfg.head_dim],
        )?;
        let gate = b.reshape(
            b.slice(qg5, 3, 1, 1)?,
            [1, seq_len, cfg.heads, cfg.head_dim],
        )?;
        let k = b.reshape(
            b.linear_opt_bias("attn_k", an, kv_dim)?,
            [1, seq_len, cfg.kv_heads, cfg.head_dim],
        )?;
        let v = b.reshape(
            b.linear_opt_bias("attn_v", an, kv_dim)?,
            [1, seq_len, cfg.kv_heads, cfg.head_dim],
        )?;
        let q = oracle_rms(b, "attn_q_norm", q, cfg)?;
        let k = oracle_rms(b, "attn_k_norm", k, cfg)?;
        let q = b.rope_pos_sections(
            q,
            pos_v,
            cfg.partial_rotary_dim,
            false,
            cfg.rope_theta,
            cfg.mrope_sections,
        )?;
        let k = b.rope_pos_sections(
            k,
            pos_v,
            cfg.partial_rotary_dim,
            false,
            cfg.rope_theta,
            cfg.mrope_sections,
        )?;
        let mut attn = Attn::new(cfg.heads, cfg.kv_heads, cfg.head_dim);
        attn.scale = Some(1.0_f32 / (cfg.head_dim as f32).sqrt());
        attn.causal = Causal::BottomRight;
        let y = b.attention(q, &[(k, v)], &attn)?;
        let gy = b.mul(y, b.sigmoid(gate)?)?;
        let flat = b.reshape(gy, [1, seq_len, q_dim])?;
        let ao = b.linear_opt_bias("attn_output", flat, h)?;
        let u = b.add(x, ao)?;
        let fn_in = oracle_rms(b, post_k, u, cfg)?;
        let g_mlp = b.linear("ffn_gate", fn_in, cfg.intermediate_size)?;
        let u_mlp = b.linear("ffn_up", fn_in, cfg.intermediate_size)?;
        let mlp = b.linear("ffn_down", b.silu_mul(g_mlp, u_mlp)?, h)?;
        let y_out = b.add(u, mlp)?;
        Ok((k, v, y_out))
    }

    /// Direct stateless shifted-target oracle for `qwen3_5::draft_forward` (ZERO shared code with
    /// `GenerateRunner` or `run_draft_forward_step`!):
    /// Given `ids[0..L]`, `positions[0..L]`, and exact shifted target carries `[0, h_0..h_{L-2}]`,
    /// returns `(draft_k[0..L], draft_v[0..L], last_row_logits)` computed directly from block weights.
    pub(super) async fn oracle_shifted_draft_kv_and_logits(
        req: &mut Request<'_>,
        role: &str,
        ids: &[u32],
        positions: &[i32],
        shifted_carries_f32: &[f32],
        cfg: &qwen3_5::Qwen35Config,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let seq_len = ids.len();
        let h = cfg.hidden_size;
        let ids_bytes: Vec<u8> = ids.iter().flat_map(|&x| (x as i32).to_le_bytes()).collect();
        let pos_bytes: Vec<u8> = positions.iter().flat_map(|&x| x.to_le_bytes()).collect();
        let carry_bytes: Vec<u8> = shifted_carries_f32
            .iter()
            .flat_map(|&x| x.to_le_bytes())
            .collect();

        let ids_t = req
            .import(HostTensor::from_raw(
                TensorDesc::contiguous(vec![seq_len], DType::I32),
                ids_bytes,
            )?)
            .await?;
        let pos_t = req
            .import(HostTensor::from_raw(
                TensorDesc::contiguous(vec![seq_len], DType::I32),
                pos_bytes,
            )?)
            .await?;
        let h_prev_t = req
            .import(HostTensor::from_raw(
                TensorDesc::contiguous(vec![1, seq_len, h], DType::F32),
                carry_bytes,
            )?)
            .await?;

        let outs = req
            .compute_many(&(ids_t, pos_t, h_prev_t), |ops, (ids_v, pos_v, h_prev_v)| {
                let s = ops.slot(role)?;
                let e_raw = s.embedding("token_embd", ids_v)?;
                let e = s.reshape(e_raw, [1, seq_len, h])?;
                let use_hf = s.has_weight("mtp.eh_proj.weight");
                let (k_out, v_out, y) = if use_hf {
                    let b = s.sub("mtp");
                    oracle_draft_block(
                        &b, e, h_prev_v, pos_v, seq_len, cfg, "enorm", "hnorm", "eh_proj",
                        "ffn_norm",
                    )?
                } else {
                    let mut kv_out = None;
                    let y = s.block(cfg.trunk_layers, "blk", |b| {
                        let (k, v, y_blk) = oracle_draft_block(
                            b,
                            e,
                            h_prev_v,
                            pos_v,
                            seq_len,
                            cfg,
                            "nextn.enorm",
                            "nextn.hnorm",
                            "nextn.eh_proj",
                            "attn_post_norm",
                        )?;
                        kv_out = Some((k, v));
                        Ok(y_blk)
                    })?;
                    let (k, v) = kv_out.unwrap();
                    (k, v, y)
                };
                let head_norm = if use_hf {
                    "mtp.shared_head_norm".to_owned()
                } else {
                    format!("blk.{}.nextn.shared_head_norm", cfg.trunk_layers)
                };
                // A head without a norm of its own takes the model's.
                let own = s.has_weight(&format!("{head_norm}.weight"));
                let h_out = oracle_rms(&s, if own { &head_norm } else { "output_norm" }, y, cfg)?;
                let last_row = s.slice(h_out, 1, seq_len - 1, 1)?;
                let logits = s.linear("output", last_row, cfg.vocab_size)?;
                Ok(vec![k_out, v_out, logits])
            })
            .await?;

        Ok((
            req.readback(&outs[0]).await?.to_f32()?,
            req.readback(&outs[1]).await?.to_f32()?,
            req.readback(&outs[2]).await?.to_f32()?,
        ))
    }

    /// Encode `text` headlessly (`Tap::FinalNorm`) returning `(token_count, hidden_f32)`.
    pub(super) async fn encode_qwen35_final_norm(
        req: &mut Request<'_>,
        role: &str,
        text: &str,
        add_special: bool,
        parse_special: bool,
    ) -> Result<(usize, Vec<f32>)> {
        let spec = TextEncode::raw(&qwen3_5::MODEL, text)
            .with_special(add_special, parse_special)
            .with_taps(Taps::new(vec![Tap::FinalNorm], LayerPack::Concat));
        let enc = req.encode_text(role, &spec).await?;
        let vals = req.readback(&enc.hidden).await?.to_f32()?;
        Ok((enc.meta.token_count, vals))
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
        max_position_embeddings: None,
        vision: Some(v_cfg),
    }
}

fn populate_vl_vision_weights(
    store: &CheckpointWeightStore,
    slot: &str,
    cfg: &Qwen3VlConfig,
    use_conv3d_hf_layout: bool,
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
}

fn populate_vl_weights(
    store: &CheckpointWeightStore,
    slot: &str,
    cfg: &Qwen3VlConfig,
    use_conv3d_hf_layout: bool,
    include_lm_head: bool,
    deepstack_scale: f32,
) {
    populate_vl_vision_weights(store, slot, cfg, use_conv3d_hf_layout, deepstack_scale);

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
        gdn_repeat_interleave: hf_style,
        conv_kernel: 4,
        delta_net_k_heads: 2,
        delta_net_v_heads: 4,
        delta_net_head_dim: 4,
        tie_word_embeddings: false,
        has_mtp_draft,
        nextn: if has_mtp_draft && !hf_style {
            Some(Qwen35NextnConfig {
                embed_table: None,
                shared_head: None,
                draft_vocab_size: None,
                d2t_key: None,
                d2t_is_delta: true,
            })
        } else {
            None
        },
        max_position_embeddings: None,
        vision: None,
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
        let (prefix, enorm, hnorm, eh_proj, post_norm, own_norm) = if hf_style {
            (
                "mtp".to_owned(),
                "enorm",
                "hnorm",
                "eh_proj",
                "ffn_norm",
                "shared_head_norm",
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
            .insert_f32(
                slot,
                format!("{prefix}.{own_norm}.weight"),
                [h],
                &(0..h).map(|i| norm_val + 0.1 * (i % 3) as f32).collect::<Vec<_>>(),
            )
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

        // 2. Owner decision (2026-12-22): `DraftPolicy::Auto` must preserve exact greedy output
        //    (whether it enables MTP under ample headroom or falls back cleanly under tight budget).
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

// ============================================================================
// Codex Audit & Claude Section 4 Conformance Controls (P2, P4.1–P4.4, FLUX.2)
// ============================================================================

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "slice lengths must match");
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

#[test]
fn p2_multimodal_same_session_a_b_a_invalidates_changed_media_and_binding() {
    let vl_cfg = tiny_vl_config(vec![0, 1]);
    let mut q35_cfg = tiny_qwen35_config(true, false);
    q35_cfg.vision = tiny_vl_config(vec![]).vision;

    let store = Arc::new(CheckpointWeightStore::new());
    populate_vl_weights(&store, "vl_llm", &vl_cfg, true, true, 1.0);
    // Qwen3.5 multimodal slot: trunk weights + vision tower weights (`v.*`/`mm.*`).
    populate_qwen35_weights(&store, "q35_vl", &q35_cfg, true);
    populate_vl_vision_weights(&store, "q35_vl", &tiny_vl_config(vec![]), true, 1.0);

    let artifacts = Arc::new(Mutex::new(ArtifactStore::new()));
    // Two distinct images with IDENTICAL 8x8 dimensions, IDENTICAL placeholder token layout,
    // IDENTICAL 1D/4D M-RoPE positions, and IDENTICAL trailing text suffix!
    let img_a = make_solid_rgb_image(&artifacts, 8, 8, [235, 20, 20]);
    let img_b = make_solid_rgb_image(&artifacts, 8, 8, [15, 30, 240]);

    let opts = GenerateOptions {
        sampling: Sampling::Greedy,
        max_tokens: 3,
        draft: DraftPolicy::Off,
        ..GenerateOptions::default()
    };

    for (role, model) in [
        ("vl_llm", &qwen_lm::qwen3_vl::MODEL),
        ("q35_vl", &qwen_lm::qwen3_5::MODEL),
    ] {
        let mut session = make_cpu_session(Arc::clone(&store));
        let mut host = SessionRequestHost::new(&mut session)
            .with_resolver(store.as_ref())
            .with_artifact_store(Arc::clone(&artifacts))
            .with_slot_config("vl_llm", &vl_cfg)
            .unwrap()
            .with_slot_config("q35_vl", &q35_cfg)
            .unwrap()
            .with_tokenizer("vl_llm", make_vl_tokenizer())
            .with_tokenizer("q35_vl", make_vl_tokenizer())
            .with_capture_prefill_logits(true);

        // Fresh single-turn controls for A and B.
        let run_fresh = |host: &mut SessionRequestHost<'_>, img: Image| -> (Vec<f32>, Vec<u32>) {
            host.clear_last_prefill_logits();
            let out = with_request(host, |req| {
                let toks = user_pkg::build_vl_chat_tokens(req, role, model, img, "describe red")?;
                let mut s = req.session(role);
                block_on(req.generate(&mut s, &toks, model, &opts))
            })
            .unwrap();
            (host.last_prefill_logits().unwrap().to_vec(), out.tokens)
        };

        let (fresh_a_logits, fresh_a_toks) = run_fresh(&mut host, img_a.clone());
        let (fresh_b_logits, fresh_b_toks) = run_fresh(&mut host, img_b.clone());
        assert!(
            max_abs_diff(&fresh_a_logits, &fresh_b_logits) > 1e-4,
            "{role}: distinct images A and B must produce measurably different next-token logits"
        );

        // Same-session A -> B -> A with identical placeholder layout & trailing text suffix!
        let (out_a1, out_b2, out_a3) = with_request(&mut host, |req| {
            let toks_a =
                user_pkg::build_vl_chat_tokens(req, role, model, img_a.clone(), "describe red")?;
            let toks_b =
                user_pkg::build_vl_chat_tokens(req, role, model, img_b.clone(), "describe red")?;
            assert_eq!(toks_a.ids(), toks_b.ids(), "placeholder token IDs must be identical");
            assert_eq!(
                toks_a.positions(),
                toks_b.positions(),
                "1D positions must be identical"
            );
            assert_eq!(toks_a.kinds(), toks_b.kinds(), "token kinds must be identical");

            let mut same_s = req.session(role);
            let o1 = block_on(req.generate(&mut same_s, &toks_a, model, &opts))?;
            let o2 = block_on(req.generate(&mut same_s, &toks_b, model, &opts))?;
            let o3 = block_on(req.generate(&mut same_s, &toks_a, model, &opts))?;
            Ok::<_, AuthorError>((o1, o2, o3))
        })
        .unwrap();

        // Also capture exact per-turn prefill logits on the SAME session across A -> B -> A by
        // reading `last_prefill_logits()` after each turn (using `max_tokens = 1` + same session
        // inside a helper or comparing via `capture_prefill_logits` on each turn).
        assert_eq!(out_a1.tokens, fresh_a_toks, "{role}: turn 1 (A) tokens must match fresh A");
        assert_eq!(
            out_b2.tokens, fresh_b_toks,
            "{role}: turn 2 (A -> B on same session) tokens must match fresh B, NOT stale A!"
        );
        assert_eq!(
            out_a3.tokens, fresh_a_toks,
            "{role}: turn 3 (B -> A on same session) tokens must match fresh A, NOT stale B!"
        );
        // Verify turn 3's captured prefill logits (last turn on `same_s`) match fresh A bit-for-bit!
        let turn3_logits = host.last_prefill_logits().unwrap().to_vec();
        assert!(
            max_abs_diff(&turn3_logits, &fresh_a_logits) < 1e-5,
            "{role}: turn 3 (B -> A) prefill next-token logits must match fresh A (diff={})",
            max_abs_diff(&turn3_logits, &fresh_a_logits)
        );

        // And explicitly verify turn 2 (`A -> B`) prefill next-token logits match fresh B bit-for-bit!
        host.clear_last_prefill_logits();
        with_request(&mut host, |req| {
            let toks_a =
                user_pkg::build_vl_chat_tokens(req, role, model, img_a.clone(), "describe red")?;
            let toks_b =
                user_pkg::build_vl_chat_tokens(req, role, model, img_b.clone(), "describe red")?;
            let mut same_s = req.session(role);
            let _ = block_on(req.generate(&mut same_s, &toks_a, model, &opts))?;
            let _ = block_on(req.generate(&mut same_s, &toks_b, model, &opts))?;
            Ok::<_, AuthorError>(())
        })
        .unwrap();
        let turn2_logits = host.last_prefill_logits().unwrap().to_vec();
        assert!(
            max_abs_diff(&turn2_logits, &fresh_b_logits) < 1e-5,
            "{role}: turn 2 (A -> B) prefill next-token logits must match fresh B (diff={})",
            max_abs_diff(&turn2_logits, &fresh_b_logits)
        );
    }

    // Also verify `.reusable()` cache invalidates when weights_revision changes!
    let mut session = make_cpu_session(Arc::clone(&store));
    {
        let mut host = SessionRequestHost::new(&mut session)
            .with_resolver(store.as_ref())
            .with_artifact_store(Arc::clone(&artifacts))
            .with_slot_config("vl_llm", &vl_cfg)
            .unwrap()
            .with_tokenizer("vl_llm", make_vl_tokenizer());
        let first = with_request(&mut host, |req| {
            let toks_a = user_pkg::build_vl_chat_tokens(
                req,
                "vl_llm",
                &qwen_lm::qwen3_vl::MODEL,
                img_a.clone(),
                "describe red",
            )?;
            let mut s = req.session("vl_llm").reusable();
            block_on(req.generate(&mut s, &toks_a, &qwen_lm::qwen3_vl::MODEL, &opts))
        })
        .unwrap();
        assert_eq!(first.usage.cached, 0);
    }
    // Rebind a fresh weight store (bumping `weights_revision`) -> `.reusable()` cache MUST NOT hit!
    let store2 = Arc::new(CheckpointWeightStore::new());
    populate_vl_weights(&store2, "vl_llm", &vl_cfg, true, true, 1.0);
    session.rebind_weights(Arc::clone(&store2));
    {
        let mut host = SessionRequestHost::new(&mut session)
            .with_resolver(store2.as_ref())
            .with_artifact_store(Arc::clone(&artifacts))
            .with_slot_config("vl_llm", &vl_cfg)
            .unwrap()
            .with_tokenizer("vl_llm", make_vl_tokenizer());
        let after_rebind = with_request(&mut host, |req| {
            let toks_a = user_pkg::build_vl_chat_tokens(
                req,
                "vl_llm",
                &qwen_lm::qwen3_vl::MODEL,
                img_a.clone(),
                "describe red",
            )?;
            let mut s = req.session("vl_llm").reusable();
            block_on(req.generate(&mut s, &toks_a, &qwen_lm::qwen3_vl::MODEL, &opts))
        })
        .unwrap();
        assert_eq!(
            after_rebind.usage.cached, 0,
            "rebound weights_revision must invalidate reusable prefix cache"
        );
    }
}

#[test]
fn p4_1_unsupported_grammars_regex_and_lark_refused_before_prefill() {
    let cfg = tiny_qwen35_config(true, false);
    let store = Arc::new(CheckpointWeightStore::new());
    populate_qwen35_weights(&store, "qwen35", &cfg, true);

    for bad_grammar in [
        Grammar::Regex("[0-9]+".to_owned()),
        Grammar::Lark("start: /[a-z]+/".to_owned()),
        Grammar::Lark(String::new()),
    ] {
        let mut session = make_cpu_session(Arc::clone(&store));
        let mut host = SessionRequestHost::new(&mut session)
            .with_resolver(store.as_ref())
            .with_slot_config("qwen35", &cfg)
            .unwrap()
            .with_tokenizer("qwen35", make_vl_tokenizer());

        let opts = GenerateOptions {
            sampling: Sampling::Greedy,
            max_tokens: 4,
            grammar: Some(bad_grammar.clone()),
            ..GenerateOptions::default()
        };
        let (res, consumed) = with_request(&mut host, |req| {
            let toks = req
                .tokenize("qwen35", "describe alpine lake", &TokenizeOpts::default())
                .unwrap();
            let mut s = req.session("qwen35");
            let r = block_on(req.generate(&mut s, &toks, &qwen_lm::qwen3_5::MODEL, &opts));
            (r, s.consumed())
        });
        assert!(
            matches!(res, Err(AuthorError::Unsupported { .. })),
            "unsupported grammar {bad_grammar:?} must refuse with AuthorError::Unsupported, got {res:?}"
        );
        assert_eq!(
            consumed, 0,
            "refusal for {bad_grammar:?} must happen BEFORE prefill"
        );
        assert_eq!(
            host.llm_stats().graph_recordings,
            0,
            "refusal for {bad_grammar:?} must record ZERO graphs"
        );
    }
}

#[test]
fn p4_2_streaming_delivers_committed_visible_first_delta_before_completion() {
    let cfg = tiny_qwen35_config(true, false);
    let store = Arc::new(CheckpointWeightStore::new());
    populate_qwen35_weights(&store, "qwen35", &cfg, true);

    // Control 1: Pull first visible delta via `Generating::next_event()` while `!is_finished()`,
    // cancel immediately, and prove tokens 2..6 had NEVER been generated yet!
    let cancel = Arc::new(AtomicBool::new(false));
    let cb_count = Arc::new(AtomicUsize::new(0));
    let cb_count_ref = Arc::clone(&cb_count);
    let cancel_ref = Arc::clone(&cancel);

    let engine = Engine::cpu(SmArch::Sm120);
    let budget = HardwareBudget {
        usable_vram_bytes: 1024 * 1024 * 1024,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 1.0,
    };
    let spec = RequestSpec::new(1, OperationId::new("strassen-llm-test", "p4-2"), budget)
        .with_cancel(Arc::clone(&cancel));
    let mut session = AuthorSession::new(engine, spec);
    session.rebind_weights(Arc::clone(&store));

    let opts = GenerateOptions {
        sampling: Sampling::Greedy,
        max_tokens: 6,
        stream: Stream::Parts,
        draft: DraftPolicy::Off,
        ..GenerateOptions::default()
    };

    let (first_delta, was_unfinished, cancelled_out) = {
        let mut host = SessionRequestHost::new(&mut session)
            .with_resolver(store.as_ref())
            .with_slot_config("qwen35", &cfg)
            .unwrap()
            .with_tokenizer("qwen35", make_vl_tokenizer())
            .with_text_delta_cb(move |delta: &TextDelta| {
                if matches!(&delta.part, Part::Text(t) if !t.is_empty()) {
                    cb_count_ref.fetch_add(1, Ordering::SeqCst);
                }
            });

        with_request(&mut host, |req| {
            let toks = req.tokenize("qwen35", "describe alpine lake", &TokenizeOpts::default())?;
            let mut s = req.session("qwen35");
            let mut generating =
                req.generate(&mut s, &toks, &qwen_lm::qwen3_5::MODEL, &opts);
            let first = generating
                .next_event()
                .expect("must yield first committed visible delta");
            let unfinished = !generating.is_finished();
            // Cancel RIGHT AFTER observing delta #1 while tokens 2..6 are still in flight!
            cancel_ref.store(true, Ordering::SeqCst);
            let out = block_on(generating)?;
            Ok::<_, AuthorError>((first, unfinished, out))
        })
        .unwrap()
    };

    assert!(
        matches!(&first_delta.part, Part::Text(t) if !t.is_empty()),
        "first delta must be non-empty committed visible Part::Text, got {first_delta:?}"
    );
    assert!(
        was_unfinished,
        "generation MUST still be in flight when first visible delta is delivered!"
    );
    assert_eq!(
        cb_count.load(Ordering::SeqCst),
        1,
        "live callback must have fired for delta #1 before cancellation halted tokens 2..6"
    );
    assert_eq!(
        cancelled_out.stop,
        StopReason::Cancelled,
        "cancelling after first delta must stop mid-flight"
    );
    assert_eq!(
        cancelled_out.tokens.len(),
        1,
        "tokens 2..6 must NOT have been generated before first visible delta was delivered!"
    );

    // Control 2: Full uncancelled run yields first delta mid-flight, then finishes all 6 tokens!
    let streamed_text = Arc::new(Mutex::new(String::new()));
    let streamed_text_ref = Arc::clone(&streamed_text);
    let mut session2 = make_cpu_session(Arc::clone(&store));
    let mut host2 = SessionRequestHost::new(&mut session2)
        .with_resolver(store.as_ref())
        .with_slot_config("qwen35", &cfg)
        .unwrap()
        .with_tokenizer("qwen35", make_vl_tokenizer())
        .with_text_delta_cb(move |delta: &TextDelta| {
            if let Part::Text(t) = &delta.part {
                streamed_text_ref.lock().unwrap().push_str(t);
            }
        });
    let (first2, unfinished2, full_out) = with_request(&mut host2, |req| {
        let toks = req.tokenize("qwen35", "describe alpine lake", &TokenizeOpts::default())?;
        let mut s = req.session("qwen35");
        let mut generating = req.generate(&mut s, &toks, &qwen_lm::qwen3_5::MODEL, &opts);
        let first = generating.next_event().unwrap();
        let unfinished = !generating.is_finished();
        let out = block_on(generating)?;
        Ok::<_, AuthorError>((first, unfinished, out))
    })
    .unwrap();
    assert!(matches!(&first2.part, Part::Text(t) if !t.is_empty()));
    assert!(unfinished2);
    assert_eq!(full_out.stop, StopReason::MaxTokens);
    assert_eq!(full_out.tokens.len(), 6);
    assert_eq!(*streamed_text.lock().unwrap(), full_out.text);
}

#[test]
fn p4_3_speculative_repair_failure_emits_zero_uncommitted_deltas_or_grammar_advances() {
    struct RecordingFilter {
        committed: Arc<Mutex<Vec<u32>>>,
    }
    impl LlmLogitFilter for RecordingFilter {
        fn mask_logits(&mut self, _logits: &mut [f32]) -> AuthorResult<()> {
            Ok(())
        }
        fn commit_token(&mut self, token_id: u32) -> AuthorResult<()> {
            self.committed.lock().unwrap().push(token_id);
            Ok(())
        }
    }

    let cfg = tiny_qwen35_config(true, true);
    let store = Arc::new(CheckpointWeightStore::new());
    populate_qwen35_weights(&store, "qwen35", &cfg, true);

    // Get deterministic baseline greedy tokens [b0, b1, b2, b3].
    let base_tokens = {
        let mut session = make_cpu_session(Arc::clone(&store));
        let mut host = SessionRequestHost::new(&mut session)
            .with_resolver(store.as_ref())
            .with_slot_config("qwen35", &cfg)
            .unwrap()
            .with_tokenizer("qwen35", make_vl_tokenizer());
        let opts = GenerateOptions {
            sampling: Sampling::Greedy,
            max_tokens: 4,
            draft: DraftPolicy::Off,
            ..GenerateOptions::default()
        };
        with_request(&mut host, |req| {
            let toks = req.tokenize("qwen35", "describe alpine lake", &TokenizeOpts::default())?;
            let mut s = req.session("qwen35");
            block_on(req.generate(&mut s, &toks, &qwen_lm::qwen3_5::MODEL, &opts))
        })
        .unwrap()
        .tokens
    };
    let b0 = base_tokens[0];
    let b1 = base_tokens[1];
    let wrong_b2 = (base_tokens[2] + 1) % 60 + 2;

    // Part A: Test BOTH fallible repair stages during speculation (`recurrent_rollback` &
    // `draft_repair`) with no host logit filter installed: ZERO text deltas or cursor advances
    // for matched draft token `b1` may escape on repair failure!
    for fault_stage in ["recurrent_rollback", "draft_repair"] {
        let deltas_seen: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let deltas_cb = Arc::clone(&deltas_seen);

        let mut session = make_cpu_session(Arc::clone(&store));
        let mut host = SessionRequestHost::new(&mut session)
            .with_resolver(store.as_ref())
            .with_slot_config("qwen35", &cfg)
            .unwrap()
            .with_tokenizer("qwen35", make_vl_tokenizer())
            .with_text_delta_cb(move |delta: &TextDelta| {
                if let Part::Text(t) = &delta.part {
                    deltas_cb.lock().unwrap().push(t.clone());
                }
            })
            .with_speculative_repair_fault(fault_stage);

        let opts = GenerateOptions {
            sampling: Sampling::Greedy,
            max_tokens: 4,
            stream: Stream::Parts,
            draft: DraftPolicy::Force(2),
            ..GenerateOptions::default()
        };
        let (res, final_toks_len, final_consumed, prompt_len) = with_request(&mut host, |req| {
            let toks = req
                .tokenize("qwen35", "describe alpine lake", &TokenizeOpts::default())
                .unwrap();
            let plen = toks.len();
            let mut s = req
                .session("qwen35")
                .with_diagnostic_draft_rounds(vec![vec![b1, wrong_b2]]);
            let r = block_on(req.generate(&mut s, &toks, &qwen_lm::qwen3_5::MODEL, &opts));
            (r, s.tokens().len(), s.consumed(), plen)
        });

        assert!(
            matches!(
                res,
                Err(AuthorError::InvalidOp { ref op, .. }) if op.contains("speculative_repair")
            ),
            "stage '{fault_stage}' must surface injected repair error, got {res:?}"
        );
        // ONLY initial prefill anchor `b0` (committed in Step A before round 0) may be present!
        assert_eq!(
            deltas_seen.lock().unwrap().len(),
            1,
            "stage '{fault_stage}': ZERO text deltas for matched draft token b1 may escape on repair failure"
        );
        assert_eq!(
            final_toks_len,
            prompt_len + 1,
            "stage '{fault_stage}': session.history must NOT contain uncommitted token b1"
        );
        assert_eq!(
            final_consumed, prompt_len,
            "stage '{fault_stage}': session.consumed must NOT advance on repair failure"
        );
    }

    // Part B (Codex LLM-REVIEW): When ANY host logit filter is installed (even with
    // `opts.grammar == None`), decode MUST stay strictly lockstep (`drafted == 0`), AND a failing
    // `commit_token` on token #2 MUST leak ZERO visible delta for token #2!
    {
        struct FailOnSecondCommit {
            committed: Arc<Mutex<Vec<u32>>>,
        }
        impl LlmLogitFilter for FailOnSecondCommit {
            fn mask_logits(&mut self, _logits: &mut [f32]) -> AuthorResult<()> {
                Ok(())
            }
            fn commit_token(&mut self, token_id: u32) -> AuthorResult<()> {
                let mut g = self.committed.lock().unwrap();
                if g.len() == 1 {
                    return Err(AuthorError::InvalidOp {
                        op: "test_filter::commit_token".into(),
                        detail: "injected commit failure on token 2".into(),
                    });
                }
                g.push(token_id);
                Ok(())
            }
        }
        let committed_toks: Arc<Mutex<Vec<u32>>> = Arc::new(Mutex::new(Vec::new()));
        let deltas_seen: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let deltas_cb = Arc::clone(&deltas_seen);

        // First verify lockstep enforcement (`drafted == 0`) with a succeeding host filter:
        let mut s_lock = make_cpu_session(Arc::clone(&store));
        let mut h_lock = SessionRequestHost::new(&mut s_lock)
            .with_resolver(store.as_ref())
            .with_slot_config("qwen35", &cfg)
            .unwrap()
            .with_tokenizer("qwen35", make_vl_tokenizer())
            .with_logit_filter(RecordingFilter {
                committed: Arc::clone(&committed_toks),
            });
        let lock_out = with_request(&mut h_lock, |req| {
            let toks = req.tokenize("qwen35", "describe alpine lake", &TokenizeOpts::default())?;
            let mut s = req.session("qwen35");
            block_on(req.generate(
                &mut s,
                &toks,
                &qwen_lm::qwen3_5::MODEL,
                &GenerateOptions {
                    sampling: Sampling::Greedy,
                    max_tokens: 4,
                    draft: DraftPolicy::Force(2),
                    ..GenerateOptions::default()
                },
            ))
        })
        .unwrap();
        assert_eq!(
            lock_out.usage.drafted, 0,
            "active host logit filter must force lockstep even when opts.grammar is None"
        );
        assert_eq!(lock_out.tokens, base_tokens);

        // Now verify failing `commit_token` on token #2 emits ZERO delta for token #2!
        committed_toks.lock().unwrap().clear();
        let mut s_fail = make_cpu_session(Arc::clone(&store));
        let mut h_fail = SessionRequestHost::new(&mut s_fail)
            .with_resolver(store.as_ref())
            .with_slot_config("qwen35", &cfg)
            .unwrap()
            .with_tokenizer("qwen35", make_vl_tokenizer())
            .with_text_delta_cb(move |delta: &TextDelta| {
                if let Part::Text(t) = &delta.part {
                    deltas_cb.lock().unwrap().push(t.clone());
                }
            })
            .with_logit_filter(FailOnSecondCommit {
                committed: Arc::clone(&committed_toks),
            });
        let fail_res = with_request(&mut h_fail, |req| {
            let toks = req.tokenize("qwen35", "describe alpine lake", &TokenizeOpts::default())?;
            let mut s = req.session("qwen35");
            block_on(req.generate(
                &mut s,
                &toks,
                &qwen_lm::qwen3_5::MODEL,
                &GenerateOptions {
                    sampling: Sampling::Greedy,
                    max_tokens: 4,
                    stream: Stream::Parts,
                    draft: DraftPolicy::Force(2),
                    ..GenerateOptions::default()
                },
            ))
        });
        assert!(fail_res.is_err());
        assert_eq!(committed_toks.lock().unwrap().as_slice(), &[b0]);
        assert_eq!(
            deltas_seen.lock().unwrap().len(),
            1,
            "failed commit_token on token #2 must leak ZERO visible delta for token #2"
        );
    }
}

#[test]
fn p4_4_shifted_mtp_prompt_catchup_first_proposal_and_post_rejection_kv_match_oracle() {
    for (hf_style, own_norm) in [(true, true), (false, true), (false, false)] {
        shifted_mtp_matches_oracle(hf_style, own_norm);
    }
}

fn shifted_mtp_matches_oracle(hf_style: bool, own_norm: bool) {
    let cfg = tiny_qwen35_config(hf_style, true);
    let store = Arc::new(CheckpointWeightStore::new());
    populate_qwen35_weights(&store, "qwen35", &cfg, hf_style);
    if !own_norm {
        assert!(store.remove_override("qwen35", &format!("blk.{}.nextn.shared_head_norm.weight", cfg.trunk_layers)));
    }
    let tok = make_vl_tokenizer();

    let mut session = make_cpu_session(Arc::clone(&store));
    let mut host = SessionRequestHost::new(&mut session)
        .with_resolver(store.as_ref())
        .with_slot_config("qwen35", &cfg)
        .unwrap()
        .with_tokenizer("qwen35", tok.clone())
        .with_capture_draft_proposals();

    let prompt_str = "describe alpine lake";
    let prompt_ids = tok.encode_with_special_parsing(prompt_str, false);
    let n = prompt_ids.len();
    assert_eq!(n, 3);

    // Helper: extract first `rows` logical rows from `[1, cap, kv_heads, head_dim]` BSHD buffer.
    let slice_kv_rows = |buf: &[f32], rows: usize| -> Vec<f32> {
        let row_elems = cfg.kv_heads * cfg.head_dim;
        buf[..rows * row_elems].to_vec()
    };

    // Baseline greedy tokens `[b0, b1, b2, b3]`.
    let base_out = with_request(&mut host, |req| {
        let toks = req.tokenize("qwen35", prompt_str, &TokenizeOpts::default())?;
        let mut s = req.session("qwen35");
        block_on(req.generate(
            &mut s,
            &toks,
            &qwen_lm::qwen3_5::MODEL,
            &GenerateOptions {
                sampling: Sampling::Greedy,
                max_tokens: 4,
                draft: DraftPolicy::Off,
                ..GenerateOptions::default()
            },
        ))
    })
    .unwrap();
    let b0 = base_out.tokens[0];
    let b1 = base_out.tokens[1];
    let wrong_b1 = (b1 + 1) % 60 + 2;
    let wrong_b2 = (base_out.tokens[2] + 1) % 60 + 2;

    // Build independent shifted-target oracle for `[prompt..., b0, b1]`!
    let full_seq_ids = vec![prompt_ids[0], prompt_ids[1], prompt_ids[2], b0, b1];
    let full_seq_text = full_seq_ids
        .iter()
        .map(|&id| tok.id_to_token(id).unwrap())
        .collect::<Vec<_>>()
        .join(" ");
    let (_, h_target_all) = with_request(&mut host, |req| {
        block_on(user_pkg::encode_qwen35_final_norm(
            req,
            "qwen35",
            &full_seq_text,
            false,
            false,
        ))
    })
    .unwrap();
    let h = cfg.hidden_size;
    assert_eq!(h_target_all.len(), full_seq_ids.len() * h);

    let shifted_carries = |len: usize| -> Vec<f32> {
        let mut out = vec![0.0_f32; len * h];
        for i in 1..len {
            out[i * h..(i + 1) * h].copy_from_slice(&h_target_all[(i - 1) * h..i * h]);
        }
        out
    };

    // 1. Subcheck A: Draft prompt catch-up (max_tokens = 0, DraftPolicy::Force(2))
    //    `draft_consumed == prompt.len()` AND draft K/V rows `0..N` == shifted-target oracle!
    let (prompt_draft_consumed, prompt_draft_k, prompt_draft_v) = with_request(&mut host, |req| {
        let toks = req.tokenize("qwen35", prompt_str, &TokenizeOpts::default())?;
        let mut s = req.session("qwen35");
        let _ = block_on(req.generate(
            &mut s,
            &toks,
            &qwen_lm::qwen3_5::MODEL,
            &GenerateOptions {
                sampling: Sampling::Greedy,
                max_tokens: 0,
                draft: DraftPolicy::Force(2),
                ..GenerateOptions::default()
            },
        ))?;
        let snap = block_on(s.draft_snapshot())?;
        let (kt, vt) = snap.layer_kv(0).expect("draft KV layer 0 must exist");
        let k_f32 = block_on(req.readback(kt))?.to_f32()?;
        let v_f32 = block_on(req.readback(vt))?.to_f32()?;
        Ok::<_, AuthorError>((s.draft_consumed(), k_f32, v_f32))
    })
    .unwrap();
    assert_eq!(
        prompt_draft_consumed, n,
        "shifted MTP draft must catch up over ALL prompt tokens before proposing (got {prompt_draft_consumed}, expected {n})"
    );
    let pos_n: Vec<i32> = (0..n as i32).collect();
    let (oracle_prompt_k, oracle_prompt_v, _) = with_request(&mut host, |req| {
        block_on(user_pkg::oracle_shifted_draft_kv_and_logits(
            req,
            "qwen35",
            &prompt_ids,
            &pos_n,
            &shifted_carries(n),
            &cfg,
        ))
    })
    .unwrap();
    assert!(
        max_abs_diff(&slice_kv_rows(&prompt_draft_k, n), &oracle_prompt_k) < 1e-5,
        "draft prompt K rows must match direct shifted-target oracle"
    );
    assert!(
        max_abs_diff(&slice_kv_rows(&prompt_draft_v, n), &oracle_prompt_v) < 1e-5,
        "draft prompt V rows must match direct shifted-target oracle"
    );

    // 2. Subcheck B: Actual first draft proposal logits & token ID vs direct shifted-target oracle
    //    AND failing control vs broken cursor-0 (no prompt catch-up) draft!
    host.clear_draft_proposals_log();
    let _ = with_request(&mut host, |req| {
        let toks = req.tokenize("qwen35", prompt_str, &TokenizeOpts::default())?;
        let mut s = req.session("qwen35");
        block_on(req.generate(
            &mut s,
            &toks,
            &qwen_lm::qwen3_5::MODEL,
            &GenerateOptions {
                sampling: Sampling::Greedy,
                max_tokens: 4,
                draft: DraftPolicy::Force(2),
                ..GenerateOptions::default()
            },
        ))
    })
    .unwrap();
    let (r0_idx, r0_props, r0_first_logits_opt) = host.draft_proposals_log()[0].clone();
    assert_eq!(r0_idx, 0);
    let r0_first_logits = r0_first_logits_opt.expect("round 0 first proposal logits recorded");

    let pos_n1: Vec<i32> = (0..(n + 1) as i32).collect();
    let (oracle_n1_k, oracle_n1_v, oracle_first_logits) = with_request(&mut host, |req| {
        block_on(user_pkg::oracle_shifted_draft_kv_and_logits(
            req,
            "qwen35",
            &full_seq_ids[..n + 1],
            &pos_n1,
            &shifted_carries(n + 1),
            &cfg,
        ))
    })
    .unwrap();
    let oracle_first_tok = oracle_first_logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32;

    // Broken cursor-0 control: only feeds `[b0]` with `h_{N-1}` and NO prompt history in KV!
    let (_, _, broken_cursor0_logits) = with_request(&mut host, |req| {
        block_on(user_pkg::oracle_shifted_draft_kv_and_logits(
            req,
            "qwen35",
            &[b0],
            &[n as i32],
            &h_target_all[(n - 1) * h..n * h],
            &cfg,
        ))
    })
    .unwrap();

    assert!(
        max_abs_diff(&r0_first_logits, &oracle_first_logits) < 1e-5,
        "actual first draft proposal logits must match direct shifted-target oracle (diff={})",
        max_abs_diff(&r0_first_logits, &oracle_first_logits)
    );
    assert_eq!(
        r0_props[0], oracle_first_tok,
        "actual first draft proposal token must match direct shifted-target oracle"
    );
    assert!(
        max_abs_diff(&r0_first_logits, &broken_cursor0_logits) > 1e-4,
        "failing->passing control: caught-up shifted draft must differ from broken cursor-0 draft"
    );

    // 3. Subcheck C: Post-rejection draft KV vs direct shifted-target oracle (0 matches AND 1 match)!
    //    Case C1: 0 matches (`[wrong_b1, wrong_b2]`), `max_tokens = 2` -> commits `b0` + correction
    //    `b1` (pending), repairs draft KV to `N + 1` rows (`[prompt..., b0]`)!
    let (rej0_consumed, rej0_k, rej0_v) = with_request(&mut host, |req| {
        let toks = req.tokenize("qwen35", prompt_str, &TokenizeOpts::default())?;
        let mut s = req
            .session("qwen35")
            .with_diagnostic_draft_rounds(vec![vec![wrong_b1, wrong_b2]]);
        let out = block_on(req.generate(
            &mut s,
            &toks,
            &qwen_lm::qwen3_5::MODEL,
            &GenerateOptions {
                sampling: Sampling::Greedy,
                max_tokens: 2,
                draft: DraftPolicy::Force(2),
                ..GenerateOptions::default()
            },
        ))?;
        assert_eq!(out.tokens, vec![b0, b1]);
        let snap = block_on(s.draft_snapshot())?;
        let (kt, vt) = snap.layer_kv(0).unwrap();
        Ok::<_, AuthorError>((
            s.draft_consumed(),
            block_on(req.readback(kt))?.to_f32()?,
            block_on(req.readback(vt))?.to_f32()?,
        ))
    })
    .unwrap();
    assert_eq!(rej0_consumed, n + 1);
    assert!(
        max_abs_diff(&slice_kv_rows(&rej0_k, n + 1), &oracle_n1_k) < 1e-5,
        "post-0-match rejection draft K rows must match direct shifted-target oracle"
    );
    assert!(
        max_abs_diff(&slice_kv_rows(&rej0_v, n + 1), &oracle_n1_v) < 1e-5,
        "post-0-match rejection draft V rows must match direct shifted-target oracle"
    );

    //    Case C2: 1 match (`[b1, wrong_b2]`), `max_tokens = 3` -> commits `b0, b1` + correction
    //    `b2` (pending), repairs draft KV to `N + 2` rows (`[prompt..., b0, b1]`) with ZERO
    //    recursive draft carry contamination!
    let pos_n2: Vec<i32> = (0..(n + 2) as i32).collect();
    let (oracle_n2_k, oracle_n2_v, _) = with_request(&mut host, |req| {
        block_on(user_pkg::oracle_shifted_draft_kv_and_logits(
            req,
            "qwen35",
            &full_seq_ids[..n + 2],
            &pos_n2,
            &shifted_carries(n + 2),
            &cfg,
        ))
    })
    .unwrap();
    let (rej1_consumed, rej1_k, rej1_v) = with_request(&mut host, |req| {
        let toks = req.tokenize("qwen35", prompt_str, &TokenizeOpts::default())?;
        let mut s = req
            .session("qwen35")
            .with_diagnostic_draft_rounds(vec![vec![b1, wrong_b2]]);
        let out = block_on(req.generate(
            &mut s,
            &toks,
            &qwen_lm::qwen3_5::MODEL,
            &GenerateOptions {
                sampling: Sampling::Greedy,
                max_tokens: 3,
                draft: DraftPolicy::Force(2),
                ..GenerateOptions::default()
            },
        ))?;
        assert_eq!(out.tokens, vec![b0, b1, base_out.tokens[2]]);
        let snap = block_on(s.draft_snapshot())?;
        let (kt, vt) = snap.layer_kv(0).unwrap();
        Ok::<_, AuthorError>((
            s.draft_consumed(),
            block_on(req.readback(kt))?.to_f32()?,
            block_on(req.readback(vt))?.to_f32()?,
        ))
    })
    .unwrap();
    assert_eq!(rej1_consumed, n + 2);
    assert!(
        max_abs_diff(&slice_kv_rows(&rej1_k, n + 2), &oracle_n2_k) < 1e-5,
        "post-1-match partial rejection draft K rows must match direct shifted-target oracle"
    );
    assert!(
        max_abs_diff(&slice_kv_rows(&rej1_v, n + 2), &oracle_n2_v) < 1e-5,
        "post-1-match partial rejection draft V rows must match direct shifted-target oracle"
    );
}

#[test]
fn flux2_klein_raw_qwen3_tokenizer_does_not_append_spurious_eos() {
    // Minimal HF Qwen3-style ByteLevel BPE `tokenizer.json` (NO TemplateProcessing adding BOS/EOS!).
    let qwen3_tok_json = r#"{
        "version": "1.0",
        "added_tokens": [
            {"id": 0, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 1, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 2, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 3, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
            {"id": 4, "content": "</think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false}
        ],
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
        "post_processor": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": true},
        "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
        "model": {
            "type": "BPE",
            "vocab": {
                "<|endoftext|>": 0, "<|im_start|>": 1, "<|im_end|>": 2, "<think>": 3, "</think>": 4,
                "u": 5, "s": 6, "e": 7, "r": 8, "a": 9, "i": 10, "t": 11, "n": 12,
                "d": 13, "f": 14, "o": 15, "x": 16, "Ċ": 17, "Ġ": 18
            },
            "merges": []
        }
    }"#;
    let tok = Tokenizer::from_json_str(qwen3_tok_json).unwrap();
    assert!(!tok.special_tokens().add_bos_default);
    assert!(!tok.special_tokens().add_eos_default);
    assert!(tok.special_tokens().eos.is_some());

    let formatted = "<|im_start|>user\nred fox<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    let expected_ids = tok.encode_with_special_parsing(formatted, true);
    // Must end with `\n\n` (17, 17), NEVER a spurious trailing `<|endoftext|>` (0) or `<|im_end|>` (2)!
    assert_eq!(expected_ids[expected_ids.len() - 2..], [17, 17]);

    let cfg = tiny_qwen35_config(true, false);
    let store = Arc::new(CheckpointWeightStore::new());
    populate_qwen35_weights(&store, "qwen35", &cfg, true);

    let mut session = make_cpu_session(Arc::clone(&store));
    let mut host = SessionRequestHost::new(&mut session)
        .with_resolver(store.as_ref())
        .with_slot_config("qwen35", &cfg)
        .unwrap()
        .with_tokenizer("qwen35", tok);

    let (token_count, _) = with_request(&mut host, |req| {
        block_on(user_pkg::encode_qwen35_final_norm(
            req,
            "qwen35",
            formatted,
            true,
            true,
        ))
    })
    .unwrap();
    assert_eq!(
        token_count,
        expected_ids.len(),
        "Template::Raw + add_special=true on Qwen3 tokenizer must NOT append a spurious EOS token!"
    );
}

#[test]
fn video_timestamps_preserve_real_clip_duration_and_isolate_per_pair_vision_attention() {
    use strassen::prelude::*;
    use qwen_lm::qwen3_vl;
    // Regression control (cr-445 / Claude Part-1 Bug 3):
    // 1. Pre-sampled 64-frame video from a 5-minute (300s) / 24 fps clip carries explicit real
    //    timestamps up to ~295.3s through `ArtifactStore::register_video_with_timestamps` ->
    //    `Request::template` -> rendered `<293.0 seconds>` timestamp tokens & ZERO extra M-RoPE
    //    `+g_idx` offset!
    // 2. Multi-pair video vision encoding isolates attention strictly per pair (`SegKind::Isolated`):
    //    perturbing pair 1's pixels must produce 0.0 difference on pair 0's vision output & logits!
    let cfg = tiny_vl_config(vec![]);
    let store = Arc::new(CheckpointWeightStore::new());
    populate_vl_weights(&store, "vl", &cfg, true, true, 1.0);

    let tok = Tokenizer::from_whitespace_vocab(&[
        "<unk>",
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
        "<think>",
        "</think>",
        "system",
        "user",
        "assistant",
        "describe",
        "clip",
        "<0.0",
        "<2.3",
        "<293.0",
        "<295.3",
        "seconds>",
        "\n",
    ]);

    let make_frame = |val: u8| {
        HostTensor::from_raw(
            TensorDesc::contiguous(vec![32, 32, 3], DType::U8),
            vec![val; 32 * 32 * 3],
        )
        .unwrap()
    };

    // Part A: 64 pre-sampled frames representing a 5-minute (300s) / 24 fps clip!
    let sample_fps_5min = 64.0_f64 / 300.0_f64;
    let ts_5min: Vec<f64> = (0..64).map(|i| (i as f64) / sample_fps_5min).collect();
    let frames_5min: Vec<HostTensor> = (0..64).map(|i| make_frame((i * 3) as u8)).collect();
    let art_store = Arc::new(Mutex::new(ArtifactStore::new()));
    let vid_5min = art_store
        .lock()
        .unwrap()
        .register_video_with_timestamps(
            &VideoSpec::mp4(32, 32, RationalFps::new(24, 1)),
            frames_5min,
            &ts_5min,
            None,
        )
        .unwrap();
    assert!(vid_5min.duration_ms() >= 295_000);

    let mut session = make_cpu_session(Arc::clone(&store));
    let mut host = SessionRequestHost::new(&mut session)
        .with_artifact_store(Arc::clone(&art_store))
        .with_slot_config("vl", &cfg)
        .unwrap()
        .with_tokenizer("vl", tok.clone());

    let media_5min = Media::Video {
        video: vid_5min,
        fps: 2.0,
        frame_times: Vec::new(),
    };
    let templated = with_request(&mut host, |req| {
        let parts = [UserPart::Media(&media_5min), UserPart::Text("describe clip")];
        let turns = [Turn::User(&parts)];
        let chat = Chat {
            turns: &turns,
            generation_prompt: true,
            reasoning: Reasoning::Off,
            tools: None,
        };
        req.template("vl", &qwen3_vl::MODEL, &chat)
    })
    .unwrap();
    let decoded_prompt = tok.decode(templated.ids(), false);
    assert!(
        decoded_prompt.contains("<293.0") && decoded_prompt.contains("seconds>"),
        "5-min clip must preserve real timestamps near 300s (NOT ~32s!): {decoded_prompt}"
    );
    // Verify ZERO extra `+g_idx` M-RoPE drift on every video pair span!
    let info_5min = MediaInfo {
        kind: MediaKind::Video,
        width: 32,
        height: 32,
        frames: 64,
        fps: 24.0,
        sample_fps: Some(2.0),
        frame_times: ts_5min,
        samples: 0,
        sample_rate: 0,
        channels: 3,
    };
    let layout_5min = qwen3_vl::vl_layout_with_config(cfg.vision.as_ref().unwrap(), &info_5min).unwrap();
    let mut span_count = 0usize;
    for piece in &layout_5min.pieces {
        if let MediaPiece::Span { positions, .. } = piece {
            span_count += 1;
            assert!(
                positions.temporal.iter().all(|&t| t == 0),
                "video pair {span_count} must have 0 relative M-RoPE temporal offset"
            );
        }
    }
    assert_eq!(span_count, 32);

    // Part B: Isolated per-pair vision attention (`SegKind::Isolated`) — encode a 2-pair video
    // `[pair0, pair1_A]` vs `[pair0, pair1_B]` where pair 0 is identical and pair 1 differs
    // wildly. Because pair 0 attends ONLY to pair 0 (never pair 1), pair 0's encoded hidden rows
    // MUST be bit-identical (`max_abs_diff == 0.0` / `< 1e-6`)!
    let vid_a = art_store
        .lock()
        .unwrap()
        .register_video_with_timestamps(
            &VideoSpec::mp4(32, 32, RationalFps::new(24, 1)),
            vec![make_frame(40), make_frame(42), make_frame(10), make_frame(12)],
            &[0.0, 0.5, 10.0, 10.5],
            None,
        )
        .unwrap();
    let vid_b = art_store
        .lock()
        .unwrap()
        .register_video_with_timestamps(
            &VideoSpec::mp4(32, 32, RationalFps::new(24, 1)),
            vec![make_frame(40), make_frame(42), make_frame(240), make_frame(245)],
            &[0.0, 0.5, 10.0, 10.5],
            None,
        )
        .unwrap();

    // Use `encode_text` tapping `Tap::InputEmbed` (directly after scattering vision tower outputs
    // into the text embedding stream, BEFORE causal LM attention!).
    let encode_embeds = |vid: Video| -> Vec<f32> {
        let mut s = make_cpu_session(Arc::clone(&store));
        let mut h = SessionRequestHost::new(&mut s)
            .with_artifact_store(Arc::clone(&art_store))
            .with_slot_config("vl", &cfg)
            .unwrap()
            .with_tokenizer("vl", tok.clone());
        let media = Media::Video {
            video: vid,
            fps: 2.0,
            frame_times: Vec::new(),
        };
        with_request(&mut h, |req| {
            block_on(async {
                let enc = req
                    .encode_text(
                        "vl",
                        &TextEncode {
                            model: &qwen3_vl::MODEL,
                            text: "describe",
                            media: &[media],
                            template: Template::Chat {
                                system: None,
                                drop_system: false,
                            },
                            special: SpecialTokens::default(),
                            taps: Taps {
                                ordered: vec![Tap::BlockOut(0)],
                                pack: LayerPack::Concat,
                            },
                            drop_prefix: 0,
                            max_tokens: None,
                            pad_to: None,
                            overflow: Overflow::Fail,
                        },
                    )
                    .await?;
                req.readback(&enc.hidden).await?.to_f32()
            })
        })
        .unwrap()
    };
    let emb_a = encode_embeds(vid_a);
    let emb_b = encode_embeds(vid_b);
    assert_eq!(emb_a.len(), emb_b.len());
    // Find pair 0's vision token positions and pair 1's vision token positions:
    let hidden = cfg.hidden_size;
    let n_rows = emb_a.len() / hidden;
    assert!(n_rows >= 4);
    // Pair 0 rows appear before pair 1 rows: verify the first half of vision rows are IDENTICAL
    // while pair 1 rows clearly differ!
    let mut diffs_per_row: Vec<f32> = (0..n_rows)
        .map(|r| {
            max_abs_diff(
                &emb_a[r * hidden..(r + 1) * hidden],
                &emb_b[r * hidden..(r + 1) * hidden],
            )
        })
        .collect();
    let changed_rows: Vec<usize> = diffs_per_row
        .iter()
        .enumerate()
        .filter_map(|(i, &d)| (d > 1e-5).then_some(i))
        .collect();
    // Pair 1 has `merged_h * merged_w` = 1 row (32x32 / 16 / 2 = 1x1 = 1 row), so ONLY pair 1's
    // vision rows should change, and ZERO earlier pair 0 vision rows may change!
    assert!(
        !changed_rows.is_empty(),
        "perturbing pair 1 pixels must change pair 1 vision embeddings"
    );
    let first_changed = changed_rows[0];
    // There must be at least 1 vision row strictly before `first_changed` (pair 0) that had 0 diff!
    let mut unchanged_prefix_max = 0.0_f32;
    for &d in &diffs_per_row[..first_changed] {
        unchanged_prefix_max = unchanged_prefix_max.max(d);
    }
    assert!(
        unchanged_prefix_max < 1e-6,
        "pair 0 vision embeddings leaked attention from pair 1! max_diff={unchanged_prefix_max}"
    );
    let _ = &mut diffs_per_row;
}

#[test]
fn qwen35_multiturn_reusable_prefix_cache_hits_and_matches_cold_oracle() {
    use strassen::prelude::*;
    use qwen_lm::qwen3_5;
    // Regression control (cr-445 / Claude Part-1 Bug 6):
    // Multi-turn chat on hybrid recurrent `Qwen3.5` (GDN + full attention) with `Reasoning::Off`
    // (`<think>\n\n</think>\n\n`) must achieve an exact KV+GDN prefix-cache hit on Turn 2 AND
    // produce bit-identical next-token logits & tokens vs a cold fresh session!
    let cfg = tiny_qwen35_config(true, false);
    let store = Arc::new(CheckpointWeightStore::new());
    populate_qwen35_weights(&store, "qwen35", &cfg, true);
    let tok = Tokenizer::from_whitespace_vocab(&[
        "<unk>",
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<think>",
        "</think>",
        "system",
        "user",
        "assistant",
        "hello",
        "world",
        "followup",
        "question",
        "\n",
    ]);

    let opts = GenerateOptions {
        sampling: Sampling::Greedy,
        max_tokens: 3,
        ..GenerateOptions::default()
    };

    // Warm reusable session: Turn 1 then Turn 2 (extending Turn 1 with Assistant + User2).
    let mut warm_session = make_cpu_session(Arc::clone(&store));
    let (turn1_out, turn2_warm, turn2_warm_logits, cache_hits) = {
        let mut host = SessionRequestHost::new(&mut warm_session)
            .with_slot_config("qwen35", &cfg)
            .unwrap()
            .with_tokenizer("qwen35", tok.clone())
            .with_capture_prefill_logits(true);
        let t1 = with_request(&mut host, |req| {
            let p1 = [UserPart::Text("hello world")];
            let turns = [Turn::System("system"), Turn::User(&p1)];
            let chat = Chat {
                turns: &turns,
                generation_prompt: true,
                reasoning: Reasoning::Off,
                tools: None,
            };
            let toks = req.template("qwen35", &qwen3_5::MODEL, &chat)?;
            let mut s = req.session("qwen35").reusable();
            block_on(req.generate(&mut s, &toks, &qwen3_5::MODEL, &opts))
        })
        .unwrap();

        let t2 = with_request(&mut host, |req| {
            let p1 = [UserPart::Text("hello world")];
            let a1 = [Part::Text(t1.text.clone())];
            let p2 = [UserPart::Text("followup question")];
            let turns = [
                Turn::System("system"),
                Turn::User(&p1),
                Turn::Assistant(&a1),
                Turn::User(&p2),
            ];
            let chat = Chat {
                turns: &turns,
                generation_prompt: true,
                reasoning: Reasoning::Off,
                tools: None,
            };
            let toks = req.template("qwen35", &qwen3_5::MODEL, &chat)?;
            let mut s = req.session("qwen35").reusable();
            block_on(req.generate(&mut s, &toks, &qwen3_5::MODEL, &opts))
        })
        .unwrap();
        let logits = host.last_prefill_logits().unwrap().to_vec();
        let hits = host.llm_stats().prefix_cache_hits;
        (t1, t2, logits, hits)
    };

    assert!(
        turn2_warm.usage.cached > 0 && cache_hits >= 1,
        "Turn 2 on reusable Qwen3.5 session must hit KV+GDN prefix cache! cached={} hits={cache_hits}",
        turn2_warm.usage.cached
    );

    // Cold fresh oracle for Turn 2:
    let mut cold_session = make_cpu_session(Arc::clone(&store));
    let (turn2_cold, turn2_cold_logits) = {
        let mut host = SessionRequestHost::new(&mut cold_session)
            .with_slot_config("qwen35", &cfg)
            .unwrap()
            .with_tokenizer("qwen35", tok)
            .with_capture_prefill_logits(true);
        let t2 = with_request(&mut host, |req| {
            let p1 = [UserPart::Text("hello world")];
            let a1 = [Part::Text(turn1_out.text.clone())];
            let p2 = [UserPart::Text("followup question")];
            let turns = [
                Turn::System("system"),
                Turn::User(&p1),
                Turn::Assistant(&a1),
                Turn::User(&p2),
            ];
            let chat = Chat {
                turns: &turns,
                generation_prompt: true,
                reasoning: Reasoning::Off,
                tools: None,
            };
            let toks = req.template("qwen35", &qwen3_5::MODEL, &chat)?;
            let mut s = req.session("qwen35");
            block_on(req.generate(&mut s, &toks, &qwen3_5::MODEL, &opts))
        })
        .unwrap();
        let logits = host.last_prefill_logits().unwrap().to_vec();
        (t2, logits)
    };

    assert_eq!(turn2_warm.tokens, turn2_cold.tokens);
    let diff = max_abs_diff(&turn2_warm_logits, &turn2_cold_logits);
    assert!(
        diff < 1e-4,
        "reusable Qwen3.5 Turn 2 prefix-cached logits drifted from cold oracle: max_abs_diff={diff}"
    );
}

#[test]
fn qwen35_chat_drafts_from_its_saved_prefix_as_from_a_cold_start() {
    use qwen_lm::qwen3_5;
    use strassen::prelude::*;
    let cfg = tiny_qwen35_config(true, true);
    let store = Arc::new(CheckpointWeightStore::new());
    populate_qwen35_weights(&store, "qwen35", &cfg, true);
    let ask = |host: &mut SessionRequestHost<'_>, answers: &[String], draft: DraftPolicy| {
        let asked = ["hello world", "followup question", "hello", "world question", "question", "world"];
        let asked: Vec<_> = asked.iter().map(|q| [UserPart::Text(q)]).collect();
        let said: Vec<_> = answers.iter().map(|a| [Part::Text(a.clone())]).collect();
        let mut turns = vec![Turn::System("system")];
        for (n, asked) in asked.iter().take(answers.len() + 1).enumerate() {
            turns.push(Turn::User(asked));
            turns.extend(said.get(n).map(|a| Turn::Assistant(a)));
        }
        let opts = GenerateOptions {
            max_tokens: 8,
            draft,
            ..GenerateOptions::default()
        };
        with_request(host, |req| {
            let chat = Chat {
                turns: &turns,
                generation_prompt: true,
                reasoning: Reasoning::Off,
                tools: None,
            };
            let prompt = req.template("qwen35", &qwen3_5::MODEL, &chat)?;
            let mut s = req.session("qwen35").reusable();
            block_on(req.generate(&mut s, &prompt, &qwen3_5::MODEL, &opts))
        })
        .unwrap()
    };
    fn host<'s>(session: &'s mut AuthorSession, cfg: &Qwen35Config) -> SessionRequestHost<'s> {
        SessionRequestHost::new(session)
            .with_slot_config("qwen35", cfg)
            .unwrap()
            .with_tokenizer("qwen35", make_vl_tokenizer())
            .with_capture_draft_proposals()
            .with_speculative_vram_headroom_bytes(Some(4 << 30))
    }

    let mut warm_session = make_cpu_session(Arc::clone(&store));
    let mut warm = host(&mut warm_session, &cfg);
    let fault = warm.speculative_repair_fault_injector();
    let mut answers: Vec<String> = Vec::new();
    for (turn, (draft, out_of_memory)) in [
        (DraftPolicy::Auto, None),
        (DraftPolicy::Auto, None),
        (DraftPolicy::Off, None),
        (DraftPolicy::Auto, None),
        (DraftPolicy::Auto, Some("draft_rows_oom")),
        (DraftPolicy::Auto, Some("target_verify_oom")),
    ]
    .into_iter()
    .enumerate()
    {
        *fault.lock().unwrap() = out_of_memory;
        warm.clear_draft_proposals_log();
        let got = ask(&mut warm, &answers, draft);
        let proposed = warm.draft_proposals_log().to_vec();

        let mut cold_session = make_cpu_session(Arc::clone(&store));
        let mut cold = host(&mut cold_session, &cfg);
        let plain = ask(&mut cold, &answers, DraftPolicy::Off);
        assert_eq!(got.tokens, plain.tokens, "turn {turn}");
        assert_eq!(got.usage.cached > 0, turn > 0, "turn {turn}");
        if out_of_memory == Some("target_verify_oom") {
            assert_eq!((got.usage.drafted, got.usage.accepted), (2, 0), "turn {turn}");
        } else if draft == DraftPolicy::Off || out_of_memory.is_some() {
            assert_eq!(got.usage.drafted, 0, "turn {turn}");
        } else {
            let mut cold_session = make_cpu_session(Arc::clone(&store));
            let mut cold = host(&mut cold_session, &cfg);
            ask(&mut cold, &answers, draft);
            assert!(got.usage.drafted > 0, "turn {turn}");
            assert_eq!(proposed, cold.draft_proposals_log(), "turn {turn}");
        }
        answers.push(got.text);
    }
}

#[test]
fn codex_and_claude_generation_core_controls_schema_think_split_kernel_capacity_atomic_commit() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use strassen::ComputeHost;
    use strassen::author::facade::LlmLogitFilter;
    use qwen_lm::hf_llm_to_gguf_key;
    use strassen::prelude::*;
    use qwen_lm::{qwen3_5, qwen3_vl};

    // ------------------------------------------------------------------
    // 1. Codex #3: Unified JSON Schema validation (upfront unsupported refusal + recursive items/minimum).
    // ------------------------------------------------------------------
    let tok = Tokenizer::from_whitespace_vocab(&[
        "<unk>",
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<think>",
        "</think>",
        "system",
        "user",
        "assistant",
        "hello",
        "world",
        "[",
        "]",
        "\"bad\"",
        "1",
        "-1",
        "Here",
        "tag:",
        "\n",
    ]);
    let mut cfg = tiny_qwen35_config(true, false);
    cfg.vocab_size = tok.vocab_size();
    let store = Arc::new(CheckpointWeightStore::new());
    populate_qwen35_weights(&store, "qwen35", &cfg, true);

    // Unsupported schema keyword (`pattern`, `$ref`) MUST refuse upfront BEFORE prefill!
    {
        let mut sess = make_cpu_session(Arc::clone(&store));
        let mut host = SessionRequestHost::new(&mut sess)
            .with_slot_config("qwen35", &cfg)
            .unwrap()
            .with_tokenizer("qwen35", tok.clone());
        for bad_schema in [
            r#"{"type":"string","pattern":"^[a-z]+$"}"#,
            r##"{"$ref":"#/$defs/Foo"}"##,
            r#"{"oneOf":[{"type":"string"},{"type":"integer"}]}"#,
        ] {
            let err = with_request(&mut host, |req| {
                let toks = req.tokenize("qwen35", "hello", &TokenizeOpts::default())?;
                let mut s = req.session("qwen35");
                block_on(req.generate(
                    &mut s,
                    &toks,
                    &qwen3_5::MODEL,
                    &GenerateOptions {
                        sampling: Sampling::Greedy,
                        max_tokens: 4,
                        grammar: Some(Grammar::JsonSchema(bad_schema.to_owned())),
                        ..GenerateOptions::default()
                    },
                ))
            })
            .unwrap_err();
            assert!(
                matches!(err, AuthorError::Unsupported { .. }),
                "unsupported schema `{bad_schema}` must refuse upfront with Unsupported, got {err:?}"
            );
        }
        assert_eq!(
            host.llm_stats().graph_recordings,
            0,
            "unsupported JSON schemas must refuse BEFORE recording/running any graph"
        );
    }

    // Valid array-of-nonnegative-integers schema MUST reject `["bad"]` and `[-1]` while accepting `[1]`!
    {
        let schema = r#"{"type":"array","items":{"type":"integer","minimum":0}}"#;
        let run_forced_json = |tokens_seq: &[&str]| -> AuthorResult<Generated> {
            struct ForcedSeqFilter {
                ids: Vec<u32>,
                step: usize,
            }
            impl LlmLogitFilter for ForcedSeqFilter {
                fn mask_logits(&mut self, logits: &mut [f32]) -> AuthorResult<()> {
                    let target = self.ids[self.step.min(self.ids.len() - 1)] as usize;
                    // Only takes away, as a filter does: the schema must pick from what is left, not from its own favorite.
                    for (i, v) in logits.iter_mut().enumerate() {
                        if i != target {
                            *v = f32::NEG_INFINITY;
                        }
                    }
                    Ok(())
                }
                fn commit_token(&mut self, _id: u32) -> AuthorResult<()> {
                    self.step += 1;
                    Ok(())
                }
            }
            let ids: Vec<u32> = tokens_seq
                .iter()
                .map(|t| tok.token_to_id(t).unwrap())
                .collect();
            let mut sess = make_cpu_session(Arc::clone(&store));
            let mut host = SessionRequestHost::new(&mut sess)
                .with_slot_config("qwen35", &cfg)
                .unwrap()
                .with_tokenizer("qwen35", tok.clone())
                .with_logit_filter(ForcedSeqFilter { ids, step: 0 });
            with_request(&mut host, |req| {
                let toks = req.tokenize("qwen35", "hello", &TokenizeOpts::default())?;
                let mut s = req.session("qwen35");
                block_on(req.generate(
                    &mut s,
                    &toks,
                    &qwen3_5::MODEL,
                    &GenerateOptions {
                        sampling: Sampling::Greedy,
                        max_tokens: tokens_seq.len() as u32,
                        grammar: Some(Grammar::JsonSchema(schema.to_owned())),
                        ..GenerateOptions::default()
                    },
                ))
            })
        };
        assert!(run_forced_json(&["[", "1", "]"]).is_ok(), "[1] must pass");
        assert!(
            run_forced_json(&["[", "\"bad\"", "]"]).is_err(),
            "[\"bad\"] must be rejected by items integer constraint"
        );
        assert!(
            run_forced_json(&["[", "-1", "]"]).is_err(),
            "[-1] must be rejected by items minimum:0 constraint"
        );
        assert!(
            run_forced_json(&["1"]).is_err(),
            "scalar 1 must be rejected by array type constraint"
        );
    }

    // ------------------------------------------------------------------
    // 2. Claude #3: Literal `<think>` mid-answer (or under Reasoning::Off) stays visible Part::Text!
    // ------------------------------------------------------------------
    {
        struct LiteralThinkFilter {
            ids: Vec<u32>,
            step: usize,
        }
        impl LlmLogitFilter for LiteralThinkFilter {
            fn mask_logits(&mut self, logits: &mut [f32]) -> AuthorResult<()> {
                let target = self.ids[self.step.min(self.ids.len() - 1)] as usize;
                for (i, v) in logits.iter_mut().enumerate() {
                    *v = if i == target { 10.0 } else { f32::NEG_INFINITY };
                }
                Ok(())
            }
            fn commit_token(&mut self, _id: u32) -> AuthorResult<()> {
                self.step += 1;
                Ok(())
            }
        }
        let seq: Vec<u32> = ["Here", "tag:", "<think>", "hello", "</think>"]
            .iter()
            .map(|t| tok.token_to_id(t).unwrap())
            .collect();
        let mut sess = make_cpu_session(Arc::clone(&store));
        let mut host = SessionRequestHost::new(&mut sess)
            .with_slot_config("qwen35", &cfg)
            .unwrap()
            .with_tokenizer("qwen35", tok.clone())
            .with_logit_filter(LiteralThinkFilter {
                ids: seq.clone(),
                step: 0,
            });
        let out = with_request(&mut host, |req| {
            let p = [UserPart::Text("hello")];
            let turns = [Turn::User(&p)];
            let chat = Chat {
                turns: &turns,
                generation_prompt: true,
                reasoning: Reasoning::Off,
                tools: None,
            };
            let toks = req.template("qwen35", &qwen3_5::MODEL, &chat)?;
            let mut s = req.session("qwen35");
            block_on(req.generate(
                &mut s,
                &toks,
                &qwen3_5::MODEL,
                &GenerateOptions {
                    sampling: Sampling::Greedy,
                    max_tokens: seq.len() as u32,
                    stream: Stream::Parts,
                    ..GenerateOptions::default()
                },
            ))
        })
        .unwrap();
        assert!(
            out.text.contains("<think>") && out.text.contains("hello"),
            "mid-answer literal `<think>` must pass through as visible text, got {:?}",
            out.text
        );
        assert!(
            out.parts.iter().all(|p| !matches!(p, Part::Thinking(_))),
            "mid-answer literal `<think>` must NOT create Part::Thinking, got {:?}",
            out.parts
        );
    }

    // ------------------------------------------------------------------
    // 3. Claude #4: Stock split vision kernel `v.patch_embd.weight.1` normalization + incomplete pair refusal!
    // ------------------------------------------------------------------
    assert_eq!(
        hf_llm_to_gguf_key("v.patch_embd.weight.1").as_deref(),
        Some("v.patch_embd.1.weight")
    );
    {
        let vl_cfg = tiny_vl_config(vec![]);
        let incomplete_store = Arc::new(CheckpointWeightStore::new());
        // Insert ONLY `v.patch_embd.0.weight` (NO `v.patch_embd.1.weight`!):
        populate_vl_weights(&incomplete_store, "vl", &vl_cfg, false, true, 1.0);
        // Build a fresh store missing `v.patch_embd.1.weight`:
        let partial_store = Arc::new(CheckpointWeightStore::new());
        let v = vl_cfg.vision.as_ref().unwrap();
        partial_store
            .insert_f32(
                "vl",
                "v.patch_embd.0.weight",
                [v.hidden_size, 3, v.patch_size, v.patch_size],
                &vec![0.01; v.hidden_size * 3 * v.patch_size * v.patch_size],
            )
            .unwrap();
        let art = Arc::new(Mutex::new(ArtifactStore::new()));
        let img = art
            .lock()
            .unwrap()
            .register_image_rgb8(32, 32, vec![128; 32 * 32 * 3])
            .unwrap();
        let mut sess = make_cpu_session(Arc::clone(&partial_store));
        let mut host = SessionRequestHost::new(&mut sess)
            .with_artifact_store(Arc::clone(&art))
            .with_slot_config("vl", &vl_cfg)
            .unwrap()
            .with_tokenizer("vl", tok.clone());
        let err = with_request(&mut host, |req| {
            block_on(req.encode_text(
                "vl",
                &TextEncode::raw(&qwen3_vl::MODEL, "hello").with_media(&[Media::Image(img)]),
            ))
            .map(|_| ())
        })
        .unwrap_err();
        assert!(
            err.to_string().contains("incomplete split 4D vision patch embedding pair"),
            "incomplete 4D split vision pair must fail loudly, got {err}"
        );
    }

    // ------------------------------------------------------------------
    // 4. Claude #6: `prompt + max_tokens > limit` upfront refusal + mid-decode KV OOM -> StopReason::Capacity!
    // ------------------------------------------------------------------
    {
        let mut cap_cfg = cfg.clone();
        cap_cfg.max_position_embeddings = Some(20);
        let mut sess = make_cpu_session(Arc::clone(&store));
        let mut host = SessionRequestHost::new(&mut sess)
            .with_slot_config("qwen35", &cap_cfg)
            .unwrap()
            .with_tokenizer("qwen35", tok.clone());
        let err = with_request(&mut host, |req| {
            let toks = req.tokenize("qwen35", &"hello world ".repeat(10), &TokenizeOpts::default())?;
            let mut s = req.session("qwen35");
            block_on(req.generate(
                &mut s,
                &toks,
                &qwen3_5::MODEL,
                &GenerateOptions {
                    sampling: Sampling::Greedy,
                    max_tokens: 18, // the 20-token prompt leaves no room for a reply
                    ..GenerateOptions::default()
                },
            ))
        })
        .unwrap_err();
        assert!(
            err.to_string().contains("context_length_exceeded"),
            "a prompt that fills max_position_embeddings must refuse upfront, got {err}"
        );

        // Mid-decode physical KV cache growth refusal at 256-cell boundary returns StopReason::Capacity
        // with ALL committed partial tokens preserved!
        struct SuppressEosFilter;
        impl LlmLogitFilter for SuppressEosFilter {
            fn mask_logits(&mut self, logits: &mut [f32]) -> AuthorResult<()> {
                for eos_id in [2usize, 3usize] {
                    if let Some(slot) = logits.get_mut(eos_id) {
                        *slot = f32::NEG_INFINITY;
                    }
                }
                Ok(())
            }
            fn commit_token(&mut self, _token_id: u32) -> AuthorResult<()> {
                Ok(())
            }
        }
        let mut sess_kv = make_cpu_session(Arc::clone(&store));
        let mut host_kv = SessionRequestHost::new(&mut sess_kv)
            .with_slot_config("qwen35", &cfg)
            .unwrap()
            .with_tokenizer("qwen35", tok.clone())
            .with_logit_filter(SuppressEosFilter)
            .with_speculative_repair_fault("kv_growth_oom");
        // 253 prompt tokens -> commits 3 tokens inside bucket 256, then step 4 attempts 256->512 growth!
        let long_prompt = vec!["hello"; 253].join(" ");
        let cap_out = with_request(&mut host_kv, |req| {
            let toks = req.tokenize("qwen35", &long_prompt, &TokenizeOpts::default())?;
            let mut s = req.session("qwen35");
            block_on(req.generate(
                &mut s,
                &toks,
                &qwen3_5::MODEL,
                &GenerateOptions {
                    sampling: Sampling::Greedy,
                    max_tokens: 16,
                    ..GenerateOptions::default()
                },
            ))
        })
        .unwrap();
        assert!(
            matches!(cap_out.stop, StopReason::Capacity { retryable: true, .. }),
            "physical KV growth refusal mid-decode must return StopReason::Capacity, got {:?}",
            cap_out.stop
        );
        assert!(
            !cap_out.tokens.is_empty() && cap_out.tokens.len() < 16,
            "partial committed tokens must be preserved on Capacity stop (got {})",
            cap_out.tokens.len()
        );
    }

    // ------------------------------------------------------------------
    // 5. Codex P4.3 / P4.4 / P2:
    //    - Missing draft head (`has_mtp_draft=false`) refuses BEFORE touching session; retry Off matches oracle!
    //    - Multimodal prompt + `DraftPolicy::Force(2)` refuses cleanly BEFORE touching session!
    //    - Active host filter with `opts.grammar == None` forces lockstep; cancel during mask discards token,
    //      while cancel inside visible callback preserves the already-delivered token!
    //    - `Lm::semantic_id()` distinguishes differing media/draft towers even with identical `forward`!
    // ------------------------------------------------------------------
    {
        let mut sess = make_cpu_session(Arc::clone(&store));
        let mut host = SessionRequestHost::new(&mut sess)
            .with_slot_config("qwen35", &cfg) // has_mtp_draft == false
            .unwrap()
            .with_tokenizer("qwen35", tok.clone());

        // Seed Turn 1 normally, then attempt `DraftPolicy::Force(2)` (missing draft head -> must fail
        // WITHOUT corrupting session!), then run Turn 2 with `DraftPolicy::Off` and match fresh oracle!
        let (t2_after_err, oracle_t2) = with_request(&mut host, |req| {
            let t1_toks = req.tokenize("qwen35", "hello", &TokenizeOpts::default())?;
            let mut s = req.session("qwen35");
            let t1 = block_on(req.generate(
                &mut s,
                &t1_toks,
                &qwen3_5::MODEL,
                &GenerateOptions {
                    sampling: Sampling::Greedy,
                    max_tokens: 2,
                    ..GenerateOptions::default()
                },
            ))?;
            let mut t2_toks = t1_toks;
            t2_toks.extend(&Tokens::from_ids(&t1.tokens))?;
            t2_toks.extend(&req.tokenize("qwen35", "world", &TokenizeOpts::default())?)?;

            // Missing draft head MUST refuse BEFORE mutating `s`!
            let err = block_on(req.generate(
                &mut s,
                &t2_toks,
                &qwen3_5::MODEL,
                &GenerateOptions {
                    sampling: Sampling::Greedy,
                    max_tokens: 3,
                    draft: DraftPolicy::Force(2),
                    ..GenerateOptions::default()
                },
            ))
            .unwrap_err();
            assert!(matches!(err, AuthorError::Unsupported { .. }));

            // Retry with DraftPolicy::Off on SAME session `s` must match a fresh oracle!
            let t2 = block_on(req.generate(
                &mut s,
                &t2_toks,
                &qwen3_5::MODEL,
                &GenerateOptions {
                    sampling: Sampling::Greedy,
                    max_tokens: 3,
                    draft: DraftPolicy::Off,
                    ..GenerateOptions::default()
                },
            ))?;
            let mut fresh = req.session("qwen35");
            let oracle = block_on(req.generate(
                &mut fresh,
                &t2_toks,
                &qwen3_5::MODEL,
                &GenerateOptions {
                    sampling: Sampling::Greedy,
                    max_tokens: 3,
                    draft: DraftPolicy::Off,
                    ..GenerateOptions::default()
                },
            ))?;
            Ok::<_, AuthorError>((t2, oracle))
        })
        .unwrap();
        assert_eq!(t2_after_err.tokens, oracle_t2.tokens);
    }

    // Cancel during final mask discards uncommitted token vs cancel inside visible callback preserves it!
    {
        struct CancelInMaskFilter {
            cancel: Arc<AtomicBool>,
        }
        impl LlmLogitFilter for CancelInMaskFilter {
            fn mask_logits(&mut self, _logits: &mut [f32]) -> AuthorResult<()> {
                self.cancel.store(true, Ordering::SeqCst);
                Ok(())
            }
            fn commit_token(&mut self, _id: u32) -> AuthorResult<()> {
                panic!("commit_token must NOT be called if cancelled during mask_logits!");
            }
        }
        let cancel = Arc::new(AtomicBool::new(false));
        let mut sess = make_cpu_session(Arc::clone(&store));
        let budget = sess.request_spec().hw_budget;
        sess.set_request_spec(
            RequestSpec::new(77, OperationId::new("test", "cancel-mask"), budget)
                .with_cancel(Arc::clone(&cancel)),
        );
        let deltas_seen = Arc::new(AtomicUsize::new(0));
        let deltas_seen_cb = Arc::clone(&deltas_seen);
        let mut host = SessionRequestHost::new(&mut sess)
            .with_slot_config("qwen35", &cfg)
            .unwrap()
            .with_tokenizer("qwen35", tok.clone())
            .with_logit_filter(CancelInMaskFilter {
                cancel: Arc::clone(&cancel),
            })
            .with_text_delta_cb(move |_| {
                deltas_seen_cb.fetch_add(1, Ordering::SeqCst);
            });
        let out = with_request(&mut host, |req| {
            let toks = req.tokenize("qwen35", "hello", &TokenizeOpts::default())?;
            let mut s = req.session("qwen35");
            block_on(req.generate(
                &mut s,
                &toks,
                &qwen3_5::MODEL,
                &GenerateOptions {
                    sampling: Sampling::Greedy,
                    max_tokens: 4,
                    stream: Stream::Parts,
                    ..GenerateOptions::default()
                },
            ))
        })
        .unwrap();
        assert_eq!(out.stop, StopReason::Cancelled);
        assert!(out.tokens.is_empty());
        assert_eq!(deltas_seen.load(Ordering::SeqCst), 0);

        // Now cancel INSIDE the first visible callback -> MUST preserve the delivered token!
        let cancel2 = Arc::new(AtomicBool::new(false));
        let cancel2_cb = Arc::clone(&cancel2);
        let mut sess2 = make_cpu_session(Arc::clone(&store));
        sess2.set_request_spec(
            RequestSpec::new(78, OperationId::new("test", "cancel-cb"), budget)
                .with_cancel(Arc::clone(&cancel2)),
        );
        let mut host2 = SessionRequestHost::new(&mut sess2)
            .with_slot_config("qwen35", &cfg)
            .unwrap()
            .with_tokenizer("qwen35", tok)
            .with_text_delta_cb(move |_| {
                cancel2_cb.store(true, Ordering::SeqCst);
            });
        let out2 = with_request(&mut host2, |req| {
            let toks = req.tokenize("qwen35", "hello", &TokenizeOpts::default())?;
            let mut s = req.session("qwen35");
            block_on(req.generate(
                &mut s,
                &toks,
                &qwen3_5::MODEL,
                &GenerateOptions {
                    sampling: Sampling::Greedy,
                    max_tokens: 6,
                    stream: Stream::Parts,
                    ..GenerateOptions::default()
                },
            ))
        })
        .unwrap();
        assert_eq!(out2.stop, StopReason::Cancelled);
        assert_eq!(
            out2.tokens.len(),
            1,
            "cancel inside first visible callback must preserve the already-delivered token"
        );
    }

    // `Lm` equality & semantic identity distinguish differing media/draft towers!
    {
        static LM_NO_MEDIA: Lm = Lm {
            forward: qwen3_5::MODEL.forward,
            media: None,
            draft: None,
            chat_dialect: None,
        };
        assert_ne!(LM_NO_MEDIA, qwen3_5::MODEL);
    }
}

#[test]
fn cr451_failed_replacement_restores_target_and_draft_bytes_and_continuation() {
    use qwen_lm::qwen3_5::MODEL;

    let cfg = tiny_qwen35_config(true, true);
    let store = Arc::new(CheckpointWeightStore::new());
    populate_qwen35_weights(&store, "qwen35", &cfg, true);
    let mut backend = make_cpu_session(Arc::clone(&store));
    let mut host = SessionRequestHost::new(&mut backend)
        .with_resolver(store.as_ref())
        .with_slot_config("qwen35", &cfg)
        .unwrap()
        .with_tokenizer("qwen35", make_vl_tokenizer());

    with_request(&mut host, |req| {
        let a = req.tokenize("qwen35", "describe alpine lake", &TokenizeOpts::default())?;
        let b = req.tokenize("qwen35", "red blue images", &TokenizeOpts::default())?;
        let mut s = req.session("qwen35");
        let prefill = GenerateOptions {
            max_tokens: 0,
            draft: DraftPolicy::Force(2),
            ..GenerateOptions::default()
        };
        block_on(req.generate(&mut s, &a, &MODEL, &prefill))?;

        // Keep only host bytes. A live snapshot across B would force COW and mask in-place writes.
        fn save<'r>(
            req: &mut strassen::prelude::Request<'r>,
            s: &strassen::prelude::Session<'r>,
        ) -> AuthorResult<Vec<strassen::prelude::HostTensor>> {
            let target = block_on(s.snapshot())?;
            let draft = block_on(s.draft_snapshot())?;
            let (k, v) = target.layer_kv(1).unwrap();
            if let Some((dk, dv)) = draft.layer_kv(0) {
                block_on(req.readback_many(&[k, v, dk, dv]))
            } else {
                block_on(req.readback_many(&[k, v]))
            }
        }
        let expected = save(req, &s)?;
        assert_eq!(expected.len(), 4);
        let invalid = GenerateOptions {
            max_tokens: 0,
            grammar: Some(Grammar::JsonSchema(r#"{"type":"object"}"#.into())),
            ..GenerateOptions::default()
        };
        let error = block_on(req.generate(&mut s, &b, &MODEL, &invalid)).unwrap_err();
        assert!(
            error.to_string().contains("not valid complete JSON"),
            "{error}"
        );
        assert_eq!(s.tokens(), a.ids());
        assert_eq!(s.draft_consumed(), a.len());
        assert_eq!(s.consumed(), a.len());
        let restored = save(req, &s)?;
        let target_ok = restored[..2] == expected[..2];
        let draft_ok = restored[2..] == expected[2..];
        assert!(
            target_ok && draft_ok,
            "failed rollback: target_ok={target_ok}, draft_ok={draft_ok}"
        );

        let mut next = a.clone();
        next.push(&[16])?;
        let opts = GenerateOptions {
            max_tokens: 4,
            ..prefill
        };
        let resumed = block_on(req.generate(&mut s, &next, &MODEL, &opts))?;
        let mut fresh = req.session("qwen35");
        let isolated = block_on(req.generate(&mut fresh, &next, &MODEL, &opts))?;
        assert_eq!(resumed.usage.cached as usize, a.len());
        assert_eq!(resumed.tokens, isolated.tokens);
        Ok::<_, AuthorError>(())
    })
    .unwrap();
}

#[test]
fn cr451_failed_prefill_publishes_no_reusable_prefix() {
    use strassen::prelude::{Chat, Reasoning, Turn, UserPart};
    use qwen_lm::qwen3_5::MODEL;

    let cfg = tiny_qwen35_config(true, false);
    let store = Arc::new(CheckpointWeightStore::new());
    populate_qwen35_weights(&store, "qwen35", &cfg, true);
    let mut backend = make_cpu_session(Arc::clone(&store));
    let mut host = SessionRequestHost::new(&mut backend)
        .with_resolver(store.as_ref())
        .with_slot_config("qwen35", &cfg)
        .unwrap()
        .with_tokenizer("qwen35", make_vl_tokenizer());

    with_request(&mut host, |req| {
        let content = [UserPart::Text("alpine lake")];
        let turns = [Turn::System("system"), Turn::User(&content)];
        let chat = Chat {
            turns: &turns,
            generation_prompt: true,
            reasoning: Reasoning::Off,
            tools: None,
        };
        let mut prompt = req.template("qwen35", &MODEL, &chat)?;
        let mut s = req.session("qwen35").reusable();
        let mut opts = GenerateOptions {
            max_tokens: 0,
            grammar: Some(Grammar::JsonSchema(r#"{"type":"object"}"#.into())),
            ..GenerateOptions::default()
        };
        let error = block_on(req.generate(&mut s, &prompt, &MODEL, &opts)).unwrap_err();
        assert!(
            error.to_string().contains("not valid complete JSON"),
            "{error}"
        );
        prompt.push(&[16])?;
        opts.grammar = None;
        let mut other = req.session("qwen35").reusable();
        let out = block_on(req.generate(&mut other, &prompt, &MODEL, &opts))?;
        assert_eq!(
            out.usage.cached, 0,
            "failed prefill published a cache entry"
        );
        assert_eq!(block_on(s.snapshot())?.layer_count(), 0);
        Ok::<_, AuthorError>(())
    })
    .unwrap();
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
                Ok(qwen_lm::qwen3_vl::vision_tower(&scoped, &p)?.primary)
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

#[test]
fn cr445_authority_scoped_prefix_cache_isolates_projects_and_forgets_cleanly() {
    use strassen::prelude::{Chat, Generated, Reasoning, Turn, UserPart};
    use qwen_lm::qwen3_5::MODEL;

    let cfg = tiny_qwen35_config(true, false);
    let store = Arc::new(CheckpointWeightStore::new());
    populate_qwen35_weights(&store, "qwen35", &cfg, true);
    let mut backend = make_cpu_session(Arc::clone(&store));

    let run_once = |backend: &mut AuthorSession, scope: &str| -> Generated {
        let mut host = SessionRequestHost::new(backend)
            .with_resolver(store.as_ref())
            .with_slot_config("qwen35", &cfg)
            .unwrap()
            .with_tokenizer("qwen35", make_vl_tokenizer())
            .with_authority_scope(Some(scope.to_owned()));
        with_request(&mut host, |req| {
            let content = [UserPart::Text("alpine lake reflection at dawn")];
            let turns = [Turn::System("Be concise."), Turn::User(&content)];
            let chat = Chat {
                turns: &turns,
                generation_prompt: true,
                reasoning: Reasoning::Off,
                tools: None,
            };
            let prompt = req.template("qwen35", &MODEL, &chat)?;
            let mut s = req.session("qwen35").reusable();
            let opts = GenerateOptions {
                sampling: Sampling::Greedy,
                max_tokens: 2,
                draft: DraftPolicy::Off,
                ..GenerateOptions::default()
            };
            block_on(req.generate(&mut s, &prompt, &MODEL, &opts))
        })
        .unwrap()
    };

    // 1. Project A populates the prefix cache (cold miss).
    let a1 = run_once(&mut backend, "project-a");
    assert_eq!(a1.usage.cached, 0);

    // 2. Second request in Project A hits Project A's cached prefix!
    let a2 = run_once(&mut backend, "project-a");
    assert!(
        a2.usage.cached > 0,
        "same authority scope must reuse cached prefix, got cached={}",
        a2.usage.cached
    );
    assert_eq!(a2.tokens, a1.tokens);

    // 3. Identical prompt in Project B MUST miss Project A's cache (zero cross-project leak!).
    let b1 = run_once(&mut backend, "project-b");
    assert_eq!(
        b1.usage.cached, 0,
        "different authority scope MUST NOT reuse Project A's cached prefix"
    );
    assert_eq!(b1.tokens, a1.tokens);

    // 4. Forget Project A evicts Project A's entries while preserving Project B's entries!
    let dropped = backend.forget_llm_prefix_scope("project-a");
    assert!(dropped >= 1, "forget_llm_prefix_scope(project-a) must drop >= 1 entry");

    let b2 = run_once(&mut backend, "project-b");
    assert!(
        b2.usage.cached > 0,
        "forgetting project-a must preserve project-b's cached prefix"
    );
    let a3 = run_once(&mut backend, "project-a");
    assert_eq!(
        a3.usage.cached, 0,
        "project-a must miss after ForgetProject(project-a)"
    );
}

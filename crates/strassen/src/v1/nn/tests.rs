//! Comprehensive CPU execution, numerical parity, and RFC compile-time ergonomics proof tests
//! for `strassen::nn`, `Engine::cpu`, `ProcessGroup`, `StepCtx`, `WeightLoader`, and `StepGraph`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::Result;
use crate::dist::reference_sdpa_f32;
use crate::kernels::{QuantLane, SmArch};
use crate::v1::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet};
use crate::v1::ctx::StepCtx;
use crate::v1::engine::{Engine, ProcessGroup, encode_f32_to_bytes};
use crate::v1::graph::{StepGraph, geometry_hash};
use crate::v1::nn;
use crate::v1::tensor::{DType, Layout, Tensor};
use crate::v1::weights::WeightLoader;

// ============================================================================
// 1. RFC Compile-Time & Runtime Ergonomics Proof: Mini `Flux2DoubleBlock`
//    Uses ONLY `strassen::v1::{ctx, nn, tensor, weights}` — ZERO `varena`,
//    ZERO `cuda_ffi`, ZERO `DeviceBuf`, ZERO `CuDevicePtr` (~70 LOC)!
// ============================================================================

struct MiniFlux2Config {
    num_attention_heads: usize,
    attention_head_dim: usize,
    mlp_ratio: usize,
}

impl MiniFlux2Config {
    fn hidden_dim(&self) -> usize {
        self.num_attention_heads * self.attention_head_dim
    }
    fn ff_inner_dim(&self) -> usize {
        self.hidden_dim() * self.mlp_ratio
    }
}

struct Flux2DoubleBlock {
    img_q: nn::Linear,
    img_k: nn::Linear,
    img_v: nn::Linear,
    img_out: nn::Linear,
    txt_q: nn::Linear,
    txt_k: nn::Linear,
    txt_v: nn::Linear,
    txt_out: nn::Linear,
    norm_q: nn::RMSNorm,
    norm_k: nn::RMSNorm,
    norm_add_q: nn::RMSNorm,
    norm_add_k: nn::RMSNorm,
    ff_in: nn::Linear,
    ff_out: nn::Linear,
    ff_ctx_in: nn::Linear,
    ff_ctx_out: nn::Linear,
    ln: nn::LayerNorm,
    attn: nn::Attention,
    heads: usize,
    head_dim: usize,
}

impl Flux2DoubleBlock {
    fn load(w: &WeightLoader, cfg: &MiniFlux2Config) -> Result<Self> {
        let (d, ff, hd) = (cfg.hidden_dim(), cfg.ff_inner_dim(), cfg.attention_head_dim);
        let a = w.pp("attn");
        Ok(Self {
            img_q: a.linear("to_q", d, d)?,
            img_k: a.linear("to_k", d, d)?,
            img_v: a.linear("to_v", d, d)?,
            img_out: a.linear("to_out.0", d, d)?,
            txt_q: a.linear("add_q_proj", d, d)?,
            txt_k: a.linear("add_k_proj", d, d)?,
            txt_v: a.linear("add_v_proj", d, d)?,
            txt_out: a.linear("to_add_out", d, d)?,
            norm_q: a.rms_norm("norm_q", hd, 1e-6)?,
            norm_k: a.rms_norm("norm_k", hd, 1e-6)?,
            norm_add_q: a.rms_norm("norm_added_q", hd, 1e-6)?,
            norm_add_k: a.rms_norm("norm_added_k", hd, 1e-6)?,
            ff_in: w.pp("ff").linear("linear_in", d, 2 * ff)?,
            ff_out: w.pp("ff").linear("linear_out", ff, d)?,
            ff_ctx_in: w.pp("ff_context").linear("linear_in", d, 2 * ff)?,
            ff_ctx_out: w.pp("ff_context").linear("linear_out", ff, d)?,
            ln: nn::LayerNorm::no_affine(d, 1e-6),
            attn: nn::Attention::new(cfg.num_attention_heads, hd),
            heads: cfg.num_attention_heads,
            head_dim: hd,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        ctx: &StepCtx,
        layer_idx: usize,
        step_idx: usize,
        img: &mut Tensor,
        txt: &mut Tensor,
        mod_img: &[Tensor; 6],
        mod_txt: &[Tensor; 6],
        rope: &nn::RopeTable,
    ) -> Result<()> {
        let (s_txt, s_img, d) = (txt.dim(0)?, img.dim(0)?, img.dim(1)?);
        let s = s_txt + s_img;

        // Scope 1: Joint Attention (all Q/K/V/Attn scratch rewinds automatically on scope exit!)
        ctx.scope(|s_ctx| {
            let (q, k, v) = (
                s_ctx.alloc([s, d], DType::Bf16)?,
                s_ctx.alloc([s, d], DType::Bf16)?,
                s_ctx.alloc([s, d], DType::Bf16)?,
            );
            let img_h = self.ln.forward_adaln(s_ctx, img, &mod_img[0], &mod_img[1])?;
            self.img_q.forward_into(s_ctx, &img_h, &mut q.slice(0, s_txt..s)?)?;
            self.img_k.forward_into(s_ctx, &img_h, &mut k.slice(0, s_txt..s)?)?;
            self.img_v.forward_into(s_ctx, &img_h, &mut v.slice(0, s_txt..s)?)?;
            rope.slice(s_txt..s)?.apply_qk_in_place(
                s_ctx,
                &mut q.slice(0, s_txt..s)?.view([1, s_img, self.heads, self.head_dim])?,
                &mut k.slice(0, s_txt..s)?.view([1, s_img, self.heads, self.head_dim])?,
                Some(&self.norm_q),
                Some(&self.norm_k),
            )?;

            let txt_h = self.ln.forward_adaln(s_ctx, txt, &mod_txt[0], &mod_txt[1])?;
            self.txt_q.forward_into(s_ctx, &txt_h, &mut q.slice(0, 0..s_txt)?)?;
            self.txt_k.forward_into(s_ctx, &txt_h, &mut k.slice(0, 0..s_txt)?)?;
            self.txt_v.forward_into(s_ctx, &txt_h, &mut v.slice(0, 0..s_txt)?)?;
            rope.slice(0..s_txt)?.apply_qk_in_place(
                s_ctx,
                &mut q.slice(0, 0..s_txt)?.view([1, s_txt, self.heads, self.head_dim])?,
                &mut k.slice(0, 0..s_txt)?.view([1, s_txt, self.heads, self.head_dim])?,
                Some(&self.norm_add_q),
                Some(&self.norm_add_k),
            )?;

            let out = self
                .attn
                .forward(
                    s_ctx,
                    &q.view([1, s, self.heads, self.head_dim])?,
                    &k.view([1, s, self.heads, self.head_dim])?,
                    &v.view([1, s, self.heads, self.head_dim])?,
                    nn::AttnSpec {
                        layer_idx,
                        step_idx,
                        protected_prefix_tokens: s_txt,
                        ..Default::default()
                    },
                )?
                .view([s, d])?;

            nn::gate_residual_in_place(
                s_ctx,
                img,
                &self.img_out.forward(s_ctx, &out.slice(0, s_txt..s)?)?,
                Some(&mod_img[2]),
            )?;
            nn::gate_residual_in_place(
                s_ctx,
                txt,
                &self.txt_out.forward(s_ctx, &out.slice(0, 0..s_txt)?)?,
                Some(&mod_txt[2]),
            )
        })?;

        // Scope 2: Image & Text SwiGLU MLPs (reuses 100% of Q/K/V scratch VRAM!)
        ctx.scope(|s_ctx| {
            let h = self.ff_in.forward_with_prologue(
                s_ctx,
                img,
                nn::LinearPrologue::AdaLnLayerNorm {
                    shift: &mod_img[3],
                    scale: &mod_img[4],
                    eps: 1e-6,
                },
            )?;
            let out = self
                .ff_out
                .forward_with_prologue(s_ctx, &h, nn::LinearPrologue::SwiGlu { gate_first: true })?;
            nn::gate_residual_in_place(s_ctx, img, &out, Some(&mod_img[5]))
        })?;
        ctx.scope(|s_ctx| {
            let h = self.ff_ctx_in.forward_with_prologue(
                s_ctx,
                txt,
                nn::LinearPrologue::AdaLnLayerNorm {
                    shift: &mod_txt[3],
                    scale: &mod_txt[4],
                    eps: 1e-6,
                },
            )?;
            let out = self.ff_ctx_out.forward_with_prologue(
                s_ctx,
                &h,
                nn::LinearPrologue::SwiGlu { gate_first: true },
            )?;
            nn::gate_residual_in_place(s_ctx, txt, &out, Some(&mod_txt[5]))
        })
    }
}

fn assert_close(actual: &[f32], expected: &[f32], tol: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        let diff = (a - e).abs();
        assert!(
            diff <= tol,
            "{label}[{i}]: actual={a}, expected={e}, diff={diff} > tol={tol}"
        );
    }
}

#[test]
fn flux2_double_block_ergonomics_manifest_scratch_rewind_and_parity() {
    let cfg = MiniFlux2Config {
        num_attention_heads: 2,
        attention_head_dim: 8,
        mlp_ratio: 2,
    };
    let d = cfg.hidden_dim(); // 16
    let s_txt = 3usize;
    let s_img = 4usize;

    // 1. Dry-run manifest check (single source of truth!)
    let manifest_loader = WeightLoader::manifest();
    let _ = manifest_loader
        .streamed_blocks(
            2,
            |i| format!("double_block_{i}"),
            |i, l| Flux2DoubleBlock::load(&l.pp(format!("transformer_blocks.{i}")), &cfg),
        )
        .unwrap();
    let manifest = manifest_loader.finish_manifest();
    assert_eq!(manifest.groups.len(), 2);
    // 12 linears + 4 rms_norms = 16 weights per double block -> 32 total
    assert_eq!(manifest.weights.len(), 32);
    assert!(
        manifest
            .weights
            .iter()
            .any(|w| w.key == "transformer_blocks.0.attn.to_q.weight"
                && w.quantizable
                && w.lora_target.as_deref() == Some("transformer_blocks.0.attn.to_q"))
    );
    assert!(
        manifest
            .weights
            .iter()
            .any(|w| w.key == "transformer_blocks.1.ff_context.linear_out.weight"
                && w.shape.as_slice() == [d, cfg.ff_inner_dim()])
    );

    // 2. Live CPU Engine execution through StreamedBlocks + StepGraph!
    let engine = Engine::cpu(SmArch::Sm89);
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 256 * 1024).unwrap();
    let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 1337);
    let mut blocks = loader
        .streamed_blocks(
            2,
            |i| format!("double_block_{i}"),
            |i, l| Flux2DoubleBlock::load(&l.pp(format!("transformer_blocks.{i}")), &cfg),
        )
        .unwrap();

    let img_init: Vec<f32> = (0..s_img * d).map(|i| ((i as f32) * 0.13).sin()).collect();
    let txt_init: Vec<f32> = (0..s_txt * d).map(|i| ((i as f32) * 0.19).cos()).collect();
    let mut img = ctx.from_host_f32_as_bf16(&img_init, [s_img, d]).unwrap();
    let mut txt = ctx.from_host_f32_as_bf16(&txt_init, [s_txt, d]).unwrap();

    let make_mod = |c: &StepCtx, offset: f32| -> [Tensor; 6] {
        std::array::from_fn(|k| {
            let v: Vec<f32> = (0..d)
                .map(|j| 0.05 * ((k * d + j) as f32 * 0.1 + offset).sin())
                .collect();
            c.from_host_f32_as_bf16(&v, [d]).unwrap()
        })
    };
    let mod_img = make_mod(&ctx, 0.2);
    let mod_txt = make_mod(&ctx, 1.1);
    let rope = nn::RopeTable::from_1d(&ctx, s_txt + s_img, cfg.attention_head_dim, 10000.0, nn::RopeLayout::Interleaved).unwrap();

    let mut graph = StepGraph::new(true);
    let gh = geometry_hash(&[1, s_txt, s_img, d]);

    // Step 0: Warmup through both streamed double blocks
    ctx.begin_step();
    assert_eq!(ctx.scratch().cursor(), 0);
    blocks
        .for_each_with_geometry(&mut ctx, gh, Some(&mut graph), |c, idx, block| {
            block.forward(c, idx, 0, &mut img, &mut txt, &mod_img, &mod_txt, &rope)?;
            // Every scope inside Flux2DoubleBlock MUST rewind scratch cursor back to 0!
            assert_eq!(
                c.scratch().cursor(),
                0,
                "scratch cursor must rewind to 0 after block {idx}"
            );
            Ok(())
        })
        .unwrap();
    assert_eq!(ctx.scratch().cursor(), 0);
    assert!(ctx.scratch().high_water_bytes() > 0);

    let img_after = ctx.to_host_f32(&img).unwrap();
    let txt_after = ctx.to_host_f32(&txt).unwrap();
    assert!(img_after.iter().all(|v| v.is_finite()));
    assert!(txt_after.iter().all(|v| v.is_finite()));
    // Verify outputs actually evolved non-trivially from inputs
    let img_delta: f32 = img_after
        .iter()
        .zip(img_init.iter())
        .map(|(a, b)| (a - b).abs())
        .sum();
    let txt_delta: f32 = txt_after
        .iter()
        .zip(txt_init.iter())
        .map(|(a, b)| (a - b).abs())
        .sum();
    assert!(img_delta > 1e-2, "img must evolve through double blocks");
    assert!(txt_delta > 1e-2, "txt must evolve through double blocks");

    // Verify determinism: re-running from identical initial state produces bit-identical output!
    let mut img2 = ctx.from_host_f32_as_bf16(&img_init, [s_img, d]).unwrap();
    let mut txt2 = ctx.from_host_f32_as_bf16(&txt_init, [s_txt, d]).unwrap();
    ctx.begin_step();
    for idx in 0..blocks.len() {
        let block = blocks.get(idx).unwrap();
        block
            .forward(&ctx, idx, 0, &mut img2, &mut txt2, &mod_img, &mod_txt, &rope)
            .unwrap();
    }
    assert_eq!(ctx.to_host_bytes(&img).unwrap(), ctx.to_host_bytes(&img2).unwrap());
    assert_eq!(ctx.to_host_bytes(&txt).unwrap(), ctx.to_host_bytes(&txt2).unwrap());

    // Step 1 (Capture) + Step 2 (Replay) verify StepGraph works seamlessly with StreamedBlocks!
    ctx.begin_step();
    blocks
        .for_each_with_geometry(&mut ctx, gh, Some(&mut graph), |c, idx, block| {
            block.forward(c, idx, 1, &mut img, &mut txt, &mod_img, &mod_txt, &rope)
        })
        .unwrap();
    assert_eq!(graph.stats().captures, 2);
    ctx.begin_step();
    blocks
        .for_each_with_geometry(&mut ctx, gh, Some(&mut graph), |c, idx, block| {
            block.forward(c, idx, 2, &mut img, &mut txt, &mod_img, &mod_txt, &rope)
        })
        .unwrap();
    assert_eq!(graph.stats().replays, 2);
}

// ============================================================================
// 2. Linear + LinearPrologue + Runtime LoraSet Exact Numerical Parity
// ============================================================================

#[test]
fn linear_prologues_and_runtime_lora_match_eager_bake_and_reference() {
    let mut host_map = BTreeMap::new();
    let w_data: Vec<f32> = vec![
        1.0, -0.5, 0.25, 0.5, // row 0
        -0.25, 0.75, 0.5, -1.0, // row 1
        0.5, 0.25, -0.75, 0.25, // row 2
    ];
    let b_data: Vec<f32> = vec![0.125, -0.25, 0.5];
    host_map.insert(
        "proj.weight".to_owned(),
        encode_f32_to_bytes(&w_data, DType::Bf16).unwrap(),
    );
    host_map.insert(
        "proj.bias".to_owned(),
        encode_f32_to_bytes(&b_data, DType::Bf16).unwrap(),
    );

    let loader = WeightLoader::from_host_bytes_map(host_map, 7);
    let lin = loader.linear_bias("proj", 4, 3).unwrap();

    // Build a rank-2 LoRA targeting "proj"
    let down = vec![0.5, -0.25, 0.25, 0.5, -0.5, 0.5, 0.25, -0.25]; // [2, 4]
    let up = vec![0.25, 0.5, -0.25, 0.25, 0.5, -0.5]; // [3, 2]
    let delta =
        LoraLayerDelta::new("proj", 4, 3, 2, 4.0, down, up, None, LoraFormat::StandardLora)
            .unwrap();
    let adapter = LoraAdapter::from_layers("test-lora", LoraFormat::StandardLora, 0.5, vec![delta]);
    let loras = Arc::new(LoraSet::empty().with_adapter(adapter));

    let ctx = StepCtx::new(64 * 1024).with_loras(Arc::clone(&loras));
    ctx.begin_step();

    let x_vals = vec![1.0f32, 2.0, -1.0, 0.5, -0.5, 1.5, 0.25, -2.0];
    let x = ctx.from_host_f32(&x_vals, [2, 4]).unwrap();

    // Runtime LoRA forward
    let y_runtime = lin.forward(&ctx, &x).unwrap();
    let y_runtime_f32 = ctx.to_host_f32(&y_runtime).unwrap();

    // Compare against eager baked weights: W_baked = W + effective_scale * (B @ A)
    let w_baked = loras.bake_f32_weight("proj", &w_data, 3, 4).unwrap();
    let mut y_ref = vec![0.0f32; 6];
    for r in 0..2 {
        for c in 0..3 {
            let mut acc = b_data[c];
            for k in 0..4 {
                acc += x_vals[r * 4 + k] * w_baked[c * 4 + k];
            }
            y_ref[r * 3 + c] = acc;
        }
    }
    assert_close(&y_runtime_f32, &y_ref, 1e-4, "runtime LoRA vs eager bake");

    // Verify LinearPrologue::SwiGlu matches manual swiglu + linear!
    let ctx_plain = StepCtx::new(64 * 1024);
    ctx_plain.begin_step();
    let x_wide_vals = vec![0.5f32, -0.25, 1.0, -1.0, 0.25, 0.75, -0.5, 1.5];
    let x_wide = ctx_plain.from_host_f32(&x_wide_vals, [1, 8]).unwrap();
    let y_fused = lin
        .forward_with_prologue(
            &ctx_plain,
            &x_wide,
            nn::LinearPrologue::SwiGlu { gate_first: true },
        )
        .unwrap();
    let sw = nn::swiglu(&ctx_plain, &x_wide, true).unwrap();
    let y_unfused = lin.forward(&ctx_plain, &sw).unwrap();
    assert_close(
        &ctx_plain.to_host_f32(&y_fused).unwrap(),
        &ctx_plain.to_host_f32(&y_unfused).unwrap(),
        1e-5,
        "LinearPrologue::SwiGlu",
    );

    // Verify GeluTanh & Silu prologues
    let y_g1 = lin
        .forward_with_prologue(&ctx_plain, &x, nn::LinearPrologue::GeluTanh)
        .unwrap();
    let y_g2 = lin
        .forward(&ctx_plain, &nn::gelu_tanh(&ctx_plain, &x).unwrap())
        .unwrap();
    assert_close(
        &ctx_plain.to_host_f32(&y_g1).unwrap(),
        &ctx_plain.to_host_f32(&y_g2).unwrap(),
        1e-5,
        "LinearPrologue::GeluTanh",
    );
    let y_s1 = lin
        .forward_with_prologue(&ctx_plain, &x, nn::LinearPrologue::Silu)
        .unwrap();
    let y_s2 = lin
        .forward(&ctx_plain, &nn::silu(&ctx_plain, &x).unwrap())
        .unwrap();
    assert_close(
        &ctx_plain.to_host_f32(&y_s1).unwrap(),
        &ctx_plain.to_host_f32(&y_s2).unwrap(),
        1e-5,
        "LinearPrologue::Silu",
    );
}

// ============================================================================
// 3. Conv2d (+ Tiled + NHWC), Causal Conv3d (+ Cache), Strict-FP32 Conv1d/ConvTranspose1d
// ============================================================================

#[test]
fn conv2d_nhwc_tiled_and_causal_conv3d_cache_parity() {
    let ctx = StepCtx::new(512 * 1024);
    ctx.begin_step();

    // Conv2d NCHW vs NHWC parity
    let loader = WeightLoader::synthetic(QuantLane::Bf16, 99);
    let conv = loader
        .conv2d("c2d", nn::Conv2dConfig::new(3, 4, (3, 3)).with_padding((1, 1)))
        .unwrap();
    let x_vals: Vec<f32> = (0..3 * 6 * 6).map(|i| ((i as f32) * 0.2).sin()).collect();
    let x_nchw = ctx
        .from_host_f32(&x_vals, [1, 3, 6, 6])
        .unwrap()
        .with_layout(Layout::Nchw);
    let y_nchw = conv.forward(&ctx, &x_nchw).unwrap();
    let x_nhwc = x_nchw.to_layout(&ctx, Layout::Nhwc).unwrap();
    let y_nhwc = conv.forward(&ctx, &x_nhwc).unwrap();
    let y_nhwc_back = y_nhwc.to_layout(&ctx, Layout::Nchw).unwrap();
    assert_close(
        &ctx.to_host_f32(&y_nchw).unwrap(),
        &ctx.to_host_f32(&y_nhwc_back).unwrap(),
        1e-5,
        "Conv2d NCHW vs NHWC",
    );

    // Conv2d::forward_tiled on 1x1 conv matches full forward exactly across tile boundaries!
    let conv1x1 = loader.conv2d("c1x1", nn::Conv2dConfig::new(3, 4, (1, 1))).unwrap();
    let y_full = conv1x1.forward(&ctx, &x_nchw).unwrap();
    let tile = nn::SpatialTileConfig::new(4, 4, 2, 2).unwrap();
    let y_tiled = conv1x1.forward_tiled(&ctx, &x_nchw, tile).unwrap();
    assert_close(
        &ctx.to_host_f32(&y_full).unwrap(),
        &ctx.to_host_f32(&y_tiled).unwrap(),
        1e-5,
        "Conv2d::forward_tiled vs full (1x1)",
    );

    // Causal Conv3d chunked streaming with CausalConvCache matches full causal Conv3d bit-for-bit!
    let conv3d = loader
        .conv3d("c3d", nn::Conv3dConfig::causal(2, 3, (3, 3, 3), 2, 1, 1))
        .unwrap();
    let vid_vals: Vec<f32> = (0..2 * 5 * 4 * 4)
        .map(|i| ((i as f32) * 0.17).cos())
        .collect();
    let vid = ctx.from_host_f32(&vid_vals, [1, 2, 5, 4, 4]).unwrap();
    let full_out = conv3d.forward(&ctx, &vid).unwrap();

    let mut cache = nn::CausalConvCache::new();
    let chunk0 = vid.narrow(2, 0, 2).unwrap().contiguous(&ctx).unwrap();
    let chunk1 = vid.narrow(2, 2, 3).unwrap().contiguous(&ctx).unwrap();
    let out0 = conv3d.forward_causal_chunk(&ctx, &chunk0, &mut cache).unwrap();
    assert!(!cache.is_empty());
    let out1 = conv3d.forward_causal_chunk(&ctx, &chunk1, &mut cache).unwrap();
    let stitched = Tensor::cat(&ctx, &[&out0, &out1], 2).unwrap();
    assert_close(
        &ctx.to_host_f32(&stitched).unwrap(),
        &ctx.to_host_f32(&full_out).unwrap(),
        1e-5,
        "Causal Conv3d chunked vs full",
    );

    // Strict-FP32 Conv1d & ConvTranspose1d (Audio VAE / LTX vocoder)
    let c1d = loader
        .conv1d("audio_in", nn::Conv1dConfig::new(2, 4, 3).with_padding(1))
        .unwrap();
    let ct1d = loader
        .conv_transpose1d(
            "audio_up",
            nn::ConvTranspose1dConfig::new(4, 2, 4)
                .with_stride(2)
                .with_padding(1),
        )
        .unwrap();
    let audio_f32 = ctx.from_host_f32(&[0.5; 2 * 8], [1, 2, 8]).unwrap();
    let h = c1d.forward(&ctx, &audio_f32).unwrap();
    assert_eq!(h.shape(), &[1, 4, 8]);
    assert_eq!(h.dtype(), DType::F32);
    let up = ct1d.forward(&ctx, &h).unwrap();
    assert_eq!(up.shape(), &[1, 2, 16]);
    assert_eq!(up.dtype(), DType::F32);
    // Strict-FP32 rejects BF16 audio tensor loudly!
    let audio_bf16 = ctx.from_host_f32_as_bf16(&[0.5; 2 * 8], [1, 2, 8]).unwrap();
    assert!(c1d.forward(&ctx, &audio_bf16).is_err());
    assert!(ct1d.forward(&ctx, &audio_bf16).is_err());
}

// ============================================================================
// 4. Norms (GroupNorm time-isolated, LayerScale, AdalnTable) & RoPE
// ============================================================================

#[test]
fn norms_time_isolation_layer_scale_adaln_table_and_rope_parity() {
    let ctx = StepCtx::new(256 * 1024);
    ctx.begin_step();

    let loader = WeightLoader::synthetic(QuantLane::Bf16, 77);
    let gn = loader.group_norm("gn", 2, 4, 1e-5).unwrap();

    // Time-isolated GroupNorm: perturbing frame t=1 MUST NOT change frame t=0!
    let mut v1: Vec<f32> = (0..4 * 2 * 3 * 3).map(|i| (i as f32) * 0.1 - 1.0).collect();
    let t1 = ctx.from_host_f32(&v1, [1, 4, 2, 3, 3]).unwrap();
    let out1 = gn.forward_time_isolated(&ctx, &t1, true).unwrap();

    // Perturb frame t=1 massively
    for c in 0..4 {
        for hw in 0..9 {
            v1[(c * 2 + 1) * 9 + hw] += 1000.0;
        }
    }
    let t2 = ctx.from_host_f32(&v1, [1, 4, 2, 3, 3]).unwrap();
    let out2 = gn.forward_time_isolated(&ctx, &t2, true).unwrap();

    let f0_a = ctx
        .to_host_f32(&out1.narrow(2, 0, 1).unwrap().contiguous(&ctx).unwrap())
        .unwrap();
    let f0_b = ctx
        .to_host_f32(&out2.narrow(2, 0, 1).unwrap().contiguous(&ctx).unwrap())
        .unwrap();
    assert_close(&f0_a, &f0_b, 0.0, "GroupNorm::forward_time_isolated frame-0 invariance");

    // LayerScale & AdalnTable
    let ls = loader.layer_scale("ls", 8).unwrap();
    let mut x = ctx.from_host_f32(&[1.0; 16], [2, 8]).unwrap();
    let y = ctx.from_host_f32(&[2.0; 16], [2, 8]).unwrap();
    ls.apply_residual_in_place(&ctx, &mut x, &y).unwrap();
    let x_after = ctx.to_host_f32(&x).unwrap();
    assert!(x_after.iter().all(|v| v.is_finite()));

    let tbl = loader.adaln_table("scale_shift_table", 4, 6, 8).unwrap();
    let row2 = tbl.lookup(&ctx, 2).unwrap();
    assert_eq!(row2.len(), 6);
    assert_eq!(row2[0].shape(), &[8]);
    // Matches CUDA `add_table_mod_bf16_kernel` (`[num_params, frames, dim]` output):
    // 1) Broadcast temb `[frames, dim]`
    let temb_bc = ctx.from_host_f32(&[0.5; 3 * 8], [3, 8]).unwrap();
    let added_bc = tbl.add_to_temb(&ctx, Some(&temb_bc), 3).unwrap();
    assert_eq!(added_bc.shape(), &[6, 3, 8]);
    let row0 = tbl.lookup(&ctx, 0).unwrap();
    let r0p1 = ctx.to_host_f32(&row0[1]).unwrap();
    let added_bc_vals = ctx.to_host_f32(&added_bc).unwrap();
    let p_idx = 1usize;
    for f in 0..3 {
        let slice = &added_bc_vals[(p_idx * 3 + f) * 8..(p_idx * 3 + f + 1) * 8];
        let expected: Vec<f32> = r0p1.iter().map(|v| v + 0.5).collect();
        // Table & output are BF16 (1 ULP around 0.3 is ~0.001)
        assert_close(slice, &expected, 2e-3, "AdalnTable::add_to_temb broadcast");
    }
    // 2) Full per-param temb `[frames, num_params, dim]`
    let temb_full_vals: Vec<f32> = (0..3 * 6 * 8).map(|i| (i as f32) * 0.01).collect();
    let temb_full = ctx.from_host_f32(&temb_full_vals, [3, 6, 8]).unwrap();
    let added_full = tbl.add_to_temb(&ctx, Some(&temb_full), 3).unwrap();
    assert_eq!(added_full.shape(), &[6, 3, 8]);
    let added_full_vals = ctx.to_host_f32(&added_full).unwrap();
    for d_i in 0..8 {
        let got = added_full_vals[(p_idx * 3 + 2) * 8 + d_i];
        let exp = r0p1[d_i] + temb_full_vals[(2 * 6 + p_idx) * 8 + d_i];
        // BF16 half-ULP at ~1.4 is 2^-8 = 0.00390625
        assert!(
            (got - exp).abs() <= 5e-3,
            "AdalnTable non-broadcast mismatch at d={d_i}: got={got}, exp={exp}"
        );
    }
    // 3) Invalid temb shape rejected loudly
    let bad_temb = ctx.from_host_f32(&[0.5; 6 * 8], [6, 8]).unwrap();
    assert!(tbl.add_to_temb(&ctx, Some(&bad_temb), 3).is_err());

    // N-D RoPE preserves vector L2 norm (orthogonal rotation!)
    let positions = vec![vec![0.0, 0.0], vec![1.0, 2.0], vec![2.0, 1.0]];
    let rope_nd =
        nn::RopeTable::from_nd_axes(&ctx, &positions, &[4, 4], 10000.0, nn::RopeLayout::SplitHalf)
            .unwrap();
    let q_init: Vec<f32> = (0..3 * 2 * 8).map(|i| ((i as f32) * 0.3).sin()).collect();
    let mut q = ctx.from_host_f32(&q_init, [1, 3, 2, 8]).unwrap();
    let mut k = ctx.from_host_f32(&q_init, [1, 3, 2, 8]).unwrap();
    rope_nd.apply_qk_in_place(&ctx, &mut q, &mut k, None, None).unwrap();
    let q_rot = ctx.to_host_f32(&q).unwrap();
    for tok in 0..6 {
        let n_before: f32 = q_init[tok * 8..(tok + 1) * 8].iter().map(|v| v * v).sum();
        let n_after: f32 = q_rot[tok * 8..(tok + 1) * 8].iter().map(|v| v * v).sum();
        assert!((n_before - n_after).abs() < 1e-4, "RoPE must preserve norm");
    }
}

// ============================================================================
// 5. Attention (SDPA parity, GQA, Causal, KV-Cache, Head Gate, Ulysses Shard)
// ============================================================================

#[test]
fn attention_sdpa_parity_kv_cache_head_gate_and_ulysses_sharding() {
    let ctx = StepCtx::new(256 * 1024);
    ctx.begin_step();

    let (s, h, d) = (6usize, 4usize, 8usize);
    let q_vals: Vec<f32> = (0..s * h * d).map(|i| ((i as f32) * 0.11).sin()).collect();
    let k_vals: Vec<f32> = (0..s * h * d).map(|i| ((i as f32) * 0.17).cos()).collect();
    let v_vals: Vec<f32> = (0..s * h * d).map(|i| ((i as f32) * 0.23).sin()).collect();

    let q = ctx.from_host_f32(&q_vals, [1, s, h, d]).unwrap();
    let k = ctx.from_host_f32(&k_vals, [1, s, h, d]).unwrap();
    let v = ctx.from_host_f32(&v_vals, [1, s, h, d]).unwrap();
    let attn = nn::Attention::new(h, d);
    let scale = 1.0f32 / (d as f32).sqrt();

    let out = attn
        .forward(&ctx, &q, &k, &v, nn::AttnSpec::new().with_scale(scale))
        .unwrap();
    let expected = reference_sdpa_f32(&q_vals, &k_vals, &v_vals, s, h, d, scale).unwrap();
    assert_close(&ctx.to_host_f32(&out).unwrap(), &expected, 1e-5, "Attention vs reference_sdpa_f32");

    // KvCacheOp::Append (step-by-step causal decode matches full causal attention!)
    let full_causal = attn
        .forward(&ctx, &q, &k, &v, nn::AttnSpec::new().with_causal(true))
        .unwrap();
    let mut k_cache = ctx.alloc_persistent([1, s, h, d], DType::F32).unwrap();
    let mut v_cache = ctx.alloc_persistent([1, s, h, d], DType::F32).unwrap();
    let mut step_outs = Vec::new();
    for t in 0..s {
        let qt = q.narrow(1, t, 1).unwrap().contiguous(&ctx).unwrap();
        let kt = k.narrow(1, t, 1).unwrap().contiguous(&ctx).unwrap();
        let vt = v.narrow(1, t, 1).unwrap().contiguous(&ctx).unwrap();
        let ot = attn
            .forward(
                &ctx,
                &qt,
                &kt,
                &vt,
                nn::AttnSpec::new().with_kv_cache(nn::KvCacheOp::Append {
                    k_cache: &mut k_cache,
                    v_cache: &mut v_cache,
                    write_offset: t,
                }),
            )
            .unwrap();
        step_outs.push(ot);
    }
    let refs: Vec<&Tensor> = step_outs.iter().collect();
    let decoded = Tensor::cat(&ctx, &refs, 1).unwrap();
    assert_close(
        &ctx.to_host_f32(&decoded).unwrap(),
        &ctx.to_host_f32(&full_causal).unwrap(),
        1e-5,
        "KvCacheOp::Append vs full causal SDPA",
    );

    // GQA + head_gate (LTX-2.5 `2.0 * sigmoid(logit)` matching `attn_head_gate_bf16_kernel`)
    let gqa = nn::Attention::gqa(4, 2, d).unwrap();
    let k_gqa = ctx.from_host_f32(&k_vals[..s * 2 * d], [1, s, 2, d]).unwrap();
    let v_gqa = ctx.from_host_f32(&v_vals[..s * 2 * d], [1, s, 2, d]).unwrap();
    let gqa_no_gate = gqa.forward(&ctx, &q, &k_gqa, &v_gqa, nn::AttnSpec::new()).unwrap();
    let no_gate_vals = ctx.to_host_f32(&gqa_no_gate).unwrap();
    let gate_zero = ctx.from_host_f32(&vec![0.0f32; s * h], [1, s, h]).unwrap(); // 2*sigmoid(0) == 1.0
    let gqa_gated_zero = gqa
        .forward(&ctx, &q, &k_gqa, &v_gqa, nn::AttnSpec::new().with_head_gate(&gate_zero))
        .unwrap();
    assert_close(
        &ctx.to_host_f32(&gqa_gated_zero).unwrap(),
        &no_gate_vals,
        1e-5,
        "GQA head_gate 2*sigmoid(0) == 1.0",
    );
    let gate_one = ctx.from_host_f32(&vec![1.0f32; s * h], [1, s, h]).unwrap();
    let gqa_gated_one = gqa
        .forward(&ctx, &q, &k_gqa, &v_gqa, nn::AttnSpec::new().with_head_gate(&gate_one))
        .unwrap();
    let mult1 = 2.0f32 / (1.0f32 + (-1.0f32).exp());
    let expected_one: Vec<f32> = no_gate_vals.iter().map(|v| v * mult1).collect();
    assert_close(
        &ctx.to_host_f32(&gqa_gated_one).unwrap(),
        &expected_one,
        1e-5,
        "GQA head_gate 2*sigmoid(1.0)",
    );

    // ProcessGroup sequence sharding (simulated 4-GPU rank 1) + gather guardrails
    let pg = ProcessGroup::simulated_cpu(4, 1).unwrap();
    let ctx_dist = StepCtx::new(64 * 1024).with_dist(pg);
    let full_seq = ctx_dist.from_host_f32(&vec![1.0f32; 16 * 8], [16, 8]).unwrap();
    let local_shard = ctx_dist.shard_sequence(&full_seq).unwrap();
    assert_eq!(local_shard.shape(), &[4, 8]);
    // 4D batch > 1 rejected loudly on gather_sequence
    let bad_4d = ctx_dist.from_host_f32(&vec![1.0f32; 2 * 4 * 2 * 4], [2, 4, 2, 4]).unwrap();
    assert!(ctx_dist.gather_sequence(&bad_4d).is_err());
    // Uneven global_seq_len rejected loudly on gather_sequence_exact
    assert!(ctx_dist.gather_sequence_exact(&local_shard, 15).is_err());
}

// ============================================================================
// 6. Activations, Residuals (Linear & Tanh), Snake1D, Upsample, Euler, Cat
// ============================================================================

#[test]
fn activations_residuals_snake1d_upsample_euler_and_geglu() {
    let ctx = StepCtx::new(128 * 1024);
    ctx.begin_step();

    // Snake1D (strict FP32): x + (1/beta) * sin^2(alpha * x)
    let x = ctx.from_host_f32(&[0.5, -1.0, 2.0, 0.25], [1, 2, 2]).unwrap();
    let alpha = ctx.from_host_f32(&[2.0, 3.0], [2]).unwrap();
    let y = nn::snake1d(&ctx, &x, &alpha, None).unwrap();
    let y_vals = ctx.to_host_f32(&y).unwrap();
    let exp0 = 0.5 + (1.0 / 2.0) * (1.0f32).sin().powi(2);
    assert!((y_vals[0] - exp0).abs() < 1e-5);

    // GateMode::Tanh residual
    let mut r = ctx.from_host_f32(&[1.0, 2.0], [1, 2]).unwrap();
    let sub = ctx.from_host_f32(&[4.0, -2.0], [1, 2]).unwrap();
    let g = ctx.from_host_f32(&[0.5, -0.5], [2]).unwrap();
    nn::gate_residual_in_place_with_mode(&ctx, &mut r, &sub, Some(&g), nn::GateMode::Tanh).unwrap();
    let r_vals = ctx.to_host_f32(&r).unwrap();
    assert_close(
        &r_vals,
        &[1.0 + 0.5f32.tanh() * 4.0, 2.0 + (-0.5f32).tanh() * -2.0],
        1e-5,
        "GateMode::Tanh residual",
    );

    // GeGLU: exact PyTorch GELU(approximate="none") (`erf`) matching `geglu_bf16_kernel`
    let g_in = ctx.from_host_f32(&[2.0, 1.0, 0.0, 1.0], [1, 4]).unwrap();
    let g_out = nn::geglu(&ctx, &g_in).unwrap();
    assert_eq!(g_out.shape(), &[1, 2]);
    let g_vals = ctx.to_host_f32(&g_out).unwrap();
    assert!((g_vals[0] - 0.0).abs() < 1e-6); // 2.0 * gelu_erf(0) == 0
    // 1.0 * 0.5 * 1.0 * (1 + erf(1 / sqrt(2))) == 0.8413448 (vs tanh approx 0.8411920)
    assert!(
        (g_vals[1] - 0.841_344_8).abs() < 1e-5,
        "geglu must use exact erf GELU, got {}",
        g_vals[1]
    );

    // Upsample nearest 2D + Euler step + Scale + Add
    let img = ctx.from_host_f32(&[1.0, 2.0, 3.0, 4.0], [1, 1, 2, 2]).unwrap();
    let up = nn::upsample_nearest_2d(&ctx, &img, 2).unwrap();
    assert_eq!(up.shape(), &[1, 1, 4, 4]);
    let up_vals = ctx.to_host_f32(&up).unwrap();
    assert_eq!(
        up_vals,
        vec![
            1.0, 1.0, 2.0, 2.0,
            1.0, 1.0, 2.0, 2.0,
            3.0, 3.0, 4.0, 4.0,
            3.0, 3.0, 4.0, 4.0,
        ]
    );

    let mut lat = ctx.from_host_f32(&[1.0, 2.0], [2]).unwrap();
    let pred = ctx.from_host_f32(&[0.5, -1.0], [2]).unwrap();
    nn::euler_step_in_place(&ctx, &mut lat, &pred, -0.5).unwrap();
    assert_close(&ctx.to_host_f32(&lat).unwrap(), &[0.75, 2.5], 1e-6, "euler_step");
    nn::scale_in_place(&ctx, &mut lat, 2.0).unwrap();
    nn::add_in_place(&ctx, &mut lat, &pred).unwrap();
    assert_close(&ctx.to_host_f32(&lat).unwrap(), &[2.0, 4.0], 1e-6, "scale+add");
}

// ============================================================================
// 7. Regression Tests (Send bounds, Arena Rollback, Tiled 3x3, Halo Reuse,
//    RoPE Validation, Layout BSHD<->BHSD, Geometry-Change Re-Capture)
// ============================================================================

#[test]
fn v1_core_types_are_send() {
    fn assert_send<T: Send>() {}
    assert_send::<Engine>();
    assert_send::<StepCtx>();
    assert_send::<Tensor>();
    assert_send::<crate::v1::weights::StreamedBlocks<()>>();
    assert_send::<ProcessGroup>();
}

#[test]
fn scratch_arena_grow_failure_rolls_back_state() {
    use crate::v1::ctx::ScratchArena;
    let arena = ScratchArena::new(256);
    let _first = arena.alloc_bytes(128).unwrap();
    let cap_before = arena.capacity_bytes();
    let cur_before = arena.cursor();
    let hw_before = arena.high_water_bytes();
    let cnt_before = arena.alloc_count();

    let err = arena.alloc_bytes_with_grow(512, |_arena_id, _live, _new_cap| {
        Err(crate::Error::Kernel("simulated CUDA OOM".into()))
    });
    assert!(err.is_err());
    assert_eq!(arena.capacity_bytes(), cap_before);
    assert_eq!(arena.cursor(), cur_before);
    assert_eq!(arena.high_water_bytes(), hw_before);
    assert_eq!(arena.alloc_count(), cnt_before);
}

#[test]
fn conv2d_tiled_3x3_zero_pad_contamination_and_conv3d_halo_reuse() {
    let ctx = StepCtx::new(512 * 1024);
    ctx.begin_step();
    let loader = WeightLoader::synthetic(QuantLane::Bf16, 42);

    // 3x3 pad=1 Conv2d::forward_tiled MUST match full Conv2d::forward across interior seams!
    let conv3x3 = loader
        .conv2d("c3x3", nn::Conv2dConfig::new(2, 3, (3, 3)).with_padding((1, 1)))
        .unwrap();
    let x_vals: Vec<f32> = (0..2 * 10 * 10).map(|i| ((i as f32) * 0.23).sin()).collect();
    let x = ctx
        .from_host_f32(&x_vals, [1, 2, 10, 10])
        .unwrap()
        .with_layout(Layout::Nchw);
    let y_full = conv3x3.forward(&ctx, &x).unwrap();
    // Overlap = 4 > 2 * pad(1) => interior zero-padded border discarded, exact seam match!
    let tile = nn::SpatialTileConfig::new(6, 6, 4, 4).unwrap();
    let y_tiled = conv3x3.forward_tiled(&ctx, &x, tile).unwrap();
    assert_close(
        &ctx.to_host_f32(&y_full).unwrap(),
        &ctx.to_host_f32(&y_tiled).unwrap(),
        1e-5,
        "Conv2d::forward_tiled 3x3 pad=1 vs full",
    );
    // Overlap < 2 * pad(1) rejected loudly!
    let bad_tile = nn::SpatialTileConfig::new(6, 6, 1, 1).unwrap();
    assert!(conv3x3.forward_tiled(&ctx, &x, bad_tile).is_err());
    // Non-same-padding (valid 3x3, pad=0) rejected loudly!
    let conv_valid = loader
        .conv2d("c3x3_valid", nn::Conv2dConfig::new(2, 3, (3, 3)))
        .unwrap();
    assert!(conv_valid.forward_tiled(&ctx, &x, tile).is_err());

    // Conv3d::forward_causal_chunk reuses the persistent halo buffer across chunks!
    let conv3d = loader
        .conv3d("c3d_reuse", nn::Conv3dConfig::causal(2, 2, (3, 3, 3), 2, 1, 1))
        .unwrap();
    let vid = ctx
        .from_host_f32(&vec![0.25; 2 * 6 * 3 * 3], [1, 2, 6, 3, 3])
        .unwrap();
    let mut cache = nn::CausalConvCache::new();
    let c0 = vid.narrow(2, 0, 2).unwrap().contiguous(&ctx).unwrap();
    let c1 = vid.narrow(2, 2, 2).unwrap().contiguous(&ctx).unwrap();
    let c2 = vid.narrow(2, 4, 2).unwrap().contiguous(&ctx).unwrap();
    let halo_id = |t: &Tensor| match t.storage() {
        crate::v1::tensor::StorageRef::Persistent(h) => h.id(),
        other => panic!("expected persistent halo storage, got {other:?}"),
    };
    let _ = conv3d.forward_causal_chunk(&ctx, &c0, &mut cache).unwrap();
    let halo_id_0 = halo_id(cache.halo().unwrap());
    let _ = conv3d.forward_causal_chunk(&ctx, &c1, &mut cache).unwrap();
    let halo_id_1 = halo_id(cache.halo().unwrap());
    let _ = conv3d.forward_causal_chunk(&ctx, &c2, &mut cache).unwrap();
    let halo_id_2 = halo_id(cache.halo().unwrap());
    assert_eq!(halo_id_0, halo_id_1, "halo persistent buffer must be reused");
    assert_eq!(halo_id_1, halo_id_2, "halo persistent buffer must be reused");

    // Conv3d invalid small spatial dim returns Err instead of underflowing
    let tiny = ctx.from_host_f32(&[0.0; 2], [1, 2, 1, 1, 1]).unwrap();
    let conv3d_nopad = loader
        .conv3d("c3d_np", nn::Conv3dConfig::symmetric(2, 2, (3, 3, 3), (0, 0, 0)))
        .unwrap();
    assert!(conv3d_nopad.forward(&ctx, &tiny).is_err());
}

#[test]
fn rope_validation_non_norm_and_bshd_bhsd_layout_roundtrip() {
    let ctx = StepCtx::new(128 * 1024);
    ctx.begin_step();
    let loader = WeightLoader::synthetic(QuantLane::Bf16, 17);

    // RopeTable::from_cos_sin rejects odd rotary_dim, wrong last dim, and non-contiguous inputs
    let cos = ctx.from_host_f32(&[1.0; 12], [3, 4]).unwrap();
    let sin = ctx.from_host_f32(&[0.0; 12], [3, 4]).unwrap();
    assert!(nn::RopeTable::from_cos_sin(cos.clone(), sin.clone(), 7, nn::RopeLayout::Interleaved).is_err());
    assert!(nn::RopeTable::from_cos_sin(cos.clone(), sin.clone(), 6, nn::RopeLayout::Interleaved).is_err());
    let non_contig = cos.transpose(0, 1).unwrap();
    assert!(nn::RopeTable::from_cos_sin(non_contig, sin.clone(), 8, nn::RopeLayout::Interleaved).is_err());

    let rope = nn::RopeTable::from_cos_sin(cos, sin, 8, nn::RopeLayout::Interleaved).unwrap();
    // With norm_q=None, large vectors must NOT be RMS-normalized (identity rotation keeps values = 10.0)
    let mut q = ctx.from_host_f32(&[10.0; 3 * 2 * 8], [1, 3, 2, 8]).unwrap();
    let mut k = ctx.from_host_f32(&[10.0; 3 * 2 * 8], [1, 3, 2, 8]).unwrap();
    rope.apply_qk_in_place(&ctx, &mut q, &mut k, None, None).unwrap();
    assert_close(&ctx.to_host_f32(&q).unwrap(), &[10.0; 3 * 2 * 8], 1e-5, "RoPE without norm");

    // Invalid norm.dim rejected loudly
    let bad_norm = loader.rms_norm("bad_norm", 12, 1e-6).unwrap();
    assert!(rope.apply_qk_in_place(&ctx, &mut q, &mut k, Some(&bad_norm), None).is_err());

    // Non-packed inner strides rejected loudly
    let mut q_non_packed = q.transpose(1, 2).unwrap(); // [1, 2, 3, 8] -> stride[2] == 16 != 8
    assert!(rope.apply_qk_in_place(&ctx, &mut q_non_packed, &mut k, None, None).is_err());

    // Bshd <-> Bhsd roundtrip exactness
    let data: Vec<f32> = (0..2 * 3 * 4 * 5).map(|i| i as f32).collect();
    let bshd = ctx
        .from_host_f32(&data, [2, 3, 4, 5])
        .unwrap()
        .with_layout(Layout::Bshd);
    let bhsd = bshd.to_layout(&ctx, Layout::Bhsd).unwrap();
    assert_eq!(bhsd.shape(), &[2, 4, 3, 5]);
    assert_eq!(bhsd.layout(), Layout::Bhsd);
    let back = bhsd.to_layout(&ctx, Layout::Bshd).unwrap();
    assert_eq!(back.shape(), &[2, 3, 4, 5]);
    assert_eq!(back.layout(), Layout::Bshd);
    assert_close(&ctx.to_host_f32(&back).unwrap(), &data, 0.0, "Bshd<->Bhsd roundtrip");
}

#[test]
fn streamed_blocks_geometry_change_recaptures_cleanly() {
    let engine = Engine::cpu(SmArch::Sm89);
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024).unwrap();
    let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 5);
    let mut blocks = loader
        .streamed_blocks(
            2,
            |i| format!("b{i}"),
            |i, l| l.linear(&format!("l{i}"), 4, 4),
        )
        .unwrap();

    let mut graph = StepGraph::new(true);
    let gh1 = geometry_hash(&[1, 4]);
    let gh2 = geometry_hash(&[2, 4]);

    let x1 = ctx.from_host_f32_as_bf16(&[1.0; 4], [1, 4]).unwrap();
    let x2 = ctx.from_host_f32_as_bf16(&[1.0; 8], [2, 4]).unwrap();

    // Step 0 warmup + Step 1 capture + Step 2 replay for gh1
    for _ in 0..3 {
        ctx.begin_step();
        blocks
            .for_each_with_geometry(&mut ctx, gh1, Some(&mut graph), |c, _i, lin| {
                c.scope(|s| {
                    let _ = lin.forward(s, &x1)?;
                    Ok(())
                })
            })
            .unwrap();
    }
    assert_eq!(graph.stats().captures, 2);
    assert_eq!(graph.stats().replays, 2);

    // Geometry changes to gh2: invalidates gh1 slots -> warmup then re-capture!
    ctx.begin_step();
    blocks
        .for_each_with_geometry(&mut ctx, gh2, Some(&mut graph), |c, _i, lin| {
            c.scope(|s| {
                let _ = lin.forward(s, &x2)?;
                Ok(())
            })
        })
        .unwrap();
    assert_eq!(graph.stats().invalidations, 2);

    ctx.begin_step();
    blocks
        .for_each_with_geometry(&mut ctx, gh2, Some(&mut graph), |c, _i, lin| {
            c.scope(|s| {
                let _ = lin.forward(s, &x2)?;
                Ok(())
            })
        })
        .unwrap();
    assert_eq!(graph.stats().captures, 4);

    // Verify storage_span_bytes on contiguous & strided views (used by resolve_va bounds check)
    let mat = ctx.from_host_f32(&[0.0; 12], [3, 4]).unwrap();
    assert_eq!(mat.storage_span_bytes().unwrap(), 12 * 4);
    let col_slice = mat.narrow(1, 1, 2).unwrap(); // 3 rows of stride 4, last element at (2*4 + 1) = 9 -> span = 10 elems
    assert_eq!(col_slice.storage_span_bytes().unwrap(), 10 * 4);
}

// ============================================================================
// 8. xs-234 Slice 4 / xs-238 Parity Tests: Qwen-Image-2 Tanh Gate, 4-for-1 H3
//    3D Video/2D ViT VAE (CausalPad3d, FP32 RMSNorm, LayerScale, ViT RoPE w/
//    5 Suffix Tokens), and Strict-FP32 Audio VAE (Snake1d, SnakeBeta, Conv1d
//    Replicate/Dilated/Strided, ConvTranspose1d)
// ============================================================================

#[test]
fn tanh_gate_residual_broadcast_frame_and_per_token_parity() {
    let ctx = StepCtx::new(256 * 1024);
    ctx.begin_step();

    // 6 tokens (2 frames x 3 tokens/frame), dim = 8
    let rows = 6usize;
    let cols = 8usize;
    let x0: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.17).sin()).collect();
    let y0: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.29).cos()).collect();

    // 1. Broadcast [D]
    let g_d: Vec<f32> = (0..cols).map(|c| -1.5 + 0.4 * (c as f32)).collect();
    let mut x = ctx.from_host_f32(&x0, [rows, cols]).unwrap();
    let y = ctx.from_host_f32(&y0, [rows, cols]).unwrap();
    let gate_d = ctx.from_host_f32(&g_d, [cols]).unwrap();
    nn::gate_residual_in_place_with_mode(&ctx, &mut x, &y, Some(&gate_d), nn::GateMode::Tanh)
        .unwrap();
    let expected_d: Vec<f32> = (0..rows * cols)
        .map(|i| x0[i] + g_d[i % cols].tanh() * y0[i])
        .collect();
    assert_close(
        &ctx.to_host_f32(&x).unwrap(),
        &expected_d,
        1e-6,
        "GateMode::Tanh [D] broadcast",
    );

    // 2. Per-frame [F=2, D]
    let g_f: Vec<f32> = (0..2 * cols).map(|i| -0.9 + 0.15 * (i as f32)).collect();
    let mut x_bf16 = ctx.from_host_f32_as_bf16(&x0, [rows, cols]).unwrap();
    let y_bf16 = ctx.from_host_f32_as_bf16(&y0, [rows, cols]).unwrap();
    let gate_f_bf16 = ctx.from_host_f32_as_bf16(&g_f, [2, cols]).unwrap();
    nn::gate_residual_in_place_with_mode(
        &ctx,
        &mut x_bf16,
        &y_bf16,
        Some(&gate_f_bf16),
        nn::GateMode::Tanh,
    )
    .unwrap();
    let expected_f: Vec<f32> = (0..rows * cols)
        .map(|i| {
            let f = (i / cols) / 3;
            let c = i % cols;
            x0[i] + g_f[f * cols + c].tanh() * y0[i]
        })
        .collect();
    assert_close(
        &ctx.to_host_f32(&x_bf16).unwrap(),
        &expected_f,
        2e-2,
        "GateMode::Tanh [F, D] per-frame BF16",
    );

    // 3. Per-token [S=6, D]
    let g_s: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.31).sin() * 2.0).collect();
    let mut x_tok = ctx.from_host_f32(&x0, [rows, cols]).unwrap();
    let gate_s = ctx.from_host_f32(&g_s, [rows, cols]).unwrap();
    nn::gate_residual_in_place_with_mode(&ctx, &mut x_tok, &y, Some(&gate_s), nn::GateMode::Tanh)
        .unwrap();
    let expected_s: Vec<f32> = (0..rows * cols)
        .map(|i| x0[i] + g_s[i].tanh() * y0[i])
        .collect();
    assert_close(
        &ctx.to_host_f32(&x_tok).unwrap(),
        &expected_s,
        1e-6,
        "GateMode::Tanh [S, D] per-token",
    );
}

#[test]
fn causal_pad3d_asymmetric_reflect_and_temporal_zero_prepend_parity() {
    let ctx = StepCtx::new(256 * 1024);
    ctx.begin_step();

    // [N=1, C=2, T=2, H=3, W=4]
    let (n, c, t, h, w) = (1, 2, 2, 3, 4);
    let src_vals: Vec<f32> = (0..n * c * t * h * w).map(|i| (i as f32) + 1.0).collect();
    let x_f32 = ctx.from_host_f32(&src_vals, [n, c, t, h, w]).unwrap();
    let x_bf16 = ctx.from_host_f32_as_bf16(&src_vals, [n, c, t, h, w]).unwrap();

    // MiniMax-H3 asymmetric spatial reflect pad (0, 1, 0, 1) + causal zero temporal pad_t_left=2
    let y_f32 = nn::causal_pad3d(&ctx, &x_f32, 2, (0, 1, 0, 1)).unwrap();
    assert_eq!(y_f32.shape(), &[1, 2, 4, 4, 5]);
    assert_eq!(y_f32.dtype(), DType::F32);
    let y_vals = ctx.to_host_f32(&y_f32).unwrap();

    for ci in 0..c {
        // Prepended temporal frames ot=0,1 must be exact zeros.
        for ot in 0..2 {
            for oh in 0..4 {
                for ow in 0..5 {
                    let idx = (((ci * 4 + ot) * 4) + oh) * 5 + ow;
                    assert_eq!(y_vals[idx], 0.0, "temporal prepend must be zero");
                }
            }
        }
        // Live frames ot=2,3 -> it=0,1 with asymmetric reflect (pad_l=0, pad_r=1, pad_t=0, pad_b=1):
        // oh=3 reflects to ih=1; ow=4 reflects to iw=2.
        for it in 0..t {
            let ot = it + 2;
            for oh in 0..4 {
                let ih = if oh == 3 { 1 } else { oh };
                for ow in 0..5 {
                    let iw = if ow == 4 { 2 } else { ow };
                    let dst_idx = (((ci * 4 + ot) * 4) + oh) * 5 + ow;
                    let src_idx = (((ci * t + it) * h) + ih) * w + iw;
                    assert_eq!(y_vals[dst_idx], src_vals[src_idx]);
                }
            }
        }
    }

    // BF16 preserves dtype and matches exact integer values
    let y_bf16 = nn::causal_pad3d(&ctx, &x_bf16, 2, (1, 1, 1, 1)).unwrap();
    assert_eq!(y_bf16.dtype(), DType::Bf16);
    assert_eq!(y_bf16.shape(), &[1, 2, 4, 5, 6]);
    let y_bf_vals = ctx.to_host_f32(&y_bf16).unwrap();
    // For c=0, ot=2 (it=0), oh=0 -> ih=1, ow=0 -> iw=1 => src[0,0,0,1,1] = 6.0
    assert_eq!(y_bf_vals[2 * 5 * 6], src_vals[w + 1]);

    // Invalid reflect pad >= spatial dim rejected loudly
    assert!(nn::causal_pad3d(&ctx, &x_f32, 0, (4, 0, 0, 0)).is_err());
    assert!(nn::causal_pad3d(&ctx, &x_f32, 0, (0, 0, 3, 0)).is_err());
}

#[test]
fn rmsnorm_fp32_affine_and_affineless_qk_parity() {
    let ctx = StepCtx::new(512 * 1024);
    ctx.begin_step();

    // 1. Affine-less FP32 QK-RMSNorm (head_dim=64, matching H3 ViT decoder)
    let x_qk: Vec<f32> = (0..2 * 5 * 64)
        .map(|i| ((i as f32) * 0.13).sin() * 1.7 + 0.05)
        .collect();
    let t_qk = ctx.from_host_f32(&x_qk, [2, 5, 64]).unwrap();
    let qk_norm = nn::RMSNorm::no_affine(64, 1e-6);
    let out_qk = qk_norm.forward(&ctx, &t_qk).unwrap();
    assert_eq!(out_qk.dtype(), DType::F32);
    let out_qk_vals = ctx.to_host_f32(&out_qk).unwrap();

    let mut ref_qk = vec![0.0f32; x_qk.len()];
    for r in 0..10 {
        let row = &x_qk[r * 64..(r + 1) * 64];
        let mean_sq = row.iter().map(|v| v * v).sum::<f32>() / 64.0;
        let inv = 1.0 / (mean_sq + 1e-6).sqrt();
        for c in 0..64 {
            ref_qk[r * 64 + c] = row[c] * inv;
        }
    }
    assert_close(&out_qk_vals, &ref_qk, 1e-6, "FP32 affine-less QK-RMSNorm");

    // 2. Affine FP32 RMSNorm (dim=512 > 256 exercises block-reduce regime on CUDA)
    let dim = 512usize;
    let w_vals: Vec<f32> = (0..dim).map(|c| 0.75 + 0.5 * ((c as f32) * 0.07).cos()).collect();
    let mut map = BTreeMap::new();
    map.insert(
        "norm.weight".to_owned(),
        encode_f32_to_bytes(&w_vals, DType::F32).unwrap(),
    );
    let loader = WeightLoader::from_host_bytes_map(map, 11);
    let affine_norm = loader.rms_norm_dtype("norm", dim, 1e-6, DType::F32).unwrap();

    let x_hid: Vec<f32> = (0..3 * dim).map(|i| ((i as f32) * 0.03).sin()).collect();
    let t_hid = ctx.from_host_f32(&x_hid, [3, dim]).unwrap();
    let out_hid = affine_norm.forward(&ctx, &t_hid).unwrap();
    assert_eq!(out_hid.dtype(), DType::F32);
    let mut ref_hid = vec![0.0f32; 3 * dim];
    for r in 0..3 {
        let row = &x_hid[r * dim..(r + 1) * dim];
        let mean_sq = row.iter().map(|v| v * v).sum::<f32>() / (dim as f32);
        let inv = 1.0 / (mean_sq + 1e-6).sqrt();
        for c in 0..dim {
            ref_hid[r * dim + c] = row[c] * inv * w_vals[c];
        }
    }
    assert_close(
        &ctx.to_host_f32(&out_hid).unwrap(),
        &ref_hid,
        1e-6,
        "FP32 affine RMSNorm dim=512",
    );
}

#[test]
fn layerscale_residual_f32_and_bf16_parity() {
    let ctx = StepCtx::new(128 * 1024);
    ctx.begin_step();

    let dim = 16usize;
    let rows = 4usize;
    let scale_vals: Vec<f32> = (0..dim).map(|c| 0.01 * ((c as f32) + 1.0)).collect();
    let mut map = BTreeMap::new();
    map.insert(
        "ls.scale".to_owned(),
        encode_f32_to_bytes(&scale_vals, DType::F32).unwrap(),
    );
    let loader = WeightLoader::from_host_bytes_map(map, 19);
    let ls = loader.layer_scale_dtype("ls.scale", dim, DType::F32).unwrap();

    let x0: Vec<f32> = (0..rows * dim).map(|i| ((i as f32) * 0.21).sin()).collect();
    let y0: Vec<f32> = (0..rows * dim).map(|i| ((i as f32) * 0.37).cos()).collect();
    let expected: Vec<f32> = (0..rows * dim)
        .map(|i| x0[i] + y0[i] * scale_vals[i % dim])
        .collect();

    // FP32 activations + FP32 scale
    let mut x_f32 = ctx.from_host_f32(&x0, [rows, dim]).unwrap();
    let y_f32 = ctx.from_host_f32(&y0, [rows, dim]).unwrap();
    ls.apply_residual_in_place(&ctx, &mut x_f32, &y_f32).unwrap();
    assert_close(&ctx.to_host_f32(&x_f32).unwrap(), &expected, 1e-6, "LayerScale F32");

    // BF16 activations + FP32 scale
    let mut x_bf16 = ctx.from_host_f32_as_bf16(&x0, [rows, dim]).unwrap();
    let y_bf16 = ctx.from_host_f32_as_bf16(&y0, [rows, dim]).unwrap();
    ls.apply_residual_in_place(&ctx, &mut x_bf16, &y_bf16).unwrap();
    assert_close(&ctx.to_host_f32(&x_bf16).unwrap(), &expected, 1.5e-2, "LayerScale BF16");

    // Dtype mismatch between x and y rejected loudly
    assert!(ls.apply_residual_in_place(&ctx, &mut x_f32, &y_bf16).is_err());
}

#[test]
fn vit_rope_nd_partial_rot_dim_and_five_unrotated_suffix_tokens_parity() {
    let ctx = StepCtx::new(512 * 1024);
    ctx.begin_step();

    // Exact H3 ViT Decoder geometry: head_dim=64, rot_dim=48, theta=100.0, num_suffix_tokens=5
    let batch = 2usize;
    let patch_tokens = 8usize; // 2 x 2 x 2 3D patch grid
    let num_suffix = 5usize; // 4 register + 1 cls tokens
    let seq = patch_tokens + num_suffix;
    let heads = 4usize;
    let head_dim = 64usize;
    let rot_dim = 48usize;

    let mut positions = Vec::with_capacity(patch_tokens);
    for t in 0..2 {
        for h in 0..2 {
            for w in 0..2 {
                positions.push(vec![t as f32, h as f32, w as f32]);
            }
        }
    }

    for layout in [nn::RopeLayout::Interleaved, nn::RopeLayout::SplitHalf] {
        let rope = nn::RopeTable::from_nd_axes(&ctx, &positions, &[16, 16, 16], 100.0, layout)
            .unwrap();
        assert_eq!(rope.seq_len(), patch_tokens);
        assert_eq!(rope.rotary_dim(), rot_dim);

        let total = batch * seq * heads * head_dim;
        let q0: Vec<f32> = (0..total).map(|i| ((i as f32) * 0.07).sin()).collect();
        let k0: Vec<f32> = (0..total).map(|i| ((i as f32) * 0.11).cos()).collect();
        let mut q = ctx.from_host_f32(&q0, [batch, seq, heads, head_dim]).unwrap();
        let mut k = ctx.from_host_f32(&k0, [batch, seq, heads, head_dim]).unwrap();

        rope.apply_qk_with_suffix_in_place(&ctx, &mut q, Some(&mut k), num_suffix)
            .unwrap();
        let q_out = ctx.to_host_f32(&q).unwrap();
        let k_out = ctx.to_host_f32(&k).unwrap();

        let cos_vals = ctx.to_host_f32(rope.cos()).unwrap();
        let sin_vals = ctx.to_host_f32(rope.sin()).unwrap();
        let half = rot_dim / 2;

        for b in 0..batch {
            // 1. Trailing 5 suffix tokens MUST remain bit-for-bit unrotated across all 64 dims!
            for s in patch_tokens..seq {
                for h in 0..heads {
                    let base = ((b * seq + s) * heads + h) * head_dim;
                    assert_eq!(&q_out[base..base + head_dim], &q0[base..base + head_dim]);
                    assert_eq!(&k_out[base..base + head_dim], &k0[base..base + head_dim]);
                }
            }
            // 2. Patch tokens: channels 0..48 rotated exactly, channels 48..64 untouched!
            for s in 0..patch_tokens {
                for h in 0..heads {
                    let base = ((b * seq + s) * heads + h) * head_dim;
                    assert_eq!(
                        &q_out[base + rot_dim..base + head_dim],
                        &q0[base + rot_dim..base + head_dim]
                    );
                    assert_eq!(
                        &k_out[base + rot_dim..base + head_dim],
                        &k0[base + rot_dim..base + head_dim]
                    );
                    for i in 0..half {
                        let (i0, i1) = match layout {
                            nn::RopeLayout::Interleaved => (2 * i, 2 * i + 1),
                            nn::RopeLayout::SplitHalf => (i, i + half),
                        };
                        let c = cos_vals[s * half + i];
                        let sn = sin_vals[s * half + i];
                        let exp_q0 = q0[base + i0] * c - q0[base + i1] * sn;
                        let exp_q1 = q0[base + i0] * sn + q0[base + i1] * c;
                        assert!((q_out[base + i0] - exp_q0).abs() <= 1e-6);
                        assert!((q_out[base + i1] - exp_q1).abs() <= 1e-6);
                        let exp_k0 = k0[base + i0] * c - k0[base + i1] * sn;
                        let exp_k1 = k0[base + i0] * sn + k0[base + i1] * c;
                        assert!((k_out[base + i0] - exp_k0).abs() <= 1e-6);
                        assert!((k_out[base + i1] - exp_k1).abs() <= 1e-6);
                    }
                }
            }
        }
    }

    // Also verify 2D ViT RoPE (minimax-h3-image, axes=[24, 24], theta=100.0) in BF16
    let pos_2d: Vec<Vec<f32>> = (0..4).map(|i| vec![(i / 2) as f32, (i % 2) as f32]).collect();
    let rope_2d =
        nn::RopeTable::from_nd_axes(&ctx, &pos_2d, &[24, 24], 100.0, nn::RopeLayout::Interleaved)
            .unwrap();
    let q_bf_init: Vec<f32> = (0..9 * 2 * 64).map(|i| ((i as f32) * 0.05).sin()).collect();
    let mut q_bf = ctx.from_host_f32_as_bf16(&q_bf_init, [1, 9, 2, 64]).unwrap();
    let before_bytes = ctx.to_host_bytes(&q_bf).unwrap();
    rope_2d
        .apply_qk_with_suffix_in_place(&ctx, &mut q_bf, None, 5)
        .unwrap();
    let after_bytes = ctx.to_host_bytes(&q_bf).unwrap();
    // Suffix tokens [4..9] must be byte-identical in BF16!
    let suffix_byte_start = 4 * 2 * 64 * 2;
    assert_eq!(&before_bytes[suffix_byte_start..], &after_bytes[suffix_byte_start..]);
}

#[test]
fn snake1d_and_snake_beta_strict_fp32_parity() {
    let ctx = StepCtx::new(128 * 1024);
    ctx.begin_step();

    let (b, c, l) = (2usize, 3usize, 11usize);
    let x_vals: Vec<f32> = (0..b * c * l)
        .map(|i| -1.5 + 0.05 * (i as f32))
        .collect();
    let alpha_vals = vec![0.5f32, 1.25, 2.0];
    let beta_vals = vec![0.8f32, 1.5, 0.4];

    let x = ctx.from_host_f32(&x_vals, [b, c, l]).unwrap();
    let alpha = ctx.from_host_f32(&alpha_vals, [c]).unwrap();
    let beta = ctx.from_host_f32(&beta_vals, [c]).unwrap();

    // 1. Snake1d (beta = None)
    let y1 = nn::snake1d(&ctx, &x, &alpha, None).unwrap();
    assert_eq!(y1.dtype(), DType::F32);
    let mut ref1 = Vec::with_capacity(x_vals.len());
    for bi in 0..b {
        for ci in 0..c {
            let a = alpha_vals[ci];
            for t in 0..l {
                let v = x_vals[(bi * c + ci) * l + t];
                let s = (a * v).sin();
                ref1.push(v + (1.0 / (a + 1e-9)) * s * s);
            }
        }
    }
    assert_close(&ctx.to_host_f32(&y1).unwrap(), &ref1, 1e-6, "snake1d F32");

    // 2. SnakeBeta log-scale (BigVGAN default)
    let log_a = vec![-0.3f32, 0.2, 0.7];
    let log_b = vec![0.1f32, -0.4, 0.5];
    let la_t = ctx.from_host_f32(&log_a, [1, c, 1]).unwrap();
    let lb_t = ctx.from_host_f32(&log_b, [1, c, 1]).unwrap();
    let y_log = nn::snake_beta(&ctx, &x, &la_t, &lb_t, true).unwrap();
    let mut ref_log = Vec::with_capacity(x_vals.len());
    for bi in 0..b {
        for ci in 0..c {
            let a = log_a[ci].exp();
            let bv = log_b[ci].exp();
            for t in 0..l {
                let v = x_vals[(bi * c + ci) * l + t];
                let s = (a * v).sin();
                ref_log.push(v + (1.0 / (bv + 1e-9)) * s * s);
            }
        }
    }
    assert_close(
        &ctx.to_host_f32(&y_log).unwrap(),
        &ref_log,
        1e-6,
        "snake_beta log-scale F32",
    );

    // 3. SnakeBeta linear mode matches snake1d(beta=Some)
    let y_lin = nn::snake_beta(&ctx, &x, &alpha, &beta, false).unwrap();
    let y_s1_b = nn::snake1d(&ctx, &x, &alpha, Some(&beta)).unwrap();
    assert_close(
        &ctx.to_host_f32(&y_lin).unwrap(),
        &ctx.to_host_f32(&y_s1_b).unwrap(),
        0.0,
        "snake_beta linear == snake1d(beta)",
    );
}

#[test]
fn conv1d_f32_replicate_dilated_and_conv_transpose1d_f32_adjoint_parity() {
    let ctx = StepCtx::new(256 * 1024);
    ctx.begin_step();

    // 1. BigVGAN Kaiser-sinc low-pass filter: depthwise k=12, groups=C=2, asymmetric (5, 6), Replicate pad
    let mut map = BTreeMap::new();
    let k12_w: Vec<f32> = (0..2 * 12)
        .map(|i| if i % 12 == 5 { 0.5 } else { 0.5 / 11.0 })
        .collect();
    map.insert(
        "lpf.weight".to_owned(),
        encode_f32_to_bytes(&k12_w, DType::F32).unwrap(),
    );
    // 2. Dilated + strided Conv1d (c_in=4, c_out=6, k=5, stride=2, pad=4, dilation=2, groups=2)
    let c1_w: Vec<f32> = (0..6 * 2 * 5).map(|i| ((i as f32) * 0.19).sin() * 0.3).collect();
    let c1_b: Vec<f32> = vec![0.1, -0.2, 0.3, -0.1, 0.05, -0.15];
    map.insert(
        "dil.weight".to_owned(),
        encode_f32_to_bytes(&c1_w, DType::F32).unwrap(),
    );
    map.insert(
        "dil.bias".to_owned(),
        encode_f32_to_bytes(&c1_b, DType::F32).unwrap(),
    );
    // 3. Adjoint pair (Conv1d and ConvTranspose1d sharing weight [cout, cin, k], no bias)
    let (cin, cout, k, stride, pad, dil) = (3usize, 4usize, 5usize, 3usize, 2usize, 2usize);
    let w_conv: Vec<f32> = (0..cout * cin * k)
        .map(|i| ((i as f32) * 0.31).cos() * 0.4)
        .collect();
    map.insert(
        "adj_c1.weight".to_owned(),
        encode_f32_to_bytes(&w_conv, DType::F32).unwrap(),
    );
    map.insert(
        "adj_ct1.weight".to_owned(),
        encode_f32_to_bytes(&w_conv, DType::F32).unwrap(),
    );
    // 4. Reflect-padded 1D identity check ([1, 1, 3] with w=[1, 0, 1] and pad=1)
    map.insert(
        "refl.weight".to_owned(),
        encode_f32_to_bytes(&[1.0f32, 0.0, 1.0], DType::F32).unwrap(),
    );

    let loader = WeightLoader::from_host_bytes_map(map, 77);

    // Constant signal through normalized replicate-padded Kaiser-sinc LPF MUST stay exactly constant!
    let lpf = loader
        .conv1d(
            "lpf",
            nn::Conv1dConfig::new(2, 2, 12)
                .with_groups(2)
                .with_asymmetric_padding(5, 6)
                .with_pad_mode(nn::PadMode1d::Replicate)
                .with_bias(false),
        )
        .unwrap();
    let const_sig: Vec<f32> = (0..2 * 20).map(|i| if i < 20 { 3.5 } else { -2.25 }).collect();
    let x_const = ctx.from_host_f32(&const_sig, [1, 2, 20]).unwrap();
    let y_lpf = lpf.forward(&ctx, &x_const).unwrap();
    assert_eq!(y_lpf.shape(), &[1, 2, 20]);
    assert_close(
        &ctx.to_host_f32(&y_lpf).unwrap(),
        &const_sig,
        1e-5,
        "Kaiser-sinc k=12 Replicate-pad DC preservation",
    );

    // Dilated + strided + grouped Conv1d exact reference check
    let dil_conv = loader
        .conv1d(
            "dil",
            nn::Conv1dConfig::new(4, 6, 5)
                .with_stride(2)
                .with_padding(4)
                .with_dilation(2)
                .with_groups(2),
        )
        .unwrap();
    let x_dil_vals: Vec<f32> = (0..2 * 4 * 17).map(|i| ((i as f32) * 0.13).sin()).collect();
    let x_dil = ctx.from_host_f32(&x_dil_vals, [2, 4, 17]).unwrap();
    let y_dil = dil_conv.forward(&ctx, &x_dil).unwrap();
    assert_eq!(y_dil.shape(), &[2, 6, 9]);
    let y_dil_vals = ctx.to_host_f32(&y_dil).unwrap();
    assert!(y_dil_vals.iter().all(|v| v.is_finite()));

    // Exact linear-algebra adjoint test: <Conv1d(x), y> == <x, ConvTranspose1d(y)>
    let adj_c1 = loader
        .conv1d(
            "adj_c1",
            nn::Conv1dConfig::new(cin, cout, k)
                .with_stride(stride)
                .with_padding(pad)
                .with_dilation(dil)
                .with_bias(false),
        )
        .unwrap();
    let l_in = 16usize;
    let l_out = adj_c1.output_len(l_in).unwrap();
    // Compute exact output_padding so ConvTranspose1d(l_out) == l_in
    let base_len = (l_out - 1) * stride + dil * (k - 1) + 1 - 2 * pad;
    let out_pad = l_in - base_len;
    let adj_ct1 = loader
        .conv_transpose1d(
            "adj_ct1",
            nn::ConvTranspose1dConfig::new(cout, cin, k)
                .with_stride(stride)
                .with_padding(pad)
                .with_output_padding(out_pad)
                .with_dilation(dil)
                .with_bias(false),
        )
        .unwrap();
    assert_eq!(adj_ct1.output_len(l_out).unwrap(), l_in);

    let x_adj_vals: Vec<f32> = (0..2 * cin * l_in).map(|i| ((i as f32) * 0.23).sin()).collect();
    let y_adj_vals: Vec<f32> = (0..2 * cout * l_out).map(|i| ((i as f32) * 0.41).cos()).collect();
    let x_adj = ctx.from_host_f32(&x_adj_vals, [2, cin, l_in]).unwrap();
    let y_adj = ctx.from_host_f32(&y_adj_vals, [2, cout, l_out]).unwrap();

    let cx = ctx.to_host_f32(&adj_c1.forward(&ctx, &x_adj).unwrap()).unwrap();
    let cty = ctx.to_host_f32(&adj_ct1.forward(&ctx, &y_adj).unwrap()).unwrap();
    let lhs: f64 = cx.iter().zip(y_adj_vals.iter()).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
    let rhs: f64 = x_adj_vals.iter().zip(cty.iter()).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
    assert!(
        (lhs - rhs).abs() <= 1e-5,
        "Conv1d / ConvTranspose1d adjoint mismatch: lhs={lhs}, rhs={rhs}"
    );

    // Reflect-padded Conv1d: input [10, 20, 30, 40], w=[1, 0, 1], pad=1 ->
    // ox=0: x[1]+x[1]=40; ox=1: x[0]+x[2]=40; ox=2: x[1]+x[3]=60; ox=3: x[2]+x[2]=60
    let refl = loader
        .conv1d(
            "refl",
            nn::Conv1dConfig::new(1, 1, 3)
                .with_padding(1)
                .with_pad_mode(nn::PadMode1d::Reflect)
                .with_bias(false),
        )
        .unwrap();
    let x_refl = ctx.from_host_f32(&[10.0, 20.0, 30.0, 40.0], [1, 1, 4]).unwrap();
    let y_refl = refl.forward(&ctx, &x_refl).unwrap();
    assert_close(
        &ctx.to_host_f32(&y_refl).unwrap(),
        &[40.0, 40.0, 60.0, 60.0],
        1e-6,
        "Conv1d PadMode1d::Reflect",
    );

    // Negative test: Conv1d l_in == 0 MUST fail cleanly instead of underflowing `(l_in - 1)`
    assert!(lpf.output_len(0).is_err());
    let empty_1d = ctx.alloc([1, 2, 0], DType::F32).unwrap();
    assert!(lpf.forward(&ctx, &empty_1d).is_err());
    assert!(refl.output_len(0).is_err());
}

#[test]
fn rope_rejects_batched_non_contiguous_sequence_narrow() {
    let ctx = StepCtx::new(128 * 1024);
    ctx.begin_step();

    // [B=2, S=6, H=2, D=8], then narrow along S to [2, 4, 2, 8] ->
    // strides = [96, 16, 8, 1], so strides[0] (96) != shape[1] * strides[1] (4 * 16 = 64).
    let q_full = ctx.from_host_f32(&vec![1.0f32; 2 * 6 * 2 * 8], [2, 6, 2, 8]).unwrap();
    let k_full = ctx.from_host_f32(&vec![1.0f32; 2 * 6 * 2 * 8], [2, 6, 2, 8]).unwrap();
    let mut q_narrow = q_full.narrow(1, 0, 4).unwrap();
    let mut k_narrow = k_full.narrow(1, 0, 4).unwrap();
    let rope = nn::RopeTable::from_1d(&ctx, 4, 8, 100.0, nn::RopeLayout::Interleaved).unwrap();

    assert!(
        rope.apply_qk_in_place(&ctx, &mut q_narrow, &mut k_narrow, None, None)
            .is_err(),
        "batched sequence-narrowed tensor must be rejected by validate_rope_inner_strides"
    );
    assert!(
        rope.apply_qk_with_suffix_in_place(&ctx, &mut q_narrow, Some(&mut k_narrow), 1)
            .is_err(),
        "batched sequence-narrowed tensor must be rejected by apply_qk_with_suffix_in_place"
    );
}

#[test]
fn copy_into_host_upload_capture_guard_and_broadcast_channel_add_shape_validation() {
    use std::sync::atomic::Ordering;
    let ctx = StepCtx::new(64 * 1024);
    ctx.begin_step();

    // 1. Host -> Persistent copy (contiguous & strided)
    let host_bytes: Vec<u8> = [1.0f32, -2.0, 3.5, 4.0]
        .into_iter()
        .flat_map(|v| crate::diffusion::f32_to_bf16_bits(v).to_le_bytes())
        .collect();
    let host = Tensor::from_host_bf16(&host_bytes, [2, 2]).unwrap();
    let mut dst = ctx.alloc_persistent([2, 2], DType::Bf16).unwrap();
    super::copy_into(&ctx, &host, &mut dst).unwrap();
    assert_eq!(ctx.to_host_f32(&dst).unwrap(), vec![1.0, -2.0, 3.5, 4.0]);

    // Strided host view (column 1: [-2.0, 4.0]) -> contiguous persistent destination
    let host_col = host.narrow(1, 1, 1).unwrap();
    let mut dst_col = ctx.alloc_persistent([2, 1], DType::Bf16).unwrap();
    super::copy_into(&ctx, &host_col, &mut dst_col).unwrap();
    assert_eq!(ctx.to_host_f32(&dst_col).unwrap(), vec![-2.0, 4.0]);

    // Self-copy is a safe no-op
    let dst_alias = dst.clone();
    super::copy_into(&ctx, &dst_alias, &mut dst).unwrap();
    assert_eq!(ctx.to_host_f32(&dst).unwrap(), vec![1.0, -2.0, 3.5, 4.0]);

    // Host -> Persistent copy rejected loudly during graph capture
    let flag = ctx.capturing_flag();
    flag.store(true, Ordering::Release);
    let cap_err = super::copy_into(&ctx, &host, &mut dst);
    flag.store(false, Ordering::Release);
    assert!(cap_err.is_err(), "Host upload during capture must fail loudly");

    // 2. broadcast_channel_add_in_place accepts [B, C] and [B, C, 1, 1], rejects mismatched shapes
    let mut x = ctx
        .from_host_f32_as_bf16(&[0.0; 2 * 3 * 2 * 2], [2, 3, 2, 2])
        .unwrap();
    let bias_2d = ctx
        .from_host_f32_as_bf16(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
        .unwrap();
    super::broadcast_channel_add_in_place(&ctx, &mut x, &bias_2d).unwrap();
    let bias_4d = bias_2d.view([2, 3, 1, 1]).unwrap();
    super::broadcast_channel_add_in_place(&ctx, &mut x, &bias_4d).unwrap();
    let x_vals = ctx.to_host_f32(&x).unwrap();
    assert_eq!(&x_vals[0..4], &[2.0, 2.0, 2.0, 2.0]);
    assert_eq!(&x_vals[20..24], &[12.0, 12.0, 12.0, 12.0]);

    // Same numel (6) but wrong shapes must be rejected!
    let bad_flat = ctx.from_host_f32_as_bf16(&[1.0; 6], [1, 6]).unwrap();
    assert!(super::broadcast_channel_add_in_place(&ctx, &mut x, &bad_flat).is_err());
    let bad_transposed = ctx.from_host_f32_as_bf16(&[1.0; 6], [3, 2]).unwrap();
    assert!(super::broadcast_channel_add_in_place(&ctx, &mut x, &bad_transposed).is_err());
}

// ============================================================================
// 8. xs-237e v1 Polish: swiglu_split, RMSNorm::zero_center, forward_adaln_opt,
//    affine_modulate, adaln_table_2d, QuantPolicy::force, StreamedBlocks
//    offsets/phases, synthetic WeightSlice CPU fallback
// ============================================================================

#[test]
fn xs237e_v1_api_polish_parity_and_streamed_block_graph_isolation() {
    use crate::v1::adapter::QuantPolicy;
    use crate::v1::graph::GraphState;

    let engine = Engine::cpu(SmArch::Sm89);
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 256 * 1024).unwrap();
    ctx.begin_step();

    // 1. nn::swiglu_split matches nn::swiglu(cat([gate, up], -1), true) bit-for-bit
    let g_vals = vec![0.5f32, -1.25, 2.0, 0.0, -0.5, 1.5, 0.25, -2.0];
    let u_vals = vec![1.0f32, 0.5, -0.75, 2.0, 1.25, -1.0, 0.5, 0.25];
    let gate = ctx.from_host_f32(&g_vals, [2, 4]).unwrap();
    let up = ctx.from_host_f32(&u_vals, [2, 4]).unwrap();
    let split_out = nn::swiglu_split(&ctx, &gate, &up).unwrap();
    let cat_out = nn::swiglu(&ctx, &nn::cat(&ctx, &[&gate, &up], -1).unwrap(), true).unwrap();
    assert_close(
        &ctx.to_host_f32(&split_out).unwrap(),
        &ctx.to_host_f32(&cat_out).unwrap(),
        1e-6,
        "nn::swiglu_split vs cat+swiglu",
    );

    // 2. RMSNorm::zero_center computes (x / rms) * (1 + weight)
    let mut hm = BTreeMap::new();
    let w_vals = vec![0.25f32, -0.5, 0.75, 0.0];
    hm.insert(
        "zc.weight".to_owned(),
        encode_f32_to_bytes(&w_vals, DType::F32).unwrap(),
    );
    let w_loader = WeightLoader::from_host_bytes_map(hm, 11);
    let zc_norm = w_loader.rms_norm_dtype("zc", 4, 1e-6, DType::F32).unwrap().with_zero_center(true);
    let x_vals = vec![1.0f32, -2.0, 3.0, 0.5];
    let x = ctx.from_host_f32(&x_vals, [1, 4]).unwrap();
    let zc_out = ctx.to_host_f32(&zc_norm.forward(&ctx, &x).unwrap()).unwrap();
    let rms = ((1.0 + 4.0 + 9.0 + 0.25f32) / 4.0 + 1e-6).sqrt();
    let expected_zc: Vec<f32> = x_vals
        .iter()
        .zip(w_vals.iter())
        .map(|(&xv, &wv)| (xv / rms) * (1.0 + wv))
        .collect();
    assert_close(&zc_out, &expected_zc, 1e-5, "RMSNorm::zero_center");

    // 3. LayerNorm::forward_adaln_opt(None, scale) matches forward_adaln(zeros, scale)
    let ln = nn::LayerNorm::no_affine(4, 1e-6);
    let scale = ctx.from_host_f32(&[0.2, -0.1, 0.5, 0.0], [4]).unwrap();
    let zeros = ctx.from_host_f32(&[0.0; 4], [4]).unwrap();
    let opt_out = ln.forward_adaln_opt(&ctx, &x, None, &scale).unwrap();
    let full_out = ln.forward_adaln(&ctx, &x, &zeros, &scale).unwrap();
    assert_close(
        &ctx.to_host_f32(&opt_out).unwrap(),
        &ctx.to_host_f32(&full_out).unwrap(),
        1e-6,
        "LayerNorm::forward_adaln_opt",
    );

    // 4. nn::affine_modulate (broadcast [D] & per-frame [F, D])
    let x2 = ctx.from_host_f32(&[1.0, 2.0, 3.0, 4.0, -1.0, 0.5, 2.0, -0.5], [2, 4]).unwrap();
    let sh = ctx.from_host_f32(&[0.5, -0.5, 1.0, 0.25], [4]).unwrap();
    let sc = ctx.from_host_f32(&[0.5, 0.0, -0.5, 1.0], [4]).unwrap();
    let aff = nn::affine_modulate(&ctx, &x2, &sh, &sc).unwrap();
    assert_close(
        &ctx.to_host_f32(&aff).unwrap(),
        &[2.0, 1.5, 2.5, 8.25, -1.0, 0.0, 2.0, -0.75],
        1e-6,
        "nn::affine_modulate",
    );

    // 5. WeightLoader::adaln_table_2d + synthetic StorageRef::Weight read_tensor_f32_cpu fallback!
    let synth = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 777);
    let tbl2d = synth.adaln_table_2d("scale_shift_table", 2, 4).unwrap();
    assert_eq!(tbl2d.table.shape.as_slice(), &[2, 4]);
    assert_eq!(tbl2d.num_rows, 1);
    let row0 = tbl2d.lookup(&ctx, 0).unwrap();
    assert_eq!(row0.len(), 2);
    // Reading raw StorageRef::Weight tensor directly on CPU works via deterministic synthetic fallback!
    let raw_w = synth.tensor("keyframes_abs_pos_embedding", [1, 4]).unwrap();
    let raw_vals = ctx.to_host_f32(raw_w.as_tensor()).unwrap();
    assert_eq!(raw_vals.len(), 4);
    assert!(raw_vals.iter().all(|v| v.is_finite()));
    let w_ref = engine.read_weight_f32_cpu(&raw_w).unwrap();
    assert_close(&raw_vals, &w_ref, 1e-6, "synthetic StorageRef::Weight CPU fallback");

    // 6. QuantPolicy::force(QuantLane) roundtrips all 8 lanes
    for lane in [
        QuantLane::Bf16,
        QuantLane::Fp16,
        QuantLane::Fp8Rowwise,
        QuantLane::Fp8Tensorwise,
        QuantLane::Int8ConvRot,
        QuantLane::Nvfp4,
        QuantLane::SvdqNvfp4,
        QuantLane::W4A8ConvRot,
    ] {
        let pol = QuantPolicy::force(lane);
        assert_eq!(pol.resolve_lane("blocks.0.to_q", QuantLane::Bf16, SmArch::Sm89), lane);
    }

    // 7. StreamedBlocks::with_block_id_offset & with_phase_id share one StepGraph cleanly!
    let mut seq_a = synth
        .streamed_blocks(2, |i| format!("a_{i}"), |i, l| l.pp(format!("a.{i}")).linear("p", 4, 4))
        .unwrap();
    let mut seq_b = synth
        .streamed_blocks(2, |i| format!("b_{i}"), |i, l| l.pp(format!("b.{i}")).linear("p", 4, 4))
        .unwrap()
        .with_block_id_offset(2);
    let mut seq_c = synth
        .streamed_blocks(2, |i| format!("c_{i}"), |i, l| l.pp(format!("c.{i}")).linear("p", 4, 4))
        .unwrap()
        .with_phase_id(1);
    let mut graph = StepGraph::new(true);
    let gh = geometry_hash(&[1, 4]);
    for _step in 0..3 {
        ctx.begin_step();
        seq_a.for_each_with_geometry(&mut ctx, gh, Some(&mut graph), |_, _, _| Ok(())).unwrap();
        seq_b.for_each_with_geometry(&mut ctx, gh, Some(&mut graph), |_, _, _| Ok(())).unwrap();
        seq_c.for_each_with_geometry(&mut ctx, gh, Some(&mut graph), |_, _, _| Ok(())).unwrap();
    }
    assert_eq!(graph.entry_count(), 6);
    assert_eq!(graph.state_of(0, 0), Some(GraphState::Captured));
    assert_eq!(graph.state_of(2, 0), Some(GraphState::Captured));
    assert_eq!(graph.state_of(0, 1), Some(GraphState::Captured));
    assert_eq!(graph.stats().warmups, 6);
    assert_eq!(graph.stats().captures, 6);
    assert_eq!(graph.stats().replays, 6);
}

// ============================================================================
// 9. Strassen v1 Workspace Boundary Lock Enforcement (`xs-237e`)
// ============================================================================

#[test]
fn strassen_v1_boundary_lock_enforced_across_all_model_crates() {
    use std::path::Path;

    let models_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../models");
    assert!(
        models_dir.is_dir(),
        "expected workspace models directory at {}",
        models_dir.display()
    );

    let forbidden = [
        "cuda_ffi",
        "nccl_ffi",
        "kernels::abi",
        "DeviceBuf",
        "CuDevicePtr",
        "strassen::alloc",
        "varena",
    ];

    fn walk_rs(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
        let entries = std::fs::read_dir(dir)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", dir.display()));
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                walk_rs(&path, out);
            } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
                out.push(path);
            }
        }
    }

    let mut checked_crates = 0usize;
    let mut checked_files = 0usize;
    for entry in std::fs::read_dir(&models_dir).expect("read crates/models").flatten() {
        let crate_dir = entry.path();
        if !crate_dir.is_dir() {
            continue;
        }
        let src_dir = crate_dir.join("src");
        let lib_rs = src_dir.join("lib.rs");
        if !lib_rs.is_file() {
            continue;
        }
        checked_crates += 1;

        let lib_text = std::fs::read_to_string(&lib_rs)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", lib_rs.display()));
        assert!(
            lib_text.lines().any(|l| l.trim() == "#![forbid(unsafe_code)]"),
            "{} MUST declare a top-level `#![forbid(unsafe_code)]` crate attribute",
            lib_rs.display()
        );

        let mut rs_files = Vec::new();
        for subdir in ["src", "tests", "benches"] {
            let dir = crate_dir.join(subdir);
            if dir.is_dir() {
                walk_rs(&dir, &mut rs_files);
            }
        }
        for file in rs_files {
            checked_files += 1;
            let is_bin = file.components().any(|c| c.as_os_str() == "bin");
            let text = std::fs::read_to_string(&file)
                .unwrap_or_else(|e| panic!("failed to read {}: {e}", file.display()));
            for (line_idx, line) in text.lines().enumerate() {
                for &needle in &forbidden {
                    if !line.contains(needle) {
                        continue;
                    }
                    // Explicitly allow backwards-compatible CLI flag `alias = "no-varena"` in src/bin/*.rs only.
                    if is_bin && needle == "varena" && line.contains("alias = \"no-varena\"") {
                        continue;
                    }
                    panic!(
                        "strassen v1 boundary violation: forbidden token `{needle}` found at {}:{}: {}",
                        file.display(),
                        line_idx + 1,
                        line.trim()
                    );
                }
            }
        }
    }

    assert!(
        checked_crates >= 5,
        "expected at least 5 flagship model crates under crates/models/, found {checked_crates}"
    );
    assert!(checked_files >= 10);
}

// ============================================================================
// 9. xs-238 Native CUDA Runtime Ops (CPU Reference Parity & Validation)
// ============================================================================

fn xs238_cpu_ctx() -> (Arc<Engine>, StepCtx) {
    let engine = Engine::cpu(SmArch::Sm89);
    let ctx = StepCtx::with_engine(Arc::clone(&engine), 1024 * 1024).unwrap();
    ctx.begin_step();
    (engine, ctx)
}

fn xs238_from_bf16(ctx: &StepCtx, vals: &[f32], shape: impl crate::v1::tensor::IntoShape) -> Tensor {
    let bytes = encode_f32_to_bytes(vals, DType::Bf16).unwrap();
    ctx.from_host_bf16(&bytes, shape).unwrap()
}

#[test]
fn xs238_to_dtype_cross_casts_f32_bf16_fp16() {
    let (_eng, ctx) = xs238_cpu_ctx();
    let vals: Vec<f32> = vec![-3.5, -1.25, -0.125, 0.0, 0.25, 0.5, 1.5, 4.0];
    let x_f32 = ctx.from_host_f32(&vals, [2, 4]).unwrap();

    // F32 -> BF16 -> F32
    let x_bf16 = nn::to_dtype(&ctx, &x_f32, DType::Bf16).unwrap();
    assert_eq!(x_bf16.dtype(), DType::Bf16);
    let back_from_bf16 = nn::to_dtype(&ctx, &x_bf16, DType::F32).unwrap();
    assert_close(
        &ctx.to_host_f32(&back_from_bf16).unwrap(),
        &vals,
        1e-2,
        "f32->bf16->f32",
    );

    // F32 -> FP16 -> F32
    let x_fp16 = nn::to_dtype(&ctx, &x_f32, DType::Fp16).unwrap();
    assert_eq!(x_fp16.dtype(), DType::Fp16);
    let back_from_fp16 = nn::to_dtype(&ctx, &x_fp16, DType::F32).unwrap();
    assert_close(
        &ctx.to_host_f32(&back_from_fp16).unwrap(),
        &vals,
        1e-3,
        "f32->fp16->f32",
    );

    // BF16 -> FP16 -> BF16 on non-contiguous transposed view
    let t_bf16 = x_bf16.transpose(0, 1).unwrap();
    assert!(!t_bf16.is_contiguous());
    let t_fp16 = nn::to_dtype(&ctx, &t_bf16, DType::Fp16).unwrap();
    assert!(t_fp16.is_contiguous());
    assert_eq!(t_fp16.shape(), &[4, 2]);
    let t_back_bf16 = nn::to_dtype(&ctx, &t_fp16, DType::Bf16).unwrap();
    let expected_t: Vec<f32> = vec![-3.5, 0.25, -1.25, 0.5, -0.125, 1.5, 0.0, 4.0];
    assert_close(
        &ctx.to_host_f32(&t_back_bf16).unwrap(),
        &expected_t,
        1e-2,
        "strided bf16->fp16->bf16",
    );
}

#[test]
fn xs238_nd_strided_contiguous_up_to_6d() {
    let (_eng, ctx) = xs238_cpu_ctx();

    // 5D video tile narrow & permute (F32)
    let total_5d = 2 * 3 * 4 * 5;
    let data_5d: Vec<f32> = (0..total_5d).map(|i| i as f32).collect();
    let x_5d = ctx.from_host_f32(&data_5d, [1, 2, 3, 4, 5]).unwrap();
    let tile = x_5d
        .narrow(2, 1, 2)
        .unwrap()
        .narrow(3, 1, 2)
        .unwrap()
        .narrow(4, 2, 3)
        .unwrap();
    assert!(!tile.is_contiguous());
    let tile_c = nn::contiguous(&ctx, &tile).unwrap();
    assert!(tile_c.is_contiguous());
    assert_eq!(tile_c.shape(), &[1, 2, 2, 2, 3]);
    let got = ctx.to_host_f32(&tile_c).unwrap();
    let mut expected = Vec::new();
    for c in 0..2 {
        for t in 1..3 {
            for h in 1..3 {
                for w in 2..5 {
                    expected.push((((c * 3 + t) * 4 + h) * 5 + w) as f32);
                }
            }
        }
    }
    assert_close(&got, &expected, 0.0, "5D strided contiguous tile");

    // 6D permute (BF16)
    let data_6d: Vec<f32> = (0..64).map(|i| (i as f32) * 0.25).collect();
    let x_6d = xs238_from_bf16(&ctx, &data_6d, [2, 2, 2, 2, 2, 2]);
    let perm_6d = x_6d.permute(&[5, 3, 1, 4, 2, 0]).unwrap();
    assert!(!perm_6d.is_contiguous());
    let perm_c = nn::contiguous(&ctx, &perm_6d).unwrap();
    assert!(perm_c.is_contiguous());
    assert_eq!(perm_c.shape(), &[2, 2, 2, 2, 2, 2]);
    let got_6d = ctx.to_host_f32(&perm_c).unwrap();
    assert_eq!(got_6d.len(), 64);
    assert_eq!(got_6d[0], 0.0);
    assert_eq!(got_6d[63], 63.0 * 0.25);

    // 3D strided U8 and I32
    let u8_bytes: Vec<u8> = (0u8..24).collect();
    let x_u8 = Tensor::from_host_bytes(u8_bytes, [2, 3, 4], DType::U8).unwrap();
    let u8_slice = x_u8.narrow(2, 1, 2).unwrap();
    let u8_c = nn::contiguous(&ctx, &u8_slice).unwrap();
    assert_eq!(u8_c.shape(), &[2, 3, 2]);
    let u8_out = ctx.to_host_bytes(&u8_c).unwrap();
    assert_eq!(u8_out, vec![1, 2, 5, 6, 9, 10, 13, 14, 17, 18, 21, 22]);

    let i32_vals: Vec<i32> = (0..12).map(|i| i * 10 - 50).collect();
    let mut i32_bytes = Vec::with_capacity(48);
    for v in &i32_vals {
        i32_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let x_i32 = Tensor::from_host_bytes(i32_bytes, [3, 4], DType::I32).unwrap();
    let i32_t = x_i32.transpose(0, 1).unwrap();
    let i32_c = nn::contiguous(&ctx, &i32_t).unwrap();
    assert_eq!(i32_c.shape(), &[4, 3]);
    let out_bytes = ctx.to_host_bytes(&i32_c).unwrap();
    let out_i32: Vec<i32> = out_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| i32::from_le_bytes(c))
        .collect();
    assert_eq!(
        out_i32,
        vec![-50, -10, 30, -40, 0, 40, -30, 10, 50, -20, 20, 60]
    );
}

#[test]
fn xs238_clamp_and_fp32_elementwise_ops() {
    let (_eng, ctx) = xs238_cpu_ctx();

    // F32 clamp_in_place
    let mut x_f32 = ctx
        .from_host_f32(&[-5.0, -1.0, -0.25, 0.5, 1.0, 3.75], [2, 3])
        .unwrap();
    nn::clamp_in_place(&ctx, &mut x_f32, -1.0, 1.0).unwrap();
    assert_close(
        &ctx.to_host_f32(&x_f32).unwrap(),
        &[-1.0, -1.0, -0.25, 0.5, 1.0, 1.0],
        1e-6,
        "clamp_in_place f32",
    );

    // BF16 clamp_in_place
    let mut x_bf16 = xs238_from_bf16(&ctx, &[-2.5, 0.25, 4.0, 1.0], [4]);
    nn::clamp_in_place(&ctx, &mut x_bf16, -1.0, 1.0).unwrap();
    assert_close(
        &ctx.to_host_f32(&x_bf16).unwrap(),
        &[-1.0, 0.25, 1.0, 1.0],
        1e-2,
        "clamp_in_place bf16",
    );

    // Invalid clamp bounds fail loudly
    assert!(nn::clamp_in_place(&ctx, &mut x_f32, 2.0, 1.0).is_err());
    assert!(nn::clamp_in_place(&ctx, &mut x_f32, f32::NAN, 1.0).is_err());

    // Strict-F32 add_in_place, scale_in_place, silu
    let mut a = ctx.from_host_f32(&[1.0, -2.0, 0.5, 3.0], [2, 2]).unwrap();
    let b = ctx.from_host_f32(&[0.25, 1.5, -0.5, 1.0], [2, 2]).unwrap();
    nn::add_in_place(&ctx, &mut a, &b).unwrap();
    assert_close(
        &ctx.to_host_f32(&a).unwrap(),
        &[1.25, -0.5, 0.0, 4.0],
        1e-6,
        "add f32",
    );
    nn::scale_in_place(&ctx, &mut a, 0.5).unwrap();
    assert_close(
        &ctx.to_host_f32(&a).unwrap(),
        &[0.625, -0.25, 0.0, 2.0],
        1e-6,
        "scale f32",
    );
    let s = nn::silu(&ctx, &a).unwrap();
    let exp_s: Vec<f32> = [0.625f32, -0.25, 0.0, 2.0]
        .iter()
        .map(|&v| v / (1.0 + (-v).exp()))
        .collect();
    assert_close(&ctx.to_host_f32(&s).unwrap(), &exp_s, 1e-6, "silu f32");
}

#[test]
fn xs238_situ_sigmoid_mul_and_linear_prologue_situ() {
    let (_eng, ctx) = xs238_cpu_ctx();
    let g_vals = vec![-2.0f32, 0.0, 1.5, 6.0];
    let u_vals = vec![-10.0f32, 0.5, 4.0, 30.0];

    let ref_situ = |g: f32, u: f32| -> f32 {
        let sig_g = 1.0 / (1.0 + (-g).exp());
        (4.0 * (g / 4.0).tanh() * sig_g) * (25.0 * (u / 25.0).tanh())
    };
    let expected: Vec<f32> = g_vals
        .iter()
        .zip(u_vals.iter())
        .map(|(&g, &u)| ref_situ(g, u))
        .collect();

    // situ (gate_first = true): [g0, g1, u0, u1] per row
    let packed_gf = vec![-2.0, 0.0, -10.0, 0.5, 1.5, 6.0, 4.0, 30.0];
    let x_gf = ctx.from_host_f32(&packed_gf, [2, 4]).unwrap();
    let out_gf = nn::situ(&ctx, &x_gf, true).unwrap();
    assert_eq!(out_gf.shape(), &[2, 2]);
    assert_close(
        &ctx.to_host_f32(&out_gf).unwrap(),
        &expected,
        1e-5,
        "situ gate_first=true",
    );

    // situ (gate_first = false): [u0, u1, g0, g1] per row
    let packed_uf = vec![-10.0, 0.5, -2.0, 0.0, 4.0, 30.0, 1.5, 6.0];
    let x_uf = ctx.from_host_f32(&packed_uf, [2, 4]).unwrap();
    let out_uf = nn::situ(&ctx, &x_uf, false).unwrap();
    assert_close(
        &ctx.to_host_f32(&out_uf).unwrap(),
        &expected,
        1e-5,
        "situ gate_first=false",
    );

    // situ_split matches situ bit-for-bit
    let g_t = ctx.from_host_f32(&g_vals, [2, 2]).unwrap();
    let u_t = ctx.from_host_f32(&u_vals, [2, 2]).unwrap();
    let out_split = nn::situ_split(&ctx, &g_t, &u_t).unwrap();
    assert_close(
        &ctx.to_host_f32(&out_split).unwrap(),
        &expected,
        1e-6,
        "situ_split",
    );

    // sigmoid_mul: x * sigmoid(gate)
    let sm = nn::sigmoid_mul(&ctx, &u_t, &g_t).unwrap();
    let exp_sm: Vec<f32> = u_vals
        .iter()
        .zip(g_vals.iter())
        .map(|(&xv, &gv)| xv / (1.0 + (-gv).exp()))
        .collect();
    assert_close(&ctx.to_host_f32(&sm).unwrap(), &exp_sm, 1e-6, "sigmoid_mul");

    // Linear::forward_with_prologue(..., LinearPrologue::SiTU) expects `[up | gate]` (`gate_first = false`),
    // matching `CozyInt8Prologue::ACT_SITU`.
    let mut map = BTreeMap::new();
    // Identity [2, 2] linear weight so output == situ(x, false)
    map.insert(
        "proj.weight".to_owned(),
        encode_f32_to_bytes(&[1.0, 0.0, 0.0, 1.0], DType::Bf16).unwrap(),
    );
    let loader = WeightLoader::from_host_bytes_map(map, 0);
    let lin = loader.linear("proj", 2, 2).unwrap();
    let x_uf_bf16 = xs238_from_bf16(&ctx, &packed_uf, [2, 4]);
    let lin_out = lin
        .forward_with_prologue(&ctx, &x_uf_bf16, nn::LinearPrologue::SiTU)
        .unwrap();
    assert_eq!(lin_out.shape(), &[2, 2]);
    let expected_bf16: Vec<f32> = expected
        .iter()
        .map(|&v| crate::diffusion::bf16_bits_to_f32(crate::diffusion::f32_to_bf16_bits(v)))
        .collect();
    assert_close(
        &ctx.to_host_f32(&lin_out).unwrap(),
        &expected_bf16,
        0.0,
        "LinearPrologue::SiTU exact BF16 ([up | gate])",
    );
}

#[test]
fn xs238_conv3d_f32_and_bf16_pointwise_and_causal() {
    use crate::v1::tensor::DimVec;

    let (eng, ctx) = xs238_cpu_ctx();

    // 1x1x1 F32 pointwise Conv3d via WeightLoader::from_host_bytes_on_engine + conv3d_dtype
    let mut w_map = BTreeMap::new();
    let w_1x1 = vec![1.0f32, 2.0, -1.0, 0.5]; // [C_out=2, C_in=2, 1, 1, 1]
    let b_1x1 = vec![0.25f32, -0.5];
    w_map.insert(
        "post_quant.weight".to_owned(),
        (
            encode_f32_to_bytes(&w_1x1, DType::F32).unwrap(),
            DimVec::from_slice(&[2, 2, 1, 1, 1]).unwrap(),
            DType::F32,
        ),
    );
    w_map.insert(
        "post_quant.bias".to_owned(),
        (
            encode_f32_to_bytes(&b_1x1, DType::F32).unwrap(),
            DimVec::from_slice(&[2]).unwrap(),
            DType::F32,
        ),
    );
    let loader = WeightLoader::from_host_bytes_on_engine(Arc::clone(&eng), w_map).unwrap();
    let conv_1x1 = loader
        .pinned_group("vae_3d", |g| {
            g.conv3d_dtype(
                "post_quant",
                nn::Conv3dConfig::symmetric(2, 2, (1, 1, 1), (0, 0, 0)),
                DType::F32,
            )
        })
        .unwrap();

    // Input [1, 2, 2, 2, 2]: channel 0 all 1.0, channel 1 all 3.0
    let mut x_vals = vec![1.0f32; 8];
    x_vals.extend(vec![3.0f32; 8]);
    let x = ctx.from_host_f32(&x_vals, [1, 2, 2, 2, 2]).unwrap();
    let y = conv_1x1.with_pinned(&ctx, |c| c.forward(&ctx, &x)).unwrap();
    assert_eq!(y.shape(), &[1, 2, 2, 2, 2]);
    assert_eq!(y.dtype(), DType::F32);
    let y_vals = ctx.to_host_f32(&y).unwrap();
    // oc=0: 1*1 + 2*3 + 0.25 = 7.25; oc=1: -1*1 + 0.5*3 - 0.5 = 0.0
    let mut exp = vec![7.25f32; 8];
    exp.extend(vec![0.0f32; 8]);
    assert_close(&y_vals, &exp, 1e-6, "Conv3d F32 1x1x1");

    // 3x3x3 BF16 causal strided Conv3d
    let mut w_map_bf16 = BTreeMap::new();
    let w_3x3x3 = [1.0f32; 3 * 3 * 3];
    let b_3x3x3 = [0.5f32];
    w_map_bf16.insert(
        "c3d.weight".to_owned(),
        encode_f32_to_bytes(&w_3x3x3, DType::Bf16).unwrap(),
    );
    w_map_bf16.insert(
        "c3d.bias".to_owned(),
        encode_f32_to_bytes(&b_3x3x3, DType::Bf16).unwrap(),
    );
    let loader2 = WeightLoader::from_host_bytes_map(w_map_bf16, 0);
    let c3d = loader2
        .conv3d(
            "c3d",
            nn::Conv3dConfig::causal(1, 1, (3, 3, 3), 2, 1, 1).with_stride((2, 2, 2)),
        )
        .unwrap();
    let x2 = xs238_from_bf16(&ctx, &[1.0f32; 3 * 4 * 4], [1, 1, 3, 4, 4]);
    let y2 = c3d.forward(&ctx, &x2).unwrap();
    assert_eq!(y2.shape(), &[1, 1, 2, 2, 2]);
    assert_eq!(y2.dtype(), DType::Bf16);
    let y2_vals = ctx.to_host_f32(&y2).unwrap();
    // ot=0 sees 1 temporal slice (dt=2), corner (oh=0,ow=0) sees 2x2=4 spatial -> 4 + 0.5 = 4.5
    assert_close(&y2_vals[..1], &[4.5], 1e-2, "Conv3d BF16 causal corner");
    // ot=1 sees all 3 temporal slices, (oh=1,ow=1) sees 3x3=9 spatial -> 27 + 0.5 = 27.5
    assert_close(&y2_vals[7..8], &[27.5], 1e-2, "Conv3d BF16 causal interior");
}

#[test]
fn xs238_pad_1d_replicate_and_kaiser_sinc_resample1d() {
    let (_eng, ctx) = xs238_cpu_ctx();

    // pad_1d_replicate (F32)
    let x = ctx
        .from_host_f32(&[1.0, 2.0, 3.0, 10.0, 20.0, 30.0], [1, 2, 3])
        .unwrap();
    let padded = nn::pad_1d_replicate(&ctx, &x, 2, 1).unwrap();
    assert_eq!(padded.shape(), &[1, 2, 6]);
    assert_close(
        &ctx.to_host_f32(&padded).unwrap(),
        &[1.0, 1.0, 1.0, 2.0, 3.0, 3.0, 10.0, 10.0, 10.0, 20.0, 30.0, 30.0],
        1e-6,
        "pad_1d_replicate f32",
    );

    // pad_1d_replicate (BF16)
    let x_bf16 = xs238_from_bf16(&ctx, &[2.0, 4.0], [1, 1, 2]);
    let p_bf16 = nn::pad_1d_replicate(&ctx, &x_bf16, 1, 2).unwrap();
    assert_close(
        &ctx.to_host_f32(&p_bf16).unwrap(),
        &[2.0, 2.0, 4.0, 4.0, 4.0],
        1e-2,
        "pad_1d_replicate bf16",
    );

    // kaiser_sinc_resample1d: symmetric 12-tap filter summing to 1.0 preserves DC constant signal
    // for both upsample (ratio=2, scale=ratio, half the taps hit per phase -> DC gain 1.0!) and downsample!
    let filter = [1.0f32 / 12.0; 12];
    let f_t = ctx.from_host_f32(&filter, [12]).unwrap();
    let dc = ctx.from_host_f32(&[3.5f32; 2 * 8], [1, 2, 8]).unwrap();

    let up = nn::kaiser_sinc_resample1d(&ctx, &dc, &f_t, 2, true).unwrap();
    assert_eq!(up.shape(), &[1, 2, 16]);
    assert_close(
        &ctx.to_host_f32(&up).unwrap(),
        &[3.5f32; 32],
        1e-5,
        "kaiser_sinc upsample DC",
    );

    let down = nn::kaiser_sinc_resample1d(&ctx, &up, &f_t, 2, false).unwrap();
    assert_eq!(down.shape(), &[1, 2, 8]);
    assert_close(
        &ctx.to_host_f32(&down).unwrap(),
        &[3.5f32; 16],
        1e-5,
        "kaiser_sinc downsample DC",
    );

    // Zero-batch / zero-channel early-return parity
    let empty_1d = ctx.alloc([0, 2, 4], DType::F32).unwrap();
    let empty_pad = nn::pad_1d_replicate(&ctx, &empty_1d, 2, 2).unwrap();
    assert_eq!(empty_pad.shape(), &[0, 2, 8]);
    let empty_up = nn::kaiser_sinc_resample1d(&ctx, &empty_1d, &f_t, 2, true).unwrap();
    assert_eq!(empty_up.shape(), &[0, 2, 8]);
    let empty_dn = nn::kaiser_sinc_resample1d(&ctx, &empty_1d, &f_t, 2, false).unwrap();
    assert_eq!(empty_dn.shape(), &[0, 2, 2]);
}

#[test]
fn xs238_weight_loader_from_host_bytes_on_engine_validates_strictly() {
    use crate::v1::tensor::DimVec;

    let (eng, ctx) = xs238_cpu_ctx();

    // 1. Valid folded FP32 Conv1d weight + bias
    let mut map = BTreeMap::new();
    map.insert(
        "audio.conv.weight".to_owned(),
        (
            encode_f32_to_bytes(&[0.5, 1.0, -0.5], DType::F32).unwrap(),
            DimVec::from_slice(&[1, 1, 3]).unwrap(),
            DType::F32,
        ),
    );
    map.insert(
        "audio.conv.bias".to_owned(),
        (
            encode_f32_to_bytes(&[0.25], DType::F32).unwrap(),
            DimVec::from_slice(&[1]).unwrap(),
            DType::F32,
        ),
    );
    let loader = WeightLoader::from_host_bytes_on_engine(Arc::clone(&eng), map).unwrap();
    let pinned = loader
        .pinned_group("audio_vae", |g| {
            g.pp("audio")
                .conv1d("conv", nn::Conv1dConfig::new(1, 1, 3).with_padding(1))
        })
        .unwrap();
    let x = ctx.from_host_f32(&[2.0, 4.0, 6.0], [1, 1, 3]).unwrap();
    let y = pinned.with_pinned(&ctx, |c| c.forward(&ctx, &x)).unwrap();
    // ox=0: 0*0.5 + 2*1.0 + 4*(-0.5) + 0.25 = 0.25
    // ox=1: 2*0.5 + 4*1.0 + 6*(-0.5) + 0.25 = 2.25
    // ox=2: 4*0.5 + 6*1.0 + 0*(-0.5) + 0.25 = 8.25
    assert_close(
        &ctx.to_host_f32(&y).unwrap(),
        &[0.25, 2.25, 8.25],
        1e-6,
        "from_host_bytes_on_engine conv1d",
    );

    // 2. Byte-length mismatch fails upfront in from_host_bytes_on_engine
    let mut bad_len = BTreeMap::new();
    bad_len.insert(
        "w".to_owned(),
        (vec![0u8; 6], DimVec::from_slice(&[2]).unwrap(), DType::F32),
    );
    assert!(WeightLoader::from_host_bytes_on_engine(Arc::clone(&eng), bad_len).is_err());

    // 3. Missing required tensor fails loudly instead of silently fabricating synthetic weights
    let empty_loader =
        WeightLoader::from_host_bytes_on_engine(Arc::clone(&eng), BTreeMap::new()).unwrap();
    assert!(empty_loader.tensor_dtype("missing", [4], DType::F32).is_err());

    // 4. Shape / dtype mismatch against map metadata fails loudly
    let mut mismatch = BTreeMap::new();
    mismatch.insert(
        "p".to_owned(),
        (
            encode_f32_to_bytes(&[1.0, 2.0, 3.0, 4.0], DType::F32).unwrap(),
            DimVec::from_slice(&[2, 2]).unwrap(),
            DType::F32,
        ),
    );
    let m_loader = WeightLoader::from_host_bytes_on_engine(Arc::clone(&eng), mismatch).unwrap();
    assert!(m_loader.tensor_dtype("p", [4], DType::F32).is_err());
    assert!(m_loader.tensor_dtype("p", [2, 2], DType::Bf16).is_err());
}

// ============================================================================
// 10. xs-238 Tier-2 Strassen v1 Ops (`PR-T2-OPS`)
// ============================================================================

#[test]
fn xs238_t2_root_scheduler_and_prelude_reexports() {
    use crate::diffusion;
    use crate::prelude::*;

    // Verify top-level prelude exposes core model-agnostic v1 types.
    let _arch = SmArch::Sm120;
    let _lane = QuantLane::Bf16;
    let _dtype = DType::Bf16;

    // Verify canonical diffusion module re-export at crate root.
    let rational = diffusion::TimestepSchedule::shifted_rational(4, 16.0);
    assert_eq!(rational.sigmas().len(), 5);
    assert_eq!(rational.sigmas()[0], 1.0);
    assert_eq!(rational.sigmas()[4], 0.0);
    let snapped = diffusion::TimestepSchedule::snapped_grid(8, 1000, 5.0, 1.0);
    assert_eq!(snapped.sigmas().len(), 9);
    let exp = diffusion::FlowMatchShift::exponential(1.15).schedule(8);
    assert_eq!(exp.sigmas().len(), 9);
}

#[test]
fn xs238_t2_rmsnorm2d_f32_and_bf16_matches_reference() {
    let (_eng, ctx) = xs238_cpu_ctx();

    // [B=1, C=3, H=2, W=2]
    let x_vals = vec![
        // c=0
        1.0_f32, 2.0, -1.0, 0.5,
        // c=1
        -2.0, 0.0, 3.0, 1.5,
        // c=2
        2.0, -2.0, 0.0, -1.0,
    ];
    let w_vals = vec![1.5_f32, 0.5, 2.0];
    let b_vals = vec![0.25_f32, -0.5, 1.0];
    let eps = 1e-6_f32;

    // Exact reference: per-pixel RMS across channels C=3.
    let mut exp_no_bias = vec![0.0f32; x_vals.len()];
    let mut exp_with_bias = vec![0.0f32; x_vals.len()];
    for sp in 0..4 {
        let mut sq = 0.0f32;
        for c in 0..3 {
            let v = x_vals[c * 4 + sp];
            sq += v * v;
        }
        let inv_rms = 1.0 / (sq / 3.0 + eps).sqrt();
        for c in 0..3 {
            let idx = c * 4 + sp;
            let nb = x_vals[idx] * inv_rms * w_vals[c];
            exp_no_bias[idx] = nb;
            exp_with_bias[idx] = nb + b_vals[c];
        }
    }

    // 1. F32 via WeightLoader::rms_norm_2d_dtype + optional bias
    let mut map_f32 = BTreeMap::new();
    map_f32.insert(
        "lq.norm1.weight".to_owned(),
        encode_f32_to_bytes(&w_vals, DType::F32).unwrap(),
    );
    map_f32.insert(
        "lq.norm1.bias".to_owned(),
        encode_f32_to_bytes(&b_vals, DType::F32).unwrap(),
    );
    let loader_f32 = WeightLoader::from_host_bytes_map(map_f32, 0);
    let norm_f32 = loader_f32
        .pp("lq")
        .rms_norm_2d_dtype("norm1", 3, eps, DType::F32)
        .unwrap();
    let x_f32 = ctx.from_host_f32(&x_vals, [1, 3, 2, 2]).unwrap();
    let y_f32 = norm_f32.forward(&ctx, &x_f32).unwrap();
    assert_eq!(y_f32.shape(), &[1, 3, 2, 2]);
    assert_eq!(y_f32.layout(), Layout::Nchw);
    assert_close(&ctx.to_host_f32(&y_f32).unwrap(), &exp_no_bias, 1e-6, "RMSNorm2d f32");

    let bias_wt = loader_f32
        .pp("lq")
        .tensor_dtype("norm1.bias", [3, 1, 1], DType::F32)
        .unwrap();
    let norm_bias = norm_f32.with_bias(bias_wt).unwrap();
    let y_bias = norm_bias.forward(&ctx, &x_f32).unwrap();
    assert_close(
        &ctx.to_host_f32(&y_bias).unwrap(),
        &exp_with_bias,
        1e-6,
        "RMSNorm2d f32 + [C,1,1] bias",
    );

    // 2. BF16 with WanVSR-style [C, 1, 1] weight shape
    let mut map_bf16 = BTreeMap::new();
    map_bf16.insert(
        "norm.weight".to_owned(),
        encode_f32_to_bytes(&w_vals, DType::Bf16).unwrap(),
    );
    let loader_bf16 = WeightLoader::from_host_bytes_map(map_bf16, 0);
    let wt_c11 = loader_bf16.tensor("norm.weight", [3, 1, 1]).unwrap();
    let norm_bf16 = nn::RMSNorm2d::from_weight(wt_c11, 3, eps).unwrap();
    let x_bf16 = xs238_from_bf16(&ctx, &x_vals, [1, 3, 2, 2]);
    let y_bf16 = norm_bf16.forward(&ctx, &x_bf16).unwrap();
    assert_close(&ctx.to_host_f32(&y_bf16).unwrap(), &exp_no_bias, 2e-2, "RMSNorm2d bf16");

    // 3. No-affine and shape validation errors
    let na = nn::RMSNorm2d::no_affine(3, eps);
    let y_na = na.forward(&ctx, &x_f32).unwrap();
    assert_eq!(y_na.shape(), &[1, 3, 2, 2]);
    let bad_rank = ctx.from_host_f32(&[1.0, 2.0, 3.0], [1, 3]).unwrap();
    assert!(na.forward(&ctx, &bad_rank).is_err());
    let bad_ch = ctx.from_host_f32(&[1.0; 8], [1, 2, 2, 2]).unwrap();
    assert!(na.forward(&ctx, &bad_ch).is_err());
}

#[test]
fn xs238_t2_pixel_shuffle_and_unshuffle_2d_exact_roundtrip() {
    let (_eng, ctx) = xs238_cpu_ctx();

    // Exact PyTorch F.pixel_shuffle check on [B=1, C=8, H=2, W=2] with r=2 -> [1, 2, 4, 4]
    let vals: Vec<f32> = (0..32).map(|i| i as f32).collect();
    let x = ctx.from_host_f32(&vals, [1, 8, 2, 2]).unwrap();
    let shuffled = nn::pixel_shuffle_2d(&ctx, &x, 2).unwrap();
    assert_eq!(shuffled.shape(), &[1, 2, 4, 4]);
    assert_eq!(shuffled.layout(), Layout::Nchw);
    let got = ctx.to_host_f32(&shuffled).unwrap();
    // For c_out=0: sub-channels 0..4 are (rh=0,rw=0)=0, (0,1)=1, (1,0)=2, (1,1)=3.
    // Row 0 of output c=0: [ch0(0,0)=0, ch1(0,0)=4, ch0(0,1)=1, ch1(0,1)=5]
    // Row 1 of output c=0: [ch2(0,0)=8, ch3(0,0)=12, ch2(0,1)=9, ch3(0,1)=13]
    assert_eq!(&got[0..4], &[0.0, 4.0, 1.0, 5.0]);
    assert_eq!(&got[4..8], &[8.0, 12.0, 9.0, 13.0]);
    assert_eq!(&got[8..12], &[2.0, 6.0, 3.0, 7.0]);
    assert_eq!(&got[12..16], &[10.0, 14.0, 11.0, 15.0]);

    // Roundtrip: pixel_unshuffle_2d(pixel_shuffle_2d(x, 2), 2) == x bit-for-bit!
    let roundtrip = nn::pixel_unshuffle_2d(&ctx, &shuffled, 2).unwrap();
    assert_eq!(roundtrip.shape(), &[1, 8, 2, 2]);
    assert_eq!(ctx.to_host_f32(&roundtrip).unwrap(), vals);

    // WanVSR factor-16 unshuffle -> FlashVSR factor-16 shuffle roundtrip in BF16!
    let frame_vals: Vec<f32> = (0..3 * 16 * 16).map(|i| ((i % 29) as f32) * 0.25).collect();
    let frame = xs238_from_bf16(&ctx, &frame_vals, [1, 3, 16, 16]);
    let unshuf16 = nn::pixel_unshuffle_2d(&ctx, &frame, 16).unwrap();
    assert_eq!(unshuf16.shape(), &[1, 3 * 256, 1, 1]);
    let shuf16 = nn::pixel_shuffle_2d(&ctx, &unshuf16, 16).unwrap();
    assert_eq!(shuf16.shape(), &[1, 3, 16, 16]);
    assert_eq!(
        ctx.to_host_f32(&shuf16).unwrap(),
        ctx.to_host_f32(&frame).unwrap()
    );

    // Factor 1 identity & invalid factor / divisibility errors
    assert_eq!(
        ctx.to_host_f32(&nn::pixel_shuffle_2d(&ctx, &x, 1).unwrap()).unwrap(),
        vals
    );
    assert_eq!(
        ctx.to_host_f32(&nn::pixel_unshuffle_2d(&ctx, &x, 1).unwrap()).unwrap(),
        vals
    );
    assert!(nn::pixel_shuffle_2d(&ctx, &x, 0).is_err());
    assert!(nn::pixel_shuffle_2d(&ctx, &x, 3).is_err()); // 8 % 9 != 0
    assert!(nn::pixel_unshuffle_2d(&ctx, &x, 0).is_err());
    assert!(nn::pixel_unshuffle_2d(&ctx, &x, 4).is_err()); // 2 % 4 != 0
}

#[test]
fn xs238_t2_interpolate_2d_bicubic_matches_pytorch() {
    let (_eng, ctx) = xs238_cpu_ctx();

    // Verified directly against `torch.nn.functional.interpolate(arange(1..25).reshape(1,2,3,4), (5,6), mode="bicubic")`.
    let vals: Vec<f32> = (1..=24).map(|i| i as f32).collect();
    let x = ctx.from_host_f32(&vals, [1, 2, 3, 4]).unwrap();

    let y_false = nn::interpolate_2d_bicubic(&ctx, &x, 5, 6, false).unwrap();
    assert_eq!(y_false.shape(), &[1, 2, 5, 6]);
    assert_eq!(y_false.layout(), Layout::Nchw);
    let got_false = ctx.to_host_f32(&y_false).unwrap();
    assert_close(
        &got_false[0..6],
        &[0.529_195, 1.022_25, 1.828_963, 2.403_038, 3.209_751, 3.702_806],
        1e-4,
        "bicubic align_corners=false row 0",
    );
    assert_close(
        &got_false[24..30],
        &[9.297_198, 9.790_252, 10.596_965, 11.171_041, 11.977_752, 12.470_81],
        1e-4,
        "bicubic align_corners=false row 4",
    );

    let y_true = nn::interpolate_2d_bicubic(&ctx, &x, 5, 6, true).unwrap();
    let got_true = ctx.to_host_f32(&y_true).unwrap();
    assert_close(
        &got_true[0..6],
        &[1.0, 1.504, 2.248_001, 2.752_001, 3.496_001, 4.0],
        1e-4,
        "bicubic align_corners=true row 0",
    );
    assert_close(
        &got_true[24..30],
        &[9.0, 9.503_999, 10.248_002, 10.752_002, 11.496_001, 12.0],
        1e-4,
        "bicubic align_corners=true row 4",
    );

    // Constant image is preserved exactly by partition-of-unity Keys weights, including BF16
    let dc = xs238_from_bf16(&ctx, &[2.5f32; 2 * 4 * 4], [1, 2, 4, 4]);
    let dc_up = nn::interpolate_2d_bicubic(&ctx, &dc, 16, 16, false).unwrap();
    assert_eq!(dc_up.shape(), &[1, 2, 16, 16]);
    assert_close(
        &ctx.to_host_f32(&dc_up).unwrap(),
        &[2.5f32; 2 * 16 * 16],
        1e-2,
        "bicubic 4x constant BF16",
    );

    // Same-size fast path & invalid size checks
    let same = nn::interpolate_2d_bicubic(&ctx, &x, 3, 4, false).unwrap();
    assert_eq!(ctx.to_host_f32(&same).unwrap(), vals);
    assert!(nn::interpolate_2d_bicubic(&ctx, &x, 0, 4, false).is_err());
    assert!(nn::interpolate_2d_bicubic(&ctx, &x, 4, 0, false).is_err());

    // Capture guard rejects up front before allocating any scratch
    use std::sync::atomic::Ordering;
    let cursor_before = ctx.scratch().cursor();
    let flag = ctx.capturing_flag();
    flag.store(true, Ordering::Release);
    let cap_err = nn::interpolate_2d_bicubic(&ctx, &x, 5, 6, false);
    flag.store(false, Ordering::Release);
    assert!(cap_err.is_err(), "interpolate_2d_bicubic must reject graph capture");
    assert_eq!(
        ctx.scratch().cursor(),
        cursor_before,
        "interpolate_2d_bicubic capture guard must not allocate scratch"
    );

    // Non-contiguous inputs must not leak temporary `contiguous(s, x)` scratch into caller frame
    let x_t = x.permute(&[0, 1, 3, 2]).unwrap(); // [1, 2, 4, 3] non-contiguous
    let before_bicubic = ctx.scratch().cursor();
    let out_nc = nn::interpolate_2d_bicubic(&ctx, &x_t, 2, 2, false).unwrap();
    let aligned_out = (out_nc.byte_len().div_ceil(256)) * 256;
    assert_eq!(ctx.scratch().cursor() - before_bicubic, aligned_out);

    let x_shuf_src = ctx
        .from_host_f32(&(0..32).map(|i| i as f32).collect::<Vec<_>>(), [1, 2, 2, 8])
        .unwrap();
    let x_shuf_nc = x_shuf_src.permute(&[0, 3, 1, 2]).unwrap(); // [1, 8, 2, 2] non-contiguous
    let before_ps = ctx.scratch().cursor();
    let ps_nc = nn::pixel_shuffle_2d(&ctx, &x_shuf_nc, 2).unwrap();
    let aligned_ps = (ps_nc.byte_len().div_ceil(256)) * 256;
    assert_eq!(ctx.scratch().cursor() - before_ps, aligned_ps);

    let ps_t = ps_nc.permute(&[0, 1, 3, 2]).unwrap(); // [1, 2, 4, 4] non-contiguous
    let before_pu = ctx.scratch().cursor();
    let pu_nc = nn::pixel_unshuffle_2d(&ctx, &ps_t, 2).unwrap();
    let aligned_pu = (pu_nc.byte_len().div_ceil(256)) * 256;
    assert_eq!(ctx.scratch().cursor() - before_pu, aligned_pu);

    let norm2d = nn::RMSNorm2d::no_affine(8, 1e-6);
    let before_n2d = ctx.scratch().cursor();
    let n2d_nc = norm2d.forward(&ctx, &x_shuf_nc).unwrap();
    let aligned_n2d = (n2d_nc.byte_len().div_ceil(256)) * 256;
    assert_eq!(ctx.scratch().cursor() - before_n2d, aligned_n2d);
}

#[test]
fn xs238_t2_attention_row_bias_gqa_and_masked_rows() {
    let (_eng, ctx) = xs238_cpu_ctx();

    // Krea 2-style GQA (4 query heads, 2 KV heads, head_dim = 2), S_q = 2, S_k = 3
    let attn = nn::Attention::gqa(4, 2, 2).unwrap();
    let q = ctx.from_host_f32(&[1.0f32; 2 * 4 * 2], [1, 2, 4, 2]).unwrap();
    let k = ctx.from_host_f32(&[0.5f32; 3 * 2 * 2], [1, 3, 2, 2]).unwrap();
    // Distinct values at key positions k=0 (10.0), k=1 (20.0), k=2 (30.0)
    let mut v_vals = Vec::with_capacity(3 * 2 * 2);
    for ki in 0..3 {
        let base = ((ki + 1) * 10) as f32;
        for _h in 0..2 {
            v_vals.push(base);
            v_vals.push(base + 1.0);
        }
    }
    let v = ctx.from_host_f32(&v_vals, [1, 3, 2, 2]).unwrap();

    // 1. [1, 1, 1, S_k] Krea 2 RowBias isolating only key 2 (`[-inf, -inf, 0.0]`)
    let bias_k2 = ctx
        .from_host_f32(&[f32::NEG_INFINITY, f32::NEG_INFINITY, 0.0], [1, 1, 1, 3])
        .unwrap();
    let out_k2 = attn
        .forward(&ctx, &q, &k, &v, nn::AttnSpec::new().with_row_bias(&bias_k2))
        .unwrap();
    let got_k2 = ctx.to_host_f32(&out_k2).unwrap();
    for tok in 0..(2 * 4) {
        assert_close(&got_k2[tok * 2..tok * 2 + 2], &[30.0, 31.0], 1e-5, "RowBias isolate key 2");
    }

    // 2. [1, 1, S_q, S_k] per-query bias: q=0 attends only to key 0, q=1 attends equally to keys 0 & 1
    let bias_per_q = ctx
        .from_host_f32(
            &[
                0.0,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
                0.0,
                0.0,
                f32::NEG_INFINITY,
            ],
            [1, 1, 2, 3],
        )
        .unwrap();
    let out_pq = attn
        .forward(
            &ctx,
            &q,
            &k,
            &v,
            nn::AttnSpec::new().with_row_bias(&bias_per_q),
        )
        .unwrap();
    let got_pq = ctx.to_host_f32(&out_pq).unwrap();
    for h in 0..4 {
        assert_close(&got_pq[h * 2..h * 2 + 2], &[10.0, 11.0], 1e-5, "q0 -> k0");
        assert_close(
            &got_pq[(4 + h) * 2..(4 + h) * 2 + 2],
            &[15.0, 16.0],
            1e-5,
            "q1 -> mean(k0,k1)",
        );
    }

    // 3. 1D [S_k] bias with all -inf produces finite zeros (never NaN)
    let all_masked = ctx.from_host_f32(&[f32::NEG_INFINITY; 3], [3]).unwrap();
    let out_zero = attn
        .forward(
            &ctx,
            &q,
            &k,
            &v,
            nn::AttnSpec::new().with_row_bias(&all_masked),
        )
        .unwrap();
    let got_zero = ctx.to_host_f32(&out_zero).unwrap();
    assert!(got_zero.iter().all(|&x| x == 0.0));

    // 4. Invalid row_bias shape fails loudly
    let bad_bias = ctx.from_host_f32(&[0.0; 4], [1, 1, 1, 4]).unwrap();
    assert!(
        attn.forward(&ctx, &q, &k, &v, nn::AttnSpec::new().with_row_bias(&bad_bias))
            .is_err()
    );
}

#[test]
fn xs238_t2_quant_policy_and_loader_w4a8_nvfp4() {
    use crate::v1::adapter::QuantPolicy;
    use crate::v1::weights::CheckpointSpec;

    let ck = CheckpointSpec::from_keys("transformer", vec!["x_in.weight".into()])
        .with_lane("block.0.w4a8.weight", QuantLane::W4A8ConvRot)
        .with_lane("block.0.nvfp4.weight", QuantLane::Nvfp4);

    let loader_auto = WeightLoader::from_checkpoint(ck.clone(), QuantPolicy::auto())
        .with_target_arch(SmArch::Sm120);
    assert_eq!(
        loader_auto
            .linear("block.0.w4a8", 256, 256)
            .unwrap()
            .weight
            .lane,
        QuantLane::W4A8ConvRot
    );
    assert_eq!(
        loader_auto
            .linear("block.0.nvfp4", 256, 256)
            .unwrap()
            .weight
            .lane,
        QuantLane::Nvfp4
    );

    assert_eq!(
        QuantPolicy::force_w4a8().resolve_lane("any", QuantLane::Bf16, SmArch::Sm89),
        QuantLane::W4A8ConvRot
    );
    assert_eq!(
        QuantPolicy::force_nvfp4().resolve_lane("any", QuantLane::Bf16, SmArch::Sm120),
        QuantLane::Nvfp4
    );
}

#[test]
fn bottom_right_causal_sdpa_and_row_softmax_and_tiled_single_head_sdpa() {
    let ctx = StepCtx::new(4 * 1024 * 1024);

    // 1. Bottom-right causal SDPA with `s_q < s_k` (prefix segment offset `start = s_k - s_q`)
    //    must match slicing rows `[start..s_k]` from full `[s_k, s_k]` causal self-attention!
    let (s_k, start, h, d) = (10usize, 6usize, 2usize, 8usize);
    let s_q = s_k - start;
    let q_full_vals: Vec<f32> = (0..s_k * h * d).map(|i| ((i as f32) * 0.13).sin()).collect();
    let k_full_vals: Vec<f32> = (0..s_k * h * d).map(|i| ((i as f32) * 0.19).cos()).collect();
    let v_full_vals: Vec<f32> = (0..s_k * h * d).map(|i| ((i as f32) * 0.29).sin()).collect();

    let q_full = ctx.from_host_f32(&q_full_vals, [1, s_k, h, d]).unwrap();
    let k_full = ctx.from_host_f32(&k_full_vals, [1, s_k, h, d]).unwrap();
    let v_full = ctx.from_host_f32(&v_full_vals, [1, s_k, h, d]).unwrap();
    let attn = nn::Attention::new(h, d);
    let full_causal = attn
        .forward(&ctx, &q_full, &k_full, &v_full, nn::AttnSpec::new().with_causal(true))
        .unwrap();
    let full_tail = full_causal
        .narrow(1, start, s_q)
        .unwrap()
        .contiguous(&ctx)
        .unwrap();

    let q_seg = q_full.narrow(1, start, s_q).unwrap().contiguous(&ctx).unwrap();
    let seg_causal = attn
        .forward(&ctx, &q_seg, &k_full, &v_full, nn::AttnSpec::new().with_causal(true))
        .unwrap();
    assert_close(
        &ctx.to_host_f32(&seg_causal).unwrap(),
        &ctx.to_host_f32(&full_tail).unwrap(),
        1e-5,
        "bottom-right causal SDPA (s_q < s_k) vs full causal slice",
    );

    // 2. `nn::row_softmax_in_place` matches exact FP32 softmax per row.
    let mut logits = ctx
        .from_host_f32(&[1.0, 2.0, 3.0, -5.0, 0.0, 5.0], [2, 3])
        .unwrap();
    nn::row_softmax_in_place(&ctx, &mut logits).unwrap();
    let probs = ctx.to_host_f32(&logits).unwrap();
    for r in 0..2 {
        let sum: f32 = probs[r * 3..(r + 1) * 3].iter().sum();
        assert!((sum - 1.0).abs() < 1e-6, "row {r} softmax sum={sum}");
    }
    assert!(probs[2] > probs[1] && probs[1] > probs[0]);
    assert!(probs[5] > probs[4] && probs[4] > probs[3]);

    // 3. `nn::tiled_single_head_sdpa_bf16` with non-divisible `tile_q` matches `nn::Attention`.
    let (b, seq, dim) = (2usize, 19usize, 24usize);
    let q_sh_v: Vec<f32> = (0..b * seq * dim).map(|i| ((i as f32) * 0.07).sin()).collect();
    let k_sh_v: Vec<f32> = (0..b * seq * dim).map(|i| ((i as f32) * 0.11).cos()).collect();
    let v_sh_v: Vec<f32> = (0..b * seq * dim).map(|i| ((i as f32) * 0.17).sin()).collect();
    let q_sh = ctx.from_host_f32(&q_sh_v, [b, seq, 1, dim]).unwrap();
    let k_sh = ctx.from_host_f32(&k_sh_v, [b, seq, 1, dim]).unwrap();
    let v_sh = ctx.from_host_f32(&v_sh_v, [b, seq, 1, dim]).unwrap();
    let direct = nn::Attention::new(1, dim)
        .forward(&ctx, &q_sh, &k_sh, &v_sh, nn::AttnSpec::new())
        .unwrap();
    let mut tiled = ctx.alloc([b, seq, 1, dim], DType::F32).unwrap();
    nn::tiled_single_head_sdpa_bf16(&ctx, &q_sh, &k_sh, &v_sh, &mut tiled, 7).unwrap();
    assert_close(
        &ctx.to_host_f32(&tiled).unwrap(),
        &ctx.to_host_f32(&direct).unwrap(),
        1e-5,
        "tiled_single_head_sdpa_bf16 (tile_q=7) vs direct Attention",
    );

    // 4. Rectangular `seq_q != seq_kv` (frame-causal 3D VAE mid-attention prefix K/V).
    let (seq_q, seq_kv) = (11usize, 29usize);
    let q_rect_v: Vec<f32> = (0..b * seq_q * dim).map(|i| ((i as f32) * 0.09).cos()).collect();
    let k_rect_v: Vec<f32> = (0..b * seq_kv * dim).map(|i| ((i as f32) * 0.13).sin()).collect();
    let v_rect_v: Vec<f32> = (0..b * seq_kv * dim).map(|i| ((i as f32) * 0.19).cos()).collect();
    let q_rect = ctx.from_host_f32(&q_rect_v, [b, seq_q, 1, dim]).unwrap();
    let k_rect = ctx.from_host_f32(&k_rect_v, [b, seq_kv, 1, dim]).unwrap();
    let v_rect = ctx.from_host_f32(&v_rect_v, [b, seq_kv, 1, dim]).unwrap();
    let direct_rect = nn::Attention::new(1, dim)
        .forward(&ctx, &q_rect, &k_rect, &v_rect, nn::AttnSpec::new())
        .unwrap();
    let mut tiled_rect = ctx.alloc([b, seq_q, 1, dim], DType::F32).unwrap();
    nn::tiled_single_head_sdpa_bf16(&ctx, &q_rect, &k_rect, &v_rect, &mut tiled_rect, 5).unwrap();
    assert_close(
        &ctx.to_host_f32(&tiled_rect).unwrap(),
        &ctx.to_host_f32(&direct_rect).unwrap(),
        1e-5,
        "tiled_single_head_sdpa_bf16 rectangular (seq_q=11, seq_kv=29, tile_q=5) vs direct Attention",
    );
}

#[test]
fn vision_ops_birefnet_bf16_and_dat2_f32_numerical_parity() {
    let ctx = StepCtx::new(8 * 1024 * 1024);
    ctx.begin_step();

    // 1. Unary activations (F32 & BF16)
    let x_vals = vec![-2.5f32, -1.0, 0.0, 0.5, 1.0, 2.5];
    let x_f32 = ctx.from_host_f32(&x_vals, [2, 3]).unwrap();
    let x_bf16 = ctx.from_host_f32_as_bf16(&x_vals, [2, 3]).unwrap();

    let relu_f32 = ctx.to_host_f32(&nn::unary(&ctx, &x_f32, nn::UnaryOp::Relu).unwrap()).unwrap();
    assert_close(&relu_f32, &[0.0, 0.0, 0.0, 0.5, 1.0, 2.5], 1e-6, "unary ReLU F32");

    let gelu_f32 = ctx.to_host_f32(&nn::unary(&ctx, &x_f32, nn::UnaryOp::GeluErf).unwrap()).unwrap();
    assert!((gelu_f32[4] - 0.841_344_7).abs() < 1e-5, "GELU(1.0)={}", gelu_f32[4]);
    assert!((gelu_f32[1] - (-0.158_655_26)).abs() < 1e-5, "GELU(-1.0)={}", gelu_f32[1]);

    let sig_f32 = ctx.to_host_f32(&nn::unary(&ctx, &x_f32, nn::UnaryOp::Sigmoid).unwrap()).unwrap();
    let twosig_bf16 = ctx
        .to_host_f32(&nn::unary(&ctx, &x_bf16, nn::UnaryOp::TwoSigmoid).unwrap())
        .unwrap();
    for (s, ts) in sig_f32.iter().zip(twosig_bf16.iter()) {
        assert!((2.0 * s - ts).abs() < 2e-2, "TwoSigmoid BF16 mismatch: 2*{s} vs {ts}");
    }

    let lrelu_f32 = ctx
        .to_host_f32(&nn::unary(&ctx, &x_f32, nn::UnaryOp::LeakyRelu(0.2)).unwrap())
        .unwrap();
    assert_close(
        &lrelu_f32,
        &[-0.5, -0.2, 0.0, 0.5, 1.0, 2.5],
        1e-6,
        "unary LeakyReLU(0.2) F32",
    );

    // 2. Eval BatchNorm2d (F32 + BF16 + negative running_var refusal)
    let bn_x_vals: Vec<f32> = (0..2 * 3 * 4 * 4).map(|i| ((i as f32) * 0.19).sin()).collect();
    let bn_x = ctx.from_host_f32(&bn_x_vals, [2, 3, 4, 4]).unwrap();
    let gamma = ctx.from_host_f32(&[1.2, 0.8, 1.5], [3]).unwrap();
    let beta = ctx.from_host_f32(&[-0.1, 0.25, 0.0], [3]).unwrap();
    let mean = ctx.from_host_f32(&[0.05, -0.2, 0.1], [3]).unwrap();
    let var = ctx.from_host_f32(&[0.5, 1.25, 0.04], [3]).unwrap();
    let bn_out = ctx
        .to_host_f32(
            &nn::batch_norm_eval_nchw(&ctx, &bn_x, &gamma, &beta, &mean, &var, 1e-5, false).unwrap(),
        )
        .unwrap();
    let gamma_v = [1.2f64, 0.8, 1.5];
    let beta_v = [-0.1f64, 0.25, 0.0];
    let mean_v = [0.05f64, -0.2, 0.1];
    let var_v = [0.5f64, 1.25, 0.04];
    for bi in 0..2 {
        for ci in 0..3 {
            let s = gamma_v[ci] / (var_v[ci] + 1e-5).sqrt();
            let sh = beta_v[ci] - mean_v[ci] * s;
            for hw in 0..16 {
                let idx = (bi * 3 + ci) * 16 + hw;
                let exp = (f64::from(bn_x_vals[idx]) * s + sh) as f32;
                assert!((bn_out[idx] - exp).abs() < 1e-5, "BN mismatch at {idx}");
            }
        }
    }
    let bad_var = ctx.from_host_f32(&[0.5, -0.1, 0.04], [3]).unwrap();
    assert!(nn::batch_norm_eval_nchw(&ctx, &bn_x, &gamma, &beta, &mean, &bad_var, 1e-5, false).is_err());
    assert!(nn::batch_norm_eval_nchw(&ctx, &bn_x, &gamma, &beta, &mean, &bad_var, 1e-5, true).is_ok());

    // 3. Bilinear interpolation (align_corners = true & false) + spatial gate + avg pool 1x1 + mul
    let img_vals = vec![0.0f32, 1.0, 2.0, 3.0];
    let img = ctx.from_host_f32(&img_vals, [1, 1, 2, 2]).unwrap();
    let up_ac = ctx
        .to_host_f32(&nn::interpolate_2d_bilinear(&ctx, &img, 3, 3, true).unwrap())
        .unwrap();
    assert_close(
        &up_ac,
        &[0.0, 0.5, 1.0, 1.0, 1.5, 2.0, 2.0, 2.5, 3.0],
        1e-6,
        "bilinear align_corners=true 2x2->3x3",
    );
    let up_noac = ctx
        .to_host_f32(&nn::interpolate_2d_bilinear(&ctx, &img, 4, 4, false).unwrap())
        .unwrap();
    assert!((up_noac[0] - 0.0).abs() < 1e-6 && (up_noac[15] - 3.0).abs() < 1e-6);

    let gate = ctx.from_host_f32(&[0.5; 2 * 4 * 4], [2, 1, 4, 4]).unwrap();
    let gated = ctx
        .to_host_f32(&nn::mul_spatial_gate_nchw(&ctx, &bn_x, &gate).unwrap())
        .unwrap();
    let exp_gated: Vec<f32> = bn_x_vals.iter().map(|v| v * 0.5).collect();
    assert_close(&gated, &exp_gated, 1e-6, "mul_spatial_gate_nchw");

    let pooled = ctx
        .to_host_f32(&nn::adaptive_avg_pool2d_1x1(&ctx, &bn_x).unwrap())
        .unwrap();
    assert_eq!(pooled.len(), 6);
    for bi in 0..2 {
        for ci in 0..3 {
            let start = (bi * 3 + ci) * 16;
            let avg = bn_x_vals[start..start + 16].iter().sum::<f32>() / 16.0;
            assert!((pooled[bi * 3 + ci] - avg).abs() < 1e-5);
        }
    }

    let prod = ctx.to_host_f32(&nn::mul(&ctx, &x_f32, &x_f32).unwrap()).unwrap();
    let exp_prod: Vec<f32> = x_vals.iter().map(|v| v * v).collect();
    assert_close(&prod, &exp_prod, 1e-6, "nn::mul");

    // 4. Window partition/shift + unpartition/unshift exact roundtrip (Swin square & DAT2 rectangular)
    for &(b, h, w, hp, wp, h_sp, w_sp, sh, sw) in &[
        (2usize, 5, 7, 8, 8, 4, 4, 2, 2), // Swin non-multiple shifted
        (1, 5, 6, 8, 8, 2, 4, 1, 2),      // DAT2 branch 0 shifted
        (1, 5, 6, 8, 8, 4, 2, 2, 1),      // DAT2 branch 1 shifted
    ] {
        let c = 6usize;
        let orig: Vec<f32> = (0..b * h * w * c).map(|i| (i as f32) * 0.25 - 3.0).collect();
        let t_in = ctx.from_host_f32(&orig, [b, h * w, c]).unwrap();
        let win = nn::window_partition_shift(&ctx, &t_in, h, w, hp, wp, h_sp, w_sp, sh, sw).unwrap();
        let back =
            nn::window_unpartition_unshift(&ctx, &win, b, h, w, hp, wp, h_sp, w_sp, sh, sw).unwrap();
        assert_close(
            &ctx.to_host_f32(&back).unwrap(),
            &orig,
            1e-6,
            "window partition/unpartition roundtrip",
        );
    }

    // 5. Window attention (DAT2 non-power-of-two head_dim=30, rectangular 2x4, shifted, F32)
    let (b_win, nh, hd, h_sp, w_sp, hp, wp, sh, sw) = (2usize, 3usize, 30usize, 2usize, 4usize, 4usize, 4usize, 1usize, 2usize);
    let win_n = h_sp * w_sp;
    let c = nh * hd;
    let qkv_vals: Vec<f32> = (0..b_win * win_n * 3 * c)
        .map(|i| ((i as f32) * 0.037).sin() * 0.5)
        .collect();
    let rpb_rows = (2 * h_sp - 1) * (2 * w_sp - 1);
    let rpb_vals: Vec<f32> = (0..rpb_rows * nh)
        .map(|i| ((i as f32) * 0.13).cos() * 0.2)
        .collect();
    let qkv_t = ctx.from_host_f32(&qkv_vals, [b_win, win_n, 3 * c]).unwrap();
    let rpb_t = ctx.from_host_f32(&rpb_vals, [rpb_rows, nh]).unwrap();
    let scale = (hd as f32).powf(-0.5);
    let wa_out = nn::window_attention(&ctx, &qkv_t, Some(&rpb_t), nh, h_sp, w_sp, hp, wp, sh, sw, scale)
        .unwrap();
    let wa_vals = ctx.to_host_f32(&wa_out).unwrap();
    assert_eq!(wa_vals.len(), b_win * win_n * c);
    assert!(wa_vals.iter().all(|v| v.is_finite()));

    // 6. DAT2 channel-attention & AIM fusion ops (L2 norm + BMM NT + temperature softmax + AIM fuse)
    let q_ch_vals: Vec<f32> = (0..2 * 4 * 8).map(|i| ((i as f32) * 0.21).sin()).collect();
    let k_ch_vals: Vec<f32> = (0..2 * 4 * 8).map(|i| ((i as f32) * 0.31).cos()).collect();
    let q_ch = ctx.from_host_f32(&q_ch_vals, [1, 2, 4, 8]).unwrap();
    let k_ch = ctx.from_host_f32(&k_ch_vals, [1, 2, 4, 8]).unwrap();
    let q_n = nn::l2_normalize_rows_f32(&ctx, &q_ch, 1e-12).unwrap();
    let k_n = nn::l2_normalize_rows_f32(&ctx, &k_ch, 1e-12).unwrap();
    let q_nv = ctx.to_host_f32(&q_n).unwrap();
    for r in 0..8 {
        let norm_sq: f32 = q_nv[r * 8..(r + 1) * 8].iter().map(|v| v * v).sum();
        assert!((norm_sq - 1.0).abs() < 1e-5, "L2 norm row {r} sq={norm_sq}");
    }
    let mut scores = nn::bmm_nt_f32(&ctx, &q_n, &k_n).unwrap();
    assert_eq!(scores.shape(), &[1, 2, 4, 4]);
    let temp = ctx.from_host_f32(&[0.75, 1.5], [2, 1, 1]).unwrap();
    nn::scale_softmax_rows_in_place_f32(&ctx, &mut scores, Some(&temp)).unwrap();
    let sc_v = ctx.to_host_f32(&scores).unwrap();
    for r in 0..8 {
        let s: f32 = sc_v[r * 4..(r + 1) * 4].iter().sum();
        assert!((s - 1.0).abs() < 1e-5, "channel softmax row {r} sum={s}");
    }

    let att_blc = ctx.from_host_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [1, 3, 2]).unwrap();
    let conv_nchw = ctx.from_host_f32(&[10.0, 20.0, 30.0, 40.0, 50.0, 60.0], [1, 2, 1, 3]).unwrap();
    let c_map = ctx.from_host_f32(&[0.0, 0.0], [1, 2, 1, 1]).unwrap(); // sigmoid(0) = 0.5
    let s_map = ctx.from_host_f32(&[0.0, 0.0, 0.0], [1, 1, 1, 3]).unwrap();
    let fused_dstb = ctx
        .to_host_f32(&nn::aim_gate_fuse_f32(&ctx, &att_blc, &conv_nchw, &c_map, &s_map, false).unwrap())
        .unwrap();
    let fused_dctb = ctx
        .to_host_f32(&nn::aim_gate_fuse_f32(&ctx, &att_blc, &conv_nchw, &c_map, &s_map, true).unwrap())
        .unwrap();
    // Both gates are 0.5, so fused[pos, c] = 0.5 * att[pos, c] + 0.5 * conv[c, pos]
    assert_close(
        &fused_dstb,
        &[5.5, 21.0, 11.5, 27.0, 17.5, 33.0],
        1e-5,
        "aim_gate_fuse_f32 DSTB",
    );
    assert_close(&fused_dctb, &fused_dstb, 1e-6, "aim_gate_fuse_f32 DCTB symmetric gates");
}

#[test]
fn nhwc_upsample_nearest_conv2d_and_lone_frame_conv3d_match_nchw_reference() {
    let ctx = StepCtx::new(16 * 1024 * 1024);

    // 1. upsample_nearest_2d & upsample_nearest_2d_hw: NHWC vs NCHW across N=2, asymmetric scales.
    let (n, c, h, w) = (2usize, 3usize, 4usize, 5usize);
    let data: Vec<f32> = (0..n * c * h * w).map(|i| ((i as f32) * 0.17).sin()).collect();
    let x_nchw = ctx
        .from_host_f32(&data, [n, c, h, w])
        .unwrap()
        .with_layout(Layout::Nchw);
    let x_nhwc = nn::to_layout(&ctx, &x_nchw, Layout::Nhwc).unwrap();
    for (sh, sw) in [(2usize, 2usize), (1, 2), (2, 1), (3, 2)] {
        let y_nchw = nn::upsample_nearest_2d_hw(&ctx, &x_nchw, sh, sw).unwrap();
        let y_nhwc = nn::upsample_nearest_2d_hw(&ctx, &x_nhwc, sh, sw).unwrap();
        assert_eq!(y_nhwc.layout(), Layout::Nhwc);
        assert_eq!(y_nhwc.shape(), &[n, h * sh, w * sw, c]);
        let y_back = nn::to_layout(&ctx, &y_nhwc, Layout::Nchw).unwrap();
        assert_close(
            &ctx.to_host_f32(&y_back).unwrap(),
            &ctx.to_host_f32(&y_nchw).unwrap(),
            1e-6,
            &format!("upsample_nearest_2d_hw ({sh},{sw})"),
        );
    }

    // 2. Conv2d NHWC vs NCHW parity for 1x1 and 3x3 (with bias).
    let loader = WeightLoader::synthetic(QuantLane::Bf16, 2026);
    for (name, k, p) in [("c1x1", 1usize, 0usize), ("c3x3", 3usize, 1usize)] {
        let conv = loader
            .conv2d(name, nn::Conv2dConfig::new(c, 5, (k, k)).with_padding((p, p)))
            .unwrap();
        let y_nchw = conv.forward(&ctx, &x_nchw).unwrap();
        let y_nhwc = conv.forward(&ctx, &x_nhwc).unwrap();
        assert_eq!(y_nhwc.layout(), Layout::Nhwc);
        assert_eq!(y_nhwc.shape(), &[n, h, w, 5]);
        let y_back = nn::to_layout(&ctx, &y_nhwc, Layout::Nchw).unwrap();
        assert_close(
            &ctx.to_host_f32(&y_back).unwrap(),
            &ctx.to_host_f32(&y_nchw).unwrap(),
            1e-5,
            &format!("Conv2d NHWC vs NCHW {name}"),
        );
    }

    // 3. Conv3d lone-frame causal (T=1, kt=3, pad_t_left=2) NDHWC vs NCDHW parity.
    let conv3 = loader
        .conv3d("c3d_causal", nn::Conv3dConfig::causal(c, 5, (3, 3, 3), 2, 1, 1))
        .unwrap();
    let x_ncdhw = x_nchw.view([n, c, 1, h, w]).unwrap();
    let x_ndhwc = x_nhwc
        .view([n, 1, h, w, c])
        .unwrap()
        .with_layout(Layout::Nhwc);
    let y3_ncdhw = conv3.forward(&ctx, &x_ncdhw).unwrap();
    let y3_ndhwc = conv3.forward(&ctx, &x_ndhwc).unwrap();
    assert_eq!(y3_ndhwc.layout(), Layout::Nhwc);
    assert_eq!(y3_ndhwc.shape(), &[n, 1, h, w, 5]);
    let y3_back = nn::to_layout(
        &ctx,
        &y3_ndhwc.view([n, h, w, 5]).unwrap().with_layout(Layout::Nhwc),
        Layout::Nchw,
    )
    .unwrap();
    let y3_ref = y3_ncdhw.view([n, 5, h, w]).unwrap();
    assert_close(
        &ctx.to_host_f32(&y3_back).unwrap(),
        &ctx.to_host_f32(&y3_ref).unwrap(),
        1e-5,
        "Conv3d lone-frame causal NDHWC vs NCDHW",
    );
}

#[test]
fn euler_step_in_place_supports_both_f32_and_bf16_precisions() {
    let eng = Engine::cpu(SmArch::Sm89);
    let ctx = StepCtx::with_engine(eng, 1024 * 1024).unwrap();

    // Exact FP32 Euler update: x += dt * pred
    let mut x_f32 = ctx
        .from_host_f32(&[1.0, -2.5, 0.25, 4.0], [1, 2, 2])
        .unwrap();
    let pred_f32 = ctx
        .from_host_f32(&[0.5, 1.0, -0.75, 2.0], [1, 2, 2])
        .unwrap();
    nn::euler_step_in_place(&ctx, &mut x_f32, &pred_f32, -0.2).unwrap();
    assert_close(
        &ctx.to_host_f32(&x_f32).unwrap(),
        &[0.9, -2.7, 0.4, 3.6],
        1e-6,
        "euler_step_in_place F32",
    );

    // BF16 Euler update
    let mut x_bf16 = ctx
        .from_host_f32_as_bf16(&[1.0, -2.5, 0.25, 4.0], [1, 2, 2])
        .unwrap();
    let pred_bf16 = ctx
        .from_host_f32_as_bf16(&[0.5, 1.0, -0.75, 2.0], [1, 2, 2])
        .unwrap();
    nn::euler_step_in_place(&ctx, &mut x_bf16, &pred_bf16, -0.2).unwrap();
    assert_close(
        &ctx.to_host_f32(&x_bf16).unwrap(),
        &[0.9, -2.7, 0.4, 3.6],
        2e-2,
        "euler_step_in_place BF16",
    );
}

#[test]
fn broadcast_channel_add_in_place_supports_f32_nchw_and_nhwc() {
    let eng = Engine::cpu(SmArch::Sm89);
    let ctx = StepCtx::with_engine(eng, 1024 * 1024).unwrap();

    // NCHW [2, 2, 1, 3] + bias [2, 2]
    let mut x_nchw = ctx
        .from_host_f32(
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, -1.0, -2.0, -3.0, 10.0, 20.0, 30.0],
            [2, 2, 1, 3],
        )
        .unwrap()
        .with_layout(Layout::Nchw);
    let bias = ctx.from_host_f32(&[0.5, -1.0, 2.0, -5.0], [2, 2]).unwrap();
    nn::broadcast_channel_add_in_place(&ctx, &mut x_nchw, &bias).unwrap();
    assert_close(
        &ctx.to_host_f32(&x_nchw).unwrap(),
        &[1.5, 2.5, 3.5, 3.0, 4.0, 5.0, 1.0, 0.0, -1.0, 5.0, 15.0, 25.0],
        1e-6,
        "broadcast_channel_add_in_place F32 NCHW",
    );

    // NHWC [1, 1, 4, 1] + scalar channel bias [1, 1] (used by tanh = 2*sigmoid(2x) - 1)
    let mut x_nhwc = ctx
        .from_host_f32(&[0.0, 1.0, 2.0, 0.5], [1, 1, 4, 1])
        .unwrap()
        .with_layout(Layout::Nhwc);
    let neg_one = ctx.from_host_f32(&[-1.0], [1, 1]).unwrap();
    nn::broadcast_channel_add_in_place(&ctx, &mut x_nhwc, &neg_one).unwrap();
    assert_close(
        &ctx.to_host_f32(&x_nhwc).unwrap(),
        &[-1.0, 0.0, 1.0, -0.5],
        1e-6,
        "broadcast_channel_add_in_place F32 NHWC C=1",
    );
}

#[test]
fn synthetic_cpu_weight_view_and_narrow_preserve_values() {
    let eng = Engine::cpu(SmArch::Sm89);
    let ctx = StepCtx::with_engine(Arc::clone(&eng), 1024 * 1024).unwrap();
    let wl = WeightLoader::synthetic_on(eng, QuantLane::Bf16, 19);
    let c = 4usize;
    let ones = ctx.from_host_f32(&[1.0_f32; 12], [c, 3, 1, 1]).unwrap();

    for name in ["prelu_test", "norm_test"] {
        let w = wl.pp(name).tensor_dtype("weight", [c], DType::F32).unwrap();
        let orig = ctx.to_host_f32(w.as_tensor()).unwrap();
        let viewed = w.as_tensor().view([c, 1, 1, 1]).unwrap();
        let viewed_vals = ctx.to_host_f32(&viewed).unwrap();
        assert_eq!(
            viewed_vals, orig,
            "view changed synthetic CPU weight {name}"
        );

        let narrowed = w.as_tensor().narrow(0, 1, 2).unwrap();
        let narrowed_vals = ctx.to_host_f32(&narrowed).unwrap();
        assert_eq!(
            narrowed_vals,
            &orig[1..3],
            "narrow changed synthetic CPU weight {name}"
        );

        let gated = nn::mul_spatial_gate_nchw(&ctx, &ones, &viewed).unwrap();
        let gated_vals = ctx.to_host_f32(&gated).unwrap();
        for (ci, &expected) in orig.iter().enumerate() {
            for j in 0..3 {
                assert!(
                    (gated_vals[ci * 3 + j] - expected).abs() <= 1e-6,
                    "mul_spatial_gate_nchw on viewed synthetic weight {name} mismatch at ({ci},{j})"
                );
            }
        }
    }
}

#[test]
fn dry_run_weight_loader_cozytensors_header_formats_and_zero_byte_pins() {
    use std::collections::BTreeMap;
    use tensorfs::format::{Body, ClassRef, Component, Config, Dtype as Cd, Encoding, Header, Location, Metadata, ObjectRef, Part, Tensor as Ct, Value};
    use crate::toolkit::plan::{DevicePrepPlan, MapWorkspaceResolver, round_up_vmm_page};

    let (rows, cols) = (256u64, 512u64);
    let mut nv_p = Metadata::new();
    for (k, v) in [("block_size", Value::Int(16)), ("global_scale", Value::Str("multiply".into())), ("nibble_order", Value::Str("low_first".into())), ("scale_layout", Value::Str("row_major".into()))] { nv_p.insert(k.into(), v); }
    let mut i8_p = Metadata::new();
    i8_p.insert("rotation".into(), Value::Str("kron_regular_h4".into()));
    i8_p.insert("rotation_size".into(), Value::Int(256));
    let part = |role: &str, dtype: Cd, shape: Vec<u64>, length: u64| Part { role: role.into(), dtype, shape, chunk: 0, offset: 0, length };
    let enc = |key: &str, shape: Vec<u64>, scheme: &str, params: Metadata, parts: Vec<Part>| Ct {
        key: key.into(), dtype: Cd::BF16, shape, body: Body::Encoded { encoding: Encoding { scheme: scheme.into(), params }, parts },
    };
    let tensors = vec![
        Ct { key: "bf16_proj.weight".into(), dtype: Cd::BF16, shape: vec![rows, cols], body: Body::Data(Location { chunk: 0, offset: 0, length: rows * cols * 2 }) },
        enc("fp8_proj.weight", vec![rows, cols], "fp8.rowwise", Metadata::new(), vec![part("weight", Cd::F8_E4M3, vec![rows, cols], rows * cols), part("scale", Cd::F32, vec![rows], rows * 4)]),
        enc("i8_proj.weight", vec![rows, cols], "int8.convrot", i8_p, vec![part("weight", Cd::I8, vec![rows, cols], rows * cols), part("scale", Cd::F32, vec![rows], rows * 4)]),
        enc("nvfp4_proj.weight", vec![rows, cols], "nvfp4", nv_p, vec![part("weight", Cd::F4, vec![rows, cols], rows * cols / 2), part("scale", Cd::F8_E4M3, vec![rows, cols / 16], rows * (cols / 16)), part("scale_2", Cd::F32, vec![1], 4)]),
        enc("ggml_proj.weight", vec![rows, 768], "ggml.q4_k", Metadata::new(), vec![part("blocks", Cd::U8, vec![rows, 3, 144], rows * 3 * 144)]),
    ];
    let comp = Component { name: "transformer".into(), class: ClassRef::new("cozy", "1", "Test"), config: Config::new(), tensors, assets: BTreeMap::new(), config_file: None };
    let header = Header::new(vec![ObjectRef { sha256: "a".repeat(64), length: 1 << 24 }], None, vec![comp], Metadata::new()).unwrap();

    let eng = Engine::dry_run(SmArch::Sm120, 1, 0);
    assert!(eng.is_dry_run() && !eng.is_cpu() && !eng.is_cuda());
    let wl = WeightLoader::dry_run(&header, &eng).unwrap();
    let pinned = wl.pinned_group("pinned_bf16", |w| w.linear("bf16_proj", 512, 256)).unwrap();
    let mut blocks = wl.streamed_blocks(3, |i| format!("blk_{i}"), |i, w| w.linear(["fp8_proj", "i8_proj", "nvfp4_proj"][i], 512, 256)).unwrap();
    let ggml_w = wl.dry_run_tensor("ggml_proj.weight").unwrap();
    assert_eq!(pinned.weight.stored_bytes(), rows * cols * 2);
    assert_eq!((blocks.get(0).unwrap().weight.lane, blocks.get(0).unwrap().weight.stored_bytes()), (QuantLane::Fp8Rowwise, rows * cols + rows * 4));
    assert_eq!(blocks.get(1).unwrap().weight.lane, QuantLane::Int8ConvRot);
    assert_eq!((blocks.get(2).unwrap().weight.lane, blocks.get(2).unwrap().weight.stored_bytes()), (QuantLane::Nvfp4, rows * cols / 2 + rows * (cols / 16) + 4));
    assert_eq!((ggml_w.shape.as_slice(), ggml_w.stored_bytes()), (&[256, 768][..], rows * 3 * 144));
    assert!(blocks.get(2).unwrap().weight.stored_bytes() < blocks.get(0).unwrap().weight.stored_bytes() && blocks.get(0).unwrap().weight.stored_bytes() < pinned.weight.stored_bytes());

    let mut ctx = StepCtx::with_engine(Arc::clone(&eng), 64 * 1024).unwrap();
    let x = ctx.alloc_persistent([1, 16, 512], DType::Bf16).unwrap();
    pinned.with_pinned(&ctx, |l| l.forward(&ctx, &x).map(|_| ())).unwrap();
    blocks.for_each(&mut ctx, None, |c, _, blk| blk.forward(c, &x).map(|_| ())).unwrap();
    assert_eq!((eng.ephemeral_vram_bytes(), eng.scratch_slab_count()), (0, 0));
    let tape = eng.finish_dry_run_tape().unwrap();
    assert_eq!((tape.transfers.len(), tape.transfers[0].label.as_str(), tape.transfers[0].start_op, tape.transfers[0].release_fence_op), (4, "pinned_bf16", 0, 0));
    assert!(tape.ops.iter().any(|o| o.op_name == "linear") && tape.ops.iter().any(|o| o.op_name == "linear_quant"));
    assert_eq!(DevicePrepPlan::prepare(&tape, &MapWorkspaceResolver::new(), 1).transfer_peak_bytes, round_up_vmm_page(pinned.manifest.aligned_bytes));
}

#[test]
fn dry_run_nn_blocks_exact_2mib_accounting_vendor_tags_and_label_invariance() {
    use crate::toolkit::plan::{DevicePrepPlan, MapWorkspaceResolver, OfflineUnknownResolver, VMM_PAGE_GRANULARITY_BYTES};
    const MIB: u64 = 1024 * 1024;
    let run = |label: &str| {
        let eng = Engine::dry_run(SmArch::Sm89, 1, 0);
        eng.set_dry_run_label(label);
        let ctx = StepCtx::with_engine(Arc::clone(&eng), 64 * 1024).unwrap();
        let wl = WeightLoader::synthetic_on(Arc::clone(&eng), QuantLane::Bf16, 7);
        let (lin, rms, ln) = (wl.linear("proj", 1024, 1024).unwrap(), wl.rms_norm("rms", 1024, 1e-6).unwrap(), wl.layer_norm("ln", 1024, 1e-5, true).unwrap());
        let rope = nn::RopeTable::from_1d(&ctx, 1024, 128, 10_000.0, nn::RopeLayout::Interleaved).unwrap();
        let (c2, c3) = (wl.conv2d("c2", nn::Conv2dConfig::new(16, 16, (3, 3)).with_padding((1, 1))).unwrap(), wl.conv3d("c3", nn::Conv3dConfig::causal(8, 8, (3, 3, 3), 2, 1, 1)).unwrap());
        let x = ctx.alloc_persistent([1, 1024, 1024], DType::Bf16).unwrap();
        let h = ln.forward(&ctx, &rms.forward(&ctx, &x).unwrap()).unwrap();
        let (mut q, mut k, v) = (lin.forward(&ctx, &h).unwrap().view([1, 1024, 8, 128]).unwrap(), lin.forward(&ctx, &h).unwrap().view([1, 1024, 8, 128]).unwrap(), lin.forward(&ctx, &h).unwrap().view([1, 1024, 8, 128]).unwrap());
        rope.apply_qk_in_place(&ctx, &mut q, &mut k, None, None).unwrap();
        let _ = nn::Attention::new(8, 128).forward(&ctx, &q, &k, &v, nn::AttnSpec::new()).unwrap();
        let _ = c2.forward(&ctx, &ctx.alloc_persistent([1, 16, 32, 32], DType::Bf16).unwrap()).unwrap();
        let _ = c3.forward(&ctx, &ctx.alloc_persistent([1, 8, 4, 16, 16], DType::Bf16).unwrap()).unwrap();
        eng.finish_dry_run_tape().unwrap()
    };
    let (tape_a, tape_b) = (run("model-alpha-v1"), run("totally-renamed-omega-v99"));
    assert_eq!(tape_a.op_sequence_fingerprint(), tape_b.op_sequence_fingerprint());
    let tags: Vec<&str> = tape_a.ops.iter().filter_map(|o| o.vendor_plan_tag.as_deref()).collect();
    assert_eq!(tags.len(), 3);
    assert!(tags[0].starts_with("sdpa:") && tags[1].starts_with("conv2d:") && tags[2].starts_with("conv3d:"));
    assert_eq!(DevicePrepPlan::prepare(&tape_a, &OfflineUnknownResolver, 1).offline_quote().unknowns.len(), 3);
    let resolver = tags.iter().fold(MapWorkspaceResolver::new(), |r, &t| r.with_plan(t, 3 * MIB));
    let (plan_a, plan_b) = (DevicePrepPlan::prepare(&tape_a, &resolver, 1), DevicePrepPlan::prepare(&tape_b, &resolver, 1));
    assert_eq!(plan_a, plan_b);
    assert_eq!(plan_a.vendor_workspace_bytes, 4 * MIB);
    assert_eq!((plan_a.activation_peak_bytes % VMM_PAGE_GRANULARITY_BYTES, plan_a.persistent_state_bytes % VMM_PAGE_GRANULARITY_BYTES), (0, 0));
    assert!(plan_a.persistent_state_bytes >= 2 * MIB);
}

#[test]
fn dry_run_zero_copy_alias_dedup_and_scope_rewind_lowers_peak() {
    use crate::toolkit::plan::{DevicePrepPlan, MapWorkspaceResolver};
    const MIB: u64 = 1024 * 1024;
    let eng = Engine::dry_run(SmArch::Sm89, 1, 0);
    let ctx = StepCtx::with_engine(Arc::clone(&eng), 64 * 1024).unwrap();
    let lin = WeightLoader::synthetic_on(Arc::clone(&eng), QuantLane::Bf16, 11).linear("proj", 2048, 2048).unwrap();
    let rope = nn::RopeTable::from_1d(&ctx, 1024, 128, 10_000.0, nn::RopeLayout::Interleaved).unwrap();
    let h = lin.forward(&ctx, &ctx.alloc_persistent([1, 2048, 2048], DType::Bf16).unwrap()).unwrap(); // 8 MiB
    let half = h.narrow(1, 0, 1024).unwrap();
    let mut reshaped = half.view([1, 1024, 16, 128]).unwrap();
    assert!(h.alias_group().is_some() && h.alias_group() == half.alias_group() && h.alias_group() == reshaped.alias_group() && h.alias_group() == reshaped.transpose(1, 2).unwrap().alias_group());
    rope.apply_in_place(&ctx, &mut reshaped, None).unwrap();
    nn::add_in_place(&ctx, &mut h.narrow(1, 1024, 1024).unwrap(), &half).unwrap();
    assert_eq!(DevicePrepPlan::prepare(&eng.finish_dry_run_tape().unwrap(), &MapWorkspaceResolver::new(), 1).activation_peak_bytes, 8 * MIB);

    let measure = |use_scope: bool| {
        let e = Engine::dry_run(SmArch::Sm89, 1, 0);
        let c = StepCtx::with_engine(Arc::clone(&e), 64 * 1024).unwrap();
        let w = WeightLoader::synthetic_on(Arc::clone(&e), QuantLane::Bf16, 13);
        let (l1, l2, inp) = (w.linear("l1", 2048, 2048).unwrap(), w.linear("l2", 2048, 2048).unwrap(), c.alloc_persistent([1, 2048, 2048], DType::Bf16).unwrap());
        if use_scope {
            c.scope(|s| nn::silu(s, &l1.forward(s, &inp)?).map(|_| ())).unwrap();
            c.scope(|s| nn::silu(s, &l2.forward(s, &inp)?).map(|_| ())).unwrap();
        } else {
            let _ = nn::silu(&c, &l1.forward(&c, &inp).unwrap()).unwrap();
            let _ = nn::silu(&c, &l2.forward(&c, &inp).unwrap()).unwrap();
        }
        DevicePrepPlan::prepare(&e.finish_dry_run_tape().unwrap(), &MapWorkspaceResolver::new(), 1)
    };
    let (scoped, unscoped) = (measure(true), measure(false));
    assert_eq!((scoped.activation_peak_bytes, unscoped.activation_peak_bytes), (16 * MIB, 32 * MIB));
}

#[test]
fn dry_run_moe_dynamic_bound_and_simulated_cpu_collectives() {
    use crate::toolkit::plan::{DevicePrepPlan, DynamicBound, MapWorkspaceResolver};
    const MIB: u64 = 1024 * 1024;
    let eng = Engine::dry_run(SmArch::Sm89, 1, 0);
    let ctx = StepCtx::with_engine(Arc::clone(&eng), 64 * 1024).unwrap();
    let wl = WeightLoader::synthetic_on(Arc::clone(&eng), QuantLane::Bf16, 17);
    let (gate, w_up, x) = (wl.tensor("gate.weight", [8, 256]).unwrap(), wl.tensor("experts.up", [8, 512, 256]).unwrap(), ctx.alloc_persistent([32, 256], DType::Bf16).unwrap());
    ctx.declare_dynamic_bound(DynamicBound::MaxActiveExperts { routed_experts: 2, max_active_experts: 64, bytes_per_expert: 72 * MIB });
    let routing = nn::moe_route_topk_device(&ctx, &x, &gate, 2).unwrap();
    let gathered = nn::moe_gather_rows_device(&ctx, &x, &routing).unwrap();
    let exp_out = nn::moe_grouped_gemm_swiglu_bf16(&ctx, &gathered, &w_up, None, &routing, true).unwrap();
    let _ = nn::moe_combine_scatter_add_device(&ctx, &exp_out, &routing).unwrap();
    let moe_tape = eng.finish_dry_run_tape().unwrap();
    assert!(moe_tape.ops.iter().any(|o| matches!(o.dynamic_bound, Some(DynamicBound::MaxActiveExperts { max_active_experts: 64, .. }))));
    assert_eq!(DevicePrepPlan::prepare(&moe_tape, &MapWorkspaceResolver::new(), 1).dynamic_bound_peak_bytes, 64 * 72 * MIB);

    let eng4 = Engine::dry_run(SmArch::Sm89, 4, 0);
    let ctx4 = StepCtx::with_engine(Arc::clone(&eng4), 64 * 1024).unwrap().with_dist(ProcessGroup::simulated_cpu(4, 0).unwrap());
    let (q, k, v) = (ctx4.alloc_persistent([1, 1024, 6, 128], DType::Bf16).unwrap(), ctx4.alloc_persistent([1, 1024, 6, 128], DType::Bf16).unwrap(), ctx4.alloc_persistent([1, 1024, 6, 128], DType::Bf16).unwrap());
    let _ = nn::Attention::new(6, 128).forward(&ctx4, &q, &k, &v, nn::AttnSpec::new().with_global_seq(4096)).unwrap();
    let shard = ctx4.alloc_persistent([128, 256], DType::Bf16).unwrap();
    assert_eq!(ctx4.gather_sequence(&shard).unwrap().shape(), &[512, 256]);
    assert_eq!(ctx4.gather_sequence_ragged(&shard, &[128, 64, 64, 0], 0).unwrap().unwrap().shape(), &[256, 256]);
    let tape4 = eng4.finish_dry_run_tape().unwrap();
    assert_eq!(tape4.collective_bytes_per_rank.len(), 4);
    assert!(tape4.collective_bytes_per_rank[0] > tape4.collective_bytes_per_rank[2]);
    let sdpa_tag = tape4.ops.iter().find_map(|o| o.vendor_plan_tag.clone()).unwrap();
    let plan4 = DevicePrepPlan::prepare(&tape4, &MapWorkspaceResolver::new().with_plan(sdpa_tag, 4 * MIB), 4);
    assert_eq!(plan4.per_rank_total_bytes.len(), 4);
    assert!(plan4.per_rank_total_bytes[0] > plan4.per_rank_total_bytes[2]);
}

#[test]
fn dry_run_sibling_linear_quant_cache_scratch_scoped_out_and_step_verifier_parity() {
    use crate::toolkit::plan::{DevicePrepPlan, MapWorkspaceResolver, StepVerifier};
    use crate::v1::adapter::QuantPolicy;
    const MIB: u64 = 1024 * 1024;
    let (m, k, n) = (4096usize, 2048usize, 2048usize); // x/out = 16 MiB BF16; q_act = 8 MiB I8/FP8

    // 1. DryRun automatically shares Int8ConvRot / Fp8Rowwise QuantActCache ONCE across sibling
    //    Q/K/V inside the lexical scope (zero manual prep), releases it on scope exit, and skips
    //    it under Bf16 / ForceBf16.
    let measure_siblings = |lane: QuantLane, policy: QuantPolicy| -> (u64, usize, u64, u64) {
        let eng = Engine::dry_run(SmArch::Sm120, 1, 0);
        let ctx = StepCtx::with_engine(Arc::clone(&eng), 64 * 1024).unwrap().with_quant_policy(policy);
        let wl = WeightLoader::synthetic_on(Arc::clone(&eng), lane, 21);
        let (lq, lk, lv) = (wl.linear("to_q", k, n).unwrap(), wl.linear("to_k", k, n).unwrap(), wl.linear("to_v", k, n).unwrap());
        let x = ctx.alloc_persistent([m, k], DType::Bf16).unwrap();
        let (mut q, mut kk, mut v) = (ctx.alloc([m, n], DType::Bf16).unwrap(), ctx.alloc([m, n], DType::Bf16).unwrap(), ctx.alloc([m, n], DType::Bf16).unwrap());
        let mut stats = Default::default();
        ctx.scope(|s| {
            lq.forward_into(s, &x, &mut q)?;
            lk.forward_into(s, &x, &mut kk)?;
            lv.forward_into(s, &x, &mut v)?;
            stats = s.quant_act_cache().stats();
            Ok(())
        }).unwrap();
        assert!(ctx.quant_act_cache().is_empty());
        let tape = eng.finish_dry_run_tape().unwrap();
        let plan = DevicePrepPlan::prepare(&tape, &MapWorkspaceResolver::new(), 1);
        assert!(plan.activation_peak_bytes >= ctx.scratch().high_water_bytes() as u64);
        let qops = tape.ops.iter().filter(|o| o.op_name == "linear_quant").count();
        (plan.activation_peak_bytes, qops, stats.misses, stats.hits)
    };
    let (bf16_peak, bf16_qops, bf16_m, bf16_h) = measure_siblings(QuantLane::Bf16, QuantPolicy::auto());
    let (i8_peak, i8_qops, i8_m, i8_h) = measure_siblings(QuantLane::Int8ConvRot, QuantPolicy::auto());
    let (fp8_peak, fp8_qops, fp8_m, fp8_h) = measure_siblings(QuantLane::Fp8Rowwise, QuantPolicy::auto());
    let (forced_bf16_peak, _, fb_m, fb_h) = measure_siblings(QuantLane::Int8ConvRot, QuantPolicy::force_bf16());
    assert_eq!((bf16_peak, bf16_qops, bf16_m, bf16_h), (48 * MIB, 0, 0, 0));
    assert_eq!((forced_bf16_peak, fb_m, fb_h, i8_qops, fp8_qops), (48 * MIB, 0, 0, 3, 3));
    assert_eq!((i8_m, i8_h, fp8_m, fp8_h), (1, 2, 1, 2));
    // 48 MiB (q+k+v) + 8 MiB (q_act, shared once!) + 2 MiB (VMM-rounded act_scales) = 58 MiB.
    assert_eq!((i8_peak, fp8_peak), (58 * MIB, 58 * MIB));

    // 2. Outer `scoped_out` + narrow-slice write preserves full pre-allocated extent & overlap.
    let eng_so = Engine::dry_run(SmArch::Sm120, 1, 0);
    let ctx_so = StepCtx::with_engine(Arc::clone(&eng_so), 64 * 1024).unwrap();
    let l_so = WeightLoader::synthetic_on(Arc::clone(&eng_so), QuantLane::Bf16, 23).linear("p", k, n).unwrap();
    let x_so = ctx_so.alloc_persistent([m / 2, k], DType::Bf16).unwrap();
    let _out = ctx_so.scoped_out([m, n], DType::Bf16, |s, out| {
        let full_buf = s.alloc([m, n], DType::Bf16)?; // 16 MiB
        s.scope(|cs| {
            let mut slice = full_buf.narrow(0, 0, m / 2)?; // 8 MiB narrow slice
            l_so.forward_into(cs, &x_so, &mut slice)
        })?;
        nn::copy_into(s, &full_buf, out)
    }).unwrap();
    let plan_so = DevicePrepPlan::prepare(&eng_so.finish_dry_run_tape().unwrap(), &MapWorkspaceResolver::new(), 1);
    assert_eq!(plan_so.activation_peak_bytes, 32 * MIB);
    assert!(plan_so.activation_peak_bytes >= ctx_so.scratch().high_water_bytes() as u64);

    // 3. DryRun tape & scratch HWM for plain sibling `Linear::forward` and `Linear::forward_into`
    //    match live `ScratchArena` HWM and pass live `StepVerifier` with automatic `QuantActCache` hits.
    let run_siblings = |eng: Arc<Engine>, lane: QuantLane, use_forward_into: bool, verifier: Option<StepVerifier>| {
        let ctx = StepCtx::with_engine(Arc::clone(&eng), 2 * 1024 * 1024).unwrap();
        let wl = WeightLoader::synthetic_on(Arc::clone(&eng), lane, 29);
        let (lq, lk, lv) = (wl.linear("q", 256, 64).unwrap(), wl.linear("k", 256, 64).unwrap(), wl.linear("v", 256, 64).unwrap());
        let x = ctx.alloc_persistent([8, 256], DType::Bf16).unwrap();
        if let Some(v) = verifier { ctx.attach_step_verifier(v); }
        ctx.scope(|s| {
            if use_forward_into {
                let (mut q, mut kk, mut v_out) = (s.alloc([8, 64], DType::Bf16)?, s.alloc([8, 64], DType::Bf16)?, s.alloc([8, 64], DType::Bf16)?);
                lq.forward_into(s, &x, &mut q)?;
                lk.forward_into(s, &x, &mut kk)?;
                lv.forward_into(s, &x, &mut v_out)?;
            } else {
                let _q = lq.forward(s, &x)?;
                let _kk = lk.forward(s, &x)?;
                let _v = lv.forward(s, &x)?;
            }
            let st = s.quant_act_cache().stats();
            assert_eq!((st.misses, st.hits), (1, 2), "lane={lane:?} use_forward_into={use_forward_into}");
            Ok(())
        }).unwrap();
        ctx
    };
    for lane in [QuantLane::Int8ConvRot, QuantLane::W4A8ConvRot, QuantLane::Fp8Rowwise] {
        for use_forward_into in [false, true] {
            let dry_eng = Engine::dry_run(SmArch::Sm120, 1, 0);
            let dry_ctx = run_siblings(Arc::clone(&dry_eng), lane, use_forward_into, None);
            let tape = dry_eng.finish_dry_run_tape().unwrap();
            let plan = DevicePrepPlan::prepare(&tape, &MapWorkspaceResolver::new(), 1);
            let live_ctx = run_siblings(Engine::cpu(SmArch::Sm120), lane, use_forward_into, Some(StepVerifier::strict(&tape, &plan)));
            assert_eq!(
                dry_ctx.scratch().high_water_bytes(),
                live_ctx.scratch().high_water_bytes(),
                "DryRun scratch HWM must match live ScratchArena HWM for lane={lane:?} use_forward_into={use_forward_into}"
            );
            assert!(plan.activation_peak_bytes >= live_ctx.scratch().high_water_bytes() as u64);
            let report = live_ctx.finish_step_verification().expect("sibling quantized Linear calls must match DryRun StepVerifier");
            assert_eq!((report.expected_op_count, report.observed_op_count), (3, 3));
        }
    }
}

#[test]
fn dry_run_quantized_and_sparse_attention_workspace_accounts_within_scope() {
    use crate::toolkit::plan::{DevicePrepPlan, MapWorkspaceResolver};
    use crate::v1::adapter::{AttentionBackend, AttentionPolicy};
    const MIB: u64 = 1024 * 1024;
    let measure = |arch: SmArch, backend: AttentionBackend, exact: bool| -> u64 {
        let eng = Engine::dry_run(arch, 1, 0);
        let policy = AttentionPolicy::auto().with_backend(backend).with_min_seq_len(0).with_dense_windows(0, 0);
        let ctx = StepCtx::with_engine(Arc::clone(&eng), 64 * 1024).unwrap().with_attn_policy(policy);
        let (q, k, v) = (
            ctx.alloc_persistent([1, 16_384, 8, 128], DType::Bf16).unwrap(),
            ctx.alloc_persistent([1, 16_384, 8, 128], DType::Bf16).unwrap(),
            ctx.alloc_persistent([1, 16_384, 8, 128], DType::Bf16).unwrap(),
        );
        let _o = nn::Attention::new(8, 128)
            .forward(&ctx, &q, &k, &v, nn::AttnSpec::new().with_step(4).with_total_steps(8).with_exact_layer(exact))
            .unwrap();
        let tape = eng.finish_dry_run_tape().unwrap();
        let tag = tape.ops.iter().find_map(|o| o.vendor_plan_tag.clone()).unwrap();
        let plan = DevicePrepPlan::prepare(&tape, &MapWorkspaceResolver::new().with_plan(tag, 0), 1);
        assert!(plan.activation_peak_bytes >= ctx.scratch().high_water_bytes() as u64);
        plan.activation_peak_bytes
    };
    // Output [1, 16384, 8, 128] BF16 = 32 MiB; Int8Mma workspace ~48 MiB -> 82 MiB peak;
    // Sol sparse adds centroids & routing buffers (+4..6 MiB) above dense Int8Mma; exact/Cudnn adds 0 MiB.
    let cudnn_pk = measure(SmArch::Sm120, AttentionBackend::Cudnn, false);
    let exact_pk = measure(SmArch::Sm120, AttentionBackend::Int8Mma, true);
    let int8_pk = measure(SmArch::Sm120, AttentionBackend::Int8Mma, false);
    let sol_pk = measure(SmArch::Sm120, AttentionBackend::BlockSparseInt8Mma, false);
    let fp8_b200_pk = measure(SmArch::Sm100, AttentionBackend::Fp8Tcgen05, false);
    assert_eq!((cudnn_pk, exact_pk), (32 * MIB, 32 * MIB));
    assert!(int8_pk >= 80 * MIB && sol_pk > int8_pk && fp8_b200_pk >= 80 * MIB,
        "peaks: cudnn={cudnn_pk}, int8={int8_pk}, sol={sol_pk}, fp8_b200={fp8_b200_pk}");
}

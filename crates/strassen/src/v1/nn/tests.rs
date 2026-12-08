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

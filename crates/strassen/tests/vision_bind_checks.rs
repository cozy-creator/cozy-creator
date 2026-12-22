//! Static CPU CUDA-bind check suite restoring `#5358` coverage for BiRefNet + DAT2 vision
//! operator graphs on `ExecTarget::Sm89` and `ExecTarget::Sm120` without touching `crates/models/*`.

#![forbid(unsafe_code)]

use strassen::author::{BiasMode, MemoryWeightResolver, Net};
use strassen::exec::{ExecTarget, HardwareBudget, bind_cuda_plan, compile_plan_ladder_prepared};
use strassen::{DType, Layout, exec::TensorDesc};

fn test_budget() -> HardwareBudget {
    HardwareBudget {
        usable_vram_bytes: 1 << 30,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 1.0,
    }
}

fn bind_on_sm89_and_sm120(graph: &strassen::OpGraph) {
    let budget = test_budget();
    for target in [ExecTarget::Sm89, ExecTarget::Sm120] {
        let ladder = compile_plan_ladder_prepared(graph, target, &budget, |_, _| Ok(4 << 20))
            .unwrap_or_else(|e| panic!("plan failed on {target}: {e}"));
        for plan in &ladder.plans {
            bind_cuda_plan(graph, plan)
                .unwrap_or_else(|e| panic!("bind_cuda_plan failed on {target}: {e}"));
        }
    }
}

/// Representative BiRefNet vision block: Swin window partition + shifted window attention +
/// unpartition, BatchNorm2d, depthwise + dense Conv2d, modulated DeformConv2d, adaptive avg pool,
/// spatial gate, and bilinear upsample interpolation.
#[test]
fn birefnet_vision_op_graph_binds_on_sm89_and_sm120() {
    for dtype in [DType::Bf16, DType::F32] {
        let (b, c, h, w) = (1usize, 16usize, 8usize, 8usize);
        let mut r = MemoryWeightResolver::new();
        let insert = |r: &mut MemoryWeightResolver, key: &str, shape: Vec<usize>| {
            if dtype == DType::Bf16 {
                r.insert_bf16("model", key, shape).unwrap();
            } else {
                r.insert_f32("model", key, shape).unwrap();
            }
        };
        // Window attention + MLP
        insert(&mut r, "swin.norm1.weight", vec![c]);
        insert(&mut r, "swin.norm1.bias", vec![c]);
        insert(&mut r, "swin.qkv.weight", vec![3 * c, c]);
        insert(&mut r, "swin.qkv.bias", vec![3 * c]);
        insert(&mut r, "swin.proj.weight", vec![c, c]);
        insert(&mut r, "swin.proj.bias", vec![c]);
        r.insert_f32("model", "swin.rpb", vec![(2 * 4 - 1) * (2 * 4 - 1), 2])
            .unwrap();
        // Decoder conv + BN (eval BatchNorm2d parameters are always F32) + DCNv2 + gate
        insert(&mut r, "dec.conv.weight", vec![c, c, 3, 3]);
        insert(&mut r, "dec.conv.bias", vec![c]);
        r.insert_f32("model", "dec.bn.weight", vec![c]).unwrap();
        r.insert_f32("model", "dec.bn.bias", vec![c]).unwrap();
        r.insert_f32("model", "dec.bn.running_mean", vec![c])
            .unwrap();
        r.insert_f32("model", "dec.bn.running_var", vec![c])
            .unwrap();
        insert(&mut r, "dec.dw.weight", vec![c, 1, 3, 3]);
        insert(&mut r, "dec.dw.bias", vec![c]);
        insert(&mut r, "dec.off.weight", vec![18, c, 3, 3]);
        insert(&mut r, "dec.off.bias", vec![18]);
        insert(&mut r, "dec.mask.weight", vec![9, c, 3, 3]);
        insert(&mut r, "dec.mask.bias", vec![9]);
        insert(&mut r, "dec.dcn.weight", vec![c, c, 3, 3]);
        insert(&mut r, "dec.dcn.bias", vec![c]);
        insert(&mut r, "dec.gate.weight", vec![1, c, 1, 1]);
        insert(&mut r, "dec.gate.bias", vec![1]);

        let x_desc = TensorDesc::new(vec![b, c, h, w], dtype, Layout::Nchw);
        let graph = Net::record(&[("x", x_desc)], &r, |net, xs| {
            let x = xs[0];
            let sw = net.sub("swin");
            let tokens = sw.reshape(sw.permute(x, &[0, 2, 3, 1])?, [b, h * w, c])?;
            let n1 = sw.layer_norm("norm1", tokens, 1e-5, true)?;
            let win = sw.window_partition_shift(n1, h, w, h, w, 4, 4, 2, 2)?;
            let qkv = sw.linear_bias("qkv", win, 3 * c)?;
            let rpb = sw.weight_tensor("rpb", &[(2 * 4 - 1) * (2 * 4 - 1), 2], DType::F32)?;
            let att = sw.window_attention(qkv, Some(rpb), 2, 4, 4, h, w, 2, 2, 0.25)?;
            let proj = sw.linear_bias("proj", att, c)?;
            let unwin = sw.window_unpartition_unshift(proj, b, h, w, h, w, 4, 4, 2, 2)?;
            let feat = sw.reshape(sw.permute(unwin, &[0, 2, 1])?, [b, c, h, w])?;

            let dec = net.sub("dec");
            let y = dec.conv2d("conv", feat, c, [3, 3], [1, 1], [1, 1])?;
            let y = dec.relu(dec.batch_norm_2d("bn", y, 1e-5, false)?)?;
            let y =
                dec.conv2d_grouped("dw", y, c, [3, 3], [1, 1], [1, 1], c, BiasMode::Required)?;
            let off = dec.conv2d("off", y, 18, [3, 3], [1, 1], [1, 1])?;
            let mask = dec.two_sigmoid(dec.conv2d("mask", y, 9, [3, 3], [1, 1], [1, 1])?)?;
            let dcn = dec.deform_conv2d(
                "dcn",
                y,
                off,
                Some(mask),
                c,
                [3, 3],
                [1, 1],
                [1, 1],
                [1, 1],
                1,
                BiasMode::Required,
            )?;
            let _pool = dec.adaptive_avg_pool2d_1x1(dcn)?;
            let sg = dec.sigmoid(dec.conv2d("gate", dcn, 1, [1, 1], [1, 1], [0, 0])?)?;
            let gated = dec.mul_spatial_gate(dcn, sg)?;
            let padded = dec.pad_2d(gated, 2, 2)?;
            dec.interpolate_2d_bilinear(padded, h * 2, w * 2, false)
        })
        .expect("BiRefNet vision graph records cleanly");

        bind_on_sm89_and_sm120(&graph);
    }
}

/// Representative DAT2 super-resolution graph: channel-attention L2NormalizeRows + BmmNT +
/// ScaleSoftmaxRows, dual-gate AimGateFuse (both swap directions), window attention, GeluErf,
/// and 2x PixelShuffle reconstruction.
#[test]
fn dat2_vision_op_graph_binds_on_sm89_and_sm120() {
    let (b, c, h, w) = (1usize, 16usize, 8usize, 8usize);
    let heads = 2usize;
    let hw = h * w;
    let mut r = MemoryWeightResolver::new();
    r.insert_f32("model", "norm.weight", vec![c]).unwrap();
    r.insert_f32("model", "norm.bias", vec![c]).unwrap();
    r.insert_f32("model", "qkv.weight", vec![3 * c, c]).unwrap();
    r.insert_f32("model", "qkv.bias", vec![3 * c]).unwrap();
    r.insert_f32("model", "temp", vec![heads, 1, 1]).unwrap();
    r.insert_f32("model", "conv.weight", vec![c, c, 3, 3])
        .unwrap();
    r.insert_f32("model", "conv.bias", vec![c]).unwrap();
    r.insert_f32("model", "cmap.weight", vec![c, c]).unwrap();
    r.insert_f32("model", "cmap.bias", vec![c]).unwrap();
    r.insert_f32("model", "smap.weight", vec![1, c, 1, 1])
        .unwrap();
    r.insert_f32("model", "smap.bias", vec![1]).unwrap();
    r.insert_f32("model", "up.weight", vec![c * 4, c, 3, 3])
        .unwrap();
    r.insert_f32("model", "up.bias", vec![c * 4]).unwrap();

    let x_desc = TensorDesc::new(vec![b, c, h, w], DType::F32, Layout::Nchw);
    let graph = Net::record(&[("x", x_desc)], &r, |net, xs| {
        let x = xs[0];
        let blc = net.reshape(net.permute(x, &[0, 2, 3, 1])?, [b, hw, c])?;
        let n = net.layer_norm("norm", blc, 1e-5, true)?;
        let qkv = net.linear_bias("qkv", n, 3 * c)?;
        let q = net.reshape(net.slice(qkv, 2, 0, c)?, [b, hw, heads, c / heads])?;
        let k = net.reshape(net.slice(qkv, 2, c, c)?, [b, hw, heads, c / heads])?;
        let v = net.reshape(net.slice(qkv, 2, 2 * c, c)?, [b, hw, heads, c / heads])?;
        // Channel-attention L2NormalizeRows + BmmNT + ScaleSoftmaxRows
        let q_bh = net.permute(q, &[0, 2, 3, 1])?; // [B, H, D, HW]
        let k_bh = net.permute(k, &[0, 2, 3, 1])?; // [B, H, D, HW]
        let v_bh = net.permute(v, &[0, 2, 1, 3])?; // [B, H, HW, D]
        let qn = net.l2_normalize_rows(q_bh, 1e-12)?;
        let kn = net.l2_normalize_rows(k_bh, 1e-12)?;
        let dots = net.bmm_nt(qn, kn)?; // [B, H, D, D]
        let probs = net.scale_softmax_rows(dots, Some("temp"))?;
        let vt = net.permute(v_bh, &[0, 1, 3, 2])?; // [B, H, D, HW]
        let att_bh = net.bmm_nt(probs, net.permute(vt, &[0, 1, 3, 2])?)?; // [B, H, D, HW]
        let att_blc = net.reshape(net.permute(att_bh, &[0, 3, 1, 2])?, [b, hw, c])?;

        let conv = net.gelu_erf(net.conv2d("conv", x, c, [3, 3], [1, 1], [1, 1])?)?;
        let pool = net.reshape(net.adaptive_avg_pool2d_1x1(conv)?, [b, c])?;
        let cmap = net.linear_bias("cmap", pool, c)?;
        let smap = net.reshape(
            net.conv2d("smap", conv, 1, [1, 1], [1, 1], [0, 0])?,
            [b, hw],
        )?;
        let f1 = net.aim_gate_fuse(att_blc, conv, cmap, smap, false)?;
        let f2 = net.aim_gate_fuse(f1, conv, cmap, smap, true)?;
        let feat = net.reshape(net.permute(f2, &[0, 2, 1])?, [b, c, h, w])?;
        let up = net.conv2d("up", feat, c * 4, [3, 3], [1, 1], [1, 1])?;
        net.pixel_shuffle_2d(up, 2)
    })
    .expect("DAT2 vision graph records cleanly");

    bind_on_sm89_and_sm120(&graph);
}

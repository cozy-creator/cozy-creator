//! Pure, stateless [`Net`] forward for shared CLIP text encoders (`cr-436` Phase 1):
//! OpenAI CLIP-L/14 (`QuickGELU`), OpenCLIP-G/14 (`GELU(erf)` + `text_projection`), and
//! Kandinsky CLIP-L (empty key prefix).
//!
//! Zero weight structs, zero `WeightLoader`, zero `StepCtx`. Every recorded op binds cleanly on
//! CUDA (`Sm120`) and participates in the unified `strassen::exec` arena & 4-regime planner.

#![forbid(unsafe_code)]

use strassen::author::{AuthorError, AuthorResult, Net, Value};
use strassen::exec::{AttentionMask, AttentionParams};

use crate::clip::{ClipActivation, ClipTextConfig};

/// Recorded outputs of [`clip_text_forward_with_penultimate`] (zero extra graph ops when only
/// `last_hidden_state` is returned as a graph output).
#[derive(Debug, Clone, Copy)]
pub struct ClipTextNetOutput<'g> {
    /// Hidden state entering the final transformer block (`layers[n - 1]`).
    pub penultimate_hidden_state: Value<'g>,
    /// Output after all transformer blocks and `final_layer_norm`.
    pub last_hidden_state: Value<'g>,
}

/// Stateless Pre-LN CLIP text transformer forward returning `last_hidden_state` (`[B, S, D]`).
///
/// Expects `hidden` (`[B, S, hidden_size]`) already embedded (`token_embedding + position_embedding`),
/// runs `num_hidden_layers` causal self-attention + MLP blocks under `{key_prefix}encoder.layers.{i}`,
/// and finishes with `{key_prefix}final_layer_norm`.
pub fn clip_text_forward<'g>(
    net: &Net<'g>,
    hidden: Value<'g>,
    cfg: &ClipTextConfig,
) -> AuthorResult<Value<'g>> {
    Ok(clip_text_forward_with_penultimate(net, hidden, cfg)?.last_hidden_state)
}

/// Stateless Pre-LN CLIP text transformer forward returning both `penultimate_hidden_state`
/// (input to the final encoder block, used by SDXL) and `last_hidden_state`.
pub fn clip_text_forward_with_penultimate<'g>(
    net: &Net<'g>,
    hidden: Value<'g>,
    cfg: &ClipTextConfig,
) -> AuthorResult<ClipTextNetOutput<'g>> {
    cfg.validate().map_err(AuthorError::Strassen)?;
    let shape = net.shape(hidden)?;
    let [b, seq, d]: [usize; 3] =
        shape
            .as_slice()
            .try_into()
            .map_err(|_| AuthorError::InvalidShape {
                op: "clip_text_forward".to_owned(),
                detail: format!("expected 3D [B, S, D] hidden tensor, got {shape:?}"),
            })?;
    if b == 0 || seq == 0 || seq > cfg.max_position_embeddings || d != cfg.hidden_size {
        return Err(AuthorError::InvalidShape {
            op: "clip_text_forward".to_owned(),
            detail: format!(
                "expected [B>=1, 1..={}, {}], got [{b}, {seq}, {d}]",
                cfg.max_position_embeddings, cfg.hidden_size
            ),
        });
    }

    let base = net.sub(cfg.key_prefix.trim_end_matches('.'));
    let enc = base.sub("encoder");
    let (heads, head_dim) = (cfg.num_attention_heads, cfg.head_dim());
    let params = AttentionParams {
        heads,
        kv_heads: heads,
        head_dim,
        mask: AttentionMask::Causal,
        scale: None,
    };

    let mut cur = hidden;
    let mut penultimate = hidden;
    for layer_idx in 0..cfg.num_hidden_layers {
        if layer_idx + 1 == cfg.num_hidden_layers {
            penultimate = cur;
        }
        cur = enc.block(layer_idx, "layers", |layer| {
            let n1 = layer.layer_norm("layer_norm1", cur, cfg.layer_norm_eps, true)?;
            let sa = layer.sub("self_attn");
            let q = sa.reshape(sa.linear_bias("q_proj", n1, d)?, [b, seq, heads, head_dim])?;
            let k = sa.reshape(sa.linear_bias("k_proj", n1, d)?, [b, seq, heads, head_dim])?;
            let v = sa.reshape(sa.linear_bias("v_proj", n1, d)?, [b, seq, heads, head_dim])?;
            let attn = sa.attention(q, k, v, params.clone())?;
            let attn_out = sa.linear_bias("out_proj", sa.reshape(attn, [b, seq, d])?, d)?;
            let after_attn = layer.add(cur, attn_out)?;

            let n2 = layer.layer_norm("layer_norm2", after_attn, cfg.layer_norm_eps, true)?;
            let mlp = layer.sub("mlp");
            let fc1 = mlp.linear_bias("fc1", n2, cfg.intermediate_size)?;
            let act = apply_clip_activation(&mlp, fc1, cfg.activation)?;
            layer.add(after_attn, mlp.linear_bias("fc2", act, d)?)
        })?;
    }

    let last_hidden_state = base.layer_norm("final_layer_norm", cur, cfg.layer_norm_eps, true)?;
    Ok(ClipTextNetOutput {
        penultimate_hidden_state: penultimate,
        last_hidden_state,
    })
}

/// Optional root-level `text_projection` (`[B, hidden_size] -> [B, projection_dim]`, bias-free)
/// used by `CLIPTextModelWithProjection` (OpenCLIP-G/14).
pub fn clip_text_project<'g>(
    net: &Net<'g>,
    pooled: Value<'g>,
    cfg: &ClipTextConfig,
) -> AuthorResult<Value<'g>> {
    if cfg.with_projection {
        net.linear("text_projection", pooled, cfg.projection_dim)
    } else {
        Ok(pooled)
    }
}

fn apply_clip_activation<'g>(
    net: &Net<'g>,
    x: Value<'g>,
    act: ClipActivation,
) -> AuthorResult<Value<'g>> {
    match act {
        ClipActivation::QuickGelu => net.quick_gelu(x),
        ClipActivation::GeluErf => net.gelu_erf(x),
        ClipActivation::GeluTanh => net.gelu(x),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clip::CLIP_LAYER_NORM_EPS;
    use strassen::DType;
    use strassen::author::MemoryWeightResolver;
    use strassen::exec::{
        ExecTarget, HardwareBudget, TensorDesc, bind_cuda_plan, compile_plan_ladder_prepared,
    };

    fn populate_tiny_clip(cfg: &ClipTextConfig) -> MemoryWeightResolver {
        let mut r = MemoryWeightResolver::new();
        let pfx = cfg.key_prefix.trim_end_matches('.');
        let mut add_wb = |tail: &str, w: Vec<usize>, b: usize| {
            let k = if pfx.is_empty() {
                tail.to_owned()
            } else {
                format!("{pfx}.{tail}")
            };
            r.insert_bf16("model", format!("{k}.weight"), w).unwrap();
            r.insert_bf16("model", format!("{k}.bias"), vec![b])
                .unwrap();
        };
        let (d, inter) = (cfg.hidden_size, cfg.intermediate_size);
        for i in 0..cfg.num_hidden_layers {
            let lp = format!("encoder.layers.{i}");
            for ln in ["layer_norm1", "layer_norm2"] {
                add_wb(&format!("{lp}.{ln}"), vec![d], d);
            }
            for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                add_wb(&format!("{lp}.self_attn.{proj}"), vec![d, d], d);
            }
            add_wb(&format!("{lp}.mlp.fc1"), vec![inter, d], inter);
            add_wb(&format!("{lp}.mlp.fc2"), vec![d, inter], d);
        }
        add_wb("final_layer_norm", vec![d], d);
        if cfg.with_projection {
            r.insert_bf16(
                "model",
                "text_projection.weight",
                vec![cfg.projection_dim, d],
            )
            .unwrap();
        }
        r
    }

    #[test]
    fn clip_text_forward_binds_cleanly_on_sm120() {
        let budget = HardwareBudget {
            usable_vram_bytes: 1 << 30,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        for (activation, with_projection, prefix) in [
            (ClipActivation::QuickGelu, false, "text_model."),
            (ClipActivation::GeluErf, true, ""),
            (ClipActivation::GeluTanh, false, "text_model."),
        ] {
            let cfg = ClipTextConfig {
                vocab_size: 32,
                max_position_embeddings: 8,
                hidden_size: 16,
                intermediate_size: 32,
                num_hidden_layers: 2,
                num_attention_heads: 2,
                layer_norm_eps: CLIP_LAYER_NORM_EPS,
                activation,
                with_projection,
                projection_dim: 12,
                key_prefix: prefix.to_owned(),
            };
            let resolver = populate_tiny_clip(&cfg);
            let hidden = TensorDesc::contiguous(vec![1, 4, 16], DType::Bf16);
            let graph = Net::record(&[("hidden", hidden)], &resolver, |net, xs| {
                let last = clip_text_forward(net, xs[0], &cfg)?;
                if with_projection {
                    let eos = net.reshape(net.slice(last, 1, 3, 1)?, [1, 16])?;
                    clip_text_project(net, eos, &cfg)
                } else {
                    Ok(last)
                }
            })
            .expect("ClipText forward records cleanly");
            let ladder = compile_plan_ladder_prepared(
                &graph,
                ExecTarget::Sm120,
                &budget,
                |_, _| Ok(1 << 20),
            )
            .expect("ClipText forward plans on sm_120");
            for plan in &ladder.plans {
                bind_cuda_plan(&graph, plan).expect("every ClipText op binds on sm_120");
            }
        }
    }

    #[test]
    fn clip_quick_gelu_matches_clip_rs_bf16_bit_exact() {
        use std::collections::BTreeMap;
        use strassen::author::{decode_f32_slice, encode_f32_slice};
        use strassen::exec::{LiveExecBackend, compile_plan_ladder, execute_plan};
        use strassen::{Engine, SmArch};

        let r = MemoryWeightResolver::new();
        let g = Net::record(
            &[("x", TensorDesc::contiguous(vec![1], DType::Bf16))],
            &r,
            |net, xs| apply_clip_activation(net, xs[0], ClipActivation::QuickGelu),
        )
        .unwrap();
        let budget = HardwareBudget {
            usable_vram_bytes: 1 << 30,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        let plan = compile_plan_ladder(&g, ExecTarget::CpuRef, &budget)
            .unwrap()
            .primary()
            .unwrap()
            .clone();
        let mut backend = LiveExecBackend::new(Engine::cpu(SmArch::Sm120));
        let in_bytes = encode_f32_slice(&[0.8125], DType::Bf16).unwrap();
        let out = execute_plan(&g, &plan, &mut backend, &BTreeMap::from([(g.inputs[0], in_bytes)]))
            .unwrap();
        let got = decode_f32_slice(&out.outputs[&g.outputs[0]], DType::Bf16).unwrap();
        assert_eq!(got, vec![0.6484375]);
    }
}

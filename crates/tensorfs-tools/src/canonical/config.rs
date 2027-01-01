//! Each architecture's typed config, from its tensors' shapes and what the source states.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{json, Value as Json};

use super::keys::{normalize_key_for_arch, strip_wrapper_prefixes};
use super::*;
use crate::store::Result;

pub(crate) fn synthesize_config_for_arch(
    arch: &str,
    comp: &Component,
    effective_cfg: &Config,
) -> Result<Config> {
    match detect::without_experts(arch) {
        COZY_ARCH_FLUX3_KLEIN_DIT => Ok(synth_flux3_klein_config(comp)),
        COZY_ARCH_QWEN_IMAGE_2_DIT => Ok(synth_qwen_image_2_config(comp, effective_cfg)),
        COZY_ARCH_MINIMAX_H3_DIT => Ok(synth_minimax_h3_dit_config(comp, false)),
        COZY_ARCH_MINIMAX_H3_IMAGE_DIT => Ok(synth_minimax_h3_dit_config(comp, true)),
        COZY_ARCH_P_H3_IMAGE_DIT => Ok(synth_minimax_h3_dit_config(comp, false)),
        COZY_ARCH_P_H3_TEXT_CONNECTOR => Ok(synth_p_h3_text_connector_config(comp)),
        COZY_ARCH_MINIMAX_H3_VIDEO_VAE => Ok(synth_h3_video_vae_config(comp)),
        COZY_ARCH_MINIMAX_H3_VAE_ENCODER => Ok(synth_h3_vae_encoder_config(comp)),
        COZY_ARCH_MINIMAX_H3_AUDIO_VAE => Ok(synth_h3_audio_vae_config(comp)),
        COZY_ARCH_MINIMAX_H3_LATENT_UPSCALER => Ok(synth_h3_latent_upscaler_config(comp)),
        COZY_ARCH_MAGI_2_PREVIEW_DIT => synth_magi_2_config(comp, false),
        COZY_ARCH_MAGI_2_DIT => synth_magi_2_config(comp, true),
        COZY_ARCH_BIREFNET => Ok(synth_birefnet_config(comp)),
        COZY_ARCH_RELAYVSR_WAN => synth_relayvsr_wan_config(comp, effective_cfg),
        COZY_ARCH_RELAYVSR_FLASH => synth_relayvsr_flash_config(comp, effective_cfg),
        COZY_ARCH_SEEDVR2_DIT => synth_seedvr2_dit_config(comp, effective_cfg),
        COZY_ARCH_SEEDVR2_VAE => synth_seedvr2_vae_config(comp, effective_cfg),
        COZY_ARCH_QWEN3_LM
        | COZY_ARCH_QWEN3_VL_LM
        | COZY_ARCH_QWEN3_5_LM
        | COZY_ARCH_QWEN4_LM => synth_qwen_lm_config(arch, comp, effective_cfg),
        COZY_ARCH_QWEN3_VL_VISION => Ok(synth_qwen3_vl_vision_config(comp, effective_cfg)),
        COZY_ARCH_LORA => Ok(synth_lora_config(comp)),
        COZY_ARCH_AUTOENCODER_KL => Ok(synth_autoencoder_kl_config(comp)),
        // Asset-only built-ins AND open third-party custom namespaces pass through their config map.
        _ => Ok(effective_cfg.clone()),
    }
}

fn shape_map(comp: &Component) -> BTreeMap<String, Vec<u64>> {
    comp.tensors
        .iter()
        .map(|t| (strip_wrapper_prefixes(&t.key), t.shape.clone()))
        .collect()
}

fn json_u64(v: &Json) -> Option<u64> {
    v.as_u64()
        .or_else(|| v.as_i64().and_then(|i| u64::try_from(i).ok()))
}

fn cfg_u64(cfg: &Config, keys: &[&str]) -> Option<u64> {
    for &k in keys {
        if let Some(v) = cfg.get(k).and_then(json_u64) {
            return Some(v);
        }
    }
    None
}

fn cfg_u64_or_first(cfg: &Config, keys: &[&str]) -> Option<u64> {
    for &k in keys {
        if let Some(v) = cfg.get(k) {
            if let Some(u) = json_u64(v) {
                return Some(u);
            }
            if let Some(u) = v.as_array().and_then(|arr| arr.iter().find_map(json_u64)) {
                return Some(u);
            }
        }
    }
    None
}

fn cfg_u64_vec(cfg: &Config, keys: &[&str]) -> Option<Vec<u64>> {
    for &k in keys {
        if let Some(arr) = cfg.get(k).and_then(Json::as_array) {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                out.push(json_u64(item)?);
            }
            return Some(out);
        }
    }
    None
}

fn cfg_f64(cfg: &Config, keys: &[&str]) -> Option<f64> {
    for &k in keys {
        if let Some(v) = cfg.get(k).and_then(Json::as_f64) {
            if v.is_finite() {
                return Some(v);
            }
        }
    }
    None
}

fn count_indexed(shapes: &BTreeMap<String, Vec<u64>>, prefix: &str) -> Option<u64> {
    let mut max_idx: Option<u64> = None;
    for k in shapes.keys() {
        if let Some(rest) = k.strip_prefix(prefix) {
            if let Some((idx_s, _)) = rest.split_once('.') {
                if let Ok(idx) = idx_s.parse::<u64>() {
                    max_idx = Some(max_idx.map_or(idx, |m| m.max(idx)));
                }
            }
        }
    }
    max_idx.map(|m| m + 1)
}

pub(super) fn synth_flux3_klein_config(comp: &Component) -> Config {
    let shapes = shape_map(comp);
    let mut dim = 3072u64;
    let mut in_channels = 128u64;
    let mut cond_in_channels = 128u64;
    let mut out_channels = 128u64;
    let mut joint_attention_dim = 20_480u64;
    let mut timestep_channels = 256u64;
    let mut head_dim = 128u64;

    if let Some(s) = shapes.get("x_embedders.image.weight") {
        if s.len() == 2 {
            dim = s[0];
            in_channels = s[1];
        }
    }
    if let Some(s) = shapes.get("x_embedders.image_cond.weight") {
        if s.len() == 2 {
            cond_in_channels = s[1];
        }
    }
    if let Some(s) = shapes.get("proj_out.weight") {
        if s.len() == 2 {
            out_channels = s[0];
        }
    }
    if let Some(s) = shapes.get("context_embedder.weight") {
        if s.len() == 2 {
            joint_attention_dim = s[1];
        }
    }
    if let Some(s) = shapes.get("timestep_embedder.linear_1.weight") {
        if s.len() == 2 {
            timestep_channels = s[1];
        }
    }
    if let Some(s) = shapes
        .get("mode_blocks.image.0.attn.norm_q.weight")
        .or_else(|| shapes.get("single_transformer_blocks.0.attn.norm_q.weight"))
    {
        if s.len() == 1 && s[0] > 0 {
            head_dim = s[0];
        }
    }

    dim = cfg_u64(&comp.config, &["dim"]).unwrap_or(dim);
    head_dim = cfg_u64(&comp.config, &["head_dim", "attention_head_dim"]).unwrap_or(head_dim);
    let num_heads = cfg_u64(&comp.config, &["num_heads", "num_attention_heads"])
        .unwrap_or_else(|| if head_dim > 0 { dim / head_dim } else { 24 });
    let mlp_ratio = cfg_f64(&comp.config, &["mlp_ratio"]).unwrap_or_else(|| {
        shapes
            .get("mode_blocks.image.0.ff.linear_out.weight")
            .or_else(|| shapes.get("single_transformer_blocks.0.ff.linear_out.weight"))
            .filter(|s| s.len() == 2 && dim > 0)
            .map_or(3.0, |s| s[1] as f64 / dim as f64)
    });
    let num_mode_blocks = cfg_u64(&comp.config, &["num_mode_blocks", "num_layers"])
        .or_else(|| count_indexed(&shapes, "mode_blocks.image."))
        .or_else(|| count_indexed(&shapes, "txt_mode_blocks."))
        .unwrap_or(5);
    let num_single_blocks = cfg_u64(&comp.config, &["num_single_blocks", "num_single_layers"])
        .or_else(|| count_indexed(&shapes, "single_transformer_blocks."))
        .unwrap_or(28);
    let eps = cfg_f64(&comp.config, &["eps"]).unwrap_or(1e-6);
    let rope_theta = cfg_f64(&comp.config, &["rope_theta"]).unwrap_or(10_000.0);
    let axes_dims_rope = comp
        .config
        .get("axes_dims_rope")
        .cloned()
        .unwrap_or_else(|| {
            let per = (head_dim / 4) & !1;
            json!([per, per, per, head_dim.saturating_sub(per * 3)])
        });
    let flow_map = comp
        .config
        .get("flow_map")
        .and_then(Json::as_bool)
        .unwrap_or_else(|| {
            shapes
                .keys()
                .any(|k| k.starts_with("target_timestep_embedder."))
        });

    let mut out = Config::new();
    out.insert("dim".into(), json!(dim));
    out.insert("num_heads".into(), json!(num_heads));
    out.insert("head_dim".into(), json!(head_dim));
    out.insert("mlp_ratio".into(), json!(mlp_ratio));
    out.insert(
        "in_channels".into(),
        json!(cfg_u64(&comp.config, &["in_channels"]).unwrap_or(in_channels)),
    );
    out.insert(
        "cond_in_channels".into(),
        json!(cfg_u64(&comp.config, &["cond_in_channels"]).unwrap_or(cond_in_channels)),
    );
    out.insert(
        "out_channels".into(),
        json!(cfg_u64(&comp.config, &["out_channels"]).unwrap_or(out_channels)),
    );
    out.insert(
        "joint_attention_dim".into(),
        json!(cfg_u64(&comp.config, &["joint_attention_dim"]).unwrap_or(joint_attention_dim)),
    );
    out.insert(
        "timestep_channels".into(),
        json!(cfg_u64(&comp.config, &["timestep_channels", "timestep_embed_dim"]).unwrap_or(timestep_channels)),
    );
    out.insert("num_mode_blocks".into(), json!(num_mode_blocks));
    out.insert("num_single_blocks".into(), json!(num_single_blocks));
    out.insert("eps".into(), json!(eps));
    out.insert("rope_theta".into(), json!(rope_theta));
    out.insert("axes_dims_rope".into(), axes_dims_rope);
    out.insert("flow_map".into(), json!(flow_map));
    out
}

pub(super) fn synth_qwen_image_2_config(comp: &Component, effective_cfg: &Config) -> Config {
    let shapes = shape_map(comp);
    let img_shape = shapes.get("img_in.weight").filter(|s| s.len() == 2);
    let head_dim = cfg_u64(effective_cfg, &["attention_head_dim"])
        .or_else(|| {
            shapes
                .get("transformer_blocks.0.attn.norm_q.weight")
                .filter(|s| s.len() == 1)
                .map(|s| s[0])
        })
        .unwrap_or(128);
    let num_heads = cfg_u64(effective_cfg, &["num_attention_heads"])
        .or_else(|| img_shape.map(|s| if head_dim > 0 { s[0] / head_dim } else { 32 }))
        .unwrap_or(32);
    let num_layers = cfg_u64(effective_cfg, &["num_layers"])
        .or_else(|| count_indexed(&shapes, "transformer_blocks."))
        .unwrap_or(32);
    let hidden_dim = num_heads.saturating_mul(head_dim);
    // Qwen-Image 2.1 (32L / 4096h) operates on pre-packed 64-ch latents with `patch_size = 1`;
    // only legacy 60L / 3072h Qwen-Image 1.0 uses `patch_size = 2`.
    let default_patch_size = if num_layers == 60 && hidden_dim == 3072 {
        2
    } else {
        1
    };
    let patch_size = cfg_u64(effective_cfg, &["patch_size"]).unwrap_or(default_patch_size);
    let p2 = patch_size.saturating_mul(patch_size).max(1);
    let in_channels = cfg_u64(effective_cfg, &["in_channels"])
        .or_else(|| img_shape.map(|s| s[1] / p2))
        .unwrap_or(64 / p2);
    let out_channels = cfg_u64(effective_cfg, &["out_channels"])
        .or_else(|| {
            shapes
                .get("proj_out.weight")
                .filter(|s| s.len() == 2)
                .map(|s| s[0] / p2)
        })
        .unwrap_or(in_channels);
    let context_in_dim = cfg_u64(effective_cfg, &["context_in_dim"])
        .or_else(|| {
            shapes
                .get("txt_in.in_layer.weight")
                .filter(|s| s.len() == 2)
                .map(|s| s[1])
        })
        .unwrap_or(4096);
    let timestep_embed_dim = cfg_u64(effective_cfg, &["timestep_embed_dim"])
        .or_else(|| {
            shapes
                .get("time_text_embed.timestep_embedder.linear_1.weight")
                .filter(|s| s.len() == 2)
                .map(|s| s[1])
        })
        .unwrap_or(256);
    let mlp_ratio = cfg_u64(effective_cfg, &["mlp_ratio"])
        .or_else(|| {
            shapes
                .get("transformer_blocks.0.img_mlp.out.weight")
                .filter(|s| s.len() == 2 && s[0] > 0 && s[1] % s[0] == 0)
                .map(|s| s[1] / s[0])
        })
        .unwrap_or(3);
    let axes_dims_rope = effective_cfg
        .get("axes_dims_rope")
        .cloned()
        .unwrap_or_else(|| {
            if head_dim == 128 {
                json!([16, 56, 56])
            } else {
                let f = ((head_dim / 8) & !1).max(2);
                let rem = head_dim.saturating_sub(f);
                let h = (rem / 2) & !1;
                json!([f, h, rem.saturating_sub(h)])
            }
        });
    let eps = cfg_f64(effective_cfg, &["eps"]).unwrap_or(1e-6);
    let causal_condition = effective_cfg
        .get("causal_condition")
        .and_then(Json::as_bool)
        .unwrap_or(true);

    let mut out = Config::new();
    out.insert("patch_size".into(), json!(patch_size));
    out.insert("in_channels".into(), json!(in_channels));
    out.insert("out_channels".into(), json!(out_channels));
    out.insert("num_layers".into(), json!(num_layers));
    out.insert("num_attention_heads".into(), json!(num_heads));
    out.insert("attention_head_dim".into(), json!(head_dim));
    out.insert("context_in_dim".into(), json!(context_in_dim));
    out.insert("timestep_embed_dim".into(), json!(timestep_embed_dim));
    out.insert("mlp_ratio".into(), json!(mlp_ratio));
    out.insert("axes_dims_rope".into(), axes_dims_rope);
    out.insert("eps".into(), json!(eps));
    out.insert("causal_condition".into(), json!(causal_condition));
    out
}

pub(super) fn synth_minimax_h3_dit_config(comp: &Component, is_image_only: bool) -> Config {
    let shapes = shape_map(comp);
    let mut patch_size = [1u64, 2, 2];
    if let Some(arr) = comp.config.get("patch_size").and_then(Json::as_array) {
        if arr.len() == 3 {
            if let (Some(a), Some(b), Some(c)) = (arr[0].as_u64(), arr[1].as_u64(), arr[2].as_u64())
            {
                patch_size = [a, b, c];
            }
        }
    }
    let patch_prod = (patch_size[0] * patch_size[1] * patch_size[2]).max(1);
    let hidden_size = cfg_u64(&comp.config, &["hidden_size"])
        .or_else(|| shapes.get("proj_in.weight").filter(|s| s.len() == 2).map(|s| s[0]))
        .or_else(|| {
            shapes
                .get("transformer_blocks.0.attn.to_q.weight")
                .filter(|s| s.len() == 2)
                .map(|s| s[1])
        })
        .unwrap_or(5376);
    let head_dim = cfg_u64(&comp.config, &["attention_head_dim"])
        .or_else(|| {
            shapes
                .get("transformer_blocks.0.attn.norm_q.weight")
                .filter(|s| s.len() == 1)
                .map(|s| s[0])
        })
        .unwrap_or(128);
    let num_heads = cfg_u64(&comp.config, &["num_attention_heads"])
        .or_else(|| {
            shapes
                .get("transformer_blocks.0.attn.to_q.weight")
                .filter(|s| s.len() == 2 && head_dim > 0)
                .map(|s| s[0] / head_dim)
        })
        .unwrap_or(56);
    let num_layers = cfg_u64(&comp.config, &["num_layers"])
        .or_else(|| count_indexed(&shapes, "transformer_blocks."))
        .unwrap_or(50);
    let num_refiner_layers = cfg_u64(&comp.config, &["num_refiner_layers"])
        .or_else(|| count_indexed(&shapes, "token_refiner.refiner_blocks."))
        .unwrap_or(2);
    let ffn_dim = cfg_u64(&comp.config, &["ffn_dim"])
        .or_else(|| {
            shapes
                .get("transformer_blocks.0.ff.net.2.weight")
                .filter(|s| s.len() == 2)
                .map(|s| s[1])
        })
        .unwrap_or(14_336);
    let in_channels = cfg_u64(&comp.config, &["in_channels"])
        .or_else(|| {
            shapes
                .get("proj_in.weight")
                .filter(|s| s.len() == 2)
                .map(|s| s[1] / patch_prod)
        })
        .unwrap_or(24);
    let audio_in_channels = if is_image_only {
        0
    } else {
        cfg_u64(&comp.config, &["audio_in_channels"])
            .or_else(|| {
                shapes
                    .get("audio_proj_in.weight")
                    .filter(|s| s.len() == 2)
                    .map(|s| s[1])
            })
            .unwrap_or(32)
    };
    let text_dim = cfg_u64(&comp.config, &["text_dim"])
        .or_else(|| {
            shapes
                .get("context_embedder.weight")
                .filter(|s| s.len() == 2)
                .map(|s| s[1])
        })
        .unwrap_or(5120);
    let freq_dim = cfg_u64(&comp.config, &["freq_dim"])
        .or_else(|| {
            shapes
                .get("time_embedder.linear_1.weight")
                .filter(|s| s.len() == 2)
                .map(|s| s[1])
        })
        .unwrap_or(256);
    let time_embed_hidden_dim = cfg_u64(&comp.config, &["time_embed_hidden_dim"])
        .or_else(|| {
            shapes
                .get("time_embedder.linear_1.weight")
                .filter(|s| s.len() == 2)
                .map(|s| s[0])
        })
        .unwrap_or(5376);
    let time_embed_dim = cfg_u64(&comp.config, &["time_embed_dim"])
        .or_else(|| {
            shapes
                .get("time_embedder.linear_2.weight")
                .filter(|s| s.len() == 2)
                .map(|s| s[0])
        })
        .or_else(|| {
            shapes
                .get("transformer_blocks.0.adaln_proj.linear.weight")
                .filter(|s| s.len() == 2)
                .map(|s| s[1])
        })
        .unwrap_or(2688);
    let has_table = shapes.contains_key("transformer_blocks.0.adaln_proj.table")
        || shapes.contains_key("norm_out.table");
    let has_linear = shapes.contains_key("transformer_blocks.0.adaln_proj.linear.weight");
    let modulation = if has_table && !has_linear {
        "adaln-pruned"
    } else {
        "full"
    };

    // Preserve extra AdaLN layout metadata (`cozy_h3`, `table_keys`, `adaln_tables`,
    // `final_normalization`) if present in the source component config.
    let mut out = comp.config.clone();
    out.insert("patch_size".into(), json!(patch_size));
    out.insert("hidden_size".into(), json!(hidden_size));
    out.insert("num_attention_heads".into(), json!(num_heads));
    out.insert("attention_head_dim".into(), json!(head_dim));
    out.insert("num_layers".into(), json!(num_layers));
    out.insert("num_refiner_layers".into(), json!(num_refiner_layers));
    out.insert("ffn_dim".into(), json!(ffn_dim));
    out.insert("in_channels".into(), json!(in_channels));
    out.insert("audio_in_channels".into(), json!(audio_in_channels));
    out.insert("text_dim".into(), json!(text_dim));
    out.insert("freq_dim".into(), json!(freq_dim));
    out.insert("time_embed_hidden_dim".into(), json!(time_embed_hidden_dim));
    out.insert("time_embed_dim".into(), json!(time_embed_dim));
    out.insert(
        "rope_freq_dim".into(),
        json!(cfg_u64(&comp.config, &["rope_freq_dim"]).unwrap_or(16)),
    );
    out.insert(
        "rope_theta".into(),
        json!(cfg_f64(&comp.config, &["rope_theta"]).unwrap_or(10_000.0)),
    );
    out.insert(
        "norm_eps".into(),
        json!(cfg_f64(&comp.config, &["norm_eps"]).unwrap_or(1e-5)),
    );
    out.insert(
        "qk_norm_eps".into(),
        json!(cfg_f64(&comp.config, &["qk_norm_eps"]).unwrap_or(1e-5)),
    );
    out.insert(
        "final_norm_eps".into(),
        json!(cfg_f64(&comp.config, &["final_norm_eps"]).unwrap_or(1e-5)),
    );
    out.insert("modulation".into(), json!(modulation));
    // The runtime reads it here.
    if let Some(stated) = out.get_mut("cozy_h3").and_then(|own| own.get_mut("modulation")) {
        *stated = json!(modulation);
    }
    if is_image_only {
        out.insert(
            "num_pdd_heads".into(),
            json!(
                cfg_u64(&comp.config, &["num_pdd_heads"])
                    .or_else(|| count_indexed(&shapes, "pdd_proj_out."))
                    .unwrap_or(6)
            ),
        );
    }
    out
}

pub(super) fn synth_p_h3_text_connector_config(comp: &Component) -> Config {
    let mut out = comp.config.clone();
    out.entry("text_layers")
        .or_insert_with(|| json!([12, 18, 24, 30, 35]));
    out.entry("text_hidden_size")
        .or_insert_with(|| json!(2560));
    out.entry("out_channels")
        .or_insert_with(|| json!(5120));
    out
}

pub(super) fn synth_h3_video_vae_config(comp: &Component) -> Config {
    let shapes = shape_map(comp);
    let head_dim =
        cfg_u64(&comp.config, &["decoder_attention_head_dim", "attention_head_dim"]).unwrap_or(64);
    let proj_in = shapes.get("decoder.proj_in.weight").filter(|s| s.len() == 2);
    let latent_channels = cfg_u64(&comp.config, &["latent_channels"])
        .or_else(|| proj_in.map(|s| s[1]))
        .unwrap_or(24);
    let num_heads = cfg_u64(
        &comp.config,
        &["decoder_num_attention_heads", "num_attention_heads"],
    )
    .or_else(|| proj_in.map(|s| if head_dim > 0 { s[0] / head_dim } else { 32 }))
    .unwrap_or(32);
    let out_channels = cfg_u64(&comp.config, &["out_channels"]).unwrap_or(3);
    let patch_size_s =
        cfg_u64(&comp.config, &["spatial_compression_ratio", "patch_size_s"]).unwrap_or(16);
    let patch_size_t = cfg_u64(&comp.config, &["patch_size_t"]).unwrap_or_else(|| {
        let per_frame = out_channels * patch_size_s * patch_size_s;
        shapes
            .get("decoder.proj_out.weight")
            .filter(|s| s.len() == 2 && per_frame > 0 && s[0] % per_frame == 0)
            .map_or(4, |s| s[0] / per_frame)
    });
    let num_layers = cfg_u64(&comp.config, &["decoder_num_layers", "num_layers"])
        .or_else(|| count_indexed(&shapes, "decoder.transformer_blocks."))
        .unwrap_or(if patch_size_t == 1 { 24 } else { 36 });
    let is_image_2d = patch_size_t == 1
        && shapes
            .get("post_quant_conv.weight")
            .or_else(|| shapes.get("decoder.post_quant_conv.weight"))
            .map_or(num_layers <= 24, |s| s.len() == 4);
    let ffn_mult = cfg_u64(&comp.config, &["decoder_ffn_mult", "ffn_mult"])
        .or_else(|| {
            shapes
                .get("decoder.transformer_blocks.0.ff.net.2.weight")
                .filter(|s| s.len() == 2 && s[0] > 0 && s[1] % s[0] == 0)
                .map(|s| s[1] / s[0])
        })
        .unwrap_or(4);
    let num_register_tokens = cfg_u64(
        &comp.config,
        &["decoder_num_register_tokens", "num_register_tokens"],
    )
    .or_else(|| {
        shapes.get("decoder.register_tokens").and_then(|s| match s.len() {
            3 => Some(s[1]),
            2 => Some(s[0]),
            _ => None,
        })
    })
    .unwrap_or(4);

    let mut out = comp.config.clone();
    out.insert("latent_channels".into(), json!(latent_channels));
    out.insert("out_channels".into(), json!(out_channels));
    out.insert("num_layers".into(), json!(num_layers));
    out.insert("num_attention_heads".into(), json!(num_heads));
    out.insert("attention_head_dim".into(), json!(head_dim));
    out.insert("ffn_mult".into(), json!(ffn_mult));
    out.insert("num_register_tokens".into(), json!(num_register_tokens));
    out.insert("patch_size_s".into(), json!(patch_size_s));
    out.insert("patch_size_t".into(), json!(patch_size_t));
    out.insert(
        "rope_theta".into(),
        json!(cfg_f64(&comp.config, &["decoder_rope_theta", "rope_theta"]).unwrap_or(100.0)),
    );
    out.insert(
        "rope_dim_ratio".into(),
        json!(
            cfg_f64(&comp.config, &["decoder_rope_dim_ratio", "rope_dim_ratio"])
                .unwrap_or(if is_image_2d { 0.5 } else { 0.75 })
        ),
    );
    out.insert(
        "norm_eps".into(),
        json!(cfg_f64(&comp.config, &["decoder_norm_eps", "norm_eps"]).unwrap_or(1e-5)),
    );
    out
}

pub(super) fn synth_h3_audio_vae_config(comp: &Component) -> Config {
    let mut out = comp.config.clone();
    out.entry("sampling_rate").or_insert_with(|| json!(32000));
    out.entry("encoder_dim").or_insert_with(|| json!(64));
    out.entry("encoder_rates")
        .or_insert_with(|| json!([2, 4, 4, 5, 5]));
    out.entry("latent_dim").or_insert_with(|| json!(2048));
    out.entry("latent_channels").or_insert_with(|| json!(32));
    out.entry("num_attention_heads")
        .or_insert_with(|| json!(8));
    out.entry("mlp_ratio").or_insert_with(|| json!(2));
    out.entry("decoder_dim").or_insert_with(|| json!(1024));
    out.entry("decoder_rates")
        .or_insert_with(|| json!([5, 5, 2, 2, 2, 2, 2]));
    out.entry("decoder_kernel_sizes")
        .or_insert_with(|| json!([9, 9, 4, 4, 4, 4, 4]));
    out.entry("resblock_kernel_sizes")
        .or_insert_with(|| json!([3, 7, 11]));
    out.entry("resblock_dilation_sizes")
        .or_insert_with(|| json!([[1, 3, 5], [1, 3, 5], [1, 3, 5]]));
    out.entry("activation_upsample_ratio")
        .or_insert_with(|| json!(2));
    out.entry("activation_kernel_size")
        .or_insert_with(|| json!(12));
    out
}

/// What `models/magi-2` reads. The maker's checkpoint has no config beside it: the shapes say all but what its
/// `configs/magi2_preview.json` states for every Preview, and `configs/magi2.json` for the Flagship.
fn synth_magi_2_config(comp: &Component, flagship: bool) -> Result<Config> {
    let shapes = shape_map(comp);
    let at = |key: &str, axis: usize| {
        let shape = shapes.get(key).ok_or_else(|| bad(format!("MAGI-2's {key} is missing")))?;
        shape.get(axis).copied().ok_or_else(|| bad(format!("MAGI-2's {key} is {shape:?}")))
    };
    let (layers, width) = (count_indexed(&shapes, "block.layers.").unwrap_or(0), at("block.layers.0.attention.linear_qkv.video.weight", 1)?);
    let first = shapes.keys().filter_map(|k| k.strip_prefix("block.heads.")?.split('.').next()?.parse::<u64>().ok()).min().unwrap_or(0);
    let head_dim = at("block.layers.0.attention.q_norm.video.weight", 0)?;
    let query_heads = if flagship { at("block.layers.0.attention.sinks", 1)? } else { width / head_dim };
    // The one matrix in front of all experts says what they read.
    let split = shapes.iter().find(|(key, _)| key.ends_with(".mlp.split_linear.weight")).and_then(|(_, shape)| shape.first().copied()).unwrap_or(width);
    let heads = split / at(&format!("block.heads.{first}.gate.weight"), 1)?;
    let outer = first / heads;
    let config = json!({
        "make": if flagship { "flagship" } else { "preview" },
        "layers": layers,
        "width": width,
        "head_dim": head_dim,
        "query_heads": query_heads,
        "kv_heads": (at("block.layers.0.attention.linear_qkv.video.weight", 0)? - query_heads * head_dim) / (2 * head_dim),
        "channels": [at("pre_adapter.video_embedder.weight", 1)?, at("pre_adapter.audio_embedder.weight", 1)?, at("pre_adapter.text_embedder.weight", 1)?],
        "outer": outer,
        "dense_hidden": at("block.layers.0.mlp.down_proj.video.weight", 1)?,
        "experts": {
            "heads": heads,
            "count": at(&format!("block.heads.{first}.gate.weight"), 0)?,
            "top_k": if flagship { 8 } else { 6 },
            "hidden": at(&format!("block.heads.{first}.gate_proj.weight"), 1)?,
            "shared_hidden": at(&format!("block.layers.{outer}.mlp.shared_expert_fc2.weight"), 1)?,
            "scale": if flagship { 5.16 } else { 4.9 },
            "width": split,
        },
        "time_channels": 64,
    });
    let Json::Object(config) = config else { unreachable!("an object") };
    Ok(config.into_iter().collect())
}

pub(super) fn synth_birefnet_config(comp: &Component) -> Config {
    let shapes = shape_map(comp);
    let mut embed_dim = 192u64;
    let mut in_channels = 3u64;
    let mut patch_size = 4u64;
    if let Some(pe) = shapes.get("bb.patch_embed.proj.weight") {
        if pe.len() == 4 {
            embed_dim = pe[0];
            in_channels = pe[1];
            patch_size = pe[2];
        }
    }
    let mlp_ratio = shapes
        .get("bb.layers.0.blocks.0.mlp.fc1.weight")
        .filter(|s| s.len() == 2 && embed_dim > 0)
        .map_or(4.0, |s| s[0] as f64 / embed_dim as f64);

    let mut depths = [2u64, 2, 18, 2];
    let mut num_heads = [6u64, 12, 24, 48];
    let mut window_size = 12u64;
    for stage in 0..4usize {
        if let Some(d) = count_indexed(&shapes, &format!("bb.layers.{stage}.blocks.")) {
            depths[stage] = d;
        }
        if let Some(rpb) =
            shapes.get(&format!("bb.layers.{stage}.blocks.0.attn.relative_position_bias_table"))
        {
            if rpb.len() == 2 {
                num_heads[stage] = rpb[1];
                if stage == 0 {
                    let side = (rpb[0] as f64).sqrt().round() as u64;
                    if side * side == rpb[0] && side >= 1 && (side + 1) % 2 == 0 {
                        window_size = (side + 1) / 2;
                    }
                }
            }
        }
    }
    let dec_inter_channels = shapes
        .get("decoder.decoder_block4.conv_in.weight")
        .filter(|s| s.len() == 4)
        .map_or(64, |s| s[0]);
    let aspp_mid_channels = shapes
        .get("decoder.decoder_block4.dec_att.aspp1.atrous_conv.regular_conv.weight")
        .filter(|s| s.len() == 4)
        .map_or(256, |s| s[0]);
    let ipt_inter_channels = shapes
        .get("decoder.ipt_blk1.conv1.weight")
        .filter(|s| s.len() == 4)
        .map_or(64, |s| s[0]);
    let gdt_channels = shapes
        .get("decoder.gdt_convs_4.0.weight")
        .filter(|s| s.len() == 4)
        .map_or(16, |s| s[0]);
    let input_size = if embed_dim < 64 { 32u64 } else { 1024u64 };
    let use_batch_norm = shapes.keys().any(|k| k.ends_with(".running_mean"));

    let mut out = Config::new();
    out.insert("in_channels".into(), json!(in_channels));
    out.insert("patch_size".into(), json!(patch_size));
    out.insert("embed_dim".into(), json!(embed_dim));
    out.insert("depths".into(), json!(depths));
    out.insert("num_heads".into(), json!(num_heads));
    out.insert("window_size".into(), json!(window_size));
    out.insert("mlp_ratio".into(), json!(mlp_ratio));
    out.insert("qkv_bias".into(), json!(true));
    out.insert("patch_norm".into(), json!(true));
    out.insert("cxt_num".into(), json!(3));
    out.insert("mul_scl_ipt".into(), json!("cat"));
    out.insert("dec_channels_inter".into(), json!("fixed"));
    out.insert("dec_inter_channels".into(), json!(dec_inter_channels));
    out.insert("lat_blk".into(), json!("basic_lat_blk"));
    out.insert("dec_att".into(), json!("aspp_deformable"));
    out.insert("aspp_mid_channels".into(), json!(aspp_mid_channels));
    out.insert("aspp_parallel_block_sizes".into(), json!([1, 3, 7]));
    out.insert("squeeze_block".into(), json!({ "basic_dec_blk": 1 }));
    out.insert("dec_ipt".into(), json!(shapes.contains_key("decoder.ipt_blk1.conv1.weight")));
    out.insert("dec_ipt_split".into(), json!(true));
    out.insert("ipt_inter_channels".into(), json!(ipt_inter_channels));
    let out_ref = shapes.contains_key("decoder.gdt_convs_4.0.weight");
    out.insert("ms_supervision".into(), json!(out_ref));
    out.insert("out_ref".into(), json!(out_ref));
    out.insert("gdt_channels".into(), json!(gdt_channels));
    out.insert("use_batch_norm".into(), json!(use_batch_norm));
    out.insert("input_size".into(), json!(input_size));
    out.insert("imagenet_mean".into(), json!([0.485, 0.456, 0.406]));
    out.insert("imagenet_std".into(), json!([0.229, 0.224, 0.225]));
    out
}

pub(super) fn synth_h3_vae_encoder_config(comp: &Component) -> Config {
    let shapes = shape_map(comp);
    let mut out = comp.config.clone();
    if let Some(s) = shapes.get("encoder.conv_in.weight").filter(|s| s.len() >= 2) {
        out.entry("in_channels").or_insert_with(|| json!(s[1]));
    }
    out.entry("in_channels").or_insert_with(|| json!(3));
    out.entry("latent_channels").or_insert_with(|| json!(24));
    out.entry("block_out_channels")
        .or_insert_with(|| json!([128, 256, 256, 512, 512, 1024]));
    out.entry("layers_per_block").or_insert_with(|| json!(2));
    out.entry("spatial_downsample_factors")
        .or_insert_with(|| json!([2, 2, 2, 2, 1, 1]));
    out.entry("temporal_downsample_factors")
        .or_insert_with(|| json!([1, 2, 2, 1, 1, 1]));
    out.entry("norm_num_groups").or_insert_with(|| json!(32));
    out.entry("norm_eps").or_insert_with(|| json!(1e-6));
    out.entry("clip_length").or_insert_with(|| json!(17));
    out.entry("token_drop").or_insert_with(|| json!(3));
    out.entry("tile_size").or_insert_with(|| json!(256));
    out.entry("min_overlap").or_insert_with(|| json!(64));
    out.entry("tile_batch_size").or_insert_with(|| json!(4));
    out
}

pub(super) fn synth_h3_latent_upscaler_config(comp: &Component) -> Config {
    let shapes = shape_map(comp);
    let mut in_channels = cfg_u64(&comp.config, &["in_channels"]).unwrap_or(24);
    let mut channels = cfg_u64(&comp.config, &["channels"]).unwrap_or(512);
    if let Some(s) = shapes.get("conv_in.weight").filter(|s| s.len() == 5) {
        channels = s[0];
        in_channels = s[1];
    }
    let embed_dim = shapes
        .get("embed.0.weight")
        .filter(|s| s.len() == 2)
        .map(|s| s[0])
        .or_else(|| cfg_u64(&comp.config, &["embed_dim"]))
        .unwrap_or(64);

    // `in_blocks` and `out_blocks` interleave `ResBlockEmb3D` (`in_layers.*`) and
    // `TemporalConv3D` (`dwconv.*` / `pwconv.*`) under sequential indices `0..N`, so
    // `count_indexed` overcounts whenever `temporal_every > 0` (e.g. 18 sequential modules
    // for 12 ResBlocks + 6 TemporalConvs). Count distinct `ResBlockEmb3D` indices directly
    // and prefer the physical tensor count over stale `comp.config` so re-migrating a buggy
    // v2 checkpoint self-heals.
    let count_res_blocks = |stage: &str| -> Option<u64> {
        let prefix = format!("{stage}.");
        let mut conv_indices = BTreeSet::new();
        let mut norm_indices = BTreeSet::new();
        for k in shapes.keys() {
            let Some(rest) = k.strip_prefix(&prefix) else {
                continue;
            };
            let Some((idx_s, tail)) = rest.split_once('.') else {
                continue;
            };
            let Ok(idx) = idx_s.parse::<u64>() else {
                continue;
            };
            if tail == "in_layers.2.weight" {
                conv_indices.insert(idx);
            } else if tail == "in_layers.0.weight" {
                norm_indices.insert(idx);
            }
        }
        if !conv_indices.is_empty() {
            Some(conv_indices.len() as u64)
        } else if !norm_indices.is_empty() {
            Some(norm_indices.len() as u64)
        } else {
            None
        }
    };
    let in_res_blocks = count_res_blocks("in_blocks");
    let out_res_blocks = count_res_blocks("out_blocks");
    let in_blocks = in_res_blocks
        .or_else(|| cfg_u64(&comp.config, &["in_blocks"]))
        .unwrap_or(12);
    let out_blocks = out_res_blocks
        .or_else(|| cfg_u64(&comp.config, &["out_blocks"]))
        .unwrap_or(12);

    let dwconv_indices = |stage: &str| -> Vec<u64> {
        let prefix = format!("{stage}.");
        let mut indices = BTreeSet::new();
        for k in shapes.keys() {
            let Some(rest) = k.strip_prefix(&prefix) else {
                continue;
            };
            let Some((idx_s, tail)) = rest.split_once('.') else {
                continue;
            };
            if tail == "dwconv.weight" {
                if let Ok(idx) = idx_s.parse::<u64>() {
                    indices.insert(idx);
                }
            }
        }
        indices.into_iter().collect()
    };
    let in_dw = dwconv_indices("in_blocks");
    let out_dw = dwconv_indices("out_blocks");
    let infer_temporal_every = |dw: &[u64]| -> Option<u64> {
        (dw.len() >= 2)
            .then(|| dw[1].checked_sub(dw[0] + 1))
            .flatten()
            .filter(|&stride| stride > 0)
    };
    let temporal_every = if let Some(stride) =
        infer_temporal_every(&in_dw).or_else(|| infer_temporal_every(&out_dw))
    {
        stride
    } else if in_dw.is_empty() && out_dw.is_empty() {
        if in_res_blocks.is_some() || out_res_blocks.is_some() {
            0
        } else {
            cfg_u64(&comp.config, &["temporal_every"]).unwrap_or(2)
        }
    } else {
        let min_stride = [
            (in_dw.len() == 1).then_some(in_res_blocks).flatten(),
            (out_dw.len() == 1).then_some(out_res_blocks).flatten(),
        ]
        .into_iter()
        .flatten()
        .max();
        match min_stride {
            Some(n) => {
                let floor = n.max(1);
                cfg_u64(&comp.config, &["temporal_every"])
                    .filter(|&v| v >= floor)
                    .unwrap_or(floor)
            }
            None => cfg_u64(&comp.config, &["temporal_every"])
                .filter(|&v| v > 0)
                .unwrap_or(2),
        }
    };

    let temporal_kernel = shapes
        .iter()
        .find(|(k, s)| k.ends_with(".dwconv.weight") && matches!(s.len(), 3 | 5) && s[2] > 0)
        .map(|(_, s)| s[2])
        .or_else(|| cfg_u64(&comp.config, &["temporal_kernel"]))
        .unwrap_or(5);

    let mut out = comp.config.clone();
    out.insert("in_channels".into(), json!(in_channels));
    out.insert("channels".into(), json!(channels));
    out.insert("in_blocks".into(), json!(in_blocks));
    out.insert("out_blocks".into(), json!(out_blocks));
    out.insert("embed_dim".into(), json!(embed_dim));
    out.insert(
        "norm_num_groups".into(),
        json!(cfg_u64(&comp.config, &["norm_num_groups"]).unwrap_or(32)),
    );
    out.insert(
        "norm_eps".into(),
        json!(cfg_f64(&comp.config, &["norm_eps"]).unwrap_or(1e-5)),
    );
    out.insert("temporal_every".into(), json!(temporal_every));
    out.insert("temporal_kernel".into(), json!(temporal_kernel));
    out
}

pub(super) fn synth_relayvsr_wan_config(comp: &Component, effective_cfg: &Config) -> Result<Config> {
    let shapes = shape_map(comp);
    let patch_w = shapes
        .get("patch_embedding.weight")
        .filter(|s| s.len() == 5)
        .ok_or_else(|| bad("RelayVSR Wan component missing 5D patch_embedding.weight"))?;
    let dim = patch_w[0];
    let in_channels = patch_w[1];
    let patch_size = vec![patch_w[2], patch_w[3], patch_w[4]];
    let head_dim = if dim.is_multiple_of(128) { 128 } else { 64 };
    let num_heads = dim / head_dim;
    let num_layers = count_indexed(&shapes, "blocks.")
        .ok_or_else(|| bad("RelayVSR Wan component missing blocks.<i/> tensors"))?;
    let ffn_dim = shapes
        .get("blocks.0.ffn.net.0.proj.weight")
        .filter(|s| s.len() == 2)
        .map_or(14336, |s| s[0]);
    let (text_tokens, text_dim) = shapes
        .get("prompt_embeds")
        .filter(|s| s.len() == 3)
        .map_or((512, 4096), |s| (s[1], s[2]));
    let freq_dim = shapes
        .get("condition_embedder.time_embedder.linear_1.weight")
        .filter(|s| s.len() == 2)
        .map_or(256, |s| s[1]);
    let lq_proj_hidden_dim1 = shapes
        .get("lq_proj.conv1.weight")
        .filter(|s| s.len() == 4)
        .map_or(768, |s| s[0]);
    let lq_proj_hidden_dim2 = shapes
        .get("lq_proj.conv2.weight")
        .filter(|s| s.len() == 4)
        .map_or(3072, |s| s[0]);
    let patch_prod = patch_w[2] * patch_w[3] * patch_w[4];
    let out_channels = shapes
        .get("proj_out.weight")
        .filter(|s| s.len() == 2 && patch_prod > 0)
        .map_or(in_channels, |s| s[0] / patch_prod);

    let mut cfg = effective_cfg.clone();
    cfg.insert("architecture".into(), json!("RelayVSR"));
    cfg.insert("dim".into(), json!(dim));
    cfg.insert("num_heads".into(), json!(num_heads));
    cfg.insert("head_dim".into(), json!(head_dim));
    cfg.insert("ffn_dim".into(), json!(ffn_dim));
    cfg.insert("num_layers".into(), json!(num_layers));
    cfg.insert("in_channels".into(), json!(in_channels));
    cfg.insert("out_channels".into(), json!(out_channels));
    cfg.insert("text_dim".into(), json!(text_dim));
    cfg.insert("text_tokens".into(), json!(text_tokens));
    cfg.insert("freq_dim".into(), json!(freq_dim));
    cfg.insert("patch_size".into(), json!(patch_size));
    cfg.insert("lq_proj_hidden_dim1".into(), json!(lq_proj_hidden_dim1));
    cfg.insert("lq_proj_hidden_dim2".into(), json!(lq_proj_hidden_dim2));
    cfg.entry("eps").or_insert_with(|| json!(1e-6_f32));
    cfg.entry("rope_spans").or_insert_with(|| {
        if head_dim == 128 {
            json!([44, 42, 42])
        } else {
            let s = (head_dim / 6) * 2;
            json!([head_dim - 2 * s, s, s])
        }
    });
    cfg.entry("window_size").or_insert_with(|| json!([22, 40]));
    cfg.entry("ring_keyframes").or_insert_with(|| json!(4));
    cfg.entry("temporal_rope_training_frames")
        .or_insert_with(|| json!(8));
    cfg.entry("fixed_timestep")
        .or_insert_with(|| json!(1000.0_f64));
    Ok(cfg)
}

pub(super) fn synth_relayvsr_flash_config(comp: &Component, effective_cfg: &Config) -> Result<Config> {
    let shapes = shape_map(comp);
    let cond_w = shapes
        .get("condition_encoder.projection.weight")
        .filter(|s| s.len() == 4)
        .ok_or_else(|| bad("RelayVSR Flash component missing 4D condition_encoder.projection.weight"))?;
    let dim = cond_w[0];
    let condition_channels = cond_w[1];
    let depth = count_indexed(&shapes, "backbone.blocks.")
        .ok_or_else(|| bad("RelayVSR Flash component missing backbone.blocks.<i/> tensors"))?;
    let head_dim = shapes
        .get("backbone.blocks.0.attention.key_norm.weight")
        .filter(|s| s.len() == 1 && s[0] > 0)
        .map_or(64, |s| s[0]);
    let heads = if head_dim > 0 { dim / head_dim } else { 8 };
    let kv_dim = shapes
        .get("backbone.blocks.0.attention.key.weight")
        .filter(|s| s.len() == 2)
        .map_or(head_dim * 2, |s| s[0]);
    let kv_heads = if head_dim > 0 { kv_dim / head_dim } else { 2 };
    let hidden = shapes
        .get("backbone.blocks.0.feed_forward.down.weight")
        .filter(|s| s.len() == 2)
        .map_or(1408, |s| s[1]);
    let enc0 = shapes.get("lr_encoder.layers.0.weight").filter(|s| s.len() == 4).map_or(64, |s| s[0]);
    let enc1 = shapes.get("lr_encoder.layers.2.weight").filter(|s| s.len() == 4).map_or(128, |s| s[0]);
    let enc2 = shapes.get("lr_encoder.layers.4.weight").filter(|s| s.len() == 4).map_or(128, |s| s[0]);
    let spatial_head_dim = shapes
        .get("spatial_head.0.weight")
        .filter(|s| s.len() == 2)
        .map_or(1024, |s| s[0]);
    let res_out = shapes
        .get("residual_projection.weight")
        .filter(|s| s.len() == 2)
        .map_or(768, |s| s[0]);
    let shuffle_factor = ((res_out / 3) as f64).sqrt().round() as u64;
    let upscale_factor = (shuffle_factor / 4).max(1);

    let variant = match (depth, dim, heads, kv_heads) {
        (7, 512, 8, 2) => "HalfS",
        (10, 512, 8, 2) => "S",
        (11, 640, 10, 2) => "M",
        (12, 768, 12, 3) => "B",
        (14, 1024, 16, 4) => "L",
        (14, 1536, 24, 3) => "Xl",
        _ => "Custom",
    };

    let mut cfg = effective_cfg.clone();
    cfg.insert("architecture".into(), json!("RelayVSR"));
    cfg.insert("variant".into(), json!(variant));
    cfg.insert("depth".into(), json!(depth));
    cfg.insert("dim".into(), json!(dim));
    cfg.insert("heads".into(), json!(heads));
    cfg.insert("kv_heads".into(), json!(kv_heads));
    cfg.insert("head_dim".into(), json!(head_dim));
    cfg.insert("hidden".into(), json!(hidden));
    cfg.insert("condition_channels".into(), json!(condition_channels));
    cfg.insert("encoder_channels".into(), json!([enc0, enc1, enc2]));
    cfg.insert("spatial_head_dim".into(), json!(spatial_head_dim));
    cfg.insert("upscale_factor".into(), json!(upscale_factor));
    cfg.entry("rope_theta")
        .or_insert_with(|| json!(10_000.0_f64));
    cfg.entry("norm_eps").or_insert_with(|| json!(1e-5_f32));
    cfg.entry("rope_spans").or_insert_with(|| {
        if head_dim == 64 {
            json!([16, 24, 24])
        } else {
            let s = (head_dim / 6) * 2;
            json!([head_dim - 2 * s, s, s])
        }
    });
    cfg.entry("cond_window").or_insert_with(|| json!([48, 48]));
    cfg.entry("video_window").or_insert_with(|| json!([24, 24]));
    cfg.entry("history_frames").or_insert_with(|| json!(1));
    Ok(cfg)
}

pub(super) fn synth_seedvr2_dit_config(comp: &Component, effective_cfg: &Config) -> Result<Config> {
    let shapes = shape_map(comp);
    let vid_in = shapes
        .get("vid_in.proj.weight")
        .filter(|s| s.len() == 2)
        .ok_or_else(|| bad("SeedVR2 DiT missing 2D vid_in.proj.weight"))?;
    let txt_in = shapes
        .get("txt_in.weight")
        .filter(|s| s.len() == 2)
        .ok_or_else(|| bad("SeedVR2 DiT missing 2D txt_in.weight"))?;
    let vid_out = shapes
        .get("vid_out.proj.weight")
        .filter(|s| s.len() == 2)
        .ok_or_else(|| bad("SeedVR2 DiT missing 2D vid_out.proj.weight"))?;
    let num_layers = count_indexed(&shapes, "blocks.")
        .ok_or_else(|| bad("SeedVR2 DiT missing blocks.<i/> tensors"))?;
    let vid_dim = vid_in[0];
    let head_dim = shapes
        .get("blocks.0.attn.norm_q.vid.weight")
        .filter(|s| s.len() == 1 && s[0] > 0)
        .map_or(128, |s| s[0]);
    let heads = if head_dim > 0 { vid_dim / head_dim } else { 24 };
    let mlp_h = shapes
        .get("blocks.0.mlp.vid.proj_in.weight")
        .filter(|s| s.len() == 2)
        .map_or(vid_dim * 4, |s| s[0]);
    let sinusoidal_dim = shapes
        .get("emb_in.proj_in.weight")
        .filter(|s| s.len() == 2)
        .map_or(256, |s| s[1]);
    let emb_dim = shapes
        .get("emb_in.proj_out.weight")
        .filter(|s| s.len() == 2)
        .map_or(6 * vid_dim, |s| s[0]);
    let rope_freq_count = shapes
        .get("blocks.0.attn.rope.rope.freqs")
        .filter(|s| s.len() == 1)
        .map_or((head_dim / 2) / 6, |s| s[0]);
    let mut cfg = effective_cfg.clone();
    cfg.insert("architecture".into(), json!("SeedVR2-7B"));
    cfg.insert("vid_in_channels".into(), json!(vid_in[1] / 4));
    cfg.insert("vid_out_channels".into(), json!(vid_out[0] / 4));
    cfg.insert("vid_dim".into(), json!(vid_dim));
    cfg.insert("txt_in_dim".into(), json!(txt_in[1]));
    cfg.insert("txt_dim".into(), json!(txt_in[0]));
    cfg.insert("sinusoidal_dim".into(), json!(sinusoidal_dim));
    cfg.insert("emb_dim".into(), json!(emb_dim));
    cfg.insert("heads".into(), json!(heads));
    cfg.insert("head_dim".into(), json!(head_dim));
    cfg.insert("expand_ratio".into(), json!(mlp_h / vid_dim.max(1)));
    cfg.insert(
        "norm_eps".into(),
        json!(cfg_f64(effective_cfg, &["norm_eps"]).unwrap_or(1e-5)),
    );
    cfg.entry("patch_size").or_insert_with(|| json!([1, 2, 2]));
    cfg.insert("num_layers".into(), json!(num_layers));
    cfg.entry("window").or_insert_with(|| json!([4, 3, 3]));
    cfg.entry("text_tokens").or_insert_with(|| json!(58));
    cfg.insert("rope_freq_count".into(), json!(rope_freq_count));
    cfg.entry("rope_max_freq").or_insert_with(|| json!(256.0_f32));
    Ok(cfg)
}

pub(super) fn synth_seedvr2_vae_config(comp: &Component, effective_cfg: &Config) -> Result<Config> {
    let shapes = shape_map(comp);
    let enc_in = shapes
        .get("encoder.conv_in.weight")
        .filter(|s| s.len() == 5)
        .ok_or_else(|| bad("SeedVR2 VAE missing 5D encoder.conv_in.weight"))?;
    let dec_in = shapes
        .get("decoder.conv_in.weight")
        .filter(|s| s.len() == 5)
        .ok_or_else(|| bad("SeedVR2 VAE missing 5D decoder.conv_in.weight"))?;
    let dec_out = shapes
        .get("decoder.conv_out.weight")
        .filter(|s| s.len() == 5)
        .ok_or_else(|| bad("SeedVR2 VAE missing 5D decoder.conv_out.weight"))?;
    let latent_channels = dec_in[1];
    let mut block_out_channels = Vec::with_capacity(4);
    for i in 0..4usize {
        let w = shapes
            .get(&format!("encoder.down_blocks.{i}.resnets.0.conv1.weight"))
            .filter(|s| s.len() == 5)
            .ok_or_else(|| bad(format!("SeedVR2 VAE missing down_blocks.{i}.resnets.0.conv1.weight")))?;
        block_out_channels.push(w[0]);
    }
    let layers_per_block = count_indexed(&shapes, "encoder.down_blocks.0.resnets.").unwrap_or(2);
    let mut cfg = effective_cfg.clone();
    cfg.insert("in_channels".into(), json!(enc_in[1]));
    cfg.insert("out_channels".into(), json!(dec_out[0]));
    cfg.insert("latent_channels".into(), json!(latent_channels));
    cfg.insert("block_out_channels".into(), json!(block_out_channels));
    cfg.insert("layers_per_block".into(), json!(layers_per_block));
    cfg.entry("norm_num_groups").or_insert_with(|| json!(32));
    cfg.entry("norm_eps").or_insert_with(|| json!(1e-6_f32));
    cfg.entry("temporal_scale_num").or_insert_with(|| json!(2));
    cfg.entry("spatial_downsample_factor")
        .or_insert_with(|| json!(8));
    cfg.entry("temporal_downsample_factor")
        .or_insert_with(|| json!(4));
    cfg.entry("slicing_sample_min_size")
        .or_insert_with(|| json!(4));
    cfg.entry("slicing_latent_min_size")
        .or_insert_with(|| json!(1));
    cfg.entry("scaling_factor").or_insert_with(|| json!(0.9152));
    Ok(cfg)
}

fn blk_index_and_sub(key: &str) -> Option<(usize, &str)> {
    let rest = key.strip_prefix("blk.")?;
    let (idx_s, sub) = rest.split_once('.')?;
    let idx = idx_s.parse::<usize>().ok()?;
    Some((idx, sub))
}

fn is_qwen4_ple_block_sub(sub: &str) -> bool {
    sub.starts_with("ple_key.")
        || sub.starts_with("ple_value.")
        || sub.starts_with("ple_norm_")
        || sub.starts_with("ple_conv1d.")
}

fn is_qwen4_indexer_block_sub(sub: &str) -> bool {
    sub.starts_with("indexer.")
}

fn validate_qwen4_weights_against_config(
    comp_name: &str,
    shapes: &BTreeMap<String, Vec<u64>>,
    out: &Config,
    num_hidden_layers: u64,
) -> Result<()> {
    let has_ple_table = shapes.keys().any(|k| {
        k == "per_layer_token_embd"
            || k.starts_with("per_layer_token_embd.")
            || k == "embed_tokens_per_layer"
            || k.starts_with("embed_tokens_per_layer.")
            || k.contains(".embed_tokens_per_layer.")
            || k.ends_with(".embed_tokens_per_layer")
    });
    let mut ple_weight_layers = BTreeSet::new();
    let mut non_blk_ple_keys = Vec::new();
    let mut indexer_weight_layers = BTreeSet::new();
    let mut non_blk_indexer_keys = Vec::new();
    for key in shapes.keys() {
        if let Some((idx, sub)) = blk_index_and_sub(key) {
            if is_qwen4_ple_block_sub(sub) {
                ple_weight_layers.insert(idx);
            }
            if is_qwen4_indexer_block_sub(sub) {
                indexer_weight_layers.insert(idx);
            }
            continue;
        }
        if key.contains(".ple_key.")
            || key.contains(".ple_value.")
            || key.contains(".ple_norm_")
            || key.contains(".ple_conv1d.")
            || key.contains(".ple.")
        {
            non_blk_ple_keys.push(key.as_str());
        } else if key.contains(".indexer.")
            || key.contains(".indexer_q_proj")
            || key.contains(".indexer_k_proj")
            || key.contains(".indexer_q_norm")
            || key.contains(".indexer_k_norm")
        {
            non_blk_indexer_keys.push(key.as_str());
        }
    }

    if has_ple_table || !ple_weight_layers.is_empty() || !non_blk_ple_keys.is_empty() {
        let Some(ple) = out.get("ple").and_then(Json::as_object) else {
            return Err(bad(format!(
                "{comp_name}: Qwen4 weights contain per-layer embedding tensors \
                 (table={has_ple_table}, blocks={ple_weight_layers:?}, extra={non_blk_ple_keys:?}), \
                 but config does not declare `ple` settings"
            )));
        };
        let layers = cfg_u64_vec(ple, &["layers"]).unwrap_or_default();
        let ngram_size = cfg_u64(ple, &["ngram_size"]).unwrap_or(0);
        let heads_per_ngram = cfg_u64(ple, &["heads_per_ngram"]).unwrap_or(0);
        let embd_dim = cfg_u64(ple, &["embd_dim"]).unwrap_or(0);
        let conv_kernel = cfg_u64(ple, &["conv_kernel"]).unwrap_or(0);
        let layer_multipliers = cfg_u64_vec(ple, &["layer_multipliers"]).unwrap_or_default();
        let head_offsets = cfg_u64_vec(ple, &["head_offsets"]).unwrap_or_default();
        let head_vocab_sizes = cfg_u64_vec(ple, &["head_vocab_sizes"]).unwrap_or_default();
        let nh = ngram_size.saturating_sub(1).saturating_mul(heads_per_ngram) as usize;
        if ngram_size < 2 || heads_per_ngram == 0 || embd_dim == 0 || conv_kernel == 0 {
            return Err(bad(format!(
                "{comp_name}: Qwen4 `ple` config has invalid geometry \
                 ngram_size={ngram_size}, heads_per_ngram={heads_per_ngram}, \
                 embd_dim={embd_dim}, conv_kernel={conv_kernel}"
            )));
        }
        if layer_multipliers.len() < ngram_size as usize
            || head_offsets.len() != nh
            || head_vocab_sizes.len() != nh
        {
            return Err(bad(format!(
                "{comp_name}: Qwen4 weights contain per-layer embedding tensors, \
                 but `ple` hash tables are incomplete \
                 (layer_multipliers={}, need >={ngram_size}; head_offsets={}, head_vocab_sizes={}, need {nh})",
                layer_multipliers.len(),
                head_offsets.len(),
                head_vocab_sizes.len()
            )));
        }
        if layers.is_empty() {
            return Err(bad(format!(
                "{comp_name}: Qwen4 weights contain per-layer embedding tensors, \
                 but config `ple.layers` is empty"
            )));
        }
        for &idx in &ple_weight_layers {
            if !layers.contains(&(idx as u64)) {
                return Err(bad(format!(
                    "{comp_name}: Qwen4 weights have per-layer embedding tensors on blk.{idx}, \
                     but config `ple.layers` ({layers:?}) does not declare layer {idx}"
                )));
            }
        }
    }

    if !indexer_weight_layers.is_empty() || !non_blk_indexer_keys.is_empty() {
        let Some(qsa) = out.get("qsa").and_then(Json::as_object) else {
            return Err(bad(format!(
                "{comp_name}: Qwen4 weights contain QSA sparse-attention indexer tensors \
                 (blocks={indexer_weight_layers:?}, extra={non_blk_indexer_keys:?}), \
                 but config does not declare `qsa` settings"
            )));
        };
        let indexer_heads = cfg_u64(qsa, &["indexer_heads"]).unwrap_or(0);
        let indexer_dim = cfg_u64(qsa, &["indexer_dim"]).unwrap_or(0);
        let kpool = cfg_u64(qsa, &["kpool"]).unwrap_or(0);
        if indexer_heads == 0 || indexer_dim == 0 || kpool == 0 {
            return Err(bad(format!(
                "{comp_name}: Qwen4 `qsa` config has invalid geometry \
                 indexer_heads={indexer_heads}, indexer_dim={indexer_dim}, kpool={kpool}"
            )));
        }

        let layer_is_recurrent: Vec<bool> = out
            .get("layer_is_recurrent")
            .and_then(Json::as_array)
            .filter(|a| !a.is_empty())
            .map(|arr| arr.iter().map(|v| v.as_bool() == Some(true)).collect())
            .or_else(|| {
                out.get("layer_types")
                    .and_then(Json::as_array)
                    .filter(|a| !a.is_empty())
                    .map(|arr| {
                        arr.iter()
                            .map(|v| {
                                matches!(
                                    v.as_str(),
                                    Some("linear_attention" | "gated_delta_net" | "recurrent")
                                )
                            })
                            .collect()
                    })
            })
            .unwrap_or_default();
        let full_attn_interval = cfg_u64(out, &["full_attention_interval"])
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(4)
            .max(1);
        for &idx in &indexer_weight_layers {
            if (idx as u64) < num_hidden_layers {
                let is_recurrent = layer_is_recurrent
                    .get(idx)
                    .copied()
                    .unwrap_or_else(|| !(idx + 1).is_multiple_of(full_attn_interval));
                if is_recurrent {
                    return Err(bad(format!(
                        "{comp_name}: Qwen4 blk.{idx} has QSA indexer tensors, \
                         but config marks layer {idx} as recurrent"
                    )));
                }
            }
        }
    }

    Ok(())
}

pub(super) fn synth_qwen_lm_config(arch: &str, comp: &Component, raw: &Config) -> Result<Config> {
    let shapes: BTreeMap<String, Vec<u64>> = comp
        .tensors
        .iter()
        .map(|t| (normalize_key_for_arch(arch, &t.key), t.shape.clone()))
        .collect();
    let gguf_arch = raw
        .get("general.architecture")
        .and_then(Json::as_str)
        .unwrap_or("");
    let text_cfg = raw
        .get("text_config")
        .and_then(Json::as_object)
        .unwrap_or(raw);

    let gguf_u64 = |suffix: &str| -> Option<u64> {
        if gguf_arch.is_empty() {
            return None;
        }
        let v = raw.get(&format!("{gguf_arch}.{suffix}"))?;
        if let Some(u) = json_u64(v) {
            return Some(u);
        }
        if let Some(arr) = v.as_array() {
            return arr.iter().find_map(|e| json_u64(e).filter(|&n| n > 0));
        }
        None
    };
    let gguf_f64 = |suffix: &str| -> Option<f64> {
        if gguf_arch.is_empty() {
            return None;
        }
        raw.get(&format!("{gguf_arch}.{suffix}")).and_then(Json::as_f64)
    };
    // Prefix search order for GGUF-namespaced keys when `general.architecture` was stripped
    // (e.g. `openuncensored/qwen4-35b-a3b-uncensored@0.3.0` carries `model_type: "qwen4exp"`
    // and `qwen4exp.ple.eos_token_id` without `general.architecture`).
    let qwen4_gguf_prefixes: Vec<&str> = {
        let mut p = Vec::new();
        if !gguf_arch.is_empty() {
            p.push(gguf_arch);
        } else {
            if let Some(mt) = raw
                .get("model_type")
                .or_else(|| text_cfg.get("model_type"))
                .and_then(Json::as_str)
            {
                if !mt.is_empty() {
                    p.push(mt);
                }
            }
            if arch == COZY_ARCH_QWEN4_LM && !p.contains(&"qwen4exp") {
                p.push("qwen4exp");
            }
        }
        p
    };
    let prefixed_raw = |suffix: &str| -> Option<&Json> {
        qwen4_gguf_prefixes
            .iter()
            .find_map(|pfx| raw.get(&format!("{pfx}.{suffix}")).filter(|v| !v.is_null()))
    };
    let prefixed_u64 = |suffix: &str| -> Option<u64> {
        let v = prefixed_raw(suffix)?;
        if let Some(u) = json_u64(v) {
            return Some(u);
        }
        if let Some(arr) = v.as_array() {
            return arr.iter().find_map(|e| json_u64(e).filter(|&n| n > 0));
        }
        None
    };
    let prefixed_u64_vec = |suffix: &str| -> Option<Vec<u64>> {
        let arr = prefixed_raw(suffix)?.as_array()?;
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            out.push(json_u64(item)?);
        }
        Some(out)
    };
    let prefixed_bool_vec = |suffix: &str| -> Option<Vec<bool>> {
        let arr = prefixed_raw(suffix)?.as_array()?;
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            if let Some(b) = item.as_bool() {
                out.push(b);
            } else if let Some(u) = json_u64(item) {
                out.push(u != 0);
            } else {
                return None;
            }
        }
        (!out.is_empty()).then_some(out)
    };
    let prefixed_has = |suffix: &str| -> bool { prefixed_raw(suffix).is_some() };
    let has_non_null = |key: &str| {
        text_cfg.get(key).is_some_and(|v| !v.is_null())
            || raw.get(key).is_some_and(|v| !v.is_null())
    };

    let emb = shapes.get("token_embd.weight").filter(|s| s.len() == 2);
    let vocab_size = cfg_u64(text_cfg, &["vocab_size"])
        .or_else(|| {
            raw.get("tokenizer.ggml.tokens")
                .and_then(Json::as_array)
                .map(|a| a.len() as u64)
        })
        .or_else(|| gguf_u64("vocab_size"))
        .or_else(|| emb.map(|s| s[0]))
        .unwrap_or(151_936);
    let hidden_size = cfg_u64(text_cfg, &["hidden_size"])
        .or_else(|| gguf_u64("embedding_length"))
        .or_else(|| emb.map(|s| s[1]))
        .or_else(|| {
            shapes
                .get("output_norm.weight")
                .filter(|s| s.len() == 1)
                .map(|s| s[0])
        })
        .unwrap_or(2048);
    // `block_count` counts the MTP head's layers too.
    let mtp_layers = gguf_u64("nextn_predict_layers");
    let hf_mtp_layers = cfg_u64(text_cfg, &["mtp_num_hidden_layers"])
        .or_else(|| cfg_u64(raw, &["mtp_num_hidden_layers"]));
    let num_hidden_layers = cfg_u64(text_cfg, &["num_hidden_layers", "trunk_layers"])
        .or_else(|| gguf_u64("block_count").map(|all| all.saturating_sub(mtp_layers.unwrap_or(0))))
        .or_else(|| count_indexed(&shapes, "blk."))
        .unwrap_or(1);
    let default_head_dim = if arch == COZY_ARCH_QWEN4_LM { 256 } else { 128 };
    let head_dim = cfg_u64(text_cfg, &["head_dim"])
        .or_else(|| gguf_u64("attention.key_length"))
        .or_else(|| {
            shapes
                .iter()
                .find(|(k, s)| {
                    blk_index_and_sub(k).is_some_and(|(_, sub)| sub == "attn_q_norm.weight")
                        && s.len() == 1
                })
                .map(|(_, s)| s[0])
        })
        .unwrap_or(default_head_dim);
    let num_attention_heads = cfg_u64(text_cfg, &["num_attention_heads", "heads"])
        .or_else(|| gguf_u64("attention.head_count"))
        .or_else(|| {
            shapes
                .get("blk.0.attn_q.weight")
                .filter(|s| s.len() == 2 && head_dim > 0)
                .map(|s| s[0] / head_dim)
        })
        .unwrap_or_else(|| (hidden_size / head_dim.max(1)).max(1));
    let num_key_value_heads = cfg_u64(text_cfg, &["num_key_value_heads", "kv_heads"])
        .or_else(|| gguf_u64("attention.head_count_kv"))
        .or_else(|| {
            shapes
                .get("blk.0.attn_k.weight")
                .filter(|s| s.len() == 2 && head_dim > 0)
                .map(|s| s[0] / head_dim)
        })
        .unwrap_or(num_attention_heads);
    let moe_intermediate_size = cfg_u64(text_cfg, &["moe_intermediate_size"])
        .or_else(|| gguf_u64("expert_feed_forward_length"));
    let intermediate_size = cfg_u64(text_cfg, &["intermediate_size"])
        .or_else(|| gguf_u64("feed_forward_length"))
        .or_else(|| {
            shapes
                .get("blk.0.ffn_gate.weight")
                .filter(|s| s.len() == 2)
                .map(|s| s[0])
        })
        .or(moe_intermediate_size)
        .unwrap_or(hidden_size * 4);
    let max_position_embeddings = cfg_u64(text_cfg, &["max_position_embeddings"])
        .or_else(|| gguf_u64("context_length"))
        .unwrap_or(32_768);
    let rms_norm_eps = cfg_f64(text_cfg, &["rms_norm_eps"])
        .or_else(|| gguf_f64("attention.layer_norm_rms_epsilon"))
        .unwrap_or(1e-6);
    let default_rope_theta = if arch == COZY_ARCH_QWEN4_LM {
        10_000_000.0
    } else {
        1_000_000.0
    };
    let rope_theta = cfg_f64(text_cfg, &["rope_theta"])
        .or_else(|| cfg_f64(text_cfg.get("rope_parameters")?.as_object()?, &["rope_theta"]))
        .or_else(|| cfg_f64(text_cfg.get("rope_scaling")?.as_object()?, &["rope_theta"]))
        .or_else(|| cfg_f64(raw, &["rope_theta"]))
        .or_else(|| gguf_f64("rope.freq_base"))
        .unwrap_or(default_rope_theta);
    let tie_word_embeddings = text_cfg
        .get("tie_word_embeddings")
        .or_else(|| raw.get("tie_word_embeddings"))
        .and_then(Json::as_bool)
        .unwrap_or_else(|| !shapes.contains_key("output.weight"));
    let num_experts = cfg_u64(text_cfg, &["num_experts"]).or_else(|| gguf_u64("expert_count"));

    let without = detect::without_experts(arch);
    let model_type = match without {
        COZY_ARCH_QWEN4_LM => "qwen4",
        COZY_ARCH_QWEN3_5_LM => "qwen3_5",
        COZY_ARCH_QWEN3_VL_LM => "qwen3_vl",
        _ => "qwen3",
    };
    let model_type = if without == arch { model_type.to_owned() } else { format!("{model_type}_moe") };

    let mut out = Config::new();
    out.insert("cozy_canonical".into(), json!(true));
    // Explicitly record whether this checkpoint holds llama.cpp's converter values (`true`) vs
    // Hugging Face's (`false`), per `Component::gguf_values()` (`cr-526`). An explicit
    // `cozy_gguf_canonical` on `comp.config` (e.g. `--base` composition or v2 re-migration)
    // always wins, followed by `comp.gguf_values()` (`.gguf.json` record / GGUF KV in
    // `comp.config`), falling back to `raw` metadata (`!gguf_arch.is_empty()`) without ever
    // sniffing tensor names (`blk.*`) — so pre-#5609 v2 HF headers also stay `false`.
    let is_gguf_canonical = comp
        .config
        .get(GGUF_VALUES)
        .and_then(Json::as_bool)
        .unwrap_or_else(|| {
            comp.gguf_values()
                || raw
                    .get(GGUF_VALUES)
                    .and_then(Json::as_bool)
                    .unwrap_or(!gguf_arch.is_empty())
        });
    out.insert(GGUF_VALUES.into(), json!(is_gguf_canonical));
    out.insert("model_type".into(), json!(model_type));
    if let Some(arches) = raw.get("architectures") {
        out.insert("architectures".into(), arches.clone());
    }
    out.insert("vocab_size".into(), json!(vocab_size));
    out.insert("hidden_size".into(), json!(hidden_size));
    out.insert("num_hidden_layers".into(), json!(num_hidden_layers));
    out.insert("num_attention_heads".into(), json!(num_attention_heads));
    out.insert("num_key_value_heads".into(), json!(num_key_value_heads));
    out.insert("head_dim".into(), json!(head_dim));
    out.insert("intermediate_size".into(), json!(intermediate_size));
    out.insert("max_position_embeddings".into(), json!(max_position_embeddings));
    out.insert("rms_norm_eps".into(), json!(rms_norm_eps));
    out.insert("rope_theta".into(), json!(rope_theta));
    out.insert("tie_word_embeddings".into(), json!(tie_word_embeddings));

    // Hybrid GDN / MoE / Hyper-Connection / PLE / QSA / Vision fields when present.
    if let Some(v) = cfg_u64(text_cfg, &["full_attention_interval"])
        .or_else(|| gguf_u64("full_attention_interval"))
    {
        out.insert("full_attention_interval".into(), json!(v));
    }
    if let Some(v) = cfg_u64(text_cfg, &["linear_conv_kernel_dim", "conv_kernel"])
        .or_else(|| gguf_u64("ssm.conv_kernel"))
    {
        out.insert("linear_conv_kernel_dim".into(), json!(v));
    }
    if let Some(v) = cfg_u64(text_cfg, &["linear_num_key_heads", "delta_net_k_heads"])
        .or_else(|| gguf_u64("ssm.group_count"))
    {
        out.insert("linear_num_key_heads".into(), json!(v));
    }
    if let Some(v) = cfg_u64(text_cfg, &["linear_num_value_heads", "delta_net_v_heads"])
        .or_else(|| gguf_u64("ssm.time_step_rank"))
    {
        out.insert("linear_num_value_heads".into(), json!(v));
    }
    if let Some(v) = cfg_u64(
        text_cfg,
        &[
            "linear_key_head_dim",
            "linear_value_head_dim",
            "delta_net_head_dim",
        ],
    )
    .or_else(|| gguf_u64("ssm.state_size"))
    {
        out.insert("linear_key_head_dim".into(), json!(v));
    }
    if let Some(v) = cfg_f64(text_cfg, &["partial_rotary_factor"]) {
        out.insert("partial_rotary_factor".into(), json!(v));
    }
    if let Some(v) = cfg_u64(text_cfg, &["partial_rotary_dim"]) {
        out.insert("partial_rotary_dim".into(), json!(v));
    } else if !out.contains_key("partial_rotary_factor") {
        if let Some(rot_dim) = gguf_u64("rope.dimension_count") {
            if head_dim > 0 {
                out.insert(
                    "partial_rotary_factor".into(),
                    json!((rot_dim as f64) / (head_dim as f64)),
                );
                out.insert("partial_rotary_dim".into(), json!(rot_dim));
            }
        }
    }
    if let Some(v) = num_experts {
        out.insert("num_experts".into(), json!(v));
    }
    if let Some(v) =
        cfg_u64(text_cfg, &["num_experts_per_tok"]).or_else(|| gguf_u64("expert_used_count"))
    {
        out.insert("num_experts_per_tok".into(), json!(v));
    }
    if let Some(v) = moe_intermediate_size {
        out.insert("moe_intermediate_size".into(), json!(v));
    }
    if let Some(v) = cfg_u64(text_cfg, &["shared_expert_intermediate_size"])
        .or_else(|| gguf_u64("expert_shared_feed_forward_length"))
    {
        out.insert("shared_expert_intermediate_size".into(), json!(v));
    }
    if let Some(v) = cfg_u64(
        text_cfg,
        &["hc_count", "hyper_connection_count", "num_residual_streams"],
    )
    .or_else(|| gguf_u64("hyper_connection.count"))
    {
        out.insert("hc_count".into(), json!(v));
    }
    if let Some(v) = cfg_u64(
        text_cfg,
        &["hc_lowrank", "hyper_connection_lowrank", "hc_bottleneck_dim"],
    )
    .or_else(|| gguf_u64("hyper_connection.low_rank"))
    .or_else(|| gguf_u64("hyper_connection.lowrank"))
    {
        out.insert("hc_lowrank".into(), json!(v));
    }
    // Qwen4 recurrence & sparse attention (`attention.recurrent_layers` / `compress_ratios` ->
    // `layer_is_recurrent` + `qsa` lightning indexer).
    let has_explicit_layer_is_recurrent = text_cfg
        .get("layer_is_recurrent")
        .or_else(|| raw.get("layer_is_recurrent"))
        .and_then(Json::as_array)
        .is_some_and(|a| !a.is_empty());
    let compress_ratios = cfg_u64_vec(text_cfg, &["compress_ratios", "attention_compress_ratios"])
        .or_else(|| cfg_u64_vec(raw, &["compress_ratios", "attention_compress_ratios"]))
        .or_else(|| prefixed_u64_vec("attention.compress_ratios"));
    if !has_explicit_layer_is_recurrent {
        if let Some(rec_arr) = prefixed_bool_vec("attention.recurrent_layers") {
            let own = usize::try_from(num_hidden_layers).unwrap_or(rec_arr.len());
            let rec: Vec<Json> = rec_arr.into_iter().take(own).map(Json::Bool).collect();
            if !rec.is_empty() && rec.len() == own {
                out.insert("layer_is_recurrent".into(), Json::Array(rec));
            }
        }
    }
    let compress_kpool = compress_ratios.as_ref().and_then(|arr| {
        if !has_explicit_layer_is_recurrent && !out.contains_key("layer_is_recurrent") {
            let own = usize::try_from(num_hidden_layers).unwrap_or(arr.len());
            let rec: Vec<Json> = arr.iter().take(own).map(|&r| Json::Bool(r == 0)).collect();
            if !rec.is_empty() && rec.len() == own {
                out.insert("layer_is_recurrent".into(), Json::Array(rec));
            }
        }
        arr.iter().copied().find(|&r| r > 0)
    });

    let qsa_src = text_cfg
        .get("qsa")
        .or_else(|| raw.get("qsa"))
        .and_then(Json::as_object);
    let has_hf_flat_qsa = [
        "qsa_kpool",
        "indexer_pool_size",
        "indexer_head_dim",
        "qsa_indexer_dim",
        "indexer_num_heads",
        "qsa_indexer_heads",
        "sparse_attention_top_k",
        "qsa_top_k_tokens",
        "indexer_rotary_dim",
        "qsa_rotary_dim",
    ]
    .iter()
    .any(|k| has_non_null(k));
    let has_gguf_qsa = compress_kpool.is_some()
        || prefixed_has("attention.indexer.head_count")
        || prefixed_has("attention.indexer.key_length")
        || prefixed_has("attention.indexer.top_k")
        || prefixed_has("attention.indexer.rotary_dim")
        || prefixed_has("qsa.pool_size");

    if let Some(qsa_obj) = qsa_src {
        let mut qsa = Config::new();
        qsa.insert(
            "indexer_heads".into(),
            json!(cfg_u64(qsa_obj, &["indexer_heads"]).unwrap_or(4)),
        );
        qsa.insert(
            "indexer_dim".into(),
            json!(cfg_u64(qsa_obj, &["indexer_dim"]).unwrap_or(128)),
        );
        qsa.insert(
            "kpool".into(),
            json!(cfg_u64(qsa_obj, &["kpool"]).or(compress_kpool).unwrap_or(4)),
        );
        qsa.insert(
            "top_k_tokens".into(),
            json!(cfg_u64(qsa_obj, &["top_k_tokens"]).unwrap_or(2048)),
        );
        qsa.insert(
            "rotary_dim".into(),
            json!(cfg_u64(qsa_obj, &["rotary_dim"]).unwrap_or(64)),
        );
        out.insert("qsa".into(), Json::Object(qsa));
    } else if has_hf_flat_qsa || has_gguf_qsa {
        let flat_u64 = |keys: &[&str]| cfg_u64(text_cfg, keys).or_else(|| cfg_u64(raw, keys));
        let mut qsa = Config::new();
        qsa.insert(
            "indexer_heads".into(),
            json!(
                flat_u64(&["indexer_num_heads", "qsa_indexer_heads"])
                    .or_else(|| prefixed_u64("attention.indexer.head_count"))
                    .unwrap_or(4)
            ),
        );
        qsa.insert(
            "indexer_dim".into(),
            json!(
                flat_u64(&["indexer_head_dim", "qsa_indexer_dim"])
                    .or_else(|| prefixed_u64("attention.indexer.key_length"))
                    .unwrap_or(128)
            ),
        );
        qsa.insert(
            "kpool".into(),
            json!(
                flat_u64(&["qsa_kpool", "indexer_pool_size"])
                    .or(compress_kpool)
                    .or_else(|| prefixed_u64("qsa.pool_size"))
                    .unwrap_or(4)
            ),
        );
        qsa.insert(
            "top_k_tokens".into(),
            json!(
                flat_u64(&["sparse_attention_top_k", "qsa_top_k_tokens"])
                    .or_else(|| prefixed_u64("attention.indexer.top_k"))
                    .unwrap_or(2048)
            ),
        );
        qsa.insert(
            "rotary_dim".into(),
            json!(
                flat_u64(&["indexer_rotary_dim", "qsa_rotary_dim"])
                    .or_else(|| prefixed_u64("attention.indexer.rotary_dim"))
                    .or_else(|| prefixed_u64("rope.dimension_count"))
                    .unwrap_or(64)
            ),
        );
        out.insert("qsa".into(), Json::Object(qsa));
    }

    // Qwen4 Per-Layer Embedding (`ple` nested object, flat HF `ple_*`, or GGUF `<arch>.ple.*`).
    let ple_src = text_cfg
        .get("ple")
        .or_else(|| raw.get("ple"))
        .and_then(Json::as_object);
    let has_hf_flat_ple = [
        "ple_layer_ids",
        "ple_ngram_size",
        "ple_heads_per_ngram",
        "ple_embd_dim",
        "ple_conv_kernel",
        "ple_dilation",
        "ple_layer_multipliers",
        "ple_head_offsets",
        "ple_head_vocab_sizes",
    ]
    .iter()
    .any(|k| has_non_null(k));
    let has_gguf_ple = prefixed_has("ple.layers")
        || prefixed_has("ple.ngram_size")
        || prefixed_has("ple.layer_multipliers")
        || prefixed_has("ple.head_offsets")
        || prefixed_has("ple.head_vocab_sizes");

    if let Some(ple_obj) = ple_src {
        let raw_layers = cfg_u64_vec(ple_obj, &["layers"]);
        let layer_multipliers = cfg_u64_vec(ple_obj, &["layer_multipliers"]).unwrap_or_default();
        let head_offsets = cfg_u64_vec(ple_obj, &["head_offsets"]).unwrap_or_default();
        let head_vocab_sizes = cfg_u64_vec(ple_obj, &["head_vocab_sizes"]).unwrap_or_default();
        let has_real_ple = raw_layers.as_ref().is_some_and(|l| !l.is_empty())
            || !layer_multipliers.is_empty()
            || !head_offsets.is_empty()
            || !head_vocab_sizes.is_empty();
        if has_real_ple {
            let layers = raw_layers.unwrap_or_else(|| vec![1]);
            let mut ple = Config::new();
            ple.insert("layers".into(), json!(layers));
            ple.insert(
                "ngram_size".into(),
                json!(cfg_u64(ple_obj, &["ngram_size"]).unwrap_or(3)),
            );
            ple.insert(
                "heads_per_ngram".into(),
                json!(cfg_u64(ple_obj, &["heads_per_ngram"]).unwrap_or(8)),
            );
            ple.insert(
                "embd_dim".into(),
                json!(cfg_u64(ple_obj, &["embd_dim"]).unwrap_or(128)),
            );
            ple.insert(
                "conv_kernel".into(),
                json!(cfg_u64(ple_obj, &["conv_kernel"]).unwrap_or(4)),
            );
            if let Some(d) = cfg_u64(ple_obj, &["dilation"]) {
                ple.insert("dilation".into(), json!(d));
            }
            ple.insert(
                "eos_token_id".into(),
                json!(
                    cfg_u64_or_first(ple_obj, &["eos_token_id"])
                        .or_else(|| prefixed_u64("ple.eos_token_id"))
                        .or_else(|| cfg_u64_or_first(text_cfg, &["eos_token_id"]))
                        .or_else(|| cfg_u64_or_first(raw, &["eos_token_id"]))
                        .unwrap_or(248_044)
                ),
            );
            if let Some(img) = cfg_u64(ple_obj, &["image_token_id"]) {
                ple.insert("image_token_id".into(), json!(img));
            }
            ple.insert("layer_multipliers".into(), json!(layer_multipliers));
            ple.insert("head_offsets".into(), json!(head_offsets));
            ple.insert("head_vocab_sizes".into(), json!(head_vocab_sizes));
            out.insert("ple".into(), Json::Object(ple));
        }
    } else if has_hf_flat_ple || has_gguf_ple {
        let flat_u64 = |keys: &[&str]| cfg_u64(text_cfg, keys).or_else(|| cfg_u64(raw, keys));
        let flat_vec =
            |keys: &[&str]| cfg_u64_vec(text_cfg, keys).or_else(|| cfg_u64_vec(raw, keys));
        let raw_layers =
            flat_vec(&["ple_layer_ids"]).or_else(|| prefixed_u64_vec("ple.layers"));
        let layer_multipliers = flat_vec(&["ple_layer_multipliers"])
            .or_else(|| prefixed_u64_vec("ple.layer_multipliers"))
            .unwrap_or_default();
        let head_offsets = flat_vec(&["ple_head_offsets"])
            .or_else(|| prefixed_u64_vec("ple.head_offsets"))
            .unwrap_or_default();
        let head_vocab_sizes = flat_vec(&["ple_head_vocab_sizes"])
            .or_else(|| prefixed_u64_vec("ple.head_vocab_sizes"))
            .unwrap_or_default();
        let has_real_ple = raw_layers.as_ref().is_some_and(|l| !l.is_empty())
            || !layer_multipliers.is_empty()
            || !head_offsets.is_empty()
            || !head_vocab_sizes.is_empty();
        if has_real_ple {
            let layers = raw_layers.unwrap_or_else(|| vec![1]);
            let mut ple = Config::new();
            ple.insert("layers".into(), json!(layers));
            ple.insert(
                "ngram_size".into(),
                json!(
                    flat_u64(&["ple_ngram_size"])
                        .or_else(|| prefixed_u64("ple.ngram_size"))
                        .unwrap_or(3)
                ),
            );
            ple.insert(
                "heads_per_ngram".into(),
                json!(
                    flat_u64(&["ple_heads_per_ngram"])
                        .or_else(|| prefixed_u64("ple.heads_per_ngram"))
                        .unwrap_or(8)
                ),
            );
            ple.insert(
                "embd_dim".into(),
                json!(
                    flat_u64(&["ple_embd_dim"])
                        .or_else(|| prefixed_u64("embedding_length_per_layer_input"))
                        .or_else(|| prefixed_u64("ple.embd_dim"))
                        .unwrap_or(128)
                ),
            );
            ple.insert(
                "conv_kernel".into(),
                json!(
                    flat_u64(&["ple_conv_kernel"])
                        .or_else(|| prefixed_u64("ple.conv_kernel"))
                        .unwrap_or(4)
                ),
            );
            if let Some(d) = flat_u64(&["ple_dilation"]).or_else(|| prefixed_u64("ple.dilation")) {
                ple.insert("dilation".into(), json!(d));
            }
            ple.insert(
                "eos_token_id".into(),
                json!(
                    flat_u64(&["ple_eos_token_id"])
                        .or_else(|| prefixed_u64("ple.eos_token_id"))
                        .or_else(|| cfg_u64_or_first(text_cfg, &["eos_token_id"]))
                        .or_else(|| cfg_u64_or_first(raw, &["eos_token_id"]))
                        .or_else(|| {
                            (!has_hf_flat_ple)
                                .then(|| raw.get("tokenizer.ggml.eos_token_id").and_then(json_u64))
                                .flatten()
                        })
                        .unwrap_or(248_044)
                ),
            );
            let img = if has_hf_flat_ple {
                flat_u64(&["ple_image_token_id", "image_token_id"])
            } else {
                prefixed_u64("ple.image_token_id")
            };
            if let Some(img) = img {
                ple.insert("image_token_id".into(), json!(img));
            }
            ple.insert("layer_multipliers".into(), json!(layer_multipliers));
            ple.insert("head_offsets".into(), json!(head_offsets));
            ple.insert("head_vocab_sizes".into(), json!(head_vocab_sizes));
            out.insert("ple".into(), Json::Object(ple));
        }
    }

    // MTP draft head settings (`has_mtp_draft` / `mtp_num_hidden_layers` / `nextn_predict_layers`).
    let explicit_has_mtp = text_cfg
        .get("has_mtp_draft")
        .or_else(|| raw.get("has_mtp_draft"))
        .and_then(Json::as_bool);
    let declared_mtp_layers = hf_mtp_layers.or(mtp_layers);
    if let Some(v) = declared_mtp_layers {
        out.insert("mtp_num_hidden_layers".into(), json!(v));
    }
    let has_mtp_tensors = (shapes
        .contains_key(&format!("blk.{num_hidden_layers}.nextn.enorm.weight"))
        && shapes.contains_key(&format!("blk.{num_hidden_layers}.nextn.eh_proj.weight")))
        || (shapes.contains_key("mtp.enorm.weight") && shapes.contains_key("mtp.eh_proj.weight"));
    if let Some(flag) = explicit_has_mtp {
        out.insert("has_mtp_draft".into(), json!(flag));
    } else if let Some(n) = declared_mtp_layers {
        if n > 0 {
            out.insert("has_mtp_draft".into(), json!(true));
        }
    } else if has_mtp_tensors {
        out.insert("has_mtp_draft".into(), json!(true));
    }

    if has_explicit_layer_is_recurrent {
        if let Some(v) = text_cfg
            .get("layer_is_recurrent")
            .or_else(|| raw.get("layer_is_recurrent"))
        {
            out.insert("layer_is_recurrent".into(), v.clone());
        }
    }
    for passthrough in [
        "layer_types",
        "mrope_sections",
        "norm_topk_prob",
        "rope_parameters",
        "bos_token_id",
        "eos_token_id",
        "pad_token_id",
        "image_token_id",
        "video_token_id",
        "vision_start_token_id",
        "vision_end_token_id",
    ] {
        if !out.contains_key(passthrough) {
            if let Some(v) = text_cfg.get(passthrough).or_else(|| raw.get(passthrough)) {
                out.insert(passthrough.into(), v.clone());
            }
        }
    }
    if !out.contains_key("eos_token_id") {
        if let Some(eos) = raw.get("tokenizer.ggml.eos_token_id").and_then(json_u64) {
            out.insert("eos_token_id".into(), json!(eos));
        }
    }
    if let Some(vis) = raw.get("vision_config") {
        out.insert("vision_config".into(), vis.clone());
    }
    if let Some(rope_scaling) = text_cfg.get("rope_scaling") {
        out.insert("rope_scaling".into(), rope_scaling.clone());
    } else if !gguf_arch.is_empty() {
        if let Some(sections) = raw.get(&format!("{gguf_arch}.rope.dimension_sections")) {
            out.insert("rope_scaling".into(), json!({ "mrope_section": sections }));
        }
    }

    if arch == COZY_ARCH_QWEN4_LM {
        validate_qwen4_weights_against_config(&comp.name, &shapes, &out, num_hidden_layers)?;
    }
    Ok(out)
}

pub(super) fn synth_qwen3_vl_vision_config(comp: &Component, effective_cfg: &Config) -> Config {
    let mut out = effective_cfg.clone();
    let shapes: BTreeMap<String, Vec<u64>> = comp
        .tensors
        .iter()
        .map(|t| (normalize_key_for_arch(COZY_ARCH_QWEN3_VL_VISION, &t.key), t.shape.clone()))
        .collect();
    if let Some(d) = count_indexed(&shapes, "v.blk.") {
        out.entry("depth").or_insert_with(|| json!(d));
    }
    if let Some(s) = shapes.get("v.post_ln.weight").filter(|s| s.len() == 1) {
        out.entry("hidden_size")
            .or_insert_with(|| json!(s[0]));
    }
    out
}

pub(super) fn synth_lora_config(comp: &Component) -> Config {
    let mut out = comp.config.clone();
    let mut rank: Option<u64> = cfg_u64(&comp.config, &["r"]);
    let mut use_dora = comp
        .config
        .get("use_dora")
        .and_then(Json::as_bool)
        .unwrap_or(false);
    let mut targets: BTreeSet<String> = BTreeSet::new();
    for t in &comp.tensors {
        let norm = normalize_key_for_arch(COZY_ARCH_LORA, &t.key);
        if let Some(module) = norm.strip_suffix(".lora_A.weight") {
            if rank.is_none() && t.shape.len() >= 2 {
                rank = Some(t.shape[0]);
            }
            if let Some(leaf) = module.rsplit('.').next() {
                targets.insert(leaf.to_owned());
            }
        }
        if norm.ends_with(".lora_magnitude_vector") {
            use_dora = true;
        }
    }
    out.insert("peft_type".into(), json!("LORA"));
    // An adapter of whole changes has no rank.
    if let Some(r) = rank {
        out.insert("r".into(), json!(r));
        // Not made up: ranks differ, and a module without an α takes its own rank.
        if let Some(alpha) = cfg_f64(&comp.config, &["lora_alpha"]) {
            out.insert("lora_alpha".into(), json!(alpha));
        }
    }
    out.insert("use_dora".into(), json!(use_dora));
    if !out.contains_key("target_modules") {
        out.insert(
            "target_modules".into(),
            json!(targets.into_iter().collect::<Vec<_>>()),
        );
    }
    out
}

pub(super) fn synth_autoencoder_kl_config(comp: &Component) -> Config {
    let shapes = shape_map(comp);
    let mut out = comp.config.clone();
    if let Some(s) = shapes.get("encoder.conv_in.weight").filter(|s| s.len() >= 2) {
        out.insert("in_channels".into(), json!(s[1]));
    }
    if let Some(s) = shapes.get("decoder.conv_out.weight").filter(|s| s.len() >= 2) {
        out.insert("out_channels".into(), json!(s[0]));
    }
    if let Some(s) = shapes.get("decoder.conv_in.weight").filter(|s| s.len() >= 2) {
        out.insert("latent_channels".into(), json!(s[1]));
    }
    let mut enc_down_ch: BTreeMap<usize, u64> = BTreeMap::new();
    let mut dec_up_ch: BTreeMap<usize, u64> = BTreeMap::new();
    for (key, shape) in &shapes {
        if shape.len() != 4 {
            continue;
        }
        if let Some(rest) = key.strip_prefix("encoder.down_blocks.") {
            if let Some((stage_s, tail)) = rest.split_once(".resnets.0.") {
                if tail == "conv1.weight" {
                    if let Ok(stage) = stage_s.parse::<usize>() {
                        enc_down_ch.insert(stage, shape[0]);
                    }
                }
            }
        } else if let Some(rest) = key.strip_prefix("decoder.up_blocks.") {
            if let Some((stage_s, tail)) = rest.split_once(".resnets.0.") {
                if tail == "conv1.weight" {
                    if let Ok(stage) = stage_s.parse::<usize>() {
                        dec_up_ch.insert(stage, shape[0]);
                    }
                }
            }
        }
    }
    let has_enc_blocks = !enc_down_ch.is_empty();
    if has_enc_blocks {
        let enc: Vec<u64> = enc_down_ch.into_values().collect();
        out.insert("block_out_channels".into(), json!(enc));
    }
    if !dec_up_ch.is_empty() {
        let dec: Vec<u64> = dec_up_ch.into_values().rev().collect();
        if !has_enc_blocks || out.get("block_out_channels") != Some(&json!(dec)) {
            out.insert("decoder_block_out_channels".into(), json!(dec));
        } else {
            out.remove("decoder_block_out_channels");
        }
        if !has_enc_blocks && !out.contains_key("block_out_channels") {
            out.insert("block_out_channels".into(), json!(dec));
        }
    }
    let has_bn = shapes.contains_key("bn.running_mean") || shapes.contains_key("bn.running_var");
    out.insert("has_batch_norm".into(), json!(has_bn));
    let has_quant_conv = shapes.contains_key("quant_conv.weight");
    out.insert("has_quant_conv".into(), json!(has_quant_conv));
    let has_post_quant_conv = shapes.contains_key("post_quant_conv.weight");
    out.insert("has_post_quant_conv".into(), json!(has_post_quant_conv));
    out
}

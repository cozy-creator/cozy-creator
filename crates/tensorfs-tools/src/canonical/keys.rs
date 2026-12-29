//! Canonical tensor names, the tensors a checkpoint drops, and the group each one is packed in.

use super::*;
use crate::format::layout::{self, GROUP_STAGE_ADALN, GROUP_STAGE_DECODER, GROUP_STAGE_ENCODER};
use crate::format::{GroupKind, GROUP_PINNED_SHARED, GROUP_STAGE_ONLY_BASE};

pub(crate) fn strip_wrapper_prefixes(raw: &str) -> String {
    let mut s = raw;
    loop {
        if let Some(rest) = s.strip_prefix("base_model.model.") {
            s = rest;
        } else if let Some(rest) = s.strip_prefix("diffusion_model.") {
            s = rest;
        } else if let Some(rest) = s.strip_prefix("fl2va_turbo.") {
            s = rest;
        } else if let Some(rest) = s.strip_prefix("fl2va_regenerate.") {
            s = rest;
        } else if let Some(rest) = s.strip_prefix("model.") {
            s = rest;
        } else {
            break;
        }
    }
    s.replace(".base_layer.", ".")
}

/// Normalize a tensor key into its single canonical `cozytensors/2` key for `arch`.
pub(crate) fn normalize_key_for_arch(arch: &str, raw: &str) -> String {
    match detect::without_experts(arch) {
        COZY_ARCH_QWEN3_LM
        | COZY_ARCH_QWEN3_VL_LM
        | COZY_ARCH_QWEN3_VL_VISION
        | COZY_ARCH_QWEN3_5_LM
        | COZY_ARCH_QWEN4_LM => canonicalize_llm_key(raw),
        COZY_ARCH_LORA => {
            let mut key = strip_wrapper_prefixes(raw);
            if let Some(stem) = key
                .strip_suffix(".lora_down.weight")
                .or_else(|| key.strip_suffix(".lora_down"))
            {
                key = format!("{stem}.lora_A.weight");
            } else if let Some(stem) = key
                .strip_suffix(".lora_up.weight")
                .or_else(|| key.strip_suffix(".lora_up"))
            {
                key = format!("{stem}.lora_B.weight");
            } else if let Some(stem) = key.strip_suffix(".lora_A") {
                key = format!("{stem}.lora_A.weight");
            } else if let Some(stem) = key.strip_suffix(".lora_B") {
                key = format!("{stem}.lora_B.weight");
            } else if let Some(stem) = key.strip_suffix(".dora_scale") {
                key = format!("{stem}.lora_magnitude_vector");
            }
            key
        }
        // Their loaders read upstream's own names, `model.` included.
        COZY_ARCH_HIDREAM_O1 | COZY_ARCH_HUNYUAN_IMAGE_3 => raw.to_owned(),
        _ if !ours(arch) => raw.to_owned(),
        _ => strip_wrapper_prefixes(raw),
    }
}

/// Map HF or GGUF LLM/VLM keys into ONE canonical Cozy/GGUF namespace (`token_embd`, `blk.{i}.*`,
/// `output_norm`, `output`, `v.*`, `mm.*`, `mtp.*`), retiring runtime `hf_llm_to_gguf_key`.
pub(crate) fn canonicalize_llm_key(raw: &str) -> String {
    if raw == "v.patch_embd.weight.1" {
        return "v.patch_embd.1.weight".to_owned();
    }
    if raw == "v.patch_embd.weight.0" {
        return "v.patch_embd.0.weight".to_owned();
    }
    let (stem, suffix) = split_weight_suffix(raw);
    let mut core = stem;
    loop {
        if let Some(r) = core.strip_prefix("text_encoder.") {
            core = r;
        } else if let Some(r) = core.strip_prefix("language_model.") {
            core = r;
        } else if let Some(r) = core.strip_prefix("model.") {
            core = r;
        } else {
            break;
        }
    }

    if let Some(vis) = core.strip_prefix("visual.") {
        let mapped = match vis {
            "patch_embed.proj" => Some("v.patch_embd".to_owned()),
            "pos_embed" => Some("v.position_embd".to_owned()),
            "merger.norm" | "merger.ln_q" => Some("v.post_ln".to_owned()),
            "merger.linear_fc1" | "merger.mlp.0" => Some("mm.fc1".to_owned()),
            "merger.linear_fc2" | "merger.mlp.2" => Some("mm.fc2".to_owned()),
            _ => {
                if let Some(after_blk) = vis.strip_prefix("blocks.") {
                    after_blk.split_once('.').and_then(|(idx, sub)| {
                        if idx.is_empty() || !idx.bytes().all(|b| b.is_ascii_digit()) {
                            return None;
                        }
                        let m = match sub {
                            "norm1" => "ln1",
                            "norm2" => "ln2",
                            "attn.qkv" => "attn_qkv",
                            "attn.proj" => "attn_out",
                            "mlp.linear_fc1" | "mlp.fc1" => "ffn_up",
                            "mlp.linear_fc2" | "mlp.fc2" => "ffn_down",
                            _ => return None,
                        };
                        Some(format!("v.blk.{idx}.{m}"))
                    })
                } else if let Some(after_ds) = vis.strip_prefix("deepstack_merger_list.") {
                    after_ds.split_once('.').and_then(|(idx, sub)| {
                        if idx.is_empty() || !idx.bytes().all(|b| b.is_ascii_digit()) {
                            return None;
                        }
                        let m = match sub {
                            "norm" => "norm",
                            "linear_fc1" | "mlp.0" => "fc1",
                            "linear_fc2" | "mlp.2" => "fc2",
                            _ => return None,
                        };
                        Some(format!("v.deepstack.{idx}.{m}"))
                    })
                } else {
                    None
                }
            }
        };
        if let Some(m) = mapped {
            return format!("{m}{suffix}");
        }
    }

    if let Some(mtp) = core.strip_prefix("mtp.") {
        let mapped = match mtp {
            "pre_fc_norm_embedding" => Some("mtp.enorm"),
            "pre_fc_norm_hidden" => Some("mtp.hnorm"),
            "fc" => Some("mtp.eh_proj"),
            "norm" => Some("mtp.shared_head_norm"),
            "layers.0.input_layernorm" => Some("mtp.attn_norm"),
            "layers.0.self_attn.q_proj" => Some("mtp.attn_q"),
            "layers.0.self_attn.k_proj" => Some("mtp.attn_k"),
            "layers.0.self_attn.v_proj" => Some("mtp.attn_v"),
            "layers.0.self_attn.qkv_proj" => Some("mtp.attn_qkv"),
            "layers.0.self_attn.q_norm" => Some("mtp.attn_q_norm"),
            "layers.0.self_attn.k_norm" => Some("mtp.attn_k_norm"),
            "layers.0.self_attn.o_proj" => Some("mtp.attn_output"),
            "layers.0.post_attention_layernorm" => Some("mtp.ffn_norm"),
            "layers.0.mlp.gate_proj" => Some("mtp.ffn_gate"),
            "layers.0.mlp.up_proj" => Some("mtp.ffn_up"),
            "layers.0.mlp.down_proj" => Some("mtp.ffn_down"),
            "layers.0.mlp.gate" => Some("mtp.ffn_gate_inp"),
            "layers.0.mlp.experts.gate_proj" => Some("mtp.ffn_gate_exps"),
            "layers.0.mlp.experts.up_proj" => Some("mtp.ffn_up_exps"),
            "layers.0.mlp.experts.down_proj" => Some("mtp.ffn_down_exps"),
            "layers.0.mlp.shared_expert.gate_proj" => Some("mtp.ffn_gate_shexp"),
            "layers.0.mlp.shared_expert.up_proj" => Some("mtp.ffn_up_shexp"),
            "layers.0.mlp.shared_expert.down_proj" => Some("mtp.ffn_down_shexp"),
            "layers.0.mlp.shared_expert_gate" => Some("mtp.ffn_gate_inp_shexp"),
            _ => None,
        };
        if let Some(m) = mapped {
            return format!("{m}{suffix}");
        }
    }

    match core {
        "embed_tokens" => return format!("token_embd{suffix}"),
        "embed_tokens_per_layer" | "engram_embd" | "ple_embed" => {
            return format!("per_layer_token_embd{suffix}");
        }
        "per_layer_token_embd_scale" => return "per_layer_token_embd.scale".to_owned(),
        "norm" => return format!("output_norm{suffix}"),
        "output_hc.norm" => return format!("output_hc_norm{suffix}"),
        "output_hc.down" => return format!("output_hc_down{suffix}"),
        "output_hc.up" => return format!("output_hc_up{suffix}"),
        "lm_head" => return format!("output{suffix}"),
        _ => {}
    }

    if let Some(after_layers) = core.strip_prefix("layers.") {
        if let Some((layer_idx, sub)) = after_layers.split_once('.') {
            if !layer_idx.is_empty() && layer_idx.bytes().all(|b| b.is_ascii_digit()) {
                let mapped_sub = match sub {
                    "input_layernorm" => Some("attn_norm"),
                    "self_attn.q_proj" => Some("attn_q"),
                    "self_attn.k_proj" => Some("attn_k"),
                    "self_attn.v_proj" => Some("attn_v"),
                    "self_attn.qkv_proj" => Some("attn_qkv"),
                    "self_attn.q_norm" => Some("attn_q_norm"),
                    "self_attn.k_norm" => Some("attn_k_norm"),
                    "self_attn.o_proj" => Some("attn_output"),
                    "post_attention_layernorm" => Some("ffn_norm"),
                    "mlp.gate_proj" => Some("ffn_gate"),
                    "mlp.up_proj" => Some("ffn_up"),
                    "mlp.down_proj" => Some("ffn_down"),
                    "mlp.gate_up_proj" => Some("ffn_gate_up"),
                    "mlp.gate" => Some("ffn_gate_inp"),
                    "mlp.experts.gate_proj" => Some("ffn_gate_exps"),
                    "mlp.experts.up_proj" => Some("ffn_up_exps"),
                    "mlp.experts.down_proj" => Some("ffn_down_exps"),
                    "mlp.shared_expert.gate_proj" => Some("ffn_gate_shexp"),
                    "mlp.shared_expert.up_proj" => Some("ffn_up_shexp"),
                    "mlp.shared_expert.down_proj" => Some("ffn_down_shexp"),
                    "mlp.shared_expert_gate" => Some("ffn_gate_inp_shexp"),
                    "hc_attn.norm" => Some("hc_attn_norm"),
                    "hc_attn.down_inject" => Some("hc_attn_down_inject"),
                    "hc_attn.down" => Some("hc_attn_down"),
                    "hc_attn.inject" => Some("hc_attn_inject"),
                    "hc_attn.up" => Some("hc_attn_up"),
                    "hc_ffn.norm" => Some("hc_ffn_norm"),
                    "hc_ffn.down_inject" => Some("hc_ffn_down_inject"),
                    "hc_ffn.down" => Some("hc_ffn_down"),
                    "hc_ffn.inject" => Some("hc_ffn_inject"),
                    "hc_ffn.up" => Some("hc_ffn_up"),
                    "self_attn.indexer_q_proj" | "self_attn.indexer.q_proj" => {
                        Some("indexer.q_proj")
                    }
                    "self_attn.indexer_k_proj" | "self_attn.indexer.k_proj" => {
                        Some("indexer.k_proj")
                    }
                    "self_attn.indexer_q_norm" | "self_attn.indexer.q_norm" => {
                        Some("indexer.q_norm")
                    }
                    "self_attn.indexer_k_norm" | "self_attn.indexer.k_norm" => {
                        Some("indexer.k_norm")
                    }
                    "ple.key" => Some("ple_key"),
                    "ple.value" => Some("ple_value"),
                    "ple.norm_key" => Some("ple_norm_key"),
                    "ple.norm_query" => Some("ple_norm_query"),
                    "ple.norm_conv" => Some("ple_norm_conv"),
                    "ple.conv1d" => Some("ple_conv1d"),
                    "linear_attn.in_proj_qkv" => Some("attn_qkv"),
                    "linear_attn.in_proj_z" => Some("attn_gate"),
                    "linear_attn.in_proj_qkvz" => Some("attn_qkvz"),
                    "linear_attn.in_proj_b" => Some("ssm_beta"),
                    "linear_attn.in_proj_a" => Some("ssm_alpha"),
                    "linear_attn.in_proj_ba" => Some("ssm_ba"),
                    "linear_attn.conv1d" => Some("ssm_conv1d"),
                    "linear_attn.dt_bias" => Some("ssm_dt.bias"),
                    "linear_attn.A_log" => Some("ssm_a_log"),
                    "linear_attn.norm" => Some("ssm_norm"),
                    "linear_attn.out_proj" => Some("ssm_out"),
                    _ => None,
                };
                if let Some(m) = mapped_sub {
                    return format!("blk.{layer_idx}.{m}{suffix}");
                }
            }
        }
    }

    format!("{core}{suffix}")
}

fn split_weight_suffix(key: &str) -> (&str, &str) {
    for suffix in [
        ".weight.scale_2",
        ".weight.scale",
        ".weight",
        ".bias",
        ".scale_2",
        ".scale",
    ] {
        if let Some(stem) = key.strip_suffix(suffix) {
            return (stem, suffix);
        }
    }
    (key, "")
}

pub(crate) fn is_training_only_tensor(arch: &str, canonical_key: &str, has_decoder: bool) -> bool {
    if canonical_key.ends_with(".num_batches_tracked")
        || canonical_key.ends_with(".relative_position_index")
    {
        return true;
    }
    if arch == COZY_ARCH_BIREFNET
        && (canonical_key.starts_with("decoder.conv_ms_spvn_")
            || canonical_key.starts_with("decoder.gdt_convs_pred_"))
    {
        return true;
    }
    if has_decoder && canonical_key.starts_with("vocoder.") {
        return true;
    }
    false
}

pub(crate) fn is_depthwise_conv1d_key(key: &str) -> bool {
    key.ends_with(".ssm_conv1d.weight")
        || key.ends_with(".ple_conv1d.weight")
        || key.ends_with(".linear_attn.conv1d.weight")
}

pub(crate) fn flux3_mode_block_index(key: &str) -> Option<u32> {
    for prefix in [
        "mode_blocks.image.",
        "mode_blocks.image_cond.",
        "txt_mode_blocks.",
    ] {
        if let Some(rest) = key.strip_prefix(prefix) {
            if let Some((idx_s, _)) = rest.split_once('.') {
                if let Ok(idx) = idx_s.parse::<u32>() {
                    return Some(idx);
                }
            }
        }
    }
    None
}

pub(crate) fn assign_group_for_arch(arch: &str, canonical_key: &str, num_mode_blocks: u32) -> (u32, GroupKind) {
    if arch == COZY_ARCH_FLUX3_KLEIN_DIT {
        if let Some(idx) = flux3_mode_block_index(canonical_key) {
            return (idx + 1, GroupKind::StreamedBlock { index: idx });
        }
        if let Some(rest) = canonical_key.strip_prefix("single_transformer_blocks.") {
            if let Some((idx_s, _)) = rest.split_once('.') {
                if let Ok(idx) = idx_s.parse::<u32>() {
                    let combined = num_mode_blocks.saturating_add(idx);
                    if combined < GROUP_STAGE_ONLY_BASE - 1 {
                        return (combined + 1, GroupKind::StreamedBlock { index: combined });
                    }
                }
            }
        }
        if layout::isolation_group(canonical_key) == Some("adaln") {
            return (GROUP_STAGE_ADALN, GroupKind::StageOnly);
        }
        return (GROUP_PINNED_SHARED, GroupKind::PinnedShared);
    }

    // For Audio VAE keep encoder & decoder separated cleanly as StageOnly groups.
    if arch == COZY_ARCH_MINIMAX_H3_AUDIO_VAE {
        if canonical_key.starts_with("encoder.") {
            return (GROUP_STAGE_ENCODER, GroupKind::StageOnly);
        }
        if canonical_key.starts_with("decoder.") {
            return (GROUP_STAGE_DECODER, GroupKind::StageOnly);
        }
        return (GROUP_PINNED_SHARED, GroupKind::PinnedShared);
    }

    // Standard canonical group assignment (`default_group_for_key` covers AdaLN, lm_head, vision,
    // MTP, audio, refiner, numbered blocks, and pinned shared weights).
    layout::default_group_for_key(canonical_key)
}

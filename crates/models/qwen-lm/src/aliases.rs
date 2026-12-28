//! Qwen extension to the common Hugging Face text backbone mapping.

#![forbid(unsafe_code)]

/// Split `"{prefix}{digits}.{sub}"` into `(digits, sub)`.
fn split_indexed<'a>(s: &'a str, prefix: &str) -> Option<(&'a str, &'a str)> {
    let (idx, sub) = s.strip_prefix(prefix)?.split_once('.')?;
    (!idx.is_empty() && idx.bytes().all(|b| b.is_ascii_digit())).then_some((idx, sub))
}

/// Map Qwen vision, MTP, hybrid attention and per-layer tensors as well as shared text weights.
pub fn hf_llm_to_gguf_key(raw: &str) -> Option<String> {
    // Normalize stock `llama.cpp b13235` split 4D vision patch kernel spelling (`v.patch_embd.weight.1`
    // -> `v.patch_embd.1.weight`, `v.patch_embd.weight.0` -> `v.patch_embd.0.weight`).
    if raw == "v.patch_embd.weight.1" {
        return Some("v.patch_embd.1.weight".to_owned());
    }
    if raw == "v.patch_embd.weight.0" {
        return Some("v.patch_embd.0.weight".to_owned());
    }
    let (core, suffix) = strassen::author::hf_llm_key_parts(raw);
    // 1. Qwen3-VL vision tower (`visual.*` / `model.visual.*` / `text_encoder.model.visual.*`).
    if let Some(vis) = core.strip_prefix("visual.") {
        let mapped_stem = match vis {
            "patch_embed.proj" => "v.patch_embd".to_owned(),
            "pos_embed" => "v.position_embd".to_owned(),
            "merger.norm" | "merger.ln_q" => "v.post_ln".to_owned(),
            "merger.linear_fc1" | "merger.mlp.0" => "mm.fc1".to_owned(),
            "merger.linear_fc2" | "merger.mlp.2" => "mm.fc2".to_owned(),
            _ => {
                if let Some((idx, sub)) = split_indexed(vis, "blocks.") {
                    let mapped_sub = match sub {
                        "norm1" => "ln1",
                        "norm2" => "ln2",
                        "attn.qkv" => "attn_qkv",
                        "attn.proj" => "attn_out",
                        "mlp.linear_fc1" | "mlp.fc1" => "ffn_up",
                        "mlp.linear_fc2" | "mlp.fc2" => "ffn_down",
                        _ => return None,
                    };
                    format!("v.blk.{idx}.{mapped_sub}")
                } else if let Some((idx, sub)) = split_indexed(vis, "deepstack_merger_list.") {
                    let mapped_sub = match sub {
                        "norm" => "norm",
                        "linear_fc1" | "mlp.0" => "fc1",
                        "linear_fc2" | "mlp.2" => "fc2",
                        _ => return None,
                    };
                    format!("v.deepstack.{idx}.{mapped_sub}")
                } else {
                    return None;
                }
            }
        };
        let mapped = format!("{mapped_stem}{suffix}");
        return (mapped != raw).then_some(mapped);
    }

    // 2. Qwen3.5 NextN MTP draft head (`mtp.*`).
    if let Some(mtp) = core.strip_prefix("mtp.") {
        let mapped_stem = match mtp {
            "pre_fc_norm_embedding" => "mtp.enorm",
            "pre_fc_norm_hidden" => "mtp.hnorm",
            "fc" => "mtp.eh_proj",
            "norm" => "mtp.shared_head_norm",
            "layers.0.input_layernorm" => "mtp.attn_norm",
            "layers.0.self_attn.q_proj" => "mtp.attn_q",
            "layers.0.self_attn.k_proj" => "mtp.attn_k",
            "layers.0.self_attn.v_proj" => "mtp.attn_v",
            "layers.0.self_attn.qkv_proj" => "mtp.attn_qkv",
            "layers.0.self_attn.q_norm" => "mtp.attn_q_norm",
            "layers.0.self_attn.k_norm" => "mtp.attn_k_norm",
            "layers.0.self_attn.o_proj" => "mtp.attn_output",
            "layers.0.post_attention_layernorm" => "mtp.ffn_norm",
            "layers.0.mlp.gate_proj" => "mtp.ffn_gate",
            "layers.0.mlp.up_proj" => "mtp.ffn_up",
            "layers.0.mlp.down_proj" => "mtp.ffn_down",
            "layers.0.mlp.gate" => "mtp.ffn_gate_inp",
            "layers.0.mlp.experts.gate_proj" => "mtp.ffn_gate_exps",
            "layers.0.mlp.experts.up_proj" => "mtp.ffn_up_exps",
            "layers.0.mlp.experts.down_proj" => "mtp.ffn_down_exps",
            "layers.0.mlp.shared_expert.gate_proj" => "mtp.ffn_gate_shexp",
            "layers.0.mlp.shared_expert.up_proj" => "mtp.ffn_up_shexp",
            "layers.0.mlp.shared_expert.down_proj" => "mtp.ffn_down_shexp",
            "layers.0.mlp.shared_expert_gate" => "mtp.ffn_gate_inp_shexp",
            _ => return None,
        };
        let mapped = format!("{mapped_stem}{suffix}");
        return (mapped != raw).then_some(mapped);
    }

    // 3. Text backbone (`embed_tokens`, `layers.{i}.*` including Qwen3.5 `linear_attn.*` and
    //    Qwen4Exp `hc_*`/`indexer.*`/`ple.*`/MoE, `norm`, `output_hc_*`, `lm_head`).
    let mapped_stem = match core {
        "embed_tokens_per_layer" | "engram_embd" | "ple_embed" => "per_layer_token_embd".to_owned(),
        "per_layer_token_embd_scale" => return Some("per_layer_token_embd.scale".to_owned()),
        "output_hc.norm" => "output_hc_norm".to_owned(),
        "output_hc.down" => "output_hc_down".to_owned(),
        "output_hc.up" => "output_hc_up".to_owned(),
        "output_hc_norm" | "output_hc_down" | "output_hc_up" | "per_layer_token_embd" => {
            core.to_owned()
        }
        _ => {
            if let Some((layer_idx, sub)) = split_indexed(core, "layers.") {
                let mapped_sub = match sub {
                    // Qwen4Exp Hyper-Connections (`hc_attn`, `hc_ffn`)
                    "hc_attn.norm" => "hc_attn_norm",
                    "hc_attn.down_inject" => "hc_attn_down_inject",
                    "hc_attn.down" => "hc_attn_down",
                    "hc_attn.inject" => "hc_attn_inject",
                    "hc_attn.up" => "hc_attn_up",
                    "hc_ffn.norm" => "hc_ffn_norm",
                    "hc_ffn.down_inject" => "hc_ffn_down_inject",
                    "hc_ffn.down" => "hc_ffn_down",
                    "hc_ffn.inject" => "hc_ffn_inject",
                    "hc_ffn.up" => "hc_ffn_up",
                    // Qwen4Exp QSA indexer
                    "self_attn.indexer_q_proj" | "self_attn.indexer.q_proj" => "indexer.q_proj",
                    "self_attn.indexer_k_proj" | "self_attn.indexer.k_proj" => "indexer.k_proj",
                    "self_attn.indexer_q_norm" | "self_attn.indexer.q_norm" => "indexer.q_norm",
                    "self_attn.indexer_k_norm" | "self_attn.indexer.k_norm" => "indexer.k_norm",
                    // Qwen4Exp Per-Layer Embedding (PLE)
                    "ple.key" => "ple_key",
                    "ple.value" => "ple_value",
                    "ple.norm_key" => "ple_norm_key",
                    "ple.norm_query" => "ple_norm_query",
                    "ple.norm_conv" => "ple_norm_conv",
                    "ple.conv1d" => "ple_conv1d",
                    // Qwen3.5 / Qwen4 Gated DeltaNet (`linear_attn.*`)
                    "linear_attn.in_proj_qkv" => "attn_qkv",
                    "linear_attn.in_proj_z" => "attn_gate",
                    "linear_attn.in_proj_qkvz" => "attn_qkvz",
                    "linear_attn.in_proj_b" => "ssm_beta",
                    "linear_attn.in_proj_a" => "ssm_alpha",
                    "linear_attn.in_proj_ba" => "ssm_ba",
                    "linear_attn.conv1d" => "ssm_conv1d",
                    "linear_attn.dt_bias" => "ssm_dt.bias",
                    "linear_attn.A_log" => "ssm_a_log",
                    "linear_attn.norm" => "ssm_norm",
                    "linear_attn.out_proj" => "ssm_out",
                    _ => return strassen::author::hf_llm_to_gguf_key(raw),
                };
                format!("blk.{layer_idx}.{mapped_sub}")
            } else {
                return strassen::author::hf_llm_to_gguf_key(raw);
            }
        }
    };
    let mapped = format!("{mapped_stem}{suffix}");
    (mapped != raw).then_some(mapped)
}

#[test]
fn maps_qwen_vision_hybrid_and_mtp_tensors() {
    // Qwen3-VL vision tower aliases (`visual.*` / `model.visual.*`).
    assert_eq!(
        hf_llm_to_gguf_key("visual.blocks.0.attn.qkv.weight").as_deref(),
        Some("v.blk.0.attn_qkv.weight")
    );
    assert_eq!(
        hf_llm_to_gguf_key("model.visual.patch_embed.proj.weight").as_deref(),
        Some("v.patch_embd.weight")
    );
    assert_eq!(
        hf_llm_to_gguf_key("v.patch_embd.weight.0").as_deref(),
        Some("v.patch_embd.0.weight")
    );
    assert_eq!(
        hf_llm_to_gguf_key("v.patch_embd.weight.1").as_deref(),
        Some("v.patch_embd.1.weight")
    );
    assert_eq!(
        hf_llm_to_gguf_key("model.visual.pos_embed.weight").as_deref(),
        Some("v.position_embd.weight")
    );
    assert_eq!(
        hf_llm_to_gguf_key("model.visual.merger.norm.bias").as_deref(),
        Some("v.post_ln.bias")
    );
    assert_eq!(
        hf_llm_to_gguf_key("model.visual.deepstack_merger_list.1.linear_fc2.weight").as_deref(),
        Some("v.deepstack.1.fc2.weight")
    );
    // Qwen3.5 hybrid GDN & MTP aliases.
    assert_eq!(
        hf_llm_to_gguf_key("model.language_model.layers.0.linear_attn.in_proj_qkv.weight")
            .as_deref(),
        Some("blk.0.attn_qkv.weight")
    );
    assert_eq!(
        hf_llm_to_gguf_key("model.language_model.layers.0.linear_attn.A_log").as_deref(),
        Some("blk.0.ssm_a_log")
    );
    assert_eq!(
        hf_llm_to_gguf_key("model.language_model.layers.0.linear_attn.dt_bias").as_deref(),
        Some("blk.0.ssm_dt.bias")
    );
    assert_eq!(
        hf_llm_to_gguf_key("mtp.pre_fc_norm_embedding.weight").as_deref(),
        Some("mtp.enorm.weight")
    );
    assert_eq!(
        hf_llm_to_gguf_key("mtp.layers.0.self_attn.q_proj.weight").as_deref(),
        Some("mtp.attn_q.weight")
    );

    assert_eq!(
        hf_llm_to_gguf_key("model.layers.5.ple.key.weight").as_deref(),
        Some("blk.5.ple_key.weight")
    );
    assert_eq!(
        hf_llm_to_gguf_key("model.layers.3.self_attn.q_proj.weight").as_deref(),
        Some("blk.3.attn_q.weight")
    );
}

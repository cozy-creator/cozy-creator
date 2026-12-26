use std::collections::BTreeMap;

use serde_json::json;

use super::config::*;
use super::keys::normalize_key_for_arch;
use super::*;
use crate::format::{Body, ClassRef, Dtype, Location, Metadata, Tensor};

fn detected(comp: &Component, siblings: &[Component]) -> Option<&'static str> {
    detect::detect(comp, &comp.config, siblings, &Metadata::new())
}

#[test]
fn hf_qwen3_vl_bare_loras_and_companion_models_are_recognized() {
    let make_tensor = |key: &str, shape: Vec<u64>| Tensor {
        key: key.into(),
        dtype: Dtype::BF16,
        shape,
        body: Body::Data(Location {
            chunk: 0,
            offset: 0,
            length: 0,
        }),
    };

    // 1. HF Qwen3-VL multimodal (`model.visual.*` + `model.language_model.layers.0.*`)
    //    MUST classify as `cozy.qwen3_vl.lm/1` (NOT `cozy.qwen3_vl.vision/1`).
    let qwen3_vl = Component {
        name: "text_encoder".into(),
        class: ClassRef::new("transformers", "4.57.0", "Qwen3VLForConditionalGeneration"),
        config: Config::from_iter([("model_type".into(), json!("qwen3_vl"))]),
        tensors: vec![
            make_tensor("model.visual.patch_embed.proj.weight", vec![128, 3, 2, 14, 14]),
            make_tensor("model.language_model.embed_tokens.weight", vec![1000, 128]),
            make_tensor("model.language_model.layers.0.self_attn.q_proj.weight", vec![128, 128]),
        ],
        assets: BTreeMap::new(),
        config_file: None,
    };
    assert_eq!(
        detected(&qwen3_vl, &[]),
        Some(COZY_ARCH_QWEN3_VL_LM)
    );
    let qwen3_vl_cfg = synth_qwen_lm_config(COZY_ARCH_QWEN3_VL_LM, &qwen3_vl, &qwen3_vl.config).unwrap();
    assert_eq!(qwen3_vl_cfg.get("model_type"), Some(&json!("qwen3_vl")));

    // 2. Bare `.lora_down` / `.lora_up` (H3 Turbo / Open-H3-Regenerate-2K)
    let h3_turbo = Component {
        name: "fl2va_turbo".into(),
        class: ClassRef::default(),
        config: Config::new(),
        tensors: vec![
            make_tensor("token_refiner.refiner_blocks.0.attn.to_q.lora_down", vec![16, 128]),
            make_tensor("token_refiner.refiner_blocks.0.attn.to_q.lora_up", vec![128, 16]),
        ],
        assets: BTreeMap::new(),
        config_file: None,
    };
    assert_eq!(
        detected(&h3_turbo, &[]),
        Some(COZY_ARCH_LORA)
    );
    assert_eq!(
        normalize_key_for_arch(COZY_ARCH_LORA, "token_refiner.refiner_blocks.0.attn.to_q.lora_down"),
        "token_refiner.refiner_blocks.0.attn.to_q.lora_A.weight"
    );

    // 3. Standalone H3 `vae_encoder` (`minimax-h3-image@0.1.1`)
    let h3_enc = Component {
        name: "vae_encoder".into(),
        class: ClassRef::default(),
        config: Config::new(),
        tensors: vec![
            make_tensor("encoder.conv_in.weight", vec![128, 3, 3, 3, 3]),
            make_tensor("encoder.down_blocks.0.resnets.0.norm1.weight", vec![128]),
            make_tensor("encoder.down_blocks.0.resnets.0.conv1.weight", vec![128, 128, 3, 3, 3]),
            make_tensor("quant_conv.weight", vec![32, 32, 1, 1, 1]),
        ],
        assets: BTreeMap::new(),
        config_file: None,
    };
    assert_eq!(
        detected(&h3_enc, &[]),
        Some(COZY_ARCH_MINIMAX_H3_VAE_ENCODER)
    );

    // 4. H3 `LatentResizer3D` upscaler + asset-only `model` metadata container
    let upscaler = Component {
        name: "upscaler".into(),
        class: ClassRef::default(),
        config: Config::new(),
        tensors: vec![
            make_tensor("conv_in.weight", vec![512, 24, 3, 3, 3]),
            make_tensor("embed.0.weight", vec![64, 64]),
            make_tensor("in_blocks.1.dwconv.weight", vec![512, 1, 5, 1, 1]),
        ],
        assets: BTreeMap::new(),
        config_file: None,
    };
    let meta_comp = Component {
        name: "model".into(),
        class: ClassRef::default(),
        config: Config::from_iter([("architecture".into(), json!("LatentResizer3D"))]),
        tensors: vec![],
        assets: BTreeMap::new(),
        config_file: None,
    };
    assert_eq!(
        detected(&upscaler, &[]),
        Some(COZY_ARCH_MINIMAX_H3_LATENT_UPSCALER)
    );
    assert_eq!(
        detected(&meta_comp, &[]),
        Some(COZY_ARCH_METADATA)
    );

    // RelayVSR Wan & Flash components with non-default dimensions (ensuring no silent fallback).
    let relay_wan = Component {
        name: "wan".into(),
        class: ClassRef::default(),
        config: Config::new(),
        tensors: vec![
            make_tensor("patch_embedding.weight", vec![768, 32, 1, 2, 2]),
            make_tensor("lq_proj.conv1.weight", vec![192, 768, 1, 1]),
            make_tensor("lq_proj.conv2.weight", vec![768, 192, 3, 3]),
            make_tensor("lq_proj.out_proj.weight", vec![768, 768]),
            make_tensor("prompt_embeds", vec![1, 256, 2048]),
            make_tensor("condition_embedder.time_embedder.linear_1.weight", vec![768, 128]),
            make_tensor("blocks.0.scale_shift_table", vec![1, 6, 768]),
            make_tensor("blocks.0.ffn.net.0.proj.weight", vec![3072, 768]),
            make_tensor("blocks.1.ffn.net.0.proj.weight", vec![3072, 768]),
            make_tensor("proj_out.weight", vec![128, 768]),
        ],
        assets: BTreeMap::new(),
        config_file: None,
    };
    assert_eq!(
        detected(&relay_wan, &[]),
        Some(COZY_ARCH_RELAYVSR_WAN)
    );
    let wan_cfg = synth_relayvsr_wan_config(&relay_wan, &Config::new()).unwrap();
    assert_eq!(wan_cfg.get("dim"), Some(&json!(768)));
    assert_eq!(wan_cfg.get("num_layers"), Some(&json!(2)));
    assert_eq!(wan_cfg.get("ffn_dim"), Some(&json!(3072)));
    assert_eq!(wan_cfg.get("out_channels"), Some(&json!(32)));

    let relay_flash = Component {
        name: "flash".into(),
        class: ClassRef::default(),
        config: Config::new(),
        tensors: vec![
            make_tensor("condition_encoder.projection.weight", vec![768, 32, 1, 1]),
            make_tensor("video_type_embedding", vec![1, 1, 768]),
            make_tensor("lr_encoder.layers.0.weight", vec![32, 3, 3, 3]),
            make_tensor("lr_encoder.layers.2.weight", vec![64, 32, 3, 3]),
            make_tensor("lr_encoder.layers.4.weight", vec![96, 64, 3, 3]),
            make_tensor("backbone.blocks.0.attention.key_norm.weight", vec![64]),
            make_tensor("backbone.blocks.0.attention.key.weight", vec![192, 768]),
            make_tensor("backbone.blocks.0.feed_forward.down.weight", vec![768, 2048]),
            make_tensor("backbone.blocks.1.attention.key_norm.weight", vec![64]),
            make_tensor("spatial_head.0.weight", vec![1536, 768]),
            // 3 * (4 * upscale=2)^2 = 3 * 64 = 192
            make_tensor("residual_projection.weight", vec![192, 1536]),
        ],
        assets: BTreeMap::new(),
        config_file: None,
    };
    assert_eq!(
        detected(&relay_flash, &[]),
        Some(COZY_ARCH_RELAYVSR_FLASH)
    );
    let flash_cfg = synth_relayvsr_flash_config(&relay_flash, &Config::new()).unwrap();
    assert_eq!(flash_cfg.get("dim"), Some(&json!(768)));
    assert_eq!(flash_cfg.get("depth"), Some(&json!(2)));
    assert_eq!(flash_cfg.get("heads"), Some(&json!(12)));
    assert_eq!(flash_cfg.get("kv_heads"), Some(&json!(3)));
    assert_eq!(flash_cfg.get("hidden"), Some(&json!(2048)));
    assert_eq!(flash_cfg.get("spatial_head_dim"), Some(&json!(1536)));
    assert_eq!(flash_cfg.get("upscale_factor"), Some(&json!(2)));
    assert_eq!(flash_cfg.get("encoder_channels"), Some(&json!([32, 64, 96])));

    // SeedVR2 7B DiT, VAE & Conditioning components with non-default dimensions.
    let seedvr2_dit = Component {
        name: "dit".into(),
        class: ClassRef::default(),
        config: Config::new(),
        tensors: vec![
            make_tensor("vid_in.proj.weight", vec![128, 36]),
            make_tensor("txt_in.weight", vec![128, 64]),
            make_tensor("emb_in.proj_in.weight", vec![128, 32]),
            make_tensor("emb_in.proj_out.weight", vec![768, 128]),
            make_tensor("blocks.0.attn.proj_qkv.vid.weight", vec![384, 128]),
            make_tensor("blocks.0.ada.vid.attn_shift", vec![128]),
            make_tensor("blocks.0.attn.norm_q.vid.weight", vec![64]),
            make_tensor("blocks.0.attn.rope.rope.freqs", vec![5]),
            make_tensor("blocks.0.mlp.vid.proj_in.weight", vec![256, 128]),
            make_tensor("blocks.1.mlp.vid.proj_in.weight", vec![256, 128]),
            make_tensor("vid_out.proj.weight", vec![16, 128]),
        ],
        assets: BTreeMap::new(),
        config_file: None,
    };
    assert_eq!(
        detected(&seedvr2_dit, &[]),
        Some(COZY_ARCH_SEEDVR2_DIT)
    );
    let dit_cfg = synth_seedvr2_dit_config(&seedvr2_dit, &Config::new()).unwrap();
    assert_eq!(dit_cfg.get("vid_in_channels"), Some(&json!(9)));
    assert_eq!(dit_cfg.get("vid_out_channels"), Some(&json!(4)));
    assert_eq!(dit_cfg.get("vid_dim"), Some(&json!(128)));
    assert_eq!(dit_cfg.get("txt_in_dim"), Some(&json!(64)));
    assert_eq!(dit_cfg.get("sinusoidal_dim"), Some(&json!(32)));
    assert_eq!(dit_cfg.get("emb_dim"), Some(&json!(768)));
    assert_eq!(dit_cfg.get("heads"), Some(&json!(2)));
    assert_eq!(dit_cfg.get("head_dim"), Some(&json!(64)));
    assert_eq!(dit_cfg.get("expand_ratio"), Some(&json!(2)));
    assert_eq!(dit_cfg.get("num_layers"), Some(&json!(2)));
    assert_eq!(dit_cfg.get("rope_freq_count"), Some(&json!(5)));
    assert_eq!(dit_cfg.get("patch_size"), Some(&json!([1, 2, 2])));
    assert_eq!(dit_cfg.get("window"), Some(&json!([4, 3, 3])));
    assert_eq!(dit_cfg.get("text_tokens"), Some(&json!(58)));

    let seedvr2_vae = Component {
        name: "vae".into(),
        class: ClassRef::default(),
        config: Config::new(),
        tensors: vec![
            make_tensor("encoder.conv_in.weight", vec![32, 3, 3, 3, 3]),
            make_tensor("encoder.down_blocks.0.resnets.0.conv1.weight", vec![32, 32, 3, 3, 3]),
            make_tensor("encoder.down_blocks.0.downsamplers.0.conv.weight", vec![32, 32, 1, 3, 3]),
            make_tensor("encoder.down_blocks.1.resnets.0.conv1.weight", vec![64, 32, 3, 3, 3]),
            make_tensor("encoder.down_blocks.2.resnets.0.conv1.weight", vec![128, 64, 3, 3, 3]),
            make_tensor("encoder.down_blocks.3.resnets.0.conv1.weight", vec![128, 128, 3, 3, 3]),
            make_tensor("encoder.down_blocks.0.resnets.1.conv1.weight", vec![32, 32, 3, 3, 3]),
            make_tensor("decoder.conv_in.weight", vec![128, 4, 3, 3, 3]),
            make_tensor("decoder.up_blocks.0.upsamplers.0.upscale_conv.weight", vec![512, 128, 1, 1, 1]),
            make_tensor("decoder.conv_out.weight", vec![3, 32, 3, 3, 3]),
        ],
        assets: BTreeMap::new(),
        config_file: None,
    };
    assert_eq!(
        detected(&seedvr2_vae, &[]),
        Some(COZY_ARCH_SEEDVR2_VAE)
    );
    let vae_cfg = synth_seedvr2_vae_config(&seedvr2_vae, &Config::new()).unwrap();
    assert_eq!(vae_cfg.get("in_channels"), Some(&json!(3)));
    assert_eq!(vae_cfg.get("out_channels"), Some(&json!(3)));
    assert_eq!(vae_cfg.get("latent_channels"), Some(&json!(4)));
    assert_eq!(vae_cfg.get("block_out_channels"), Some(&json!([32, 64, 128, 128])));
    assert_eq!(vae_cfg.get("layers_per_block"), Some(&json!(2)));
    assert_eq!(vae_cfg.get("norm_num_groups"), Some(&json!(32)));
    assert_eq!(vae_cfg.get("spatial_downsample_factor"), Some(&json!(8)));
    assert_eq!(vae_cfg.get("temporal_downsample_factor"), Some(&json!(4)));

    let seedvr2_cond = Component {
        name: "conditioning".into(),
        class: ClassRef::default(),
        config: Config::new(),
        tensors: vec![
            make_tensor("positive", vec![58, 5120]),
            make_tensor("negative", vec![64, 5120]),
        ],
        assets: BTreeMap::new(),
        config_file: None,
    };
    assert_eq!(
        detected(&seedvr2_cond, &[]),
        Some(COZY_ARCH_SEEDVR2_CONDITIONING)
    );
}

#[test]
fn synth_qwen4_gguf_and_hf_qwen35_configs_preserve_canonical_fields_and_gguf_flag() {
    let make_tensor = |key: &str, shape: Vec<u64>| Tensor {
        key: key.into(),
        dtype: Dtype::BF16,
        shape,
        body: Body::Data(Location {
            chunk: 0,
            offset: 0,
            length: 0,
        }),
    };

    // 1. Qwen4 GGUF KV (`qwen4exp`) must emit `cozy_gguf_canonical: true` plus full
    //    Hyper-Connections (`hc_count`, `hc_lowrank`), `layer_is_recurrent`, `qsa`, and `ple`.
    let raw_qwen4: Config = serde_json::from_str(
        r#"{
            "general.architecture": "qwen4exp",
            "qwen4exp.block_count": 4,
            "qwen4exp.embedding_length": 2048,
            "qwen4exp.attention.head_count": 16,
            "qwen4exp.attention.head_count_kv": 2,
            "qwen4exp.attention.key_length": 256,
            "qwen4exp.rope.dimension_count": 64,
            "qwen4exp.rope.freq_base": 10000000.0,
            "qwen4exp.attention.layer_norm_rms_epsilon": 1e-6,
            "qwen4exp.expert_count": 256,
            "qwen4exp.expert_used_count": 8,
            "qwen4exp.expert_feed_forward_length": 512,
            "qwen4exp.expert_shared_feed_forward_length": 512,
            "qwen4exp.hyper_connection.count": 4,
            "qwen4exp.hyper_connection.low_rank": 64,
            "qwen4exp.attention.compress_ratios": [0, 0, 0, 16],
            "qwen4exp.attention.indexer.head_count": 32,
            "qwen4exp.attention.indexer.key_length": 128,
            "qwen4exp.attention.indexer.top_k": 2048,
            "qwen4exp.attention.indexer.rotary_dim": 64,
            "qwen4exp.ple.layers": [1, 3],
            "qwen4exp.ple.ngram_size": 3,
            "qwen4exp.ple.heads_per_ngram": 8,
            "qwen4exp.embedding_length_per_layer_input": 1280,
            "qwen4exp.ple.conv_kernel": 4,
            "qwen4exp.ple.image_token_id": 248056,
            "qwen4exp.ple.layer_multipliers": [101, 203],
            "qwen4exp.ple.head_offsets": [0, 1000],
            "qwen4exp.ple.head_vocab_sizes": [1000, 1000],
            "tokenizer.ggml.eos_token_id": 248044
        }"#,
    )
    .unwrap();
    let qwen4_comp = Component {
        name: "model".into(),
        class: ClassRef::default(),
        config: Config::new(),
        tensors: vec![
            make_tensor("token_embd.weight", vec![248320, 2048]),
            make_tensor("blk.0.attn_norm.weight", vec![2048]),
        ],
        assets: BTreeMap::new(),
        config_file: None,
    };
    let q4_cfg = synth_qwen_lm_config(COZY_ARCH_QWEN4_LM, &qwen4_comp, &raw_qwen4).unwrap();
    assert_eq!(q4_cfg.get("cozy_gguf_canonical"), Some(&json!(true)));
    assert_eq!(q4_cfg.get("hc_count"), Some(&json!(4)));
    assert_eq!(q4_cfg.get("hc_lowrank"), Some(&json!(64)));
    assert_eq!(
        q4_cfg.get("layer_is_recurrent"),
        Some(&json!([true, true, true, false]))
    );
    assert_eq!(
        q4_cfg.get("qsa"),
        Some(&json!({
            "indexer_heads": 32,
            "indexer_dim": 128,
            "kpool": 16,
            "top_k_tokens": 2048,
            "rotary_dim": 64
        }))
    );
    assert_eq!(
        q4_cfg.get("ple"),
        Some(&json!({
            "layers": [1, 3],
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "embd_dim": 1280,
            "conv_kernel": 4,
            "eos_token_id": 248044,
            "image_token_id": 248056,
            "layer_multipliers": [101, 203],
            "head_offsets": [0, 1000],
            "head_vocab_sizes": [1000, 1000]
        }))
    );
    assert_eq!(q4_cfg.get("eos_token_id"), Some(&json!(248044)));

    // 1b. Qwen4 GGUF with an MTP head (`block_count = 5`, `nextn_predict_layers = 1`,
    //     5-entry `compress_ratios`) trims `layer_is_recurrent` to the 4 trunk layers (#5666).
    let mut raw_qwen4_mtp = raw_qwen4.clone();
    raw_qwen4_mtp.insert("qwen4exp.block_count".into(), json!(5));
    raw_qwen4_mtp.insert("qwen4exp.nextn_predict_layers".into(), json!(1));
    raw_qwen4_mtp.insert("qwen4exp.attention.compress_ratios".into(), json!([0, 0, 0, 16, 16]));
    let q4_mtp_cfg =
        synth_qwen_lm_config(COZY_ARCH_QWEN4_LM, &qwen4_comp, &raw_qwen4_mtp).unwrap();
    assert_eq!(q4_mtp_cfg.get("num_hidden_layers"), Some(&json!(4)));
    assert_eq!(q4_mtp_cfg.get("mtp_num_hidden_layers"), Some(&json!(1)));
    assert_eq!(q4_mtp_cfg.get("has_mtp_draft"), Some(&json!(true)));
    assert_eq!(
        q4_mtp_cfg.get("layer_is_recurrent"),
        Some(&json!([true, true, true, false]))
    );

    // 2. HF Qwen3.5 emits `cozy_gguf_canonical: false`, preserves `rope_parameters.rope_theta`
    //    (10_000_000.0 per cr-526), and re-synthesizing after tensor keys have been
    //    canonicalized to `blk.*` keeps `cozy_gguf_canonical: false` (idempotent).
    let raw_hf_qwen35: Config = serde_json::from_value(json!({
        "model_type": "qwen3_5",
        "vocab_size": 248320,
        "hidden_size": 4096,
        "num_hidden_layers": 2,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "intermediate_size": 12288,
        "rope_parameters": { "rope_theta": 10000000.0 }
    }))
    .unwrap();
    let hf_comp = Component {
        name: "model".into(),
        class: ClassRef::default(),
        config: raw_hf_qwen35.clone(),
        tensors: vec![
            make_tensor("model.embed_tokens.weight", vec![248320, 4096]),
            make_tensor("model.layers.0.input_layernorm.weight", vec![4096]),
        ],
        assets: BTreeMap::new(),
        config_file: None,
    };
    let q35_cfg =
        synth_qwen_lm_config(COZY_ARCH_QWEN3_5_LM, &hf_comp, &raw_hf_qwen35).unwrap();
    assert_eq!(q35_cfg.get("cozy_gguf_canonical"), Some(&json!(false)));
    assert_eq!(q35_cfg.get("rope_theta"), Some(&json!(10_000_000.0)));

    let canonicalized_hf_comp = Component {
        name: "model".into(),
        class: ClassRef::default(),
        config: q35_cfg.clone(),
        tensors: vec![
            make_tensor("token_embd.weight", vec![248320, 4096]),
            make_tensor("blk.0.attn_norm.weight", vec![4096]),
        ],
        assets: BTreeMap::new(),
        config_file: None,
    };
    let q35_cfg_resynth =
        synth_qwen_lm_config(COZY_ARCH_QWEN3_5_LM, &canonicalized_hf_comp, &q35_cfg).unwrap();
    assert_eq!(
        q35_cfg_resynth.get("cozy_gguf_canonical"),
        Some(&json!(false))
    );

    // 3. Pre-#5609 v2 HF checkpoint (`cozy_canonical: true`, `blk.*` keys, no
    //    `cozy_gguf_canonical`) must ALSO stay `cozy_gguf_canonical: false`, `--base`
    //    overrides on `comp.config` always win (cr-526), and flat HF Qwen4 keys
    //    (`ple_layer_ids`, `qsa_kpool`, etc.) canonicalize into nested `ple` / `qsa`.
    let mut pre5609_v2_cfg = q35_cfg.clone();
    pre5609_v2_cfg.remove("cozy_gguf_canonical");
    let pre5609_comp = Component {
        config: pre5609_v2_cfg.clone(),
        ..canonicalized_hf_comp.clone()
    };
    let pre5609_resynth =
        synth_qwen_lm_config(COZY_ARCH_QWEN3_5_LM, &pre5609_comp, &pre5609_v2_cfg).unwrap();
    assert_eq!(
        pre5609_resynth.get("cozy_gguf_canonical"),
        Some(&json!(false))
    );

    // `--base` composition overrides: HF tensors on GGUF base -> false; GGUF tensors on HF base -> true.
    let hf_on_gguf_base = Component {
        config: Config::from_iter([(GGUF_VALUES.into(), json!(false))]),
        ..qwen4_comp.clone()
    };
    assert_eq!(
        synth_qwen_lm_config(COZY_ARCH_QWEN4_LM, &hf_on_gguf_base, &raw_qwen4)
            .unwrap()
            .get(GGUF_VALUES),
        Some(&json!(false))
    );
    let gguf_on_hf_base = Component {
        config: Config::from_iter([(GGUF_VALUES.into(), json!(true))]),
        ..hf_comp.clone()
    };
    assert_eq!(
        synth_qwen_lm_config(COZY_ARCH_QWEN3_5_LM, &gguf_on_hf_base, &raw_hf_qwen35)
            .unwrap()
            .get(GGUF_VALUES),
        Some(&json!(true))
    );

    let flat_hf_qwen4: Config = serde_json::from_str(
        r#"{
            "model_type": "qwen4",
            "vocab_size": 248320,
            "hidden_size": 2048,
            "num_hidden_layers": 4,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "ple_layer_ids": [1, 3],
            "ple_layer_multipliers": [101, 203],
            "ple_head_offsets": [0, 1000],
            "ple_head_vocab_sizes": [1000, 1000],
            "qsa_kpool": 16,
            "indexer_num_heads": 32,
            "indexer_head_dim": 128,
            "sparse_attention_top_k": 2048,
            "indexer_rotary_dim": 64
        }"#,
    )
    .unwrap();
    let flat_q4_comp = Component {
        name: "model".into(),
        class: ClassRef::default(),
        config: flat_hf_qwen4.clone(),
        tensors: vec![make_tensor("model.embed_tokens.weight", vec![248320, 2048])],
        assets: BTreeMap::new(),
        config_file: None,
    };
    let flat_q4_out =
        synth_qwen_lm_config(COZY_ARCH_QWEN4_LM, &flat_q4_comp, &flat_hf_qwen4).unwrap();
    assert_eq!(flat_q4_out.get("cozy_gguf_canonical"), Some(&json!(false)));
    assert_eq!(flat_q4_out["ple"]["layers"], json!([1, 3]));
    assert_eq!(flat_q4_out["ple"]["layer_multipliers"], json!([101, 203]));
    assert_eq!(flat_q4_out["ple"]["head_offsets"], json!([0, 1000]));
    assert_eq!(flat_q4_out["ple"]["head_vocab_sizes"], json!([1000, 1000]));
    assert_eq!(
        flat_q4_out.get("qsa"),
        Some(&json!({
            "indexer_heads": 32,
            "indexer_dim": 128,
            "kpool": 16,
            "top_k_tokens": 2048,
            "rotary_dim": 64
        }))
    );
}

#[test]
fn qwen4_gguf_recurrent_layers_dense_and_sparse_indexer_enrichment() {
    let make_tensor = |key: &str, shape: Vec<u64>| Tensor {
        key: key.into(),
        dtype: Dtype::BF16,
        shape,
        body: Body::Data(Location {
            chunk: 0,
            offset: 0,
            length: 0,
        }),
    };
    let qwen4_comp = Component {
        name: "model".into(),
        class: ClassRef::default(),
        config: Config::new(),
        tensors: vec![
            make_tensor("token_embd.weight", vec![64, 16]),
            make_tensor("blk.0.hc_attn_norm.weight", vec![64]),
        ],
        assets: BTreeMap::new(),
        config_file: None,
    };

    // 1. Standalone GGUF `<arch>.attention.recurrent_layers` sets `layer_is_recurrent` without
    //    `compress_ratios` (trimming trailing MTP entries) and does NOT synthesize `qsa`.
    let dense_gguf: Config = serde_json::from_value(json!({
        "general.architecture": "qwen4exp",
        "qwen4exp.vocab_size": 64,
        "qwen4exp.embedding_length": 16,
        "qwen4exp.block_count": 5,
        "qwen4exp.nextn_predict_layers": 1,
        "qwen4exp.attention.head_count": 2,
        "qwen4exp.attention.head_count_kv": 1,
        "qwen4exp.attention.key_length": 8,
        "qwen4exp.rope.dimension_count": 4,
        "qwen4exp.rope.dimension_sections": [1, 1, 0, 0],
        "qwen4exp.expert_count": 4,
        "qwen4exp.expert_used_count": 2,
        "qwen4exp.expert_feed_forward_length": 16,
        "qwen4exp.attention.recurrent_layers": [true, false, true, false, false]
    }))
    .unwrap();
    let dense_out =
        synth_qwen_lm_config(COZY_ARCH_QWEN4_LM, &qwen4_comp, &dense_gguf).unwrap();
    assert_eq!(dense_out.get("num_hidden_layers"), Some(&json!(4)));
    assert_eq!(
        dense_out.get("layer_is_recurrent"),
        Some(&json!([true, false, true, false]))
    );
    assert!(
        !dense_out.contains_key("qsa"),
        "dense attention without compress_ratios/indexer keys must not synthesize qsa"
    );

    // 2. All-zero `compress_ratios` still defers to explicit `attention.recurrent_layers` and
    //    does NOT synthesize `qsa`.
    let mut zero_compress = dense_gguf.clone();
    zero_compress.insert(
        "qwen4exp.attention.compress_ratios".into(),
        json!([0, 0, 0, 0, 0]),
    );
    let zero_out =
        synth_qwen_lm_config(COZY_ARCH_QWEN4_LM, &qwen4_comp, &zero_compress).unwrap();
    assert_eq!(
        zero_out.get("layer_is_recurrent"),
        Some(&json!([true, false, true, false]))
    );
    assert!(
        !zero_out.contains_key("qsa"),
        "all-zero compress_ratios without indexer keys must not synthesize qsa"
    );

    // 3. Explicit sparse-indexer keys + `qsa.pool_size` synthesize `qsa` while preserving
    //    `layer_is_recurrent` and falling back `rotary_dim` to `rope.dimension_count`.
    let mut indexed = dense_gguf;
    indexed.insert("qwen4exp.attention.indexer.head_count".into(), json!(8));
    indexed.insert("qwen4exp.attention.indexer.key_length".into(), json!(64));
    indexed.insert("qwen4exp.attention.indexer.top_k".into(), json!(1024));
    indexed.insert("qwen4exp.qsa.pool_size".into(), json!(8));
    let indexed_out =
        synth_qwen_lm_config(COZY_ARCH_QWEN4_LM, &qwen4_comp, &indexed).unwrap();
    assert_eq!(
        indexed_out.get("layer_is_recurrent"),
        Some(&json!([true, false, true, false]))
    );
    assert_eq!(
        indexed_out.get("qsa"),
        Some(&json!({
            "indexer_heads": 8,
            "indexer_dim": 64,
            "kpool": 8,
            "top_k_tokens": 1024,
            "rotary_dim": 4
        }))
    );
}

#[test]
fn synth_minimax_h3_dit_and_video_vae_configs_emit_valid_canonical_defaults() {
    let make_tensor = |key: &str, shape: Vec<u64>| Tensor {
        key: key.into(),
        dtype: Dtype::BF16,
        shape,
        body: Body::Data(Location {
            chunk: 0,
            offset: 0,
            length: 0,
        }),
    };

    // MiniMax-H3 DiT defaults + AdaLN metadata preservation.
    let dit_src_cfg: Config = serde_json::from_value(json!({
        "cozy_h3": { "variant": "fl2va-turbo" },
        "table_keys": ["t_0", "t_1"],
        "adaln_tables": { "rows": 24 },
        "final_normalization": "rms"
    }))
    .unwrap();
    let dit_comp = Component {
        name: "transformer".into(),
        class: ClassRef::default(),
        config: dit_src_cfg,
        tensors: vec![
            make_tensor("transformer_blocks.0.adaln_proj.table", vec![24, 6, 5376]),
            make_tensor("norm_out.table", vec![24, 2, 5376]),
        ],
        assets: BTreeMap::new(),
        config_file: None,
    };
    let dit_cfg = synth_minimax_h3_dit_config(&dit_comp, false);
    assert_eq!(dit_cfg.get("hidden_size"), Some(&json!(5376)));
    assert_eq!(dit_cfg.get("num_attention_heads"), Some(&json!(56)));
    assert_eq!(dit_cfg.get("attention_head_dim"), Some(&json!(128)));
    assert_eq!(dit_cfg.get("ffn_dim"), Some(&json!(14336)));
    assert_eq!(dit_cfg.get("time_embed_hidden_dim"), Some(&json!(5376)));
    assert_eq!(dit_cfg.get("time_embed_dim"), Some(&json!(2688)));
    assert_eq!(dit_cfg.get("rope_freq_dim"), Some(&json!(16)));
    assert_eq!(dit_cfg.get("norm_eps"), Some(&json!(1e-5)));
    assert_eq!(dit_cfg.get("qk_norm_eps"), Some(&json!(1e-5)));
    assert_eq!(dit_cfg.get("final_norm_eps"), Some(&json!(1e-5)));
    assert_eq!(dit_cfg.get("modulation"), Some(&json!("adaln-pruned")));
    assert_eq!(
        dit_cfg.get("cozy_h3"),
        Some(&json!({ "variant": "fl2va-turbo" }))
    );
    assert_eq!(dit_cfg.get("table_keys"), Some(&json!(["t_0", "t_1"])));
    assert_eq!(dit_cfg.get("adaln_tables"), Some(&json!({ "rows": 24 })));
    assert_eq!(dit_cfg.get("final_normalization"), Some(&json!("rms")));

    // MiniMax-H3-Image (`is_image_only = true`): num_pdd_heads defaults to 6 (H3_IMAGE_STEPS),
    // and infers from `pdd_proj_out.*` when present.
    let h3_img_default = synth_minimax_h3_dit_config(&dit_comp, true);
    assert_eq!(h3_img_default.get("audio_in_channels"), Some(&json!(0)));
    assert_eq!(h3_img_default.get("num_pdd_heads"), Some(&json!(6)));
    let h3_img_6pdd = Component {
        name: "transformer".into(),
        class: ClassRef::default(),
        config: Config::new(),
        tensors: (0..6)
            .map(|i| make_tensor(&format!("pdd_proj_out.{i}.weight"), vec![96, 5376]))
            .collect(),
        assets: BTreeMap::new(),
        config_file: None,
    };
    let h3_img_inferred = synth_minimax_h3_dit_config(&h3_img_6pdd, true);
    assert_eq!(h3_img_inferred.get("num_pdd_heads"), Some(&json!(6)));

    // H3 Video VAE 3D (36L, head_dim=64, num_heads=32, rope_theta=100.0, rope_dim_ratio=0.75)
    let vae_3d = Component {
        name: "vae".into(),
        class: ClassRef::default(),
        config: Config::new(),
        tensors: vec![
            make_tensor("decoder.proj_in.weight", vec![2048, 24]),
            make_tensor("decoder.proj_out.weight", vec![3072, 2048]),
            make_tensor("post_quant_conv.weight", vec![24, 24, 1, 1, 1]),
        ],
        assets: BTreeMap::new(),
        config_file: None,
    };
    let vae_3d_cfg = synth_h3_video_vae_config(&vae_3d);
    assert_eq!(vae_3d_cfg.get("attention_head_dim"), Some(&json!(64)));
    assert_eq!(vae_3d_cfg.get("num_attention_heads"), Some(&json!(32)));
    assert_eq!(vae_3d_cfg.get("patch_size_t"), Some(&json!(4)));
    assert_eq!(vae_3d_cfg.get("num_layers"), Some(&json!(36)));
    assert_eq!(vae_3d_cfg.get("rope_theta"), Some(&json!(100.0)));
    assert_eq!(vae_3d_cfg.get("rope_dim_ratio"), Some(&json!(0.75)));
    assert_eq!(vae_3d_cfg.get("norm_eps"), Some(&json!(1e-5)));

    // H3 Image VAE 2D (24L, patch_size_t=1, 4D post_quant_conv, rope_dim_ratio=0.5)
    let vae_2d = Component {
        name: "vae".into(),
        class: ClassRef::default(),
        config: Config::new(),
        tensors: vec![
            make_tensor("decoder.proj_in.weight", vec![2048, 24]),
            make_tensor("decoder.proj_out.weight", vec![768, 2048]),
            make_tensor("post_quant_conv.weight", vec![24, 24, 1, 1]),
        ],
        assets: BTreeMap::new(),
        config_file: None,
    };
    let vae_2d_cfg = synth_h3_video_vae_config(&vae_2d);
    assert_eq!(vae_2d_cfg.get("attention_head_dim"), Some(&json!(64)));
    assert_eq!(vae_2d_cfg.get("num_attention_heads"), Some(&json!(32)));
    assert_eq!(vae_2d_cfg.get("patch_size_t"), Some(&json!(1)));
    assert_eq!(vae_2d_cfg.get("num_layers"), Some(&json!(24)));
    assert_eq!(vae_2d_cfg.get("rope_theta"), Some(&json!(100.0)));
    assert_eq!(vae_2d_cfg.get("rope_dim_ratio"), Some(&json!(0.5)));
    assert_eq!(vae_2d_cfg.get("norm_eps"), Some(&json!(1e-5)));
}

#[test]
fn synth_birefnet_and_autoencoder_kl_configs_emit_authoritative_fields() {
    let make_tensor = |key: &str, shape: Vec<u64>| Tensor {
        key: key.into(),
        dtype: Dtype::BF16,
        shape,
        body: Body::Data(Location {
            chunk: 0,
            offset: 0,
            length: 0,
        }),
    };

    // BiRefNet: out_ref=true requires ms_supervision=true; out_ref=false sets both false.
    let biref_ref = Component {
        name: "model".into(),
        class: ClassRef::default(),
        config: Config::new(),
        tensors: vec![
            make_tensor("bb.patch_embed.proj.weight", vec![192, 3, 4, 4]),
            make_tensor("decoder.gdt_convs_4.0.weight", vec![16, 64, 3, 3]),
        ],
        assets: BTreeMap::new(),
        config_file: None,
    };
    let biref_ref_cfg = synth_birefnet_config(&biref_ref);
    assert_eq!(biref_ref_cfg.get("out_ref"), Some(&json!(true)));
    assert_eq!(biref_ref_cfg.get("ms_supervision"), Some(&json!(true)));

    let biref_plain = Component {
        name: "model".into(),
        class: ClassRef::default(),
        config: Config::new(),
        tensors: vec![make_tensor("bb.patch_embed.proj.weight", vec![192, 3, 4, 4])],
        assets: BTreeMap::new(),
        config_file: None,
    };
    let biref_plain_cfg = synth_birefnet_config(&biref_plain);
    assert_eq!(biref_plain_cfg.get("out_ref"), Some(&json!(false)));
    assert_eq!(biref_plain_cfg.get("ms_supervision"), Some(&json!(false)));

    // AutoencoderKL: authoritative channel widths (overwriting stale block_out_channels),
    // asymmetric decoder blocks, and explicit true/false bn & quant flags.
    let aekl = Component {
        name: "vae".into(),
        class: ClassRef::default(),
        config: Config::from_iter([
            ("in_channels".into(), json!(99)),
            ("block_out_channels".into(), json!([999])),
        ]),
        tensors: vec![
            make_tensor("encoder.conv_in.weight", vec![128, 3, 3, 3]),
            make_tensor("encoder.down_blocks.0.resnets.0.conv1.weight", vec![128, 128, 3, 3]),
            make_tensor("encoder.down_blocks.1.resnets.0.conv1.weight", vec![256, 128, 3, 3]),
            make_tensor("decoder.conv_in.weight", vec![512, 32, 3, 3]),
            make_tensor("decoder.up_blocks.0.resnets.0.conv1.weight", vec![512, 512, 3, 3]),
            make_tensor("decoder.up_blocks.1.resnets.0.conv1.weight", vec![128, 512, 3, 3]),
            make_tensor("decoder.conv_out.weight", vec![3, 128, 3, 3]),
            make_tensor("bn.running_mean", vec![128]),
            make_tensor("post_quant_conv.weight", vec![32, 32, 1, 1]),
        ],
        assets: BTreeMap::new(),
        config_file: None,
    };
    let aekl_cfg = synth_autoencoder_kl_config(&aekl);
    assert_eq!(aekl_cfg.get("in_channels"), Some(&json!(3)));
    assert_eq!(aekl_cfg.get("out_channels"), Some(&json!(3)));
    assert_eq!(aekl_cfg.get("latent_channels"), Some(&json!(32)));
    assert_eq!(aekl_cfg.get("block_out_channels"), Some(&json!([128, 256])));
    assert_eq!(
        aekl_cfg.get("decoder_block_out_channels"),
        Some(&json!([128, 512]))
    );
    assert_eq!(aekl_cfg.get("has_batch_norm"), Some(&json!(true)));
    assert_eq!(aekl_cfg.get("has_quant_conv"), Some(&json!(false)));
    assert_eq!(aekl_cfg.get("has_post_quant_conv"), Some(&json!(true)));

    // Decoder-only AutoencoderKL without bn / quant_conv / post_quant_conv must emit
    // explicit `false` booleans (overwriting stale `true`) and `decoder_block_out_channels`.
    let dec_only = Component {
        name: "vae".into(),
        class: ClassRef::default(),
        config: Config::from_iter([
            ("has_batch_norm".into(), json!(true)),
            ("has_post_quant_conv".into(), json!(true)),
        ]),
        tensors: vec![
            make_tensor("decoder.conv_in.weight", vec![512, 4, 3, 3]),
            make_tensor("decoder.up_blocks.0.resnets.0.conv1.weight", vec![512, 512, 3, 3]),
            make_tensor("decoder.up_blocks.1.resnets.0.conv1.weight", vec![128, 512, 3, 3]),
            make_tensor("decoder.conv_out.weight", vec![3, 128, 3, 3]),
        ],
        assets: BTreeMap::new(),
        config_file: None,
    };
    let dec_only_cfg = synth_autoencoder_kl_config(&dec_only);
    assert_eq!(
        dec_only_cfg.get("decoder_block_out_channels"),
        Some(&json!([128, 512]))
    );
    assert_eq!(
        dec_only_cfg.get("block_out_channels"),
        Some(&json!([128, 512]))
    );
    assert_eq!(dec_only_cfg.get("has_batch_norm"), Some(&json!(false)));
    assert_eq!(dec_only_cfg.get("has_quant_conv"), Some(&json!(false)));
    assert_eq!(dec_only_cfg.get("has_post_quant_conv"), Some(&json!(false)));
}

#[test]
fn qwen4_hf_config_carries_ple_qsa_and_has_mtp_draft() {
    let make_tensor = |key: &str, shape: Vec<u64>| Tensor {
        key: key.into(),
        dtype: Dtype::BF16,
        shape,
        body: Body::Data(Location {
            chunk: 0,
            offset: 0,
            length: 0,
        }),
    };

    let mult = [11u64, 17, 29];
    let offsets = [0u64, 10, 20, 30];
    let vocabs = [10u64, 10, 10, 10];

    // 1. Flat HF `config.json` with `text_config`, `ple_*`, `indexer_*`, `qsa_kpool`,
    //    `sparse_attention_top_k`, and explicit `has_mtp_draft: true` (no `mtp_num_hidden_layers`).
    let hf_flat_cfg: Config = json!({
        "architectures": ["Qwen4ExpForCausalLM"],
        "model_type": "qwen4exp",
        "image_token_id": 248056,
        "text_config": {
            "vocab_size": 256,
            "hidden_size": 32,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "full_attention_interval": 4,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "linear_conv_kernel_dim": 4,
            "linear_num_key_heads": 4,
            "linear_num_value_heads": 8,
            "linear_key_head_dim": 8,
            "hc_count": 4,
            "hc_lowrank": 16,
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 32,
            "norm_topk_prob": true,
            "ple_layer_ids": [1],
            "ple_ngram_size": 3,
            "ple_heads_per_ngram": 2,
            "ple_embd_dim": 8,
            "ple_conv_kernel": 4,
            "ple_dilation": 3,
            "ple_layer_multipliers": mult,
            "ple_head_offsets": offsets,
            "ple_head_vocab_sizes": vocabs,
            "eos_token_id": [248044, 248046],
            "indexer_num_heads": 4,
            "indexer_head_dim": 16,
            "qsa_kpool": 4,
            "sparse_attention_top_k": 1024,
            "indexer_rotary_dim": 8,
            "has_mtp_draft": true
        }
    })
    .as_object()
    .unwrap()
    .clone();

    let hf_comp = Component {
        name: "model".into(),
        class: ClassRef::new("transformers", "5.0", "Qwen4ExpForCausalLM"),
        config: hf_flat_cfg,
        tensors: vec![
            make_tensor("model.language_model.embed_tokens.weight", vec![256, 32]),
            make_tensor("model.language_model.embed_tokens_per_layer.weight", vec![40, 8]),
            make_tensor("model.language_model.layers.1.ple.key.weight", vec![128, 32]),
            make_tensor("model.language_model.layers.3.self_attn.indexer.q_proj.weight", vec![64, 32]),
            make_tensor("mtp.pre_fc_norm_embedding.weight", vec![32]),
            make_tensor("mtp.fc.weight", vec![32, 64]),
            make_tensor("lm_head.weight", vec![256, 32]),
        ],
        assets: BTreeMap::new(),
        config_file: None,
    };
    assert_eq!(
        detected(&hf_comp, &[]),
        Some(COZY_ARCH_QWEN4_LM)
    );
    let out = synth_qwen_lm_config(COZY_ARCH_QWEN4_LM, &hf_comp, &hf_comp.config).unwrap();
    assert_eq!(out.get(GGUF_VALUES), Some(&json!(false)));
    assert_eq!(out.get("hc_count"), Some(&json!(4)));
    assert_eq!(out.get("hc_lowrank"), Some(&json!(16)));
    assert_eq!(out.get("has_mtp_draft"), Some(&json!(true)));
    assert_eq!(out.get("rope_theta"), Some(&json!(10_000_000.0)));
    assert_eq!(
        out.get("qsa"),
        Some(&json!({
            "indexer_heads": 4,
            "indexer_dim": 16,
            "kpool": 4,
            "top_k_tokens": 1024,
            "rotary_dim": 8
        }))
    );
    assert_eq!(
        out.get("ple"),
        Some(&json!({
            "layers": [1],
            "ngram_size": 3,
            "heads_per_ngram": 2,
            "embd_dim": 8,
            "conv_kernel": 4,
            "dilation": 3,
            "eos_token_id": 248044,
            "image_token_id": 248056,
            "layer_multipliers": mult,
            "head_offsets": offsets,
            "head_vocab_sizes": vocabs
        }))
    );

    // 2. Nested `ple`/`qsa` with explicit `has_mtp_draft: false` preserves `false` verbatim.
    let mut nested_cfg = out.clone();
    nested_cfg.insert("has_mtp_draft".into(), json!(false));
    nested_cfg.insert("mtp_num_hidden_layers".into(), json!(1));
    let out_nested =
        synth_qwen_lm_config(COZY_ARCH_QWEN4_LM, &hf_comp, &nested_cfg).unwrap();
    assert_eq!(out_nested.get("ple"), out.get("ple"));
    assert_eq!(out_nested.get("qsa"), out.get("qsa"));
    assert_eq!(out_nested.get("has_mtp_draft"), Some(&json!(false)));
}

#[test]
fn qwen4_refuses_undeclared_ple_or_indexer_weights() {
    let make_tensor = |key: &str, shape: Vec<u64>| Tensor {
        key: key.into(),
        dtype: Dtype::BF16,
        shape,
        body: Body::Data(Location {
            chunk: 0,
            offset: 0,
            length: 0,
        }),
    };

    let base_cfg: Config = json!({
        "model_type": "qwen4",
        "vocab_size": 128,
        "hidden_size": 32,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "full_attention_interval": 4,
        "hc_count": 4,
        "hc_lowrank": 16,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 32
    })
    .as_object()
    .unwrap()
    .clone();

    let mk_comp = |cfg: Config, keys: &[&str]| Component {
        name: "model".into(),
        class: ClassRef::default(),
        config: cfg,
        tensors: keys
            .iter()
            .map(|k| make_tensor(k, vec![32, 32]))
            .collect(),
        assets: BTreeMap::new(),
        config_file: None,
    };

    // 1. PLE table present without `ple` in config -> refused loudly.
    let c1 = mk_comp(
        base_cfg.clone(),
        &["token_embd.weight", "per_layer_token_embd.weight", "blk.0.hc_attn_norm.weight"],
    );
    let err = synth_qwen_lm_config(COZY_ARCH_QWEN4_LM, &c1, &c1.config)
        .unwrap_err()
        .to_string();
    assert!(err.contains("per-layer embedding") && err.contains("ple"), "got: {err}");

    // 2. PLE block weight on blk.1 while config declares only `ple.layers = [2]` -> refused loudly.
    let mut wrong_ple_layer = base_cfg.clone();
    wrong_ple_layer.insert(
        "ple".into(),
        json!({
            "layers": [2],
            "ngram_size": 3,
            "heads_per_ngram": 2,
            "embd_dim": 8,
            "conv_kernel": 4,
            "layer_multipliers": [1, 2, 3],
            "head_offsets": [0, 8, 16, 24],
            "head_vocab_sizes": [8, 8, 8, 8]
        }),
    );
    let c2 = mk_comp(
        wrong_ple_layer,
        &["token_embd.weight", "per_layer_token_embd.weight", "blk.1.ple_key.weight"],
    );
    let err = synth_qwen_lm_config(COZY_ARCH_QWEN4_LM, &c2, &c2.config)
        .unwrap_err()
        .to_string();
    assert!(err.contains("blk.1") && err.contains("ple.layers"), "got: {err}");

    // 3. PLE weights present with incomplete hash tables -> refused loudly.
    let mut incomplete_ple = base_cfg.clone();
    incomplete_ple.insert(
        "ple".into(),
        json!({
            "layers": [1],
            "ngram_size": 3,
            "heads_per_ngram": 2,
            "embd_dim": 8,
            "conv_kernel": 4
        }),
    );
    let c3 = mk_comp(
        incomplete_ple,
        &["token_embd.weight", "per_layer_token_embd.weight", "blk.1.ple_key.weight"],
    );
    let err = synth_qwen_lm_config(COZY_ARCH_QWEN4_LM, &c3, &c3.config)
        .unwrap_err()
        .to_string();
    assert!(err.contains("incomplete"), "got: {err}");

    // 4. QSA indexer tensor present without `qsa` in config -> refused loudly.
    let c4 = mk_comp(
        base_cfg.clone(),
        &["token_embd.weight", "blk.3.indexer.q_proj.weight", "blk.0.hc_attn_norm.weight"],
    );
    let err = synth_qwen_lm_config(COZY_ARCH_QWEN4_LM, &c4, &c4.config)
        .unwrap_err()
        .to_string();
    assert!(err.contains("indexer") && err.contains("qsa"), "got: {err}");

    // 5. QSA indexer tensor on layer 0 marked recurrent -> refused loudly.
    let mut recurrent_conflict = base_cfg.clone();
    recurrent_conflict.insert(
        "qsa".into(),
        json!({
            "indexer_heads": 4,
            "indexer_dim": 16,
            "kpool": 4,
            "top_k_tokens": 2048,
            "rotary_dim": 8
        }),
    );
    recurrent_conflict.insert(
        "layer_is_recurrent".into(),
        json!([true, true, true, false]),
    );
    let c5 = mk_comp(
        recurrent_conflict,
        &["token_embd.weight", "blk.0.indexer.q_proj.weight"],
    );
    let err = synth_qwen_lm_config(COZY_ARCH_QWEN4_LM, &c5, &c5.config)
        .unwrap_err()
        .to_string();
    assert!(err.contains("blk.0") && err.contains("recurrent"), "got: {err}");

    // 6. HF quantized scale companion keys (`*.weight.scale`) cannot evade PLE/indexer checks (P1-5).
    let c6_ple = mk_comp(
        base_cfg.clone(),
        &[
            "model.language_model.embed_tokens.weight",
            "model.language_model.embed_tokens_per_layer.weight.scale",
        ],
    );
    let err = synth_qwen_lm_config(COZY_ARCH_QWEN4_LM, &c6_ple, &c6_ple.config)
        .unwrap_err()
        .to_string();
    assert!(err.contains("per-layer embedding") && err.contains("ple"), "got: {err}");

    let c6_idx = mk_comp(
        base_cfg.clone(),
        &[
            "model.language_model.embed_tokens.weight",
            "model.language_model.layers.3.self_attn.indexer.q_proj.weight.scale",
        ],
    );
    let err = synth_qwen_lm_config(COZY_ARCH_QWEN4_LM, &c6_idx, &c6_idx.config)
        .unwrap_err()
        .to_string();
    assert!(err.contains("indexer") && err.contains("qsa"), "got: {err}");

    // 7. Published `@0.3.0`-style config (`general.architecture` stripped, `model_type: "qwen4exp"`,
    //    flat `ple_*`, `qwen4exp.ple.eos_token_id = 248044`, `tokenizer.ggml.eos_token_id = 248046`)
    //    must preserve `ple.eos_token_id == 248044` and NEVER corrupt it to `248046` (P0-2).
    let v030_cfg: Config = json!({
        "model_type": "qwen4exp",
        "vocab_size": 248320,
        "hidden_size": 2048,
        "num_hidden_layers": 4,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "ple_layer_ids": [1],
        "ple_ngram_size": 3,
        "ple_heads_per_ngram": 2,
        "ple_embd_dim": 128,
        "ple_conv_kernel": 4,
        "ple_layer_multipliers": [1, 2, 3],
        "ple_head_offsets": [0, 8, 16, 24],
        "ple_head_vocab_sizes": [8, 8, 8, 8],
        "qwen4exp.ple.eos_token_id": 248044,
        "tokenizer.ggml.eos_token_id": 248046,
        "qwen4exp.attention.recurrent_layers": [true, true, true, false, false],
        "layer_is_recurrent": []
    })
    .as_object()
    .unwrap()
    .clone();
    let c7 = Component {
        name: "model".into(),
        class: ClassRef::default(),
        config: v030_cfg.clone(),
        tensors: vec![
            make_tensor("token_embd.weight", vec![248320, 2048]),
            make_tensor("per_layer_token_embd.weight", vec![32, 128]),
            make_tensor("blk.1.ple_key.weight", vec![8192, 512]),
            make_tensor("blk.3.attn_q_norm.weight", vec![256]),
        ],
        assets: BTreeMap::new(),
        config_file: None,
    };
    let out_v030 = synth_qwen_lm_config(COZY_ARCH_QWEN4_LM, &c7, &v030_cfg).unwrap();
    assert_eq!(out_v030["ple"]["eos_token_id"], json!(248044));
    // Empty `layer_is_recurrent: []` did not short-circuit `qwen4exp.attention.recurrent_layers` (P1-4, P2-8).
    assert_eq!(
        out_v030.get("layer_is_recurrent"),
        Some(&json!([true, true, true, false]))
    );
    // `head_dim` scanned from `blk.3.attn_q_norm.weight` (not only `blk.0`, P2-9).
    assert_eq!(out_v030.get("head_dim"), Some(&json!(256)));

    // 8. Null flat keys and empty `"ple": {}` must NOT synthesize bogus `ple` or `qsa` objects (P1-3),
    //    and Qwen4 without `attn_q_norm` defaults `head_dim` to 256 (P2-9).
    let mut null_cfg = base_cfg.clone();
    null_cfg.remove("head_dim");
    null_cfg.insert("ple".into(), json!({}));
    null_cfg.insert("qsa_kpool".into(), Json::Null);
    null_cfg.insert("ple_ngram_size".into(), Json::Null);
    let c8 = mk_comp(
        null_cfg.clone(),
        &["token_embd.weight", "blk.0.hc_attn_norm.weight"],
    );
    let out_null = synth_qwen_lm_config(COZY_ARCH_QWEN4_LM, &c8, &null_cfg).unwrap();
    assert!(!out_null.contains_key("ple"), "empty ple must not synthesize bogus ple");
    assert!(!out_null.contains_key("qsa"), "null qsa_kpool must not synthesize bogus qsa");
    assert_eq!(out_null.get("head_dim"), Some(&json!(256)));
}

#[test]
fn h3_dit_distinguishes_video_ph3_and_image_with_norm_out_table() {
    let make_tensor = |key: &str, shape: Vec<u64>| Tensor {
        key: key.into(),
        dtype: Dtype::BF16,
        shape,
        body: Body::Data(Location {
            chunk: 0,
            offset: 0,
            length: 0,
        }),
    };
    // AdaLN-pruned video MiniMax-H3 has BOTH `audio_proj_in.weight` and `norm_out.table`.
    let h3_video = Component {
        name: "transformer".into(),
        class: ClassRef::new("diffusers", "0.36.0.dev0", "MiniMaxH3Transformer3DModel"),
        config: Config::new(),
        tensors: vec![
            make_tensor("token_refiner.final_norm.weight", vec![128]),
            make_tensor("transformer_blocks.0.adaln_proj.table", vec![8, 6, 128]),
            make_tensor("norm_out.table", vec![8, 2, 128]),
            make_tensor("audio_proj_in.weight", vec![128, 32]),
        ],
        assets: BTreeMap::new(),
        config_file: None,
    };
    assert_eq!(
        detected(&h3_video, &[]),
        Some(COZY_ARCH_MINIMAX_H3_DIT)
    );

    // P-H3-Image has a sibling `text_connector` component alongside the H3 DiT.
    let text_conn = Component {
        name: "text_connector".into(),
        class: ClassRef::new("diffusers", "0.42.0.dev0", "PH3ImageTextConnector"),
        config: Config::new(),
        tensors: vec![
            make_tensor("input_mean", vec![128]),
            make_tensor("proj.weight", vec![128, 128]),
            make_tensor("sink_embedding", vec![1, 128]),
        ],
        assets: BTreeMap::new(),
        config_file: None,
    };
    assert_eq!(
        detected(&h3_video, &[h3_video.clone(), text_conn.clone()]),
        Some(COZY_ARCH_P_H3_IMAGE_DIT)
    );
    assert_eq!(
        detected(&text_conn, &[]),
        Some(COZY_ARCH_P_H3_TEXT_CONNECTOR)
    );

    // MiniMax-H3-Image omits `audio_proj_in.weight` and carries `pdd_proj_out.*`.
    let h3_image = Component {
        name: "transformer".into(),
        class: ClassRef::new("diffusers", "0.42.0.dev0", "MiniMaxH3ImageTransformer2DModel"),
        config: Config::new(),
        tensors: vec![
            make_tensor("token_refiner.final_norm.weight", vec![128]),
            make_tensor("transformer_blocks.0.adaln_proj.table", vec![8, 6, 128]),
            make_tensor("norm_out.table", vec![8, 2, 128]),
            make_tensor("pdd_proj_out.0.weight", vec![128, 128]),
        ],
        assets: BTreeMap::new(),
        config_file: None,
    };
    assert_eq!(
        detected(&h3_image, &[]),
        Some(COZY_ARCH_MINIMAX_H3_IMAGE_DIT)
    );
}

#[test]
fn a_model_is_never_taken_for_one_it_resembles() {
    let block = |prefix: &str, names: &[&str]| -> Vec<String> {
        let all = names.iter().map(|n| format!("{prefix}layers.0.{n}.weight"));
        all.chain([format!("{prefix}embed_tokens.weight"), format!("{prefix}norm.weight")]).collect()
    };
    let llama = [
        "input_layernorm", "mlp.down_proj", "mlp.gate_proj", "mlp.up_proj", "post_attention_layernorm", "self_attn.k_proj",
        "self_attn.o_proj", "self_attn.q_proj", "self_attn.v_proj",
    ];
    let qwen3 = [&llama[..], &["self_attn.k_norm", "self_attn.q_norm"]].concat();
    let gemma = [&qwen3[..], &["pre_feedforward_layernorm", "post_feedforward_layernorm"]].concat();
    let dense = |n: &&str| !n.starts_with("mlp.");
    let with = |names: &[&'static str], experts: &[&'static str]| [&names.iter().copied().filter(dense).collect::<Vec<_>>()[..], experts].concat();
    let banks = with(&qwen3, &["mlp.gate", "mlp.experts.gate_up_proj", "mlp.experts.down_proj"]);
    let each = with(&qwen3, &["mlp.gate", "mlp.experts.0.down_proj", "mlp.experts.0.gate_proj", "mlp.experts.0.up_proj"]);
    let gemma_experts = [&gemma[..], &["experts.gate_up_proj", "experts.down_proj", "router.proj"]].concat();
    let gguf = ["attn_q", "ffn_gate_inp", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"].map(|n| format!("blk.0.{n}.weight"));
    let heads = ["x_embedder.proj1.weight", "t_embedder1.mlp.0.weight", "final_layer2.linear.weight"].map(str::to_owned);
    let hidream = [block("model.language_model.", &qwen3), heads.map(|k| format!("model.{k}")).to_vec()].concat();
    let lokr = ["blocks.0.attn.gate.lokr_w1", "blocks.0.attn.gate.lokr_w2"].map(str::to_owned).to_vec();
    for (what, class, model_type, keys, arch) in [
        ("Qwen3 without a config", "", "", block("model.", &qwen3), Some(COZY_ARCH_QWEN3_LM)),
        ("Llama without a config", "", "", block("model.", &llama), None),
        ("Gemma 4 without a config", "", "", block("model.", &gemma), None),
        ("a declared model with Qwen3's names", "ToyForCausalLM", "toy", block("model.", &qwen3), None),
        ("a Qwen3 classifier", "Qwen3ForSequenceClassification", "qwen3", block("model.", &qwen3), None),
        ("Gemma 4", "Gemma4ForConditionalGeneration", "gemma4", block("model.language_model.", &gemma), Some("cozy.gemma4.lm/1")),
        // A mixture of experts, whatever it declares.
        ("Gemma 4 26B-A4B", "Gemma4ForConditionalGeneration", "gemma4", block("model.language_model.", &gemma_experts), Some("cozy.gemma4_moe.lm/1")),
        ("Qwen3 30B-A3B", "Qwen3MoeForCausalLM", "qwen3_moe", block("model.", &each), Some("cozy.qwen3_moe.lm/1")),
        ("Qwen3-VL 30B-A3B", "Qwen3VLMoeForConditionalGeneration", "qwen3_vl_moe", block("model.language_model.", &banks), Some("cozy.qwen3_vl_moe.lm/1")),
        ("Qwen3.6 35B-A3B", "Qwen3_5MoeForConditionalGeneration", "qwen3_5_moe", block("model.language_model.", &banks), Some("cozy.qwen3_5_moe.lm/1")),
        ("its GGUF", "", "qwen35moe", gguf.to_vec(), Some("cozy.qwen3_5_moe.lm/1")),
        ("Qwen3.6 27B", "Qwen3_5ForConditionalGeneration", "qwen3_5", block("model.language_model.", &qwen3), Some(COZY_ARCH_QWEN3_5_LM)),
        ("Qwen4, which has no plain model", "Qwen4MoeForConditionalGeneration", "qwen4_moe", block("model.language_model.", &banks), Some(COZY_ARCH_QWEN4_LM)),
        ("Qwen2.5-VL", "Qwen2_5_VLForConditionalGeneration", "qwen2_5_vl", block("model.", &llama), Some("cozy.qwen2_5_vl.lm/1")),
        ("HiDream-O1", "Qwen3VLForConditionalGeneration", "qwen3_vl", hidream, Some(COZY_ARCH_HIDREAM_O1)),
        ("a LoKr", "", "", lokr, Some(COZY_ARCH_LOKR)),
    ] {
        let tensor = |key: String| Tensor { key, dtype: Dtype::BF16, shape: vec![8, 8], body: Body::Data(Location::default()) };
        let config = (!model_type.is_empty()).then(|| ("model_type".to_owned(), json!(model_type)));
        let comp = Component {
            name: "model".into(),
            class: if class.is_empty() { ClassRef::default() } else { ClassRef::new("transformers", "5", class) },
            config: config.into_iter().collect(),
            tensors: keys.into_iter().map(tensor).collect(),
            ..Component::default()
        };
        assert_eq!(detected(&comp, &[]), arch, "{what}");
    }
}

#[test]
fn synth_qwen_image_2_config_defaults_to_21_patch_size_1_and_32_layers() {
    let mk_t = |key: &str, shape: Vec<u64>| Tensor {
        key: key.into(),
        dtype: Dtype::BF16,
        shape,
        body: Body::Data(Location {
            chunk: 0,
            offset: 0,
            length: 2,
        }),
    };
    // Single-file Qwen-Image 2.1 checkpoint with empty config (32L / 4096h / 64ch).
    let mut tensors = vec![
        mk_t("img_in.weight", vec![4096, 64]),
        mk_t("proj_out.weight", vec![64, 4096]),
        mk_t("txt_in.in_layer.weight", vec![4096, 4096]),
        mk_t(
            "time_text_embed.timestep_embedder.linear_1.weight",
            vec![4096, 256],
        ),
        mk_t("transformer_blocks.0.attn.norm_q.weight", vec![128]),
        mk_t("transformer_blocks.0.img_mlp.out.weight", vec![4096, 12288]),
    ];
    for i in 0..32 {
        tensors.push(mk_t(
            &format!("transformer_blocks.{i}.img_mlp.gate_layer.weight"),
            vec![12288, 4096],
        ));
    }
    let comp = Component {
        name: "transformer".into(),
        class: ClassRef::new("diffusers", "0", "QwenImage21Transformer2DModel"),
        config: Config::new(),
        tensors,
        assets: BTreeMap::new(),
        config_file: None,
    };
    let cfg = synth_qwen_image_2_config(&comp, &comp.config);
    assert_eq!(cfg.get("patch_size"), Some(&json!(1)));
    assert_eq!(cfg.get("in_channels"), Some(&json!(64)));
    assert_eq!(cfg.get("out_channels"), Some(&json!(64)));
    assert_eq!(cfg.get("num_layers"), Some(&json!(32)));
    assert_eq!(cfg.get("num_attention_heads"), Some(&json!(32)));
    assert_eq!(cfg.get("attention_head_dim"), Some(&json!(128)));
    assert_eq!(cfg.get("context_in_dim"), Some(&json!(4096)));

    // Legacy 60L / 3072h Qwen-Image 1.0 still detects patch_size = 2 when omitted.
    let mut tensors_v1 = vec![
        mk_t("img_in.weight", vec![3072, 64]),
        mk_t("proj_out.weight", vec![64, 3072]),
        mk_t("transformer_blocks.0.attn.norm_q.weight", vec![128]),
    ];
    for i in 0..60 {
        tensors_v1.push(mk_t(
            &format!("transformer_blocks.{i}.img_mlp.gate_layer.weight"),
            vec![9216, 3072],
        ));
    }
    let comp_v1 = Component {
        name: "transformer".into(),
        class: ClassRef::new("diffusers", "0", "QwenImageTransformer2DModel"),
        config: Config::new(),
        tensors: tensors_v1,
        assets: BTreeMap::new(),
        config_file: None,
    };
    let cfg_v1 = synth_qwen_image_2_config(&comp_v1, &comp_v1.config);
    assert_eq!(cfg_v1.get("patch_size"), Some(&json!(2)));
    assert_eq!(cfg_v1.get("in_channels"), Some(&json!(16)));
    assert_eq!(cfg_v1.get("out_channels"), Some(&json!(16)));
    assert_eq!(cfg_v1.get("num_layers"), Some(&json!(60)));
}

#[test]
fn synth_h3_latent_upscaler_config_counts_interleaved_resblocks_and_heals_stale_v2() {
    let mk_t = |key: &str, shape: Vec<u64>| Tensor {
        key: key.into(),
        dtype: Dtype::BF16,
        shape,
        body: Body::Data(Location {
            chunk: 0,
            offset: 0,
            length: 2,
        }),
    };

    // Build exact canonical 18-module interleaved `in_blocks.0..=17` and `out_blocks.0..=17`:
    // 12 `ResBlockEmb3D` + 6 `TemporalConv3D` at indices 1, 4, 7, 10, 13, 16 (`temporal_every = 2`).
    let build_stage = |stage: &str, res_blocks: usize, temporal_every: usize, kernel: u64| {
        let mut out = Vec::new();
        let mut idx = 0usize;
        for b_i in 0..res_blocks {
            out.push(mk_t(&format!("{stage}.{idx}.in_layers.0.weight"), vec![512]));
            out.push(mk_t(
                &format!("{stage}.{idx}.in_layers.2.weight"),
                vec![512, 512, 3, 3, 3],
            ));
            out.push(mk_t(
                &format!("{stage}.{idx}.out_layers.2.weight"),
                vec![512, 512, 3, 3, 3],
            ));
            idx += 1;
            if temporal_every > 0 && b_i % temporal_every == 0 {
                out.push(mk_t(&format!("{stage}.{idx}.norm.weight"), vec![512]));
                out.push(mk_t(
                    &format!("{stage}.{idx}.dwconv.weight"),
                    vec![512, 1, kernel, 1, 1],
                ));
                out.push(mk_t(
                    &format!("{stage}.{idx}.pwconv.weight"),
                    vec![512, 512, 1, 1, 1],
                ));
                idx += 1;
            }
        }
        (idx, out)
    };

    let mut canonical_tensors = vec![
        mk_t("conv_in.weight", vec![512, 24, 3, 3, 3]),
        mk_t("embed.0.weight", vec![64, 1]),
    ];
    let (in_total, in_stage) = build_stage("in_blocks", 12, 2, 5);
    let (out_total, out_stage) = build_stage("out_blocks", 12, 2, 5);
    assert_eq!(in_total, 18);
    assert_eq!(out_total, 18);
    canonical_tensors.extend(in_stage);
    canonical_tensors.extend(out_stage);

    // 1. Canonical 18-module interleaved layout with empty config.
    let canonical_comp = Component {
        name: "upscaler".into(),
        class: ClassRef::default(),
        config: Config::new(),
        tensors: canonical_tensors.clone(),
        assets: BTreeMap::new(),
        config_file: None,
    };
    let cfg = synth_h3_latent_upscaler_config(&canonical_comp);
    assert_eq!(cfg.get("in_channels"), Some(&json!(24)));
    assert_eq!(cfg.get("channels"), Some(&json!(512)));
    assert_eq!(cfg.get("embed_dim"), Some(&json!(64)));
    assert_eq!(cfg.get("in_blocks"), Some(&json!(12)));
    assert_eq!(cfg.get("out_blocks"), Some(&json!(12)));
    assert_eq!(cfg.get("temporal_every"), Some(&json!(2)));
    assert_eq!(cfg.get("temporal_kernel"), Some(&json!(5)));

    // 2. Self-healing: buggy v2 config carrying bogus `in_blocks: 18, out_blocks: 18, temporal_every: 9`.
    let buggy_comp = Component {
        config: Config::from_iter([
            ("in_blocks".into(), json!(18)),
            ("out_blocks".into(), json!(18)),
            ("temporal_every".into(), json!(9)),
        ]),
        ..canonical_comp.clone()
    };
    let healed = synth_h3_latent_upscaler_config(&buggy_comp);
    assert_eq!(healed.get("in_blocks"), Some(&json!(12)));
    assert_eq!(healed.get("out_blocks"), Some(&json!(12)));
    assert_eq!(healed.get("temporal_every"), Some(&json!(2)));
    assert_eq!(healed.get("temporal_kernel"), Some(&json!(5)));

    // 3. `temporal_every == 0` (no `dwconv.weight`) layout, including healing stale `temporal_every: 2`.
    let mut no_temp_tensors = vec![
        mk_t("conv_in.weight", vec![512, 24, 3, 3, 3]),
        mk_t("embed.0.weight", vec![64, 1]),
    ];
    no_temp_tensors.extend(build_stage("in_blocks", 6, 0, 5).1);
    no_temp_tensors.extend(build_stage("out_blocks", 8, 0, 5).1);
    let no_temp_comp = Component {
        name: "upscaler".into(),
        class: ClassRef::default(),
        config: Config::from_iter([("temporal_every".into(), json!(2))]),
        tensors: no_temp_tensors,
        assets: BTreeMap::new(),
        config_file: None,
    };
    let no_temp_cfg = synth_h3_latent_upscaler_config(&no_temp_comp);
    assert_eq!(no_temp_cfg.get("in_blocks"), Some(&json!(6)));
    assert_eq!(no_temp_cfg.get("out_blocks"), Some(&json!(8)));
    assert_eq!(no_temp_cfg.get("temporal_every"), Some(&json!(0)));

    // 4. Non-default stride (`temporal_every == 3`, `temporal_kernel == 3`) and `in_layers.0.weight` fallback.
    let mut stride3_tensors = vec![
        mk_t("conv_in.weight", vec![256, 24, 3, 3, 3]),
        mk_t("embed.0.weight", vec![32, 1]),
    ];
    stride3_tensors.extend(build_stage("in_blocks", 7, 3, 3).1);
    stride3_tensors.extend(build_stage("out_blocks", 7, 3, 3).1);
    stride3_tensors.retain(|t| !t.key.ends_with(".in_layers.2.weight"));
    let stride3_comp = Component {
        name: "upscaler".into(),
        class: ClassRef::default(),
        config: Config::new(),
        tensors: stride3_tensors,
        assets: BTreeMap::new(),
        config_file: None,
    };
    let stride3_cfg = synth_h3_latent_upscaler_config(&stride3_comp);
    assert_eq!(stride3_cfg.get("in_blocks"), Some(&json!(7)));
    assert_eq!(stride3_cfg.get("out_blocks"), Some(&json!(7)));
    assert_eq!(stride3_cfg.get("temporal_every"), Some(&json!(3)));
    assert_eq!(stride3_cfg.get("temporal_kernel"), Some(&json!(3)));

    // 5. `temporal_every == 1` (`dw = [1, 3, 5, ...]`).
    let mut stride1_tensors = vec![
        mk_t("conv_in.weight", vec![512, 24, 3, 3, 3]),
        mk_t("embed.0.weight", vec![64, 1]),
    ];
    let (s1_in_total, s1_in) = build_stage("in_blocks", 4, 1, 5);
    let (s1_out_total, s1_out) = build_stage("out_blocks", 4, 1, 5);
    assert_eq!(s1_in_total, 8);
    assert_eq!(s1_out_total, 8);
    stride1_tensors.extend(s1_in);
    stride1_tensors.extend(s1_out);
    let stride1_comp = Component {
        name: "upscaler".into(),
        class: ClassRef::default(),
        config: Config::new(),
        tensors: stride1_tensors,
        assets: BTreeMap::new(),
        config_file: None,
    };
    let stride1_cfg = synth_h3_latent_upscaler_config(&stride1_comp);
    assert_eq!(stride1_cfg.get("in_blocks"), Some(&json!(4)));
    assert_eq!(stride1_cfg.get("out_blocks"), Some(&json!(4)));
    assert_eq!(stride1_cfg.get("temporal_every"), Some(&json!(1)));

    // 6. `dw.len() == 1` edge cases (`1 <= count <= temporal_every`):
    //    6a. `count == 1` healing stale `temporal_every: 0` -> `>= 1`.
    let mut single_blk_tensors = vec![
        mk_t("conv_in.weight", vec![512, 24, 3, 3, 3]),
        mk_t("embed.0.weight", vec![64, 1]),
    ];
    single_blk_tensors.extend(build_stage("in_blocks", 1, 1, 5).1);
    single_blk_tensors.extend(build_stage("out_blocks", 1, 1, 5).1);
    let single_blk_comp = Component {
        name: "upscaler".into(),
        class: ClassRef::default(),
        config: Config::from_iter([("temporal_every".into(), json!(0))]),
        tensors: single_blk_tensors,
        assets: BTreeMap::new(),
        config_file: None,
    };
    let single_blk_cfg = synth_h3_latent_upscaler_config(&single_blk_comp);
    assert_eq!(single_blk_cfg.get("in_blocks"), Some(&json!(1)));
    assert_eq!(single_blk_cfg.get("out_blocks"), Some(&json!(1)));
    assert_eq!(single_blk_cfg.get("temporal_every"), Some(&json!(1)));

    //    6b. `count == 3, temporal_every == 3` with empty config -> `3` (not `2`, which would
    //        expect a second `dwconv` at `b_i = 2`).
    let mut three_blk_tensors = vec![
        mk_t("conv_in.weight", vec![512, 24, 3, 3, 3]),
        mk_t("embed.0.weight", vec![64, 1]),
    ];
    three_blk_tensors.extend(build_stage("in_blocks", 3, 3, 5).1);
    three_blk_tensors.extend(build_stage("out_blocks", 3, 3, 5).1);
    let three_blk_comp = Component {
        name: "upscaler".into(),
        class: ClassRef::default(),
        config: Config::new(),
        tensors: three_blk_tensors,
        assets: BTreeMap::new(),
        config_file: None,
    };
    let three_blk_cfg = synth_h3_latent_upscaler_config(&three_blk_comp);
    assert_eq!(three_blk_cfg.get("in_blocks"), Some(&json!(3)));
    assert_eq!(three_blk_cfg.get("out_blocks"), Some(&json!(3)));
    assert_eq!(three_blk_cfg.get("temporal_every"), Some(&json!(3)));

    // 7. Config/stub component with no stage tensors defaults to canonical `LatentResizer3DConfig`.
    let stub_comp = Component {
        name: "upscaler".into(),
        class: ClassRef::default(),
        config: Config::new(),
        tensors: vec![mk_t("conv_in.weight", vec![512, 24, 3, 3, 3])],
        assets: BTreeMap::new(),
        config_file: None,
    };
    let stub_cfg = synth_h3_latent_upscaler_config(&stub_comp);
    assert_eq!(stub_cfg.get("in_blocks"), Some(&json!(12)));
    assert_eq!(stub_cfg.get("out_blocks"), Some(&json!(12)));
    assert_eq!(stub_cfg.get("temporal_every"), Some(&json!(2)));
    assert_eq!(stub_cfg.get("temporal_kernel"), Some(&json!(5)));
}

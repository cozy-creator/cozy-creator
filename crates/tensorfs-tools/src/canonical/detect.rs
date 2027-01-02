//! Which architecture a component is, when it is written: from what its source declares, and from keys only a
//! known model has. A declared model this doesn't know is never guessed from its keys. Loaders read the tag.

use std::collections::BTreeSet;

use serde_json::Value as Json;

use super::keys::{canonicalize_llm_key, strip_wrapper_prefixes};
use super::*;
use crate::format::{Component, Config, Metadata, Value};

const FLUX2_DIT: &str = "cozy.flux_2.dit/1";
const FLUX2_KLEIN_DIT: &str = "cozy.flux_2_klein.dit/1";
const ANIMA_DIT: &str = "cozy.anima.dit/1";
const SDXL_UNET: &str = "cozy.sdxl.unet/1";
const SDXL_CONTROLNET_UNION: &str = "cozy.sdxl.controlnet_union/1";
const CLIP_L: &str = "cozy.clip_l.text_encoder/1";
const CLIP_G: &str = "cozy.clip_g.text_encoder/1";
const LLLITE: &str = "cozy.lllite.control/1";
const QWEN4_HF: &str = "cozy.qwen4_hf.mm/1";

/// Upstream classes that are one architecture each.
const CLASSES: [(&str, &str); 26] = [
    ("AnimaTextConditioner", "cozy.anima.text_conditioner/1"),
    ("AutoencoderKL", COZY_ARCH_AUTOENCODER_KL),
    ("AutoencoderKLFlux2", COZY_ARCH_AUTOENCODER_KL),
    ("AutoencoderKLLTX2Audio", "cozy.ltx_2_5.audio_vae/1"),
    ("AutoencoderKLLTX2Video", "cozy.ltx_2_5.video_vae/1"),
    ("AutoencoderKLQwenImage", "cozy.wan.vae/1"),
    ("AutoencoderKLQwenImage21", COZY_ARCH_AUTOENCODER_KL),
    ("AutoencoderKLWan", "cozy.wan.vae/1"),
    ("BriaFibo2Transformer2DModel", "cozy.fibo_2.dit/1"),
    ("CLIPModel", "cozy.clip_vit.encoder/1"),
    ("Gemma4ForConditionalGeneration", COZY_ARCH_GEMMA4_LM),
    ("Gemma4UnifiedForConditionalGeneration", COZY_ARCH_GEMMA4_LM),
    ("HunyuanImage3ForCausalMM", COZY_ARCH_HUNYUAN_IMAGE_3),
    ("Ideogram46Transformer2DModel", crate::format::COZY_ARCH_IDEOGRAM_4_6_DIT),
    ("Ideogram4_6Transformer", crate::format::COZY_ARCH_IDEOGRAM_4_6_DIT),
    ("Ideogram4Transformer2DModel", "cozy.ideogram_4.dit/1"),
    ("Krea2Transformer2DModel", "cozy.krea_2.dit/1"),
    ("LTX2LatentUpsamplerModel", "cozy.ltx_2_5.latent_upsampler/1"),
    ("LTX2TextConnectors", "cozy.ltx_2_5.connectors/1"),
    ("LTX2VideoTransformer3DModel", "cozy.ltx_2_5.dit/1"),
    ("LTX2VocoderWithBWE", "cozy.ltx_2_5.vocoder/1"),
    ("MOSSImageTransformer", "cozy.moss_image.dit/1"),
    ("Mistral3ForConditionalGeneration", "cozy.mistral3.lm/1"),
    ("PAN2Transformer3DModel", "cozy.pan2.dit/1"),
    ("Qwen2_5_VLForConditionalGeneration", "cozy.qwen2_5_vl.lm/1"),
    ("QwenImageTransformer2DModel", "cozy.qwen_image.dit/1"),
];

/// A language model's name, and the one it has with experts: that's another architecture.
const WITH_EXPERTS: [(&str, &str); 5] = [
    (COZY_ARCH_GEMMA4_LM, "cozy.gemma4_moe.lm/1"),
    ("cozy.mistral3.lm/1", "cozy.mistral3_moe.lm/1"),
    (COZY_ARCH_QWEN3_LM, "cozy.qwen3_moe.lm/1"),
    (COZY_ARCH_QWEN3_VL_LM, "cozy.qwen3_vl_moe.lm/1"),
    (COZY_ARCH_QWEN3_5_LM, COZY_ARCH_QWEN3_5_MOE_LM),
];

/// The architecture whose tensors are named and whose config is written as `arch`'s are: with experts, the one without.
pub(crate) fn without_experts(arch: &str) -> &str {
    WITH_EXPERTS.iter().find(|(_, with)| *with == arch).map_or(arch, |(without, _)| without)
}

/// The tag of a component that holds files and no weights.
pub(crate) fn files_arch(name: &str, class: &str) -> &'static str {
    let (name, class) = (name.to_ascii_lowercase(), class.to_ascii_lowercase());
    let is = |what: &str| name.contains(what) || class.contains(what);
    if is("tokenizer") {
        COZY_ARCH_TOKENIZER
    } else if is("scheduler") {
        COZY_ARCH_SCHEDULER
    } else if is("processor") || is("extractor") {
        COZY_ARCH_PROCESSOR
    } else {
        COZY_ARCH_METADATA
    }
}

/// What `comp` declares itself to be, as its source wrote it: the first is the most exact.
pub(crate) fn declared<'a>(comp: &'a Component, config: &'a Config) -> Vec<&'a str> {
    let text = |key: &str| config.get(key).and_then(Json::as_str);
    let first = config.get("architectures").and_then(Json::as_array).and_then(|a| a.first()?.as_str());
    let mut said = vec![text("general.architecture"), text("model_type"), first, text("_class_name")];
    said.push(Some(comp.class.name.as_str()));
    said.into_iter().flatten().filter(|s| !s.trim().is_empty()).collect()
}

/// `comp`'s architecture, `config` being its own or the one its files hold, or `None` when nothing here knows it.
pub(crate) fn detect(comp: &Component, config: &Config, siblings: &[Component], metadata: &Metadata) -> Option<&'static str> {
    let arch = known(comp, config, siblings, metadata)?;
    // By the weights: published mixtures declare the plain model's class (Gemma 4 26B-A4B), and plain models a count of experts.
    // `experts.0.up_proj`, `experts.gate_up_proj` and GGUF's `ffn_up_exps`.
    let experts = || comp.tensors.iter().flat_map(|t| t.key.split('.')).any(|part| part == "experts" || part.ends_with("_exps"));
    let with = WITH_EXPERTS.iter().find(|(without, _)| *without == arch);
    Some(with.filter(|_| experts()).map_or(arch, |(_, with)| with))
}

/// [`detect`], a mixture of experts by the name of the model without.
fn known(comp: &Component, config: &Config, siblings: &[Component], metadata: &Metadata) -> Option<&'static str> {
    if comp.tensors.is_empty() {
        return Some(files_arch(&comp.name, &comp.class.name));
    }
    let keys: BTreeSet<String> = comp.tensors.iter().map(|t| strip_wrapper_prefixes(&t.key)).collect();
    let shape = |k: &str| (comp.tensors.iter()).find(|t| strip_wrapper_prefixes(&t.key) == k).map(|t| t.shape.as_slice());
    let has = |k: &str| keys.contains(k);
    let has_prefix = |p: &str| keys.iter().any(|k| k.starts_with(p));
    let has_substr = |s: &str| keys.iter().any(|k| k.contains(s));
    let family = match metadata.get("family") {
        Some(Value::Map(m)) => m.get("name").and_then(Value::as_str).unwrap_or(""),
        _ => "",
    };

    // Adapters, by their factors, whatever base they name.
    if has_substr(".lokr_w") {
        return Some(COZY_ARCH_LOKR);
    }
    if keys.iter().all(|k| k.starts_with("lllite_")) {
        return Some(LLLITE);
    }
    let lora = |k: &String| {
        [".lora_A", ".lora_B", ".lora_down", ".lora_up"].iter().any(|f| k.ends_with(f) || k.contains(&format!("{f}.")))
    };
    let stated = comp.config.get("peft_type").and_then(Json::as_str).is_some_and(|s| s.eq_ignore_ascii_case("lora"));
    let recorded = matches!(metadata.get("adapter"), Some(Value::Map(m)) if m.contains_key(&comp.name));
    if stated || recorded || keys.iter().any(lora) {
        return Some(COZY_ARCH_LORA);
    }

    if let Some(arch) = by_keys(comp, &has, &has_prefix, &has_substr) {
        return Some(arch);
    }
    // MiniMax-H3, its image model and P-H3-Image share one transformer. `norm_out.table` is on every AdaLN-pruned one.
    if has("token_refiner.final_norm.weight")
        && (has("transformer_blocks.0.adaln_proj.linear.weight") || has("transformer_blocks.0.adaln_proj.table"))
    {
        if !has("audio_proj_in.weight")
            || has_prefix("pdd_proj_out.")
            || comp.class.name == "MiniMaxH3ImageTransformer2DModel"
            || family.contains("minimax-h3-image")
        {
            return Some(COZY_ARCH_MINIMAX_H3_IMAGE_DIT);
        }
        let beside = siblings.iter().any(|s| {
            s.name == "text_connector" || matches!(s.class.name.as_str(), "PH3ImageTextConnector" | "AutoencoderKLPH3Image")
        });
        let p_h3 = family.contains("p-h3") || family.contains("p_h3") || comp.config.contains_key("p_h3");
        return Some(if beside || p_h3 { COZY_ARCH_P_H3_IMAGE_DIT } else { COZY_ARCH_MINIMAX_H3_DIT });
    }

    let declared = declared(comp, config);
    let is = |class: &str| declared.contains(&class);
    if let Some((_, arch)) = CLASSES.iter().find(|(class, _)| is(class)) {
        return Some(arch);
    }
    // One class, several models.
    let cols = |k: &str| shape(k).and_then(|s| s.get(1)).copied();
    if is("Flux2Transformer2DModel") {
        return match cols("context_embedder.weight") {
            Some(15360) => Some(FLUX2_DIT),
            Some(_) if config.get("guidance_embeds") == Some(&Json::Bool(false)) => Some(FLUX2_KLEIN_DIT),
            _ => None,
        };
    }
    if is("CosmosTransformer3DModel") {
        let anima = family == "anima" || siblings.iter().any(|s| s.class.name == "AnimaTextConditioner");
        return anima.then_some(ANIMA_DIT);
    }
    let sdxl = cols("add_embedding.linear_1.weight") == Some(2816);
    if is("UNet2DConditionModel") {
        return sdxl.then_some(SDXL_UNET);
    }
    if is("ControlNetModel") {
        return (sdxl && has("control_add_embedding.linear_1.weight")).then_some(SDXL_CONTROLNET_UNION);
    }
    let width = cols("text_model.embeddings.token_embedding.weight");
    if is("CLIPTextModel") {
        return (width == Some(768)).then_some(CLIP_L);
    }
    if is("CLIPTextModelWithProjection") {
        return (width == Some(1280)).then_some(CLIP_G);
    }
    if let Some(arch) = language(&declared, config, &keys) {
        return Some(arch);
    }
    // An image VAE in Diffusers' names that says nothing of itself: a video VAE's convolutions have a time axis.
    let image_vae = shape("encoder.conv_in.weight").is_some_and(|s| s.len() == 4)
        && has("decoder.conv_out.weight")
        && has_prefix("decoder.up_blocks.0.");
    (declared.is_empty() && image_vae).then_some(COZY_ARCH_AUTOENCODER_KL)
}

/// A model whose keys no other has.
fn by_keys(
    comp: &Component,
    has: &dyn Fn(&str) -> bool,
    has_prefix: &dyn Fn(&str) -> bool,
    has_substr: &dyn Fn(&str) -> bool,
) -> Option<&'static str> {
    let all = |keys: &[&str]| keys.iter().all(|k| has(k));
    if all(&["block.layers.0.mhc_phi_fused_attn.weight", "block.layers.0.mhc_norm.video.weight"]) && has_prefix("block.heads.") {
        return Some(COZY_ARCH_MAGI_2_PREVIEW_DIT);
    }
    if has("block.layers.0.mhc_phi_fused_attn.video.weight") && has_prefix("block.heads.") {
        return Some(COZY_ARCH_MAGI_2_DIT);
    }
    if all(&["decoder.conv_in.conv.weight", "decoder.mid_block.resnets.0.conv1.conv.weight", "decoder.up_blocks.0.upsamplers.0.resample.1.weight"]) {
        return Some("cozy.magi_2.video_decoder/1");
    }
    if has("decoder.layers.1.layers.0.alpha") && has("transformers.layers.0.pre_norm.weight") {
        return Some("cozy.ear_vae.decoder/1");
    }
    if has("decoder.layers.1.layers.0.alpha") && (has("decoder.layers.0.weight_v") || has("decoder.layers.0.weight")) {
        return Some("cozy.stable_audio_open.decoder/1");
    }
    if has_prefix("mode_blocks.image.0.") && has_prefix("txt_mode_blocks.0.") && has_prefix("single_transformer_blocks.0.") {
        return Some(COZY_ARCH_FLUX3_KLEIN_DIT);
    }
    if all(&["img_in.weight", "modulation.1.weight", "txt_in.text_norm.weight", "transformer_blocks.0.img_mlp.gate_layer.weight"]) {
        return Some(COZY_ARCH_QWEN_IMAGE_2_DIT);
    }
    if (has("encoder.block.0.weight_g") || has("encoder.block.0.weight"))
        && (has("decoder.conv_pre.weight_g") || has("decoder.conv_pre.weight"))
        && (has("pre_block.attn.qkv.weight") || has("pre_block.norm1.weight"))
    {
        return Some(COZY_ARCH_MINIMAX_H3_AUDIO_VAE);
    }
    if has("decoder.proj_in.weight") && (has_prefix("decoder.transformer_blocks.0.") || has("decoder.register_tokens")) {
        return Some(COZY_ARCH_MINIMAX_H3_VIDEO_VAE);
    }
    // H3 Image's encoder alone, stored without a class: its first convolution has a time axis.
    let first = comp.tensors.iter().find(|t| strip_wrapper_prefixes(&t.key) == "encoder.conv_in.weight");
    if comp.class.is_unknown()
        && first.is_some_and(|t| t.shape.len() == 5)
        && all(&["encoder.down_blocks.0.resnets.0.conv1.weight", "quant_conv.weight"])
        && !has_prefix("decoder.")
    {
        return Some(COZY_ARCH_MINIMAX_H3_VAE_ENCODER);
    }
    if has("conv_in.weight") && has("embed.0.weight") && has_substr(".dwconv.weight") {
        return Some(COZY_ARCH_MINIMAX_H3_LATENT_UPSCALER);
    }
    if all(&["input_mean", "proj.weight", "sink_embedding"]) {
        return Some(COZY_ARCH_P_H3_TEXT_CONNECTOR);
    }
    if all(&["bb.patch_embed.proj.weight", "decoder.conv_out1.0.weight", "decoder.decoder_block4.conv_in.weight"]) {
        return Some(COZY_ARCH_BIREFNET);
    }
    if all(&["patch_embedding.weight", "lq_proj.conv1.weight", "lq_proj.out_proj.weight", "prompt_embeds", "blocks.0.scale_shift_table"]) {
        return Some(COZY_ARCH_RELAYVSR_WAN);
    }
    if all(&["lr_encoder.layers.0.weight", "condition_encoder.projection.weight", "video_type_embedding", "residual_projection.weight"]) {
        return Some(COZY_ARCH_RELAYVSR_FLASH);
    }
    if all(&[
        "vid_in.proj.weight", "txt_in.weight", "emb_in.proj_out.weight", "blocks.0.attn.proj_qkv.vid.weight",
        "blocks.0.ada.vid.attn_shift", "vid_out.proj.weight",
    ]) {
        return Some(COZY_ARCH_SEEDVR2_DIT);
    }
    if all(&[
        "encoder.conv_in.weight", "encoder.down_blocks.0.downsamplers.0.conv.weight",
        "decoder.up_blocks.0.upsamplers.0.upscale_conv.weight", "decoder.conv_out.weight",
    ]) {
        return Some(COZY_ARCH_SEEDVR2_VAE);
    }
    if all(&["backbone.vision_backbone.trunk.pos_embed", "transformer.decoder.presence_token.weight", "dot_prod_scoring.hs_proj.weight"]) {
        return Some(COZY_ARCH_SAM3);
    }
    if all(&["maskmem_tpos_enc", "output_valid_embed", "interactivity_no_mem_embed"]) {
        return Some(COZY_ARCH_SAM3_TRACKER);
    }
    if comp.tensors.len() == 2 && all(&["positive", "negative"]) {
        return Some(COZY_ARCH_SEEDVR2_CONDITIONING);
    }
    // HiDream-O1 declares Qwen3-VL's class: its image heads tell.
    all(&["x_embedder.proj1.weight", "t_embedder1.mlp.0.weight", "final_layer2.linear.weight"]).then_some(COZY_ARCH_HIDREAM_O1)
}

/// A Qwen language model or its vision tower: by the model it declares, or, when it declares none, by a first block
/// that holds exactly Qwen's tensors.
fn language(declared: &[&str], config: &Config, keys: &BTreeSet<String>) -> Option<&'static str> {
    let keys: BTreeSet<String> = keys.iter().map(|k| canonicalize_llm_key(k)).collect();
    let text = keys.iter().any(|k| k.starts_with("blk.0."));
    let vision = keys.iter().any(|k| k.starts_with("v."));
    let any = |s: &str| keys.iter().any(|k| k.contains(s));
    // A classifier has a language model's blocks and another head.
    let speaks = |class: &str| ["ForCausalLM", "ForConditionalGeneration"].iter().any(|head| class.ends_with(head));
    if declared.iter().any(|said| said.contains("For") && !speaks(said)) {
        return None;
    }
    if let Some(said) = declared.first() {
        let said = said.to_ascii_lowercase().replace('_', "");
        if said.starts_with("qwen4") {
            return Some(if any("ngram_embedding.shard_") { QWEN4_HF } else { COZY_ARCH_QWEN4_LM });
        }
        if said.starts_with("qwen35") || said.starts_with("qwen36") {
            return Some(COZY_ARCH_QWEN3_5_LM);
        }
        let projector = ["clip.projector_type", "clip.vision.projector_type"].iter().find_map(|k| config.get(*k)?.as_str());
        if said == "clip" && projector == Some("qwen3vl_merger") {
            return Some(COZY_ARCH_QWEN3_VL_VISION);
        }
        if said.starts_with("qwen3vl") {
            return Some(if text { COZY_ARCH_QWEN3_VL_LM } else { COZY_ARCH_QWEN3_VL_VISION });
        }
        let qwen3 = matches!(said.replacen("qwen3moe", "qwen3", 1).as_str(), "qwen3" | "qwen3model" | "qwen3forcausallm");
        return qwen3.then_some(COZY_ARCH_QWEN3_LM);
    }
    if any(".hc_attn_") || any(".ple_key.") || keys.contains("output_hc_norm.weight") {
        return Some(COZY_ARCH_QWEN4_LM);
    }
    if any(".ssm_conv1d.") && any(".attn_q_norm.") {
        return Some(COZY_ARCH_QWEN3_5_LM);
    }
    let qwen_vision = keys.contains("v.position_embd.weight") && keys.contains("v.blk.0.attn_qkv.weight");
    if qwen_vision && !text {
        return Some(COZY_ARCH_QWEN3_VL_VISION);
    }
    // A layer's name that Qwen doesn't have stays `layers.0.…`, and counts.
    let first: BTreeSet<&str> = (keys.iter())
        .filter_map(|k| k.strip_prefix("blk.0.").or_else(|| k.strip_prefix("layers.0."))?.strip_suffix(".weight"))
        .collect();
    let qwen3 = [
        "attn_k", "attn_k_norm", "attn_norm", "attn_output", "attn_q", "attn_q_norm", "attn_v", "ffn_down", "ffn_gate",
        "ffn_norm", "ffn_up",
    ];
    if !first.iter().copied().eq(qwen3) || !keys.contains("token_embd.weight") {
        return None;
    }
    match vision {
        false => Some(COZY_ARCH_QWEN3_LM),
        true => (qwen_vision && any("v.deepstack.")).then_some(COZY_ARCH_QWEN3_VL_LM),
    }
}

use strassen::llm::prelude::Lm;
use strassen::{Error, Result};
use strassen_model::llm_arch::{
    CozytensorsConfigCtx, LlmArchSpec, LlmWeightKeyMap, MountedArchFacts, ParsedLlmConfig, extract_eos_token_ids, register_global_llm_arch,
};
use strassen_model::native_llm::count_retained_layers;
use tensorfs::format::COZY_ARCH_GEMMA4_LM;

use crate::Gemma4Config;

pub struct Gemma4ArchSpec;
pub static GEMMA4_ARCH: Gemma4ArchSpec = Gemma4ArchSpec;

pub fn register_global_architectures() {
    register_global_llm_arch(&GEMMA4_ARCH);
}

/// Hugging Face's names to llama.cpp's. Four norms and a factor differ from the names that all models share.
pub fn hf_to_gguf_key(raw: &str) -> Option<String> {
    let (stem, suffix) = strassen::author::hf_llm_key_parts(raw);
    let own = stem.strip_prefix("layers.").and_then(|rest| rest.split_once('.')).and_then(|(layer, part)| {
        let part = match part {
            "post_attention_layernorm" => "post_attention_norm",
            "pre_feedforward_layernorm" => "ffn_norm",
            "post_feedforward_layernorm" => "post_ffw_norm",
            "layer_scalar" => return Some(format!("blk.{layer}.layer_output_scale.weight")),
            _ => return None,
        };
        Some(format!("blk.{layer}.{part}{suffix}"))
    });
    own.or_else(|| strassen::author::hf_llm_to_gguf_key(raw))
}

impl LlmArchSpec for Gemma4ArchSpec {
    fn id(&self) -> &'static str {
        "gemma4"
    }

    fn arch(&self) -> &'static str {
        COZY_ARCH_GEMMA4_LM
    }

    fn model(&self) -> &'static Lm {
        &crate::MODEL
    }

    fn supports_native_text_encoder(&self) -> bool {
        true
    }

    fn weight_key_map(&self) -> Option<LlmWeightKeyMap> {
        Some(hf_to_gguf_key)
    }

    fn parse_cozytensors_config(&self, ctx: &CozytensorsConfigCtx<'_>) -> Result<ParsedLlmConfig> {
        let mut config = Gemma4Config::from_hf(ctx.raw_config)?;
        let declared_layers = config.layers;
        config.layers = count_retained_layers(ctx.store, ctx.slot, declared_layers);
        let facts = MountedArchFacts {
            declared_layers,
            retained_layers: config.layers,
            hidden_size: config.hidden_size,
            kv_heads: config.local.kv_heads,
            vocab_size: config.vocab_size,
            has_vision: false,
            video_sample_fps: None,
            eos_token_ids: extract_eos_token_ids(ctx.raw_config, ctx.tokenizer),
            has_mtp_draft: false,
        };
        let config_json = serde_json::to_value(config).map_err(|e| Error::Config(format!("Gemma 4's config: {e}")))?;
        Ok(ParsedLlmConfig { config_json, facts })
    }
}

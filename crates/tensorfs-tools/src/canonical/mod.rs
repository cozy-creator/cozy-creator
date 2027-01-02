//! A component as `cozytensors/2` holds it: its architecture ([`detect`]), the config its loader reads ([`config`]), its
//! tensors' names and groups ([`keys`]), and how each stored tensor is made ([`plan`]). All of it is decided from names,
//! shapes, encodings and configs; bytes are read only to make a tensor. `tfs import` and `tfs migrate-v2` share it.

pub(crate) mod config;
pub(crate) mod detect;
pub(crate) mod keys;
pub(crate) mod plan;
#[cfg(test)]
mod tests;

use std::collections::BTreeMap;

use serde_json::Value as Json;

use crate::format::{is_valid_arch, Component, Config, GGUF_VALUES};
use crate::store::{Error, Result};

// `cozy.*` architecture tags (single source of truth in `cozytensors::format` via `crate::format`).
// The namespace is open: anybody's `<namespace>/<major>` is a tag too (`alice/my_dit/1`).
pub(crate) use crate::format::{
    COZY_ARCH_AUTOENCODER_KL, COZY_ARCH_BIREFNET, COZY_ARCH_FLUX3_KLEIN_DIT, COZY_ARCH_GEMMA4_LM, COZY_ARCH_LORA,
    COZY_ARCH_MAGI_2_DIT, COZY_ARCH_MAGI_2_PREVIEW_DIT, COZY_ARCH_METADATA, COZY_ARCH_MINIMAX_H3_AUDIO_VAE, COZY_ARCH_MINIMAX_H3_DIT,
    COZY_ARCH_MINIMAX_H3_IMAGE_DIT, COZY_ARCH_MINIMAX_H3_LATENT_UPSCALER,
    COZY_ARCH_MINIMAX_H3_VAE_ENCODER, COZY_ARCH_MINIMAX_H3_VIDEO_VAE, COZY_ARCH_PROCESSOR,
    COZY_ARCH_P_H3_IMAGE_DIT, COZY_ARCH_P_H3_TEXT_CONNECTOR, COZY_ARCH_QWEN3_5_LM, COZY_ARCH_QWEN3_5_MOE_LM,
    COZY_ARCH_QWEN3_LM, COZY_ARCH_QWEN3_VL_LM, COZY_ARCH_QWEN3_VL_VISION, COZY_ARCH_QWEN4_LM,
    COZY_ARCH_QWEN_IMAGE_2_DIT, COZY_ARCH_RELAYVSR_FLASH, COZY_ARCH_RELAYVSR_WAN,
    COZY_ARCH_SAM3, COZY_ARCH_SAM3_TRACKER, COZY_ARCH_SCHEDULER, COZY_ARCH_SEEDVR2_CONDITIONING, COZY_ARCH_SEEDVR2_DIT,
    COZY_ARCH_SEEDVR2_VAE, COZY_ARCH_TOKENIZER,
};
pub(crate) const COZY_ARCH_LOKR: &str = "cozy.lokr/1";
pub(crate) const COZY_ARCH_HIDREAM_O1: &str = "cozy.hidream_o1.mm/1";
pub(crate) const COZY_ARCH_HUNYUAN_IMAGE_3: &str = "cozy.hunyuan_image_3.mm/1";
/// The identity of what this module and `import::lora` write, in the tables' digest (`import::tables_digest`): changed whenever that
/// is, or an import made before is taken for the same.
pub(crate) const RULE: &str = "cozy.canonical/2";
/// A model nothing here knows, stored as its source has it.
pub(crate) const COZY_ARCH_UNRECOGNIZED: &str = "cozy.unrecognized/1";

pub(crate) fn bad(detail: impl Into<String>) -> Error {
    crate::format::Error::Invalid(detail.into()).into()
}

/// Whether this crate names `arch`'s tensors and makes its config. An unrecognized model, and one of anybody else's
/// architecture, keeps its source's.
pub(crate) fn ours(arch: &str) -> bool {
    arch.starts_with("cozy.") && arch != COZY_ARCH_UNRECOGNIZED
}

/// The architecture `names` (component to tag) gives `comp`; `*` names every component with weights.
pub(crate) fn named<'a>(names: &'a BTreeMap<String, String>, comp: &Component) -> Result<Option<&'a str>> {
    let every = || names.get("*").filter(|_| !comp.tensors.is_empty());
    let Some(arch) = names.get(&comp.name).or_else(every) else { return Ok(None) };
    if !is_valid_arch(arch) {
        return Err(bad(format!(
            "component {:?}: {arch:?} is not an architecture (<namespace>/<major>, e.g. \"alice/my_dit/1\")",
            comp.name
        )));
    }
    Ok(Some(arch))
}

/// What `comp`'s source says of it: its own config, or else the one a file of its holds (`asset` reads one by name),
/// a GGUF's stored values included.
pub(crate) fn stated(comp: &Component, asset: &dyn Fn(&str) -> Option<Vec<u8>>) -> Config {
    if comp.config.keys().any(|key| key != GGUF_VALUES) {
        return flatten_gguf_kv_config(comp.config.clone());
    }
    let gguf = |name: &String| {
        let lower = name.to_ascii_lowercase();
        matches!(lower.as_str(), "gguf_kv.json" | "gguf_metadata.json" | "metadata.json")
            || (lower.contains("gguf") && lower.ends_with(".json"))
    };
    let direct = ["config.json", comp.config_name()].into_iter().filter(|n| comp.assets.contains_key(*n));
    direct
        .chain(comp.assets.keys().filter(|n| gguf(n)).map(String::as_str))
        .find_map(|name| serde_json::from_slice(&asset(name)?).ok())
        .map(flatten_gguf_kv_config)
        .unwrap_or_default()
}

pub(crate) fn flatten_gguf_kv_config(mut obj: Config) -> Config {
    let Some(Json::Array(kv_entries)) = obj.get("kv") else {
        return obj;
    };
    let mut flat = Config::with_capacity(kv_entries.len());
    for entry in kv_entries {
        let Some(tuple) = entry.as_array() else {
            continue;
        };
        if tuple.len() < 3 {
            continue;
        }
        let Some(key) = tuple[0].as_str() else {
            continue;
        };
        let ty = tuple[1].as_str().unwrap_or("");
        let raw_val = &tuple[2];
        let unpacked = if ty == "array" {
            if let Some(arr_pair) = raw_val.as_array() {
                if arr_pair.len() == 2 && arr_pair[0].is_string() && arr_pair[1].is_array() {
                    arr_pair[1].clone()
                } else {
                    raw_val.clone()
                }
            } else {
                raw_val.clone()
            }
        } else {
            raw_val.clone()
        };
        flat.insert(key.to_owned(), unpacked);
    }
    if flat.is_empty() {
        return obj;
    }
    obj.remove("kv");
    for (k, v) in obj {
        flat.entry(k).or_insert(v);
    }
    flat
}

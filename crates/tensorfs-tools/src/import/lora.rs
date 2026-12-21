//! LoRA components in the D10 form (spec §4): factors under the module names they adapt, as
//! PEFT's `<module>.lora_A.weight` `[r, in]` and `.lora_B.weight` `[out, r]`, applied as
//! `W' = W + (α / r) · (B · A)` with `r` `lora_A`'s rows and `α` the module's `<module>.alpha`,
//! else the config's `lora_alpha`, else `r`. A DoRA's module also holds its magnitude,
//! `<module>.lora_magnitude_vector` `[out]`, applied as PEFT's `W' = m · V / ‖V‖` per output
//! channel, `V = W + (α / r) · (B · A)`. The component's config is PEFT's
//! `adapter_config.json`: the source's own (its file, or diffusers' `lora_adapter_metadata`) with
//! `alpha_pattern`, `rank_pattern` and `use_rslora` folded into per-module `.alpha`, or kohya's
//! training metadata mapped. A kohya `.alpha` is the α its loaders apply: it is stored as an F32
//! scalar whatever its source dtype, a module without one in a file that has them takes α = r (as
//! kohya does), and the config's `lora_alpha` is their commonest value, so a reader of PEFT's
//! config alone scales as one of the factors does.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{json, Value as Json};

use super::engine::{Planned, PlannedPart, Reading};
use super::source::{Group, SourceSet};
use crate::err::{refuse, Code, Refusal, Result};
use crate::format::{Config, Dtype};

/// PEFT's adapter config: a LoRA component's config file.
pub(crate) const ADAPTER_CONFIG: &str = "adapter_config.json";
/// A reference-conditioned adapter's `__metadata__` fields, which its loader reads and the config carries: Lightricks'
/// IC-LoRAs' `reference_downscale_factor` (ltx_pipelines iclora_utils.py), LiconStudio's MSR slot layout
/// (`reference_slot_embedding_dim`, `reference_audio_slot_duration_seconds`, …; liconstudio/ComfyUI-LTX2.5-MSR nodes.py).
const REFERENCE: &str = "reference_";
/// PEFT's whole modules an adapter carries beside its factors, stored under their own keys.
const SAVED: &str = "modules_to_save";
const A: &str = ".lora_A.weight";
const B: &str = ".lora_B.weight";
const ALPHA: &str = ".alpha";
/// A DoRA's magnitude, `[out]`: PEFT's `lora_magnitude_vector` (as saved, or a module's
/// `lora_magnitude_vector.<adapter>.weight`), kohya's and LyCORIS' `dora_scale` `[out, 1]`.
pub(crate) const MAGNITUDE: &str = ".lora_magnitude_vector";
/// `get_peft_model_state_dict`'s wrapper around the base model's module names.
const PEFT_PREFIX: &str = "base_model.model.";
/// diffusers' `save_lora_adapter` records the `LoraConfig` here, as JSON.
const DIFFUSERS_CONFIG: &str = "lora_adapter_metadata";
/// Kohya's flattened module names (`lora_unet_down_blocks_0_…`, `lora_te1_…`): only a converter
/// table maps them onto a model's modules.
const KOHYA: [&str; 2] = ["lora_unet_", "lora_te"];

/// A LoRA key in PEFT's spelling, or `None` for a key that is no LoRA factor, alpha or DoRA
/// magnitude: kohya's `<m>.lora_down[.weight]` and `.lora_up[.weight]` are `<m>.lora_A.weight` and
/// `.lora_B.weight`, its `dora_scale` `<m>.lora_magnitude_vector`, PEFT's adapter name goes
/// (`<m>.lora_A.default.weight`), and so does `base_model.model.`.
pub(crate) fn peft_key(key: &str) -> Option<String> {
    peft_parts(key).map(|(module, suffix, _)| format!("{module}{suffix}"))
}

/// The module, canonical suffix and any explicit adapter name. Keep the name until
/// normalization has verified that one projection's factors belong together.
fn peft_parts(key: &str) -> Option<(&str, &'static str, Option<&str>)> {
    let key = key.strip_prefix(PEFT_PREFIX).unwrap_or(key);
    if let Some(m) = key.strip_suffix(ALPHA) {
        return Some((m, ALPHA, None));
    }
    let weight = key.strip_suffix(".weight");
    let named = weight.and_then(|k| k.rsplit_once('.')).filter(|(_, name)| !name.is_empty());
    for (from, to) in [
        (MAGNITUDE, MAGNITUDE), (".dora_scale", MAGNITUDE),
        (".lora_down", A), (".lora_up", B), (".lora_A", A), (".lora_B", B),
    ] {
        let bare = if to == MAGNITUDE { key } else { weight.unwrap_or(key) };
        if let Some(m) = bare.strip_suffix(from) {
            return Some((m, to, None));
        }
        if let Some((m, name)) = named.and_then(|(stem, name)| stem.strip_suffix(from).map(|m| (m, name))) {
            return Some((m, to, Some(name)));
        }
    }
    None
}

/// LyCORIS's adapters other than LoRA, by their factors' leaf names, and what they are called.
const LYCORIS: [(&str, &str); 4] = [("lokr_", "LoKr"), ("hada_", "LoHa"), ("oft_", "OFT"), ("diff", "full-difference")];

/// Why `group`, which no table claimed, is an adapter nothing can apply, or `None`: a LyCORIS kind Engine and the
/// Runtime don't apply (LoHa's Hadamard factors, OFT, full differences; they apply LoRA, DoRA and LoKr), a LoKr in
/// names no table maps, or LoRA factors in kohya's flattened names, which only a converter table maps onto a model.
pub(crate) fn unusable(group: &Group) -> Option<String> {
    let keys = || group.tensors.keys().map(String::as_str);
    let kind = |k: &str| {
        let leaf = k.rsplit('.').next().unwrap_or(k);
        LYCORIS.iter().find(|(prefix, _)| leaf.starts_with(prefix)).map(|(_, name)| *name)
    };
    let kinds: BTreeSet<&str> = keys().filter_map(kind).collect();
    let adapter = keys().all(|k| kind(k).is_some() || peft_key(k).is_some());
    if !kinds.is_empty() && adapter {
        if kinds.len() == 1 && kinds.contains("LoKr") {
            return Some("a LyCORIS LoKr adapter in names no table maps onto a model's modules".into());
        }
        let kinds: Vec<&str> = kinds.into_iter().filter(|k| *k != "LoKr").collect();
        return Some(format!("a LyCORIS {} adapter; Cozy applies LoRA, DoRA and LoKr adapters only", kinds.join(" and ")));
    }
    let kohya = keys().any(|k| KOHYA.iter().any(|p| k.starts_with(p)));
    (kohya && adapter).then(|| {
        "a LoRA in kohya's flattened names (lora_unet_…, lora_te…), which only a converter table maps onto a model's \
         modules, and none knows these"
            .to_owned()
    })
}

/// Whether `key` lies in module `name`: its path, or its last segments (as PEFT matches `modules_to_save`).
pub(crate) fn within(key: &str, name: &str) -> bool {
    !name.is_empty()
        && (key.match_indices(name)).any(|(at, _)| (at == 0 || key[..at].ends_with('.')) && key[at + name.len()..].starts_with('.'))
}

/// Whether `key` lies in a whole module `config`'s `modules_to_save` names, which the adapter carries.
pub(crate) fn saved(key: &str, config: &Config) -> bool {
    let names = config.get(SAVED).and_then(Json::as_array).into_iter().flatten();
    names.filter_map(Json::as_str).any(|name| within(key, name))
}

/// Ordinary tensors explicitly named by PEFT's modules_to_save belong to this adapter.
fn saved_key(key: &str, config: &Config) -> Option<String> {
    let key = key.strip_prefix(PEFT_PREFIX).unwrap_or(key);
    let canonical = match key.split_once(".modules_to_save.") {
        Some((module, tail)) => format!("{module}.{}", tail.split_once('.')?.1),
        None => key.to_owned(),
    };
    saved(&canonical, config).then_some(canonical)
}

#[cfg(test)]
#[allow(clippy::items_after_test_module)]
mod saved_tests {
    #[test]
    fn ordinary_saved_tensors_are_part_of_the_declared_adapter() {
        let config = serde_json::from_str(r#"{"modules_to_save":["head"]}"#).unwrap();
        for key in ["base_model.model.head.weight", "base_model.model.head.modules_to_save.default.weight"] {
            assert_eq!(super::saved_key(key, &config).as_deref(), Some("head.weight"));
        }
        assert!(super::saved_key("base_model.model.unrelated.weight", &config).is_none());
    }
}

/// PEFT's `adapter_config.json` for LoRA `modules` (module, rank): `source`'s fields where it
/// states them (its patterns as they are: a caller that folds them into `.alpha` empties them),
/// else `r` the commonest rank, `target_modules` the modules, `lora_alpha` `r` when every rank is
/// `r` (omitted otherwise: each module states its own `.alpha`), `base_model_name_or_path`
/// `base_model`, else the source's, else kohya's `ss_sd_model_name`, `modules_to_save` the whole
/// modules it `carries` beside the source's, and each `reference_*` field of its metadata
/// ([`REFERENCE`]) as JSON: `True`/`False` (Python's) and `true`/`false` a boolean, a JSON number
/// a number, else the string. Kohya's `ss_network_alpha`
/// is never a scale: its loaders, and ComfyUI's, read only `.alpha` tensors (none is `α = r`).
pub(crate) fn adapter_config(
    modules: impl IntoIterator<Item = (String, u64)>,
    metadata: &BTreeMap<String, String>,
    source: Option<&Config>,
    base_model: Option<&str>,
    carries: &BTreeSet<String>,
) -> Config {
    let modules: BTreeMap<String, u64> = modules.into_iter().collect();
    let mut counts: BTreeMap<u64, usize> = BTreeMap::new();
    for rank in modules.values() {
        *counts.entry(*rank).or_default() += 1;
    }
    let r = (counts.iter().rev()).max_by_key(|(_, n)| **n).map_or(0, |(r, _)| *r);
    let mut config = source.cloned().unwrap_or_default();
    config.insert("peft_type".into(), "LORA".into());
    config.entry("r").or_insert(json!(r));
    if !config.contains_key("lora_alpha") && counts.len() == 1 {
        config.insert("lora_alpha".into(), json!(r));
    }
    config.entry("target_modules").or_insert(json!(modules.keys().collect::<Vec<_>>()));
    let base = (base_model.map(str::to_owned))
        .or_else(|| config.get("base_model_name_or_path").and_then(Json::as_str).map(str::to_owned))
        .or_else(|| metadata.get("ss_sd_model_name").cloned());
    if let Some(base) = base {
        config.insert("base_model_name_or_path".into(), json!(base));
    }
    if !carries.is_empty() {
        let mut names: BTreeSet<String> = carries.clone();
        let stated = config.get(SAVED).and_then(Json::as_array).into_iter().flatten().filter_map(Json::as_str);
        names.extend(stated.map(str::to_owned));
        config.insert(SAVED.into(), json!(names));
    }
    for (field, value) in metadata.iter().filter(|(field, _)| field.starts_with(REFERENCE)) {
        let typed = match value.trim() {
            "True" | "true" => Json::Bool(true),
            "False" | "false" => Json::Bool(false),
            v => v.parse::<serde_json::Number>().map_or_else(|_| json!(value), Json::Number),
        };
        config.entry(field.as_str()).or_insert(typed);
    }
    config
}

/// One module's factors: its rank and where its `lora_B` is planned.
struct Module {
    rank: u64,
    b: usize,
}

/// A LoRA component's config, and whether its source stated one (PEFT's keys are then the base
/// model's module names).
pub(crate) struct Adapter {
    pub config: Config,
    pub stated: bool,
}

/// Normalizes, in `planned`, each component holding LoRA factors ([`peft_key`]), and returns its
/// adapter. `sources` is each component's source group; an adapter config file read becomes the
/// component's config and leaves `files`. `set` reads the source files a reading names. A key of
/// a component no table converted (`tabled`, each with the whole modules its table may carry) that
/// is no factor refuses: nothing is left out.
pub(crate) fn normalize(
    planned: &mut Vec<Planned>,
    sources: &BTreeMap<String, &Group>,
    tabled: &BTreeMap<String, BTreeSet<String>>,
    files: &mut BTreeMap<String, Vec<u8>>,
    set: &SourceSet,
) -> Result<BTreeMap<String, Adapter>> {
    let (mut adapters, mut read, mut alphas) = (BTreeMap::new(), BTreeSet::new(), Vec::new());
    for (component, group) in sources {
        let mine: Vec<usize> = (0..planned.len())
            .filter(|i| planned[*i].component == *component)
            .collect();
        if !mine.iter().any(|i| peft_key(&planned[*i].key).is_some_and(|k| k.ends_with(A))) {
            continue;
        }
        // Kohya module names no converter table maps: not PEFT, so a layout no format reads.
        if (mine.iter().map(|i| &planned[*i].key)).any(|k| KOHYA.iter().any(|p| k.starts_with(p))) {
            continue;
        }
        let path = super::join(&group.folder, ADAPTER_CONFIG);
        let source = match (files.get(&path), group.metadata.get(DIFFUSERS_CONFIG)) {
            (Some(bytes), _) => {
                read.insert(path.clone());
                Some(parse(&path, bytes)?)
            }
            (None, Some(text)) => Some(unpacked(component, parse(DIFFUSERS_CONFIG, text.as_bytes())?)),
            (None, None) => None,
        };
        // The whole modules its table carries that it holds: their keys stay as they are.
        let carries: BTreeSet<String> = (tabled.get(component).into_iter().flatten())
            .filter(|m| mine.iter().any(|i| within(&planned[*i].key, m)))
            .cloned()
            .collect();
        let mut seen = BTreeSet::new();
        let mut adapter_names = BTreeMap::new();
        let (mut modules, mut kept, mut magnitudes, mut strays) = (BTreeMap::new(), BTreeSet::new(), BTreeSet::new(), vec![]);
        for i in &mine {
            let p = &mut planned[*i];
            if carries.iter().any(|m| within(&p.key, m)) {
                continue;
            }
            let factor = peft_parts(&p.key);
            let key = match factor {
                Some((module, suffix, _)) => format!("{module}{suffix}"),
                None => match source.as_ref().and_then(|config| saved_key(&p.key, config)) {
                    Some(key) => key,
                    None => {
                        if !tabled.contains_key(component) {
                            strays.push(p.key.clone());
                        }
                        p.key.clone()
                    }
                },
            };
            if !seen.insert(key.clone()) {
                return refuse(Code::DUPLICATE_KEY, format!("{component}: two LoRA keys are {key}"));
            }
            if let Some((module, _, Some(name))) = factor {
                let first = adapter_names.entry(module.to_owned()).or_insert_with(|| name.to_owned());
                if first.as_str() != name {
                    return refuse(
                        Code::ADAPTER_TARGET_UNSUPPORTED,
                        format!("{component}/{module}: LoRA factors name different adapters {first:?} and {name:?}"),
                    );
                }
            }
            p.key = key;
            if let Some(m) = p.key.strip_suffix(MAGNITUDE).map(str::to_owned) {
                magnitude(component, p)?;
                magnitudes.insert(m);
            }
            if let Some(m) = p.key.strip_suffix(A) {
                modules.entry(m.to_owned()).or_insert(Module { rank: 0, b: *i }).rank =
                    p.shape.first().copied().unwrap_or(0);
            } else if let Some(m) = p.key.strip_suffix(B) {
                modules.entry(m.to_owned()).or_insert(Module { rank: 0, b: *i }).b = *i;
            } else if let Some(m) = p.key.strip_suffix(ALPHA) {
                kept.insert(m.to_owned());
            }
        }
        if !strays.is_empty() {
            let shown = strays[..strays.len().min(4)].join(", ");
            return refuse(Code::UNPLACED_KEYS, format!(
                "{component}: {} of its {} keys are no LoRA factor, alpha or DoRA magnitude: {shown}. Keep it unconverted \
                 (--source-format as-is) to store every key as it is", strays.len(), mine.len()));
        }
        if let Some(m) = magnitudes.iter().find(|m| !modules.contains_key(*m)) {
            return refuse(Code::UNPLACED_KEYS, format!("{component}: {m}{MAGNITUDE} has no A and B factor pair to apply"));
        }
        // Each `.alpha` the source holds, as the F32 scalar its loaders read.
        let mut stated: BTreeMap<String, f64> = BTreeMap::new();
        for i in &mine {
            let Some(m) = planned[*i].key.strip_suffix(ALPHA).map(str::to_owned).filter(|m| kept.contains(m)) else { continue };
            let value = scalar(component, &planned[*i], set)?;
            stated.insert(m, value);
            let p = &mut planned[*i];
            let read = Reading::inline((value as f32).to_le_bytes().to_vec(), Dtype::F32);
            (p.dtype, p.shape, p.encoding) = (Dtype::F32, vec![], None);
            p.parts = vec![PlannedPart { role: String::new(), dtype: Dtype::F32, shape: vec![], read }];
        }
        let source = match source {
            Some(source) => Some(fold(component, source, &modules, &kept, &magnitudes, &mut alphas)?),
            None => None,
        };
        // A module with no α gets its rank, as its loaders apply it, stated as its own `.alpha` (xs-183): beside modules that
        // state theirs, and wherever ranks differ, since one `lora_alpha` cannot say it.
        let ranks: BTreeSet<u64> = modules.values().map(|m| m.rank).collect();
        if source.is_none() && (!stated.is_empty() || ranks.len() > 1) {
            for (name, m) in modules.iter().filter(|(name, _)| !kept.contains(*name)) {
                alphas.push((m.b, component.to_owned(), name.clone(), m.rank as f32));
            }
        }
        let ranks = modules.iter().map(|(m, v)| (m.clone(), v.rank));
        let mut config = adapter_config(ranks, &group.metadata, source.as_ref(), None, &carries);
        if !magnitudes.is_empty() {
            config.insert("use_dora".into(), Json::Bool(true));
        }
        let given = source.as_ref().is_some_and(|s| s.contains_key("lora_alpha"));
        if let (false, Some(alpha)) = (given, commonest(&stated)) {
            config.insert("lora_alpha".into(), number(alpha));
        }
        let stated = source.is_some();
        adapters.insert(component.clone(), Adapter { config, stated });
    }
    files.retain(|path, _| !read.contains(path));
    // Each new `.alpha` follows its module's `lora_B`; from the back, so indices hold.
    alphas.sort_by_key(|(at, ..)| std::cmp::Reverse(*at));
    for (at, component, module, alpha) in alphas {
        let part = PlannedPart {
            role: String::new(),
            dtype: Dtype::F32,
            shape: vec![],
            read: Reading::inline(alpha.to_le_bytes().to_vec(), Dtype::F32),
        };
        let p = Planned {
            component,
            key: format!("{module}{ALPHA}"),
            dtype: Dtype::F32,
            shape: vec![],
            encoding: None,
            parts: vec![part],
        };
        planned.insert(at + 1, p);
    }
    Ok(adapters)
}

/// A DoRA magnitude as stored: `[out]`, its `[out, 1]` read as that (the same bytes). Another
/// axis's (LyCORIS' `wd_on_out=False`) is no PEFT DoRA.
fn magnitude(component: &str, p: &mut Planned) -> Result<()> {
    let refused = |why: &str| refuse(Code::ADAPTER_TARGET_UNSUPPORTED, format!("{component}/{}: {why}", p.key));
    if p.encoding.is_some() || p.parts.len() != 1 || !matches!(p.dtype, Dtype::F16 | Dtype::BF16 | Dtype::F32) {
        return refused("a DoRA magnitude is one plain float vector");
    }
    match p.shape.as_slice() {
        [_] => {}
        [out, 1] if *out > 1 => (p.shape, p.parts[0].shape) = (vec![*out], vec![*out]),
        _ => return refused("a DoRA magnitude of another axis than the output's (PEFT's) does not apply"),
    }
    Ok(())
}

/// The value of a one-element tensor, read from its source.
fn scalar(component: &str, p: &Planned, set: &SourceSet) -> Result<f64> {
    let refused = |why: &str| refuse(Code::WRONG_TYPE, format!("{component}/{}: {why}", p.key));
    let (Some(part), true) = (p.parts.first(), p.encoding.is_none() && p.shape.iter().product::<u64>() == 1) else {
        return refused("a LoRA alpha is one plain element");
    };
    let read = &part.read;
    let bytes = match &read.inline {
        Some(bytes) => bytes.clone(),
        None => set.read_at(read.file, read.start, read.len)?,
    };
    let word = |n: usize| {
        let mut w = [0u8; 8];
        w[..n].copy_from_slice(&bytes[..n]);
        u64::from_le_bytes(w)
    };
    let value = match (&read.source, bytes.len()) {
        (Dtype::F64, 8) => f64::from_bits(word(8)),
        (Dtype::F32, 4) => f32::from_bits(word(4) as u32) as f64,
        (Dtype::BF16, 2) => f32::from_bits((word(2) as u32) << 16) as f64,
        (Dtype::F16, 2) => f16(word(2) as u16),
        (Dtype::I64, 8) => word(8) as i64 as f64,
        (Dtype::I32, 4) => word(4) as u32 as i32 as f64,
        _ => return refused(&format!("a {} alpha of {} bytes is no number", read.source, bytes.len())),
    };
    if !value.is_finite() {
        return refused("its alpha is not finite");
    }
    Ok(value)
}

/// An IEEE half's value.
fn f16(bits: u16) -> f64 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let (exponent, fraction) = (((bits >> 10) & 0x1f) as i32, (bits & 0x3ff) as f64);
    sign * match exponent {
        0 => fraction * 2f64.powi(-24),
        31 if fraction == 0.0 => f64::INFINITY,
        31 => f64::NAN,
        e => (1.0 + fraction / 1024.0) * 2f64.powi(e - 15),
    }
}

/// The most frequent of `values` (the smallest among equals), or `None`.
fn commonest(values: &BTreeMap<String, f64>) -> Option<f64> {
    let mut counts: BTreeMap<u64, usize> = BTreeMap::new();
    for v in values.values() {
        *counts.entry(v.to_bits()).or_default() += 1;
    }
    let most = counts.values().copied().max()?;
    (counts.iter().filter(|(_, n)| **n == most))
        .map(|(bits, _)| f64::from_bits(*bits))
        .reduce(f64::min)
}

/// A JSON number: an integer when `value` is one.
fn number(value: f64) -> Json {
    if value.fract() == 0.0 && value.abs() < 9.0e15 { json!(value as i64) } else { json!(value) }
}

/// diffusers' `save_lora_weights` packs each component's `LoraConfig` under the component's name
/// (`transformer.r`, `transformer.lora_alpha`) and its loader unpacks it by that name: this
/// component's fields, else a config that is not packed, as it is.
fn unpacked(component: &str, config: Config) -> Config {
    let prefix = format!("{component}.");
    let mine: Config = (config.iter()).filter_map(|(k, v)| Some((k.strip_prefix(&prefix)?.to_owned(), v.clone()))).collect();
    if mine.is_empty() { config } else { mine }
}

fn parse(what: &str, bytes: &[u8]) -> Result<Config> {
    serde_json::from_slice(bytes).map_err(|e| Refusal {
        code: Code::MALFORMED_JSON,
        detail: format!("{what}: {e}"),
    })
}

/// A PEFT `LoraConfig` with `alpha_pattern` and `use_rslora` folded into each module's `.alpha`
/// (PEFT's scale is `α_m / r_m`, or `α_m / √r_m` with rsLoRA) and emptied, as is `rank_pattern`,
/// each `lora_A`'s rows already.
fn fold(
    component: &str,
    mut config: Config,
    modules: &BTreeMap<String, Module>,
    kept: &BTreeSet<String>,
    magnitudes: &BTreeSet<String>,
    alphas: &mut Vec<(usize, String, String, f32)>,
) -> Result<Config> {
    let unsupported = |why: String| refuse(Code::ADAPTER_TARGET_UNSUPPORTED, format!("{component}: {why}"));
    match config.get("peft_type") {
        None | Some(Json::Null) => {}
        Some(t) if t == "LORA" => {}
        Some(t) => return unsupported(format!("peft_type {t} is not LORA")),
    }
    if config.get("use_dora") == Some(&Json::Bool(true)) {
        if let Some(m) = modules.keys().find(|m| !magnitudes.contains(*m)) {
            return unsupported(format!("use_dora, and {m} holds no {MAGNITUDE}"));
        }
    }
    let number = |what: &str, v: &Json| {
        v.as_f64().ok_or_else(|| Refusal {
            code: Code::WRONG_TYPE,
            detail: format!("{component}: {what} {v} is not a number"),
        })
    };
    let alpha = match config.get("lora_alpha") {
        Some(v) => Some(number("lora_alpha", v)?),
        None => None,
    };
    let mut patterns = Vec::new();
    if let Some(map) = config.get("alpha_pattern").and_then(Json::as_object) {
        for (key, v) in map {
            if key.contains(['*', '+', '?', '[', ']', '(', ')', '{', '}', '|', '^', '$', '\\']) {
                return unsupported(format!("alpha_pattern key {key:?} is a regex, not a module name"));
            }
            patterns.push((key.clone(), number("alpha_pattern", v)?));
        }
    }
    let rslora = config.get("use_rslora") == Some(&Json::Bool(true));
    for (name, m) in modules.iter().filter(|(name, _)| !kept.contains(*name)) {
        let named: BTreeSet<u64> = (patterns.iter())
            .filter(|(key, _)| name == key || name.ends_with(&format!(".{key}")))
            .map(|(_, v)| v.to_bits())
            .collect();
        if named.len() > 1 {
            return unsupported(format!("alpha_pattern names {name} twice, differently"));
        }
        let named = named.first().map(|bits| f64::from_bits(*bits));
        let a = named.or(alpha).unwrap_or(m.rank as f64);
        if named.is_some() || rslora {
            let a = if rslora { a * (m.rank as f64).sqrt() } else { a };
            alphas.push((m.b, component.to_owned(), name.clone(), a as f32));
        }
    }
    for key in ["alpha_pattern", "rank_pattern"] {
        if config.contains_key(key) {
            config.insert(key.into(), json!({}));
        }
    }
    if rslora {
        config.insert("use_rslora".into(), Json::Bool(false));
    }
    Ok(config)
}

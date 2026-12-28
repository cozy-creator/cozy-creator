//! Bounded warm adapter state and PEFT / DoRA / composed-view checkpoint loading.
use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use strassen::adapter::{
    LokrFactor, LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet, LoraTensorRole,
    SafetensorsArchive, canonicalize_module_key, canonicalize_module_key_with_prefixes,
    f16_bits_to_f32, parse_lora_key_with_prefixes,
};
use strassen::author::HostTensor;
use strassen::diffusion::bf16_bits_to_f32;
use strassen::prelude::DType;
use strassen::weights::COMPOSED_ADAPTER_GRAPH_ASSET;
use strassen::{Error, Result};
use tensorfs::format::Dtype as TensorFsDtype;
use tensorfs::store::Checkpoint;

use crate::error::{ModelError, Result as ModelResult};

/// A small LRU of *inactive* stacks. The key must include slot order,
/// checkpoint identities and strengths. The active stack stays in the session.
pub struct AdapterStackCache<K, V> {
    capacity: usize,
    entries: Vec<(K, V)>,
}

impl<K: Eq, V> AdapterStackCache<K, V> {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            entries: Vec::new(),
        }
    }
    pub fn take(&mut self, key: &K) -> Option<V> {
        let idx = self.entries.iter().position(|(k, _)| k == key)?;
        Some(self.entries.remove(idx).1)
    }
    pub fn stash(&mut self, key: K, state: V) {
        if self.capacity == 0 {
            return;
        }
        self.take(&key);
        if self.entries.len() == self.capacity {
            self.entries.remove(0);
        }
        self.entries.push((key, state));
    }

    /// Load first. A failed load must leave both the active key and state intact.
    pub fn swap<E>(
        &mut self,
        active: &mut (K, V),
        key: K,
        load: impl FnOnce() -> std::result::Result<V, E>,
    ) -> std::result::Result<bool, E> {
        if active.0 == key {
            return Ok(true);
        }
        let cached = self.take(&key);
        let hit = cached.is_some();
        let next = match cached {
            Some(v) => v,
            None => load()?,
        };
        let (prev, old) = std::mem::replace(active, (key, next));
        self.stash(prev, old);
        Ok(hit)
    }
}

fn floats(dtype: &str, raw: &[u8]) -> Result<Vec<f32>> {
    match dtype {
        "f32" | "F32" if raw.len().is_multiple_of(4) => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&v| f32::from_le_bytes(v))
            .collect()),
        "f64" | "F64" if raw.len().is_multiple_of(8) => Ok(raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&v| f64::from_le_bytes(v) as f32)
            .collect()),
        "bf16" | "BF16" | "f16" | "F16" if raw.len().is_multiple_of(2) => {
            let convert = if dtype.eq_ignore_ascii_case("bf16") {
                bf16_bits_to_f32
            } else {
                f16_bits_to_f32
            };
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&v| convert(u16::from_le_bytes(v)))
                .collect())
        }
        "i32" | "I32" if raw.len().is_multiple_of(4) => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&v| i32::from_le_bytes(v) as f32)
            .collect()),
        "i64" | "I64" if raw.len().is_multiple_of(8) => Ok(raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&v| i64::from_le_bytes(v) as f32)
            .collect()),
        _ => Err(Error::Weights(format!(
            "invalid PEFT tensor {dtype}, {} bytes",
            raw.len()
        ))),
    }
}

/// Optional per-module row transformation applied to LoRA `up` (`[out, rank]`) and DoRA
/// magnitude (`[out]`) rows when remapping foreign adapter layouts onto canonical weights
/// (e.g. fused QKV splitting or SwiGLU gate/up half-swapping).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoraRowTransform {
    /// Direct 1:1 mapping onto one canonical target module.
    Direct(String),
    /// Split `up` rows (and optional DoRA magnitude) evenly across `N` target modules in order.
    SplitChunks(Vec<String>),
    /// Swap the first and second halves of `up` rows (and optional DoRA magnitude) for one target.
    SwapHalves(String),
    /// Ignore supported linear PEFT roles on this module (handled separately by the caller,
    /// e.g. non-linear AdaLN curve deltas); unsupported LyCORIS roles still fail loudly.
    Skip,
}

fn is_supported_peft_role(role: LoraTensorRole) -> bool {
    matches!(
        role,
        LoraTensorRole::Down
            | LoraTensorRole::Up
            | LoraTensorRole::Alpha
            | LoraTensorRole::DoraMagnitude
    )
}

impl LoraRowTransform {
    fn canonicalize(
        self,
        strip_prefixes: &[&str],
        comp_name: Option<&str>,
        qualify_text_encoders: bool,
    ) -> Self {
        let norm = |raw: String| {
            let t = canonicalize_module_key_with_prefixes(&raw, strip_prefixes);
            if qualify_text_encoders
                && let Some(c) = comp_name
                && matches!(c, "text_encoder" | "text_encoder_2")
            {
                let prefix = format!("{c}.");
                if !t.starts_with(&prefix) {
                    return format!("{prefix}{t}");
                }
            }
            t
        };
        match self {
            Self::Direct(t) => Self::Direct(norm(t)),
            Self::SplitChunks(ts) => Self::SplitChunks(ts.into_iter().map(norm).collect()),
            Self::SwapHalves(t) => Self::SwapHalves(norm(t)),
            Self::Skip => Self::Skip,
        }
    }

    fn pair_key(&self) -> String {
        match self {
            Self::Direct(t) | Self::SwapHalves(t) => t.clone(),
            Self::SplitChunks(ts) => ts.join("\0"),
            Self::Skip => String::new(),
        }
    }

    fn is_excluded_for_role(&self, exclude_targets: &[&str], role: LoraTensorRole) -> bool {
        match self {
            Self::Direct(t) | Self::SwapHalves(t) => exclude_targets.contains(&t.as_str()),
            Self::SplitChunks(ts) => {
                !ts.is_empty() && ts.iter().all(|t| exclude_targets.contains(&t.as_str()))
            }
            Self::Skip => is_supported_peft_role(role),
        }
    }
}

fn swap_halves<T: Clone>(slice: &[T]) -> Vec<T> {
    let half = slice.len() / 2;
    let mut out = Vec::with_capacity(slice.len());
    out.extend_from_slice(&slice[half..]);
    out.extend_from_slice(&slice[..half]);
    out
}

/// Options controlling how [`parse_checkpoint_peft_lora`] and [`parse_safetensors_peft_lora`]
/// scan a TensorFS [`Checkpoint`] or `.safetensors` archive.
#[derive(Debug, Clone, Copy)]
pub struct PeftParseOptions<'a> {
    pub component: Option<&'a str>,
    pub key_prefix: Option<&'a str>,
    pub exclude_targets: &'a [&'a str],
    pub strip_prefixes: &'a [&'a str],
    pub qualify_text_encoders: bool,
    pub checkpoint_wide_alpha_only: bool,
    pub label: &'a str,
}

impl Default for PeftParseOptions<'_> {
    fn default() -> Self {
        Self {
            component: None,
            key_prefix: None,
            exclude_targets: &[],
            strip_prefixes: &[],
            qualify_text_encoders: false,
            checkpoint_wide_alpha_only: false,
            label: "LoRA",
        }
    }
}

struct PeftPair {
    transform: LoraRowTransform,
    down: Option<(Vec<usize>, Vec<f32>)>,
    up: Option<(Vec<usize>, Vec<f32>)>,
    alpha: Option<f32>,
    config_alpha: Option<f32>,
    dora_mag: Option<(Vec<usize>, Vec<f32>)>,
    format: Option<LoraFormat>,
    adapter_slot: Option<Option<String>>,
}

impl PeftPair {
    fn new(transform: LoraRowTransform) -> Self {
        Self {
            transform,
            down: None,
            up: None,
            alpha: None,
            config_alpha: None,
            dora_mag: None,
            format: None,
            adapter_slot: None,
        }
    }
}

const ADAPTER_CONFIG_ASSETS: &[&str] = &[
    "adapter_config.json",
    "transformer/adapter_config.json",
    "unet/adapter_config.json",
    "model/adapter_config.json",
];

fn merge_lora_format(cur: LoraFormat, next: LoraFormat) -> LoraFormat {
    match (cur, next) {
        (LoraFormat::Dora, _) | (_, LoraFormat::Dora) => LoraFormat::Dora,
        (LoraFormat::StandardLora, other) => other,
        (other, _) => other,
    }
}

fn parse_json_alpha(val: &Value, context: &str) -> Result<Option<f32>> {
    if val.is_null() {
        return Ok(None);
    }
    let alpha = val
        .as_f64()
        .ok_or_else(|| Error::Weights(format!("{context}: expected numeric alpha, got {val}")))?
        as f32;
    if !alpha.is_finite() {
        return Err(Error::Weights(format!("{context}: non-finite alpha {val}")));
    }
    Ok(Some(alpha))
}

fn component_config_alpha(ck: &Checkpoint, comp: &tensorfs::format::Component) -> Result<Option<f32>> {
    if let Some(val) = comp.config.get("lora_alpha")
        && let Some(alpha) = parse_json_alpha(val, &format!("{}.config.lora_alpha", comp.name))?
    {
        return Ok(Some(alpha));
    }
    for asset_name in ADAPTER_CONFIG_ASSETS {
        if !comp.assets.contains_key(*asset_name) {
            continue;
        }
        let bytes = ck
            .asset(&comp.name, asset_name)
            .map_err(|e| Error::Weights(format!("read {}/{asset_name}: {e}", comp.name)))?;
        let val: Value = serde_json::from_slice(&bytes)
            .map_err(|e| Error::Weights(format!("invalid JSON in {}/{asset_name}: {e}", comp.name)))?;
        if let Some(raw) = val.get("lora_alpha")
            && let Some(alpha) = parse_json_alpha(raw, &format!("{}/{asset_name} lora_alpha", comp.name))?
        {
            return Ok(Some(alpha));
        }
    }
    Ok(None)
}

fn collect_component_module_alphas(
    comp: &tensorfs::format::Component,
    strip_prefixes: &[&str],
    normalize: &impl Fn(&str, &str) -> String,
    per_comp: &mut BTreeMap<String, f32>,
    fallback: &mut BTreeMap<String, f32>,
) -> Result<()> {
    let Some(mods) = comp.config.get("modules").filter(|v| !v.is_null()) else {
        return Ok(());
    };
    let obj = mods.as_object().ok_or_else(|| {
        Error::Weights(format!("{}.config.modules: expected object, got {mods}", comp.name))
    })?;
    for (mod_name, mod_cfg) in obj {
        if mod_cfg.is_null() {
            continue;
        }
        let cfg_obj = mod_cfg.as_object().ok_or_else(|| {
            Error::Weights(format!(
                "{}.config.modules.{mod_name}: expected object, got {mod_cfg}",
                comp.name
            ))
        })?;
        if let Some(raw) = cfg_obj.get("alpha")
            && let Some(alpha) =
                parse_json_alpha(raw, &format!("{}.config.modules.{mod_name}.alpha", comp.name))?
        {
            let norm = normalize(
                &comp.name,
                &canonicalize_module_key_with_prefixes(mod_name, strip_prefixes),
            );
            if !norm.is_empty() {
                per_comp.entry(norm.clone()).or_insert(alpha);
                if mod_name != &norm {
                    per_comp.entry(mod_name.clone()).or_insert(alpha);
                }
                fallback.entry(norm).or_insert(alpha);
            }
        }
    }
    Ok(())
}

/// Read validated component-level `lora_alpha` (from `comp.config` or `adapter_config.json`)
/// and normalized per-module `config.modules.<target>.alpha` overrides across one or all
/// components of a TensorFS [`Checkpoint`].
pub fn read_checkpoint_component_alphas(
    ck: &Checkpoint,
    component: Option<&str>,
    strip_prefixes: &[&str],
    normalize: impl Fn(&str, &str) -> String,
) -> Result<(Option<f32>, BTreeMap<String, f32>)> {
    let components: Vec<&tensorfs::format::Component> = match component {
        Some(comp_name) => vec![ck.component(comp_name).map_err(|e| {
            Error::Weights(format!("checkpoint missing `{comp_name}` component: {e}"))
        })?],
        None => ck.components().iter().collect(),
    };
    let mut shared_alpha = None;
    let mut module_alphas = BTreeMap::new();
    let mut fallback = BTreeMap::new();
    for comp in components {
        shared_alpha = shared_alpha.or(component_config_alpha(ck, comp)?);
        collect_component_module_alphas(
            comp,
            strip_prefixes,
            &normalize,
            &mut module_alphas,
            &mut fallback,
        )?;
    }
    Ok((shared_alpha, module_alphas))
}

fn parallel_decode_jobs<J: Sync, T: Send>(
    label: &str,
    name: &str,
    jobs: &[J],
    decode_one: &(dyn Fn(&J) -> Result<T> + Sync),
) -> Result<Vec<T>> {
    if jobs.len() >= 16 {
        let workers = jobs.len().min(8);
        let chunk_len = jobs.len().div_ceil(workers);
        std::thread::scope(|scope| {
            let handles: Vec<_> = jobs
                .chunks(chunk_len)
                .map(|sub| scope.spawn(move || sub.iter().map(decode_one).collect::<Result<Vec<_>>>()))
                .collect();
            let mut out = Vec::with_capacity(jobs.len());
            for h in handles {
                out.extend(h.join().map_err(|_| {
                    Error::Weights(format!("{label} {name:?}: parallel tensor decode panicked"))
                })??);
            }
            Ok(out)
        })
    } else {
        jobs.iter().map(decode_one).collect()
    }
}

fn strip_key_prefix<'a>(key: &'a str, prefix: Option<&str>) -> Option<&'a str> {
    match prefix {
        Some(p) if !p.is_empty() => key.strip_prefix(p),
        _ => Some(key),
    }
}

fn finalize_peft_pairs(
    name: &str,
    strength: f32,
    opts: &PeftParseOptions<'_>,
    pairs: BTreeMap<String, PeftPair>,
) -> Result<Option<LoraAdapter>> {
    if pairs.is_empty() {
        return Ok(None);
    }
    let mut layers = Vec::with_capacity(pairs.len());
    let mut adapter_format: Option<LoraFormat> = None;
    for (pair_key, pair) in pairs {
        let (ds, down) = pair.down.ok_or_else(|| {
            Error::Weights(format!(
                "{} {name:?} target {pair_key:?} missing down matrix",
                opts.label
            ))
        })?;
        let (us, up) = pair.up.ok_or_else(|| {
            Error::Weights(format!(
                "{} {name:?} target {pair_key:?} missing up matrix",
                opts.label
            ))
        })?;
        if ds.len() != 2 || us.len() != 2 || ds[0] != us[1] || ds.contains(&0) || us.contains(&0) {
            return Err(Error::Weights(format!(
                "{} {name:?} target {pair_key:?} invalid shapes down={ds:?} up={us:?}",
                opts.label
            )));
        }
        let (rank, in_f, out_f) = (ds[0], ds[1], us[0]);
        let dora_mag = match pair.dora_mag {
            Some((ms, mv)) => {
                let valid = (ms.len() == 1 && ms[0] == out_f)
                    || (ms.len() == 2 && ms[0] == out_f && ms[1] == 1);
                if !valid {
                    return Err(Error::Weights(format!(
                        "{} {name:?} target {pair_key:?}: DoRA magnitude shape {ms:?} != out_features={out_f}",
                        opts.label
                    )));
                }
                Some(mv)
            }
            None => None,
        };
        let alpha = pair.alpha.or(pair.config_alpha).unwrap_or(rank as f32);
        let layer_format = if dora_mag.is_some() {
            LoraFormat::Dora
        } else {
            pair.format.unwrap_or(LoraFormat::DiffusersLora)
        };
        adapter_format = Some(
            adapter_format.map_or(layer_format, |cur| merge_lora_format(cur, layer_format)),
        );
        match pair.transform {
            LoraRowTransform::Direct(target) => {
                if !opts.exclude_targets.contains(&target.as_str()) {
                    layers.push(LoraLayerDelta::new(
                        target,
                        in_f,
                        out_f,
                        rank,
                        alpha,
                        down,
                        up,
                        dora_mag,
                        layer_format,
                    )?);
                }
            }
            LoraRowTransform::SplitChunks(targets) => {
                let n = targets.len();
                if n == 0 || !out_f.is_multiple_of(n) {
                    return Err(Error::Weights(format!(
                        "{} {name:?} split target {pair_key:?}: out_features={out_f} not divisible by {n}",
                        opts.label
                    )));
                }
                let chunk_rows = out_f / n;
                let up_chunk = chunk_rows.checked_mul(rank).ok_or_else(|| {
                    Error::Weights(format!(
                        "{} {name:?} split target {pair_key:?} size overflow",
                        opts.label
                    ))
                })?;
                for (idx, target) in targets.into_iter().enumerate() {
                    if opts.exclude_targets.contains(&target.as_str()) {
                        continue;
                    }
                    let up_slice = up[idx * up_chunk..(idx + 1) * up_chunk].to_vec();
                    let mag_slice = dora_mag
                        .as_ref()
                        .map(|m| m[idx * chunk_rows..(idx + 1) * chunk_rows].to_vec());
                    layers.push(LoraLayerDelta::new(
                        target,
                        in_f,
                        chunk_rows,
                        rank,
                        alpha,
                        down.clone(),
                        up_slice,
                        mag_slice,
                        layer_format,
                    )?);
                }
            }
            LoraRowTransform::SwapHalves(target) => {
                if !out_f.is_multiple_of(2) {
                    return Err(Error::Weights(format!(
                        "{} {name:?} swap-halves target {target:?}: out_features={out_f} must be even",
                        opts.label
                    )));
                }
                if !opts.exclude_targets.contains(&target.as_str()) {
                    let swapped_up = swap_halves(&up);
                    let swapped_mag = dora_mag.map(|m| swap_halves(&m));
                    layers.push(LoraLayerDelta::new(
                        target,
                        in_f,
                        out_f,
                        rank,
                        alpha,
                        down,
                        swapped_up,
                        swapped_mag,
                        layer_format,
                    )?);
                }
            }
            LoraRowTransform::Skip => {}
        }
    }
    if layers.is_empty() {
        return Ok(None);
    }
    Ok(Some(LoraAdapter::from_layers(
        name,
        adapter_format.unwrap_or(LoraFormat::DiffusersLora),
        strength,
        layers,
    )))
}

struct RegisteredRole {
    pair_key: String,
    role: LoraTensorRole,
}

fn register_peft_role(
    name: &str,
    opts: &PeftParseOptions<'_>,
    pairs: &mut BTreeMap<String, PeftPair>,
    seen_roles: &mut BTreeMap<(String, u8), ()>,
    tensor_key: &str,
    parsed: &strassen::adapter::ParsedLoraKey,
    transform: LoraRowTransform,
    cfg_alpha: Option<f32>,
) -> Result<RegisteredRole> {
    let role_tag = match parsed.role {
        LoraTensorRole::Down => 0u8,
        LoraTensorRole::Up => 1,
        LoraTensorRole::Alpha => 2,
        LoraTensorRole::DoraMagnitude => 3,
        LoraTensorRole::LokrW1
        | LoraTensorRole::LokrW2
        | LoraTensorRole::LokrW1A
        | LoraTensorRole::LokrW1B
        | LoraTensorRole::LokrW2A
        | LoraTensorRole::LokrW2B
        | LoraTensorRole::LokrT2
        | LoraTensorRole::LokrRows => {
            return Err(Error::Unsupported(format!(
                "{} {name:?} tensor {tensor_key:?}: runtime LyCORIS LoKr ({:?}) requires offline weight baking",
                opts.label, parsed.role
            )));
        }
        other => {
            return Err(Error::Weights(format!(
                "{} {name:?} tensor {tensor_key:?}: unsupported PEFT role {other:?}",
                opts.label
            )));
        }
    };
    let pair_key = transform.pair_key();
    let pair = pairs
        .entry(pair_key.clone())
        .or_insert_with(|| PeftPair::new(transform));
    if parsed.role != LoraTensorRole::Alpha {
        match &pair.adapter_slot {
            None => pair.adapter_slot = Some(parsed.adapter_slot.clone()),
            Some(prev) if prev != &parsed.adapter_slot => {
                return Err(Error::Weights(format!(
                    "{} {name:?} target {pair_key:?} has conflicting adapter slots {prev:?} vs {:?} (tensor {tensor_key:?})",
                    opts.label, parsed.adapter_slot
                )));
            }
            Some(_) => {}
        }
    }
    if seen_roles.insert((pair_key.clone(), role_tag), ()).is_some() {
        return Err(Error::Weights(format!(
            "{} {name:?} target {pair_key:?} has duplicate {:?} tensor {tensor_key:?}",
            opts.label, parsed.role
        )));
    }
    pair.config_alpha = pair.config_alpha.or(cfg_alpha);
    pair.format = Some(
        pair.format
            .map_or(parsed.format, |cur| merge_lora_format(cur, parsed.format)),
    );
    Ok(RegisteredRole {
        pair_key,
        role: parsed.role,
    })
}

fn apply_decoded_peft_role(
    name: &str,
    opts: &PeftParseOptions<'_>,
    pairs: &mut BTreeMap<String, PeftPair>,
    pair_key: &str,
    tensor_key: &str,
    role: LoraTensorRole,
    shape: Vec<usize>,
    vals: Vec<f32>,
) -> Result<()> {
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(Error::Weights(format!(
            "{} {name:?} tensor {tensor_key:?}: contains non-finite value",
            opts.label
        )));
    }
    let pair = pairs.get_mut(pair_key).expect("pair registered");
    match role {
        LoraTensorRole::Down => pair.down = Some((shape, vals)),
        LoraTensorRole::Up => pair.up = Some((shape, vals)),
        LoraTensorRole::Alpha => {
            if vals.len() != 1 || !vals[0].is_finite() {
                return Err(Error::Weights(format!(
                    "{} {name:?} tensor {tensor_key:?}: expected finite scalar alpha, got len={} val={:?}",
                    opts.label,
                    vals.len(),
                    vals.first()
                )));
            }
            pair.alpha = Some(vals[0]);
        }
        LoraTensorRole::DoraMagnitude => pair.dora_mag = Some((shape, vals)),
        _ => unreachable!(),
    }
    Ok(())
}

/// Parse one PEFT / Diffusers / Kohya / DoRA adapter from a TensorFS [`Checkpoint`], applying
/// per-module [`LoraRowTransform`] rules (`Direct`, `SplitChunks`, `SwapHalves`) and parallel
/// multi-tensor decoding.
pub fn parse_checkpoint_peft_lora_with_transforms(
    name: &str,
    ck: &Checkpoint,
    strength: f32,
    opts: &PeftParseOptions<'_>,
    map_target: impl Fn(&str) -> LoraRowTransform,
) -> Result<Option<LoraAdapter>> {
    if !strength.is_finite() {
        return Err(Error::Weights(format!(
            "{} {name:?}: non-finite LoRA strength {strength}",
            opts.label
        )));
    }
    let components: Vec<&tensorfs::format::Component> = match opts.component {
        Some(comp_name) => vec![ck.component(comp_name).map_err(|e| {
            Error::Weights(format!("checkpoint missing `{comp_name}` component: {e}"))
        })?],
        None => ck.components().iter().collect(),
    };
    let resolve_transform = |comp_name: &str, raw_target: &str| -> LoraRowTransform {
        map_target(raw_target).canonicalize(
            opts.strip_prefixes,
            Some(comp_name),
            opts.qualify_text_encoders,
        )
    };
    let normalize_for_alpha = |comp_name: &str, raw_target: &str| -> String {
        resolve_transform(comp_name, raw_target).pair_key()
    };

    let has_any_lora = components.iter().any(|comp| {
        comp.tensors.iter().any(|t| {
            strip_key_prefix(&t.key, opts.key_prefix)
                .and_then(|eff| parse_lora_key_with_prefixes(eff, opts.strip_prefixes))
                .is_some_and(|p| {
                    !resolve_transform(&comp.name, &p.target_module)
                        .is_excluded_for_role(opts.exclude_targets, p.role)
                })
        })
    });
    if !has_any_lora {
        return Ok(None);
    }

    let mut comp_alphas = Vec::with_capacity(components.len());
    let mut comp_module_alphas = Vec::with_capacity(components.len());
    let mut shared_alpha = None;
    let mut fallback_module_alphas = BTreeMap::new();
    for comp in &components {
        let alpha = component_config_alpha(ck, comp)?;
        shared_alpha = shared_alpha.or(alpha);
        comp_alphas.push(alpha);
        let mut per_comp = BTreeMap::new();
        collect_component_module_alphas(
            comp,
            opts.strip_prefixes,
            &normalize_for_alpha,
            &mut per_comp,
            &mut fallback_module_alphas,
        )?;
        comp_module_alphas.push(per_comp);
    }

    struct CkJob<'a> {
        comp_name: &'a str,
        tensor: &'a tensorfs::format::Tensor,
        pair_key: String,
        role: LoraTensorRole,
    }
    let mut pairs = BTreeMap::<String, PeftPair>::new();
    let mut seen_roles = BTreeMap::<(String, u8), ()>::new();
    let mut jobs: Vec<CkJob<'_>> = Vec::new();

    for ((comp, comp_alpha), per_comp_mods) in components
        .iter()
        .zip(comp_alphas)
        .zip(comp_module_alphas.iter())
    {
        for tensor in &comp.tensors {
            let Some(eff_key) = strip_key_prefix(&tensor.key, opts.key_prefix) else {
                continue;
            };
            let Some(parsed) = parse_lora_key_with_prefixes(eff_key, opts.strip_prefixes) else {
                continue;
            };
            let transform = resolve_transform(&comp.name, &parsed.target_module);
            if transform.is_excluded_for_role(opts.exclude_targets, parsed.role) {
                continue;
            }
            let pkey = transform.pair_key();
            let cfg_alpha = if opts.checkpoint_wide_alpha_only {
                shared_alpha
            } else {
                per_comp_mods
                    .get(&pkey)
                    .or_else(|| fallback_module_alphas.get(&pkey))
                    .copied()
                    .or(comp_alpha)
                    .or(shared_alpha)
            };
            let reg = register_peft_role(
                name,
                opts,
                &mut pairs,
                &mut seen_roles,
                &tensor.key,
                &parsed,
                transform,
                cfg_alpha,
            )?;
            jobs.push(CkJob {
                comp_name: &comp.name,
                tensor,
                pair_key: reg.pair_key,
                role: reg.role,
            });
        }
    }

    let decoded = parallel_decode_jobs(opts.label, name, &jobs, &|job| {
        let raw = ck.read(job.comp_name, &job.tensor.key).map_err(|e| {
            strassen::weights::describe_checkpoint_read_error(
                ck,
                job.comp_name,
                Some(&format!("{} {name}", opts.label)),
                Some(&job.tensor.key),
                None,
                e,
            )
        })?;
        let (shape, vals) = decode_checkpoint_tensor_f32(
            &job.tensor.key,
            &job.tensor.dtype,
            &job.tensor.shape,
            &raw,
        )?;
        Ok((job.pair_key.clone(), job.tensor.key.as_str(), job.role, shape, vals))
    })?;
    for (pair_key, tensor_key, role, shape, vals) in decoded {
        apply_decoded_peft_role(
            name,
            opts,
            &mut pairs,
            &pair_key,
            tensor_key,
            role,
            shape,
            vals,
        )?;
    }

    finalize_peft_pairs(name, strength, opts, pairs)
}

/// Parse one PEFT / Diffusers / Kohya / DoRA adapter from a TensorFS [`Checkpoint`].
///
/// Enforces `adapter_slot` consistency across factor roles, refuses duplicate
/// `Down`/`Up`/`Alpha`/`DoraMagnitude` tensors, validates scalar finite `.alpha` tensors, and
/// requires finite numeric `lora_alpha` / `modules.<target>.alpha` JSON config entries.
pub fn parse_checkpoint_peft_lora(
    name: &str,
    ck: &Checkpoint,
    strength: f32,
    opts: &PeftParseOptions<'_>,
    normalize_target: impl Fn(&str) -> String,
) -> Result<Option<LoraAdapter>> {
    parse_checkpoint_peft_lora_with_transforms(name, ck, strength, opts, |raw| {
        LoraRowTransform::Direct(normalize_target(raw))
    })
}

/// Parse one PEFT / Diffusers / Kohya / DoRA adapter directly from `.safetensors` bytes via
/// [`SafetensorsArchive`], sharing the exact same key validation, parallel decoding, and
/// [`LoraRowTransform`] rules as [`parse_checkpoint_peft_lora_with_transforms`].
pub fn parse_safetensors_peft_lora(
    name: &str,
    bytes: &[u8],
    strength: f32,
    opts: &PeftParseOptions<'_>,
    map_target: impl Fn(&str) -> LoraRowTransform,
) -> Result<Option<LoraAdapter>> {
    if !strength.is_finite() {
        return Err(Error::Weights(format!(
            "{} {name:?}: non-finite LoRA strength {strength}",
            opts.label
        )));
    }
    let archive = SafetensorsArchive::from_bytes(bytes).map_err(|e| {
        Error::Weights(format!("{} {name:?}: invalid safetensors: {e}", opts.label))
    })?;

    struct StJob<'a> {
        key: &'a str,
        pair_key: String,
        role: LoraTensorRole,
    }
    let mut pairs = BTreeMap::<String, PeftPair>::new();
    let mut seen_roles = BTreeMap::<(String, u8), ()>::new();
    let mut jobs: Vec<StJob<'_>> = Vec::new();

    for key in archive.names() {
        let Some(eff_key) = strip_key_prefix(key, opts.key_prefix) else {
            continue;
        };
        let Some(parsed) = parse_lora_key_with_prefixes(eff_key, opts.strip_prefixes) else {
            continue;
        };
        let transform = map_target(&parsed.target_module).canonicalize(
            opts.strip_prefixes,
            None,
            opts.qualify_text_encoders,
        );
        if transform.is_excluded_for_role(opts.exclude_targets, parsed.role) {
            continue;
        }
        let reg = register_peft_role(
            name,
            opts,
            &mut pairs,
            &mut seen_roles,
            key,
            &parsed,
            transform,
            None,
        )?;
        jobs.push(StJob {
            key,
            pair_key: reg.pair_key,
            role: reg.role,
        });
    }
    if jobs.is_empty() {
        return Ok(None);
    }

    let decoded = parallel_decode_jobs(opts.label, name, &jobs, &|job| {
        let (shape, vals) = archive.read_f32(job.key)?;
        Ok((job.pair_key.clone(), job.key, job.role, shape.to_vec(), vals))
    })?;
    for (pair_key, tensor_key, role, shape, vals) in decoded {
        apply_decoded_peft_role(
            name,
            opts,
            &mut pairs,
            &pair_key,
            tensor_key,
            role,
            shape,
            vals,
        )?;
    }

    finalize_peft_pairs(name, strength, opts, pairs)
}

/// Validate that every target module in `adapter` exists in `base_component` with matching 2D
/// `[out_features, in_features]` weight shape.
pub fn validate_lora_adapter_against_component(
    adapter: &LoraAdapter,
    base_component: &tensorfs::format::Component,
) -> Result<()> {
    for target in adapter.target_modules() {
        let layer = adapter.get(target).ok_or_else(|| {
            Error::Weights(format!("invalid adapter {:?} target {target:?}", adapter.name))
        })?;
        let base = strassen::weights::resolve_component_tensor(
            base_component,
            &format!("{target}.weight"),
        )
        .ok_or_else(|| {
            Error::Weights(format!(
                "adapter {:?} target {target:?} missing from component {:?}",
                adapter.name, base_component.name
            ))
        })?;
        if base.shape != [layer.out_features as u64, layer.in_features as u64] {
            return Err(Error::Weights(format!(
                "adapter {:?} target {target:?} expects [{}, {}], got {:?}",
                adapter.name, layer.out_features, layer.in_features, base.shape
            )));
        }
    }
    Ok(())
}

/// Validate that every target module across all adapters in `lora_set` exists in `base_component`
/// with matching 2D `[out_features, in_features]` weight shape.
pub fn validate_lora_against_component(
    lora_set: &LoraSet,
    base_component: &tensorfs::format::Component,
) -> Result<()> {
    for adapter in lora_set.adapters() {
        validate_lora_adapter_against_component(adapter, base_component)?;
    }
    Ok(())
}

/// Load one standard PEFT adapter. Specialized overlays (e.g. `modules_to_save`)
/// are left to the model. Reject incomplete, duplicate, or ambiguous low-rank pairs.
pub fn load_peft_lora_from_checkpoint(
    name: &str,
    ck: &Checkpoint,
    strength: f32,
    normalize_target: impl Fn(&str) -> String,
) -> Result<Option<LoraAdapter>> {
    parse_checkpoint_peft_lora(name, ck, strength, &PeftParseOptions::default(), normalize_target)
}

/// Load a PEFT overlay that resolves a single checkpoint-wide `lora_alpha` (overridden by scalar
/// `.alpha` tensors) while ignoring non-LoRA tensors such as `modules_to_save`.
pub fn load_peft_overlay(
    name: &str,
    ck: &Checkpoint,
    strength: f32,
    normalize_target: impl Fn(&str) -> String,
    label: &str,
) -> Result<Option<LoraAdapter>> {
    let opts = PeftParseOptions {
        checkpoint_wide_alpha_only: true,
        label,
        ..Default::default()
    };
    parse_checkpoint_peft_lora(name, ck, strength, &opts, normalize_target)
}

/// Decode raw TensorFS tensor bytes (`F32` / `BF16` / `F16` / `F64` / `I32` / `I64`) into
/// `(shape, f32_values)`.
pub fn decode_checkpoint_tensor_f32(
    key: &str,
    dtype: &TensorFsDtype,
    raw_shape: &[u64],
    raw: &[u8],
) -> Result<(Vec<usize>, Vec<f32>)> {
    let shape: Vec<usize> = raw_shape.iter().map(|&d| d as usize).collect();
    let expected_elems: usize = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| Error::Weights(format!("tensor {key:?} shape {shape:?} overflow")))?;
    let vals = floats(dtype.name(), raw)
        .map_err(|e| Error::Weights(format!("decode tensor {key:?}: {e}")))?;
    if vals.len() != expected_elems {
        return Err(Error::Weights(format!(
            "tensor {key:?} decoded {} elems != shape {shape:?} ({expected_elems})",
            vals.len()
        )));
    }
    Ok((shape, vals))
}

/// Decode raw TensorFS `I32` or `I64` tensor bytes into `(shape, i32_values)` with overflow checks.
pub fn decode_checkpoint_tensor_i32(
    key: &str,
    dtype: &TensorFsDtype,
    raw_shape: &[u64],
    raw: &[u8],
) -> Result<(Vec<usize>, Vec<i32>)> {
    let shape: Vec<usize> = raw_shape.iter().map(|&d| d as usize).collect();
    let expected_elems: usize = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| Error::Weights(format!("tensor {key:?} shape {shape:?} overflow")))?;
    let vals: Vec<i32> = match dtype.name() {
        "I32" | "i32" if raw.len().is_multiple_of(4) => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_le_bytes(c))
            .collect(),
        "I64" | "i64" if raw.len().is_multiple_of(8) => raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| {
                let v = i64::from_le_bytes(c);
                i32::try_from(v)
                    .map_err(|_| Error::Weights(format!("tensor {key:?}: i64 {v} overflows i32")))
            })
            .collect::<Result<Vec<_>>>()?,
        other => {
            return Err(Error::Weights(format!(
                "tensor {key:?}: expected I32/I64, got {other} ({} bytes)",
                raw.len()
            )));
        }
    };
    if vals.len() != expected_elems {
        return Err(Error::Weights(format!(
            "tensor {key:?} decoded {} i32 elems != shape {shape:?} ({expected_elems})",
            vals.len()
        )));
    }
    Ok((shape, vals))
}

/// Read an `I32` or `I64` tensor from a [`SafetensorsArchive`] into `(shape, i32_values)`.
pub fn safetensors_read_i32(
    archive: &SafetensorsArchive<'_>,
    key: &str,
) -> Result<(Vec<usize>, Vec<i32>)> {
    let view = archive.tensor(key)?;
    let vals = match view.dtype {
        DType::I32 => view.to_i32_vec()?,
        DType::I64 => view
            .to_i64_vec()?
            .into_iter()
            .map(|v| {
                i32::try_from(v).map_err(|_| {
                    Error::Weights(format!("safetensors tensor {key:?}: i64 {v} overflows i32"))
                })
            })
            .collect::<Result<Vec<_>>>()?,
        other => {
            return Err(Error::Weights(format!(
                "safetensors tensor {key:?}: expected I32/I64, got {other}"
            )));
        }
    };
    Ok((view.shape.to_vec(), vals))
}

/// Assemble a validated [`LokrFactor`] from either a full 2D factor or a decomposed `(a, b)` pair.
pub fn assemble_lokr_factor(
    adapter_name: &str,
    module: &str,
    label: &str,
    full: Option<(Vec<usize>, Vec<f32>)>,
    a: Option<(Vec<usize>, Vec<f32>)>,
    b: Option<(Vec<usize>, Vec<f32>)>,
) -> Result<LokrFactor> {
    match (full, a, b) {
        (Some((s, data)), None, None) if s.len() == 2 && s[0] > 0 && s[1] > 0 => {
            LokrFactor::full(s[0], s[1], data)
        }
        (None, Some((sa, da)), Some((sb, db)))
            if sa.len() == 2
                && sb.len() == 2
                && sa[0] > 0
                && sa[1] > 0
                && sb[0] > 0
                && sb[1] > 0
                && sa[1] == sb[0] =>
        {
            LokrFactor::decomposed(sa[0], sb[1], sa[1], da, db)
        }
        _ => Err(Error::Weights(format!(
            "LoKr adapter {adapter_name:?} {module:?}.{label}: must supply either non-empty 2D full tensor or matching ({label}_a, {label}_b) pair"
        ))),
    }
}

/// Parse a 5D `[1, expected_channels, T, H, W]` video latent tensor (plus optional
/// `__metadata__.text` prompt string) from raw `.safetensors` bytes using Strassen's hardened
/// [`SafetensorsArchive`] parser.
pub fn load_safetensors_5d_latents_f32(
    bytes: &[u8],
    tensor_key: &str,
    expected_channels: usize,
) -> ModelResult<([usize; 5], Vec<f32>, Option<String>)> {
    let archive = SafetensorsArchive::from_bytes(bytes)
        .map_err(|e| ModelError::InvalidInput(format!("invalid latents safetensors: {e}")))?;
    let text_meta = archive
        .metadata_str("text")
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());
    let (raw_shape, vals) = archive.read_f32(tensor_key).map_err(|e| {
        ModelError::InvalidInput(format!(
            "failed to read `{tensor_key}` from safetensors: {e}"
        ))
    })?;
    let shape: [usize; 5] = raw_shape.try_into().map_err(|_| {
        ModelError::InvalidInput(format!(
            "expected 5D [1, {expected_channels}, T, H, W] `{tensor_key}` tensor, got rank {}",
            raw_shape.len()
        ))
    })?;
    if shape[0] != 1
        || shape[1] != expected_channels
        || shape[2] == 0
        || shape[3] == 0
        || shape[4] == 0
    {
        return Err(ModelError::InvalidInput(format!(
            "unexpected `{tensor_key}` shape {shape:?} (expected [1, {expected_channels}, T>0, H>0, W>0])"
        )));
    }
    Ok((shape, vals, text_meta))
}

/// Serialize `F32` tensors and `__metadata__` into a standard `.safetensors` byte buffer bounded
/// by `max_bytes`.
pub fn encode_f32_safetensors(
    metadata: &BTreeMap<String, String>,
    tensors: &[(&str, &[usize], &[f32])],
    max_bytes: usize,
) -> Result<Vec<u8>> {
    let mut header_map = serde_json::Map::new();
    if !metadata.is_empty() {
        let meta_obj: serde_json::Map<String, Value> = metadata
            .iter()
            .map(|(k, v)| (k.clone(), Value::String(v.clone())))
            .collect();
        header_map.insert("__metadata__".to_owned(), Value::Object(meta_obj));
    }

    let mut body_offset = 0usize;
    let mut raw_body = Vec::new();
    for &(name, shape, data) in tensors {
        let expected_elems = shape
            .iter()
            .copied()
            .try_fold(1usize, usize::checked_mul)
            .ok_or_else(|| Error::Weights(format!("safetensors {name:?} shape overflow")))?;
        if data.len() != expected_elems {
            return Err(Error::Weights(format!(
                "safetensors {name:?}: {} floats != shape {shape:?} ({expected_elems})",
                data.len()
            )));
        }
        let nbytes = data
            .len()
            .checked_mul(4)
            .ok_or_else(|| Error::Weights(format!("safetensors {name:?} byte length overflow")))?;
        let start = body_offset;
        let end = start
            .checked_add(nbytes)
            .ok_or_else(|| Error::Weights(format!("safetensors {name:?} offset overflow")))?;
        body_offset = end;
        header_map.insert(
            name.to_owned(),
            serde_json::json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
        raw_body.reserve(nbytes);
        for &x in data {
            raw_body.extend_from_slice(&x.to_le_bytes());
        }
    }

    let header_bytes = serde_json::to_vec(&Value::Object(header_map))
        .map_err(|e| Error::Weights(format!("encode safetensors header: {e}")))?;
    let total_len = 8usize
        .checked_add(header_bytes.len())
        .and_then(|n| n.checked_add(raw_body.len()))
        .ok_or_else(|| Error::Weights("encoded safetensors size overflow".into()))?;
    if total_len > max_bytes {
        return Err(Error::Weights(format!(
            "encoded safetensors ({total_len} B) exceeds {max_bytes} B bound"
        )));
    }
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&raw_body);
    Ok(out)
}

/// Inject an exact-case LoRA prompt trigger cleanly without duplicating it when already present
/// on clean token boundaries (so case mismatches or substrings inside words do not suppress it).
pub fn inject_exact_trigger_token(prompt: &str, trigger: &str) -> String {
    let trig = trigger.trim();
    let trimmed = prompt.trim();
    if trig.is_empty() {
        return trimmed.to_owned();
    }
    if trimmed.is_empty() {
        return trig.to_owned();
    }
    let ok_before = |ch: char| {
        ch.is_whitespace() || matches!(ch, '[' | ']' | '(' | ')' | '"' | '\'' | ',' | ';')
    };
    let ok_after = |ch: char| {
        ch.is_whitespace()
            || matches!(
                ch,
                '.' | ',' | ';' | '!' | '?' | ':' | ')' | ']' | '"' | '\''
            )
    };
    let mut offset = 0usize;
    while let Some(rel) = trimmed[offset..].find(trig) {
        let start = offset + rel;
        let end = start + trig.len();
        if trimmed[..start].chars().next_back().is_none_or(ok_before)
            && trimmed[end..].chars().next().is_none_or(ok_after)
        {
            return trimmed.to_owned();
        }
        offset = start + trimmed[start..].chars().next().map_or(1, char::len_utf8);
    }
    format!("{trig} {trimmed}")
}

/// One adapter loaded from a composed TensorFS view (`model_adapters.json`).
#[derive(Debug, Clone)]
pub struct ComposedCheckpointLora {
    pub name: String,
    pub is_pdd: bool,
    pub adapter: LoraAdapter,
}

/// Load a LoRA or DoRA adapter from a single `component` of a TensorFS [`Checkpoint`], supporting
/// standard LoRA, Diffusers LoRA, and DoRA `lora_magnitude_vector` tensors while optionally
/// excluding target modules (e.g. `&["proj_out"]` for PDD overlays).
pub fn load_checkpoint_lora_component(
    ck: &Checkpoint,
    component: &str,
    name: impl Into<String>,
    strength: f32,
    exclude_targets: &[&str],
) -> Result<LoraAdapter> {
    let name = name.into();
    let opts = PeftParseOptions {
        component: Some(component),
        exclude_targets,
        ..Default::default()
    };
    parse_checkpoint_peft_lora(&name, ck, strength, &opts, str::to_owned)?.ok_or_else(|| {
        Error::Weights(format!(
            "LoRA {name:?} in `{component}` contained zero valid A/B pairs"
        ))
    })
}

/// Load ordered LoRA/DoRA adapters (and optional PDD Turbo adapter) grafted into a composed
/// TensorFS view (`model_adapters.json`).
pub fn load_composed_checkpoint_loras(
    ck: &Checkpoint,
    component: &str,
    has_pdd_markers: bool,
) -> Result<Vec<ComposedCheckpointLora>> {
    #[derive(Deserialize)]
    struct ComposedGraph {
        #[serde(default)]
        layers: Vec<ComposedLayer>,
        #[serde(default)]
        adapters: Vec<ComposedRef>,
    }
    #[derive(Deserialize)]
    struct ComposedLayer {
        component: String,
        target: String,
        adapter: String,
        rank: usize,
        alpha: f64,
        strength: f64,
        #[serde(default)]
        dora: bool,
        #[serde(default)]
        kron: Option<Value>,
    }
    #[derive(Deserialize)]
    struct ComposedRef {
        #[serde(rename = "ref", default)]
        reference: String,
        strength: f64,
        #[serde(default)]
        component: String,
        #[serde(default)]
        pdd: bool,
    }

    let comp = ck.component(component).map_err(|e| {
        Error::Weights(format!(
            "composed view missing `{component}` component: {e}"
        ))
    })?;
    let graph_bytes = ck
        .asset(component, COMPOSED_ADAPTER_GRAPH_ASSET)
        .map_err(|e| {
            Error::Weights(format!(
                "composed view missing `{component}/{COMPOSED_ADAPTER_GRAPH_ASSET}`: {e}"
            ))
        })?;
    let graph: ComposedGraph = serde_json::from_slice(&graph_bytes)
        .map_err(|e| Error::Weights(format!("invalid `{COMPOSED_ADAPTER_GRAPH_ASSET}`: {e}")))?;

    let mut layers_by_alias: BTreeMap<String, Vec<&ComposedLayer>> = BTreeMap::new();
    for layer in &graph.layers {
        if layer.component != component {
            continue;
        }
        if layer.kron.is_some() {
            return Err(Error::Weights(format!(
                "composed view layer {:?} ({}) uses unsupported LoKr",
                layer.target, layer.adapter
            )));
        }
        layers_by_alias
            .entry(layer.adapter.clone())
            .or_default()
            .push(layer);
    }
    let tensor_meta: BTreeMap<&str, &tensorfs::format::Tensor> =
        comp.tensors.iter().map(|t| (t.key.as_str(), t)).collect();

    let mut ordered_aliases: Vec<(String, String, bool, f64)> = Vec::new();
    for (idx, ad) in graph.adapters.iter().enumerate() {
        if !ad.component.is_empty() && ad.component != component {
            continue;
        }
        let alias = format!("adapter_{idx}");
        if layers_by_alias.contains_key(&alias) {
            let label = if ad.reference.is_empty() {
                alias.clone()
            } else {
                ad.reference.clone()
            };
            ordered_aliases.push((alias, label, ad.pdd, ad.strength));
        }
    }
    for alias in layers_by_alias.keys() {
        if !ordered_aliases.iter().any(|(a, _, _, _)| a == alias) {
            let strength = layers_by_alias[alias]
                .iter()
                .find(|l| l.strength != 0.0)
                .map_or(0.0, |l| l.strength);
            ordered_aliases.push((alias.clone(), alias.clone(), false, strength));
        }
    }

    // A composed checkpoint has one schedule and one bank of output heads.
    // Resolve active aliases before reading any factors, never last-writer-wins.
    let mut owners = ordered_aliases.iter().filter(|(_, _, is_pdd, _)| *is_pdd);
    let mut pdd_alias = owners.next().map(|(alias, ..)| alias.clone());
    if let (Some(first), Some((second, ..))) = (&pdd_alias, owners.next()) {
        return Err(Error::Weights(format!(
            "multiple PDD owners in {component}: {first} and {second}"
        )));
    }
    if has_pdd_markers && pdd_alias.is_none() {
        let candidates: Vec<&str> = ordered_aliases
            .iter()
            .filter(|(a, _, _, _)| {
                layers_by_alias
                    .get(a)
                    .is_some_and(|ls| !ls.iter().any(|l| l.target == "proj_out"))
            })
            .map(|(a, _, _, _)| a.as_str())
            .collect();
        if candidates.len() == 1 {
            pdd_alias = Some(candidates[0].to_owned());
        }
    }

    let mut out = Vec::with_capacity(ordered_aliases.len());
    for (alias, label, explicit_pdd, adapter_strength) in ordered_aliases {
        let strength = adapter_strength as f32;
        if !adapter_strength.is_finite() || !strength.is_finite() {
            return Err(Error::Weights(format!(
                "composed view adapter {label:?} ({alias}) has non-finite strength {adapter_strength}"
            )));
        }
        let is_pdd = explicit_pdd || pdd_alias.as_deref() == Some(alias.as_str());
        let Some(entries) = layers_by_alias.get(&alias) else {
            continue;
        };
        for entry in entries {
            if !entry.strength.is_finite()
                || !(entry.strength as f32).is_finite()
                || !entry.alpha.is_finite()
                || !(entry.alpha as f32).is_finite()
            {
                return Err(Error::Weights(format!(
                    "composed view layer {:?} ({alias}) has non-finite alpha/strength ({}, {})",
                    entry.target, entry.alpha, entry.strength
                )));
            }
        }
        if strength == 0.0 {
            continue;
        }
        let mut deltas = Vec::with_capacity(entries.len());
        let mut any_dora = false;
        for entry in entries {
            if entry.strength == 0.0 {
                continue;
            }
            let target = canonicalize_module_key(&entry.target);
            if is_pdd && target == "proj_out" {
                continue;
            }
            let read_tensor = |suffix: &str| -> Result<(Vec<usize>, Vec<f32>)> {
                // Engine grafts target.role.adapter_N.weight. Older composed
                // checkpoints may put the alias before the role.
                let role = suffix.strip_suffix(".weight").unwrap_or(suffix);
                let candidates = [
                    format!("{}.{role}.{alias}.weight", entry.target),
                    format!("{}.{}.{suffix}", entry.target, alias),
                    format!("{}.{}.{suffix}", target, alias),
                    format!("{component}.{}.{}.{suffix}", target, alias),
                ];
                let key = candidates
                    .iter()
                    .find(|k| tensor_meta.contains_key(k.as_str()))
                    .ok_or_else(|| {
                        Error::Weights(format!(
                            "composed view missing tensor for {target:?} ({alias}.{suffix})"
                        ))
                    })?;
                let meta = tensor_meta[key.as_str()];
                let raw = ck
                    .read(component, key)
                    .map_err(|e| Error::Weights(format!("read composed tensor {key:?}: {e}")))?;
                decode_checkpoint_tensor_f32(key, &meta.dtype, &meta.shape, &raw)
            };
            let (ds, down) =
                read_tensor("lora_A.weight").or_else(|_| read_tensor("lora_down.weight"))?;
            let (us, up) =
                read_tensor("lora_B.weight").or_else(|_| read_tensor("lora_up.weight"))?;
            if ds.len() != 2 || us.len() != 2 || ds[0] != us[1] || ds[0] != entry.rank {
                return Err(Error::Weights(format!(
                    "composed view {target:?} ({alias}) shape mismatch: down={ds:?} up={us:?} rank={}",
                    entry.rank
                )));
            }
            let dora_mag = if entry.dora {
                any_dora = true;
                Some(read_tensor("lora_magnitude_vector")?.1)
            } else {
                None
            };
            let fmt = if dora_mag.is_some() {
                LoraFormat::Dora
            } else {
                LoraFormat::StandardLora
            };
            let eff_alpha = (entry.alpha * entry.strength / f64::from(strength)) as f32;
            if !eff_alpha.is_finite() {
                return Err(Error::Weights(format!(
                    "composed view layer {:?} ({alias}) effective alpha overflowed f32 (alpha={}, strength={}, adapter_strength={strength})",
                    entry.target, entry.alpha, entry.strength
                )));
            }
            deltas.push(LoraLayerDelta::new(
                target, ds[1], us[0], entry.rank, eff_alpha, down, up, dora_mag, fmt,
            )?);
        }
        if !deltas.is_empty() {
            let fmt = if any_dora {
                LoraFormat::Dora
            } else {
                LoraFormat::StandardLora
            };
            out.push(ComposedCheckpointLora {
                name: label.clone(),
                is_pdd,
                adapter: LoraAdapter::from_layers(label, fmt, strength, deltas),
            });
        }
    }
    Ok(out)
}

/// Canonical tensor key for Fun-Acc per-step PDD output heads (`[steps, out_c, hidden_dim]`).
pub const PDD_HEADS_KEY: &str = "transformer.proj_out.heads";

/// Weight slot name holding per-step bound PDD output heads (`pdd_head.0..{steps-1}.weight`).
pub const PDD_SLOT: &str = "pdd";

/// Parsed `pdd_config.json` schedule and head tensor shape for a Fun-Acc PDD overlay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PddPlan {
    pub steps: usize,
    pub sigmas: Vec<f64>,
    pub heads_shape: [usize; 3],
}

/// Loaded Fun-Acc PDD overlay (`pdd_config.json` + stacked BF16 `heads` + LoRA excluding `proj_out`).
#[derive(Debug, Clone)]
pub struct LoadedPddOverlay {
    pub plan: PddPlan,
    pub heads: HostTensor,
    pub lora: Arc<LoraSet>,
}

/// Loaded composed adapter view (`model_adapters.json`) carrying an optional PDD overlay + LoRAs.
#[derive(Debug, Clone, Default)]
pub struct LoadedComposedPddAdapters {
    pub pdd: Option<LoadedPddOverlay>,
    pub loras: Vec<(String, Arc<LoraSet>)>,
}

/// Parse a `pdd_config.json` asset into a validated [`PddPlan`].
pub fn read_pdd_plan(raw_json: &[u8]) -> Result<PddPlan> {
    #[derive(Deserialize)]
    struct RawPdd {
        pdd_num_steps: usize,
        #[serde(default = "default_one")]
        pdd_block_size: usize,
        pdd_sigmas: Vec<f64>,
    }
    fn default_one() -> usize {
        1
    }
    let parsed: RawPdd = serde_json::from_slice(raw_json)
        .map_err(|e| Error::Weights(format!("invalid pdd_config.json: {e}")))?;
    if parsed.pdd_num_steps == 0
        || parsed.pdd_num_steps.checked_add(1) != Some(parsed.pdd_sigmas.len())
        || parsed.pdd_block_size != 1
    {
        return Err(Error::Weights(format!(
            "pdd_config.json has {} sigmas for {} steps (block_size={})",
            parsed.pdd_sigmas.len(),
            parsed.pdd_num_steps,
            parsed.pdd_block_size
        )));
    }
    Ok(PddPlan {
        steps: parsed.pdd_num_steps,
        sigmas: parsed.pdd_sigmas,
        heads_shape: [parsed.pdd_num_steps, 64, 4096],
    })
}

/// Returns `true` when `ck` carries Fun-Acc PDD markers (`proj_out.heads` or `pdd_config.json`).
pub fn checkpoint_has_pdd_markers(ck: &Checkpoint) -> bool {
    let Some(tf) = ck.header().component("transformer") else {
        return false;
    };
    tf.tensors
        .iter()
        .any(|t| t.key == "proj_out.heads" || t.key == PDD_HEADS_KEY)
        || tf.assets.contains_key("pdd_config.json")
        || tf.assets.contains_key("transformer/pdd_config.json")
}

fn read_pdd_heads_from_checkpoint(ck: &Checkpoint) -> Result<HostTensor> {
    let comp = ck
        .component("transformer")
        .map_err(|e| Error::Weights(format!("PDD checkpoint missing `transformer`: {e}")))?;
    let t = comp
        .tensors
        .iter()
        .find(|t| t.key == "proj_out.heads" || t.key == PDD_HEADS_KEY)
        .ok_or_else(|| {
            Error::Weights(format!(
                "PDD checkpoint missing heads tensor ({PDD_HEADS_KEY:?} or \"proj_out.heads\")"
            ))
        })?;
    let raw = ck
        .read("transformer", &t.key)
        .map_err(|e| Error::Weights(format!("read PDD heads {:?}: {e}", t.key)))?;
    let (shape, vals) = decode_checkpoint_tensor_f32(&t.key, &t.dtype, &t.shape, &raw)?;
    if shape.len() != 3 || shape.contains(&0) {
        return Err(Error::Weights(format!(
            "{:?}: expected non-empty 3D [steps, out_c, hidden_dim], got {shape:?}",
            t.key
        )));
    }
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(Error::Weights(
            "PDD output heads contain non-finite weights".into(),
        ));
    }
    HostTensor::from_f32_as(&vals, shape, DType::Bf16)
        .map_err(|e| Error::Weights(e.to_string()))
}

fn read_pdd_plan_from_checkpoint(ck: &Checkpoint) -> Result<PddPlan> {
    for candidate in ["pdd_config.json", "transformer/pdd_config.json"] {
        if let Ok(raw) = ck.asset("transformer", candidate) {
            return read_pdd_plan(&raw);
        }
    }
    for comp in ck.components() {
        for candidate in ["pdd_config.json", "transformer/pdd_config.json"] {
            if comp.assets.contains_key(candidate) {
                let raw = ck.asset(&comp.name, candidate).map_err(|e| {
                    Error::Weights(format!("read `{}/{candidate}`: {e}", comp.name))
                })?;
                return read_pdd_plan(&raw);
            }
        }
    }
    Err(Error::Weights(
        "PDD checkpoint missing required asset `transformer/pdd_config.json`".into(),
    ))
}

/// Load a standalone Fun-Acc PDD overlay (`pdd_config.json` + `proj_out.heads` + LoRA excluding
/// `proj_out`) from a TensorFS [`Checkpoint`].
pub fn load_pdd_overlay_from_checkpoint(
    ck: &Checkpoint,
    name: impl Into<String>,
    strength: f32,
) -> Result<LoadedPddOverlay> {
    let mut plan = read_pdd_plan_from_checkpoint(ck)?;
    let heads = read_pdd_heads_from_checkpoint(ck)?;
    let shape = heads.shape();
    if shape[0] != plan.steps {
        return Err(Error::Weights(format!(
            "PDD heads step count ({}) != plan steps ({})",
            shape[0], plan.steps
        )));
    }
    plan.heads_shape = [shape[0], shape[1], shape[2]];
    let adapter = load_checkpoint_lora_component(ck, "transformer", name, strength, &["proj_out"])?;
    Ok(LoadedPddOverlay {
        plan,
        heads,
        lora: Arc::new(LoraSet::empty().with_adapter(adapter)),
    })
}

/// Load grafted LoRA/DoRA adapters (and optional PDD overlay) from a composed TensorFS view.
pub fn load_composed_pdd_adapters(ck: &Checkpoint) -> Result<LoadedComposedPddAdapters> {
    let has_pdd = checkpoint_has_pdd_markers(ck);
    let loaded = load_composed_checkpoint_loras(ck, "transformer", has_pdd)?;
    let mut out = LoadedComposedPddAdapters::default();
    for item in loaded {
        let lora = Arc::new(LoraSet::empty().with_adapter(item.adapter));
        if item.is_pdd {
            let mut plan = read_pdd_plan_from_checkpoint(ck)?;
            let heads = read_pdd_heads_from_checkpoint(ck)?;
            let hs = heads.shape();
            if hs[0] != plan.steps {
                return Err(Error::Weights(format!(
                    "PDD heads step count ({}) != plan steps ({})",
                    hs[0], plan.steps
                )));
            }
            plan.heads_shape = [hs[0], hs[1], hs[2]];
            out.pdd = Some(LoadedPddOverlay { plan, heads, lora });
        } else {
            out.loras.push((item.name, lora));
        }
    }
    if has_pdd && out.pdd.is_none() {
        return Err(Error::Weights(
            "composed view carries PDD markers but no matching PDD LoRA adapter could be resolved"
                .into(),
        ));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use tensorfs::format::{
        Body, ClassRef, Component, Config, Dtype, Header, Location, Metadata, Tensor,
    };

    #[test]
    fn failed_swap_preserves_active_stack_and_eviction_order() {
        let mut cache = AdapterStackCache::new(1);
        let mut active = ("a", 1);
        assert!(cache.swap(&mut active, "b", || Err("absent")).is_err());
        assert_eq!(active, ("a", 1));
        assert_eq!(cache.swap(&mut active, "b", || Ok::<_, ()>(2)), Ok(false));
        assert_eq!(cache.swap(&mut active, "a", || Err(())), Ok(true));
        assert_eq!(active, ("a", 1));
        cache.stash("c", 3);
        assert_eq!(cache.take(&"b"), None);
        assert_eq!(cache.take(&"c"), Some(3));
    }

    #[test]
    fn checkpoint_component_tokenizer_and_module_alpha() {
        let dir = tempfile::tempdir().unwrap();
        let store = tensorfs::store::Store::shared(dir.path()).unwrap();
        let obj = store.put_bytes(&vec![0; 4096 + 8]).unwrap();
        let matrix = |key: &str, shape: Vec<u64>, offset| Tensor {
            key: key.into(),
            shape,
            dtype: Dtype::F32,
            body: Body::Data(Location {
                chunk: 0,
                offset,
                length: 8,
            }),
        };
        let mut config = Config::new();
        config.insert("lora_alpha".into(), serde_json::json!(6.));
        config.insert(
            "modules".into(),
            serde_json::json!({"linear":{"alpha":12.}}),
        );
        let comp = Component {
            name: "model".into(),
            class: ClassRef::new("peft", "1", "Adapter"),
            config,
            tensors: vec![
                matrix("linear.lora_A.weight", vec![1, 2], 0),
                matrix("linear.lora_B.weight", vec![2, 1], 4096),
            ],
            ..Default::default()
        };
        let header = Header::new(vec![obj], None, vec![comp], Metadata::new()).unwrap();
        let id = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let ck = Arc::new(store.checkpoint_by_digest(&id.sha256).unwrap());
        let lora = load_peft_lora_from_checkpoint("linear", &ck, -0.5, str::to_owned)
            .unwrap()
            .unwrap();
        let set = strassen::adapter::LoraSet::empty().with_adapter(lora);
        assert_eq!(set.deltas_for("linear")[0].effective_scale, -6.);
        let overlay = load_peft_overlay("linear", &ck, -0.5, str::to_owned, "test")
            .unwrap()
            .unwrap();
        let set = strassen::adapter::LoraSet::empty().with_adapter(overlay);
        assert_eq!(set.deltas_for("linear")[0].effective_scale, -3.);
        let mut weights = crate::WeightSlots::new();
        let tok = Arc::new(
            strassen::internal::tokenizer::Tokenizer::from_whitespace_vocab(&["required"]),
        );
        weights.insert_resource("tokenizer", Arc::clone(&tok));
        assert!(Arc::ptr_eq(
            &tok,
            &crate::load_checkpoint_tokenizer(&ck, &weights, "model", Some("required")).unwrap()
        ));
        assert!(crate::load_checkpoint_tokenizer(&ck, &weights, "model", Some("absent")).is_err());
    }

    #[test]
    fn peft_loader_supports_adapter_config_alpha_int_alpha_and_dora_magnitude() {
        let dir = tempfile::tempdir().unwrap();
        let store = tensorfs::store::Store::shared(dir.path()).unwrap();
        let mut chunk = vec![0u8; 4096 * 4];
        // offset 0: down [1, 2] F32 = [1.0, 2.0]
        for (i, v) in [1.0f32, 2.0].into_iter().enumerate() {
            chunk[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        // offset 4096: up [2, 1] F32 = [3.0, 4.0]
        for (i, v) in [3.0f32, 4.0].into_iter().enumerate() {
            chunk[4096 + i * 4..4096 + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        // offset 8192: dora magnitude [2] F32 = [0.5, 1.5]
        for (i, v) in [0.5f32, 1.5].into_iter().enumerate() {
            chunk[8192 + i * 4..8192 + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        // offset 12288: I32 alpha scalar = 8
        chunk[12288..12292].copy_from_slice(&8i32.to_le_bytes());
        let obj = store.put_bytes(&chunk).unwrap();
        let cfg_obj = store.put_bytes(br#"{"lora_alpha": 16}"#).unwrap();

        let make_t = |key: &str, dtype: Dtype, shape: Vec<u64>, offset: u64, length: u64| Tensor {
            key: key.into(),
            shape,
            dtype,
            body: Body::Data(Location {
                chunk: 0,
                offset,
                length,
            }),
        };

        let mut assets = BTreeMap::new();
        assets.insert("adapter_config.json".into(), cfg_obj);
        let comp = Component {
            name: "transformer".into(),
            class: ClassRef::new("peft", "1", "Adapter"),
            config: Config::new(),
            tensors: vec![
                make_t("proj_a.lora_A.weight", Dtype::F32, vec![1, 2], 0, 8),
                make_t("proj_a.lora_B.weight", Dtype::F32, vec![2, 1], 4096, 8),
                make_t(
                    "proj_a.lora_magnitude_vector.weight",
                    Dtype::F32,
                    vec![2],
                    8192,
                    8,
                ),
                make_t("proj_b.lora_A.weight", Dtype::F32, vec![1, 2], 0, 8),
                make_t("proj_b.lora_B.weight", Dtype::F32, vec![2, 1], 4096, 8),
                make_t("proj_b.alpha", Dtype::I32, vec![1], 12288, 4),
            ],
            assets,
            ..Default::default()
        };
        let header = Header::new(vec![obj], None, vec![comp], Metadata::new()).unwrap();
        let id = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let ck = Arc::new(store.checkpoint_by_digest(&id.sha256).unwrap());

        let lora = load_peft_lora_from_checkpoint("plate", &ck, 0.5, str::to_owned)
            .unwrap()
            .unwrap();
        assert_eq!(lora.format, LoraFormat::Dora);
        let set = LoraSet::empty().with_adapter(lora);
        assert!(set.has_dora());
        // `proj_a` falls back to `adapter_config.json` lora_alpha=16 -> 0.5 * 16 / 1 = 8.0
        assert_eq!(set.deltas_for("proj_a")[0].effective_scale, 8.0);
        // `proj_b` uses I32 scalar tensor alpha=8 -> 0.5 * 8 / 1 = 4.0
        assert_eq!(set.deltas_for("proj_b")[0].effective_scale, 4.0);
    }

    #[test]
    fn composed_view_requires_adapter_strength_and_rejects_retired_scale() {
        let dir = tempfile::tempdir().unwrap();
        let store = tensorfs::store::Store::shared(dir.path()).unwrap();
        let mut chunk = vec![0u8; 4096 * 2];
        for (i, v) in [1.0f32, 2.0].into_iter().enumerate() {
            chunk[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in [3.0f32, 4.0].into_iter().enumerate() {
            chunk[4096 + i * 4..4096 + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        let obj = store.put_bytes(&chunk).unwrap();
        let make_ck = |graph: Value| {
            let graph_obj = store
                .put_bytes(&serde_json::to_vec(&graph).unwrap())
                .unwrap();
            let mut assets = BTreeMap::new();
            assets.insert(COMPOSED_ADAPTER_GRAPH_ASSET.to_owned(), graph_obj);
            let comp = Component {
                name: "transformer".into(),
                class: ClassRef::new("cozy", "1", "Transformer"),
                config: Config::new(),
                tensors: vec![
                    Tensor {
                        key: "proj_a.lora_A.adapter_0.weight".into(),
                        shape: vec![1, 2],
                        dtype: Dtype::F32,
                        body: Body::Data(Location {
                            chunk: 0,
                            offset: 0,
                            length: 8,
                        }),
                    },
                    Tensor {
                        key: "proj_a.lora_B.adapter_0.weight".into(),
                        shape: vec![2, 1],
                        dtype: Dtype::F32,
                        body: Body::Data(Location {
                            chunk: 0,
                            offset: 4096,
                            length: 8,
                        }),
                    },
                ],
                assets,
                ..Default::default()
            };
            let header =
                Header::new(vec![obj.clone()], None, vec![comp], Metadata::new()).unwrap();
            let id = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
            Arc::new(store.checkpoint_by_digest(&id.sha256).unwrap())
        };

        let layer = serde_json::json!({
            "component": "transformer",
            "target": "proj_a",
            "adapter": "adapter_0",
            "rank": 1,
            "alpha": 2.0,
            "strength": 0.75
        });

        // Current graph with `strength` loads cleanly.
        let ok_ck = make_ck(serde_json::json!({
            "adapters": [{"ref": "a/look@0.1.0", "strength": 0.75, "component": "transformer"}],
            "layers": [layer.clone()]
        }));
        let loaded = load_composed_checkpoint_loras(&ok_ck, "transformer", false).unwrap();
        assert_eq!(loaded.len(), 1);
        assert!((loaded[0].adapter.strength - 0.75).abs() < 1e-6);

        // Legacy graph with `scale` (missing `strength`) fails loudly instead of defaulting to 0.0.
        let bad_ck = make_ck(serde_json::json!({
            "adapters": [{"ref": "a/look@0.1.0", "scale": 0.75, "component": "transformer"}],
            "layers": [layer.clone()]
        }));
        let err = load_composed_checkpoint_loras(&bad_ck, "transformer", false).unwrap_err();
        assert!(
            err.to_string().contains("strength"),
            "missing `strength` must fail loudly, got: {err}"
        );

        // Zero-strength adapter (`strength: 0.0`) is skipped cleanly instead of promoting to `1.0`.
        let zero_adapter_ck = make_ck(serde_json::json!({
            "adapters": [{"ref": "a/muted@0.1.0", "strength": 0.0, "component": "transformer"}],
            "layers": [{
                "component": "transformer",
                "target": "proj_a",
                "adapter": "adapter_0",
                "rank": 1,
                "alpha": 2.0,
                "strength": 0.0
            }]
        }));
        assert!(
            load_composed_checkpoint_loras(&zero_adapter_ck, "transformer", false)
                .unwrap()
                .is_empty(),
            "zero-strength adapter must be skipped, not promoted to 1.0"
        );

        // Non-zero adapter with all zero-strength layers is also skipped cleanly.
        let zero_layer_ck = make_ck(serde_json::json!({
            "adapters": [{"ref": "a/muted@0.1.0", "strength": 1.0, "component": "transformer"}],
            "layers": [{
                "component": "transformer",
                "target": "proj_a",
                "adapter": "adapter_0",
                "rank": 1,
                "alpha": 2.0,
                "strength": 0.0
            }]
        }));
        assert!(
            load_composed_checkpoint_loras(&zero_layer_ck, "transformer", false)
                .unwrap()
                .is_empty()
        );

        // Non-finite `f32` overflow on adapter or layer strength fails loudly (never promotes to `1.0`).
        let overflow_adapter_ck = make_ck(serde_json::json!({
            "adapters": [{"ref": "a/bad@0.1.0", "strength": 1e40, "component": "transformer"}],
            "layers": [layer]
        }));
        let err = load_composed_checkpoint_loras(&overflow_adapter_ck, "transformer", false)
            .unwrap_err();
        assert!(
            err.to_string().contains("non-finite"),
            "non-finite adapter strength must fail loudly, got: {err}"
        );

        let overflow_layer_ck = make_ck(serde_json::json!({
            "adapters": [{"ref": "a/bad@0.1.0", "strength": 0.0, "component": "transformer"}],
            "layers": [{
                "component": "transformer",
                "target": "proj_a",
                "adapter": "adapter_0",
                "rank": 1,
                "alpha": 2.0,
                "strength": 1e40
            }]
        }));
        let err = load_composed_checkpoint_loras(&overflow_layer_ck, "transformer", false)
            .unwrap_err();
        assert!(
            err.to_string().contains("non-finite"),
            "non-finite layer strength must fail loudly even when adapter strength is 0.0, got: {err}"
        );
    }

    fn build_peft_ck(
        store: &tensorfs::store::Store,
        config: Config,
        assets: &[(&str, &[u8])],
        tensors: &[(&str, &[u64], &[f32])],
    ) -> Arc<Checkpoint> {
        let mut chunk = Vec::new();
        let mut tf_tensors = Vec::with_capacity(tensors.len());
        for &(key, shape, vals) in tensors {
            let rem = chunk.len() % 4096;
            if rem != 0 {
                chunk.resize(chunk.len() + (4096 - rem), 0);
            }
            let offset = chunk.len() as u64;
            for &v in vals {
                chunk.extend_from_slice(&v.to_le_bytes());
            }
            tf_tensors.push(Tensor {
                key: key.into(),
                shape: shape.to_vec(),
                dtype: Dtype::F32,
                body: Body::Data(Location { chunk: 0, offset, length: (vals.len() * 4) as u64 }),
            });
        }
        let bytes: &[u8] = if chunk.is_empty() { &[0; 4] } else { &chunk };
        let obj = store.put_bytes(bytes).unwrap();
        let asset_map = assets
            .iter()
            .map(|&(k, v)| (k.to_owned(), store.put_bytes(v).unwrap()))
            .collect();
        let comp = Component {
            name: "transformer".into(),
            class: ClassRef::new("peft", "1", "Adapter"),
            config,
            tensors: tf_tensors,
            assets: asset_map,
            ..Default::default()
        };
        let header = Header::new(vec![obj], None, vec![comp], Metadata::new()).unwrap();
        let id = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        Arc::new(store.checkpoint_by_digest(&id.sha256).unwrap())
    }

    fn assert_rejected_in_all_modes(ck: &Checkpoint) {
        assert!(matches!(load_peft_lora_from_checkpoint("t", ck, 1.0, str::to_owned), Err(Error::Weights(_))));
        assert!(matches!(load_peft_overlay("t", ck, 1.0, str::to_owned, "ov"), Err(Error::Weights(_))));
        assert!(matches!(load_checkpoint_lora_component(ck, "transformer", "t", 1.0, &[]), Err(Error::Weights(_))));
        let multi = PeftParseOptions { qualify_text_encoders: true, ..Default::default() };
        assert!(matches!(parse_checkpoint_peft_lora("t", ck, 1.0, &multi, str::to_owned), Err(Error::Weights(_))));
    }

    #[test]
    fn peft_parser_enforces_adapter_slot_matching() {
        let dir = tempfile::tempdir().unwrap();
        let store = tensorfs::store::Store::shared(dir.path()).unwrap();
        let (a, b, mag) = (&[1.0f32; 2][..], &[1.0f32; 2][..], &[0.5f32, 1.5][..]);

        for bad in [
            vec![("foo.lora_A.slot_a.weight", &[1, 2][..], a), ("foo.lora_B.slot_b.weight", &[2, 1][..], b)],
            vec![("foo.lora_A.weight", &[1, 2][..], a), ("foo.lora_B.default.weight", &[2, 1][..], b)],
            vec![
                ("foo.lora_A.default.weight", &[1, 2][..], a),
                ("foo.lora_B.default.weight", &[2, 1][..], b),
                ("foo.lora_magnitude_vector.other.weight", &[2][..], mag),
            ],
        ] {
            assert_rejected_in_all_modes(&build_peft_ck(&store, Config::new(), &[], &bad));
        }

        let good_ck = build_peft_ck(&store, Config::new(), &[], &[
            ("foo.lora_A.default.weight", &[1, 2][..], a),
            ("foo.lora_B.default.weight", &[2, 1][..], b),
            ("foo.lora_magnitude_vector.default.weight", &[2][..], mag),
            ("foo.alpha", &[1][..], &[8.0][..]),
        ]);
        let lora = load_peft_lora_from_checkpoint("good", &good_ck, 0.5, str::to_owned).unwrap().unwrap();
        assert_eq!(lora.format, LoraFormat::Dora);
        let set = LoraSet::empty().with_adapter(lora);
        let d = &set.deltas_for("foo")[0];
        assert_eq!(d.effective_scale, 4.0);
        assert_eq!(d.dora_magnitude, Some(mag));
    }

    #[test]
    fn peft_parser_refuses_duplicate_roles_across_all_modes() {
        let dir = tempfile::tempdir().unwrap();
        let store = tensorfs::store::Store::shared(dir.path()).unwrap();
        let (a, b, mag) = (&[1.0f32; 2][..], &[1.0f32; 2][..], &[1.0f32; 2][..]);

        for bad in [
            vec![("transformer.foo.lora_A.weight", &[1, 2][..], a), ("foo.lora_down.weight", &[1, 2][..], a), ("foo.lora_B.weight", &[2, 1][..], b)],
            vec![("foo.lora_A.weight", &[1, 2][..], a), ("foo.lora_B.weight", &[2, 1][..], b), ("foo.lora_up.weight", &[2, 1][..], b)],
            vec![("foo.lora_A.weight", &[1, 2][..], a), ("foo.lora_B.weight", &[2, 1][..], b), ("foo.alpha", &[1][..], &[4.0][..]), ("foo.lora_alpha", &[1][..], &[8.0][..])],
            vec![("foo.lora_A.weight", &[1, 2][..], a), ("foo.lora_B.weight", &[2, 1][..], b), ("foo.lora_magnitude_vector", &[2][..], mag), ("foo.dora_scale", &[2][..], mag)],
        ] {
            assert_rejected_in_all_modes(&build_peft_ck(&store, Config::new(), &[], &bad));
        }
    }

    #[test]
    fn peft_parser_validates_scalar_alpha_and_strict_config_alpha() {
        let dir = tempfile::tempdir().unwrap();
        let store = tensorfs::store::Store::shared(dir.path()).unwrap();
        let ab = [("foo.lora_A.weight", &[2u64, 2][..], &[1.0f32; 4][..]), ("foo.lora_B.weight", &[2, 2][..], &[1.0; 4][..])];

        for bad_alpha in [
            ("foo.alpha", &[2u64][..], &[4.0f32, 8.0][..]),
            ("foo.alpha", &[0][..], &[][..]),
            ("foo.alpha", &[1][..], &[f32::NAN][..]),
            ("foo.alpha", &[1][..], &[f32::INFINITY][..]),
        ] {
            let mut tensors = ab.to_vec();
            tensors.push(bad_alpha);
            assert_rejected_in_all_modes(&build_peft_ck(&store, Config::new(), &[], &tensors));
        }

        let cfg = |entries: &[(&str, Value)]| {
            let mut c = Config::new();
            for (k, v) in entries {
                c.insert((*k).into(), v.clone());
            }
            c
        };
        for (c, assets) in [
            (cfg(&[("lora_alpha", serde_json::json!("16"))]), &[][..]),
            (cfg(&[("lora_alpha", serde_json::json!(true))]), &[][..]),
            (cfg(&[("modules", serde_json::json!({"foo": {"alpha": "16"}}))]), &[][..]),
            (cfg(&[("modules", serde_json::json!({"foo": {"alpha": true}}))]), &[][..]),
            (Config::new(), &[("adapter_config.json", &br#"{"lora_alpha": "16"}"#[..])][..]),
        ] {
            assert_rejected_in_all_modes(&build_peft_ck(&store, c, assets, &ab));
        }

        // Omitted or null `lora_alpha` / `modules.<target>.alpha` falls back cleanly to `rank as f32`.
        let null_cfg = cfg(&[
            ("lora_alpha", Value::Null),
            ("modules", serde_json::json!({"foo": {"alpha": null}})),
        ]);
        let null_ck = build_peft_ck(&store, null_cfg, &[("adapter_config.json", &br#"{"lora_alpha": null}"#[..])], &ab);
        let lora = load_peft_lora_from_checkpoint("null", &null_ck, 1.0, str::to_owned).unwrap().unwrap();
        assert_eq!(LoraSet::empty().with_adapter(lora).deltas_for("foo")[0].effective_scale, 1.0);
    }

    #[test]
    fn f32_safetensors_roundtrip_i32_decode_lokr_and_trigger_injection() {
        let mut meta = BTreeMap::new();
        meta.insert("schema".to_owned(), "test/1".to_owned());
        let data = [1.0f32, -2.5, 3.25, 0.0];
        let encoded =
            encode_f32_safetensors(&meta, &[("w", &[2, 2][..], &data[..])], 4096).unwrap();
        let arch = SafetensorsArchive::from_bytes(&encoded).unwrap();
        assert_eq!(arch.metadata_str("schema"), Some("test/1"));
        let (shape, vals) = arch.read_f32("w").unwrap();
        assert_eq!(shape, &[2, 2]);
        assert_eq!(vals, data);
        assert!(encode_f32_safetensors(&meta, &[("w", &[2, 2][..], &data[..])], 8).is_err());

        let raw_i32: Vec<u8> = [3i32, 7].into_iter().flat_map(i32::to_le_bytes).collect();
        let (ish, iv) =
            decode_checkpoint_tensor_i32("rows", &Dtype::I32, &[2], &raw_i32).unwrap();
        assert_eq!((ish, iv), (vec![2], vec![3, 7]));

        let fac = assemble_lokr_factor("ad", "m", "w1", Some((vec![2, 2], data.to_vec())), None, None)
            .unwrap();
        assert_eq!((fac.rows(), fac.cols()), (2, 2));

        assert_eq!(inject_exact_trigger_token("a cat", "vfx_edit:"), "vfx_edit: a cat");
        assert_eq!(inject_exact_trigger_token("vfx_edit: a cat", "vfx_edit:"), "vfx_edit: a cat");
        // Exact-case: wrong case must NOT suppress trigger injection.
        assert_eq!(
            inject_exact_trigger_token("Vfx_edit: a cat", "vfx_edit:"),
            "vfx_edit: Vfx_edit: a cat"
        );
    }

    #[test]
    fn load_safetensors_5d_latents_f32_validates_shape_dims_and_metadata_text() {
        let make_blob = |shape: &[usize], vals: &[f32], text: Option<&str>| {
            let mut meta = BTreeMap::new();
            if let Some(t) = text {
                meta.insert("text".to_owned(), t.to_owned());
            }
            encode_f32_safetensors(&meta, &[("latents", shape, vals)], 16 * 1024).unwrap()
        };

        let vals = vec![1.5_f32, -2.0, 0.25, 3.75];
        let blob = make_blob(&[1, 2, 2, 1, 1], &vals, Some("  cinematic twilight  "));
        let (shape, got, text) = load_safetensors_5d_latents_f32(&blob, "latents", 2).unwrap();
        assert_eq!(shape, [1, 2, 2, 1, 1]);
        assert_eq!(got, vals);
        assert_eq!(text.as_deref(), Some("cinematic twilight"));

        // Blank / whitespace-only or missing metadata text returns None.
        let blank_meta = make_blob(&[1, 2, 2, 1, 1], &vals, Some("   \t\n "));
        assert_eq!(load_safetensors_5d_latents_f32(&blank_meta, "latents", 2).unwrap().2, None);
        let no_meta = make_blob(&[1, 2, 2, 1, 1], &vals, None);
        assert_eq!(load_safetensors_5d_latents_f32(&no_meta, "latents", 2).unwrap().2, None);

        // Channel, batch, rank, positive-dim, missing-key, and corrupt-bytes refusals.
        assert!(matches!(
            load_safetensors_5d_latents_f32(&blob, "latents", 3),
            Err(ModelError::InvalidInput(_))
        ));
        assert!(matches!(
            load_safetensors_5d_latents_f32(&blob, "missing", 2),
            Err(ModelError::InvalidInput(_))
        ));
        let bad_batch = make_blob(&[2, 2, 1, 1, 1], &vals, None);
        assert!(matches!(
            load_safetensors_5d_latents_f32(&bad_batch, "latents", 2),
            Err(ModelError::InvalidInput(_))
        ));
        let bad_rank = make_blob(&[1, 2, 2, 1], &vals, None);
        assert!(matches!(
            load_safetensors_5d_latents_f32(&bad_rank, "latents", 2),
            Err(ModelError::InvalidInput(_))
        ));
        for zero_shape in [[1, 2, 0, 1, 1], [1, 2, 1, 0, 1], [1, 2, 1, 1, 0]] {
            let zero_blob = make_blob(&zero_shape, &[], None);
            assert!(matches!(
                load_safetensors_5d_latents_f32(&zero_blob, "latents", 2),
                Err(ModelError::InvalidInput(_))
            ));
        }
        assert!(matches!(
            load_safetensors_5d_latents_f32(b"not-safetensors", "latents", 2),
            Err(ModelError::InvalidInput(_))
        ));
    }

    #[test]
    fn row_transforms_safetensors_and_component_shape_validation() {
        let down = [1.0f32, 2.0, 3.0, 4.0]; // [rank=2, in=2]
        let up_qkv = [1.0f32, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0, 5.0, 0.0, 6.0, 0.0]; // [6, 2]
        let mag_qkv = [0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6];
        let up_fc1 = [10.0f32, 20.0, 30.0, 40.0]; // [4, 1] -> [30, 40, 10, 20]
        let mag_fc1 = [1.0f32, 2.0, 3.0, 4.0]; // -> [3, 4, 1, 2]
        let bytes = encode_f32_safetensors(
            &BTreeMap::new(),
            &[
                ("pfx.blocks.0.qkv.lora_A.weight", &[2, 2][..], &down[..]),
                ("pfx.blocks.0.qkv.lora_B.weight", &[6, 2][..], &up_qkv[..]),
                ("pfx.blocks.0.qkv.lora_magnitude_vector", &[6][..], &mag_qkv[..]),
                ("pfx.blocks.0.fc1.lora_A.weight", &[1, 2][..], &[1.0f32, 1.0][..]),
                ("pfx.blocks.0.fc1.lora_B.weight", &[4, 1][..], &up_fc1[..]),
                ("pfx.blocks.0.fc1.lora_magnitude_vector", &[4, 1][..], &mag_fc1[..]),
                ("other.ignored.lora_A.weight", &[1, 2][..], &[1.0f32, 1.0][..]),
                ("other.ignored.lora_B.weight", &[2, 1][..], &[1.0f32, 1.0][..]),
            ],
            1 << 20,
        )
        .unwrap();

        let opts = PeftParseOptions {
            key_prefix: Some("pfx."),
            ..Default::default()
        };
        let adapter = parse_safetensors_peft_lora("row_xform", &bytes, 1.0, &opts, |t| match t {
            "blocks.0.qkv" => LoraRowTransform::SplitChunks(vec![
                "b.0.to_q".into(),
                "b.0.to_k".into(),
                "b.0.to_v".into(),
            ]),
            "blocks.0.fc1" => LoraRowTransform::SwapHalves("b.0.ff".into()),
            other => LoraRowTransform::Direct(other.to_owned()),
        })
        .unwrap()
        .unwrap();

        assert_eq!(adapter.len(), 4);
        assert_eq!(adapter.get("b.0.to_q").unwrap().up, vec![1.0, 0.0, 2.0, 0.0]);
        assert_eq!(adapter.get("b.0.to_k").unwrap().dora_magnitude.as_deref(), Some(&[0.3, 0.4][..]));
        assert_eq!(adapter.get("b.0.to_v").unwrap().up, vec![5.0, 0.0, 6.0, 0.0]);
        assert_eq!(adapter.get("b.0.ff").unwrap().up, vec![30.0, 40.0, 10.0, 20.0]);
        assert_eq!(adapter.get("b.0.ff").unwrap().dora_magnitude.as_deref(), Some(&[3.0, 4.0, 1.0, 2.0][..]));

        let make_comp = |shapes: &[(&str, Vec<u64>)]| Component {
            name: "transformer".into(),
            class: ClassRef::new("test", "1", "Dit"),
            config: Config::new(),
            tensors: shapes
                .iter()
                .map(|(k, s)| Tensor {
                    key: (*k).into(),
                    shape: s.clone(),
                    dtype: Dtype::F32,
                    body: Body::Data(Location { chunk: 0, offset: 0, length: 0 }),
                })
                .collect(),
            ..Default::default()
        };
        let ok_comp = make_comp(&[
            ("b.0.to_q.weight", vec![2, 2]),
            ("b.0.to_k.weight", vec![2, 2]),
            ("b.0.to_v.weight", vec![2, 2]),
            ("b.0.ff.weight", vec![4, 2]),
        ]);
        let set = LoraSet::empty().with_adapter(adapter);
        validate_lora_against_component(&set, &ok_comp).unwrap();

        let bad_shape = make_comp(&[
            ("b.0.to_q.weight", vec![8, 2]),
            ("b.0.to_k.weight", vec![2, 2]),
            ("b.0.to_v.weight", vec![2, 2]),
            ("b.0.ff.weight", vec![4, 2]),
        ]);
        assert!(validate_lora_against_component(&set, &bad_shape).is_err());

        let missing = make_comp(&[("b.0.to_q.weight", vec![2, 2])]);
        assert!(validate_lora_against_component(&set, &missing).is_err());

        // `LoraRowTransform::Skip` skips linear factors while still failing loudly with
        // `Error::Unsupported` on LyCORIS LoKr tensors (even on skipped targets).
        let skip_bytes = encode_f32_safetensors(
            &BTreeMap::new(),
            &[
                ("skip_me.lora_A.weight", &[1, 2][..], &[1.0f32, 1.0][..]),
                ("skip_me.lora_B.weight", &[2, 1][..], &[1.0f32, 1.0][..]),
            ],
            1 << 20,
        )
        .unwrap();
        assert!(
            parse_safetensors_peft_lora("skip_only", &skip_bytes, 1.0, &PeftParseOptions::default(), |_| {
                LoraRowTransform::Skip
            })
            .unwrap()
            .is_none()
        );

        let lokr_bytes = encode_f32_safetensors(
            &BTreeMap::new(),
            &[
                ("skip_me.lokr_w1.weight", &[2, 2][..], &[1.0f32, 0.0, 0.0, 1.0][..]),
                ("skip_me.lokr_w2.weight", &[2, 2][..], &[1.0f32, 0.0, 0.0, 1.0][..]),
            ],
            1 << 20,
        )
        .unwrap();
        let lokr_err = parse_safetensors_peft_lora(
            "lokr_fail",
            &lokr_bytes,
            1.0,
            &PeftParseOptions::default(),
            |_| LoraRowTransform::Skip,
        )
        .unwrap_err();
        assert!(
            matches!(lokr_err, Error::Unsupported(_)) && lokr_err.to_string().contains("LoKr"),
            "expected Error::Unsupported mentioning LoKr, got {lokr_err:?}"
        );
    }
}

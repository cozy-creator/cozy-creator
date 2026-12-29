//! MiniMax-H3 trunk variant resolution, AdaLN side-file tables, PDD-8 Turbo / Regenerate-2K /
//! ORB360 adapter loading, H3-specific DiT/VAE slot mounting, and `H3ReferenceMemoKey`.

#![forbid(unsafe_code)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]

use std::collections::BTreeSet;
use std::sync::Arc;

use serde_json::Value;
use strassen::adapter::{LoraSet, SafetensorsArchive};
use strassen::diffusion::vae_bf16_fallback_slot;
use strassen::exec::WeightEncoding;
use strassen::manifest::{SideFileTable, TensorNeedSet};
use strassen::{Error, Result};
use strassen_model::{
    HostLatentMemo, align_checkpoint_tensors_on_store, decode_checkpoint_tensor_f32,
    serialize_component_tensors_to_safetensors,
};
use tensorfs::store::Checkpoint;

use crate::pdd::{AdalnPrunedHostTables, AdalnTableLayout};
use crate::plates::{
    H3AdalnCurveStack, H3AdapterKind, H3AdapterStack, H3LoadedAdapter, H3ResolvedAdapterStack,
    is_h3_curve_tensor_key, load_h3_adapter_from_checkpoint, parse_h3_adapter_key,
    select_h3_adapter_component,
};
use crate::video_vae::H3DecoderMode;
use crate::{MinimaxH3Config, MinimaxH3Error, MinimaxH3Variant};

/// Canonical MiniMax-H3 AdaLN projection tensor patterns skipped when a precomputed side-file
/// AdaLN table (`tables/index.json` -> `adaln/{trunk}/default`) covers the requested schedule.
pub const H3_ADALN_EXCLUDE_PATTERNS: &[&str] = &[
    "transformer_blocks.*.adaln_proj.*",
    "time_embedder.*",
    "norm_out.linear.*",
];

/// Resolve the active MiniMax-H3 trunk component name (`"transformer"` or `"transformer_ref"`)
/// and effective [`MinimaxH3Variant`] available inside `primary_ck`.
pub fn resolve_effective_trunk(
    primary_ck: &Checkpoint,
    requested: MinimaxH3Variant,
) -> (&'static str, MinimaxH3Variant) {
    let req_name = requested.component_name();
    if primary_ck.header().component(req_name).is_some() {
        (req_name, requested)
    } else if primary_ck.header().component("transformer_ref").is_some() {
        ("transformer_ref", MinimaxH3Variant::Ref2va)
    } else {
        ("transformer", MinimaxH3Variant::Fl2va)
    }
}

/// Format the canonical `minimax-h3` active variant name (`minimax-h3-fl2va` vs `minimax-h3-ref2va`),
/// preserving custom variant fallback names when `trunk == MinimaxH3Variant::Custom`.
pub fn minimax_h3_active_variant_name(fallback: &str, trunk: MinimaxH3Variant) -> String {
    match trunk {
        MinimaxH3Variant::Fl2va => "minimax-h3-fl2va".to_owned(),
        MinimaxH3Variant::Ref2va => "minimax-h3-ref2va".to_owned(),
        MinimaxH3Variant::Custom => fallback.to_owned(),
    }
}

fn pdd8_component_name(trunk: MinimaxH3Variant) -> &'static str {
    match trunk {
        MinimaxH3Variant::Ref2va => "ref2va_turbo",
        MinimaxH3Variant::Fl2va | MinimaxH3Variant::Custom => "fl2va_turbo",
    }
}

fn strip_pdd8_trunk_prefix(key: &str) -> &str {
    key.strip_prefix("fl2va_turbo.")
        .or_else(|| key.strip_prefix("ref2va_turbo."))
        .unwrap_or(key)
}

fn is_pdd8_overlay_tensor_key(key: &str) -> bool {
    let stripped = strip_pdd8_trunk_prefix(key);
    matches!(
        stripped,
        "proj_out.weight"
            | "proj_out.bias"
            | "audio_proj_out.weight"
            | "audio_proj_out.bias"
            | "adaln_t_table"
            | "norm_out.table"
    ) || stripped.ends_with(".adaln_t_table")
        || stripped.ends_with(".adaln_proj.table")
        || parse_h3_adapter_key(stripped).is_some()
        || is_h3_curve_tensor_key(stripped)
}

fn decode_adaln_tables(
    label: &str,
    layout: AdalnTableLayout,
    cfg: &MinimaxH3Config,
    read_f32: impl Fn(&str) -> Result<(Vec<usize>, Vec<f32>)>,
) -> Result<Arc<AdalnPrunedHostTables>> {
    let hidden_size = cfg.hidden_size as usize;
    let expected_block_shape = [layout.num_block_rows(), 6, hidden_size];
    let mut block_tables = Vec::with_capacity(cfg.num_layers);
    for i in 0..cfg.num_layers {
        let key = format!("transformer_blocks.{i}.adaln_proj.table");
        let (shape, vals) = read_f32(&key)?;
        if shape != expected_block_shape {
            return Err(Error::Config(format!(
                "{label} {key} shape {shape:?} != expected {expected_block_shape:?}"
            )));
        }
        block_tables.push(vals);
    }
    let (norm_shape, norm_out_table) = read_f32("norm_out.table")?;
    let expected_norm_shape = [layout.num_timesteps(), 2, hidden_size];
    if norm_shape != expected_norm_shape {
        return Err(Error::Config(format!(
            "{label} norm_out.table shape {norm_shape:?} != expected {expected_norm_shape:?}"
        )));
    }
    let tables = AdalnPrunedHostTables::new(layout, hidden_size, norm_out_table, block_tables)
        .map_err(|e| Error::Config(format!("invalid {label} AdaLN tables: {e}")))?;
    Ok(Arc::new(tables))
}

/// Parse `AdalnPrunedHostTables` from PDD-8 Turbo `.safetensors` bytes via [`SafetensorsArchive`],
/// supporting both unprefixed (`norm_out.table`) and dual-trunk prefixed
/// (`{fl2va_turbo|ref2va_turbo}.norm_out.table`) layouts.
pub fn parse_pdd8_adaln_tables_from_safetensors(
    bytes: &[u8],
    trunk: MinimaxH3Variant,
    layout: AdalnTableLayout,
    cfg: &MinimaxH3Config,
) -> Result<Option<Arc<AdalnPrunedHostTables>>> {
    let archive = SafetensorsArchive::from_bytes(bytes)
        .map_err(|e| Error::Config(format!("invalid PDD-8 Turbo safetensors: {e}")))?;
    let prefix = if archive.contains("norm_out.table") {
        String::new()
    } else {
        let p = format!("{}.", pdd8_component_name(trunk));
        if !archive.contains(&format!("{p}norm_out.table")) {
            return Ok(None);
        }
        p
    };
    let tables = decode_adaln_tables("PDD-8 Turbo", layout, cfg, |leaf| {
        let key = format!("{prefix}{leaf}");
        let (shape, vals) = archive
            .read_f32(&key)
            .map_err(|e| Error::Config(format!("PDD-8 Turbo {e}")))?;
        Ok((shape.to_vec(), vals))
    })?;
    Ok(Some(tables))
}

fn json_has_adaln_layout_keys(val: &Value) -> bool {
    val.get("final_normalization").is_some()
        || val.get("adaln_tables").is_some()
        || val.get("table_keys").is_some()
        || val
            .get("cozy_h3")
            .and_then(|c| c.get("table_keys"))
            .is_some()
}

fn parse_pdd8_adaln_layout(
    checkpoint: &Checkpoint,
    comp_name: &str,
) -> Result<Option<AdalnTableLayout>> {
    if let Ok(raw) = checkpoint.asset(comp_name, "timestep-plan.json") {
        let doc: Value = serde_json::from_slice(&raw).map_err(|e| {
            Error::Config(format!("invalid {comp_name}/timestep-plan.json JSON: {e}"))
        })?;
        if json_has_adaln_layout_keys(&doc) {
            let layout = AdalnTableLayout::from_config_json(&doc).map_err(|e| {
                Error::Config(format!("invalid {comp_name}/timestep-plan.json layout: {e}"))
            })?;
            return Ok(Some(layout));
        }
    }
    if let Ok(comp) = checkpoint.component(comp_name)
        && let Ok(cfg_val) = comp.config_as::<Value>()
        && json_has_adaln_layout_keys(&cfg_val)
    {
        let layout = AdalnTableLayout::from_config_json(&cfg_val).map_err(|e| {
            Error::Config(format!("invalid {comp_name} config AdaLN layout: {e}"))
        })?;
        return Ok(Some(layout));
    }
    Ok(None)
}

/// Extract a PDD-8 Turbo trunk component (`"ref2va_turbo"` or `"fl2va_turbo"`) from a TensorFS
/// `Checkpoint` into an in-memory `.safetensors` buffer + optional `AdalnTableLayout`.
pub fn extract_pdd8_component_safetensors(
    checkpoint: &Checkpoint,
    trunk: MinimaxH3Variant,
) -> Result<(Vec<u8>, Option<AdalnTableLayout>)> {
    let comp_name = pdd8_component_name(trunk);
    let layout = parse_pdd8_adaln_layout(checkpoint, comp_name)?;
    let bytes = serialize_component_tensors_to_safetensors(checkpoint, comp_name, |key| {
        is_pdd8_overlay_tensor_key(key).then(|| strip_pdd8_trunk_prefix(key).to_owned())
    })?;
    Ok((bytes, layout))
}

fn find_h3_adaln_side_file_entry(
    checkpoint: &Checkpoint,
    comp_name: &str,
    schedule_tag: &str,
) -> Result<Option<(String, tensorfs::format::TableEntry)>> {
    let Some(index) = checkpoint
        .table_index()
        .map_err(|e| Error::Weights(format!("read {}: {e}", tensorfs::TABLE_INDEX_PATH)))?
    else {
        return Ok(None);
    };
    let mut candidates = vec![format!("adaln/{comp_name}/{schedule_tag}")];
    match comp_name {
        "transformer" => candidates.push(format!("adaln/fl2va/{schedule_tag}")),
        "transformer_ref" => candidates.push(format!("adaln/ref2va/{schedule_tag}")),
        _ => {}
    }
    for cand in candidates {
        if let Some(entry) = index.find(&cand) {
            return Ok(Some((cand, entry.clone())));
        }
    }
    if schedule_tag == "default" {
        for (id, entry) in index.for_component(comp_name) {
            if entry.kind == "adaln_table" {
                return Ok(Some((id.to_owned(), entry.clone())));
            }
        }
    }
    Ok(None)
}

/// Build a selective [`TensorNeedSet`] for MiniMax-H3 trunk `comp_name` when `checkpoint`'s
/// `tables/index.json` attaches a precomputed side-file AdaLN table covering the default schedule.
pub fn h3_trunk_need_set(
    checkpoint: &Checkpoint,
    comp_name: &str,
) -> Result<Option<TensorNeedSet>> {
    let Some((_table_id, entry)) = find_h3_adaln_side_file_entry(checkpoint, comp_name, "default")?
    else {
        return Ok(None);
    };
    let exclude_patterns: Vec<String> = if !entry.replaces.is_empty() {
        entry.replaces.clone()
    } else {
        H3_ADALN_EXCLUDE_PATTERNS
            .iter()
            .map(|p| (*p).to_owned())
            .collect()
    };
    let mut repo_files = BTreeSet::new();
    repo_files.insert(tensorfs::TABLE_INDEX_PATH.to_owned());
    repo_files.insert(entry.file);
    if let Some(meta) = entry.meta {
        repo_files.insert(meta);
    }
    Ok(Some(TensorNeedSet {
        component: comp_name.to_owned(),
        include_keys: BTreeSet::new(),
        exclude_patterns,
        include_assets: true,
        repo_files,
    }))
}

pub fn load_side_file_adaln_tables(
    checkpoint: &Checkpoint,
    comp_name: &str,
    schedule_tag: &str,
    cfg: &MinimaxH3Config,
) -> Result<Option<Arc<AdalnPrunedHostTables>>> {
    let Some((table_id, _)) = find_h3_adaln_side_file_entry(checkpoint, comp_name, schedule_tag)?
    else {
        return Ok(None);
    };
    let Some(side) = SideFileTable::load(checkpoint, &table_id)? else {
        return Ok(None);
    };
    let layout = if let Some(doc) = side.meta_json()?
        && json_has_adaln_layout_keys(&doc)
    {
        AdalnTableLayout::from_config_json(&doc).map_err(|e| {
            Error::Config(format!("invalid side-file table {table_id:?} metadata layout: {e}"))
        })?
    } else if let Some(fallback) = parse_pdd8_adaln_layout(checkpoint, comp_name)? {
        fallback
    } else {
        return Err(Error::Config(format!(
            "side-file AdaLN table {table_id:?} for `{comp_name}` is missing AdaLN layout metadata (meta JSON or component timestep-plan)"
        )));
    };
    let tables = AdalnPrunedHostTables::from_safetensors_bytes(
        comp_name,
        &side.safetensors_bytes,
        layout,
        cfg.num_layers,
        cfg.hidden_size as usize,
    )
    .map_err(|e| {
        Error::Config(format!(
            "invalid side-file AdaLN table {table_id:?} in `{comp_name}`: {e}"
        ))
    })?;
    Ok(Some(Arc::new(tables)))
}

/// Load baked `AdalnPrunedHostTables` for a MiniMax-H3 trunk component (`transformer` or
/// `transformer_ref`). Checks side-file tables first, falling back to embedded component tables.
pub fn load_base_adaln_tables_from_checkpoint(
    checkpoint: &Checkpoint,
    comp_name: &str,
    cfg: &MinimaxH3Config,
) -> Result<Option<Arc<AdalnPrunedHostTables>>> {
    if let Some(side_tables) = load_side_file_adaln_tables(checkpoint, comp_name, "default", cfg)? {
        return Ok(Some(side_tables));
    }
    let comp = checkpoint
        .component(comp_name)
        .map_err(|e| Error::Weights(e.to_string()))?;
    if !comp.tensors.iter().any(|t| t.key == "norm_out.table") {
        return Ok(None);
    }
    let layout = parse_pdd8_adaln_layout(checkpoint, comp_name)?.ok_or_else(|| {
        Error::Config(format!(
            "AdaLN-pruned component `{comp_name}` has `norm_out.table` but is missing AdaLN table layout metadata (`timestep-plan.json` or component config)"
        ))
    })?;
    let tables = AdalnPrunedHostTables::from_checkpoint_component(
        checkpoint,
        comp_name,
        layout,
        cfg.num_layers,
        cfg.hidden_size as usize,
    )
    .map_err(|e| Error::Config(format!("invalid base AdaLN tables in `{comp_name}`: {e}")))?;
    Ok(Some(Arc::new(tables)))
}

/// Loaded Open-H3-Regenerate-2K upscale overlay (`fl2va_regenerate` LoRA + baked LMS Sharp AdaLN
/// tables or runtime AdaLN curves).
#[derive(Clone)]
pub struct LoadedUpscale2kOverlay {
    pub lora_set: Option<Arc<LoraSet>>,
    pub adaln_tables: Option<Arc<AdalnPrunedHostTables>>,
    pub adaln_curves: Option<Arc<H3AdalnCurveStack>>,
    pub adapter_name: String,
}

/// The steps the upscale LoRA's own tables are for; None when it doesn't say.
pub(crate) fn upscale_2k_layout(checkpoint: &Checkpoint) -> Result<Option<AdalnTableLayout>> {
    parse_pdd8_adaln_layout(checkpoint, "fl2va_regenerate")
}

/// Stream-load the Open-H3-Regenerate-2K upscale refine overlay (on-disk `fl2va_regenerate`
/// component: rank-576 merged LoRA + baked LMS Sharp AdaLN curve tables) directly from a TensorFS
/// `Checkpoint`.
pub fn load_upscale_2k_overlay_from_checkpoint(
    checkpoint: &Checkpoint,
    cfg: &MinimaxH3Config,
    fallback_layout: &AdalnTableLayout,
) -> Result<LoadedUpscale2kOverlay> {
    const COMP_NAME: &str = "fl2va_regenerate";
    let comp = checkpoint.component(COMP_NAME).map_err(|_| {
        let avail: Vec<&str> = checkpoint
            .components()
            .iter()
            .map(|c| c.name.as_str())
            .collect();
        Error::Weights(format!(
            "Regenerate-2K overlay checkpoint is missing required `{COMP_NAME}` component (available: {avail:?})"
        ))
    })?;
    let layout = upscale_2k_layout(checkpoint)?.unwrap_or_else(|| fallback_layout.clone());

    let mut has_lora_tensors = false;
    let mut table_prefix: Option<&str> = None;
    for tensor in &comp.tensors {
        if tensor.key == "norm_out.table" {
            table_prefix = Some("");
        } else if tensor.key == "fl2va_regenerate.norm_out.table" {
            table_prefix = Some("fl2va_regenerate.");
        } else {
            let stripped = tensor
                .key
                .strip_prefix("fl2va_regenerate.")
                .unwrap_or(&tensor.key);
            if parse_h3_adapter_key(stripped).is_some() || is_h3_curve_tensor_key(stripped) {
                has_lora_tensors = true;
            }
        }
    }

    let (lora_set, adaln_curves) = if has_lora_tensors {
        let loaded = load_h3_adapter_from_checkpoint(
            COMP_NAME,
            H3AdapterKind::Upscale2k,
            checkpoint,
            COMP_NAME,
            1.0,
            None,
        )
        .map_err(|e| match e {
            MinimaxH3Error::Strassen(Error::Unsupported(msg)) => Error::Unsupported(msg),
            other => Error::Config(format!("invalid Regenerate-2K LoRA: {other}")),
        })?;
        let mut stack = H3AdapterStack::new();
        stack.push(loaded);
        let H3ResolvedAdapterStack {
            lora_set,
            adaln_curves,
        } = stack.into_parts();
        // When this same `fl2va_regenerate` component already carries pre-baked `adaln_tables`,
        // its own AdaLN curve deltas are already baked into those tables — do not re-emit them
        // and double-apply `base + 2 * curve` (`cr-712`).
        let curves = (table_prefix.is_none() && !adaln_curves.is_empty())
            .then(|| Arc::new(adaln_curves));
        let set = (!lora_set.is_empty()).then(|| Arc::new(lora_set));
        (set, curves)
    } else {
        (None, None)
    };

    let adaln_tables = if let Some(prefix) = table_prefix {
        Some(decode_adaln_tables("Regenerate-2K", layout, cfg, |leaf| {
            let key = format!("{prefix}{leaf}");
            let meta = comp.tensors.iter().find(|t| t.key == key).ok_or_else(|| {
                Error::Config(format!("Regenerate-2K missing AdaLN table {key:?}"))
            })?;
            let raw = checkpoint
                .read(COMP_NAME, &key)
                .map_err(|e| Error::Weights(format!("read {COMP_NAME}.{key}: {e}")))?;
            decode_checkpoint_tensor_f32(&key, &meta.dtype, &meta.shape, &raw)
        })?)
    } else {
        None
    };

    Ok(LoadedUpscale2kOverlay {
        lora_set,
        adaln_tables,
        adaln_curves,
        adapter_name: COMP_NAME.to_owned(),
    })
}

/// Stream-load an `orb360` LoRA TensorFS checkpoint (e.g. `matlowai/orb360@0.1.1`) directly
/// without materializing an intermediate safetensors buffer.
pub fn load_orb360_lora_from_checkpoint(checkpoint: &Checkpoint, strength: f32) -> Result<H3LoadedAdapter> {
    let comp_name = select_h3_adapter_component(checkpoint)
        .or_else(|| {
            checkpoint
                .components()
                .iter()
                .find(|c| !c.tensors.is_empty())
                .map(|c| c.name.as_str())
        })
        .ok_or_else(|| {
            Error::Weights("orb360 LoRA checkpoint contains no tensor components".into())
        })?;
    load_h3_adapter_from_checkpoint(
        "orb360",
        H3AdapterKind::Orb360,
        checkpoint,
        comp_name,
        strength,
        None,
    )
    .map_err(|e| match e {
        MinimaxH3Error::Strassen(Error::Unsupported(msg)) => Error::Unsupported(msg),
        other => Error::Config(format!("invalid orb360 LoRA: {other}")),
    })
}

/// Content-addressed cache key for one `H3VaeEncoder::encode_condition` output.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct H3ReferenceMemoKey {
    pub vae_identity: String,
    pub device_kind: &'static str,
    pub encoder_dtype: &'static str,
    pub num_frames: usize,
    pub height: u32,
    pub width: u32,
    pub v_channels: usize,
    pub seed: u64,
    pub pixels_sha256: [u8; 32],
}

/// Bounded host-RAM LRU cache of normalized MiniMax-H3 visual condition latents (0 bytes VRAM).
pub type H3ReferenceMemo = HostLatentMemo<H3ReferenceMemoKey, [usize; 5]>;

/// Preload block `norm1`/`norm2` weights, align tiny 1D non-BF16 norm/bias vectors inside
/// `transformer_blocks.*` / `token_refiner.*` to `BF16`, and preserve/promote `time_embedder.*`
/// in `F32` on `Full`-modulation checkpoints (`cr-669`, matching upstream `transformer_minimax_h3.py`)
/// on an already-mounted DiT slot.
pub fn align_h3_dit_on_store(
    store: &strassen::author::CheckpointWeightStore,
    slot: &str,
    ck: &Checkpoint,
    comp_name: &str,
) -> Result<()> {
    align_checkpoint_tensors_on_store(store, slot, ck, comp_name, |meta| {
        if meta.key.starts_with("time_embedder.")
            && matches!(meta.body, tensorfs::format::Body::Data(_))
        {
            return (meta.dtype != tensorfs::format::Dtype::F32)
                .then_some(tensorfs::format::Dtype::F32);
        }
        let is_block_norm = meta.shape.len() == 1
            && meta.key.starts_with("transformer_blocks.")
            && (meta.key.ends_with(".norm1.weight") || meta.key.ends_with(".norm2.weight"));
        let needs_bf16_align = meta.shape.len() == 1
            && meta.dtype != tensorfs::format::Dtype::BF16
            && (meta.key.starts_with("transformer_blocks.")
                || meta.key.starts_with("token_refiner."));
        (is_block_norm || needs_bf16_align).then_some(tensorfs::format::Dtype::BF16)
    })?;
    Ok(())
}

/// Mount a MiniMax-H3 DiT checkpoint component verbatim into [`strassen::author::CheckpointWeightStore`]:
/// - Preserves all `Body::Encoded` quantized weights (`int8.convrot`, `fp8`, `nvfp4`) and dense
///   weights with ZERO bulk host-side conversion (`review-5400-author` S15).
/// - Preloads block `norm1`/`norm2` weights and aligns tiny 1D non-BF16 norm/bias vectors inside
///   `transformer_blocks.*` / `token_refiner.*` to `BF16` in ONE parallel `read_targets_host` call.
/// - Leaves boundary projections (`proj_in`, `proj_out`, `audio_proj_in`, `audio_proj_out`,
///   `pdd_proj_out.*`) in their verbatim stored dtype (`linear_auto_cast` handles F32 & BF16 natively).
pub fn mount_h3_dit_on_store(
    store: &strassen::author::CheckpointWeightStore,
    slot: &str,
    ck: Arc<Checkpoint>,
    comp_name: &str,
) -> Result<()> {
    if !ck.header().is_v2() {
        return Err(Error::Weights(
            tensorfs::format::V2_REQUIRED_ERROR.to_owned(),
        ));
    }
    store
        .mount_checkpoint(slot, Arc::clone(&ck), comp_name)
        .map_err(|e| Error::Weights(format!("mount H3 DiT {comp_name}: {e}")))?;
    align_h3_dit_on_store(store, slot, &ck, comp_name)
}

/// Returns `true` for MiniMax-H3 ViT decoder residual-stream, LayerScale, normalization, and
/// boundary projection tensors that MUST stay in `F32` (never downcast to `BF16`/`F16`) to
/// prevent BF16 ULP crushing of tiny (`~0.003`) LayerScale updates and 7-bit RGB output banding
/// (`cr-666`, matching HF Diffusers `AutoencoderKLMiniMaxH3Image` & SGLang).
fn is_h3_vit_decoder_f32_tensor(key: &str) -> bool {
    if key.starts_with("post_quant_conv.") {
        return true;
    }
    let Some(rest) = key.strip_prefix("decoder.") else {
        return false;
    };
    matches!(
        rest,
        "proj_in.weight"
            | "proj_in.bias"
            | "register_tokens"
            | "norm_out.weight"
            | "norm_out.bias"
            | "proj_out.weight"
            | "proj_out.bias"
    ) || rest.ends_with(".scale1")
        || rest.ends_with(".scale2")
        || rest.ends_with(".norm1.weight")
        || rest.ends_with(".norm1.bias")
        || rest.ends_with(".norm2.weight")
        || rest.ends_with(".norm2.bias")
        || rest.ends_with(".norm_out.weight")
        || rest.ends_with(".norm_out.bias")
        || rest.ends_with(".proj_in.weight")
        || rest.ends_with(".proj_in.bias")
        || rest.ends_with(".proj_out.weight")
        || rest.ends_with(".proj_out.bias")
}

fn is_h3_vit_decoder_qk_norm_tensor(key: &str) -> bool {
    key.starts_with("decoder.")
        && (key.ends_with(".norm_q.weight")
            || key.ends_with(".norm_q.bias")
            || key.ends_with(".norm_k.weight")
            || key.ends_with(".norm_k.bias"))
}

/// Mount a MiniMax-H3 VAE (`vae` / `video_vae` / `vae_encoder` / `vae_decoder`) component verbatim
/// into [`strassen::author::CheckpointWeightStore`] without bulk host-side conversion on decoder
/// blocks, returning the native activation [`strassen::DType`]:
/// - On encoder slots (`slot.contains("encoder")`): the whole encoder and `quant_conv` in `F16`, whatever the checkpoint
///   holds. That's 54 to 64 dB from upstream's `F32`, where the VAE itself loses about 38, and `BF16` is 13 to 17 dB
///   further away (`cr-685`).
/// - On decoder slots: preserves (and promotes when needed) ViT decoder residual-stream LayerScale
///   (`scale1`/`scale2`), normalization (`norm1`/`norm2`/`norm_out`), and boundary projection
///   (`post_quant_conv`, `proj_in`, `register_tokens`, `proj_out`) tensors in `F32` (never
///   downcasting `F32` norms or LayerScales to `BF16`/`F16`, `cr-666`). A `video`'s blocks keep theirs in the blocks' own
///   type: 36 blocks over all of its frames in `F32` make decoding nearly half as long again, without a visible gain.
/// - H3-Image's attention and feed-forward work in `FP16` unless they're quantized (`cr-709`). So do the other decoders' that are
///   stored in `F32`, as there is no attention in that (`cr-695`); else those keep their type.
/// - Of other blocks it aligns only tiny (`<= 262_144` elements) mismatched biases via a single batched parallel
///   `read_targets_host` call.
pub fn mount_h3_vae_on_store(
    store: &strassen::author::CheckpointWeightStore,
    slot: &str,
    ck: Arc<Checkpoint>,
    comp_name: &str,
    mode: H3DecoderMode,
) -> Result<strassen::DType> {
    let video = mode == H3DecoderMode::Video3d;
    if !ck.header().is_v2() {
        return Err(Error::Weights(
            tensorfs::format::V2_REQUIRED_ERROR.to_owned(),
        ));
    }
    store
        .mount_checkpoint(slot, Arc::clone(&ck), comp_name)
        .map_err(|e| Error::Weights(format!("mount H3 VAE {comp_name}: {e}")))?;

    let comp = ck
        .component(comp_name)
        .map_err(|e| Error::Weights(e.to_string()))?;
    let is_encoder_slot = slot.contains("encoder");
    let is_decoder_slot = slot.contains("decoder");
    let has_encoded = !is_encoder_slot
        && comp.tensors.iter().any(|t| {
            !(is_decoder_slot
                && (t.key.starts_with("encoder.") || t.key.starts_with("quant_conv.")))
                && matches!(t.body, tensorfs::format::Body::Encoded { .. })
        });
    let native = if is_encoder_slot {
        strassen::DType::Fp16
    } else if has_encoded {
        strassen::DType::Bf16
    } else {
        let probe = comp
            .tensors
            .iter()
            .find(|t| t.key == "decoder.transformer_blocks.0.attn.to_q.weight")
            .or_else(|| {
                comp.tensors.iter().find(|t| {
                    t.key.starts_with("decoder.transformer_blocks.")
                        && t.key.ends_with(".attn.to_q.weight")
                })
            })
            .or_else(|| comp.tensors.iter().find(|t| t.key == "decoder.proj_in.weight"))
            .or_else(|| comp.tensors.iter().find(|t| t.key == "post_quant_conv.weight"))
            .or_else(|| {
                comp.tensors
                    .iter()
                    .find(|t| t.key.ends_with(".weight") && t.shape.len() >= 2)
            });
        match probe.map(|t| &t.dtype) {
            Some(tensorfs::format::Dtype::F16 | tensorfs::format::Dtype::F32) => strassen::DType::Fp16,
            _ if is_decoder_slot && mode == H3DecoderMode::Image2d => strassen::DType::Fp16,
            _ => strassen::DType::Bf16,
        }
    };

    let want_tfs = match native {
        strassen::DType::Fp16 => tensorfs::format::Dtype::F16,
        _ => tensorfs::format::Dtype::BF16,
    };
    align_checkpoint_tensors_on_store(store, slot, &ck, comp_name, |meta| {
        if (is_decoder_slot
            && (meta.key.starts_with("encoder.") || meta.key.starts_with("quant_conv.")))
            || (is_encoder_slot
                && (meta.key.starts_with("decoder.") || meta.key.starts_with("post_quant_conv.")))
        {
            return None;
        }
        if is_encoder_slot {
            return (meta.dtype != want_tfs).then(|| want_tfs.clone());
        }
        if !(video && meta.key.starts_with("decoder.transformer_blocks.")) {
            if is_h3_vit_decoder_f32_tensor(&meta.key) {
                let paired_encoded = meta.key.strip_suffix(".bias").is_some_and(|stem| {
                    comp.tensors.iter().any(|t| {
                        t.key.strip_suffix(".weight") == Some(stem)
                            && !matches!(t.body, tensorfs::format::Body::Data(_))
                    })
                });
                let desired_tfs = if paired_encoded {
                    want_tfs.clone()
                } else {
                    tensorfs::format::Dtype::F32
                };
                return (meta.dtype != desired_tfs).then_some(desired_tfs);
            }
            if is_h3_vit_decoder_qk_norm_tensor(&meta.key)
                && meta.dtype == tensorfs::format::Dtype::F32
            {
                return None;
            }
        }
        let numel: u64 = meta.shape.iter().copied().product();
        // If this is a `.bias` paired with a large plain `.weight` whose stored dtype differs from
        // `want_tfs` (e.g., native F16 dense weights alongside quantized/BF16 blocks), keep the
        // bias aligned with the paired weight's native dtype rather than `want_tfs`.
        let desired_tfs = if let Some(stem) = meta.key.strip_suffix(".bias")
            && let Some(w_meta) = comp
                .tensors
                .iter()
                .find(|t| t.key.strip_suffix(".weight") == Some(stem))
            && matches!(w_meta.body, tensorfs::format::Body::Data(_))
            && w_meta.shape.iter().copied().product::<u64>() > 262_144
        {
            w_meta.dtype.clone()
        } else if meta.shape.len() == 1 || numel <= 262_144 {
            want_tfs.clone()
        } else {
            return None;
        };
        (meta.dtype != desired_tfs).then_some(desired_tfs)
    })?;
    if is_decoder_slot && native == strassen::DType::Fp16 {
        let in_fp16 = |key: &str| key.starts_with("decoder.transformer_blocks.") && (video || !is_h3_vit_decoder_f32_tensor(key));
        let failed = |e| Error::Weights(format!("H3 VAE {comp_name} in FP16: {e}"));
        if !video {
            // Read only for a picture whose values outgrow FP16.
            store.mount_cast_slot(vae_bf16_fallback_slot(slot), slot, WeightEncoding::Bf16, in_fp16).map_err(failed)?;
        }
        store.convert_slot(slot, WeightEncoding::F16, in_fp16).map_err(failed)?;
    }
    Ok(native)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use strassen::author::{CheckpointWeightStore, WeightResolver};
    use tensorfs::format::{
        Body, COZY_ARCH_MINIMAX_H3_VIDEO_VAE, ClassRef, Component, ComponentV2, Config, Dtype,
        GROUP_PINNED_SHARED, GroupKind, GroupMeta, Header, Location, Metadata, SLAB_ALIGN,
        Tensor as TfsTensor,
    };

    use super::*;

    fn encode_f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn encode_bf16_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter()
            .flat_map(|v| {
                let bits = v.to_bits();
                let round = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
                ((round >> 16) as u16).to_le_bytes()
            })
            .collect()
    }

    /// A VAE in one part, `vae`, of these tensors.
    fn checkpoint_of(tfs: &tensorfs::store::Store, specs: Vec<(&str, Dtype, Vec<u64>, Vec<u8>)>) -> Arc<Checkpoint> {
        let mut blob = Vec::new();
        let mut tensors = Vec::with_capacity(specs.len());
        for (key, dtype, shape, bytes) in specs {
            let aligned_off = blob.len().next_multiple_of(256);
            blob.resize(aligned_off, 0);
            let offset = blob.len() as u64;
            let length = bytes.len() as u64;
            blob.extend_from_slice(&bytes);
            tensors.push(TfsTensor {
                key: key.to_owned(),
                dtype,
                shape,
                body: Body::Data(Location { chunk: 0, offset, length }),
            });
        }
        let aligned_len = (blob.len() as u64).max(SLAB_ALIGN).next_multiple_of(SLAB_ALIGN);
        blob.resize(aligned_len as usize, 0);
        let obj = tfs.put_bytes(&blob).unwrap();
        let num_tensors = tensors.len();
        let comp = ComponentV2 {
            component: Component {
                name: "vae".into(),
                class: ClassRef::new("test", "1", "vae"),
                config: Config::default(),
                tensors,
                assets: BTreeMap::new(),
                ..Default::default()
            },
            arch: COZY_ARCH_MINIMAX_H3_VIDEO_VAE.into(),
            groups: BTreeMap::from([(
                GROUP_PINNED_SHARED,
                GroupMeta { kind: GroupKind::PinnedShared, aligned_bytes: obj.length },
            )]),
            tensor_groups: vec![GROUP_PINNED_SHARED; num_tensors],
        };
        let header = Header::new_v2(vec![obj], None, vec![comp], Metadata::new()).unwrap();
        let href = tfs.put_bytes(&header.to_cbor().unwrap()).unwrap();
        Arc::new(tfs.checkpoint_by_digest(&href.sha256).unwrap())
    }

    /// A picture's decoder works in FP16, but for what its makers pin to F32: H3-Image's `bf16-full`, whose whole VAE is stored in F32,
    /// and the lanes that store it in BF16.
    #[test]
    fn a_picture_is_decoded_in_fp16_from_either_type() {
        use strassen::exec::kernels::ExecTarget;
        use strassen::exec::planner::{HardwareBudget, compile_plan_ladder_prepared};
        use strassen::exec::{OpKind, bind_cuda_plan};
        use strassen::prelude::*;

        use crate::video_vae::{H3ViTDecoderConfig, forward_h3_vit_decoder_tiles};

        let cfg = H3ViTDecoderConfig { num_layers: 1, num_attention_heads: 8, ..H3ViTDecoderConfig::image_2d() };
        let (dim, ffn, latent, out) = (cfg.dim() as u64, cfg.ffn_dim() as u64, cfg.latent_channels as u64, cfg.proj_out_dim() as u64);
        let mut shapes: Vec<(String, Vec<u64>)> = vec![
            ("post_quant_conv.weight".into(), vec![latent, latent, 1, 1]), ("post_quant_conv.bias".into(), vec![latent]),
            ("decoder.register_tokens".into(), vec![1, cfg.num_register_tokens as u64, dim]),
        ];
        let block = "decoder.transformer_blocks.0";
        shapes.extend(["norm1.weight", "norm2.weight", "scale1", "scale2"].map(|name| (format!("{block}.{name}"), vec![dim])));
        shapes.push(("decoder.norm_out.weight".into(), vec![dim]));
        shapes.push(("decoder.norm_out.bias".into(), vec![dim]));
        let mut linear = |name: &str, rows: u64, columns: u64| {
            shapes.extend([(format!("{name}.weight"), vec![rows, columns]), (format!("{name}.bias"), vec![rows])]);
        };
        linear("decoder.proj_in", dim, latent);
        linear("decoder.proj_out", out, dim);
        for name in ["to_q", "to_k", "to_v", "to_out.0"] {
            linear(&format!("{block}.attn.{name}"), dim, dim);
        }
        linear(&format!("{block}.ff.net.0.proj"), 2 * ffn, dim);
        linear(&format!("{block}.ff.net.2"), dim, ffn);

        let dir = tempfile::tempdir().unwrap();
        let tfs = tensorfs::store::Store::shared(dir.path().join("store")).unwrap();
        for (stored, bytes) in [(Dtype::F32, 4), (Dtype::BF16, 2)] {
            let specs = shapes.iter().map(|(key, shape)| (key.as_str(), stored.clone(), shape.clone(), vec![0; bytes * shape.iter().product::<u64>() as usize])).collect();
            let (ws, slot) = (CheckpointWeightStore::new(), "vae_decoder");
            let ck = checkpoint_of(&tfs, specs);
            assert_eq!(mount_h3_vae_on_store(&ws, slot, Arc::clone(&ck), "vae", H3DecoderMode::Image2d).unwrap(), DType::Fp16);
            for (name, encoding) in [("norm1.weight", WeightEncoding::F32), ("attn.to_q.weight", WeightEncoding::Bf16)] {
                assert_eq!(ws.resolve(&vae_bf16_fallback_slot(slot), &format!("{block}.{name}")).unwrap().encoding, encoding, "{name}");
            }
            // A video's and P-H3-Image's keep the type they're stored in, but for F32. A video's norms are in the blocks' type too.
            let (dtype, encoding) = if stored == Dtype::F32 { (DType::Fp16, WeightEncoding::F16) } else { (DType::Bf16, WeightEncoding::Bf16) };
            for (slot, mode, norms) in [("video_decoder", H3DecoderMode::Video3d, encoding), ("p_h3_decoder", H3DecoderMode::PH3Image3d, WeightEncoding::F32)] {
                assert_eq!(mount_h3_vae_on_store(&ws, slot, Arc::clone(&ck), "vae", mode).unwrap(), dtype);
                for (name, encoding) in [("norm1.weight", norms), ("scale1", norms), ("attn.to_q.weight", encoding), ("ff.net.2.weight", encoding), ("ff.net.2.bias", encoding)] {
                    assert_eq!(ws.resolve(slot, &format!("{block}.{name}")).unwrap().encoding, encoding, "{slot} {name}");
                }
            }

            let (tiles, side) = (2, 2);
            let rope = vec![side * side + cfg.num_suffix_tokens(), cfg.rotary_dim() / 2];
            let graph = Ops::record(
                &[
                    ("z", TensorDesc::contiguous(vec![tiles, cfg.latent_channels, side, side], DType::F32)),
                    ("cos", TensorDesc::contiguous(rope.clone(), DType::F32)),
                    ("sin", TensorDesc::contiguous(rope, DType::F32)),
                    ("cls", TensorDesc::contiguous(vec![1, 1, cfg.dim()], DType::F32)),
                ],
                &ws,
                |ops, xs| forward_h3_vit_decoder_tiles(&ops.slot(slot)?, &cfg, xs[0], xs[1], xs[2], xs[3]),
            )
            .unwrap();
            let types = |of: fn(&OpKind) -> bool| graph.nodes.iter().filter(|n| of(&n.op)).map(|n| graph.value_desc(n.inputs[0]).unwrap().dtype).collect::<Vec<_>>();
            assert_eq!(types(|op| matches!(op, OpKind::Attention(_))), [DType::Fp16]);
            assert_eq!(types(|op| matches!(op, OpKind::GateResidual { .. })), [DType::F32; 2]);
            let budget = HardwareBudget { usable_vram_bytes: 24 << 30, vram_cap_bytes: None, pcie_h2d_gbps: 25.0, steps: 1, block_compute_ms_hint: 1.0 };
            for target in [ExecTarget::Sm89, ExecTarget::Sm120] {
                let ladder = compile_plan_ladder_prepared(&graph, target, &budget, |_, _| Ok(1 << 20)).unwrap_or_else(|e| panic!("plan on {target}: {e}"));
                bind_cuda_plan(&graph, ladder.primary().expect("tier 0")).unwrap_or_else(|e| panic!("bind_cuda_plan on {target}: {e}"));
            }
        }
    }

    #[test]
    fn mount_h3_vae_on_store_preserves_f32_decoder_residual_and_boundary_tensors() {
        let dir = tempfile::tempdir().unwrap();
        let tfs = tensorfs::store::Store::shared(dir.path().join("store")).unwrap();

        let scale_exact = [0.003_f32, -0.003, 0.0015, 0.0045];
        let specs: Vec<(&str, Dtype, Vec<u64>, Vec<u8>)> = vec![
            // Alphabetically before `decoder.transformer_blocks.*` to also verify `native` probing.
            ("decoder.norm_out.bias", Dtype::F32, vec![4], encode_f32_bytes(&[0.0; 4])),
            ("decoder.norm_out.weight", Dtype::F32, vec![4], encode_f32_bytes(&[1.0; 4])),
            ("decoder.proj_in.bias", Dtype::BF16, vec![4], encode_bf16_bytes(&[0.0; 4])),
            ("decoder.proj_in.weight", Dtype::BF16, vec![4, 2], encode_bf16_bytes(&[0.5; 8])),
            ("decoder.proj_out.bias", Dtype::BF16, vec![12], encode_bf16_bytes(&[0.0; 12])),
            ("decoder.proj_out.weight", Dtype::BF16, vec![12, 4], encode_bf16_bytes(&[0.25; 48])),
            ("decoder.register_tokens", Dtype::BF16, vec![1, 1, 4], encode_bf16_bytes(&[0.0; 4])),
            ("decoder.transformer_blocks.0.attn.to_q.bias", Dtype::F32, vec![4], encode_f32_bytes(&[0.0; 4])),
            ("decoder.transformer_blocks.0.attn.to_q.weight", Dtype::BF16, vec![4, 4], encode_bf16_bytes(&[0.1; 16])),
            ("decoder.transformer_blocks.0.norm1.weight", Dtype::F32, vec![4], encode_f32_bytes(&[1.0; 4])),
            ("decoder.transformer_blocks.0.norm2.weight", Dtype::F32, vec![4], encode_f32_bytes(&[1.0; 4])),
            ("decoder.transformer_blocks.0.scale1", Dtype::F32, vec![4], encode_f32_bytes(&scale_exact)),
            ("decoder.transformer_blocks.0.scale2", Dtype::F32, vec![4], encode_f32_bytes(&scale_exact)),
            ("post_quant_conv.bias", Dtype::BF16, vec![2], encode_bf16_bytes(&[0.0; 2])),
            ("post_quant_conv.weight", Dtype::BF16, vec![2, 2, 1, 1], encode_bf16_bytes(&[1.0; 4])),
            ("encoder.down_blocks.0.resnets.0.conv1.weight", Dtype::BF16, vec![4, 4, 1, 1, 1], encode_bf16_bytes(&[0.1; 16])),
            ("encoder.down_blocks.0.resnets.0.norm1.weight", Dtype::F32, vec![4], encode_f32_bytes(&[1.0; 4])),
        ];

        let ck = checkpoint_of(&tfs, specs);

        let ws = CheckpointWeightStore::new();
        let dec_dt = mount_h3_vae_on_store(&ws, "vae_decoder", Arc::clone(&ck), "vae", H3DecoderMode::Image2d).unwrap();
        assert_eq!(dec_dt, strassen::DType::Fp16);

        for f32_key in [
            "decoder.transformer_blocks.0.scale1",
            "decoder.transformer_blocks.0.scale2",
            "decoder.transformer_blocks.0.norm1.weight",
            "decoder.transformer_blocks.0.norm2.weight",
            "decoder.norm_out.weight",
            "decoder.norm_out.bias",
            "decoder.proj_in.weight",
            "decoder.proj_in.bias",
            "decoder.proj_out.weight",
            "decoder.proj_out.bias",
            "decoder.register_tokens",
            "post_quant_conv.weight",
            "post_quant_conv.bias",
        ] {
            let meta = ws.resolve("vae_decoder", f32_key).unwrap();
            assert_eq!(
                meta.encoding,
                WeightEncoding::F32,
                "{f32_key} must stay F32 on decoder slot, got {:?}",
                meta.encoding
            );
        }
        // LayerScale values must survive bit-for-bit in F32 (never BF16-rounded).
        let read_s1 = ws.read_f32("vae_decoder", "decoder.transformer_blocks.0.scale1").unwrap();
        assert_eq!(read_s1, scale_exact);
        for key in ["decoder.transformer_blocks.0.attn.to_q.weight", "decoder.transformer_blocks.0.attn.to_q.bias"] {
            assert_eq!(ws.resolve("vae_decoder", key).unwrap().encoding, WeightEncoding::F16, "{key}");
        }

        // Encoder slot must keep GroupNorm weights aligned to native BF16 (CUDA GroupNorm is half-only).
        // A video's blocks work in their own type, and only what surrounds them in F32.
        mount_h3_vae_on_store(&ws, "video_decoder", Arc::clone(&ck), "vae", H3DecoderMode::Video3d).unwrap();
        for (key, encoding) in [
            ("decoder.transformer_blocks.0.norm1.weight", WeightEncoding::Bf16),
            ("decoder.transformer_blocks.0.scale2", WeightEncoding::Bf16),
            ("decoder.norm_out.weight", WeightEncoding::F32),
            ("decoder.proj_out.weight", WeightEncoding::F32),
        ] {
            assert_eq!(ws.resolve("video_decoder", key).unwrap().encoding, encoding, "{key}");
        }

        // The encoder is in FP16 throughout, whatever the checkpoint holds.
        let enc_dt = mount_h3_vae_on_store(&ws, "vae_encoder", ck, "vae", H3DecoderMode::Image2d).unwrap();
        assert_eq!(enc_dt, strassen::DType::Fp16);
        for key in ["encoder.down_blocks.0.resnets.0.conv1.weight", "encoder.down_blocks.0.resnets.0.norm1.weight"] {
            assert_eq!(ws.resolve("vae_encoder", key).unwrap().encoding, WeightEncoding::F16, "{key}");
        }
    }
}

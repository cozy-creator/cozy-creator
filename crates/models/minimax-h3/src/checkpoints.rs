//! Shared MiniMax-H3 checkpoint loading, AdaLN side-file tables, PDD-8 Turbo / Regenerate-2K /
//! ORB360 / standalone PEFT LoRA extraction, host-RAM `H3ReferenceMemo`, and shared media/VRAM
//! helpers used by `MinimaxH3Plugin`, `MinimaxH3ImagePlugin`, and `PH3ImagePlugin`.

#![forbid(unsafe_code)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use cozy_plugin_spec::ImageFormat;
use serde_json::{Value, json};
use strassen::adapter::{
    AttentionBackend, AttentionPolicy, InferenceProfile, LoraAdapter, LoraFormat, LoraLayerDelta,
    LoraSet, LoraTensorRole, ModelWorkload, parse_lora_key,
};
use strassen::weights::COMPOSED_ADAPTER_GRAPH_ASSET;
use strassen::weights::{SideFileTable, TensorNeedSet};
use strassen::{Error, QuantLane, Result, SmArch};
use strassen_components::fixture::convert_bytes_to_f32;
use tensorfs::format::config_json;
use tensorfs::store::Checkpoint;

use crate::pdd::{AdalnPrunedHostTables, AdalnTableLayout};
use crate::plates::{
    H3AdapterKind, H3AdapterStack, load_h3_adapter_from_checkpoint, parse_h3_adapter_key,
};
use crate::{MinimaxH3Config, MinimaxH3Variant};

/// Canonical MiniMax-H3 AdaLN projection tensor patterns skipped when a precomputed side-file
/// AdaLN table (`tables/index.json` -> `adaln/{trunk}/default`) covers the requested schedule.
pub const H3_ADALN_EXCLUDE_PATTERNS: &[&str] = &[
    "transformer_blocks.*.adaln_proj.*",
    "time_embedder.*",
    "norm_out.linear.*",
];

/// Default maximum number of host-backed visual reference/guide/keyframe latents retained by
/// [`H3ReferenceMemo`] per warm session.
pub const H3_REFERENCE_MEMO_MAX_ENTRIES: usize = 128;
/// Default maximum host-RAM footprint (512 MiB; 0 bytes GPU VRAM) for [`H3ReferenceMemo`].
pub const H3_REFERENCE_MEMO_MAX_BYTES: usize = 512 * 1024 * 1024;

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

/// PDD-8 Turbo TensorFS component name for a MiniMax-H3 trunk variant.
pub fn pdd8_component_name(trunk: MinimaxH3Variant) -> &'static str {
    match trunk {
        MinimaxH3Variant::Ref2va => "ref2va_turbo",
        MinimaxH3Variant::Fl2va | MinimaxH3Variant::Custom => "fl2va_turbo",
    }
}

pub fn strip_pdd8_trunk_prefix(key: &str) -> &str {
    key.strip_prefix("fl2va_turbo.")
        .or_else(|| key.strip_prefix("ref2va_turbo."))
        .unwrap_or(key)
}

pub fn is_pdd8_overlay_tensor_key(key: &str) -> bool {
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
}

pub fn safetensors_has_key(bytes: &[u8], target: &str) -> bool {
    if bytes.len() < 8 {
        return false;
    }
    let Ok(hdr_len) = usize::try_from(u64::from_le_bytes(bytes[0..8].try_into().unwrap())) else {
        return false;
    };
    let Some(data_start) = 8usize.checked_add(hdr_len) else {
        return false;
    };
    if bytes.len() < data_start {
        return false;
    }
    let Ok(hdr) = serde_json::from_slice::<serde_json::Map<String, Value>>(&bytes[8..data_start])
    else {
        return false;
    };
    hdr.contains_key(target)
}

/// Parse `AdalnPrunedHostTables` from raw PDD-8 Turbo `.safetensors` bytes, supporting both
/// unprefixed (`norm_out.table` / `transformer_blocks.{i}.adaln_proj.table`) and dual-trunk
/// prefixed (`{fl2va_turbo|ref2va_turbo}.norm_out.table` / `...adaln_proj.table`) layouts.
pub fn parse_pdd8_adaln_tables_from_safetensors(
    bytes: &[u8],
    trunk: MinimaxH3Variant,
    layout: AdalnTableLayout,
    cfg: &MinimaxH3Config,
) -> Result<Option<Arc<AdalnPrunedHostTables>>> {
    let comp_name = pdd8_component_name(trunk);
    if safetensors_has_key(bytes, "norm_out.table") {
        let tables = AdalnPrunedHostTables::from_safetensors_bytes(
            comp_name,
            bytes,
            layout,
            cfg.num_layers,
            cfg.hidden_size as usize,
        )
        .map_err(|e| Error::Config(format!("invalid PDD-8 Turbo AdaLN tables: {e}")))?;
        return Ok(Some(Arc::new(tables)));
    }

    let prefix = format!("{comp_name}.");
    let prefixed_norm = format!("{prefix}norm_out.table");
    if !safetensors_has_key(bytes, &prefixed_norm) {
        return Ok(None);
    }

    let hdr_len = usize::try_from(u64::from_le_bytes(bytes[0..8].try_into().unwrap()))
        .map_err(|_| Error::Config("PDD-8 Turbo safetensors header length overflows usize".into()))?;
    let data_start = 8usize
        .checked_add(hdr_len)
        .ok_or_else(|| Error::Config("PDD-8 Turbo safetensors header offset overflow".into()))?;
    let hdr: serde_json::Map<String, Value> = serde_json::from_slice(&bytes[8..data_start])
        .map_err(|e| Error::Config(format!("invalid PDD-8 Turbo safetensors header: {e}")))?;
    let data = &bytes[data_start..];

    let mut out_hdr = BTreeMap::<String, Value>::new();
    let mut payload = Vec::new();
    let mut cursor = 0usize;

    for (key, meta) in &hdr {
        let Some(stripped) = key.strip_prefix(&prefix) else {
            continue;
        };
        if stripped != "norm_out.table" && !stripped.ends_with(".adaln_proj.table") {
            continue;
        }
        let offsets = meta
            .get("data_offsets")
            .and_then(Value::as_array)
            .filter(|a| a.len() == 2)
            .ok_or_else(|| {
                Error::Config(format!("PDD-8 Turbo tensor {key:?} missing data_offsets"))
            })?;
        let src_start = offsets[0]
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| Error::Config(format!("invalid start offset for {key:?}")))?;
        let src_end = offsets[1]
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| Error::Config(format!("invalid end offset for {key:?}")))?;
        if src_start > src_end || src_end > data.len() {
            return Err(Error::Config(format!(
                "PDD-8 Turbo tensor {key:?} data_offsets [{src_start}, {src_end}) out of bounds ({} B)",
                data.len()
            )));
        }
        let raw = &data[src_start..src_end];
        let dst_start = cursor;
        cursor = cursor
            .checked_add(raw.len())
            .ok_or_else(|| Error::Config("PDD-8 Turbo AdaLN table payload overflow".into()))?;
        let mut entry = meta.clone();
        if let Some(obj) = entry.as_object_mut() {
            obj.insert("data_offsets".into(), json!([dst_start, cursor]));
        }
        out_hdr.insert(stripped.to_owned(), entry);
        payload.extend_from_slice(raw);
    }

    let out_hdr_bytes = serde_json::to_vec(&out_hdr)?;
    let mut st_bytes = Vec::with_capacity(8 + out_hdr_bytes.len() + payload.len());
    st_bytes.extend_from_slice(&(out_hdr_bytes.len() as u64).to_le_bytes());
    st_bytes.extend_from_slice(&out_hdr_bytes);
    st_bytes.extend_from_slice(&payload);

    let tables = AdalnPrunedHostTables::from_safetensors_bytes(
        comp_name,
        &st_bytes,
        layout,
        cfg.num_layers,
        cfg.hidden_size as usize,
    )
    .map_err(|e| Error::Config(format!("invalid PDD-8 Turbo AdaLN tables: {e}")))?;
    Ok(Some(Arc::new(tables)))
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

pub fn parse_pdd8_adaln_layout(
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
        && let Ok(cfg_val) = serde_json::from_slice::<Value>(&config_json(&comp.config))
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
    let comp = checkpoint.component(comp_name).map_err(|_| {
        let avail: Vec<&str> = checkpoint
            .components()
            .iter()
            .map(|c| c.name.as_str())
            .collect();
        Error::Weights(format!(
            "PDD-8 Turbo checkpoint is missing required `{comp_name}` component (available: {avail:?})"
        ))
    })?;

    let layout = parse_pdd8_adaln_layout(checkpoint, comp_name)?;

    let mut header = BTreeMap::<String, Value>::new();
    let mut direct_locs: Vec<(&tensorfs::format::Location, usize)> = Vec::new();
    let mut all_direct = true;
    let mut cursor = 0usize;

    for tensor in &comp.tensors {
        if !is_pdd8_overlay_tensor_key(&tensor.key) {
            continue;
        }
        match &tensor.body {
            tensorfs::format::Body::Data(at) => {
                let len = usize::try_from(at.length).map_err(|_| {
                    Error::Weights("PDD-8 Turbo safetensors tensor length overflow".into())
                })?;
                let start = cursor;
                cursor = cursor.checked_add(len).ok_or_else(|| {
                    Error::Weights("PDD-8 Turbo safetensors payload overflow".into())
                })?;
                header.insert(
                    strip_pdd8_trunk_prefix(&tensor.key).to_owned(),
                    json!({
                        "dtype": tensor.dtype.name(),
                        "shape": tensor.shape,
                        "data_offsets": [start, cursor],
                    }),
                );
                direct_locs.push((at, len));
            }
            tensorfs::format::Body::Encoded { .. } => {
                all_direct = false;
                break;
            }
        }
    }

    if all_direct && !header.is_empty() {
        let header_bytes = serde_json::to_vec(&header)?;
        let payload_start = 8 + header_bytes.len();
        let mut out = vec![0u8; payload_start + cursor];
        out[..8].copy_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out[8..payload_start].copy_from_slice(&header_bytes);
        let mut targets: Vec<(&tensorfs::format::Location, &mut [u8])> =
            Vec::with_capacity(direct_locs.len());
        let mut rem = &mut out[payload_start..];
        for (at, len) in direct_locs {
            let (head, tail) = rem.split_at_mut(len);
            targets.push((at, head));
            rem = tail;
        }
        checkpoint
            .read_targets_host(&mut targets)
            .map_err(|e| Error::Weights(format!("batched read {comp_name}: {e}")))?;
        return Ok((out, layout));
    }

    header.clear();
    let mut payload = Vec::new();
    cursor = 0usize;
    for tensor in &comp.tensors {
        if !is_pdd8_overlay_tensor_key(&tensor.key) {
            continue;
        }
        let raw = checkpoint
            .read(comp_name, &tensor.key)
            .map_err(|e| Error::Weights(format!("read {comp_name}.{}: {e}", tensor.key)))?;
        let start = cursor;
        cursor = cursor
            .checked_add(raw.len())
            .ok_or_else(|| Error::Weights("PDD-8 Turbo safetensors payload overflow".into()))?;
        header.insert(
            strip_pdd8_trunk_prefix(&tensor.key).to_owned(),
            json!({
                "dtype": tensor.dtype.name(),
                "shape": tensor.shape,
                "data_offsets": [start, cursor],
            }),
        );
        payload.extend_from_slice(&raw);
    }

    if header.is_empty() {
        return Err(Error::Weights(format!(
            "PDD-8 Turbo component `{comp_name}` contains no overlay LoRA or output head tensors"
        )));
    }

    let header_bytes = serde_json::to_vec(&header)?;
    let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&payload);
    Ok((out, layout))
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

/// Loaded Open-H3-Regenerate-2K overlay (`fl2va_regenerate` LoRA + baked LMS Sharp AdaLN tables).
#[derive(Clone)]
pub struct LoadedRegenerate2kOverlay {
    pub lora_set: Option<Arc<LoraSet>>,
    pub adaln_tables: Option<Arc<AdalnPrunedHostTables>>,
    pub adapter_name: String,
}

/// Extract and load the Open-H3-Regenerate-2K refine overlay (`fl2va_regenerate` component:
/// rank-576 merged LoRA + baked LMS Sharp AdaLN curve tables) from a TensorFS `Checkpoint`.
pub fn load_regenerate_2k_overlay_from_checkpoint(
    checkpoint: &Checkpoint,
    cfg: &MinimaxH3Config,
    fallback_layout: &AdalnTableLayout,
) -> Result<LoadedRegenerate2kOverlay> {
    let comp_name = if checkpoint.header().component("fl2va_regenerate").is_some() {
        "fl2va_regenerate"
    } else {
        let avail: Vec<&str> = checkpoint
            .components()
            .iter()
            .map(|c| c.name.as_str())
            .collect();
        return Err(Error::Weights(format!(
            "Regenerate-2K overlay checkpoint is missing required `fl2va_regenerate` component (available: {avail:?})"
        )));
    };
    let comp = checkpoint
        .component(comp_name)
        .map_err(|e| Error::Weights(e.to_string()))?;
    let layout = parse_pdd8_adaln_layout(checkpoint, comp_name)?
        .unwrap_or_else(|| fallback_layout.clone());

    let mut has_lora_tensors = false;
    let mut tbl_hdr = BTreeMap::<String, Value>::new();
    let mut tbl_data = Vec::new();

    for tensor in &comp.tensors {
        let stripped = tensor
            .key
            .strip_prefix("fl2va_regenerate.")
            .unwrap_or(&tensor.key);
        if stripped == "norm_out.table" || stripped.ends_with(".adaln_proj.table") {
            let raw = checkpoint
                .read(comp_name, &tensor.key)
                .map_err(|e| Error::Weights(format!("read {comp_name}.{}: {e}", tensor.key)))?;
            let start = tbl_data.len();
            tbl_data.extend_from_slice(&raw);
            let end = tbl_data.len();
            tbl_hdr.insert(
                stripped.to_owned(),
                json!({
                    "dtype": tensor.dtype.name(),
                    "shape": tensor.shape,
                    "data_offsets": [start, end],
                }),
            );
        } else if parse_h3_adapter_key(stripped).is_some() {
            has_lora_tensors = true;
        }
    }

    let build_st = |hdr: &BTreeMap<String, Value>, payload: &[u8]| -> Result<Vec<u8>> {
        let hdr_bytes = serde_json::to_vec(hdr)?;
        let mut out = Vec::with_capacity(8 + hdr_bytes.len() + payload.len());
        out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&hdr_bytes);
        out.extend_from_slice(payload);
        Ok(out)
    };

    // Stream-decode directly from the TensorFS checkpoint without building a 5.8 GiB intermediate
    // safetensors copy or cloning the 11.6 GiB F32 LoraAdapter (cuts peak RAM from ~37 GiB -> 11.6 GiB/rank).
    let lora_set = if has_lora_tensors {
        let loaded = load_h3_adapter_from_checkpoint(
            comp_name,
            H3AdapterKind::Regenerate2k,
            checkpoint,
            comp_name,
            1.0,
            None,
        )
        .map_err(|e| Error::Config(format!("invalid Regenerate-2K LoRA: {e}")))?;
        let mut stack = H3AdapterStack::new();
        stack.push(loaded);
        Some(Arc::new(stack.into_lora_set()))
    } else {
        None
    };

    let adaln_tables = if tbl_hdr.contains_key("norm_out.table") {
        let tbl_st = build_st(&tbl_hdr, &tbl_data)?;
        let tables = AdalnPrunedHostTables::from_safetensors_bytes(
            comp_name,
            &tbl_st,
            layout,
            cfg.num_layers,
            cfg.hidden_size as usize,
        )
        .map_err(|e| Error::Config(format!("invalid Regenerate-2K AdaLN tables: {e}")))?;
        Some(Arc::new(tables))
    } else {
        None
    };

    Ok(LoadedRegenerate2kOverlay {
        lora_set,
        adaln_tables,
        adapter_name: comp_name.to_owned(),
    })
}

/// Serialize an `orb360` LoRA TensorFS checkpoint (e.g. `matlowai/orb360@0.1.1`) into standard
/// safetensors bytes so MiniMax-H3's adapter loader applies it cleanly on `transformer_ref`.
pub fn extract_orb360_lora_safetensors(checkpoint: &Checkpoint) -> Result<Vec<u8>> {
    const PREFERRED_COMPONENTS: &[&str] = &[
        "lora",
        "orb360",
        "adapter",
        "transformer_ref",
        "transformer",
        "model",
    ];
    let comp = PREFERRED_COMPONENTS
        .iter()
        .find_map(|name| {
            checkpoint
                .component(name)
                .ok()
                .filter(|c| !c.tensors.is_empty())
        })
        .or_else(|| {
            checkpoint
                .components()
                .iter()
                .find(|c| !c.tensors.is_empty())
        })
        .ok_or_else(|| {
            Error::Weights("orb360 LoRA checkpoint contains no tensor components".into())
        })?;

    let mut header = BTreeMap::<String, Value>::new();
    let mut payload = Vec::new();
    let mut cursor = 0usize;
    for tensor in &comp.tensors {
        if header.contains_key(&tensor.key) {
            return Err(Error::Weights(format!(
                "duplicate tensor key `{}` in orb360 LoRA component `{}`",
                tensor.key, comp.name
            )));
        }
        let raw = checkpoint
            .read(&comp.name, &tensor.key)
            .map_err(|e| Error::Weights(format!("read orb360 {}.{}: {e}", comp.name, tensor.key)))?;
        let start = cursor;
        cursor = cursor
            .checked_add(raw.len())
            .ok_or_else(|| Error::Weights("orb360 LoRA safetensors payload overflow".into()))?;
        header.insert(
            tensor.key.clone(),
            json!({
                "dtype": tensor.dtype.name(),
                "shape": tensor.shape,
                "data_offsets": [start, cursor],
            }),
        );
        payload.extend_from_slice(&raw);
    }

    let header_bytes = serde_json::to_vec(&header)?;
    let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&payload);
    Ok(out)
}

fn decode_lora_tensor_f32(dtype_name: &str, raw: &[u8]) -> Result<Vec<f32>> {
    match dtype_name {
        "F64" | "f64" => {
            if !raw.len().is_multiple_of(8) {
                return Err(Error::Weights(format!(
                    "F64 tensor byte length {} is not a multiple of 8",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&b| f64::from_le_bytes(b) as f32)
                .collect())
        }
        "I32" | "i32" => {
            if !raw.len().is_multiple_of(4) {
                return Err(Error::Weights(format!(
                    "I32 tensor byte length {} is not a multiple of 4",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| i32::from_le_bytes(b) as f32)
                .collect())
        }
        "I64" | "i64" => {
            if !raw.len().is_multiple_of(8) {
                return Err(Error::Weights(format!(
                    "I64 tensor byte length {} is not a multiple of 8",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&b| i64::from_le_bytes(b) as f32)
                .collect())
        }
        other => convert_bytes_to_f32(other, raw).map_err(|e| Error::Weights(e.to_string())),
    }
}

fn component_has_lora_payload(comp: &tensorfs::format::Component) -> bool {
    (comp.name == "transformer" && comp.assets.contains_key(COMPOSED_ADAPTER_GRAPH_ASSET))
        || comp.tensors.iter().any(|t| parse_lora_key(&t.key).is_some())
}

fn resolve_lora_component(ck: &Checkpoint) -> Option<&tensorfs::format::Component> {
    if let Some(tf) = ck.header().component("transformer")
        && component_has_lora_payload(tf)
    {
        return Some(tf);
    }
    if let Some(model) = ck.header().component("model")
        && component_has_lora_payload(model)
    {
        return Some(model);
    }
    ck.header()
        .components()
        .iter()
        .find(|c| component_has_lora_payload(c))
}

/// Load a standalone PEFT / Diffusers / Kohya LoRA checkpoint (such as H3 plate edit adapters).
pub fn load_standalone_peft_lora(
    checkpoint: &Checkpoint,
    model_label: &str,
    adapter_name: &str,
    strength: f32,
) -> Result<LoraAdapter> {
    if !strength.is_finite() {
        return Err(Error::Weights(format!(
            "{model_label} LoRA {adapter_name:?}: non-finite strength {strength}"
        )));
    }
    let comp = resolve_lora_component(checkpoint).ok_or_else(|| {
        let comp_names: Vec<&str> = checkpoint
            .header()
            .components()
            .iter()
            .map(|c| c.name.as_str())
            .collect();
        Error::Weights(format!(
            "{model_label} LoRA {adapter_name:?} missing LoRA component (found components {comp_names:?})"
        ))
    })?;
    let comp_name = comp.name.as_str();

    let cfg_json: Value = serde_json::from_slice(&config_json(&comp.config))
        .unwrap_or_else(|_| Value::Object(Default::default()));
    let config_alpha = cfg_json
        .get("lora_alpha")
        .and_then(Value::as_f64)
        .map(|v| v as f32)
        .or_else(|| {
            for asset_name in [
                "adapter_config.json",
                "transformer/adapter_config.json",
                "model/adapter_config.json",
            ] {
                if let Ok(bytes) = checkpoint.asset(comp_name, asset_name)
                    && let Ok(val) = serde_json::from_slice::<Value>(&bytes)
                    && let Some(a) = val.get("lora_alpha").and_then(Value::as_f64)
                {
                    return Some(a as f32);
                }
            }
            None
        });

    struct Partial {
        down: Option<(Vec<usize>, Vec<f32>)>,
        up: Option<(Vec<usize>, Vec<f32>)>,
        alpha: Option<f32>,
        dora_mag: Option<Vec<f32>>,
        format: LoraFormat,
    }

    let mut partials: BTreeMap<String, Partial> = BTreeMap::new();
    for t in &comp.tensors {
        let Some(parsed) = parse_lora_key(&t.key) else {
            continue;
        };
        let raw = checkpoint
            .read(comp_name, &t.key)
            .map_err(|e| Error::Weights(format!("read {comp_name}/{}: {e}", t.key)))?;
        let vals = decode_lora_tensor_f32(t.dtype.name(), &raw)
            .map_err(|e| Error::Weights(format!("decode {}: {e}", t.key)))?;
        let shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
        let entry = partials.entry(parsed.target_module).or_insert(Partial {
            down: None,
            up: None,
            alpha: None,
            dora_mag: None,
            format: parsed.format,
        });
        match parsed.role {
            LoraTensorRole::Down => entry.down = Some((shape, vals)),
            LoraTensorRole::Up => entry.up = Some((shape, vals)),
            LoraTensorRole::Alpha if vals.len() == 1 => entry.alpha = Some(vals[0]),
            LoraTensorRole::DoraMagnitude => {
                entry.dora_mag = Some(vals);
                entry.format = LoraFormat::Dora;
            }
            _ => {}
        }
    }

    if partials.is_empty() {
        return Err(Error::Weights(format!(
            "{model_label} LoRA {adapter_name:?}: checkpoint '{comp_name}' component has no LoRA factors"
        )));
    }

    let mut layers = Vec::with_capacity(partials.len());
    let mut adapter_format = LoraFormat::DiffusersLora;
    for (target, p) in partials {
        let (down_shape, down) = p.down.ok_or_else(|| {
            Error::Weights(format!(
                "{model_label} LoRA {adapter_name:?} target {target:?} has no stored lora_A/lora_down factor"
            ))
        })?;
        let (up_shape, up) = p.up.ok_or_else(|| {
            Error::Weights(format!(
                "{model_label} LoRA {adapter_name:?} target {target:?} has no stored lora_B/lora_up factor"
            ))
        })?;
        if down_shape.len() != 2 || up_shape.len() != 2 || down_shape[0] != up_shape[1] {
            return Err(Error::Weights(format!(
                "{model_label} LoRA {adapter_name:?} target {target:?} has invalid factor shapes down={down_shape:?} up={up_shape:?}"
            )));
        }
        let (rank, in_features) = (down_shape[0], down_shape[1]);
        let out_features = up_shape[0];
        let module_alpha = cfg_json
            .get("modules")
            .and_then(Value::as_object)
            .and_then(|m| m.get(&target))
            .and_then(|m| m.get("alpha"))
            .and_then(Value::as_f64)
            .map(|v| v as f32);
        let alpha = p
            .alpha
            .or(module_alpha)
            .or(config_alpha)
            .unwrap_or(rank as f32);
        let layer_fmt = if p.dora_mag.is_some() {
            adapter_format = LoraFormat::Dora;
            LoraFormat::Dora
        } else {
            p.format
        };
        layers.push(LoraLayerDelta::new(
            target,
            in_features,
            out_features,
            rank,
            alpha,
            down,
            up,
            p.dora_mag,
            layer_fmt,
        )?);
    }

    Ok(LoraAdapter::from_layers(
        adapter_name.to_owned(),
        adapter_format,
        strength,
        layers,
    ))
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

#[derive(Debug, Clone)]
struct H3ReferenceMemoEntry {
    shape: [usize; 5],
    data: Vec<f32>,
    last_used: u64,
}

/// Bounded host-RAM LRU cache of normalized visual condition latents holding **0 bytes GPU VRAM**.
#[derive(Debug)]
pub struct H3ReferenceMemo {
    entries: HashMap<H3ReferenceMemoKey, H3ReferenceMemoEntry>,
    total_bytes: usize,
    max_entries: usize,
    max_bytes: usize,
    clock: u64,
    hits: u64,
    misses: u64,
}

impl H3ReferenceMemo {
    pub fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            entries: HashMap::new(),
            total_bytes: 0,
            max_entries,
            max_bytes,
            clock: 0,
            hits: 0,
            misses: 0,
        }
    }

    pub fn default_bounded() -> Self {
        Self::new(H3_REFERENCE_MEMO_MAX_ENTRIES, H3_REFERENCE_MEMO_MAX_BYTES)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    pub fn stats(&self) -> (u64, u64) {
        (self.hits, self.misses)
    }

    pub fn get(&mut self, key: &H3ReferenceMemoKey) -> Option<([usize; 5], Vec<f32>)> {
        if let Some(entry) = self.entries.get_mut(key) {
            self.clock = self.clock.saturating_add(1);
            entry.last_used = self.clock;
            self.hits = self.hits.saturating_add(1);
            Some((entry.shape, entry.data.clone()))
        } else {
            self.misses = self.misses.saturating_add(1);
            None
        }
    }

    pub fn get_if_present(&mut self, key: &H3ReferenceMemoKey) -> Option<([usize; 5], Vec<f32>)> {
        if let Some(entry) = self.entries.get_mut(key) {
            self.clock = self.clock.saturating_add(1);
            entry.last_used = self.clock;
            self.hits = self.hits.saturating_add(1);
            Some((entry.shape, entry.data.clone()))
        } else {
            None
        }
    }

    pub fn insert(&mut self, key: H3ReferenceMemoKey, shape: [usize; 5], data: Vec<f32>) {
        if self.max_entries == 0 || self.max_bytes == 0 {
            return;
        }
        if data.iter().any(|v| !v.is_finite()) {
            return;
        }
        let entry_bytes = data.len().saturating_mul(std::mem::size_of::<f32>());
        if entry_bytes > self.max_bytes {
            return;
        }
        if let Some(old) = self.entries.remove(&key) {
            self.total_bytes = self
                .total_bytes
                .saturating_sub(old.data.len().saturating_mul(std::mem::size_of::<f32>()));
        }
        while !self.entries.is_empty()
            && (self.entries.len() >= self.max_entries
                || self.total_bytes.saturating_add(entry_bytes) > self.max_bytes)
        {
            let Some(lru_key) = self
                .entries
                .iter()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            if let Some(evicted) = self.entries.remove(&lru_key) {
                self.total_bytes = self.total_bytes.saturating_sub(
                    evicted
                        .data
                        .len()
                        .saturating_mul(std::mem::size_of::<f32>()),
                );
            }
        }
        self.clock = self.clock.saturating_add(1);
        self.total_bytes = self.total_bytes.saturating_add(entry_bytes);
        self.entries.insert(
            key,
            H3ReferenceMemoEntry {
                shape,
                data,
                last_used: self.clock,
            },
        );
    }
}

/// SHA-256 digest of a raw byte slice.
#[inline]
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    tensorfs::sha256::digest(data)
}

/// SHA-256 digest of an FP32 slice in little-endian byte order.
pub fn sha256_f32_slice(values: &[f32]) -> [u8; 32] {
    let mut hasher = tensorfs::sha256::Sha256::new();
    for &v in values {
        hasher.update(&v.to_le_bytes());
    }
    hasher.finish()
}

/// Aspect-preserving cover-scale + center-crop of an RGB8 buffer to `(dst_w, dst_h)`.
pub fn fit_cover_center_crop_rgb8(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Vec<u8> {
    strassen_media::fit::cover(src, src_w, src_h, dst_w, dst_h).unwrap_or_else(|e| {
        panic!("fit_cover_center_crop_rgb8 requires positive dimensions: {src_w}x{src_h} -> {dst_w}x{dst_h}: {e}")
    })
}

/// Bilinear resize of an RGB8 buffer to `(dst_w, dst_h)`.
pub fn resize_rgb8(src: &[u8], src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Result<Vec<u8>> {
    strassen_media::resize::resize_bilinear_rgb8(
        src,
        src_w as usize,
        src_h as usize,
        dst_w as usize,
        dst_h as usize,
        strassen_media::resize::RoundingMode::HalfAwayFromZero,
    )
    .map_err(|e| Error::Media(e.to_string()))
}

/// Resolve the attention policy for MiniMax-H3-Image & P-H3-Image from the canonical
/// `AttentionTable` for `ModelWorkload::ImageDit` and `dit_lane`, validating any explicit
/// backend override against `arch` loudly (exact mirror of `cozy-runtime::resolve_image_attention_policy_for_lane`).
pub fn resolve_h3_image_attention_policy_for_lane(
    arch: SmArch,
    profile: InferenceProfile,
    explicit_backend: Option<AttentionBackend>,
    dit_lane: QuantLane,
) -> Result<AttentionPolicy> {
    let policy =
        AttentionPolicy::from_table_for_lane(ModelWorkload::ImageDit, profile, arch, dit_lane);
    match explicit_backend {
        Some(backend) => policy.with_validated_backend(backend, arch),
        None => Ok(policy),
    }
}

/// Estimate reference DiT patch token count for `DenoiseGeometry` VRAM planning (`32×32` pixel
/// patches = `16×` H3 VAE spatial compression × `2×2` DiT patchify).
pub fn estimate_reference_tokens(width: u32, height: u32, ref_count: u32) -> u32 {
    if ref_count == 0 {
        return 0;
    }
    let per_ref = (width / 32).max(1).saturating_mul((height / 32).max(1));
    per_ref.saturating_mul(ref_count)
}

/// Returns `true` when `err` indicates a GPU out-of-memory failure eligible for staged VRAM relief
/// + single retry.
pub fn is_vram_oom_error(err: &Error) -> bool {
    match err {
        Error::OutOfMemory(_) => true,
        Error::Kernel(msg) => {
            let lower = msg.to_ascii_lowercase();
            lower.contains("out of memory")
                || lower.contains("cuda_error_out_of_memory")
                || lower.contains("vram cap")
                || lower.contains("vram budget")
        }
        _ => false,
    }
}

/// Execute a VAE decode closure with a pre-decode free-VRAM guard (`< min_free_bytes` triggers soft
/// relief before allocating decode scratch) and a single aggressive-relief retry (`is_retry = true`)
/// on [`is_vram_oom_error`].
pub fn decode_with_vram_guard_and_retry<T>(
    model_label: &str,
    min_free_bytes: u64,
    query_free: impl Fn() -> Option<u64>,
    mut relieve: impl FnMut(bool),
    mut decode: impl FnMut(bool) -> Result<T>,
) -> Result<T> {
    if let Some(free) = query_free()
        && free < min_free_bytes
    {
        tracing::info!(
            model = model_label,
            free_mib = free >> 20,
            min_free_mib = min_free_bytes >> 20,
            "pre-VAE-decode VRAM guard: free VRAM below threshold, relieving idle headroom"
        );
        relieve(false);
    }
    match decode(false) {
        Ok(val) => Ok(val),
        Err(err) if is_vram_oom_error(&err) => {
            tracing::warn!(
                model = model_label,
                error = %err,
                "VAE decode hit OOM; aggressively relieving VRAM and retrying once"
            );
            relieve(true);
            decode(true)
        }
        Err(err) => Err(err),
    }
}

/// Encode an RGB8 buffer into PNG or WebP matching [`ImageFormat`].
pub fn encode_rgb8_image(rgb: &[u8], width: u32, height: u32, format: ImageFormat) -> Result<Vec<u8>> {
    match format {
        ImageFormat::Png => {
            strassen_media::encode_png_rgb(rgb, width, height).map_err(|e| Error::Media(e.to_string()))
        }
        ImageFormat::Webp | ImageFormat::Jpeg => strassen_media::encode_webp_rgb(rgb, width, height)
            .map_err(|e| Error::Media(e.to_string())),
    }
}

/// Encode an RGBA8 buffer into PNG or WebP matching [`ImageFormat`].
pub fn encode_rgba8_image(
    rgba: &[u8],
    width: u32,
    height: u32,
    format: ImageFormat,
) -> Result<Vec<u8>> {
    match format {
        ImageFormat::Png => strassen_media::encode_png_rgba(rgba, width, height)
            .map_err(|e| Error::Media(e.to_string())),
        ImageFormat::Webp | ImageFormat::Jpeg => {
            strassen_media::encode_webp_rgba(rgba, width, height)
                .map_err(|e| Error::Media(e.to_string()))
        }
    }
}

/// Parse an optional `output_format` string (`"png"`, `"webp"`, `"jpeg"`/`"jpg"`), defaulting to
/// WebP when omitted.
pub fn parse_output_image_format(raw: Option<&str>) -> std::result::Result<ImageFormat, String> {
    match raw.map(str::trim).unwrap_or("") {
        "" | "webp" | "WEBP" => Ok(ImageFormat::Webp),
        "png" | "PNG" => Ok(ImageFormat::Png),
        "jpg" | "jpeg" | "JPG" | "JPEG" => Ok(ImageFormat::Jpeg),
        other => Err(format!(
            "unsupported output_format {other:?}; expected `png`, `webp`, or `jpeg`"
        )),
    }
}

/// Convert `minimax_h3::MinimaxH3Error` cleanly into `strassen_model::ModelError`.
pub fn h3_err_to_model(err: crate::MinimaxH3Error) -> strassen_model::ModelError {
    match err {
        crate::MinimaxH3Error::Strassen(inner) => strassen_model::ModelError::Strassen(inner),
        crate::MinimaxH3Error::InvalidRequest(msg)
        | crate::MinimaxH3Error::Geometry(msg)
        | crate::MinimaxH3Error::Config(msg)
        | crate::MinimaxH3Error::Schedule(msg) => strassen_model::ModelError::InvalidInput(msg),
        other => strassen_model::ModelError::Execution(other.to_string()),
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

/// Prefetch only the TensorFS selections listed in `needs` (skipping excluded `adaln_proj` chunks)
/// without depending on legacy `WeightLoader`.
pub fn prefetch_checkpoint_needs(checkpoint: &Checkpoint, needs: &TensorNeedSet) -> Result<()> {
    let selections = needs.to_selections();
    if !selections.is_empty() {
        checkpoint
            .ensure_selection(&selections)
            .map_err(|e| Error::Weights(e.to_string()))?;
    }
    Ok(())
}

/// Detect the dominant quantization lane of a MiniMax-H3 DiT checkpoint component by inspecting
/// `transformer_blocks.0.attn.to_q.weight` directly from the TensorFS header.
pub fn dominant_quant_lane_of_component(comp: &tensorfs::format::Component) -> QuantLane {
    let probe = comp
        .tensors
        .iter()
        .find(|t| t.key == "transformer_blocks.0.attn.to_q.weight")
        .or_else(|| comp.tensors.iter().find(|t| t.key.ends_with(".to_q.weight")));
    let Some(t) = probe else {
        return QuantLane::Bf16;
    };
    match &t.body {
        tensorfs::format::Body::Encoded { encoding, .. } => match encoding.scheme.as_str() {
            "int8.convrot" | "int8" => QuantLane::Int8ConvRot,
            "w4a8.convrot" | "w4a8" => QuantLane::W4A8ConvRot,
            "fp8.rowwise" => QuantLane::Fp8Rowwise,
            "fp8.tensorwise" | "fp8" => QuantLane::Fp8Tensorwise,
            "nvfp4" => QuantLane::Nvfp4,
            "svdq.nvfp4" => QuantLane::SvdqNvfp4,
            _ => QuantLane::Bf16,
        },
        tensorfs::format::Body::Data(_) => match t.dtype {
            tensorfs::format::Dtype::I8 => QuantLane::Int8ConvRot,
            tensorfs::format::Dtype::F8_E4M3 => QuantLane::Fp8Rowwise,
            tensorfs::format::Dtype::F16 => QuantLane::Fp16,
            _ => QuantLane::Bf16,
        },
    }
}

/// Mount a MiniMax-H3 DiT checkpoint component verbatim into [`strassen::author::CheckpointWeightStore`]:
/// - Preserves all `Body::Encoded` quantized weights (`int8.convrot`, `fp8`, `nvfp4`) and dense
///   weights with ZERO bulk host-side conversion (`review-5400-author` S15).
/// - Aligns ONLY tiny 1D `F32` norm/bias vectors inside `transformer_blocks.*` / `token_refiner.*`
///   to `BF16` so BF16 block ops (`rms_norm`, `gemm_int8_mma` biases) satisfy `cuda_bind` dtype checks.
/// - Leaves boundary projections (`proj_in`, `proj_out`, `audio_proj_in`, `audio_proj_out`,
///   `pdd_proj_out.*`) in their verbatim stored dtype (`linear_auto_cast` handles F32 & BF16 natively).
pub fn mount_h3_dit_on_store(
    store: &strassen::author::CheckpointWeightStore,
    slot: &str,
    ck: Arc<Checkpoint>,
    comp_name: &str,
) -> Result<()> {
    store
        .mount_checkpoint(slot, Arc::clone(&ck), comp_name)
        .map_err(|e| Error::Weights(format!("mount H3 DiT {comp_name}: {e}")))?;

    let comp = ck
        .component(comp_name)
        .map_err(|e| Error::Weights(e.to_string()))?;
    // Batch-read all tiny 1D block/refiner tensors that need BF16 alignment PLUS block
    // `norm1`/`norm2` weights in ONE parallel `read_targets_host` call (eliminating hundreds of
    // serial TensorFS round-trips on cold load AND making per-request `load_h3_block_norm_weights`
    // an instant RAM read instead of ~2s of serial I/O!).
    let mut batch: Vec<(&tensorfs::format::Tensor, tensorfs::format::Location, Vec<u8>)> =
        Vec::new();
    for meta in &comp.tensors {
        let tensorfs::format::Body::Data(loc) = meta.body else {
            continue;
        };
        let is_block_norm = meta.shape.len() == 1
            && meta.key.starts_with("transformer_blocks.")
            && (meta.key.ends_with(".norm1.weight") || meta.key.ends_with(".norm2.weight"));
        let needs_bf16_align = meta.shape.len() == 1
            && meta.dtype != tensorfs::format::Dtype::BF16
            && (meta.key.starts_with("transformer_blocks.")
                || meta.key.starts_with("token_refiner."));
        if is_block_norm || needs_bf16_align {
            let byte_len = usize::try_from(loc.length)
                .map_err(|_| Error::Weights(format!("tensor {} byte len overflow", meta.key)))?;
            batch.push((meta, loc, vec![0u8; byte_len]));
        }
    }
    if !batch.is_empty() {
        let mut targets: Vec<(&tensorfs::format::Location, &mut [u8])> = batch
            .iter_mut()
            .map(|(_, loc, buf)| (&*loc, buf.as_mut_slice()))
            .collect();
        ck.read_targets_host(&mut targets)
            .map_err(|e| Error::Weights(format!("batch read {comp_name} 1D tensors: {e}")))?;
        for (meta, _, raw) in &batch {
            let vals = decode_tfs_f32(&meta.dtype, raw)?;
            let shape: Vec<usize> = meta.shape.iter().map(|&d| d as usize).collect();
            store
                .insert_bf16(slot, &meta.key, shape, &vals)
                .map_err(|e| Error::Weights(e.to_string()))?;
        }
    }
    Ok(())
}

/// Mount a MiniMax-H3 VAE (`vae` / `video_vae` / `vae_encoder` / `vae_decoder`) component verbatim
/// into [`strassen::author::CheckpointWeightStore`] without bulk host-side conversion, returning
/// the native activation [`strassen::DType`] matching its stored weights and aligning only tiny
/// (`<= 262_144` elements, e.g. 1D norm/bias or `1x1` `post_quant_conv`) mismatched tensors via a
/// single batched parallel `read_targets_host` call.
pub fn mount_h3_vae_on_store(
    store: &strassen::author::CheckpointWeightStore,
    slot: &str,
    ck: Arc<Checkpoint>,
    comp_name: &str,
) -> Result<strassen::DType> {
    store
        .mount_checkpoint(slot, Arc::clone(&ck), comp_name)
        .map_err(|e| Error::Weights(format!("mount H3 VAE {comp_name}: {e}")))?;

    let comp = ck
        .component(comp_name)
        .map_err(|e| Error::Weights(e.to_string()))?;
    let is_encoder_slot = slot.contains("encoder");
    let is_decoder_slot = slot.contains("decoder");
    let has_encoded = !is_encoder_slot
        && comp
            .tensors
            .iter()
            .any(|t| matches!(t.body, tensorfs::format::Body::Encoded { .. }));
    let native = if has_encoded {
        strassen::DType::Bf16
    } else {
        let probe = if is_encoder_slot {
            comp.tensors
                .iter()
                .find(|t| t.key == "encoder.down_blocks.0.resnets.0.conv1.weight")
                .or_else(|| comp.tensors.iter().find(|t| t.key == "encoder.conv_in.weight"))
                .or_else(|| {
                    comp.tensors
                        .iter()
                        .find(|t| t.key.starts_with("encoder.") && t.key.ends_with(".weight"))
                })
        } else {
            comp.tensors
                .iter()
                .find(|t| {
                    matches!(
                        t.key.as_str(),
                        "decoder.transformer_blocks.0.attn.to_q.weight"
                            | "decoder.proj_in.weight"
                            | "post_quant_conv.weight"
                    )
                })
                .or_else(|| {
                    comp.tensors
                        .iter()
                        .find(|t| t.key.ends_with(".weight") && t.shape.len() >= 2)
                })
        };
        match probe.map(|t| &t.dtype) {
            Some(tensorfs::format::Dtype::F32) => strassen::DType::F32,
            Some(tensorfs::format::Dtype::F16) => strassen::DType::Fp16,
            _ => strassen::DType::Bf16,
        }
    };

    let want_tfs = match native {
        strassen::DType::F32 => tensorfs::format::Dtype::F32,
        strassen::DType::Fp16 => tensorfs::format::Dtype::F16,
        _ => tensorfs::format::Dtype::BF16,
    };
    let mut batch: Vec<(
        &tensorfs::format::Tensor,
        tensorfs::format::Dtype,
        tensorfs::format::Location,
        Vec<u8>,
    )> = Vec::new();
    for meta in &comp.tensors {
        let tensorfs::format::Body::Data(loc) = meta.body else {
            continue;
        };
        if is_decoder_slot && meta.key.starts_with("encoder.") {
            continue;
        }
        if is_encoder_slot && meta.key.starts_with("decoder.") {
            continue;
        }
        let numel: u64 = meta.shape.iter().copied().product();
        // If this is a `.bias` paired with a large plain `.weight` whose stored dtype differs from
        // `want_tfs` (e.g., `decoder.proj_out.weight` in native F16 while ViT blocks are INT8/BF16),
        // `linear_auto_cast` dispatches in the weight's native dtype — so the bias MUST match the
        // weight's dtype rather than `want_tfs`.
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
            continue;
        };

        if meta.dtype == desired_tfs {
            continue;
        }
        let byte_len = usize::try_from(loc.length)
            .map_err(|_| Error::Weights(format!("tensor {} byte len overflow", meta.key)))?;
        batch.push((meta, desired_tfs, loc, vec![0u8; byte_len]));
    }
    if !batch.is_empty() {
        let mut targets: Vec<(&tensorfs::format::Location, &mut [u8])> = batch
            .iter_mut()
            .map(|(_, _, loc, buf)| (&*loc, buf.as_mut_slice()))
            .collect();
        ck.read_targets_host(&mut targets)
            .map_err(|e| Error::Weights(format!("batch read {comp_name} VAE tiny tensors: {e}")))?;
        for (meta, desired_tfs, _, raw) in &batch {
            let vals = decode_tfs_f32(&meta.dtype, raw)?;
            let shape: Vec<usize> = meta.shape.iter().map(|&d| d as usize).collect();
            match desired_tfs {
                tensorfs::format::Dtype::F32 => store.insert_f32(slot, &meta.key, shape, &vals),
                tensorfs::format::Dtype::F16 => store.insert_f16(slot, &meta.key, shape, &vals),
                _ => store.insert_bf16(slot, &meta.key, shape, &vals),
            }
            .map_err(|e| Error::Weights(e.to_string()))?;
        }
    }
    Ok(native)
}

fn decode_tfs_f32(dtype: &tensorfs::format::Dtype, raw: &[u8]) -> Result<Vec<f32>> {
    match dtype {
        tensorfs::format::Dtype::F32 => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect()),
        tensorfs::format::Dtype::BF16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| strassen::diffusion::bf16_bits_to_f32(u16::from_le_bytes(b)))
            .collect()),
        tensorfs::format::Dtype::F16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| strassen::adapter::f16_bits_to_f32(u16::from_le_bytes(b)))
            .collect()),
        other => Err(Error::Weights(format!(
            "unsupported boundary projection dtype {other:?}"
        ))),
    }
}


//! Model-import source selection layered on top of [`tensorfs::hf_remote`].

use std::collections::BTreeMap;

use serde::Deserialize;

use crate::err::{Code, Refusal, Result};
pub use tensorfs::hf_remote::{
    download_verified, list, parse, read_range, Access, At, Listing, Member, Provider, Scope, Spec,
};

/// Weights in a format the import does not read: other serializations of the weights it
/// converts from safetensors. They are the only files of a source a model does not keep.
const OTHER_WEIGHTS: [&str; 15] = [
    ".bin",
    ".pt",
    ".pth",
    ".ckpt",
    ".onnx",
    ".onnx_data",
    ".onnx.data",
    ".msgpack",
    ".h5",
    ".gguf",
    ".ot",
    ".tflite",
    ".xml",
    ".pb",
    ".cozytensors",
];

/// A safetensors weights file, or its index.
pub(crate) fn weights(path: &str) -> bool {
    path.contains(".safetensors")
}

/// Other serializations of the weights, and their indexes (`pytorch_model.bin.index.json`).
fn other_weights(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    // Tokenizer binary assets are model data rather than another weight serialization.
    if lower
        .rsplit('/')
        .next()
        .is_some_and(|n| n.starts_with("tokenizer") && n.ends_with(".bin"))
    {
        return false;
    }
    (OTHER_WEIGHTS.iter()).any(|e| lower.ends_with(e) || lower.contains(&format!("{e}.index")))
}

/// Whether `path` is a Diffusers pipeline index (`model_index.json` / `modular_model_index.json`).
fn is_pipeline_index(path: &str) -> bool {
    let name = path.rsplit('/').next().unwrap_or(path);
    let lower = name.to_ascii_lowercase();
    [super::PIPELINE_FILE, super::MODULAR_INDEX].contains(&lower.as_str())
}

/// A non-index configuration or runtime data file beside weights: configs, tokenizers,
/// templates, licenses — never weights, other serializations of weights, or pipeline indexes
/// (pipeline indexes are pulled explicitly in `Files::Configs`, never into `listing.exact`
/// single-file imports such as a root-level LoRA beside `model_index.json`).
fn config(path: &str) -> bool {
    if weights(path) || other_weights(path) || is_pipeline_index(path) {
        return false;
    }
    let name = path.rsplit('/').next().unwrap_or(path);
    let lower = name.to_ascii_lowercase();
    super::run_data(path) || lower.starts_with("license")
}

/// What `select` keeps besides the weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Files {
    /// Every other file of the source, byte-exact: configs, tokenizers, README, LICENSE, code,
    /// assets. Only other serializations of the weights are dropped.
    All,
    /// The configurations beside the selected weights (a converter's reference).
    Configs,
}

/// `Some(variant)` of a Diffusers/Transformers weights file or index:
/// `diffusion_pytorch_model.fp16-00001-of-00002.safetensors` and
/// `model.safetensors.index.fp16.json` are `Some(Some("fp16"))`; other files are `None`. Qwen3.5's
/// `model.safetensors-00001-of-00002.safetensors` is a shard of the plain `model.safetensors`.
fn variant(path: &str) -> Option<Option<&str>> {
    let name = path.rsplit('/').next().unwrap_or(path);
    let (stem, variant) = match name.split_once(".safetensors.index") {
        Some((stem, rest)) => (stem, rest.strip_suffix(".json")?.strip_prefix('.')),
        None => {
            let stem = name.strip_suffix(".safetensors")?;
            let stem = match stem
                .rsplit_once("-of-")
                .and_then(|(head, _)| head.rsplit_once('-'))
            {
                Some((head, part)) if part.bytes().all(|b| b.is_ascii_digit()) => {
                    head.strip_suffix(".safetensors").unwrap_or(head)
                }
                _ => stem,
            };
            match stem.split_once('.') {
                Some((stem, variant)) => (stem, Some(variant)),
                None => (stem, None),
            }
        }
    };
    ["model", "diffusion_pytorch_model", "pytorch_model"]
        .contains(&stem)
        .then_some(variant)
}

/// A GGUF file's precision by its name (`…-Q8_0.gguf`, `…-F16.gguf`), as the lane rule ranks it:
/// 16-bit, then the most bits of a quantization; F32 only when nothing else is there.
fn gguf_bits(path: &str) -> u32 {
    let name = path.rsplit('/').next().unwrap_or(path).to_ascii_uppercase();
    let stem = name.strip_suffix(".GGUF").unwrap_or(&name);
    let last = stem
        .rsplit(['-', '.'])
        .find(|part| part.starts_with('Q') || part.ends_with("F16") || part == &"F32");
    match last {
        Some("F16" | "BF16") => 16,
        Some(part) => part
            .strip_prefix('Q')
            .and_then(|q| q.chars().next()?.to_digit(10))
            .unwrap_or(1),
        None => 1,
    }
}

/// Keeps one weights variant per folder: `variant` if the folder has it, else the plain one,
/// else the folder's only variant.
fn one_variant(members: Vec<Member>, want: Option<&str>) -> Vec<Member> {
    let mut by_folder: BTreeMap<String, Vec<Option<String>>> = BTreeMap::new();
    for m in &members {
        if let Some(v) = variant(&m.path) {
            by_folder
                .entry(folder(&m.path).into())
                .or_default()
                .push(v.map(str::to_string));
        }
    }
    let pick: BTreeMap<String, Option<String>> = by_folder
        .into_iter()
        .map(|(f, mut vs)| {
            vs.sort();
            vs.dedup();
            let chosen = match want {
                Some(w) if vs.iter().any(|v| v.as_deref() == Some(w)) => Some(w.to_string()),
                _ if vs.contains(&None) => None,
                _ if vs.len() == 1 => vs[0].clone(),
                _ => None,
            };
            (f, chosen)
        })
        .collect();
    members
        .into_iter()
        .filter(|m| match variant(&m.path) {
            Some(v) => pick.get(folder(&m.path)).is_some_and(|p| p.as_deref() == v),
            None => true,
        })
        .collect()
}

fn folder(path: &str) -> &str {
    path.rsplit_once('/').map_or("", |(f, _)| f)
}

#[derive(Deserialize)]
struct ModularSpec {
    subfolder: Option<String>,
}

/// The component folders a Diffusers index names.
pub(crate) fn index_folders(doc: &[u8]) -> Result<Vec<String>> {
    let doc: BTreeMap<String, serde_json::Value> =
        serde_json::from_slice(doc).map_err(|e| Refusal {
            code: Code::MALFORMED_JSON,
            detail: format!("pipeline index: {e}"),
        })?;
    let mut folders = Vec::new();
    for (name, entry) in doc {
        let Some(row) = entry
            .as_array()
            .filter(|r| r.len() >= 2 && !name.starts_with('_'))
        else {
            continue;
        };
        let sub = row
            .get(2)
            .and_then(|s| serde_json::from_value::<ModularSpec>(s.clone()).ok())
            .and_then(|s| s.subfolder);
        folders.push(sub.unwrap_or(name));
    }
    Ok(folders)
}

/// What a header records of a source the import took `taken` of: a remote one's `pinned` address; of a local one the file's name, or the
/// paths its weights (all its files, when it has none) have inside the folder. Never where it is: a header gets published, and one
/// file is one checkpoint wherever it was imported from.
pub(crate) fn recorded(spec: &Spec, (pinned, exact): (&str, bool), taken: &[Member]) -> Vec<String> {
    let Spec::Local(_) = spec else { return vec![pinned.to_owned()] };
    if let (true, Some(name)) = (exact, std::path::Path::new(pinned).file_name()) {
        return vec![name.to_string_lossy().into_owned()];
    }
    let paths = |only: fn(&str) -> bool| taken.iter().map(|m| m.path.clone()).filter(|p| only(p)).collect::<Vec<_>>();
    match paths(|p| p.ends_with(".safetensors") || super::is_gguf(p)) {
        weights if weights.is_empty() => paths(|_| true),
        weights => weights,
    }
}

/// What the import takes: the named file, else the weights of the layout under the root (a
/// Diffusers pipeline's indexed components, a Transformers model's root files, or every weights
/// file), one variant per folder, and the other files `files` asks for.
pub(crate) fn select(
    listing: Listing,
    variant: Option<&str>,
    files: Files,
    read: &dyn Fn(&Member) -> Result<Vec<u8>>,
) -> Result<Vec<Member>> {
    if listing.exact {
        if listing.root.is_empty() {
            return Ok(listing.members);
        }
        let selected = listing.root.as_str();
        let parent = folder(selected);
        let mut required = std::collections::BTreeSet::from([selected.to_owned()]);
        for index in listing.members.iter().filter(|m| {
            folder(&m.path) == parent
                && m.path.contains(".safetensors.index")
                && m.path.ends_with(".json")
        }) {
            let doc: serde_json::Value = serde_json::from_slice(&read(index)?).map_err(|e| {
                Refusal {
                    code: Code::MALFORMED_JSON,
                    detail: format!("{}: {e}", index.path),
                }
            })?;
            let shards: Vec<_> = doc
                .get("weight_map")
                .and_then(serde_json::Value::as_object)
                .into_iter()
                .flat_map(|m| m.values())
                .filter_map(serde_json::Value::as_str)
                .map(|p| {
                    if parent.is_empty() {
                        p.to_owned()
                    } else {
                        format!("{parent}/{p}")
                    }
                })
                .collect();
            if index.path == selected || shards.iter().any(|p| p == selected) {
                required.insert(index.path.clone());
                required.extend(shards);
            }
        }
        return Ok(listing
            .members
            .into_iter()
            .filter(|m| {
                required.contains(&m.path)
                    || ((parent.is_empty() || m.path.starts_with(&format!("{parent}/")))
                        && config(&m.path))
            })
            .collect());
    }
    let root = listing.root.as_str();
    let under = |p: &str| {
        if root.is_empty() {
            p.to_string()
        } else {
            format!("{root}/{p}")
        }
    };
    let find = |p: &str| listing.members.iter().find(|m| m.path == under(p));
    let index = find("model_index.json")
        .or_else(|| find("modular_model_index.json"))
        .cloned();
    let keep: Box<dyn Fn(&str) -> bool> = match index {
        Some(index) => {
            let folders: Vec<String> = index_folders(&read(&index)?)?
                .into_iter()
                .map(|f| under(&f))
                .collect();
            Box::new(move |p: &str| {
                p == index.path
                    || folders
                        .iter()
                        .any(|f| folder(p) == f || p.starts_with(&format!("{f}/")))
            })
        }
        None if find("config.json").is_some()
            && listing
                .members
                .iter()
                .any(|m| folder(&m.path) == root && m.path.ends_with(".safetensors")) =>
        {
            let root = root.to_string();
            Box::new(move |p: &str| folder(p) == root)
        }
        None => Box::new(|_: &str| true),
    };
    let gguf = |m: &Member| m.path.to_ascii_lowercase().ends_with(".gguf") && keep(&m.path);
    let ggufs: Vec<Member> = listing
        .members
        .iter()
        .filter(|m| gguf(m))
        .cloned()
        .collect();
    let mut members: Vec<Member> = listing
        .members
        .into_iter()
        .filter(|m| match files {
            _ if weights(&m.path) => keep(&m.path),
            Files::All => !other_weights(&m.path),
            Files::Configs => (config(&m.path) || is_pipeline_index(&m.path)) && keep(&m.path),
        })
        .collect();
    if files == Files::All && !members.iter().any(|m| m.path.ends_with(".safetensors")) {
        members.extend(ggufs.into_iter().max_by_key(|m| (gguf_bits(&m.path), m.length)));
    }
    Ok(one_variant(members, variant))
}

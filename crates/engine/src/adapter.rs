//! Caller LoRA adapters as one view over a base checkpoint (the Python worker's
//! `lora_composition.prepare`), on linear and 2-D convolution layers: base `<path>.weight/.bias`
//! become `<path>.base_layer.*`, factors graft in as `<path>.lora_{A,B}.adapter_<i>.weight` (a DoRA's
//! magnitude as `<path>.lora_magnitude_vector.adapter_<i>.weight`), and each adapted component's asset
//! `model_adapters.json` holds the ordered graph the executor binds with PEFT. Nothing is computed, and
//! large parts keep their objects. Factors must already be canonical PEFT keys (`<path>.lora_A.weight`,
//! `<path>.lora_B.weight`, optional scalar `<path>.alpha` and DoRA `<path>.lora_magnitude_vector` `[out]`):
//! foreign layouts are normalized when a model is imported, never here. A view is
//! composed by reference and never written: a header in memory whose tensors point at the base's
//! and the factors' own chunks (`storage::view`), and its graph, the only bytes it adds.
use std::{
    collections::{BTreeMap, BTreeSet},
    io,
};

use serde::{Deserialize, Serialize};
use tensorfs::format::{Body, Component, Dtype, Header, ObjectRef, Tensor};
use tensorfs::store::{Checkpoint, Store};

use crate::storage;

pub(crate) const FORMAT: &str = "cozy.model.lora/1";
/// A graph with a DoRA layer: a Runtime that reads only [`FORMAT`] refuses it, never applies it as a LoRA.
pub(crate) const DORA_FORMAT: &str = "cozy.model.lora/2";
/// A graph with a LoKr layer (`Kron`), DoRAs or not: a Runtime before it refuses it.
pub(crate) const KRON_FORMAT: &str = "cozy.model.lora/3";
/// A LoKr's factor roles (LyCORIS' Kronecker adapter, `ΔW = kron(W1, W2)`, each factor whole or an `_a @ _b` pair),
/// grafted as `<path>.lokr_<role>.<adapter>.weight`.
const KRON: [&str; 6] = ["w1", "w2", "w1_a", "w1_b", "w2_a", "w2_b"];
/// The graph's asset in each adapted component of the view.
pub(crate) const GRAPH_FILE: &str = "model_adapters.json";

/// One caller adapter, in order. With neither component named, each of the adapter's factor
/// components adapts the base component named like it, else the one its layers fit, of those the
/// call `runs` (empty: all); a named `source_component` alone adapts the one it fits; a named
/// `component` takes the factor component named like it, else `adapter`, else the only one.
#[derive(Clone, Debug)]
pub(crate) struct Selection {
    pub checkpoint: ObjectRef,
    pub component: String,
    pub source_component: String,
    pub strength: f64,
    pub runs: Vec<String>,
}

/// What composes a view again, by id: a plan keeps it, since a view lives only in memory (a
/// restart, or the registry's cap, loses it).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Recipe {
    pub base: String,
    pub selections: Vec<Chosen>,
}

/// One [`Selection`] by its checkpoint's id.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Chosen {
    pub checkpoint: String,
    pub component: String,
    pub source_component: String,
    pub strength: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub runs: Vec<String>,
}

/// The view `id`, composed again from `recipe` when this process no longer keeps it.
pub(crate) fn ensure(store: &Store, id: &str, recipe: &Recipe) -> io::Result<()> {
    if storage::view(id).is_some() {
        return Ok(());
    }
    let selections = (recipe.selections.iter())
        .map(|c| Ok(Selection {
            checkpoint: storage::held(store, &c.checkpoint)?,
            component: c.component.clone(),
            source_component: c.source_component.clone(),
            strength: c.strength,
            runs: c.runs.clone(),
        }))
        .collect::<io::Result<Vec<_>>>()?;
    let composed = compose(store, &storage::held(store, &recipe.base)?, &selections)?;
    match composed.checkpoint.id().sha256 == id.trim_start_matches("sha256:") {
        true => Ok(()),
        false => Err(io::Error::other(format!("{id} composes again as {}", composed.checkpoint.id().id()))),
    }
}

/// The composed view, `view-<composition>`, open in memory (`storage::view`): it holds the base's
/// and the factors' objects while the caller holds it.
#[derive(Clone, Debug)]
pub(crate) struct Composed {
    pub name: String,
    pub checkpoint: Checkpoint,
    /// The base components each selection adapts, in order.
    pub adapted: Vec<Vec<String>>,
    /// What each selection's run is told: a LoRA trained on another component than it adapts.
    pub warnings: Vec<Vec<String>>,
    /// How many of each selection's layers adapt the base.
    pub layers: Vec<usize>,
}

fn refuse(code: &str, detail: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, format!("adapter_{code}: {}", detail.into()))
}

#[derive(Serialize)]
struct Layer {
    component: String,
    target: String,
    adapter: String,
    rank: u64,
    alpha: f64,
    strength: f64,
    dtype: String,
    /// The layer is a DoRA: its magnitude is grafted beside its factors.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    dora: bool,
    /// The layer is a LoKr: its factors, in place of `lora_A`/`lora_B`.
    #[serde(skip_serializing_if = "Option::is_none")]
    kron: Option<Kron>,
}

/// A LoKr layer's update, `kron(W1, W2)` times α / r: each factor grafted by its role with its shape `[rows, cols]`
/// (`factors`), and the runs `[start, stop)` of its rows the target takes, in order (`rows`; none: all of them, a
/// fused module's third or a SwiGLU's swapped halves otherwise). r is a decomposed factor's rank, else α = r = 1.
#[derive(Serialize)]
struct Kron {
    factors: BTreeMap<&'static str, Vec<u64>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    rows: Vec<[u64; 2]>,
}

#[derive(Serialize)]
struct AdapterRef {
    #[serde(rename = "ref")]
    reference: String,
    scale: f64,
    kind: &'static str,
    component: String,
    source_component: String,
    family: &'static str,
    /// True when this adapter also supplies a PDD overlay (`proj_out.heads` / `pdd_config.json`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pdd: bool,
}

#[derive(Serialize)]
struct Graph {
    format: &'static str,
    layers: Vec<Layer>,
    adapters: Vec<AdapterRef>,
}

/// Whether the view can carry `tensor` as a factor: plain, of a float width [`validate`] reads.
fn plain(tensor: &Tensor) -> bool {
    matches!(tensor.dtype, Dtype::F16 | Dtype::BF16 | Dtype::F32) && matches!(tensor.body, Body::Data(_))
}

/// A plain factor's values all finite (zero-strength inputs too); a single value is returned.
fn validate(checkpoint: &Checkpoint, component: &str, key: &str, tensor: &Tensor) -> io::Result<Option<f64>> {
    let width = if tensor.dtype == Dtype::F32 { 4 } else { 2 };
    let bytes = checkpoint.read(component, key).map_err(storage::io_error)?;
    let values: Vec<f64> = bytes
        .chunks_exact(width)
        .map(|b| match tensor.dtype {
            Dtype::F32 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64,
            Dtype::BF16 => f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16) as f64,
            _ => half(u16::from_le_bytes([b[0], b[1]])),
        })
        .collect();
    if values.iter().any(|v| !v.is_finite()) {
        return Err(refuse("nonfinite", format!("{component}.{key}: factor contains NaN or infinity")));
    }
    Ok(if values.len() == 1 { values.first().copied() } else { None })
}

fn half(bits: u16) -> f64 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = ((bits >> 10) & 0x1f) as i32;
    let fraction = (bits & 0x3ff) as f64;
    match exponent {
        0 => sign * fraction * 2f64.powi(-24),
        31 if fraction == 0.0 => sign * f64::INFINITY,
        31 => f64::NAN,
        _ => sign * (1.0 + fraction / 1024.0) * 2f64.powi(exponent - 15),
    }
}

/// Factor pairs by target path: role (`a`, `b`, `alpha`) → (key, tensor).
type Pairs<'h> = BTreeMap<String, BTreeMap<&'static str, (String, &'h Tensor)>>;

/// Its factor pairs, and the tensors that are no layer's factor.
fn pairs(factors: &BTreeMap<String, Tensor>) -> (Pairs<'_>, Vec<String>) {
    let (mut pairs, mut stray): (Pairs, _) = (BTreeMap::new(), vec![]);
    for (key, tensor) in factors {
        let found = [(".lora_A.weight", "a"), (".lora_B.weight", "b"), (".alpha", "alpha"), (".lora_magnitude_vector", "magnitude")]
            .into_iter()
            .chain([
                (".lokr_w1", "w1"), (".lokr_w2", "w2"), (".lokr_w1_a", "w1_a"), (".lokr_w1_b", "w1_b"),
                (".lokr_w2_a", "w2_a"), (".lokr_w2_b", "w2_b"), (".lokr_rows", "rows"),
            ])
            .find_map(|(suffix, role)| key.strip_suffix(suffix).map(|path| (path, role)))
            .filter(|(path, _)| !path.is_empty());
        match found {
            Some((path, role)) => drop(pairs.entry(path.into()).or_default().insert(role, (key.clone(), tensor))),
            None => stray.push(key.clone()),
        }
    }
    (pairs, stray)
}

/// Why a layer's factors cannot adapt the base; none when they can.
fn unfit(pair: &BTreeMap<&'static str, (String, &Tensor)>, base: &BTreeMap<String, Tensor>, path: &str) -> Option<&'static str> {
    if pair.contains_key("rows") || KRON.iter().any(|r| pair.contains_key(*r)) {
        return kron_unfit(pair, base, path);
    }
    let (Some((_, a)), Some((_, b))) = (pair.get("a"), pair.get("b")) else {
        return Some("incomplete A/B pair");
    };
    let Some(weight) = base.get(&format!("{path}.weight")) else {
        return Some("the base has no such layer");
    };
    if !matches!(weight.shape.len(), 2 | 4) {
        return Some("not a linear or 2-D convolution layer");
    }
    if !(plain(a) && plain(b)) {
        return Some("not plain f16, bf16 or f32 factors");
    }
    let fit = matches!(weight.dtype, Dtype::F16 | Dtype::BF16 | Dtype::F32) && a.dtype == b.dtype && fits(a, b, weight);
    if !fit {
        return Some("its factors do not fit the base projection");
    }
    match pair.get("magnitude") {
        Some((_, m)) if !(plain(m) && weight.shape.len() == 2 && m.shape == weight.shape[..1]) => {
            Some("its DoRA magnitude is not a linear's plain [out]")
        }
        _ => None,
    }
}

/// A LoKr's `W1` `[a, b]` and `W2` `[c, d]` as `[a, b, c, d]`, each whole or an `_a @ _b` pair, and its rank: the
/// decomposed `W2`'s inner size, else the decomposed `W1`'s (ComfyUI's and LyCORIS' `dim`), else none.
fn kron_dims(pair: &BTreeMap<&'static str, (String, &Tensor)>) -> Option<([u64; 4], Option<u64>)> {
    let dims = |w: &str, wa: &str, wb: &str| match (pair.get(w), pair.get(wa), pair.get(wb)) {
        (Some((_, t)), None, None) if t.shape.len() == 2 => Some(((t.shape[0], t.shape[1]), None)),
        (None, Some((_, a)), Some((_, b))) if a.shape.len() == 2 && b.shape.len() == 2 && a.shape[1] == b.shape[0] => {
            Some(((a.shape[0], b.shape[1]), Some(a.shape[1])))
        }
        _ => None,
    };
    let ((a, b), r1) = dims("w1", "w1_a", "w1_b")?;
    let ((c, d), r2) = dims("w2", "w2_a", "w2_b")?;
    Some(([a, b, c, d], r2.or(r1)))
}

/// Why a LoKr's factors cannot adapt the base; none when they can: `kron(W1, W2)` (its `rows`, when it has them) is
/// the linear's `[out, in]`.
fn kron_unfit(pair: &BTreeMap<&'static str, (String, &Tensor)>, base: &BTreeMap<String, Tensor>, path: &str) -> Option<&'static str> {
    if ["a", "b", "magnitude"].iter().any(|r| pair.contains_key(*r)) {
        return Some("LoRA and LoKr factors for one layer");
    }
    let Some(([a, b, c, d], _)) = kron_dims(pair) else {
        return Some("not a LoKr's W1 and W2, each whole or an _a/_b pair");
    };
    let Some(weight) = base.get(&format!("{path}.weight")) else {
        return Some("the base has no such layer");
    };
    let factors: Vec<&Tensor> = KRON.iter().filter_map(|r| pair.get(*r).map(|(_, t)| *t)).collect();
    if weight.shape.len() != 2 {
        return Some("a LoKr adapts a linear, and this is not one");
    }
    if !factors.iter().all(|t| plain(t) && t.dtype == factors[0].dtype) || !matches!(weight.dtype, Dtype::F16 | Dtype::BF16 | Dtype::F32) {
        return Some("not plain f16, bf16 or f32 factors");
    }
    let out = match pair.get("rows") {
        Some((_, rows)) if rows.dtype == Dtype::I32 && rows.shape.len() == 1 && matches!(rows.body, Body::Data(_)) => rows.shape[0],
        Some(_) => return Some("its rows are not one I32 vector"),
        None => a * c,
    };
    if b * d != weight.shape[1] || out != weight.shape[0] || out > a * c {
        return Some("its Kronecker product does not fit the base projection");
    }
    None
}

/// The rows of `kron(W1, W2)` a LoKr's `rows` tensor takes, as runs `[start, stop)`; each below `total`.
fn kron_rows(checkpoint: &Checkpoint, component: &str, key: &str, total: u64) -> io::Result<Vec<[u64; 2]>> {
    let bytes = checkpoint.read(component, key).map_err(storage::io_error)?;
    let mut runs: Vec<[u64; 2]> = vec![];
    for word in bytes.chunks_exact(4) {
        let row = u64::try_from(i32::from_le_bytes([word[0], word[1], word[2], word[3]]))
            .ok()
            .filter(|row| *row < total)
            .ok_or_else(|| refuse("lokr_rows", format!("{component}.{key}: a row outside its {total}")))?;
        match runs.last_mut() {
            Some(run) if run[1] == row => run[1] += 1,
            _ => runs.push([row, row + 1]),
        }
    }
    Ok(runs)
}

/// Whether factors `a` and `b` adapt base `weight`: a linear's `[out, in]` as A `[r, in]` and B
/// `[out, r]`, or a convolution's `[out, in, kh, kw]` as A `[r, in, kh, kw]` and B `[out, r, 1, 1]`.
fn fits(a: &Tensor, b: &Tensor, weight: &Tensor) -> bool {
    let (w, rank) = (&weight.shape, a.shape.first().copied().unwrap_or(0));
    matches!(w.len(), 2 | 4)
        && a.shape.len() == w.len()
        && b.shape.len() == w.len()
        && rank > 0
        && a.shape[1..] == w[1..]
        && b.shape[..2] == [w[0], rank]
        && b.shape[2..].iter().all(|k| *k == 1)
}

/// A component's tensors by key.
fn keyed(component: &Component) -> BTreeMap<String, Tensor> {
    component.tensors.iter().map(|t| (t.key.clone(), t.clone())).collect()
}

/// The base components `factors` fit best among those the call `runs`: the one most of its layers
/// fit; of a tie, the one the LoRA was `trained_on` (a family component, through the base's `family`
/// record) when it is one, else each of them. None when no layer fits any.
fn infer_component(base: &Header, runs: &[String], factors: &BTreeMap<String, Tensor>, trained_on: Option<&str>) -> Vec<String> {
    let (pairs, _) = pairs(factors);
    let layers = |tensors: &BTreeMap<String, Tensor>| pairs.iter().filter(|(path, pair)| unfit(pair, tensors, path).is_none()).count();
    let run = |c: &&Component| runs.is_empty() || runs.contains(&c.name);
    let fit: Vec<(&String, usize)> = base.components().iter().filter(run).map(|c| (&c.name, layers(&keyed(c)))).filter(|(_, n)| *n > 0).collect();
    let most = fit.iter().map(|(_, n)| *n).max().unwrap_or_default();
    let matches: Vec<&String> = fit.iter().filter(|(_, n)| *n == most).map(|(name, _)| *name).collect();
    let family = tensorfs::family::Record::of(base);
    let trained = |c: &&&String| trained_on.is_some_and(|t| family.as_ref().map_or(c.as_str(), |f| f.component(c)) == t);
    match matches.iter().find(trained) {
        Some(one) => vec![(*one).clone()],
        None => matches.into_iter().cloned().collect(),
    }
}

/// A tensor the view takes: `(component, key, source, source component, source key)`; source 0
/// is the base, `i + 1` adapter `i`.
type Take = (String, String, usize, String, String);

/// Extra component assets carried from adapter checkpoints into the composed view
/// (e.g. PDD overlay `pdd_config.json`).
type ExtraAssets = BTreeMap<String, BTreeMap<String, ObjectRef>>;

/// What the view takes, in execution order, its graph, any grafted adapter assets, what each
/// selection's run is told of what did not apply, and how many of its layers do. Nothing is written.
#[allow(clippy::type_complexity)]
fn plan(
    base: &Checkpoint,
    adapters: &[(Selection, Checkpoint)],
) -> io::Result<(Vec<Take>, Graph, ExtraAssets, Vec<Vec<String>>, Vec<usize>)> {
    if base.components().iter().any(|c| c.assets.contains_key(GRAPH_FILE)) {
        return Err(refuse("nested", "select the original base and one complete ordered adapter stack"));
    }
    let header = base.header();
    let mut renamed: BTreeMap<(String, String), String> = BTreeMap::new();
    let mut grafts: BTreeMap<String, Vec<Take>> = BTreeMap::new();
    let mut extra_assets: ExtraAssets = BTreeMap::new();
    let mut graph = Graph { format: FORMAT, layers: vec![], adapters: vec![] };
    // The base's verified family, and each stored component's family component (tfs-137).
    let family = tensorfs::family::Record::of(header);
    let (mut warnings, mut layers) = (vec![], vec![]);
    for (index, (selection, adapter)) in adapters.iter().enumerate() {
        let declared = tensorfs::family::Adapter::read_all(&adapter.header().metadata);
        let trained_on = |name: &str| declared.get(name).and_then(|a| a.trained_on.as_ref()).map(|t| t.component.as_str());
        let mut said = vec![];
        if !selection.strength.is_finite() {
            return Err(refuse("scale", "adapter strength must be finite"));
        }
        // What it adapts, (factor component, base component): the components the selection
        // names; else, with only a factor component named, the base component its layers fit;
        // else every factor component, onto the base component named like it (an SDXL LoRA names
        // its components after the base's) that the call runs, else the one its layers fit. What
        // fits nothing is left out and the run told; only a LoRA nothing of which applies refuses.
        let components = adapter.header().components();
        let named = |name: &str| adapter.header().component(name);
        let absent = || {
            let has: Vec<&str> = components.iter().map(|c| c.name.as_str()).collect();
            refuse("components", format!("the adapter has no factor component for this selection; it has: {}", has.join(", ")))
        };
        let runs = |name: &str| selection.runs.is_empty() || selection.runs.iter().any(|r| r == name);
        let ran = || match selection.runs.is_empty() {
            true => "the model's components".to_string(),
            false => format!("the components this call runs ({})", selection.runs.join(", ")),
        };
        // Its layers fit several alike: each, and the run says so.
        let mut tied = vec![];
        let mut inferred = |found: &Component| -> Vec<String> {
            let fit = infer_component(header, &selection.runs, &keyed(found), trained_on(&found.name));
            if fit.len() > 1 {
                tied.push(format!("{}'s layers fit {} alike; applied to each", found.name, fit.join(", ")));
            }
            fit
        };
        let targets: Vec<(&Component, String)> = match (selection.component.is_empty(), selection.source_component.is_empty()) {
            (false, true) => {
                let found = (named(&selection.component).or_else(|| named("adapter")))
                    .or_else(|| (components.len() == 1).then(|| &components[0]));
                vec![(found.ok_or_else(absent)?, selection.component.clone())]
            }
            (false, false) => vec![(named(&selection.source_component).ok_or_else(absent)?, selection.component.clone())],
            (true, false) => {
                let found = named(&selection.source_component).ok_or_else(absent)?;
                inferred(found).into_iter().map(|name| (found, name)).collect()
            }
            (true, true) => (components.iter())
                .flat_map(|found| match runs(&found.name) && header.component(&found.name).is_some() {
                    true => vec![(found, found.name.clone())],
                    false => inferred(found).into_iter().map(|name| (found, name)).collect(),
                })
                .collect(),
        };
        if components.iter().all(|c| c.tensors.is_empty()) {
            return Err(refuse("empty", "adapter contains no factors"));
        }
        // What of it no component the call runs takes.
        for found in components.iter().filter(|c| !c.tensors.is_empty() && !targets.iter().any(|(t, _)| t.name == c.name)) {
            said.push(format!("{}'s layers fit none of {}; skipped", found.name, ran()));
        }
        said.append(&mut tied);
        let mut took = 0usize;
        for (found, component) in targets {
            let (source_component, factors) = (&found.name, &keyed(found));
            // A LoRA of another family is refused before any layer is read; one trained on another
            // component of its family than it adapts is applied, with a warning on the run.
            let applied = family.as_ref().map_or(component.as_str(), |f| f.component(&component));
            if let (Some(lora), Some(base)) = (declared.get(source_component.as_str()), &family) {
                if lora.family != base.name {
                    return Err(refuse("family", format!("a {} LoRA, and the base model is {}", lora.family, base.name)));
                }
            }
            if let Some(t) = declared.get(source_component.as_str()).and_then(|a| a.trained_on.as_ref()).filter(|t| t.component != applied) {
                let slot = if applied == component { String::new() } else { format!(" ({applied})") };
                said.push(format!("trained on {} ({}), applied to {component}{slot}", t.component, t.from));
            }
            // PEFT's adapter_config, the LoRA component's config: α where a module has no `.alpha`.
            let lora_alpha = found.config.get("lora_alpha").and_then(serde_json::Value::as_f64);
            let base_tensors = &keyed(
                header.component(&component).ok_or_else(|| refuse("component", format!("base has no component {component:?}")))?,
            );
            let (layers, mut stray) = pairs(factors);
            let pdd_heads_key = ["proj_out.heads", "transformer.proj_out.heads"]
                .into_iter()
                .find(|k| factors.contains_key(*k));
            let pdd_config_asset = found
                .assets
                .get("pdd_config.json")
                .or_else(|| found.assets.get("transformer/pdd_config.json"));
            let is_pdd_overlay = pdd_heads_key.is_some() || pdd_config_asset.is_some();
            if let Some(heads_key) = pdd_heads_key {
                stray.retain(|k| k != heads_key);
            }
            let alias = format!("adapter_{}", graph.adapters.len());
            let (total, mut skipped) = (layers.len(), vec![]);
            let mut taken = 0usize;
            for (path, pair) in &layers {
                if let Some(why) = unfit(pair, base_tensors, path) {
                    skipped.push(format!("{path} ({why})"));
                    continue;
                }
                if let Some(([a, _, c, _], decomposed)) = kron_dims(pair) {
                    let mut factors = BTreeMap::new();
                    for role in KRON {
                        let Some((key, tensor)) = pair.get(role) else { continue };
                        validate(adapter, source_component, key, tensor)?;
                        factors.insert(role, tensor.shape.clone());
                    }
                    // ComfyUI's and LyCORIS' scale: α / r for a decomposed factor's rank r, else 1 (α unused).
                    let (rank, alpha) = match (decomposed, pair.get("alpha")) {
                        (Some(r), Some((key, tensor))) if plain(tensor) => {
                            (r, validate(adapter, source_component, key, tensor)?.unwrap_or(r as f64))
                        }
                        (Some(r), _) => (r, r as f64),
                        (None, _) => (1, 1.0),
                    };
                    let rows = match pair.get("rows") {
                        Some((key, _)) => kron_rows(adapter, source_component, key, a * c)?,
                        None => vec![],
                    };
                    if !(alpha / rank as f64 * selection.strength).is_finite() {
                        skipped.push(format!("{path} (its effective scale is not finite)"));
                        continue;
                    }
                    taken += 1;
                    if selection.strength == 0.0 {
                        continue;
                    }
                    for suffix in ["weight", "bias"] {
                        let key = format!("{path}.{suffix}");
                        if base_tensors.contains_key(&key) {
                            renamed.entry((component.clone(), key)).or_insert(format!("{path}.base_layer.{suffix}"));
                        }
                    }
                    let dtype = KRON.iter().find_map(|r| pair.get(*r)).map(|(_, t)| t.dtype.name().to_owned()).unwrap_or_default();
                    for role in KRON {
                        let Some((key, _)) = pair.get(role) else { continue };
                        let grafted = format!("{path}.lokr_{role}.{alias}.weight");
                        grafts.entry(component.clone()).or_default().push((component.clone(), grafted, index + 1, source_component.clone(), key.clone()));
                    }
                    graph.layers.push(Layer {
                        component: component.clone(),
                        target: path.clone(),
                        adapter: alias.clone(),
                        rank,
                        alpha,
                        strength: selection.strength,
                        dtype,
                        dora: false,
                        kron: Some(Kron { factors, rows }),
                    });
                    continue;
                }
                let ((a_key, a), (b_key, b)) = (&pair["a"], &pair["b"]);
                validate(adapter, source_component, a_key, a)?;
                validate(adapter, source_component, b_key, b)?;
                let magnitude = pair.get("magnitude");
                if let Some((key, tensor)) = magnitude {
                    validate(adapter, source_component, key, tensor)?;
                }
                // A stated α must be one finite value; one that is not reads as no α.
                let stated = match pair.get("alpha") {
                    Some((key, tensor)) if plain(tensor) => validate(adapter, source_component, key, tensor)?,
                    _ => None,
                };
                let rank = a.shape[0];
                let alpha = stated.or(lora_alpha).unwrap_or(rank as f64);
                if !(alpha / rank as f64 * selection.strength).is_finite() {
                    skipped.push(format!("{path} (its effective scale is not finite)"));
                    continue;
                }
                taken += 1;
                if selection.strength == 0.0 {
                    continue;
                }
                for suffix in ["weight", "bias"] {
                    let key = format!("{path}.{suffix}");
                    if base_tensors.contains_key(&key) {
                        renamed.entry((component.clone(), key)).or_insert(format!("{path}.base_layer.{suffix}"));
                    }
                }
                let grafted = [("lora_A", Some(a_key)), ("lora_B", Some(b_key)), ("lora_magnitude_vector", magnitude.map(|(k, _)| k))];
                for (role, key) in grafted.into_iter().filter_map(|(role, key)| Some((role, key?))) {
                    let grafted = format!("{path}.{role}.{alias}.weight");
                    let take = (component.clone(), grafted, index + 1, source_component.clone(), key.clone());
                    grafts.entry(component.clone()).or_default().push(take);
                }
                graph.layers.push(Layer {
                    component: component.clone(),
                    target: path.clone(),
                    adapter: alias.clone(),
                    rank,
                    alpha,
                    strength: selection.strength,
                    dtype: a.dtype.name().into(),
                    dora: magnitude.is_some(),
                    kron: None,
                });
            }
            if taken > 0 {
                if is_pdd_overlay && selection.strength != 0.0 {
                    if let Some(heads_key) = pdd_heads_key {
                        let heads_tensor = &factors[heads_key];
                        if plain(heads_tensor) {
                            validate(adapter, source_component, heads_key, heads_tensor)?;
                        }
                        grafts.entry(component.clone()).or_default().push((
                            component.clone(),
                            "proj_out.heads".to_owned(),
                            index + 1,
                            source_component.clone(),
                            heads_key.to_owned(),
                        ));
                    }
                    if let Some(asset_ref) = pdd_config_asset {
                        extra_assets
                            .entry(component.clone())
                            .or_default()
                            .insert("pdd_config.json".to_owned(), asset_ref.clone());
                    }
                }
                graph.adapters.push(AdapterRef {
                    reference: selection.checkpoint.id(),
                    scale: selection.strength,
                    kind: "lora",
                    component: component.clone(),
                    source_component: source_component.clone(),
                    family: "",
                    pdd: is_pdd_overlay && selection.strength != 0.0,
                });
            }
            took += taken;
            let left: Vec<&str> = skipped.iter().chain(&stray).map(String::as_str).collect();
            if !left.is_empty() {
                let first = left[..left.len().min(3)].join(", ");
                said.push(format!("{} of {source_component}'s {} entries do not apply to {component} and were skipped: {first}", left.len(), total + stray.len()));
            }
        }
        if took == 0 {
            return Err(refuse("target", format!("no layer of this LoRA applies to {}: {}", ran(), said.join("; "))));
        }
        warnings.push(said);
        layers.push(took);
    }
    let mut takes = vec![];
    for component in header.components() {
        let (name, mut renames) = (&component.name, vec![]);
        for key in component.tensors.iter().map(|t| &t.key) {
            match renamed.get(&(name.clone(), key.clone())) {
                Some(new) => renames.push((name.clone(), new.clone(), 0, name.clone(), key.clone())),
                None => takes.push((name.clone(), key.clone(), 0, name.clone(), key.clone())),
            }
        }
        takes.extend(renames);
        takes.extend(grafts.remove(name).unwrap_or_default());
    }
    Ok((takes, graph, extra_assets, warnings, layers))
}

/// The adapter view of `base` with `selections`, composed by reference (the same bytes, so the
/// same id, each time) and kept in this process's memory, never the store.
pub(crate) fn compose(store: &Store, base: &ObjectRef, selections: &[Selection]) -> io::Result<Composed> {
    let checkpoint = |header: &ObjectRef| store.checkpoint(header).map_err(storage::io_error);
    let base_ref = base;
    let base = checkpoint(base)?;
    let adapters = selections.iter().map(|s| Ok((s.clone(), checkpoint(&s.checkpoint)?))).collect::<io::Result<Vec<_>>>()?;
    let (takes, mut graph, extra_assets, warnings, layers) = plan(&base, &adapters)?;
    let each = (selections.iter())
        .map(|s| {
            let id = s.checkpoint.id();
            (graph.adapters.iter()).filter(|a| a.reference == id).map(|a| a.component.clone()).collect()
        })
        .collect();
    // Named by what it applies, the components as resolved.
    let rows: Vec<_> = (graph.adapters.iter())
        .map(|a| serde_json::json!([&a.reference, a.component, a.source_component, a.scale.to_string()]))
        .collect();
    let identity = tensorfs::sha256::hex_digest(
        &serde_json_canonicalizer::to_vec(&serde_json::json!([FORMAT, base_ref.id(), rows])).map_err(io::Error::other)?,
    );
    let id = format!("view-{}", &identity[..40]);
    let adapted: BTreeSet<&str> = graph.adapters.iter().map(|a| a.component.as_str()).collect();
    if graph.layers.iter().any(|l| l.dora) {
        graph.format = DORA_FORMAT;
    }
    if graph.layers.iter().any(|l| l.kron.is_some()) {
        graph.format = KRON_FORMAT;
    }
    let graph = serde_json_canonicalizer::to_vec(&graph).map_err(io::Error::other)?;
    let sources: Vec<&Header> = std::iter::once(base.header()).chain(adapters.iter().map(|(_, a)| a.header())).collect();
    let header = by_reference(&sources, &takes, &adapted, ObjectRef::of(&graph), &extra_assets)?.to_cbor().map_err(io::Error::other)?;
    let recipe = Recipe {
        base: base_ref.id(),
        selections: (selections.iter())
            .map(|s| Chosen {
                checkpoint: s.checkpoint.id(),
                component: s.component.clone(),
                source_component: s.source_component.clone(),
                strength: s.strength,
                runs: s.runs.clone(),
            })
            .collect(),
    };
    let checkpoint = storage::keep_view(store, header, vec![graph], recipe)?;
    Ok(Composed { name: id, checkpoint, adapted: each, warnings, layers })
}

/// The view's header: each take's tensor as its source header has it, renamed, its parts in the
/// source's own chunks. Every source's chunks that a take touches keep their order (a range runs
/// on into the next chunk); no byte is read. The base's components, its pipeline and metadata
/// (less the recipe that wrote its lane), and `graph` as each adapted component's asset.
fn by_reference(
    sources: &[&Header],
    takes: &[Take],
    adapted: &BTreeSet<&str>,
    graph: ObjectRef,
    extra_assets: &ExtraAssets,
) -> io::Result<Header> {
    let base = sources[0];
    let found = |(component, key, source, from_component, from_key): &Take| -> io::Result<Tensor> {
        let tensor = sources[*source].tensor(from_component, from_key)
            .ok_or_else(|| io::Error::other(format!("{component}.{key}: its source has no {from_component}.{from_key}")))?;
        Ok(Tensor { key: key.clone(), ..tensor.clone() })
    };
    let tensors = takes.iter().map(found).collect::<io::Result<Vec<_>>>()?;
    let mut touched = vec![BTreeSet::new(); sources.len()];
    for (take, tensor) in takes.iter().zip(&tensors) {
        for (_, at) in tensor.locations() {
            touched[take.2].extend(sources[take.2].spans(&at).into_iter().map(|s| s.chunk as u64));
        }
    }
    let (mut chunks, mut index) = (vec![], vec![BTreeMap::new(); sources.len()]);
    for (source, used) in touched.iter().enumerate() {
        for chunk in used {
            index[source].insert(*chunk, chunks.len() as u64);
            chunks.push(sources[source].chunks[*chunk as usize].clone());
        }
    }
    // Each component's base tensors in the base's own order (a renamed layer keeps its place),
    // then the factors: the order their bytes lie in, so a block reads as contiguously as the
    // base does. The writer this replaced re-packed small parts in header order instead.
    let place: BTreeMap<(&str, &str), usize> = (base.components().iter())
        .flat_map(|c| c.tensors.iter().enumerate().map(move |(i, t)| ((c.name.as_str(), t.key.as_str()), i)))
        .collect();
    let mut ordered: Vec<(usize, &Take, Tensor)> = takes.iter().zip(tensors).enumerate().map(|(i, (take, tensor))| (i, take, tensor)).collect();
    ordered.sort_by_key(|(i, take, _)| match take.2 {
        0 => (0, place.get(&(take.3.as_str(), take.4.as_str())).copied().unwrap_or(usize::MAX), *i),
        _ => (1, 0, *i),
    });
    let mut by_component: BTreeMap<&str, Vec<Tensor>> = BTreeMap::new();
    for (_, take, mut tensor) in ordered {
        // An empty range touches no chunk and keeps any index.
        let moved = |chunk: u64| index[take.2].get(&chunk).copied().unwrap_or_default();
        match &mut tensor.body {
            Body::Data(at) => at.chunk = moved(at.chunk),
            Body::Encoded { parts, .. } => parts.iter_mut().for_each(|p| p.chunk = moved(p.chunk)),
        }
        by_component.entry(&take.0).or_default().push(tensor);
    }
    let components = (base.components().iter())
        .map(|c| {
            let mut component = Component { tensors: by_component.remove(c.name.as_str()).unwrap_or_default(), ..c.clone() };
            if adapted.contains(c.name.as_str()) {
                component.assets.insert(GRAPH_FILE.into(), graph.clone());
            }
            if let Some(assets) = extra_assets.get(c.name.as_str()) {
                for (name, obj) in assets {
                    component.assets.insert(name.clone(), obj.clone());
                }
            }
            component
        })
        .collect();
    // A composition is not the lane its base's recipe wrote.
    let mut metadata = base.metadata.clone();
    metadata.remove(tensorfs::format::Provenance::KEY);
    Header::new(chunks, base.pipeline().cloned(), components, metadata).map_err(io::Error::other)
}

#[cfg(test)]
mod pdd_compose_tests {
    use super::*;
    use tensorfs::format::{ClassRef, Config, Location, Metadata};

    #[test]
    fn compose_preserves_pdd_heads_and_config_for_lora_overlay() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();

        let w_bytes = vec![0u8; 4 * 4 * 2];
        let a_bytes = vec![0u8; 2 * 4 * 2];
        let b_bytes = vec![0u8; 4 * 2 * 2];
        let heads_bytes = vec![0u8; 4 * 4 * 4 * 2];
        let pdd_cfg = br#"{"pdd_num_steps":4,"pdd_block_size":1,"pdd_sigmas":[1.0,0.75,0.5,0.25,0.0]}"#;

        let w_obj = store.put_bytes(&w_bytes).unwrap();
        let mut lora_blob = Vec::new();
        let mut push_aligned = |bytes: &[u8]| -> u64 {
            let rem = lora_blob.len() % 4096;
            if rem != 0 {
                lora_blob.resize(lora_blob.len() + (4096 - rem), 0);
            }
            let off = lora_blob.len() as u64;
            lora_blob.extend_from_slice(bytes);
            off
        };
        let a_off = push_aligned(&a_bytes);
        let b_off = push_aligned(&b_bytes);
        let h_off = push_aligned(&heads_bytes);
        let lora_obj = store.put_bytes(&lora_blob).unwrap();
        let pdd_asset = store.put_bytes(pdd_cfg).unwrap();

        let base_comp = Component {
            name: "transformer".into(),
            class: ClassRef::default(),
            config: Config::default(),
            tensors: vec![Tensor {
                key: "img_in.weight".into(),
                dtype: Dtype::BF16,
                shape: vec![4, 4],
                body: Body::Data(Location { chunk: 0, offset: 0, length: w_bytes.len() as u64 }),
            }],
            ..Component::default()
        };
        let base_hdr = Header::new(vec![w_obj], None, vec![base_comp], Metadata::new()).unwrap();
        let base_ref = store.put_bytes(&base_hdr.to_cbor().unwrap()).unwrap();

        let mut adapter_assets = BTreeMap::new();
        adapter_assets.insert("pdd_config.json".into(), pdd_asset);
        let adapter_comp = Component {
            name: "transformer".into(),
            class: ClassRef::default(),
            config: Config::default(),
            tensors: vec![
                Tensor {
                    key: "img_in.lora_A.weight".into(),
                    dtype: Dtype::BF16,
                    shape: vec![2, 4],
                    body: Body::Data(Location { chunk: 0, offset: a_off, length: a_bytes.len() as u64 }),
                },
                Tensor {
                    key: "img_in.lora_B.weight".into(),
                    dtype: Dtype::BF16,
                    shape: vec![4, 2],
                    body: Body::Data(Location { chunk: 0, offset: b_off, length: b_bytes.len() as u64 }),
                },
                Tensor {
                    key: "proj_out.heads".into(),
                    dtype: Dtype::BF16,
                    shape: vec![4, 4, 4],
                    body: Body::Data(Location { chunk: 0, offset: h_off, length: heads_bytes.len() as u64 }),
                },
            ],
            assets: adapter_assets,
            ..Component::default()
        };
        let adapter_hdr = Header::new(vec![lora_obj], None, vec![adapter_comp], Metadata::new()).unwrap();
        let adapter_ref = store.put_bytes(&adapter_hdr.to_cbor().unwrap()).unwrap();

        let composed = compose(
            &store,
            &base_ref,
            &[Selection {
                checkpoint: adapter_ref,
                component: String::new(),
                source_component: String::new(),
                strength: 1.0,
                runs: vec!["transformer".into()],
            }],
        )
        .expect("compose PDD LoRA overlay must succeed");

        let tf = composed.checkpoint.header().component("transformer").unwrap();
        assert!(tf.tensors.iter().any(|t| t.key == "img_in.base_layer.weight"));
        assert!(tf.tensors.iter().any(|t| t.key == "img_in.lora_A.adapter_0.weight"));
        assert!(tf.tensors.iter().any(|t| t.key == "img_in.lora_B.adapter_0.weight"));
        assert!(tf.tensors.iter().any(|t| t.key == "proj_out.heads"), "PDD heads must be grafted into composed view");
        assert!(tf.assets.contains_key("pdd_config.json"), "pdd_config.json must be carried into composed view");
        assert!(tf.assets.contains_key(GRAPH_FILE));
        assert!(
            composed.warnings.iter().flatten().all(|w| !w.contains("proj_out.heads")),
            "proj_out.heads must not trigger stray-entry warning: {:?}",
            composed.warnings
        );
        let graph_bytes = composed.checkpoint.asset("transformer", GRAPH_FILE).unwrap();
        let graph_val: serde_json::Value = serde_json::from_slice(&graph_bytes).unwrap();
        assert_eq!(graph_val["adapters"][0]["pdd"], serde_json::Value::Bool(true));
    }
}

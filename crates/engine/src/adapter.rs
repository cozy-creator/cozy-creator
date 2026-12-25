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
use tensorfs::format::{
    Body, Component, ComponentV2, Dtype, GroupKind, GroupMeta, Header, ObjectRef, Tensor,
    GROUP_ADAPTER_STAGE_BASE, SLAB_ALIGN,
};
use tensorfs::store::{Checkpoint, Store};

use crate::storage;

pub(crate) const FORMAT: &str = "cozy.model.lora/1";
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
impl Recipe {
    /// The checkpoints it is made of, by id.
    pub(crate) fn parts(&self) -> impl Iterator<Item = String> + '_ {
        std::iter::once(&self.base).chain(self.selections.iter().map(|chosen| &chosen.checkpoint)).cloned()
    }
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
    strength: f64,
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
    let family = tensorfs_tools::family::Record::of(base);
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
    let family = tensorfs_tools::family::Record::of(header);
    let (mut warnings, mut layers) = (vec![], vec![]);
    for (index, (selection, adapter)) in adapters.iter().enumerate() {
        let declared = tensorfs_tools::family::Adapter::read_all(&adapter.header().metadata);
        let trained_on = |name: &str| declared.get(name).and_then(|a| a.trained_on.as_ref()).map(|t| t.component.as_str());
        let mut said = vec![];
        if !selection.strength.is_finite() {
            return Err(refuse("strength", "adapter strength must be finite"));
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
                        if !plain(heads_tensor) {
                            return Err(refuse(
                                "dtype",
                                format!(
                                    "{source_component}.{heads_key}: PDD heads overlay must be a plain F16/BF16/F32 tensor (got {})",
                                    heads_tensor.dtype.name()
                                ),
                            ));
                        }
                        validate(adapter, source_component, heads_key, heads_tensor)?;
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
                    strength: selection.strength,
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
    let (takes, graph, extra_assets, warnings, layers) = plan(&base, &adapters)?;
    let each = (selections.iter())
        .map(|s| {
            let id = s.checkpoint.id();
            (graph.adapters.iter()).filter(|a| a.reference == id).map(|a| a.component.clone()).collect()
        })
        .collect();
    // Named by what it applies, the components as resolved.
    let rows: Vec<_> = (graph.adapters.iter())
        .map(|a| serde_json::json!([&a.reference, a.component, a.source_component, a.strength.to_string()]))
        .collect();
    let identity = tensorfs::sha256::hex_digest(
        &serde_json_canonicalizer::to_vec(&serde_json::json!([FORMAT, base_ref.id(), rows])).map_err(io::Error::other)?,
    );
    let id = format!("view-{}", &identity[..40]);
    let adapted: BTreeSet<&str> = graph.adapters.iter().map(|a| a.component.as_str()).collect();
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

/// Allocate the next unused `GroupKind::StageOnly` `group_id` for a grafted adapter overlay,
/// strictly within the reserved adapter overlay namespace (`GROUP_ADAPTER_STAGE_BASE..=u32::MAX`)
/// so it can never collide with base static `StageOnly` slots (`0x8000_0000..=0x8000_0FFF`).
fn alloc_stage_only_gid(groups: &BTreeMap<u32, GroupMeta>) -> io::Result<u32> {
    if let Some(next) = groups
        .keys()
        .copied()
        .filter(|&gid| gid >= GROUP_ADAPTER_STAGE_BASE)
        .max()
        .map_or(Some(GROUP_ADAPTER_STAGE_BASE), |m| m.checked_add(1))
    {
        return Ok(next);
    }
    (GROUP_ADAPTER_STAGE_BASE..=u32::MAX)
        .find(|gid| !groups.contains_key(gid))
        .ok_or_else(|| io::Error::other("no free cozytensors/2 adapter StageOnly group_id available"))
}

/// First non-empty stored location `(chunk, offset)` of `tensor` in its source header, used to
/// sort grafted adapter tensors in physical byte order.
fn first_location(tensor: &Tensor) -> (u64, u64) {
    tensor
        .locations()
        .into_iter()
        .find(|(_, at)| at.length > 0)
        .map_or((u64::MAX, u64::MAX), |(_, at)| (at.chunk, at.offset))
}

/// The view's header: each take's tensor as its source header has it, renamed, its parts in the
/// source's own chunks. Every source's chunks that a take touches keep their order (a range runs
/// on into the next chunk); no byte is read. The base's components, its pipeline and metadata
/// (less the recipe that wrote its lane), and `graph` as each adapted component's asset.
///
/// Requires a `cozytensors/2` base (refusing legacy `cozytensors/1` base checkpoints loudly with
/// [`tensorfs::format::V2_REQUIRED_ERROR`]), and constructs a validated `cozytensors/2` header via
/// [`Header::new_v2`] preserving every base component's `arch`, `groups`, `config_file`, `config`,
/// `assets`, and per-tensor `group_id` (across `.base_layer.` renames), while assigning grafted
/// adapter tensors per `(target_component, source, source_component)` to dedicated non-colliding
/// [`GroupKind::StageOnly`] groups with disjoint contiguous chunk slices.
fn by_reference(
    sources: &[&Header],
    takes: &[Take],
    adapted: &BTreeSet<&str>,
    graph: ObjectRef,
    extra_assets: &ExtraAssets,
) -> io::Result<Header> {
    let base = sources[0];
    if !base.is_v2() {
        return Err(io::Error::other(tensorfs::format::V2_REQUIRED_ERROR));
    }
    let found = |(component, key, source, from_component, from_key): &Take| -> io::Result<Tensor> {
        let tensor = sources[*source].tensor(from_component, from_key)
            .ok_or_else(|| io::Error::other(format!("{component}.{key}: its source has no {from_component}.{from_key}")))?;
        Ok(Tensor { key: key.clone(), ..tensor.clone() })
    };
    let tensors = takes.iter().map(found).collect::<io::Result<Vec<_>>>()?;
    // A composition is not the lane its base's recipe wrote.
    let mut metadata = base.metadata.clone();
    metadata.remove(tensorfs::format::Provenance::KEY);
    metadata.remove("native_quantization");
    by_reference_v2(sources, takes, tensors, adapted, graph, extra_assets, metadata)
}

/// Construct a validated `cozytensors/2` composed view header over a `cozytensors/2` base.
fn by_reference_v2(
    sources: &[&Header],
    takes: &[Take],
    tensors: Vec<Tensor>,
    adapted: &BTreeSet<&str>,
    graph: ObjectRef,
    extra_assets: &ExtraAssets,
    metadata: tensorfs::format::Metadata,
) -> io::Result<Header> {
    let base = sources[0];
    type AdapterKey<'a> = (&'a str, usize, &'a str);

    let mut base_touched: BTreeSet<u64> = BTreeSet::new();
    let mut adapter_touched: BTreeMap<AdapterKey<'_>, BTreeSet<u64>> = BTreeMap::new();
    for (take, tensor) in takes.iter().zip(&tensors) {
        let spans = sources[take.2]
            .tensor_reserved_spans(tensor)
            .map_err(io::Error::other)?;
        if take.2 == 0 {
            base_touched.extend(spans.into_iter().map(|s| s.chunk as u64));
        } else {
            let set = adapter_touched
                .entry((take.0.as_str(), take.2, take.3.as_str()))
                .or_default();
            set.extend(spans.into_iter().map(|s| s.chunk as u64));
        }
    }

    let mut chunks: Vec<ObjectRef> = Vec::new();
    let mut base_index: BTreeMap<u64, u64> = BTreeMap::new();
    for old_chunk in &base_touched {
        base_index.insert(*old_chunk, chunks.len() as u64);
        chunks.push(base.chunks[*old_chunk as usize].clone());
    }

    let mut adapter_index: BTreeMap<AdapterKey<'_>, BTreeMap<u64, u64>> = BTreeMap::new();
    let mut adapter_owned_bytes: BTreeMap<AdapterKey<'_>, u64> = BTreeMap::new();
    for (key, used) in &adapter_touched {
        let mut map = BTreeMap::new();
        let mut owned = 0u64;
        for old_chunk in used {
            let chunk_ref = &sources[key.1].chunks[*old_chunk as usize];
            map.insert(*old_chunk, chunks.len() as u64);
            chunks.push(chunk_ref.clone());
            owned = owned
                .checked_add(chunk_ref.length)
                .ok_or_else(|| io::Error::other("composed adapter chunk bytes overflow"))?;
        }
        adapter_index.insert(*key, map);
        adapter_owned_bytes.insert(*key, owned);
    }

    let place: BTreeMap<(&str, &str), usize> = (base.components().iter())
        .flat_map(|c| c.tensors.iter().enumerate().map(move |(i, t)| ((c.name.as_str(), t.key.as_str()), i)))
        .collect();
    type GraftedBySource<'a> = BTreeMap<(usize, &'a str), Vec<(u64, u64, usize, Tensor)>>;
    let mut base_by_component: BTreeMap<&str, Vec<(usize, &Take, Tensor)>> = BTreeMap::new();
    let mut grafted_by_component: BTreeMap<&str, GraftedBySource<'_>> = BTreeMap::new();

    for (i, (take, tensor)) in takes.iter().zip(tensors).enumerate() {
        if take.2 == 0 {
            let pos = place.get(&(take.3.as_str(), take.4.as_str())).copied().unwrap_or(usize::MAX);
            base_by_component.entry(take.0.as_str()).or_default().push((pos, take, tensor));
        } else {
            let (orig_chunk, orig_off) = first_location(&tensor);
            grafted_by_component
                .entry(take.0.as_str())
                .or_default()
                .entry((take.2, take.3.as_str()))
                .or_default()
                .push((orig_chunk, orig_off, i, tensor));
        }
    }

    let remap_body = |body: &mut Body, map: &BTreeMap<u64, u64>| {
        let moved = |chunk: u64| map.get(&chunk).copied().unwrap_or_default();
        match body {
            Body::Data(at) => at.chunk = moved(at.chunk),
            Body::Encoded { parts, .. } => parts.iter_mut().for_each(|p| p.chunk = moved(p.chunk)),
        }
    };

    let mut components_v2 = Vec::with_capacity(base.components().len());
    for c in base.components() {
        let arch = base
            .component_arch(&c.name)
            .ok_or_else(|| io::Error::other(format!("cozytensors/2 base component {:?} missing arch", c.name)))?
            .to_owned();
        let mut groups = base
            .component_groups(&c.name)
            .ok_or_else(|| io::Error::other(format!("cozytensors/2 base component {:?} missing groups", c.name)))?
            .clone();

        let mut comp_tensors = Vec::new();
        let mut tensor_groups = Vec::new();

        let mut base_entries = base_by_component.remove(c.name.as_str()).unwrap_or_default();
        base_entries.sort_by_key(|(pos, _, _)| *pos);
        for (_, take, mut tensor) in base_entries {
            let gid = base.tensor_group_id(&c.name, &take.4).ok_or_else(|| {
                io::Error::other(format!(
                    "cozytensors/2 base tensor {}/{} missing group_id",
                    c.name, take.4
                ))
            })?;
            remap_body(&mut tensor.body, &base_index);
            comp_tensors.push(tensor);
            tensor_groups.push(gid);
        }

        if let Some(adapter_groups) = grafted_by_component.remove(c.name.as_str()) {
            for ((source, source_component), mut entries) in adapter_groups {
                if entries.is_empty() {
                    continue;
                }
                entries.sort_by_key(|(orig_chunk, orig_off, i, _)| (*orig_chunk, *orig_off, *i));
                let key = (c.name.as_str(), source, source_component);
                let map = adapter_index.get(&key);
                let owned = adapter_owned_bytes.get(&key).copied().unwrap_or(0);
                let aligned_bytes = owned
                    .checked_next_multiple_of(SLAB_ALIGN)
                    .ok_or_else(|| io::Error::other("composed adapter aligned_bytes overflows"))?;
                let gid = alloc_stage_only_gid(&groups)?;
                groups.insert(
                    gid,
                    GroupMeta {
                        kind: GroupKind::StageOnly,
                        aligned_bytes,
                    },
                );
                for (_, _, _, mut tensor) in entries {
                    if let Some(map) = map {
                        remap_body(&mut tensor.body, map);
                    }
                    comp_tensors.push(tensor);
                    tensor_groups.push(gid);
                }
            }
        }

        let mut component = Component { tensors: comp_tensors, ..c.clone() };
        if adapted.contains(c.name.as_str()) {
            component.assets.insert(GRAPH_FILE.into(), graph.clone());
        }
        if let Some(assets) = extra_assets.get(c.name.as_str()) {
            for (name, obj) in assets {
                component.assets.insert(name.clone(), obj.clone());
            }
        }
        components_v2.push(ComponentV2 {
            component,
            arch,
            groups,
            tensor_groups,
        });
    }

    Header::new_v2(chunks, base.pipeline().cloned(), components_v2, metadata).map_err(io::Error::other)
}

#[cfg(test)]
mod pdd_compose_tests {
    use super::*;
    use tensorfs::format::{ClassRef, Config, Location, Metadata, GROUP_STAGE_ONLY_BASE};

    #[test]
    fn compose_preserves_pdd_heads_and_config_for_lora_overlay() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();

        let w_bytes = vec![0u8; 4 * 4 * 2];
        let a_bytes = vec![0u8; 2 * 4 * 2];
        let b_bytes = vec![0u8; 4 * 2 * 2];
        let heads_bytes = vec![0u8; 4 * 4 * 4 * 2];
        let pdd_cfg = br#"{"pdd_num_steps":4,"pdd_block_size":1,"pdd_sigmas":[1.0,0.75,0.5,0.25,0.0]}"#;

        let w_obj = store.put_bytes(&finish_slab_256(w_bytes.clone())).unwrap();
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
        let v1_base_hdr = Header::new(vec![w_obj.clone()], None, vec![base_comp.clone()], Metadata::new()).unwrap();
        let v1_base_ref = store.put_bytes(&v1_base_hdr.to_cbor().unwrap()).unwrap();
        let base_hdr = Header::new_v2(
            vec![w_obj.clone()],
            None,
            vec![ComponentV2 {
                component: base_comp,
                arch: tensorfs::format::COZY_ARCH_MINIMAX_H3_IMAGE_DIT.into(),
                groups: BTreeMap::from([(
                    tensorfs::format::GROUP_PINNED_SHARED,
                    GroupMeta { kind: GroupKind::PinnedShared, aligned_bytes: w_obj.length },
                )]),
                tensor_groups: vec![tensorfs::format::GROUP_PINNED_SHARED],
            }],
            Metadata::new(),
        )
        .unwrap();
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

        // Legacy cozytensors/1 base must be refused loudly (`tfs-324` Phase 3).
        let v1_err = compose(
            &store,
            &v1_base_ref,
            &[Selection {
                checkpoint: adapter_ref.clone(),
                component: String::new(),
                source_component: String::new(),
                strength: 1.0,
                runs: vec!["transformer".into()],
            }],
        )
        .err()
        .expect("composing over legacy cozytensors/1 base must fail loudly")
        .to_string();
        assert!(
            v1_err.contains(tensorfs::format::V2_REQUIRED_ERROR),
            "expected V2_REQUIRED_ERROR, got: {v1_err}"
        );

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
        assert!(composed.checkpoint.header().is_v2(), "composed view over v2 base must be cozytensors/2");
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

        // Non-plain `proj_out.heads` overlay (e.g. quantized/integer dtype) MUST be refused loudly
        // instead of bypassing validation and being grafted.
        let mut bad_lora_chunk = Vec::new();
        let bad_a_off = push_slab_256(&mut bad_lora_chunk, &a_bytes);
        let bad_b_off = push_slab_256(&mut bad_lora_chunk, &b_bytes);
        let bad_heads_off = push_slab_256(&mut bad_lora_chunk, &[1u8; 8]);
        let bad_lora_obj = store.put_bytes(&finish_slab_256(bad_lora_chunk)).unwrap();
        let bad_adapter_comp = Component {
            name: "transformer".into(),
            class: ClassRef::new("peft", "1", "Adapter"),
            config: Config::new(),
            tensors: vec![
                Tensor {
                    key: "img_in.lora_A.weight".into(),
                    dtype: Dtype::BF16,
                    shape: vec![2, 4],
                    body: Body::Data(Location { chunk: 0, offset: bad_a_off, length: a_bytes.len() as u64 }),
                },
                Tensor {
                    key: "img_in.lora_B.weight".into(),
                    dtype: Dtype::BF16,
                    shape: vec![4, 2],
                    body: Body::Data(Location { chunk: 0, offset: bad_b_off, length: b_bytes.len() as u64 }),
                },
                Tensor {
                    key: "proj_out.heads".into(),
                    dtype: Dtype::I8,
                    shape: vec![2, 4],
                    body: Body::Data(Location { chunk: 0, offset: bad_heads_off, length: 8 }),
                },
            ],
            assets: BTreeMap::new(),
            config_file: None,
        };
        let bad_adapter_hdr = Header::new_v2(
            vec![bad_lora_obj.clone()],
            None,
            vec![ComponentV2 {
                component: bad_adapter_comp,
                arch: tensorfs::format::COZY_ARCH_LORA.into(),
                groups: BTreeMap::from([(
                    tensorfs::format::GROUP_PINNED_SHARED,
                    GroupMeta {
                        kind: GroupKind::PinnedShared,
                        aligned_bytes: bad_lora_obj.length,
                    },
                )]),
                tensor_groups: vec![tensorfs::format::GROUP_PINNED_SHARED; 3],
            }],
            Metadata::new(),
        )
        .unwrap();
        let bad_adapter_ref = store.put_bytes(&bad_adapter_hdr.to_cbor().unwrap()).unwrap();
        let bad_err = compose(
            &store,
            &base_ref,
            &[Selection {
                checkpoint: bad_adapter_ref,
                component: String::new(),
                source_component: String::new(),
                strength: 1.0,
                runs: vec!["transformer".into()],
            }],
        )
        .err()
        .expect("non-plain proj_out.heads overlay must be refused loudly")
        .to_string();
        assert!(
            bad_err.contains("adapter_dtype") && bad_err.contains("proj_out.heads"),
            "expected adapter_dtype refusal for non-plain proj_out.heads, got: {bad_err}"
        );
    }

    fn push_slab_256(buf: &mut Vec<u8>, bytes: &[u8]) -> u64 {
        let rem = buf.len() % (SLAB_ALIGN as usize);
        if rem != 0 {
            buf.resize(buf.len() + ((SLAB_ALIGN as usize) - rem), 0);
        }
        let off = buf.len() as u64;
        buf.extend_from_slice(bytes);
        off
    }

    fn finish_slab_256(mut buf: Vec<u8>) -> Vec<u8> {
        let rem = buf.len() % (SLAB_ALIGN as usize);
        if rem != 0 {
            buf.resize(buf.len() + ((SLAB_ALIGN as usize) - rem), 0);
        }
        buf
    }

    /// Build a multi-group `cozytensors/2` base checkpoint with:
    /// - `transformer` (`cozy.minimax_h3.dit/1`): group 0 (`PinnedShared`, 256B intra-slab),
    ///   group 1 (`StreamedBlock { index: 0 }`, `fp8.rowwise` with `F32` scale + BF16 weight),
    ///   group `GROUP_STAGE_ONLY_BASE` (`StageOnly` AdaLN), custom `config_file`, `config`, and asset
    /// - `text_encoder` (`cozy.qwen3.lm/1`): group 0 (`PinnedShared`)
    /// - `tokenizer` (`cozy.tokenizer/1`): weightless component with empty `groups`
    fn make_v2_base(store: &Store) -> (ObjectRef, Vec<u8>, Vec<u8>) {
        use tensorfs::format::{Encoding, Part, GROUP_PINNED_SHARED};

        // Group 0 (PinnedShared): img_in.weight [4, 4] BF16 @ 0, norm.weight [4] BF16 @ 256.
        let img_in_bytes: Vec<u8> = (0u16..16).flat_map(|i| (0x3f80u16 + i).to_le_bytes()).collect();
        let norm_bytes = vec![0x00u8, 0x3f, 0x00, 0x3f, 0x00, 0x3f, 0x00, 0x3f];
        let mut g0_blob = Vec::new();
        let img_in_off = push_slab_256(&mut g0_blob, &img_in_bytes);
        let norm_off = push_slab_256(&mut g0_blob, &norm_bytes);
        let g0_blob = finish_slab_256(g0_blob);
        let g0_obj = store.put_bytes(&g0_blob).unwrap();

        // Group 1 (StreamedBlock 0): blocks.0.to_q.weight (fp8.rowwise + F32 scale), blocks.0.to_k.weight (BF16).
        let q_fp8 = vec![0x38u8; 4 * 4];
        let q_scale: Vec<u8> = [1.0f32; 4].into_iter().flat_map(f32::to_le_bytes).collect();
        let k_bf16 = vec![0x3fu8; 4 * 4 * 2];
        let mut g1_blob = Vec::new();
        let q_w_off = push_slab_256(&mut g1_blob, &q_fp8);
        let q_s_off = push_slab_256(&mut g1_blob, &q_scale);
        let k_off = push_slab_256(&mut g1_blob, &k_bf16);
        let g1_blob = finish_slab_256(g1_blob);
        let g1_obj = store.put_bytes(&g1_blob).unwrap();

        // Group GROUP_STAGE_ONLY_BASE (StageOnly AdaLN): adaln.weight [4, 4] BF16.
        let adaln_bytes = vec![0x11u8; 4 * 4 * 2];
        let g_stage_blob = finish_slab_256(adaln_bytes.clone());
        let g_stage_obj = store.put_bytes(&g_stage_blob).unwrap();

        // text_encoder group 0: te_proj.weight [4, 4] BF16.
        let te_bytes = vec![0x22u8; 4 * 4 * 2];
        let te_blob = finish_slab_256(te_bytes);
        let te_obj = store.put_bytes(&te_blob).unwrap();

        let extra_asset = store.put_bytes(br#"{"keep":true}"#).unwrap();
        let tok_asset = store.put_bytes(br#"{"vocab":{}}"#).unwrap();

        let mut tf_cfg = Config::new();
        tf_cfg.insert("num_layers".into(), serde_json::json!(1));
        tf_cfg.insert("hidden_size".into(), serde_json::json!(4));

        let tf_v2 = ComponentV2 {
            component: Component {
                name: "transformer".into(),
                class: ClassRef::default(),
                config: tf_cfg,
                tensors: vec![
                    Tensor {
                        key: "img_in.weight".into(),
                        dtype: Dtype::BF16,
                        shape: vec![4, 4],
                        body: Body::Data(Location {
                            chunk: 0,
                            offset: img_in_off,
                            length: img_in_bytes.len() as u64,
                        }),
                    },
                    Tensor {
                        key: "norm.weight".into(),
                        dtype: Dtype::BF16,
                        shape: vec![4],
                        body: Body::Data(Location {
                            chunk: 0,
                            offset: norm_off,
                            length: norm_bytes.len() as u64,
                        }),
                    },
                    Tensor {
                        key: "blocks.0.to_q.weight".into(),
                        dtype: Dtype::BF16,
                        shape: vec![4, 4],
                        body: Body::Encoded {
                            encoding: Encoding::fp8_rowwise(),
                            parts: vec![
                                Part {
                                    role: "weight".into(),
                                    dtype: Dtype::F8_E4M3,
                                    shape: vec![4, 4],
                                    chunk: 1,
                                    offset: q_w_off,
                                    length: q_fp8.len() as u64,
                                },
                                Part {
                                    role: "scale".into(),
                                    dtype: Dtype::F32,
                                    shape: vec![4],
                                    chunk: 1,
                                    offset: q_s_off,
                                    length: q_scale.len() as u64,
                                },
                            ],
                        },
                    },
                    Tensor {
                        key: "blocks.0.to_k.weight".into(),
                        dtype: Dtype::BF16,
                        shape: vec![4, 4],
                        body: Body::Data(Location {
                            chunk: 1,
                            offset: k_off,
                            length: k_bf16.len() as u64,
                        }),
                    },
                    Tensor {
                        key: "adaln.weight".into(),
                        dtype: Dtype::BF16,
                        shape: vec![4, 4],
                        body: Body::Data(Location {
                            chunk: 2,
                            offset: 0,
                            length: adaln_bytes.len() as u64,
                        }),
                    },
                ],
                assets: BTreeMap::from([("extra.json".into(), extra_asset)]),
                config_file: Some("transformer_config.json".into()),
            },
            arch: "cozy.minimax_h3.dit/1".into(),
            groups: BTreeMap::from([
                (
                    GROUP_PINNED_SHARED,
                    GroupMeta {
                        kind: GroupKind::PinnedShared,
                        aligned_bytes: g0_obj.length,
                    },
                ),
                (
                    1,
                    GroupMeta {
                        kind: GroupKind::StreamedBlock { index: 0 },
                        aligned_bytes: g1_obj.length,
                    },
                ),
                (
                    GROUP_STAGE_ONLY_BASE,
                    GroupMeta {
                        kind: GroupKind::StageOnly,
                        aligned_bytes: g_stage_obj.length,
                    },
                ),
            ]),
            tensor_groups: vec![
                GROUP_PINNED_SHARED,
                GROUP_PINNED_SHARED,
                1,
                1,
                GROUP_STAGE_ONLY_BASE,
            ],
        };

        let te_v2 = ComponentV2 {
            component: Component {
                name: "text_encoder".into(),
                class: ClassRef::default(),
                config: Config::new(),
                tensors: vec![Tensor {
                    key: "te_proj.weight".into(),
                    dtype: Dtype::BF16,
                    shape: vec![4, 4],
                    body: Body::Data(Location {
                        chunk: 3,
                        offset: 0,
                        length: 4 * 4 * 2,
                    }),
                }],
                ..Component::default()
            },
            arch: "cozy.qwen3.lm/1".into(),
            groups: BTreeMap::from([(
                GROUP_PINNED_SHARED,
                GroupMeta {
                    kind: GroupKind::PinnedShared,
                    aligned_bytes: te_obj.length,
                },
            )]),
            tensor_groups: vec![GROUP_PINNED_SHARED],
        };

        let tok_v2 = ComponentV2 {
            component: Component {
                name: "tokenizer".into(),
                class: ClassRef::default(),
                config: Config::new(),
                tensors: vec![],
                assets: BTreeMap::from([("tokenizer.json".into(), tok_asset)]),
                config_file: None,
            },
            arch: "cozy.tokenizer/1".into(),
            groups: BTreeMap::new(),
            tensor_groups: vec![],
        };

        let base_hdr = Header::new_v2(
            vec![g0_obj, g1_obj, g_stage_obj, te_obj],
            None,
            vec![tf_v2, te_v2, tok_v2],
            Metadata::new(),
        )
        .unwrap();
        let base_ref = store.put_bytes(&base_hdr.to_cbor().unwrap()).unwrap();
        (base_ref, img_in_bytes, k_bf16)
    }

    #[test]
    fn compose_v2_lora_onto_v2_base_preserves_v2_metadata_and_roundtrips_cbor() {
        use tensorfs::format::{HeaderVersion, GROUP_PINNED_SHARED};

        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
        let (base_ref, img_in_bytes, _k_bf16) = make_v2_base(&store);

        // v2 LoRA chunk 0 (group 0): `.alpha` at offset 0 (NOT grafted) -> first grafted tensor
        // `img_in.lora_A.weight` sits at 256B intra-slab offset 256 (not 4 KiB)!
        let alpha_bytes = 4.0f32.to_le_bytes().to_vec();
        let img_a_bytes: Vec<u8> = (0u16..8).flat_map(|i| (0x3c00u16 + i).to_le_bytes()).collect();
        let img_b_bytes: Vec<u8> = (0u16..8).flat_map(|i| (0x3d00u16 + i).to_le_bytes()).collect();
        let mut l0_blob = Vec::new();
        let alpha_off = push_slab_256(&mut l0_blob, &alpha_bytes);
        let img_a_off = push_slab_256(&mut l0_blob, &img_a_bytes);
        let img_b_off = push_slab_256(&mut l0_blob, &img_b_bytes);
        let l0_obj = store.put_bytes(&finish_slab_256(l0_blob)).unwrap();

        // v2 LoRA chunk 1 (group 1): store lora_B BEFORE lora_A in physical bytes to verify
        // by_reference_v2 sorts grafted tensors monotonically by (chunk, offset).
        let q_b_bytes: Vec<u8> = (0u16..8).flat_map(|i| (0x3e00u16 + i).to_le_bytes()).collect();
        let q_a_bytes: Vec<u8> = (0u16..8).flat_map(|i| (0x3e80u16 + i).to_le_bytes()).collect();
        let mut l1_blob = Vec::new();
        let q_b_off = push_slab_256(&mut l1_blob, &q_b_bytes);
        let q_a_off = push_slab_256(&mut l1_blob, &q_a_bytes);
        let l1_obj = store.put_bytes(&finish_slab_256(l1_blob)).unwrap();

        let adapter_v2 = ComponentV2 {
            component: Component {
                name: "transformer".into(),
                class: ClassRef::default(),
                config: Config::new(),
                tensors: vec![
                    Tensor {
                        key: "img_in.alpha".into(),
                        dtype: Dtype::F32,
                        shape: vec![1],
                        body: Body::Data(Location {
                            chunk: 0,
                            offset: alpha_off,
                            length: alpha_bytes.len() as u64,
                        }),
                    },
                    Tensor {
                        key: "img_in.lora_A.weight".into(),
                        dtype: Dtype::BF16,
                        shape: vec![2, 4],
                        body: Body::Data(Location {
                            chunk: 0,
                            offset: img_a_off,
                            length: img_a_bytes.len() as u64,
                        }),
                    },
                    Tensor {
                        key: "img_in.lora_B.weight".into(),
                        dtype: Dtype::BF16,
                        shape: vec![4, 2],
                        body: Body::Data(Location {
                            chunk: 0,
                            offset: img_b_off,
                            length: img_b_bytes.len() as u64,
                        }),
                    },
                    Tensor {
                        key: "blocks.0.to_q.lora_B.weight".into(),
                        dtype: Dtype::BF16,
                        shape: vec![4, 2],
                        body: Body::Data(Location {
                            chunk: 1,
                            offset: q_b_off,
                            length: q_b_bytes.len() as u64,
                        }),
                    },
                    Tensor {
                        key: "blocks.0.to_q.lora_A.weight".into(),
                        dtype: Dtype::BF16,
                        shape: vec![2, 4],
                        body: Body::Data(Location {
                            chunk: 1,
                            offset: q_a_off,
                            length: q_a_bytes.len() as u64,
                        }),
                    },
                ],
                ..Component::default()
            },
            arch: "cozy.lora/1".into(),
            groups: BTreeMap::from([
                (
                    GROUP_PINNED_SHARED,
                    GroupMeta {
                        kind: GroupKind::PinnedShared,
                        aligned_bytes: l0_obj.length,
                    },
                ),
                (
                    1,
                    GroupMeta {
                        kind: GroupKind::StreamedBlock { index: 0 },
                        aligned_bytes: l1_obj.length,
                    },
                ),
            ]),
            tensor_groups: vec![GROUP_PINNED_SHARED, GROUP_PINNED_SHARED, GROUP_PINNED_SHARED, 1, 1],
        };
        let adapter_hdr = Header::new_v2(
            vec![l0_obj.clone(), l1_obj.clone()],
            None,
            vec![adapter_v2],
            Metadata::new(),
        )
        .unwrap();
        let adapter_ref = store.put_bytes(&adapter_hdr.to_cbor().unwrap()).unwrap();

        let selected = [Selection {
            checkpoint: adapter_ref,
            component: String::new(),
            source_component: String::new(),
            strength: 1.0,
            runs: vec!["transformer".into()],
        }];
        let composed = compose(&store, &base_ref, &selected)
        .expect("composing cozytensors/2 LoRA onto cozytensors/2 base must succeed");

        let hdr = composed.checkpoint.header();
        assert!(hdr.is_v2());
        assert_eq!(hdr.version(), HeaderVersion::V2);
        assert_eq!(hdr.format_tag(), tensorfs::format::HEADER_FORMAT_V2);

        // All base component arches, configs, config_files, and assets preserved.
        assert_eq!(hdr.component_arch("transformer"), Some("cozy.minimax_h3.dit/1"));
        assert_eq!(hdr.component_arch("text_encoder"), Some("cozy.qwen3.lm/1"));
        assert_eq!(hdr.component_arch("tokenizer"), Some("cozy.tokenizer/1"));
        let tf = hdr.component("transformer").unwrap();
        assert_eq!(tf.config_file.as_deref(), Some("transformer_config.json"));
        assert_eq!(tf.config.get("num_layers"), Some(&serde_json::json!(1)));
        assert!(tf.assets.contains_key("extra.json"));
        assert!(tf.assets.contains_key(GRAPH_FILE));
        assert!(hdr.component_groups("tokenizer").unwrap().is_empty());

        // Renamed and untouched base tensors keep their exact original group_ids.
        assert_eq!(hdr.tensor_group_id("transformer", "img_in.base_layer.weight"), Some(GROUP_PINNED_SHARED));
        assert_eq!(hdr.tensor_group_id("transformer", "norm.weight"), Some(GROUP_PINNED_SHARED));
        assert_eq!(hdr.tensor_group_id("transformer", "blocks.0.to_q.base_layer.weight"), Some(1));
        assert_eq!(hdr.tensor_group_id("transformer", "blocks.0.to_k.weight"), Some(1));
        assert_eq!(hdr.tensor_group_id("transformer", "adaln.weight"), Some(GROUP_STAGE_ONLY_BASE));

        // Grafted LoRA tensors live in a dedicated StageOnly group in GROUP_ADAPTER_STAGE_BASE..
        let lora_gid = hdr.tensor_group_id("transformer", "img_in.lora_A.adapter_0.weight").unwrap();
        assert!(lora_gid >= GROUP_ADAPTER_STAGE_BASE);
        assert_eq!(hdr.tensor_group_id("transformer", "img_in.lora_B.adapter_0.weight"), Some(lora_gid));
        assert_eq!(hdr.tensor_group_id("transformer", "blocks.0.to_q.lora_A.adapter_0.weight"), Some(lora_gid));
        assert_eq!(hdr.tensor_group_id("transformer", "blocks.0.to_q.lora_B.adapter_0.weight"), Some(lora_gid));
        let tf_groups = hdr.component_groups("transformer").unwrap();
        assert_eq!(
            tf_groups.get(&lora_gid),
            Some(&GroupMeta {
                kind: GroupKind::StageOnly,
                aligned_bytes: l0_obj.length + l1_obj.length,
            })
        );

        // CBOR roundtrip is bit-exact and re-validates strictly under Header::new_v2.
        let cbor = hdr.to_cbor().unwrap();
        let decoded = Header::from_cbor(&cbor).unwrap();
        assert_eq!(&decoded, hdr);

        // Data reads return exact original base and LoRA bytes.
        assert_eq!(composed.checkpoint.read("transformer", "img_in.base_layer.weight").unwrap(), img_in_bytes);
        assert_eq!(composed.checkpoint.read("transformer", "img_in.lora_A.adapter_0.weight").unwrap(), img_a_bytes);
        assert_eq!(composed.checkpoint.read("transformer", "blocks.0.to_q.lora_B.adapter_0.weight").unwrap(), q_b_bytes);

        // Onto a cozytensors/1 base it doesn't go. A run of one is refused before, and reads what to do about it.
        let tensor = |key: &str, chunk| Tensor {
            key: key.into(),
            dtype: Dtype::BF16,
            shape: vec![4, 4],
            body: Body::Data(Location { chunk, offset: 0, length: 32 }),
        };
        let chunk = store.put_bytes(&[0; 4096]).unwrap();
        let old = Component {
            name: "transformer".into(),
            tensors: vec![tensor("img_in.weight", 0), tensor("blocks.0.to_q.weight", 1)],
            ..Component::default()
        };
        let old = Header::new(vec![chunk.clone(), chunk], None, vec![old], Metadata::from([("source".into(), "hf://org/base@0123".into())])).unwrap();
        let base = store.put_bytes(&old.to_cbor().unwrap()).unwrap();
        assert_eq!(compose(&store, &base, &selected).err().unwrap().to_string(), tensorfs::format::V2_REQUIRED_ERROR);
        let says = |model| crate::published::outdated(&old, &base.id(), model);
        assert_eq!(
            says("local/mine"),
            "local/mine was imported by an earlier version of Cozy. Import it again, then run this again: cozy model install hf://org/base@0123 local/mine"
        );
        assert_eq!(
            says("local/source-0123"),
            "hf://org/base@0123 is in the format of an earlier version of Cozy. Run this again with its source. If that is a .cozytensors file, use what the file was made from."
        );
        assert_eq!(
            says("org/base"),
            "This copy of org/base is from before its conversion on the Hub. Choose org/base again, by its name. If you read this again then, it's still being converted, and this works once that's done."
        );
    }

    #[test]
    fn compose_v1_lora_onto_v2_base_produces_valid_v2_header() {
        use tensorfs::format::GROUP_PINNED_SHARED;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
        let (base_ref, img_in_bytes, _) = make_v2_base(&store);

        // Legacy cozytensors/1 LoRA with an unpadded chunk length (8320, not divisible by 256)
        // plus PDD heads & pdd_config.json.
        let a_bytes = vec![0x40u8; 2 * 4 * 2];
        let b_bytes = vec![0x41u8; 4 * 2 * 2];
        let heads_bytes = vec![0x42u8; 4 * 4 * 4 * 2];
        let pdd_cfg = br#"{"pdd_num_steps":4,"pdd_block_size":1,"pdd_sigmas":[1.0,0.75,0.5,0.25,0.0]}"#;
        let mut lora_blob = Vec::new();
        let mut push_4k = |bytes: &[u8]| -> u64 {
            let rem = lora_blob.len() % 4096;
            if rem != 0 {
                lora_blob.resize(lora_blob.len() + (4096 - rem), 0);
            }
            let off = lora_blob.len() as u64;
            lora_blob.extend_from_slice(bytes);
            off
        };
        let a_off = push_4k(&a_bytes);
        let b_off = push_4k(&b_bytes);
        let h_off = push_4k(&heads_bytes);
        assert_ne!(lora_blob.len() as u64 % SLAB_ALIGN, 0, "fixture must exercise unpadded v1 tail");
        let lora_obj = store.put_bytes(&lora_blob).unwrap();
        let pdd_asset = store.put_bytes(pdd_cfg).unwrap();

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
            assets: BTreeMap::from([("pdd_config.json".into(), pdd_asset)]),
            ..Component::default()
        };
        let adapter_hdr = Header::new(vec![lora_obj.clone()], None, vec![adapter_comp], Metadata::new()).unwrap();
        assert!(!adapter_hdr.is_v2());
        let adapter_ref = store.put_bytes(&adapter_hdr.to_cbor().unwrap()).unwrap();

        let composed = compose(
            &store,
            &base_ref,
            &[Selection {
                checkpoint: adapter_ref,
                component: String::new(),
                source_component: String::new(),
                strength: 0.75,
                runs: vec!["transformer".into()],
            }],
        )
        .expect("composing cozytensors/1 LoRA onto cozytensors/2 base must produce valid cozytensors/2 view");

        let hdr = composed.checkpoint.header();
        assert!(hdr.is_v2());
        assert_eq!(hdr.component_arch("transformer"), Some("cozy.minimax_h3.dit/1"));
        assert_eq!(hdr.tensor_group_id("transformer", "img_in.base_layer.weight"), Some(GROUP_PINNED_SHARED));
        let lora_gid = hdr.tensor_group_id("transformer", "img_in.lora_A.adapter_0.weight").unwrap();
        assert_eq!(hdr.tensor_group_id("transformer", "proj_out.heads"), Some(lora_gid));
        let meta = hdr.component_groups("transformer").unwrap()[&lora_gid];
        assert_eq!(meta.kind, GroupKind::StageOnly);
        assert_eq!(meta.aligned_bytes, lora_obj.length.next_multiple_of(SLAB_ALIGN));

        // CBOR roundtrip + reads.
        let decoded = Header::from_cbor(&hdr.to_cbor().unwrap()).unwrap();
        assert_eq!(&decoded, hdr);
        assert_eq!(composed.checkpoint.read("transformer", "img_in.base_layer.weight").unwrap(), img_in_bytes);
        assert_eq!(composed.checkpoint.read("transformer", "proj_out.heads").unwrap(), heads_bytes);
        assert!(hdr.component("transformer").unwrap().assets.contains_key("pdd_config.json"));
    }

    #[test]
    fn compose_multi_component_and_stacked_loras_onto_v2_base_keeps_groups_disjoint() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
        let (base_ref, _, _) = make_v2_base(&store);

        // One single-chunk v1 LoRA adapting BOTH `transformer` and `text_encoder`, applied twice!
        let a_bytes = vec![0x38u8; 2 * 4 * 2];
        let b_bytes = vec![0x39u8; 4 * 2 * 2];
        let mut blob = Vec::new();
        let mut push_4k = |bytes: &[u8]| -> u64 {
            let rem = blob.len() % 4096;
            if rem != 0 {
                blob.resize(blob.len() + (4096 - rem), 0);
            }
            let off = blob.len() as u64;
            blob.extend_from_slice(bytes);
            off
        };
        let tf_a = push_4k(&a_bytes);
        let tf_b = push_4k(&b_bytes);
        let te_a = push_4k(&a_bytes);
        let te_b = push_4k(&b_bytes);
        let lora_obj = store.put_bytes(&blob).unwrap();

        let adapter_hdr = Header::new(
            vec![lora_obj],
            None,
            vec![
                Component {
                    name: "transformer".into(),
                    tensors: vec![
                        Tensor {
                            key: "img_in.lora_A.weight".into(),
                            dtype: Dtype::BF16,
                            shape: vec![2, 4],
                            body: Body::Data(Location { chunk: 0, offset: tf_a, length: a_bytes.len() as u64 }),
                        },
                        Tensor {
                            key: "img_in.lora_B.weight".into(),
                            dtype: Dtype::BF16,
                            shape: vec![4, 2],
                            body: Body::Data(Location { chunk: 0, offset: tf_b, length: b_bytes.len() as u64 }),
                        },
                    ],
                    ..Component::default()
                },
                Component {
                    name: "text_encoder".into(),
                    tensors: vec![
                        Tensor {
                            key: "te_proj.lora_A.weight".into(),
                            dtype: Dtype::BF16,
                            shape: vec![2, 4],
                            body: Body::Data(Location { chunk: 0, offset: te_a, length: a_bytes.len() as u64 }),
                        },
                        Tensor {
                            key: "te_proj.lora_B.weight".into(),
                            dtype: Dtype::BF16,
                            shape: vec![4, 2],
                            body: Body::Data(Location { chunk: 0, offset: te_b, length: b_bytes.len() as u64 }),
                        },
                    ],
                    ..Component::default()
                },
            ],
            Metadata::new(),
        )
        .unwrap();
        let adapter_ref = store.put_bytes(&adapter_hdr.to_cbor().unwrap()).unwrap();

        let composed = compose(
            &store,
            &base_ref,
            &[
                Selection {
                    checkpoint: adapter_ref.clone(),
                    component: String::new(),
                    source_component: String::new(),
                    strength: 0.5,
                    runs: vec![],
                },
                Selection {
                    checkpoint: adapter_ref,
                    component: "transformer".into(),
                    source_component: "transformer".into(),
                    strength: 0.25,
                    runs: vec![],
                },
            ],
        )
        .expect("stacked multi-component LoRA composition over v2 base must succeed");

        let hdr = composed.checkpoint.header();
        assert!(hdr.is_v2());
        let g0 = hdr.tensor_group_id("transformer", "img_in.lora_A.adapter_0.weight").unwrap();
        let g1 = hdr.tensor_group_id("transformer", "img_in.lora_A.adapter_2.weight").unwrap();
        assert_ne!(g0, g1, "stacked selections must occupy distinct StageOnly groups");
        let te_g = hdr.tensor_group_id("text_encoder", "te_proj.lora_A.adapter_1.weight").unwrap();
        assert!(te_g >= GROUP_ADAPTER_STAGE_BASE);
        assert_eq!(&Header::from_cbor(&hdr.to_cbor().unwrap()).unwrap(), hdr);
    }

    /// A part of a LoRA is as strong as its source makes it: its own α over its rank, else the one α for all over its rank, else 1
    /// (tfs-329). Read alike from the source imported, a `cozytensors/1` file and that file migrated, all on one model at once.
    #[test]
    fn each_part_of_a_lora_keeps_the_strength_its_source_gives_it() {
        use serde_json::{json, Value};

        type Tensors = Vec<(String, Vec<u64>, f32)>;
        const PARTS: [(&str, u64); 3] = [("img_in", 2), ("blocks.0.to_q", 4), ("blocks.0.to_k", 1)];
        let lora = |alphas: [Option<f32>; 3]| -> Tensors {
            (PARTS.iter().zip(alphas))
                .flat_map(|((part, rank), alpha)| {
                    let a = (format!("{part}.lora_A.weight"), vec![*rank, 4], 0.5);
                    let b = (format!("{part}.lora_B.weight"), vec![4, *rank], 0.5);
                    [Some(a), Some(b), alpha.map(|alpha| (format!("{part}.alpha"), vec![], alpha))].into_iter().flatten()
                })
                .collect()
        };
        let mut dora = lora([None; 3]);
        dora.extend(PARTS.map(|(part, _)| (format!("{part}.lora_magnitude_vector"), vec![4], 1.0)));
        // A factor that is whole has no rank, so its α says nothing.
        let mut lokr: Tensors = vec![("img_in.alpha".into(), vec![], 8.0), ("blocks.0.to_q.alpha".into(), vec![], 1.0)];
        for (part, factors) in [("img_in", &["w1", "w2"][..]), ("blocks.0.to_q", &["w1", "w2_a", "w2_b"]), ("blocks.0.to_k", &["w1", "w2_a", "w2_b"])] {
            lokr.extend(factors.iter().map(|f| (format!("{part}.lokr_{f}"), vec![2, 2], 0.5)));
        }
        let ranks = json!({"blocks.0.to_q": 4, "blocks.0.to_k": 1});
        let root = 2f64.sqrt();
        let rows: Vec<(&str, Value, Tensors, [f64; 3])> = vec![
            ("no α", Value::Null, lora([None; 3]), [1.0, 1.0, 1.0]),
            ("no α in PEFT's config", json!({"r": 2, "rank_pattern": ranks}), lora([None; 3]), [1.0, 1.0, 1.0]),
            ("one α", json!({"r": 2, "lora_alpha": 4}), lora([None; 3]), [2.0, 1.0, 4.0]),
            ("one α and a pattern", json!({"r": 2, "lora_alpha": 4, "alpha_pattern": {"blocks.0.to_q": 2}}), lora([None; 3]), [2.0, 0.5, 4.0]),
            ("a pattern", json!({"r": 2, "alpha_pattern": {"blocks.0.to_q": 2}}), lora([None; 3]), [1.0, 0.5, 1.0]),
            ("rsLoRA", json!({"r": 2, "lora_alpha": 4, "use_rslora": true}), lora([None; 3]), [2.0 * root, 2.0, 4.0]),
            ("an α each", Value::Null, lora([Some(1.0), Some(2.0), Some(3.0)]), [0.5, 0.5, 3.0]),
            ("an α on one", Value::Null, lora([Some(1.0), None, None]), [0.5, 1.0, 1.0]),
            ("an α on one, none in PEFT's config", json!({"r": 2}), lora([Some(1.0), None, None]), [0.5, 1.0, 1.0]),
            ("an α on one, and one for the others", json!({"r": 2, "lora_alpha": 4}), lora([Some(1.0), None, None]), [0.5, 1.0, 4.0]),
            ("DoRA", Value::Null, dora, [1.0, 1.0, 1.0]),
            ("LoKr", Value::Null, lokr, [1.0, 0.5, 1.0]),
        ];

        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path().join("store")).unwrap();
        let (base, _, _) = make_v2_base(&store);
        let mut read = Vec::new();
        for (n, (what, config, tensors, wanted)) in rows.into_iter().enumerate() {
            let source = dir.path().join(n.to_string());
            std::fs::create_dir(&source).unwrap();
            let (mut head, mut data, mut blob, mut held) = (serde_json::Map::new(), vec![], vec![], vec![]);
            for (key, shape, value) in &tensors {
                let bytes = value.to_le_bytes().repeat(shape.iter().product::<u64>() as usize);
                head.insert(key.clone(), json!({"dtype": "F32", "shape": shape, "data_offsets": [data.len(), data.len() + bytes.len()]}));
                blob.resize(blob.len().next_multiple_of(4096), 0);
                let at = Location { chunk: 0, offset: blob.len() as u64, length: bytes.len() as u64 };
                held.push(Tensor { key: key.clone(), dtype: Dtype::F32, shape: shape.clone(), body: Body::Data(at) });
                data.extend_from_slice(&bytes);
                blob.extend(bytes);
            }
            let head = Value::from(head).to_string();
            std::fs::write(source.join("adapter_model.safetensors"), [&(head.len() as u64).to_le_bytes()[..], head.as_bytes(), &data].concat()).unwrap();
            if !config.is_null() {
                std::fs::write(source.join("adapter_config.json"), config.to_string()).unwrap();
            }
            let request = tensorfs_tools::import::Request {
                sources: &[source.display().to_string()],
                // A LoKr in its base's own names, which no table converts.
                converter: (what == "LoKr").then_some("as-is"),
                source_variant: None,
                trained_on: None,
                to_run: false,
                archs: &Default::default(),
                access: &Default::default(),
                tmp: &dir.path().join("tmp"),
                progress: &|_, _, _| {},
                stop: None,
            };
            read.push((format!("{what}, imported"), wanted, tensorfs_tools::import::into_store(&store, &request, None).unwrap().0));
            // An import has always folded these, so no `cozytensors/1` file has them.
            if ["alpha_pattern", "use_rslora"].iter().any(|field| config.get(field).is_some()) {
                continue;
            }
            let config = config.as_object().cloned().unwrap_or_default();
            let component = Component { name: "transformer".into(), config, tensors: held, ..Component::default() };
            let old = Header::new(vec![store.put_bytes(&blob).unwrap()], None, vec![component], Metadata::new()).unwrap();
            let old = store.put_bytes(&old.to_cbor().unwrap()).unwrap();
            let new = tensorfs_tools::migrate_v2::migrate_checkpoint(&store.checkpoint(&old).unwrap(), &store, &Default::default()).unwrap();
            read.push((format!("{what}, cozytensors/1"), wanted, old));
            read.push((format!("{what}, migrated"), wanted, new.output_header.unwrap()));
        }

        let on = |checkpoint: &ObjectRef| Selection {
            checkpoint: checkpoint.clone(),
            component: "transformer".into(),
            source_component: String::new(),
            strength: 1.0,
            runs: vec![],
        };
        let composed = compose(&store, &base, &read.iter().map(|(_, _, lora)| on(lora)).collect::<Vec<_>>()).unwrap();
        let graph: Value = serde_json::from_slice(&composed.checkpoint.asset("transformer", GRAPH_FILE).unwrap()).unwrap();
        let mut wrong = String::new();
        for (n, (what, wanted, _)) in read.iter().enumerate() {
            let got = PARTS.map(|(part, _)| {
                let mut layers = graph["layers"].as_array().unwrap().iter();
                let layer = layers.find(|l| l["adapter"] == format!("adapter_{n}") && l["target"] == part);
                layer.map_or(f64::NAN, |l| l["alpha"].as_f64().unwrap() / l["rank"].as_f64().unwrap())
            });
            if !got.iter().zip(wanted).all(|(got, wanted)| (got - wanted).abs() < 1e-6) {
                wrong += &format!("\n{what}: {got:?}, not {wanted:?}");
            }
        }
        assert!(wrong.is_empty(), "{wrong}");
    }

    #[test]
    fn compose_v2_lora_onto_v2_base_preserves_ggml_row_tail_spill_chunk() {
        use tensorfs::format::{Encoding, Part, GROUP_PINNED_SHARED};
        use tensorfs::GgmlQuant;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();

        // Base group 0 (PinnedShared): img_in.weight [4, 4] BF16.
        let img_bytes = vec![0x3fu8; 4 * 4 * 2];
        let g0_obj = store.put_bytes(&finish_slab_256(img_bytes)).unwrap();

        // Base group 1 (StreamedBlock 0): BF16 tensor @ 0 + GGML Q8_0 [2, 256] @ 256 whose
        // 544-byte `blocks` payload fills chunk 1 to byte 800, spilling its 272-byte 512-elem
        // zeroed row tail into dedicated chunk 2 (480 zero bytes; 800 + 480 = 1280, % 256 == 0).
        let mut c1 = vec![0u8; 800];
        c1[..32].fill(0x3f);
        c1[256..800].fill(0x55);
        let c1_obj = store.put_bytes(&c1).unwrap();
        let c2_tail_obj = store.put_bytes(&vec![0u8; 480]).unwrap();

        let base_comp = ComponentV2 {
            component: Component {
                name: "transformer".into(),
                tensors: vec![
                    Tensor {
                        key: "img_in.weight".into(),
                        dtype: Dtype::BF16,
                        shape: vec![4, 4],
                        body: Body::Data(Location { chunk: 0, offset: 0, length: 32 }),
                    },
                    Tensor {
                        key: "blocks.0.norm.weight".into(),
                        dtype: Dtype::BF16,
                        shape: vec![4, 4],
                        body: Body::Data(Location { chunk: 1, offset: 0, length: 32 }),
                    },
                    Tensor {
                        key: "blocks.0.attn_q.weight".into(),
                        dtype: Dtype::BF16,
                        shape: vec![2, 256],
                        body: Body::Encoded {
                            encoding: Encoding::ggml(GgmlQuant::Q8_0),
                            parts: vec![Part {
                                role: "blocks".into(),
                                dtype: Dtype::U8,
                                shape: vec![2, 8, 34],
                                chunk: 1,
                                offset: 256,
                                length: 544,
                            }],
                        },
                    },
                ],
                ..Component::default()
            },
            arch: "cozy.qwen4.lm/1".into(),
            groups: BTreeMap::from([
                (
                    GROUP_PINNED_SHARED,
                    GroupMeta { kind: GroupKind::PinnedShared, aligned_bytes: g0_obj.length },
                ),
                (
                    1,
                    GroupMeta {
                        kind: GroupKind::StreamedBlock { index: 0 },
                        aligned_bytes: c1_obj.length + c2_tail_obj.length,
                    },
                ),
            ]),
            tensor_groups: vec![GROUP_PINNED_SHARED, 1, 1],
        };
        let base_hdr = Header::new_v2(
            vec![g0_obj, c1_obj, c2_tail_obj.clone()],
            None,
            vec![base_comp],
            Metadata::new(),
        )
        .unwrap();
        let base_ref = store.put_bytes(&base_hdr.to_cbor().unwrap()).unwrap();

        // Simple v2 LoRA adapting img_in.weight.
        let a_bytes = vec![0x3cu8; 2 * 4 * 2];
        let b_bytes = vec![0x3du8; 4 * 2 * 2];
        let mut l_blob = Vec::new();
        let a_off = push_slab_256(&mut l_blob, &a_bytes);
        let b_off = push_slab_256(&mut l_blob, &b_bytes);
        let l_obj = store.put_bytes(&finish_slab_256(l_blob)).unwrap();
        let adapter_hdr = Header::new_v2(
            vec![l_obj.clone()],
            None,
            vec![ComponentV2 {
                component: Component {
                    name: "transformer".into(),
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
                    ],
                    ..Component::default()
                },
                arch: "cozy.lora/1".into(),
                groups: BTreeMap::from([(
                    GROUP_PINNED_SHARED,
                    GroupMeta { kind: GroupKind::PinnedShared, aligned_bytes: l_obj.length },
                )]),
                tensor_groups: vec![GROUP_PINNED_SHARED, GROUP_PINNED_SHARED],
            }],
            Metadata::new(),
        )
        .unwrap();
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
        .expect("compose over v2 base with GGML row-tail spill chunk must retain tail chunk");

        let hdr = composed.checkpoint.header();
        assert!(hdr.is_v2());
        assert!(
            hdr.chunks.contains(&c2_tail_obj),
            "dedicated GGML zeroed row-tail spill chunk must be preserved in composed chunks"
        );
        assert_eq!(&Header::from_cbor(&hdr.to_cbor().unwrap()).unwrap(), hdr);
    }
}

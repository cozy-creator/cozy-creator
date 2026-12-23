//! Model families: the canonical form of each first-party model, as TensorFS knows it.
//!
//! One `tensorfs/families/<name>.json` per family, generated once from its pinned reference by
//! `tensorfs-py/scripts/families.py` and compiled in. Nothing downloads a reference to learn it.
//! A family lists its components' (key, shape) in the reference's order, the stored forms that
//! edit them (H3's curve and AdaLN-pruned DiTs), the converter tables that write it, and, for the
//! tensors a converter permutes, a layout probe ([`probe`]). Ingest verifies a converted source
//! against these and records [`Record`] in the header (`family`); a LoRA records [`Adapter`]s
//! (`adapter`). Neither is ever guessed: unverified, the field is absent.

pub mod parts;
pub(crate) mod probe;

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::format::{Component, Config, Header, Metadata, Value};

macro_rules! family {
    ($name:literal) => {
        include_str!(concat!("../../families/", $name, ".json"))
    };
}

/// The built-in families.
pub(crate) const FAMILIES: &[&str] = &[
    family!("minimax-h3"),
    family!("sdxl"),
    family!("anima"),
    family!("qwen-image-2"),
    family!("krea-2"),
    family!("moss"),
    family!("ideogram-4-6"),
    family!("hy-nomas"),
    family!("flux-2"),
    family!("flux-3-klein"),
    family!("fibo-2"),
    family!("hunyuan-image-3"),
    family!("hidream-o1"),
    family!("ltx-2-5"),
    family!("kandinsky-6"),
    family!("steppe-h3-video"),
];

/// The form a family's reference is in.
pub(crate) const CANONICAL: &str = "canonical";
/// Header metadata: the verified family, [`Record`].
pub(crate) const FAMILY: &str = "family";
/// Header metadata: each LoRA component's base, [`Adapter`], by the LoRA's component name.
pub(crate) const ADAPTER: &str = "adapter";

/// A built-in family, from its `families/<name>.json`: reference, components, forms and probe.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Family {
    pub name: String,
    /// The pinned repository (`hf://org/repo@<commit>`) the components were read from, or Cozy's Hub mirror of a gated one
    /// (`org/name@sha256:<commit>`).
    pub reference: String,
    /// The converter tables whose output is this family's (`h3.native`, `h3.lora`).
    #[serde(default)]
    pub sources: Vec<String>,
    /// Class names (a pipeline's `_class_name`, its denoiser's) that make a source in its own
    /// Diffusers or Transformers layout this family's.
    #[serde(default)]
    pub classes: Vec<String>,
    pub components: BTreeMap<String, Def>,
    #[serde(default)]
    pub forms: BTreeMap<String, Form>,
    #[serde(default)]
    pub probe: Option<probe::Probe>,
    /// The producer fields that declare which component a LoRA was trained on.
    #[serde(default)]
    pub trained_on: Vec<TrainedOn>,
}

/// A canonical component, or a variant (`same_as`) sharing another's keys and shapes.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Def {
    #[serde(default)]
    pub same_as: Option<String>,
    #[serde(default)]
    pub class: Option<String>,
    #[serde(default)]
    pub keys: Vec<(String, Vec<u64>)>,
    /// Keys a stored component may or may not have.
    #[serde(default)]
    pub optional: Vec<String>,
    /// LoRA-only targets, `[path, [out, in]]`: what an adapter may train that no weight is.
    #[serde(default)]
    pub sites: Vec<(String, Vec<u64>)>,
    /// A variant's own pinned checkpoint (`hf://org/repo@<commit>`): a checkpoint pinned to its
    /// repository is this variant (Klein's base DiT, FIBO 2's Edit-Turbo).
    #[serde(default)]
    pub reference: Option<String>,
}

/// A declared edit of one component's canonical keys, or a complete replacement (`keys`).
/// `*` in a key matches any text; a `null` extent any extent.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComponentEdit {
    #[serde(default)]
    pub keys: Option<Vec<(String, Vec<Option<u64>>)>>,
    #[serde(default)]
    pub drop: Vec<String>,
    #[serde(default)]
    pub set: Vec<(String, Vec<Option<u64>>)>,
    #[serde(default)]
    pub add: Vec<(String, Vec<Option<u64>>)>,
}

/// A stored form: a declared edit of some components' canonical keys. `*` in a key matches any
/// text; a `null` extent any extent.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Form {
    #[serde(default)]
    pub components: Vec<String>,
    #[serde(default)]
    pub drop: Vec<String>,
    #[serde(default)]
    pub set: Vec<(String, Vec<Option<u64>>)>,
    #[serde(default)]
    pub add: Vec<(String, Vec<Option<u64>>)>,
    /// Per-component edits or replacements, keyed by component name (or its canonical root).
    #[serde(default)]
    pub edits: BTreeMap<String, ComponentEdit>,
}

/// A producer's `__metadata__` field whose value names the component a LoRA was trained on.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainedOn {
    pub producer: String,
    pub field: String,
    pub values: BTreeMap<String, String>,
}

/// Every built-in family, parsed once.
pub fn families() -> &'static [Family] {
    static PARSED: std::sync::OnceLock<Vec<Family>> = std::sync::OnceLock::new();
    PARSED.get_or_init(|| {
        FAMILIES
            .iter()
            .map(|text| serde_json::from_str(text).expect("a built-in family"))
            .collect()
    })
}

/// The built-in families' digest: an import is also what these families verify it as.
pub fn families_digest() -> &'static str {
    static DIGEST: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    DIGEST.get_or_init(|| crate::sha256::hex_digest(FAMILIES.join("\0").as_bytes()))
}

/// What [`Facts`] are read under: the families and what [`parts`] counts. A reader keeping facts reads them again when it changes.
pub fn facts_digest() -> &'static str {
    static DIGEST: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    DIGEST.get_or_init(|| crate::sha256::hex_digest(format!("{}\0parts 3", families_digest()).as_bytes()))
}

/// Header metadata: the pinned source (mirrors `import::SOURCE`).
const HEADER_SOURCE: &str = "source";

/// Canonicalize a catalog runtime family slug (`flux2`, `flux3-klein`, `krea2`, `ltx25`, `moss-image`)
/// to its canonical TensorFS / Hub family name (`flux-2`, `flux-3-klein`, `krea-2`, `ltx-2-5`, `moss`).
pub fn canonical_name(name: &str) -> &str {
    match name {
        "flux2" => "flux-2",
        "flux3-klein" => "flux-3-klein",
        "krea2" => "krea-2",
        "ltx25" => "ltx-2-5",
        "moss-image" => "moss",
        other => other,
    }
}

/// Whether two family slugs refer to the same canonical family across `cozy-model-catalog`
/// and `tensorfs-tools`.
pub fn same_family(a: &str, b: &str) -> bool {
    canonical_name(a).eq_ignore_ascii_case(canonical_name(b))
}

/// Look up a built-in [`Family`] by either its canonical TensorFS name or its catalog runtime slug.
pub(crate) fn named(name: &str) -> Option<&'static Family> {
    let canonical = canonical_name(name);
    families().iter().find(|f| f.name == canonical)
}

/// The family a converter table writes.
#[cfg(feature = "import")]
pub(crate) fn of_table(table: &str) -> Option<&'static Family> {
    families().iter().find(|f| f.sources.iter().any(|s| s == table))
}

/// Every family `classes` name, in their order, once: a class can name several (Qwen3-VL's is HiDream O1's, and
/// FLUX.3's and FIBO 2's text encoder's), and the keys say which.
pub(crate) fn of_classes<'a>(classes: impl IntoIterator<Item = &'a str>) -> Vec<&'static Family> {
    let mut out: Vec<&'static Family> = Vec::new();
    for class in classes {
        for f in families().iter().filter(|f| f.classes.iter().any(|c| c == class)) {
            if !out.iter().any(|o| o.name == f.name) {
                out.push(f);
            }
        }
    }
    out
}

/// Every family whose component of a stored component's name is of its class: what a part stored alone (a VAE, whose class no
/// family's `classes` names) may be.
pub(crate) fn of_parts<'a>(components: impl IntoIterator<Item = (&'a str, &'a str)>) -> Vec<&'static Family> {
    let parts: Vec<(&str, &str)> = components.into_iter().collect();
    let has = |f: &Family, name: &str, class: &str| f.def(name).and_then(|(_, def)| def.class.as_deref()) == Some(class);
    families().iter().filter(|f| parts.iter().any(|(name, class)| has(f, name, class))).collect()
}

/// What a LoRA's tensors end in: its factors, alpha and a DoRA's magnitude.
pub(crate) const FACTORS: [&str; 11] = [
    ".lora_A.weight", ".lora_B.weight", ".alpha", ".lora_magnitude_vector",
    // A LoKr's (`ΔW = kron(W1, W2)`), each factor whole or an `_a @ _b` pair, and the rows a split module's target takes.
    ".lokr_w1", ".lokr_w2", ".lokr_w1_a", ".lokr_w1_b", ".lokr_w2_a", ".lokr_w2_b", ".lokr_rows",
];
/// What a LoRA keeps beside its factors that adapts no base weight: a parallel decoder's per-step
/// output heads (PDD, `qwenimage21.lora`'s `proj_out.heads`), and a whole module it was trained with in
/// place of the base's (a Krea 2 control LoRA's widened image input, `krea2.lora`'s `img_in.modules_to_save`).
pub(crate) const KEPT: [&str; 3] = [".heads", ".modules_to_save.weight", ".modules_to_save.bias"];

/// Whether a key is a LoRA's: a factor, an alpha or a tensor it keeps.
pub(crate) fn lora_key(key: &str) -> bool {
    FACTORS.iter().chain(&KEPT).any(|f| key.ends_with(f))
}

/// A LoRA target's factors' shapes, A and B; a LoKr's, those of the update it makes, `[1, in]` and `[out, 1]`.
pub(crate) type Factors = (Option<Vec<u64>>, Option<Vec<u64>>);

/// A LoRA's targets, by path, from its tensors' keys and shapes.
pub(crate) fn targets_of<'a>(tensors: impl Iterator<Item = (&'a str, &'a [u64])>) -> BTreeMap<&'a str, Factors> {
    let mut targets: BTreeMap<&str, Factors> = BTreeMap::new();
    let mut kron: BTreeMap<&str, BTreeMap<&str, &[u64]>> = BTreeMap::new();
    for (key, shape) in tensors {
        if let Some(path) = key.strip_suffix(".lora_A.weight") {
            targets.entry(path).or_default().0 = Some(shape.to_vec());
        } else if let Some(path) = key.strip_suffix(".lora_B.weight") {
            targets.entry(path).or_default().1 = Some(shape.to_vec());
        } else if let Some((path, factor)) = key.rsplit_once(".lokr_") {
            kron.entry(path).or_default().insert(factor, shape);
        }
    }
    for (path, factors) in kron {
        let dims = |w: &str| match (factors.get(w), factors.get(format!("{w}_a").as_str()), factors.get(format!("{w}_b").as_str())) {
            (Some([rows, cols]), None, None) | (None, Some([rows, _]), Some([_, cols])) => Some((*rows, *cols)),
            _ => None,
        };
        if let (Some((a, b)), Some((c, d))) = (dims("w1"), dims("w2")) {
            let out = factors.get("rows").and_then(|rows| rows.first().copied()).unwrap_or(a * c);
            targets.insert(path, (Some(vec![1, b * d]), Some(vec![out, 1])));
        }
    }
    targets
}

/// A LoRA key in PEFT's spelling, or `None` for a key that is no LoRA factor, alpha or DoRA
/// magnitude: kohya's `<m>.lora_down[.weight]` and `.lora_up[.weight]` are `<m>.lora_A.weight` and
/// `.lora_B.weight`, its `dora_scale` `<m>.lora_magnitude_vector`, PEFT's adapter name goes
/// (`<m>.lora_A.default.weight`), and so does `base_model.model.`.
pub(crate) fn peft_key(key: &str) -> Option<String> {
    peft_parts(key).map(|(module, suffix, _)| format!("{module}{suffix}"))
}

/// The module, canonical suffix and any explicit adapter name.
pub(crate) fn peft_parts(key: &str) -> Option<(&str, &'static str, Option<&str>)> {
    const PEFT_PREFIX: &str = "base_model.model.";
    const A: &str = ".lora_A.weight";
    const B: &str = ".lora_B.weight";
    const ALPHA: &str = ".alpha";
    const MAGNITUDE: &str = ".lora_magnitude_vector";

    let key = key.strip_prefix(PEFT_PREFIX).unwrap_or(key);
    if let Some(m) = key.strip_suffix(ALPHA) {
        return Some((m, ALPHA, None));
    }
    let weight = key.strip_suffix(".weight");
    let named = weight.and_then(|k| k.rsplit_once('.')).filter(|(_, name)| !name.is_empty());
    for (from, to) in [
        (MAGNITUDE, MAGNITUDE),
        (".dora_scale", MAGNITUDE),
        (".lora_down", A),
        (".lora_up", B),
        (".lora_A", A),
        (".lora_B", B),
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

/// Whether `key` lies in module `name`: its path, or its last segments (as PEFT matches `modules_to_save`).
pub(crate) fn within(key: &str, name: &str) -> bool {
    !name.is_empty()
        && (key.match_indices(name))
            .any(|(at, _)| (at == 0 || key[..at].ends_with('.')) && key[at + name.len()..].starts_with('.'))
}

/// Whether `key` lies in a whole module `config`'s `modules_to_save` names, which the adapter carries.
pub(crate) fn saved(key: &str, config: &Config) -> bool {
    let names = config.get("modules_to_save").and_then(serde_json::Value::as_array).into_iter().flatten();
    names.filter_map(serde_json::Value::as_str).any(|name| within(key, name))
}

/// Each LoRA component of `header` with no `adapter` record, and the component of family `family` its factors fit, in any
/// spelling (kohya's `lora_down`): what an upload on a base of that family records (xs-183). One that fits none, or several, is
/// left out.
pub fn unrecorded_adapters(header: &Header, family: &str) -> BTreeMap<String, Adapter> {
    let recorded = Adapter::read_all(&header.metadata);
    let canonical = canonical_name(family);
    (header.components().iter())
        .filter(|c| !recorded.contains_key(&c.name) && paired(c))
        .filter_map(|c| {
            let keys: Vec<(String, &[u64])> = (c.tensors.iter())
                .filter_map(|t| Some((peft_key(&t.key)?, t.shape.as_slice())))
                .collect();
            let targets = targets_of(keys.iter().map(|(key, shape)| (key.as_str(), *shape)));
            let fits: Vec<&str> = fitting(&targets).into_iter().filter(|(f, _)| same_family(&f.name, canonical)).map(|(_, component)| component).collect();
            match fits.as_slice() {
                [component] => Some((c.name.clone(), Adapter { family: canonical.to_owned(), component: (*component).to_owned(), trained_on: None })),
                _ => None,
            }
        })
        .collect()
}

/// The family `header` verifies as, or records: a base's, for a LoRA uploaded on it.
pub fn family_of(header: &Header) -> Option<String> {
    Facts::of(header).and_then(|facts| facts.family)
}

/// `header` with `adapters` added to its `adapter` record; its chunks, components and other metadata as they are.
pub fn with_adapters(header: &Header, adapters: &BTreeMap<String, Adapter>) -> crate::format::Result<Header> {
    let mut all = Adapter::read_all(&header.metadata);
    all.extend(adapters.iter().map(|(c, a)| (c.clone(), a.clone())));
    let mut metadata = header.metadata.clone();
    metadata.insert(ADAPTER.into(), Adapter::value_all(&all));
    Header::new(header.chunks.clone(), header.pipeline().cloned(), header.components().to_vec(), metadata)
}

/// Every family component all of `targets` fit: an adapter with no record of its family is one when that's a single one.
pub(crate) fn fitting(targets: &BTreeMap<&str, Factors>) -> Vec<(&'static Family, &'static str)> {
    (families().iter())
        .flat_map(|f| f.components.iter().filter(|(_, d)| d.same_as.is_none()).map(move |(c, _)| (f, c.as_str())))
        .filter(|(f, c)| !targets.is_empty() && targets.iter().all(|(path, t)| f.takes(c, path, t)))
        .collect()
}

/// Whether every tensor of a component is a LoRA's ([`lora_key`]) or in a whole module its adapter config carries
/// (PEFT's `modules_to_save`).
pub(crate) fn is_lora(component: &Component) -> bool {
    component.tensors.iter().all(|t| lora_key(&t.key) || saved(&t.key, &component.config))
}

/// What a checkpoint is, from its header alone.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Facts {
    /// It holds only a LoRA's factors, and no weights of its own.
    pub lora: bool,
    /// What its ingest recorded, else what its keys and shapes verify as now. Never guessed: none when neither says.
    pub family: Option<String>,
    /// What it holds, as a model slot reads it.
    #[serde(default)]
    pub parts: parts::Parts,
}

/// Whether a stored component is a LoRA's: every tensor a LoRA's, as its source may have spelled it (kohya's `lora_down`,
/// PEFT's adapter name), one kept as it was until a table read it; or factor pairs with tensors it keeps beside them (a
/// step-distilled LoRA's per-step tables and heads: H3 Turbo's, Regenerate-2K's), as the catalog's role reads it.
fn holds_factors(component: &Component) -> bool {
    component.tensors.iter().all(|t| factor(&t.key)) || paired(component)
}

/// A LoRA's factor, alpha or tensor it keeps, in any spelling a source has.
pub(crate) fn factor(key: &str) -> bool {
    lora_key(key) || peft_key(key).is_some()
}

/// Whether a component holds a factor pair: one module's A (`lora_down`) and B (`lora_up`).
pub(crate) fn paired(component: &Component) -> bool {
    let mut sides: BTreeMap<String, u8> = BTreeMap::new();
    for key in component.tensors.iter().filter_map(|t| peft_key(&t.key)) {
        let (module, side) = match (key.strip_suffix(".lora_A.weight"), key.strip_suffix(".lora_B.weight")) {
            (Some(module), _) => (module.to_owned(), 1),
            (_, Some(module)) => (module.to_owned(), 2),
            _ => continue,
        };
        *sides.entry(module).or_default() |= side;
    }
    sides.values().any(|sides| *sides == 3)
}

impl Facts {
    /// What `header` is; none when it holds no tensors.
    pub fn of(header: &Header) -> Option<Facts> {
        let (loras, bases): (Vec<&Component>, Vec<&Component>) = header.components().iter().filter(|c| !c.tensors.is_empty()).partition(|c| holds_factors(c));
        let lora = bases.is_empty();
        if lora && loras.is_empty() {
            return None;
        }
        let family = match lora {
            true => adapted(&header.metadata, &loras),
            false => based(header, &bases),
        };
        Some(Facts { lora, family, parts: parts::Parts::of(header) })
    }
}

/// The one family every LoRA component of a header adapts.
fn adapted(metadata: &Metadata, loras: &[&Component]) -> Option<String> {
    let recorded: BTreeSet<String> = Adapter::read_all(metadata).into_values().map(|adapter| adapter.family).collect();
    let mut found = match recorded.is_empty() {
        true => loras.iter().map(|c| adapts(c)).reduce(|held, next| &held & &next).unwrap_or_default().into_iter(),
        false => recorded.into_iter(),
    };
    found.next().filter(|_| found.next().is_none())
}

/// The families a LoRA component's factors fit: by its module names, else as a LoRA table reads its spelling.
fn adapts(c: &Component) -> BTreeSet<String> {
    let keys = || c.tensors.iter().map(|t| (t.key.as_str(), t.shape.as_slice()));
    let fits: BTreeSet<String> = fitting(&targets_of(keys())).into_iter().map(|(family, _)| family.name.clone()).collect();
    if fits.is_empty() {
        #[cfg(feature = "import")]
        {
            return crate::import::engine::lora_family(keys()).map(|family| family.name.clone()).into_iter().collect();
        }
    }
    fits
}

/// The family a header's classes name, by the keys and shapes of what they name: a lane's text encoder is cut or scaled as it likes, and says nothing of what a
/// checkpoint is. A class of the pipeline's alone leaves all it has of the family to say. A class several families share
/// (Qwen3-VL's) is each of theirs to verify, in order.
fn based(header: &Header, bases: &[&Component]) -> Option<String> {
    match Record::read(&header.metadata) {
        Some(record) => Some(record.name),
        None => verified(header, bases).map(|(family, _, _)| family.name.clone()),
    }
}

/// The family `based` verifies, its form and the components it verified. A part stored alone is the one family's whose component
/// it verifies as; a part several families share (FLUX.2's VAE) is none of theirs alone.
fn verified<'h>(header: &'h Header, bases: &[&'h Component]) -> Option<(&'static Family, String, Vec<&'h str>)> {
    let classes = header.pipeline().map(|p| p.class.name.as_str()).into_iter().chain(header.components().iter().map(|c| c.class.name.as_str()));
    let check = |family: &'static Family| {
        let (named, rest): (Vec<&Component>, Vec<&Component>) = bases.iter().copied().filter(|c| family.def(&c.name).is_some()).partition(|c| family.classes.contains(&c.class.name));
        let stored: Vec<Stored> = (if named.is_empty() { rest } else { named }.iter())
            .map(|c| Stored { name: &c.name, keys: c.tensors.iter().map(|t| (t.key.as_str(), t.shape.as_slice())).collect() })
            .collect();
        let form = family.form_of(&stored).ok().filter(|_| !stored.is_empty())?;
        Some((family, form, stored.iter().map(|s| s.name).collect()))
    };
    let named = of_classes(classes);
    if !named.is_empty() {
        return named.into_iter().find_map(check);
    }
    let mut parts = of_parts(bases.iter().map(|c| (c.name.as_str(), c.class.name.as_str()))).into_iter().filter_map(check);
    parts.next().filter(|_| parts.next().is_none())
}

/// One stored component: its name and every tensor's key and logical shape.
pub(crate) struct Stored<'a> {
    pub name: &'a str,
    pub keys: Vec<(&'a str, &'a [u64])>,
}

type Expected = BTreeMap<String, Vec<Option<u64>>>;

/// `*` matches any run of characters.
pub(crate) fn glob(pattern: &str, text: &str) -> bool {
    let parts: Vec<&str> = pattern.split('*').collect();
    if parts.len() == 1 {
        return pattern == text;
    }
    let (first, last) = (parts[0], parts[parts.len() - 1]);
    if !text.starts_with(first) || !text[first.len()..].ends_with(last) {
        return false;
    }
    let mut rest = &text[first.len()..text.len() - last.len()];
    for middle in &parts[1..parts.len() - 1] {
        match rest.find(middle) {
            Some(at) => rest = &rest[at + middle.len()..],
            None => return false,
        }
    }
    true
}

fn fits(want: &[Option<u64>], got: &[u64]) -> bool {
    want.len() == got.len() && want.iter().zip(got).all(|(w, g)| w.is_none_or(|w| w == *g))
}

fn shown(want: &[Option<u64>]) -> String {
    let dims: Vec<String> = want.iter().map(|d| d.map_or("*".into(), |d| d.to_string())).collect();
    format!("[{}]", dims.join(", "))
}

fn apply_edit(
    keys: &mut Expected,
    drop: &[String],
    set: &[(String, Vec<Option<u64>>)],
    add: &[(String, Vec<Option<u64>>)],
) {
    keys.retain(|k, _| !drop.iter().any(|p| glob(p, k)));
    for (pattern, shape) in set {
        for (_, s) in keys.iter_mut().filter(|(k, _)| glob(pattern, k)) {
            *s = shape.clone();
        }
    }
    keys.extend(add.iter().cloned());
}

impl Family {
    /// A component's definition, through `same_as`; with the canonical name it shares.
    pub(crate) fn def(&self, component: &str) -> Option<(&str, &Def)> {
        let (name, def) = self.components.get_key_value(component)?;
        match &def.same_as {
            Some(root) => self.components.get_key_value(root.as_str()).map(|(n, d)| (n.as_str(), d)),
            None => Some((name.as_str(), def)),
        }
    }

    /// The components that are variants of `component`'s canonical one, itself included.
    pub(crate) fn variants(&self, component: &str) -> Vec<&str> {
        let Some((root, _)) = self.def(component) else { return vec![] };
        (self.components.keys())
            .filter(|c| self.def(c).is_some_and(|(r, _)| r == root))
            .map(String::as_str)
            .collect()
    }

    /// The variant of `component` a checkpoint pinned to `sources` is: the one whose own reference
    /// is in one of their repositories, else `component`.
    pub(crate) fn pinned_variant<'a>(&'a self, component: &'a str, sources: &[&str]) -> &'a str {
        let repo = |s: &str| s.split('@').next().unwrap_or(s).to_ascii_lowercase();
        let repos: Vec<String> = sources.iter().map(|s| repo(s)).collect();
        let own = |v: &&str| self.components.get(*v).and_then(|d| d.reference.as_deref()).is_some_and(|r| repos.contains(&repo(r)));
        self.variants(component).into_iter().find(own).unwrap_or(component)
    }

    /// `component`'s keys under `form`.
    fn expected(&self, component: &str, form: &str) -> Option<Expected> {
        let (root, def) = self.def(component)?;
        let mut keys: Expected =
            (def.keys.iter()).map(|(k, s)| (k.clone(), s.iter().map(|d| Some(*d)).collect())).collect();
        if form == CANONICAL {
            return Some(keys);
        }
        let edit = self.forms.get(form)?;
        if let Some(comp) = edit.edits.get(component).or_else(|| edit.edits.get(root)) {
            if let Some(replace) = &comp.keys {
                keys = replace.iter().cloned().collect();
            }
            apply_edit(&mut keys, &comp.drop, &comp.set, &comp.add);
        }
        if edit.components.iter().any(|c| c == component || c == root) {
            apply_edit(&mut keys, &edit.drop, &edit.set, &edit.add);
        }
        Some(keys)
    }

    /// Every form's name, canonical first.
    pub(crate) fn form_names(&self) -> Vec<&str> {
        std::iter::once(CANONICAL).chain(self.forms.keys().map(String::as_str)).collect()
    }

    /// The differences of `stored` from `form`, the first few named.
    fn differences(&self, stored: &[Stored], form: &str) -> Vec<String> {
        let mut out = Vec::new();
        for s in stored {
            let Some(expected) = self.expected(s.name, form) else {
                out.push(format!("{} is no component of {}", s.name, self.name));
                continue;
            };
            let optional: BTreeSet<&str> = (self.def(s.name).into_iter())
                .flat_map(|(_, d)| d.optional.iter().map(String::as_str))
                .collect();
            let got: BTreeMap<&str, &[u64]> = s.keys.iter().copied().collect();
            for (key, shape) in &got {
                match expected.get(*key) {
                    Some(want) if !fits(want, shape) => {
                        out.push(format!("{}/{key} is {shape:?}, {} {form} has {}", s.name, self.name, shown(want)))
                    }
                    None if !optional.contains(key) => {
                        out.push(format!("{}/{key} is not in {} {form}", s.name, self.name))
                    }
                    _ => {}
                }
            }
            for key in expected.keys().filter(|k| !got.contains_key(k.as_str()) && !optional.contains(k.as_str())) {
                out.push(format!("{}/{key} is missing for {} {form}", s.name, self.name));
            }
        }
        out
    }

    /// The form every stored component is in, or the closest form's differences (a few named,
    /// and how many). A component the family does not list is a difference in every form.
    pub(crate) fn form_of(&self, stored: &[Stored]) -> Result<String, String> {
        let mut closest: Option<(usize, &str, Vec<String>)> = None;
        for form in self.form_names() {
            let diffs = self.differences(stored, form);
            if diffs.is_empty() {
                return Ok(form.to_owned());
            }
            if closest.as_ref().is_none_or(|(n, _, _)| diffs.len() < *n) {
                closest = Some((diffs.len(), form, diffs));
            }
        }
        let (n, form, diffs) = closest.expect("at least the canonical form");
        let named: Vec<&str> = diffs.iter().take(3).map(String::as_str).collect();
        Err(format!("closest is {form}, {n} differences: {}", named.join("; ")))
    }

    /// The shapes the base weight or LoRA site `path` has in `component`, one per form that has it:
    /// `[out, in]` (with a convolution's kernel).
    pub(crate) fn targets(&self, component: &str, path: &str) -> Vec<Vec<Option<u64>>> {
        let Some((_, def)) = self.def(component) else { return vec![] };
        let weight = format!("{path}.weight");
        let sites = (def.sites.iter()).filter(|(p, _)| p == path).map(|(_, s)| s.iter().map(|d| Some(*d)).collect());
        let forms = (self.form_names().into_iter()).filter_map(|form| self.expected(component, form)?.remove(&weight));
        sites.chain(forms).collect()
    }

    /// Whether a LoRA target at `path` fits `component`: base `[out, in, kernel…]` as A `[r, in, kernel…]` and B `[out, r, 1…]`.
    pub(crate) fn takes(&self, component: &str, path: &str, (a, b): &Factors) -> bool {
        let (Some(a), Some(b)) = (a, b) else { return false };
        let at = |v: &[Option<u64>], i: usize, got: u64| v.get(i).copied().flatten().is_none_or(|w| w == got);
        self.targets(component, path).iter().any(|want| {
            want.len() == a.len() && a.len() == b.len() && a.len() >= 2 && at(want, 0, b[0]) && (1..a.len()).all(|i| at(want, i, a[i]))
        })
    }

    /// The component a LoRA was trained on, by its producer's declared field: `(component,
    /// "field=value")`. Never inferred from structure.
    #[cfg(feature = "import")]
    pub(crate) fn trained_on(&self, metadata: &BTreeMap<String, String>) -> Option<(String, String)> {
        self.trained_on.iter().find_map(|rule| {
            let value = metadata.get(&rule.field)?;
            let component = rule.values.get(value)?;
            Some((component.clone(), format!("{} {}={value}", rule.producer, rule.field)))
        })
    }
}

/// `family`: a checkpoint verified as a family's form. `components` maps each stored component
/// to the family component it is (`transformer` → `transformer_ref` for a Ref2VA DiT stored
/// alone), by name or by its layout probe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Record {
    pub name: String,
    pub form: String,
    pub reference: String,
    pub components: BTreeMap<String, String>,
}

fn text(s: &str) -> Value {
    Value::Str(s.to_owned())
}

fn texts(m: &BTreeMap<String, String>) -> Value {
    Value::Map(m.iter().map(|(k, v)| (k.clone(), text(v))).collect())
}

fn field<'a>(m: &'a BTreeMap<String, Value>, k: &str) -> Option<&'a str> {
    m.get(k)?.as_str()
}

fn strings(v: Option<&Value>) -> BTreeMap<String, String> {
    match v {
        Some(Value::Map(m)) => m.iter().filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_owned()))).collect(),
        _ => BTreeMap::new(),
    }
}

impl Record {
    pub(crate) fn value(&self) -> Value {
        Value::Map(BTreeMap::from([
            ("name".to_owned(), text(&self.name)),
            ("form".to_owned(), text(&self.form)),
            ("reference".to_owned(), text(&self.reference)),
            ("components".to_owned(), texts(&self.components)),
        ]))
    }

    /// A header's `family`; none when absent or malformed.
    pub(crate) fn read(metadata: &Metadata) -> Option<Record> {
        let Some(Value::Map(m)) = metadata.get(FAMILY) else { return None };
        Some(Record {
            name: field(m, "name")?.to_owned(),
            form: field(m, "form")?.to_owned(),
            reference: field(m, "reference")?.to_owned(),
            components: strings(m.get("components")),
        })
    }

    /// A header's `family`: what its ingest recorded, else what its keys verify as now, each
    /// component the variant its pinned source is (a checkpoint stored before its family was known).
    pub fn of(header: &Header) -> Option<Record> {
        if let Some(record) = Record::read(&header.metadata) {
            return Some(record);
        }
        let bases: Vec<&Component> = header.components().iter().filter(|c| !c.tensors.is_empty() && !holds_factors(c)).collect();
        let (family, form, stored) = verified(header, &bases)?;
        let sources: Vec<&str> = match header.metadata.get(HEADER_SOURCE) {
            Some(Value::List(l)) => l.iter().filter_map(Value::as_str).collect(),
            Some(v) => v.as_str().into_iter().collect(),
            None => vec![],
        };
        let components = stored.into_iter().map(|c| (c.to_owned(), family.pinned_variant(c, &sources).to_owned())).collect();
        Some(Record { name: family.name.clone(), form, reference: family.reference.clone(), components })
    }

    /// The family component a stored one is: what `components` records, else its own name.
    pub fn component<'a>(&'a self, stored: &'a str) -> &'a str {
        self.components.get(stored).map_or(stored, String::as_str)
    }
}

/// `metadata`'s `family` re-read for the base components a writer lays out: the form they are
/// now (a lane its recipe pruned is the pruned form), or no `family` when they are no form of it.
/// A derived lane carries its base's metadata; this keeps `family` true of what was written.
pub fn reverify(metadata: &mut Metadata, components: &[Component]) {
    let bases: Vec<&Component> = components.iter().filter(|c| !c.tensors.is_empty() && !is_lora(c)).collect();
    let Some(mut record) = Record::read(metadata).filter(|_| !bases.is_empty()) else {
        metadata.remove(FAMILY);
        return;
    };
    let Some(family) = named(&record.name) else {
        metadata.remove(FAMILY);
        return;
    };
    let stored: Vec<Stored> = (bases.iter())
        .map(|c| Stored { name: &c.name, keys: c.tensors.iter().map(|t| (t.key.as_str(), t.shape.as_slice())).collect() })
        .collect();
    match family.form_of(&stored) {
        Ok(form) => {
            record.form = form;
            record.components.retain(|c, _| bases.iter().any(|b| &b.name == c));
            for b in &bases {
                record.components.entry(b.name.clone()).or_insert_with(|| b.name.clone());
            }
            metadata.insert(FAMILY.into(), record.value());
        }
        Err(why) => {
            tracing::info!("no {} family on this checkpoint: {why}", record.name);
            metadata.remove(FAMILY);
        }
    }
}

/// A header's `family` and `adapter` records in one line, for a run's record: `minimax-h3
/// canonical, transformer is transformer_ref`, `LoRA of minimax-h3 transformer, trained on
/// transformer_ref (musubi-tuner ss_h3_training_mode=ref2va)`.
pub fn summary(metadata: &Metadata) -> Option<String> {
    let mut out = Vec::new();
    if let Some(r) = Record::read(metadata) {
        let mut line = format!("{} {}", r.name, r.form);
        for (stored, is) in r.components.iter().filter(|(s, i)| s != i) {
            line.push_str(&format!(", {stored} is {is}"));
        }
        out.push(line);
    }
    for a in Adapter::read_all(metadata).values() {
        let mut line = format!("LoRA of {} {}", a.family, a.component);
        if let Some(t) = &a.trained_on {
            line.push_str(&format!(", trained on {} ({})", t.component, t.from));
        }
        out.push(line);
    }
    (!out.is_empty()).then(|| out.join("; "))
}

/// What a LoRA component trained on, and the evidence: a producer's declared field, or
/// `--trained-on`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrainedOnRecord {
    pub component: String,
    pub from: String,
}

/// `adapter[<LoRA component>]`: the family and base component its factors fit, and what it was
/// trained on when declared.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Adapter {
    pub family: String,
    pub component: String,
    pub trained_on: Option<TrainedOnRecord>,
}

impl Adapter {
    pub(crate) fn value(&self) -> Value {
        let mut m = BTreeMap::from([
            ("family".to_owned(), text(&self.family)),
            ("component".to_owned(), text(&self.component)),
        ]);
        if let Some(t) = &self.trained_on {
            let on = BTreeMap::from([("component".to_owned(), text(&t.component)), ("from".to_owned(), text(&t.from))]);
            m.insert("trained_on".into(), Value::Map(on));
        }
        Value::Map(m)
    }

    fn read(v: &Value) -> Option<Adapter> {
        let Value::Map(m) = v else { return None };
        let trained_on = match m.get("trained_on") {
            Some(Value::Map(t)) => Some(TrainedOnRecord {
                component: field(t, "component")?.to_owned(),
                from: field(t, "from")?.to_owned(),
            }),
            _ => None,
        };
        Some(Adapter {
            family: field(m, "family")?.to_owned(),
            component: field(m, "component")?.to_owned(),
            trained_on,
        })
    }

    /// A header's `adapter` records by LoRA component; malformed ones are skipped.
    pub fn read_all(metadata: &Metadata) -> BTreeMap<String, Adapter> {
        let Some(Value::Map(m)) = metadata.get(ADAPTER) else { return BTreeMap::new() };
        m.iter().filter_map(|(c, v)| Some((c.clone(), Adapter::read(v)?))).collect()
    }

    pub(crate) fn value_all(adapters: &BTreeMap<String, Adapter>) -> Value {
        Value::Map(adapters.iter().map(|(c, a)| (c.clone(), a.value())).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{Body, ClassRef, Dtype, Location, ObjectRef, Pipeline, Tensor};

    fn make_component(name: &str, class: (&str, &str, &str), tensors: Vec<(String, Vec<u64>)>) -> Component {
        let tensors = tensors
            .into_iter()
            .map(|(key, shape)| {
                let elements: u64 = shape.iter().product::<u64>().max(1);
                Tensor {
                    key,
                    dtype: Dtype::BF16,
                    shape,
                    body: Body::Data(Location { chunk: 0, offset: 0, length: elements * 2 }),
                }
            })
            .collect();
        Component {
            name: name.to_owned(),
            class: ClassRef::new(class.0, class.1, class.2),
            config: serde_json::Map::new(),
            tensors,
            assets: BTreeMap::new(),
            config_file: None,
        }
    }

    fn make_header(pipeline: (&str, &str, &str), components: Vec<Component>) -> Header {
        let max_len = components
            .iter()
            .flat_map(|c| c.tensors.iter())
            .flat_map(|t| t.locations())
            .map(|(_, loc)| loc.offset + loc.length)
            .max()
            .unwrap_or(16)
            .max(16);
        let chunk = ObjectRef { sha256: "0".repeat(64), length: max_len };
        Header::new(
            vec![chunk],
            Some(Pipeline { class: ClassRef::new(pipeline.0, pipeline.1, pipeline.2), config: serde_json::Map::new() }),
            components,
            Metadata::new(),
        )
        .expect("valid synthetic header")
    }

    fn flux2_klein_transformer_keys(hidden: u64, context_in: u64, double_blocks: u64, single_blocks: u64) -> Vec<(String, Vec<u64>)> {
        let mut keys = vec![
            ("context_embedder.weight".into(), vec![hidden, context_in]),
            ("double_stream_modulation_img.linear.weight".into(), vec![hidden * 6, hidden]),
            ("double_stream_modulation_txt.linear.weight".into(), vec![hidden * 6, hidden]),
            ("norm_out.linear.weight".into(), vec![hidden * 2, hidden]),
            ("proj_out.weight".into(), vec![128, hidden]),
            ("single_stream_modulation.linear.weight".into(), vec![hidden * 3, hidden]),
            ("time_guidance_embed.timestep_embedder.linear_1.weight".into(), vec![hidden, 256]),
            ("time_guidance_embed.timestep_embedder.linear_2.weight".into(), vec![hidden, hidden]),
            ("x_embedder.weight".into(), vec![hidden, 128]),
        ];
        for i in 0..double_blocks {
            for suffix in [
                "attn.add_k_proj.weight",
                "attn.add_q_proj.weight",
                "attn.add_v_proj.weight",
                "attn.to_add_out.weight",
                "attn.to_k.weight",
                "attn.to_out.0.weight",
                "attn.to_q.weight",
                "attn.to_v.weight",
            ] {
                keys.push((format!("transformer_blocks.{i}.{suffix}"), vec![hidden, hidden]));
            }
            for suffix in ["attn.norm_added_k.weight", "attn.norm_added_q.weight", "attn.norm_k.weight", "attn.norm_q.weight"] {
                keys.push((format!("transformer_blocks.{i}.{suffix}"), vec![128]));
            }
            for ff in ["ff", "ff_context"] {
                keys.push((format!("transformer_blocks.{i}.{ff}.linear_in.weight"), vec![hidden * 6, hidden]));
                keys.push((format!("transformer_blocks.{i}.{ff}.linear_out.weight"), vec![hidden, hidden * 3]));
            }
        }
        for i in 0..single_blocks {
            keys.push((format!("single_transformer_blocks.{i}.attn.norm_k.weight"), vec![128]));
            keys.push((format!("single_transformer_blocks.{i}.attn.norm_q.weight"), vec![128]));
            keys.push((format!("single_transformer_blocks.{i}.attn.to_out.weight"), vec![hidden, hidden * 4]));
            keys.push((format!("single_transformer_blocks.{i}.attn.to_qkv_mlp_proj.weight"), vec![hidden * 9, hidden]));
        }
        keys
    }

    fn qwen3_text_encoder_keys(hidden: u64, intermediate: u64, q_dim: u64, kv_dim: u64, has_lm_head: bool) -> Vec<(String, Vec<u64>)> {
        let mut keys = vec![
            ("model.embed_tokens.weight".into(), vec![151936, hidden]),
            ("model.norm.weight".into(), vec![hidden]),
        ];
        if has_lm_head {
            keys.push(("lm_head.weight".into(), vec![151936, hidden]));
        }
        for i in 0..36 {
            keys.push((format!("model.layers.{i}.input_layernorm.weight"), vec![hidden]));
            keys.push((format!("model.layers.{i}.post_attention_layernorm.weight"), vec![hidden]));
            keys.push((format!("model.layers.{i}.mlp.down_proj.weight"), vec![hidden, intermediate]));
            keys.push((format!("model.layers.{i}.mlp.gate_proj.weight"), vec![intermediate, hidden]));
            keys.push((format!("model.layers.{i}.mlp.up_proj.weight"), vec![intermediate, hidden]));
            keys.push((format!("model.layers.{i}.self_attn.k_norm.weight"), vec![128]));
            keys.push((format!("model.layers.{i}.self_attn.q_norm.weight"), vec![128]));
            keys.push((format!("model.layers.{i}.self_attn.k_proj.weight"), vec![kv_dim, hidden]));
            keys.push((format!("model.layers.{i}.self_attn.v_proj.weight"), vec![kv_dim, hidden]));
            keys.push((format!("model.layers.{i}.self_attn.q_proj.weight"), vec![q_dim, hidden]));
            keys.push((format!("model.layers.{i}.self_attn.o_proj.weight"), vec![hidden, q_dim]));
        }
        keys
    }

    fn flux2_vae_keys() -> Vec<(String, Vec<u64>)> {
        named("flux-2").unwrap().components["vae"].keys.clone()
    }

    #[test]
    fn all_builtin_families_parse() {
        assert_eq!(families().len(), FAMILIES.len());
        let flux2 = named("flux-2").expect("flux-2 family");
        assert!(flux2.forms.contains_key("klein-9b"));
        assert!(flux2.forms.contains_key("klein-4b"));
        assert!(named("minimax-h3").expect("minimax-h3").forms.contains_key("curve"));
        assert!(named("ideogram-4-6").expect("ideogram-4-6").forms.contains_key("fused"));
        let k6 = named("kandinsky-6").expect("kandinsky-6 family");
        assert!(k6.forms.contains_key("pro"));
        assert!(k6.forms.contains_key("lite"));
        assert!(k6.forms.contains_key("lite-distill"));
    }

    #[test]
    fn ideogram_4_6_detects_canonical_529_and_fused_461_forms() {
        let fam = named("ideogram-4-6").expect("ideogram-4-6 family");
        let canonical_keys = fam.components["transformer"].keys.clone();
        assert_eq!(canonical_keys.len(), 529);

        let header = make_header(
            ("diffusers", "0.41.0", "Ideogram46Pipeline"),
            vec![
                make_component(
                    "transformer",
                    ("diffusers", "0.41.0", "Ideogram46Transformer2DModel"),
                    canonical_keys,
                ),
                make_component(
                    "text_encoder",
                    ("transformers", "4.57.0", "Qwen3VLModel"),
                    fam.components["text_encoder"].keys.clone(),
                ),
                make_component(
                    "vae",
                    ("diffusers", "0.41.0", "AutoencoderKLFlux2"),
                    fam.components["vae"].keys.clone(),
                ),
            ],
        );
        let facts = Facts::of(&header).expect("ideogram-4-6 canonical facts");
        assert!(!facts.lora);
        assert_eq!(facts.family.as_deref(), Some("ideogram-4-6"));
        let record = Record::of(&header).expect("ideogram-4-6 canonical record");
        assert_eq!(record.name, "ideogram-4-6");
        assert_eq!(record.form, CANONICAL);

        let fused_expected = fam.expected("transformer", "fused").expect("fused form");
        assert_eq!(fused_expected.len(), 461);
        let fused_keys: Vec<(String, Vec<u64>)> = fused_expected
            .into_iter()
            .map(|(k, s)| (k, s.into_iter().map(|d| d.expect("concrete dim")).collect()))
            .collect();
        let fused_header = make_header(
            ("ideogram4", "0.1.0", "Ideogram4_6Pipeline"),
            vec![make_component(
                "transformer",
                ("ideogram4", "0.1.0", "Ideogram4_6Transformer"),
                fused_keys,
            )],
        );
        let fused_record = Record::of(&fused_header).expect("ideogram-4-6 fused record");
        assert_eq!(fused_record.name, "ideogram-4-6");
        assert_eq!(fused_record.form, "fused");
    }

    #[test]
    fn hy_nomas_detects_canonical_2268_dit_dcae_v_and_opt_in_pixelumm() {
        let fam = named("hy-nomas").expect("hy-nomas family");
        let dit_keys = fam.components["transformer"].keys.clone();
        let vae_keys = fam.components["vae"].keys.clone();
        let te_keys = fam.components["text_encoder"].keys.clone();
        let px_keys = fam.components["decoder"].keys.clone();
        assert_eq!(dit_keys.len(), 2268);
        assert_eq!(vae_keys.len(), 340);
        assert_eq!(te_keys.len(), 338);
        assert_eq!(px_keys.len(), 476);

        let clean_header = make_header(
            ("diffusers", "0.42.0.dev0", "HyNomasPipeline"),
            vec![
                make_component(
                    "transformer",
                    ("diffusers", "0.42.0.dev0", "HyNomasTransformer3DModel"),
                    dit_keys.clone(),
                ),
                make_component("vae", ("hy_nomas", "1.0.0", "AutoencoderDCAEV"), vae_keys),
                make_component(
                    "text_encoder",
                    ("transformers", "5.20.2", "Qwen2_5_VLTextModel"),
                    te_keys.clone(),
                ),
            ],
        );
        let clean_facts = Facts::of(&clean_header).expect("hy-nomas clean facts");
        assert!(!clean_facts.lora);
        assert_eq!(clean_facts.family.as_deref(), Some("hy-nomas"));
        let clean_record = Record::of(&clean_header).expect("hy-nomas clean record");
        assert_eq!(clean_record.name, "hy-nomas");
        assert_eq!(clean_record.form, CANONICAL);

        let px_header = make_header(
            ("diffusers", "0.42.0.dev0", "HyNomasPipeline"),
            vec![
                make_component(
                    "transformer",
                    ("diffusers", "0.42.0.dev0", "HyNomasTransformer3DModel"),
                    dit_keys,
                ),
                make_component(
                    "decoder",
                    ("diffusers", "0.42.0.dev0", "PixelUMMDecoder"),
                    px_keys,
                ),
                make_component(
                    "text_encoder",
                    ("transformers", "5.20.2", "Qwen2_5_VLTextModel"),
                    te_keys,
                ),
            ],
        );
        let px_record = Record::of(&px_header).expect("hy-nomas pixelumm record");
        assert_eq!(px_record.name, "hy-nomas");
        assert_eq!(px_record.form, CANONICAL);
    }

    #[test]
    fn kandinsky6_verifies_pro_distill_pro_lite_and_lite_distill_forms() {
        let k6 = named("kandinsky-6").expect("kandinsky-6 family");
        assert_eq!(k6.components["transformer"].keys.len(), 4471);
        assert_eq!(k6.components["vae"].keys.len(), 248);
        assert_eq!(k6.components["audio_vae"].keys.len(), 726);
        assert_eq!(k6.components["vocoder"].keys.len(), 667);
        assert_eq!(k6.components["text_encoder"].keys.len(), 729);
        assert_eq!(k6.components["text_encoder_2"].keys.len(), 196);

        // Verify expected key counts & output head shapes for all 4 forms.
        let pro_distill = k6.expected("transformer", CANONICAL).expect("canonical pro-distill");
        assert_eq!(pro_distill.len(), 4471);
        assert_eq!(pro_distill["out_layer.out_layer.weight"], vec![Some(640), Some(4096)]);
        assert_eq!(pro_distill["audio_out_layer.out_layer.weight"], vec![Some(400), Some(2048)]);

        let pro_base = k6.expected("transformer", "pro").expect("pro base");
        assert_eq!(pro_base.len(), 4471);
        assert_eq!(pro_base["out_layer.out_layer.weight"], vec![Some(64), Some(4096)]);
        assert_eq!(pro_base["audio_out_layer.out_layer.weight"], vec![Some(40), Some(2048)]);

        let lite_base = k6.expected("transformer", "lite").expect("lite base");
        assert_eq!(lite_base.len(), 2399);
        assert_eq!(lite_base["out_layer.out_layer.weight"], vec![Some(64), Some(1792)]);
        assert_eq!(lite_base["audio_out_layer.out_layer.weight"], vec![Some(40), Some(896)]);
        assert_eq!(
            lite_base["visual_transformer_blocks.31.va_modulation.out_layer.weight"],
            vec![Some(4480), Some(512)]
        );
        assert!(!lite_base.contains_key("visual_transformer_blocks.32.va_modulation.out_layer.weight"));

        let lite_distill = k6.expected("transformer", "lite-distill").expect("lite distill");
        assert_eq!(lite_distill.len(), 2399);
        assert_eq!(lite_distill["out_layer.out_layer.weight"], vec![Some(640), Some(1792)]);
        assert_eq!(lite_distill["audio_out_layer.out_layer.weight"], vec![Some(400), Some(896)]);

        // End-to-end header detection for Lite-distill across all 6 components.
        let lite_distill_keys: Vec<(String, Vec<u64>)> = lite_distill
            .iter()
            .map(|(k, s)| (k.clone(), s.iter().map(|d| d.unwrap()).collect()))
            .collect();
        let header = make_header(
            ("diffusers", "0.40.0.dev0", "Kandinsky6TI2VAPipeline"),
            vec![
                make_component("transformer", ("diffusers", "0.40.0.dev0", "Kandinsky6Transformer3DModel"), lite_distill_keys),
                make_component("vae", ("diffusers", "0.32.0.dev0", "AutoencoderKLHunyuanVideo"), k6.components["vae"].keys.clone()),
                make_component("audio_vae", ("diffusers", "0.41.0.dev0", "MMAudioVAE"), k6.components["audio_vae"].keys.clone()),
                make_component("vocoder", ("diffusers", "0.40.0.dev0", "MMAudioVocoder"), k6.components["vocoder"].keys.clone()),
                make_component("text_encoder", ("transformers", "4.41.2", "Qwen2_5_VLForConditionalGeneration"), k6.components["text_encoder"].keys.clone()),
                make_component("text_encoder_2", ("transformers", "5.14.1", "CLIPTextModel"), k6.components["text_encoder_2"].keys.clone()),
            ],
        );
        let facts = Facts::of(&header).expect("kandinsky-6 facts");
        assert!(!facts.lora);
        assert_eq!(facts.family.as_deref(), Some("kandinsky-6"));
        let record = Record::of(&header).expect("kandinsky-6 record");
        assert_eq!(record.name, "kandinsky-6");
        assert_eq!(record.form, "lite-distill");
    }

    #[test]
    fn flux2_dev_canonical_still_detects_flux2() {
        let flux2 = named("flux-2").unwrap();
        let header = make_header(
            ("diffusers", "0.37.0", "Flux2Pipeline"),
            vec![
                make_component("transformer", ("diffusers", "0.37.0", "Flux2Transformer2DModel"), flux2.components["transformer"].keys.clone()),
                make_component("text_encoder", ("transformers", "4.56.1", "Mistral3ForConditionalGeneration"), flux2.components["text_encoder"].keys.clone()),
                make_component("vae", ("diffusers", "0.37.0", "AutoencoderKLFlux2"), flux2_vae_keys()),
            ],
        );
        let facts = Facts::of(&header).expect("facts");
        assert!(!facts.lora);
        assert_eq!(facts.family.as_deref(), Some("flux-2"));
        let record = Record::of(&header).expect("record");
        assert_eq!(record.name, "flux-2");
        assert_eq!(record.form, CANONICAL);
    }

    #[test]
    fn flux2_klein_9b_auto_detects_flux2_across_all_components() {
        let tr = flux2_klein_transformer_keys(4096, 12288, 8, 24);
        let te = qwen3_text_encoder_keys(4096, 12288, 4096, 1024, true);
        let vae = flux2_vae_keys();
        assert_eq!(tr.len(), 233);
        assert_eq!(te.len(), 399);
        assert_eq!(vae.len(), 251);

        let header = make_header(
            ("diffusers", "0.37.0.dev0", "Flux2KleinPipeline"),
            vec![
                make_component("text_encoder", ("transformers", "4.56.1", "Qwen3ForCausalLM"), te),
                make_component("transformer", ("diffusers", "0.37.0.dev0", "Flux2Transformer2DModel"), tr),
                make_component("vae", ("diffusers", "0.37.0.dev0", "AutoencoderKLFlux2"), vae),
            ],
        );

        let facts = Facts::of(&header).expect("facts");
        assert!(!facts.lora);
        assert_eq!(facts.family.as_deref(), Some("flux-2"));

        let record = Record::of(&header).expect("record");
        assert_eq!(record.name, "flux-2");
        assert_eq!(record.form, "klein-9b");

        // Full multi-component form verification (used by ingest verify & reverify).
        let flux2 = named("flux-2").unwrap();
        let stored: Vec<Stored> = header
            .components()
            .iter()
            .map(|c| Stored { name: &c.name, keys: c.tensors.iter().map(|t| (t.key.as_str(), t.shape.as_slice())).collect() })
            .collect();
        assert_eq!(flux2.form_of(&stored).as_deref(), Ok("klein-9b"));

        // reverify preserves flux-2 klein-9b across derived lanes (e.g. int8 quantization).
        let mut metadata = Metadata::new();
        metadata.insert(FAMILY.into(), record.value());
        reverify(&mut metadata, header.components());
        let reverified = Record::read(&metadata).expect("reverified family");
        assert_eq!(reverified.name, "flux-2");
        assert_eq!(reverified.form, "klein-9b");
    }

    #[test]
    fn flux2_klein_4b_auto_detects_flux2_across_all_components() {
        let tr = flux2_klein_transformer_keys(3072, 7680, 5, 20);
        let te = qwen3_text_encoder_keys(2560, 9728, 4096, 1024, false);
        let vae = flux2_vae_keys();
        assert_eq!(tr.len(), 169);
        assert_eq!(te.len(), 398);
        assert_eq!(vae.len(), 251);

        let header = make_header(
            ("diffusers", "0.37.0.dev0", "Flux2KleinPipeline"),
            vec![
                make_component("text_encoder", ("transformers", "4.56.1", "Qwen3ForCausalLM"), te),
                make_component("transformer", ("diffusers", "0.37.0.dev0", "Flux2Transformer2DModel"), tr),
                make_component("vae", ("diffusers", "0.37.0.dev0", "AutoencoderKLFlux2"), vae),
            ],
        );

        let facts = Facts::of(&header).expect("facts");
        assert!(!facts.lora);
        assert_eq!(facts.family.as_deref(), Some("flux-2"));

        let record = Record::of(&header).expect("record");
        assert_eq!(record.name, "flux-2");
        assert_eq!(record.form, "klein-4b");

        let flux2 = named("flux-2").unwrap();
        let stored: Vec<Stored> = header
            .components()
            .iter()
            .map(|c| Stored { name: &c.name, keys: c.tensors.iter().map(|t| (t.key.as_str(), t.shape.as_slice())).collect() })
            .collect();
        assert_eq!(flux2.form_of(&stored).as_deref(), Ok("klein-4b"));

        let mut metadata = Metadata::new();
        metadata.insert(FAMILY.into(), record.value());
        reverify(&mut metadata, header.components());
        let reverified = Record::read(&metadata).expect("reverified family");
        assert_eq!(reverified.name, "flux-2");
        assert_eq!(reverified.form, "klein-4b");
    }

    #[test]
    fn mismatched_klein_shapes_do_not_falsely_match_flux2() {
        let mut tr = flux2_klein_transformer_keys(4096, 12288, 8, 24);
        tr.pop();
        let header = make_header(
            ("diffusers", "0.37.0.dev0", "Flux2KleinPipeline"),
            vec![
                make_component("transformer", ("diffusers", "0.37.0.dev0", "Flux2Transformer2DModel"), tr),
                make_component("text_encoder", ("transformers", "4.56.1", "Qwen3ForCausalLM"), qwen3_text_encoder_keys(4096, 12288, 4096, 1024, true)),
                make_component("vae", ("diffusers", "0.37.0.dev0", "AutoencoderKLFlux2"), flux2_vae_keys()),
            ],
        );
        assert_eq!(Facts::of(&header).and_then(|f| f.family), None);
    }

    #[test]
    fn legacy_component_list_forms_still_apply() {
        let h3 = named("minimax-h3").unwrap();
        let curve = h3.expected("transformer", "curve").expect("curve form");
        assert!(curve.contains_key("adaln_t_table"));
        assert!(!curve.keys().any(|k| k.starts_with("time_embedder.")));
        assert_eq!(curve.get("norm_out.linear.weight"), Some(&vec![Some(10752), Some(8)]));
        // Same form applies to same_as variant transformer_ref.
        let curve_ref = h3.expected("transformer_ref", "curve").expect("curve form on variant");
        assert_eq!(curve_ref, curve);
    }

    #[test]
    fn steppe_h3_video_4step_and_base_verify_exact_tensors() {
        let fam = named("steppe-h3-video").expect("steppe-h3-video family");
        let keys_4step = fam.components["upscaler"].keys.clone();
        assert_eq!(keys_4step.len(), 377);
        let optional: BTreeSet<&str> = fam.components["upscaler"]
            .optional
            .iter()
            .map(String::as_str)
            .collect();
        assert_eq!(optional.len(), 4);

        let keys_base: Vec<(String, Vec<u64>)> = keys_4step
            .iter()
            .filter(|(k, _)| !optional.contains(k.as_str()))
            .cloned()
            .collect();
        assert_eq!(keys_base.len(), 373);

        // 4-step distilled student (377 tensors, guided=true)
        let hdr_4step = make_header(
            ("steppe", "1.4.0", "SteppeH3VideoTransformer"),
            vec![make_component(
                "upscaler",
                ("steppe", "1.4.0", "H3VideoMultistepStudentTransformer"),
                keys_4step.clone(),
            )],
        );
        let facts_4step = Facts::of(&hdr_4step).expect("4step facts");
        assert!(!facts_4step.lora);
        assert_eq!(facts_4step.family.as_deref(), Some("steppe-h3-video"));
        let rec_4step = Record::of(&hdr_4step).expect("4step record");
        assert_eq!(rec_4step.name, "steppe-h3-video");
        assert_eq!(rec_4step.form, CANONICAL);

        // 30-step base flow model (373 tensors, optional guidance_projection absent)
        let hdr_base = make_header(
            ("steppe", "1.4.0", "SteppeH3VideoTransformer"),
            vec![make_component(
                "upscaler",
                ("steppe", "1.4.0", "H3VideoUpscalerTransformer"),
                keys_base.clone(),
            )],
        );
        let facts_base = Facts::of(&hdr_base).expect("base facts");
        assert!(!facts_base.lora);
        assert_eq!(facts_base.family.as_deref(), Some("steppe-h3-video"));

        // Alias component names (`transformer` / `latent_upscaler`) also match.
        let hdr_alias = make_header(
            ("steppe", "1.4.0", "SteppeH3VideoTransformer"),
            vec![make_component(
                "transformer",
                ("steppe", "1.4.0", "H3VideoMultistepStudentTransformer"),
                keys_4step.clone(),
            )],
        );
        assert_eq!(Facts::of(&hdr_alias).and_then(|f| f.family).as_deref(), Some("steppe-h3-video"));

        // Dropping a required tensor fails verification cleanly.
        let mut broken = keys_base;
        broken.retain(|(k, _)| k != "blocks.3.spatiotemporal.qkv.weight");
        let hdr_broken = make_header(
            ("steppe", "1.4.0", "SteppeH3VideoTransformer"),
            vec![make_component(
                "upscaler",
                ("steppe", "1.4.0", "H3VideoUpscalerTransformer"),
                broken,
            )],
        );
        assert_eq!(Facts::of(&hdr_broken).and_then(|f| f.family), None);
    }

    #[test]
    fn canonical_family_slugs_reconcile_all_five_drifting_pairs() {
        let pairs = [
            ("flux2", "flux-2"),
            ("flux3-klein", "flux-3-klein"),
            ("krea2", "krea-2"),
            ("ltx25", "ltx-2-5"),
            ("moss-image", "moss"),
        ];
        for (catalog_slug, tfs_slug) in pairs {
            assert_eq!(canonical_name(catalog_slug), tfs_slug);
            assert_eq!(canonical_name(tfs_slug), tfs_slug);
            assert!(same_family(catalog_slug, tfs_slug));
            assert!(same_family(tfs_slug, catalog_slug));
            let a = named(catalog_slug).unwrap_or_else(|| panic!("missing family for {catalog_slug}"));
            let b = named(tfs_slug).unwrap_or_else(|| panic!("missing family for {tfs_slug}"));
            assert_eq!(a.name, b.name);
            assert_eq!(a.name, tfs_slug);
        }
        assert!(!same_family("flux2", "krea2"));
        assert!(!same_family("moss-image", "ltx25"));
    }
}

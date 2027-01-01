//! Convert: sources become one canonical model in the D10 layout (normalize at ingest).
//!
//! 1. List and pin each source, and select what the model is built from (`remote`).
//! 2. Land each remote member's header into `<tmp>/import/<id>/`, never the store: a large
//!    safetensors or GGUF file only its header (by range), every other member whole. Resumable, since
//!    `<id>` is the pinned selection's digest, and locked (`<id>.lock`) while one convert uses
//!    it. Local members are read where they are. Steps 3–4 and the family check read only these
//!    headers and, by range, the few bytes they need, so a source that is refused is refused
//!    before its bulk downloads.
//! 3. Fold quantized carriers into encoded tensors, by their producer's declaration
//!    (`carriers`). Recognize from safetensors headers alone: a built-in table claims a group
//!    when its key set is the table's, and a table whose layout headers cannot tell only when the
//!    file declares one of its producers (`engine`). A layout nothing recognizes is refused unless
//!    the caller names [`engine::AS_IS`], which converts none.
//! 4. Map every other file ([`layout`]): `model_index.json` becomes the pipeline, a component's
//!    config its structured config, the other run files in its folder its assets; README,
//!    LICENSE, images, code and docs stay repo files. A table's pinned reference supplies the
//!    configs and tokenizers the source lacks (recorded as `filled`).
//! 5. Check the planned model against its family ([`verify`], [`crate::family`]), then name each component's architecture and
//!    plan its tensors as `cozytensors/2` holds them ([`held`]).
//! 6. Land the rest of every member (the downloads resume from the headers), convert row by row
//!    into the [`Sink`], then delete the tmp area. A mostly-BF16 component's stray F32 tensors are stored as BF16
//!    unless its class's published rule keeps them ([`keep`]).
//!
//! A GGUF file is one component of its own (`gguf`).

mod compose;
pub mod base;
pub(crate) mod carriers;
pub(crate) mod engine;
pub(crate) mod experts;
pub mod gguf;
mod held;
mod keep;
mod magi_2;
pub(crate) mod lora;
pub(crate) mod order;
pub mod remote;
pub(crate) mod source;
pub(crate) mod verify;

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::path::{Path, PathBuf};

use crate::err::{refuse, Code, Refusal, Result};
use crate::canonical::{plan, COZY_ARCH_UNRECOGNIZED};
use crate::format::{
    ClassRef, Config, ConfigValue, Dtype, Encoding, Metadata, Pipeline, Value,
    CONFIG_FILE,
};
use crate::store::{self, Error};
use crate::writer::{Data, Writer};

pub(crate) use engine::{tables, AS_IS};
pub use engine::tables_digest;
pub(crate) use order::constructor_order;
pub use held::{cant_load, experts_readable, Archs, LoadPart};
pub use remote::Access;

/// Where a convert's output goes: the writer, or anything that takes a D10 model.
pub(crate) trait Sink {
    /// The pipeline, each component's class, architecture, config and assets, and the repo files; before any
    /// tensor.
    fn begin(&mut self, layout: &Layout) -> Result<()>;
    /// Announces `out` of `component`, in its group; false when an interrupted convert stored it already.
    fn wants(&mut self, component: &str, out: &plan::Out) -> store::Result<bool>;
    fn put(&mut self, component: &str, out: &plan::Out, data: Data<'_>) -> store::Result<()>;
    /// Commits with the header's loading metadata ([`Imported::metadata`]), telling `progress`
    /// the bytes it lays out ([`Writer::commit_with`]).
    fn commit(&mut self, metadata: Metadata, progress: &dyn Fn(u64, u64)) -> Result<()>;
}

/// A convert writes through the writer, whose journal holds the tensors an interrupted one stored.
impl Sink for Writer {
    fn begin(&mut self, layout: &Layout) -> Result<()> {
        if let Some(p) = &layout.pipeline {
            self.pipeline(p.class.clone(), p.config.clone());
        }
        for c in &layout.components {
            let config_file = c.config_file.as_deref();
            let mut w = (self.component(&c.name, c.class.clone(), c.config.clone(), config_file))
                .map_err(Error::refusal)?;
            w.set_arch(c.arch.as_str()).map_err(Error::refusal)?;
            for (name, bytes) in &c.assets {
                w.asset(name, bytes).map_err(Error::refusal)?;
            }
        }
        for (path, bytes) in &layout.files {
            self.repo_file(path, bytes).map_err(Error::refusal)?;
        }
        Ok(())
    }

    fn wants(&mut self, component: &str, out: &plan::Out) -> store::Result<bool> {
        self.set_group_kind(component, out.group.0, out.group.1)?;
        Ok(!self.has(component, &out.key))
    }

    fn put(&mut self, component: &str, out: &plan::Out, data: Data<'_>) -> store::Result<()> {
        self.get(component).with_group(out.group.0, out.group.1)?.put(&out.key, &out.dtype, &out.shape, data)
    }

    fn commit(&mut self, metadata: Metadata, progress: &dyn Fn(u64, u64)) -> Result<()> {
        for (key, value) in metadata {
            self.set_metadata(&key, value);
        }
        Writer::commit_with(self, progress).map(drop).map_err(Error::refusal)
    }
}

/// What a component's folder held besides weights.
#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct Folder {
    pub name: String,
    /// Its architecture, once its tensors are known ([`held`]).
    pub arch: String,
    pub class: ClassRef,
    pub config: Config,
    /// The config's file name when it isn't `config.json`.
    pub config_file: Option<String>,
    /// Run files by path relative to the folder, byte-exact.
    pub assets: BTreeMap<String, Vec<u8>>,
}

/// A source's non-weight files in the D10 layout.
#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct Layout {
    pub pipeline: Option<Pipeline>,
    /// Header order: components with tensors in construction order, then the rest by name.
    pub components: Vec<Folder>,
    /// Model files by path, byte-exact; never inside the cozytensors.
    pub files: BTreeMap<String, Vec<u8>>,
}

/// What `model_index.json` holds: the pipeline.
pub(crate) const PIPELINE_FILE: &str = "model_index.json";
/// A Diffusers modular pipeline's index: a repo file whose entries name component folders.
pub(crate) const MODULAR_INDEX: &str = "modular_model_index.json";
/// The component of a model without a pipeline, whose folder is the root.
pub(crate) const ROOT_COMPONENT: &str = "model";
/// A folder's config file: the first of these it holds.
const CONFIGS: [&str; 5] = [
    CONFIG_FILE,
    "scheduler_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "tokenizer_config.json",
];

/// Header metadata: the pinned source (a list when there are several), as [`remote::recorded`] says it.
pub(crate) const SOURCE: &str = "source";
/// Header metadata: run data a pinned reference supplied, `{from, files, note}`.
pub(crate) const FILLED: &str = "filled";
/// Header metadata: how the source's layout was read ([`SourceFormat`]).
pub(crate) const SOURCE_FORMAT: &str = "source_format";
/// The header metadata key of each component's source safetensors `__metadata__`
/// (`{component: {key: value}}`), which export writes back.
pub(crate) const FILE_METADATA: &str = "safetensors_metadata";

/// `__metadata__` keys that declare a quantized carrier, which the encodings now state.
const DECLARATIONS: [&str; 2] = ["_quantization_metadata", "quantization_config"];

/// How a source's layout was read: what converted it, and what chose that.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SourceFormat {
    /// What converted it, each table with the producer that let recognition choose it
    /// (`h3.lora (musubi-tuner)`), `peft.lora`, `gguf.<arch>`; [`AS_IS`] when kept as it is;
    /// none for the source's own Diffusers or Transformers layout.
    pub formats: Vec<String>,
    /// The format the caller named.
    pub asked: Option<String>,
    /// What detection alone finds, when the caller named something else.
    pub detected: Option<String>,
}

impl SourceFormat {
    /// The record a header's [`SOURCE_FORMAT`] metadata holds.
    pub fn read(metadata: &Metadata) -> Option<SourceFormat> {
        let Some(Value::Map(m)) = metadata.get(SOURCE_FORMAT) else { return None };
        let text = |k: &str| match m.get(k) {
            Some(Value::Str(s)) => Some(s.clone()),
            _ => None,
        };
        let formats = match m.get("formats") {
            Some(Value::List(l)) => l.iter().filter_map(|v| v.as_str().map(str::to_owned)).collect(),
            _ => vec![],
        };
        Some(SourceFormat { formats, asked: text("asked"), detected: text("detected") })
    }

    fn value(&self) -> Value {
        let mut m = BTreeMap::from([(
            "formats".to_owned(),
            Value::List(self.formats.iter().map(|f| Value::Str(f.clone())).collect()),
        )]);
        for (k, v) in [("asked", &self.asked), ("detected", &self.detected)] {
            if let Some(v) = v {
                m.insert(k.to_owned(), Value::Str(v.clone()));
            }
        }
        Value::Map(m)
    }
}

/// `detected h3.lora (musubi-tuner)`, `h3.lora, as asked`, or `detected sdxl.lora; using h3.lora
/// as asked`.
impl std::fmt::Display for SourceFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let formats = match self.formats.as_slice() {
            [] => "its own Diffusers or Transformers layout".to_owned(),
            some => some.join(", "),
        };
        match (&self.asked, &self.detected) {
            (None, _) => write!(f, "detected {formats}"),
            (Some(_), None) => write!(f, "{formats}, as asked"),
            (Some(_), Some(detected)) => write!(f, "detected {detected}; using {formats} as asked"),
        }
    }
}

/// What a convert reports; the header's metadata comes from it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Imported {
    pub format: SourceFormat,
    /// The sources, as [`remote::recorded`] says them.
    pub sources: Vec<String>,
    /// Each pinned reference that supplied run data the source lacks, with the paths.
    pub filled: Vec<(String, Vec<String>)>,
    /// Each component's source safetensors `__metadata__` (LoRA training fields, `format`, …).
    pub file_metadata: BTreeMap<String, BTreeMap<String, String>>,
    /// The family it was verified as, if any.
    pub family: Option<crate::family::Record>,
    /// Each LoRA component's base, by the LoRA component.
    pub adapters: BTreeMap<String, crate::family::Adapter>,
    /// What the family check found, a line each.
    pub notes: Vec<String>,
}

impl Imported {
    /// The header's loading metadata: `source`, `source_format`, `filled`, each component's
    /// `__metadata__`, and the verified `family` and `adapter`s.
    pub(crate) fn metadata(&self) -> Metadata {
        let text = |s: &str| Value::Str(s.to_owned());
        let texts = |l: &[String]| Value::List(l.iter().map(|s| text(s)).collect());
        let one = |mut l: Vec<Value>| match l.len() {
            1 => l.remove(0),
            _ => Value::List(l),
        };
        let mut out = Metadata::new();
        out.insert(
            SOURCE.into(),
            one(self.sources.iter().map(|s| text(s)).collect()),
        );
        out.insert(SOURCE_FORMAT.into(), self.format.value());
        let filled = (self.filled.iter()).map(|(from, files)| {
            Value::Map(BTreeMap::from([
                ("from".to_owned(), text(from)),
                ("files".to_owned(), texts(files)),
                (
                    "note".to_owned(),
                    text("run data the source lacks, from a pinned reference"),
                ),
            ]))
        });
        if !self.filled.is_empty() {
            out.insert(FILLED.into(), one(filled.collect()));
        }
        if !self.file_metadata.is_empty() {
            let strings = |m: &BTreeMap<String, String>| {
                Value::Map(m.iter().map(|(k, v)| (k.clone(), text(v))).collect())
            };
            let by_component = (self.file_metadata.iter()).map(|(c, m)| (c.clone(), strings(m)));
            out.insert(FILE_METADATA.into(), Value::Map(by_component.collect()));
        }
        if let Some(family) = &self.family {
            out.insert(crate::family::FAMILY.into(), family.value());
        }
        if !self.adapters.is_empty() {
            out.insert(crate::family::ADAPTER.into(), crate::family::Adapter::value_all(&self.adapters));
        }
        out
    }
}

/// One import: its sources, how to convert them, where to stage, and how to report and stop.
pub struct Request<'a> {
    pub sources: &'a [String],
    /// The format to convert with ([`AS_IS`]: none); required for a table whose layout headers
    /// cannot tell from another's when the source declares none of its producers. Absent: detected.
    pub converter: Option<&'a str>,
    /// The source's Diffusers weights variant (`fp16`), when a folder has several.
    pub source_variant: Option<&'a str>,
    /// The component a LoRA was trained on, as its uploader says (`--trained-on`).
    pub trained_on: Option<&'a str>,
    /// It's for a run, of a package that loads these: one that can't run is refused before its weights are downloaded. Else it's stored as it is.
    pub to_run: Option<&'a Archs>,
    /// What components are, by name (`*`: the only one with weights), in place of what they are detected as.
    pub archs: &'a BTreeMap<String, String>,
    pub access: &'a Access,
    /// The store's tmp directory.
    pub tmp: &'a Path,
    pub progress: &'a (dyn Fn(&str, u64, u64) + Sync),
    /// Asked before members/tensors and while network work is pending. True stops before
    /// finalization begins; an already-started commit cannot be undone.
    pub stop: Option<&'a (dyn Fn() -> bool + Sync)>,
}

fn stopped(req: &Request) -> Result<()> {
    remote::Scope::new(req.access, req.stop).check()
}

fn digest(parts: &[&str]) -> String {
    crate::sha256::hex_digest(parts.join("\n").as_bytes())
}

/// Lands `members` under `area`: `(path, local file)` pairs.
fn land(
    members: &[remote::Member],
    area: &Path,
    req: &Request<'_>,
) -> Result<Vec<(String, PathBuf)>> {
    let access = remote::Scope::new(req.access, req.stop);
    let progress = req.progress;
    let total = members.iter().filter_map(|m| m.length).sum();
    let mut done = 0;
    let mut out = Vec::new();
    // Bytes are told as they land, at most once a tick: a large member is never silent.
    let mut told = std::time::Instant::now();
    for m in members {
        access.check()?;
        progress("downloading", done, total);
        access.check()?;
        let mut landed = |bytes| {
            if told.elapsed() >= std::time::Duration::from_millis(250) {
                told = std::time::Instant::now();
                progress("downloading", done + bytes, total);
            }
        };
        out.push((m.path.clone(), access.land(m, &area.join(&m.path), &mut landed)?));
        done += m.length.unwrap_or(0);
    }
    progress("downloading", done, total);
    access.check()?;
    Ok(out)
}

/// A remote weights file larger than this lands only its header before the family check.
const HEADER_FIRST: u64 = 64 << 20;

fn header_first(m: &remote::Member) -> bool {
    matches!(m.at, remote::At::Remote { .. })
        && (m.path.ends_with(".safetensors") || is_gguf(&m.path))
        && m.length.is_some_and(|l| l > HEADER_FIRST)
}

/// Each member as the scan reads it, landed under `area`: a large remote weights file only
/// its header (the prefix its download later resumes from, by range), every other member whole.
fn heads(members: &[remote::Member], area: &Path, req: &Request<'_>) -> Result<Vec<source::Head>> {
    let whole: Vec<remote::Member> = members.iter().filter(|m| !header_first(m)).cloned().collect();
    let landed: BTreeMap<String, PathBuf> = land(&whole, area, req)?.into_iter().collect();
    let mut out = Vec::new();
    for (n, m) in members.iter().enumerate() {
        stopped(req)?;
        let remote = matches!(m.at, remote::At::Remote { .. }).then(|| m.clone());
        let local = match landed.get(&m.path) {
            Some(local) => local.clone(),
            None => {
                (req.progress)("reading headers", n as u64, members.len() as u64);
                header_prefix(m, &area.join(&m.path), req)?
            }
        };
        let length = match (header_first(m), m.length) {
            (true, Some(length)) => length,
            _ => std::fs::metadata(&local).map_err(|e| crate::err::classify_io(format!("read {}", local.display()), e))?.len(),
        };
        out.push(source::Head { path: m.path.clone(), local, length, remote });
    }
    Ok(out)
}

/// A remote file's first bytes, kept in `file` as far as they were asked for.
struct Prefix<'a> {
    member: &'a remote::Member,
    access: &'a Access,
    dest: &'a Path,
    file: std::fs::File,
}

impl gguf::At for Prefix<'_> {
    fn size(&self) -> u64 {
        self.member.length.unwrap_or(0)
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        use platform::durable::FileAt as _;
        use std::io::Write as _;
        let io = |e| crate::err::classify_io(format!("write {}", self.dest.display()), e);
        let (have, to) = (self.file.metadata().map_err(io)?.len(), offset + buf.len() as u64);
        if have < to {
            let bytes = remote::read_range(self.member, have, to, self.access)?;
            (&self.file).write_all(&bytes).map_err(io)?;
        }
        self.file.read_exact_at(buf, offset).map_err(io)
    }
}

/// A remote weights file's first bytes at `dest`, through its header: what is there already
/// is kept, the rest of the header read by range.
fn header_prefix(m: &remote::Member, dest: &Path, req: &Request<'_>) -> Result<PathBuf> {
    use gguf::At as _;
    let io = |e| crate::err::classify_io(format!("write {}", dest.display()), e);
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent).map_err(io)?;
    }
    let file = std::fs::OpenOptions::new().create(true).read(true).append(true).open(dest).map_err(io)?;
    let prefix = Prefix { member: m, access: req.access, dest, file };
    if is_gguf(&m.path) {
        gguf::read(&prefix)?;
        return Ok(dest.to_path_buf());
    }
    let mut n = [0u8; 8];
    prefix.read_at(0, &mut n)?;
    let n = u64::from_le_bytes(n);
    if n > 100 << 20 || m.length.is_some_and(|l| 8 + n > l) {
        return refuse(Code::CARRIER_GEOMETRY, format!("{}: header length {n} outside the file", m.path));
    }
    prefix.read_at(8, &mut vec![0; n as usize])?;
    Ok(dest.to_path_buf())
}

fn folder(path: &str) -> &str {
    path.rsplit_once('/').map_or("", |(f, _)| f)
}

fn name(path: &str) -> &str {
    path.rsplit_once('/').map_or(path, |(_, n)| n)
}

fn join(folder: &str, path: &str) -> String {
    match folder {
        "" => path.to_owned(),
        f => format!("{f}/{path}"),
    }
}

fn is_gguf(path: &str) -> bool {
    path.to_ascii_lowercase().ends_with(".gguf")
}

/// Library versions by library, as configs record them.
pub(crate) type Versions = BTreeMap<String, String>;

/// Lands `docs` (a pinned reference's) and adds each at `into/<path>` where `files` has none;
/// the paths added. Every library version a landed config records joins `versions`.
fn fill(
    docs: &[remote::Member],
    into: &str,
    area: &Path,
    req: &Request,
    files: &mut BTreeMap<String, Vec<u8>>,
    versions: &mut Versions,
) -> Result<Vec<String>> {
    let mut added = Vec::new();
    for (path, local) in land(docs, area, req)? {
        let path = join(into, &path);
        let bytes = std::fs::read(&local)
            .map_err(|e| crate::err::classify_io(format!("read {path}"), e))?;
        if let Ok(config) = serde_json::from_slice::<Config>(&bytes) {
            for (library, version) in recorded(&config) {
                versions.entry(library).or_insert(version);
            }
        }
        if !files.contains_key(&path) {
            files.insert(path.clone(), bytes);
            added.push(path);
        }
    }
    Ok(added)
}

/// The configs, tokenizers and license at the root of the repository a GGUF names as its
/// source, added in the GGUF's folder `into` where the source has none: the pinned reference
/// and the paths added.
fn gguf_documents(
    reference: &str,
    into: &str,
    req: &Request,
    area: &Path,
    files: &mut BTreeMap<String, Vec<u8>>,
    versions: &mut Versions,
) -> Result<(String, Vec<String>)> {
    let listing = remote::Scope::new(req.access, req.stop).list(&remote::parse(reference)?)?;
    let pin = listing.pinned.clone();
    let read = |m: &remote::Member| remote::Scope::new(req.access, req.stop).read_small(m);
    let docs: Vec<remote::Member> = remote::select(listing, None, remote::Files::Configs, &read)?
        .into_iter()
        .filter(|m| !remote::weights(&m.path) && folder(&m.path).is_empty())
        .collect();
    let added = fill(&docs, into, &area.join("gguf-reference"), req, files, versions)?;
    Ok((pin, added))
}

/// The model's files: every non-weight file of the source, byte-exact at its path, except a
/// converted folder's `config.json` (the foreign layout's, unless its table keeps it); each
/// table's reference (its index, the produced components' configs and the asset folders) where
/// the source has none; the tables' inline files. With each reference that filled some, and the
/// paths, and the library versions the references record.
type Documents = (BTreeMap<String, Vec<u8>>, Vec<(String, Vec<String>)>, Versions);

fn documents(
    set: &source::SourceSet,
    recognized: &engine::Recognized,
    planned: &[engine::Planned],
    req: &Request,
    area: &Path,
) -> Result<Documents> {
    let tables = tables();
    let converted: Vec<&str> = (recognized.claims.iter())
        .filter(|c| !tables[c.table].keep_config)
        .map(|c| set.groups[c.group].folder.as_str())
        .collect();
    let raw: Vec<usize> = recognized
        .tables
        .iter()
        .flat_map(|t| &tables[*t].components)
        .flat_map(|c| &c.rows)
        .filter_map(|r| match &r.source {
            engine::Src::Raw(raw) => set.find_raw(&raw.sha256, raw.length).map(|(f, _)| f),
            engine::Src::Key(_) => None,
        })
        .collect();
    let mut files = BTreeMap::new();
    for p in &set.plain {
        let foreign = converted.contains(&folder(&p.path)) && name(&p.path) == CONFIG_FILE;
        if !raw.contains(&p.file) && !foreign && !is_gguf(&p.path) {
            files.insert(p.path.clone(), set.read_plain(p)?);
        }
    }
    let produced: Vec<&str> = planned.iter().map(|p| p.component.as_str()).collect();
    let (mut filled, mut versions) = (Vec::new(), Versions::new());
    for t in &recognized.tables {
        let table = &tables[*t];
        if let Some(reference) = &table.reference {
            let listing =
                remote::Scope::new(req.access, req.stop).list(&remote::parse(reference)?)?;
            let pin = listing.pinned.clone();
            let read = |m: &remote::Member| remote::Scope::new(req.access, req.stop).read_small(m);
            let selected = remote::select(listing, None, remote::Files::Configs, &read)?;
            let weighted: Vec<&str> = selected
                .iter()
                .filter(|m| remote::weights(&m.path))
                .map(|m| folder(&m.path))
                .collect();
            let docs: Vec<remote::Member> = selected
                .iter()
                .filter(|m| {
                    let f = folder(&m.path);
                    !remote::weights(&m.path)
                        && (f.is_empty() || produced.contains(&f) || !weighted.contains(&f))
                })
                .cloned()
                .collect();
            let added = fill(&docs, "", &area.join("reference"), req, &mut files, &mut versions)?;
            if !added.is_empty() {
                filled.push((pin, added));
            }
        }
        for (path, doc) in &table.files {
            files.insert(path.clone(), serde_json::to_vec(doc).expect("a JSON value"));
        }
    }
    for c in &recognized.claims {
        let Some(field) = &tables[c.table].components[c.component].config_from else { continue };
        let group = &set.groups[c.group];
        let path = format!("{}/{CONFIG_FILE}", c.name);
        let Some(text) = group.metadata.get(field) else {
            return refuse(Code::MISSING_FIELD, format!("{}: no `{field}` in its metadata, which holds {}'s config", group.label(), c.name));
        };
        parse_config(&path, text.as_bytes())?;
        files.insert(path, text.as_bytes().to_vec());
    }
    Ok((files, filled, versions))
}

/// Maps a source's non-weight `files` to D10 for the components `tensored` (in construction
/// order):
/// - `model_index.json` is the pipeline: class `diffusers` `_class_name`, config the parsed JSON.
///   Each entry `name: [library, Class]` is a component in folder `name`, tensors or not
///   (schedulers, tokenizers, processors), of that library and class as written; a component
///   it names no class for has the unknown class.
/// - Without one, a Diffusers modular pipeline's [`MODULAR_INDEX`] (a repo file) names its
///   component folders the same way, tensors or not.
/// - Without either, a component named [`ROOT_COMPONENT`] owns the root (a Transformers folder,
///   or a root config beside other components: the model's own config).
/// - Without a pipeline, a component's class is its config's ([`config_class`]).
/// - A pair's library is its package for a dotted module path, and `diffusers` for a Diffusers
///   pipeline module (`stable_diffusion`) ([`class_of`]). A class's version is its own config's
///   for its library (`_diffusers_version`, `transformers_version`), else one another config of
///   the model records for that library, else `reference`'s (the converter's pinned reference
///   configs), else `""`.
/// - In a component's folder, the first of [`CONFIGS`] is its config, and the other run files
///   ([`run_data`]) its assets.
/// - Every other file is a repo file. A component with no tensors, config or assets is none.
pub(crate) fn layout(
    mut files: BTreeMap<String, Vec<u8>>,
    tensored: &[String],
    reference: &Versions,
) -> Result<Layout> {
    let mut pipeline = match files.remove(PIPELINE_FILE) {
        Some(bytes) => {
            let config = parse_config(PIPELINE_FILE, &bytes)?;
            let class = (config.get("_class_name").and_then(ConfigValue::as_str))
                .map_or_else(ClassRef::default, |c| ClassRef::new("diffusers", "", c));
            Some(Pipeline { class, config })
        }
        None => None,
    };
    let listed: BTreeMap<String, ClassRef> = (pipeline.iter())
        .flat_map(|p| &p.config)
        .filter(|(name, _)| !name.starts_with('_'))
        .filter_map(|(name, row)| match row.as_array()?.as_slice() {
            [library, class, ..] => Some((
                name.clone(),
                ClassRef::new(library.as_str()?, "", class.as_str()?),
            )),
            _ => None,
        })
        .collect();
    let modular = match (&pipeline, files.get(MODULAR_INDEX)) {
        (None, Some(bytes)) => remote::index_folders(bytes)?,
        _ => Vec::new(),
    };
    let mut names = tensored.to_vec();
    let rest: BTreeSet<&String> = listed.keys().chain(&modular).filter(|n| !tensored.contains(n)).collect();
    names.extend(rest.into_iter().cloned());
    let root_config = !files.contains_key(MODULAR_INDEX) && CONFIGS.iter().any(|c| files.contains_key(*c));
    let root_data = files.keys().any(|p| run_data(p) && !names.iter().any(|n| p.starts_with(&format!("{n}/"))));
    let root = (names.is_empty() || names.iter().any(|n| n == ROOT_COMPONENT) || root_config || root_data)
        && !files.keys().any(|p| p.starts_with("model/"));
    if root && !names.iter().any(|n| n == ROOT_COMPONENT) {
        names.push(ROOT_COMPONENT.into());
    }
    let mut components = Vec::new();
    let owners = names.clone();
    for name in names {
        let at = if root && name == ROOT_COMPONENT {
            ""
        } else {
            name.as_str()
        };
        let inside = |p: &str| match at {
            "" => Some(p.to_owned()).filter(|p| !owners.iter().any(|other| other != ROOT_COMPONENT && p.starts_with(&format!("{other}/")))),
            f => (p.strip_prefix(f)?.strip_prefix('/')).map(str::to_owned),
        };
        let mine: Vec<(String, String)> = (files.keys())
            .filter_map(|p| Some((p.clone(), inside(p)?)))
            .filter(|(_, rel)| run_data(rel))
            .collect();
        let mut assets: BTreeMap<String, Vec<u8>> = (mine.into_iter())
            .map(|(path, rel)| (rel, files.remove(&path).expect("listed")))
            .collect();
        let file = CONFIGS.iter().find(|c| assets.contains_key(**c));
        let config = match file {
            Some(f) => parse_config(&join(at, f), &assets.remove(*f).expect("found"))?,
            None => Config::new(),
        };
        if file.is_none() && assets.is_empty() && !tensored.contains(&name) {
            continue;
        }
        let class = match (&pipeline, file) {
            (Some(_), _) => listed.get(&name).cloned().unwrap_or_default(),
            (None, Some(f)) => config_class(f, &config),
            (None, None) => ClassRef::default(),
        };
        components.push(Folder {
            arch: String::new(),
            class,
            name,
            config,
            config_file: file.filter(|f| **f != CONFIG_FILE).map(|f| f.to_string()),
            assets,
        });
    }
    let mut versions = Versions::new();
    let configs = pipeline.iter().map(|p| &p.config).chain(components.iter().map(|c| &c.config));
    for (library, version) in configs.flat_map(recorded).chain(reference.clone()) {
        versions.entry(library).or_insert(version);
    }
    let pipeline_read = pipeline.is_some();
    let classes = (pipeline.iter_mut().map(|p| (&mut p.class, &p.config)))
        .chain(components.iter_mut().map(|c| (&mut c.class, &c.config)));
    for (class, config) in classes.filter(|(class, _)| !class.is_unknown()) {
        let model = class_of(&class.library, &class.name, &versions, pipeline_read);
        let mut own = recorded(config).filter(|(library, _)| *library == model.library);
        let version = own.next().map_or(model.version, |(_, version)| version);
        *class = ClassRef { version, ..model };
    }
    Ok(Layout {
        pipeline,
        components,
        files,
    })
}

/// A class from its library and name, at the version `versions` (the model's: its configs'
/// records, then the converter reference's) holds for that library, else `""`. An empty library
/// is the unknown class.
///
/// Only a Diffusers `model_index.json` pair (`model_index`) is reinterpreted: a dotted module
/// path is its top-level package (`minimax_h3.pipeline` is `minimax_h3`), and a library that is
/// not installed (`diffusers`, `transformers`, or one `versions` holds) is a Diffusers pipeline
/// module (`stable_diffusion`, `kandinsky`), so `diffusers`. Any other source keeps its library
/// as written: an unknown library never becomes `diffusers`.
pub(crate) fn class_of(library: &str, name: &str, versions: &Versions, model_index: bool) -> ClassRef {
    let installed = matches!(library, "diffusers" | "transformers") || versions.contains_key(library);
    let library = match (model_index, library.split_once('.')) {
        _ if library.is_empty() => return ClassRef::default(),
        (true, Some((package, _))) => package,
        (true, None) if !installed => "diffusers",
        _ => library,
    };
    ClassRef::new(library, versions.get(library).map_or("", String::as_str), name)
}

/// The library versions a config records: `_<library>_version` or `<library>_version` keys
/// (`_diffusers_version`, `transformers_version`).
fn recorded(config: &Config) -> impl Iterator<Item = (String, String)> + '_ {
    config.iter().filter_map(|(key, value)| {
        let library = key.strip_suffix("_version")?;
        let library = library.strip_prefix('_').unwrap_or(library);
        Some((library.to_owned(), value.as_str()?.to_owned())).filter(|(l, v)| !l.is_empty() && !v.is_empty())
    })
}

/// The lane an import is labelled: its main dtype or scheme by stored bytes (`bf16`,
/// `fp8.rowwise`), `files` when it has no tensors.
pub(crate) fn main_lane<'a>(
    tensors: impl Iterator<Item = (&'a Dtype, Option<&'a Encoding>, u64)>,
) -> String {
    let mut bytes: BTreeMap<String, u64> = BTreeMap::new();
    for (dtype, encoding, n) in tensors {
        let name = encoding.map_or_else(|| dtype.name().to_ascii_lowercase(), |e| e.scheme.clone());
        *bytes.entry(name).or_default() += n;
    }
    (bytes.into_iter().max_by_key(|(_, n)| *n)).map_or_else(|| "files".to_owned(), |(name, _)| name)
}

/// Run data: a file a component loads or runs with (tokenizers and their vocabularies,
/// generation and preprocessor configs, chat templates). Docs, code and images are not.
fn run_data(path: &str) -> bool {
    let lower = name(path).to_ascii_lowercase();
    let doc = ["readme", "license", "licence", "notice", "copying"];
    !doc.iter().any(|d| lower.starts_with(d))
        && ![PIPELINE_FILE, MODULAR_INDEX].contains(&lower.as_str())
        && !lower.starts_with('.')
        && ![".md", ".rst", ".pdf", ".png", ".jpg", ".jpeg", ".webp", ".gif", ".svg", ".mp4", ".mp3", ".wav",
            ".py", ".pyc", ".so", ".dll", ".dylib", ".sh", ".js", ".ts", ".html", ".css"]
            .iter()
            .any(|e| lower.ends_with(e))
}

/// A source collection is not a model identity. Shards already form one group; multiple
/// groups need a pipeline's explicit component relationship, or one model table that lays
/// out every group as its components (RelayVSR's two files), and independent adapters need
/// an individual selection even when their architectures and tensor keys are identical.
fn one_model(set: &source::SourceSet, recognized: &engine::Recognized, tables: &[engine::Table]) -> Result<()> {
    if set.groups.len() <= 1 { return Ok(()) }
    if let ([table], []) = (recognized.tables.as_slice(), recognized.unclaimed.as_slice()) {
        if tables[*table].lora.is_none() { return Ok(()) }
    }
    let labels = || set.groups.iter().map(source::Group::label).collect::<Vec<_>>().join(", ");
    let adapters = set.groups.iter().filter(|g| g.tensors.keys().any(|key|
        lora::peft_key(key).is_some_and(|key| key.contains(".lora_A")) || key.contains(".lora_down"))).count();
    let indexes: Vec<_> = set.plain.iter().filter(|p| [PIPELINE_FILE, MODULAR_INDEX].contains(&name(&p.path))).collect();
    let mut relationship = false;
    for index in indexes {
        let folders = remote::index_folders(&set.read_plain(index)?)?;
        let base = folder(&index.path);
        let mut seen = BTreeSet::new();
        if set.groups.iter().all(|g| {
            let relative = if base.is_empty() { Some(g.folder.as_str()) } else { g.folder.strip_prefix(&format!("{base}/")) };
            relative.is_some_and(|relative| folders.iter().any(|f| f == relative)) && seen.insert(&g.folder)
        }) {
            relationship = true;
            break;
        }
    }
    if adapters > 1 || !relationship {
        return refuse(Code::MISSING_FIELD, format!(
            "source has multiple model selections: {}. Select one weight file or indexed checkpoint by its path; independent models and LoRAs need separate destination models", labels()));
    }
    Ok(())
}

/// A config file as structured JSON: floats and `null` kept.
fn parse_config(path: &str, bytes: &[u8]) -> Result<Config> {
    serde_json::from_slice(bytes).map_err(|e| Refusal {
        code: Code::MALFORMED_JSON,
        detail: format!("{path}: {e}"),
    })
}

/// A component's class without a pipeline, from its config file: Transformers'
/// `architectures[0]`, Diffusers' `_class_name`, a tokenizer config's `tokenizer_class`; the
/// unknown class when it names none. [`layout`] adds the version.
fn config_class(file: &str, config: &Config) -> ClassRef {
    let text = |key: &str| config.get(key).and_then(ConfigValue::as_str);
    let first = (config.get("architectures").and_then(ConfigValue::as_array))
        .and_then(|a| a.first()?.as_str());
    match (first, text("_class_name"), text("tokenizer_class")) {
        (Some(c), _, _) => ClassRef::new("transformers", "", c),
        (_, Some(c), _) => ClassRef::new("diffusers", "", c),
        (_, _, Some(c)) if file == "tokenizer_config.json" => ClassRef::new("transformers", "", c),
        _ => ClassRef::default(),
    }
}

/// Imports `req` into a committed cozytensors in `store`: (its header, the source's repo files). With
/// `key`, an interrupted import resumes: the tensors its journal holds are not converted again.
pub fn into_store(store: &crate::store::Store, req: &Request, key: Option<&str>) -> Result<(crate::format::ObjectRef, std::collections::BTreeMap<String, crate::format::ObjectRef>)> {
    if req.sources.len() != 1 && req.sources.iter().any(|s| s.split(['?', '#']).next().is_some_and(|s| s.ends_with(".cozytensors"))) {
        return refuse(Code::MISSING_FIELD, "select exactly one native .cozytensors checkpoint; combining native artifacts requires an explicit composition");
    }
    if let [source] = req.sources {
        let spec = remote::parse(source)?;
        let native = match &spec {
            remote::Spec::Local(path) => path.is_file() && path.extension().is_some_and(|e| e == "cozytensors"),
            remote::Spec::Hf { path, .. } => path.ends_with(".cozytensors"),
            remote::Spec::Url(url) => url.split(['?', '#']).next().is_some_and(|p| p.ends_with(".cozytensors")),
            _ => false,
        };
        if native {
            if req.converter.is_some() || req.source_variant.is_some() || req.trained_on.is_some() || !req.archs.is_empty() {
                return refuse(Code::MISSING_FIELD, "a native .cozytensors checkpoint is admitted unchanged; converter, source variant, trained-on and arch options do not apply");
            }
            let access = remote::Scope::new(req.access, req.stop);
            access.check()?;
            let (path, downloaded, _lock) = match &spec {
                remote::Spec::Local(path) => (path.clone(), false, None),
                _ => {
                    let listing = access.list(&spec)?;
                    let mut selected = listing.members.iter().filter(|m| m.path.ends_with(".cozytensors") && (listing.root.is_empty() || listing.root == m.path));
                    let Some(member) = selected.next().filter(|_| selected.next().is_none()) else {
                        return refuse(Code::MISSING_FIELD, "select one complete .cozytensors file by its source path");
                    };
                    let dest = req.tmp.join("checkpoint-files").join(format!("{}.cozytensors", digest(&[&listing.pinned, &member.path])));
                    std::fs::create_dir_all(dest.parent().expect("staging directory")).map_err(|e| crate::err::classify_io("create native checkpoint staging", e))?;
                    let lock = platform::lock::LockFile::new(dest.with_extension("lock")).lock(platform::lock::Kind::Exclusive)
                        .map_err(|e| crate::err::classify_io("lock native checkpoint staging", std::io::Error::other(e.to_string())))?;
                    let mut progress = |done| (req.progress)("downloading checkpoint", done, member.length.unwrap_or(0));
                    (access.land(member, &dest, &mut progress)?, true, Some(lock))
                }
            };
            let tree = store.admit_file(&path, "model").map_err(Error::refusal)?;
            access.check()?;
            let header = store.tree(&tree).map_err(Error::refusal)?.header().map_err(|e| Error::Format(e).refusal())?.1.clone();
            if downloaded { std::fs::remove_file(&path).map_err(|e| crate::err::classify_io("remove native checkpoint staging", e))?; }
            return Ok((header, BTreeMap::new()));
        }
    }
    let mut writer = crate::writer_for_store(store, None, key).map_err(crate::store::Error::refusal)?;
    convert(req, &mut writer)?;
    let header = writer.committed().cloned().expect("an import commits");
    Ok((header, writer.repo_files().clone()))
}

pub(crate) fn convert(req: &Request, sink: &mut dyn Sink) -> Result<Imported> {
    let progress = req.progress;
    stopped(req)?;
    progress("resolving", 0, 0);
    stopped(req)?;
    let mut pinned = Vec::new();
    let mut recorded = Vec::new();
    let mut members: Vec<remote::Member> = Vec::new();
    for raw in req.sources {
        let spec = remote::parse(raw)?;
        let listing = remote::Scope::new(req.access, req.stop).list(&spec)?;
        let (pin, exact) = (listing.pinned.clone(), listing.exact);
        let read = |m: &remote::Member| remote::Scope::new(req.access, req.stop).read_small(m);
        let ggufs: Vec<String> = (listing.members.iter()).map(|m| m.path.clone()).filter(|p| is_gguf(p)).collect();
        // One model's folder deeper in its repository is its component, named by its last part (`models/image_encoder`
        // is `image_encoder`, as a top folder `vae` is `vae`); a file is its folder's.
        let above = format!("{}/", folder(if listing.exact { folder(&listing.root) } else { listing.root.as_str() }));
        let mut selected = remote::select(listing, req.source_variant, remote::Files::All, &read)?;
        if let (true, Some(taken)) = (ggufs.len() > 1, selected.iter().find(|m| is_gguf(&m.path))) {
            let others = ggufs.iter().filter(|p| **p != taken.path).map(String::as_str).collect::<Vec<_>>().join(", ");
            progress(&format!("warning: {} GGUF files: taking {}. Name another by its path to take it instead: {others}", ggufs.len(), taken.path), 0, 0);
        }
        for m in &mut selected {
            m.path = m.path.strip_prefix(above.as_str()).unwrap_or(&m.path).to_owned();
        }
        recorded.extend(remote::recorded(&spec, (&pin, exact), &selected));
        pinned.push(pin);
        for m in selected {
            match members.iter().find(|o| o.path == m.path) {
                None => members.push(m),
                Some(o) if o.sha256.is_some() && o.sha256 == m.sha256 => {}
                Some(_) if remote::weights(&m.path) => {
                    return refuse(
                        Code::DUPLICATE_KEY,
                        format!("two sources both hold {} with other bytes", m.path),
                    );
                }
                Some(_) => progress(&format!("warning: two sources both hold {}: keeping the first", m.path), 0, 0),
            }
        }
    }
    let id = digest(&[
        &pinned.join("\n"),
        req.source_variant.unwrap_or(""),
        req.converter.unwrap_or(""),
    ]);
    let area = req.tmp.join("import").join(&id[..32]);
    std::fs::create_dir_all(req.tmp.join("import"))
        .map_err(|e| crate::err::classify_io("create the import area", e))?;
    // One convert of a selection at a time: the kernel's lock, released when this ends.
    let _area = platform::lock::LockFile::new(area.with_extension("lock"))
        .lock(platform::lock::Kind::Exclusive)
        .map_err(|e| {
            crate::err::classify_io("lock the import area", std::io::Error::other(e.to_string()))
        })?;
    stopped(req)?;
    let heads = heads(&members, &area.join("source"), req)?;
    stopped(req)?;
    let mut set = source::SourceSet::scan(&heads)?;
    set.access = Some(req.access.clone());
    // What folding and normalizing read of a file only its header is here holds: small integer
    // tensors (markers, stated shapes) and scalars (LoRA alphas).
    let small = |t: &source::Tensor| t.len <= 64 << 10;
    let read = |t: &source::Tensor| t.shape.is_empty() || matches!(t.dtype, Dtype::U8 | Dtype::I32 | Dtype::I64);
    set.read_ahead(|_, t| small(t) && read(t))?;
    let as_is = req.converter == Some(AS_IS);
    // Transformers' stacked experts as three banks a layer (`experts`), before any table reads the keys.
    let (mut split, mut magi_2) = (false, false);
    if !as_is {
        carriers::fold(&mut set)?;
        magi_2 = magi_2::split(&mut set);
        let experts = experts::split(&mut set)?;
        if let Some(warning) = experts.warning() {
            progress(&warning, 0, 0);
        }
        split = experts.any;
    }

    let tables = tables();
    let recognized = engine::recognize(&set, tables, req.converter)?;
    one_model(&set, &recognized, tables)?;
    // What detection alone finds, to tell a caller who named something else.
    let detected = req.converter.and_then(|asked| {
        let found = engine::recognize(&set, tables, None).ok()?;
        let names: Vec<&str> = found.tables.iter().map(|t| tables[*t].name.as_str()).collect();
        (!names.is_empty() && names != [asked]).then(|| found.formats(tables).join(", "))
    });
    let mut formats = match as_is {
        true => vec![AS_IS.to_owned()],
        false => recognized.formats(tables),
    };
    formats.extend(split.then(|| experts::FORMAT.to_owned()));
    formats.extend(magi_2.then(|| magi_2::FORMAT.to_owned()));
    // The source's own Diffusers or Transformers layout is canonical by definition.
    let canonical = set.plain.iter().any(|p| {
        let (folder, name) = p.path.rsplit_once('/').unwrap_or(("", &p.path));
        name.ends_with(PIPELINE_FILE)
            || (name == CONFIG_FILE && set.groups.iter().any(|g| g.folder == folder))
    });

    let ggufs: Vec<&source::Plain> = set.plain.iter().filter(|p| is_gguf(&p.path)).collect();
    let component = |f: &str, stem: &str| {
        let groups = set.groups.iter().filter(|o| o.folder == f).count();
        let shared = groups + ggufs.iter().filter(|p| folder(&p.path) == f).count() > 1;
        match (f, shared) {
            ("", false) => ROOT_COMPONENT.to_string(),
            ("", true) => stem.to_owned(),
            (f, false) => f.to_string(),
            (f, true) => format!("{f}/{stem}"),
        }
    };
    let identity = |g: &source::Group| component(&g.folder, &g.stem);
    let mut ignored = Vec::new();
    let mut planned = engine::plan(&set, tables, &recognized, &identity, &mut ignored)?;
    let (mut files, mut filled, mut versions) = documents(&set, &recognized, &planned, req, &area)?;
    let sources: BTreeMap<String, &source::Group> = (recognized.claims.iter())
        .map(|c| (c.name.clone(), &set.groups[c.group]))
        .chain((recognized.unclaimed.iter()).map(|g| (identity(&set.groups[*g]), &set.groups[*g])))
        .collect();
    let mut adapters = match as_is {
        true => BTreeMap::new(),
        false => {
            let mut tabled: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
            for c in &recognized.claims {
                let carried = &tables[c.table].components[c.component].modules_to_save;
                tabled.entry(c.name.clone()).or_default().extend(carried.iter().cloned());
            }
            lora::normalize(&mut planned, &sources, &tabled, &mut files, &set)?
        }
    };
    // An adapter nothing can apply is refused, never stored for nothing: another LyCORIS kind, or kohya's
    // flattened names no table maps.
    for g in recognized.unclaimed.iter().filter(|_| !as_is) {
        let group = &set.groups[*g];
        if let Some(why) = lora::unusable(group) {
            let near = engine::closest(group, tables);
            let near = if near.is_empty() { String::new() } else { format!("; nearest {}", near.join(", ")) };
            return refuse(Code::ADAPTER_TARGET_UNSUPPORTED, format!(
                "{}: {why}{near}. Keep it unconverted (--source-format {AS_IS}) only for code that reads it raw",
                group.label()));
        }
    }
    // A PEFT adapter's keys are its base model's module names: canonical once unwrapped.
    let peft = |g: &usize| adapters.get(&identity(&set.groups[*g])).is_some_and(|a| a.stated);
    if !as_is && recognized.unclaimed.iter().any(peft) {
        formats.push("peft.lora".into());
    }
    // What no format reads, and why, by component.
    let mut unknown: Vec<(String, String)> = Vec::new();
    if !canonical {
        for g in recognized.unclaimed.iter().filter(|g| !peft(g)) {
            let group = &set.groups[*g];
            let why = match engine::closest(group, tables).as_slice() {
                [] => format!("{}: no format knows any of its keys", group.label()),
                near => format!("{}: nearest {}", group.label(), near.join(", ")),
            };
            unknown.push((identity(group), why));
        }
    }
    // Each GGUF's tensors by its file and component, and its record by component and asset.
    let (mut ggufs_planned, mut records) = (Vec::new(), Vec::new());
    for p in &ggufs {
        let file = name(&p.path);
        let component = component(folder(&p.path), &file[..file.len() - ".gguf".len()]);
        let local = &set.files[p.file];
        let opened = File::open(local)
            .map_err(|e| crate::err::classify_io(format!("open {}", local.display()), e))?;
        let plan = gguf::plan(&gguf::read(&(&opened, p.len))?, &component)?;
        if !plan.normalized {
            let arch = plan.arch.as_deref().unwrap_or("no stated architecture");
            unknown.push((component.clone(), format!("{}: GGUF of {arch}, whose names no table maps", p.path)));
        }
        formats.extend(plan.arch.as_ref().map(|a| format!("gguf.{a}")));
        let into = match component.as_str() {
            ROOT_COMPONENT => folder(&p.path),
            own => own,
        };
        let record = format!("{file}.json");
        files.insert(join(into, &record), plan.meta.to_bytes());
        if let Some(reference) = &plan.reference {
            let (pin, added) = gguf_documents(reference, into, req, &area, &mut files, &mut versions)?;
            filled.extend((!added.is_empty()).then_some((pin, added)));
        }
        records.push((component.clone(), record, plan.meta));
        ggufs_planned.push((p.file, component, plan.tensors));
    }
    let mut tensored: Vec<String> = Vec::new();
    let names = (planned.iter().map(|p| &p.component)).chain(ggufs_planned.iter().map(|g| &g.1));
    for name in names {
        if !tensored.contains(name) {
            tensored.push(name.clone());
        }
    }
    stopped(req)?;
    let mut layout = layout(files, &tensored, &versions)?;
    for folder in &mut layout.components {
        if let Some(adapter) = adapters.remove(&folder.name) {
            (folder.config, folder.config_file) = (adapter.config, Some(lora::ADAPTER_CONFIG.into()));
        }
    }
    progress("checking its family", 0, 0);
    let checked = match as_is {
        true => verify::Checked::default(),
        false => verify::check(&mut verify::Input {
            set: &set,
            tables,
            recognized: &recognized,
            planned: &mut planned,
            layout: &layout,
            sources: &sources,
            gguf: !ggufs_planned.is_empty(),
            trained_on: req.trained_on,
            pinned: &pinned,
        })?,
    };
    set.forget_read_ahead();
    // What it was verified as, for the run's record.
    for note in &checked.notes {
        progress(&format!("family: {note}"), 0, 0);
    }
    for note in &ignored {
        progress(note, 0, 0);
    }
    // A mostly-BF16 component's stray F32 as BF16, unless its class's published rule keeps it (`keep`).
    if let Some(note) = (!as_is).then(|| keep::narrow(&mut planned, &layout.components)).flatten() {
        progress(&note, 0, 0);
    }
    let mut file_metadata: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
    let named = (recognized.claims.iter())
        .map(|c| (c.name.clone(), c.group))
        .chain(
            recognized
                .unclaimed
                .iter()
                .map(|g| (identity(&set.groups[*g]), *g)),
        );
    for (component, g) in named {
        let kept = (set.groups[g].metadata.iter())
            .filter(|(k, _)| !DECLARATIONS.contains(&k.as_str()))
            .map(|(k, v)| (k.clone(), v.clone()));
        file_metadata.entry(component).or_default().extend(kept);
    }
    file_metadata.retain(|_, m| !m.is_empty());
    let mut imported = Imported {
        format: SourceFormat {
            formats,
            asked: req.converter.map(str::to_owned),
            detected,
        },
        sources: recorded,
        filled,
        file_metadata,
        family: checked.family,
        adapters: checked.adapters,
        notes: checked.notes,
    };
    let mut inputs: BTreeMap<&str, Vec<held::Input>> = BTreeMap::new();
    for p in &planned {
        inputs.entry(&p.component).or_default().push(held::Input::Tensor(p));
    }
    for (file, component, tensors) in &ggufs_planned {
        inputs.entry(component).or_default().extend(tensors.iter().map(|t| held::Input::Gguf(*file, t)));
    }
    let held = held::hold(&mut layout.components, inputs, req.archs, &imported.metadata()).map_err(Error::refusal)?;
    // Where a run looks for a tokenizer before it takes a GGUF's own (strassen-model's `native_llm`).
    let another = layout.components.iter().any(|folder| {
        let has = |file: &str| ["", "processor/"].iter().any(|at| folder.assets.contains_key(&format!("{at}{file}")));
        has("tokenizer.json") || (has("vocab.json") && has("merges.txt"))
    });
    if !another && records.is_empty() && held.iter().any(|h| h.comp.name == "model" && h.arch.contains(".lm/")) {
        let paths = layout.components.iter().flat_map(|folder| folder.assets.keys());
        if let Some(folder) = paths.filter_map(|path| path.strip_suffix("/tokenizer.json")).next() {
            progress(&format!(
                "warning: its tokenizer is in {folder}/, and a chat looks for it only in the top folder and in processor/, so it can't run \
                 as it is. To run it, import a copy with the tokenizer's files in the top folder"
            ), 0, 0);
        }
    }
    for (component, record, meta) in records {
        if let Some(doubt) = meta.tokenizer_doubt().filter(|_| !another) {
            progress(&format!("warning: {}: {doubt}", record.trim_end_matches(".json")), 0, 0);
        }
        let kept = held.iter().find(|h| h.comp.name == component).map(held::Held::kept).unwrap_or_default();
        let folder = layout.components.iter_mut().find(|f| f.name == component);
        folder.expect("a GGUF's component").assets.insert(record, meta.stored(&kept).to_bytes());
    }
    // Paul, 09-28: a model nothing here knows is stored as it is, never refused. A package that reads its keys raw can
    // use it; one that cannot says so when it loads.
    let unrecognized: Vec<&held::Held> = held.iter().filter(|h| h.unrecognized && !as_is).collect();
    for h in &unrecognized {
        let (name, class) = (&h.comp.name, &h.comp.class.name);
        progress(&format!(
            "warning: this version doesn't know what {name:?}{} is, so it's stored as it is ({COZY_ARCH_UNRECOGNIZED}), and only \
             code that reads its own names can use it. If you know, import it again and say so: --arch \
             {name}=<namespace>/<major>, such as --arch {name}=alice/my_dit/1",
            if class.is_empty() { String::new() } else { format!(" ({class})") },
        ), 0, 0);
    }
    unknown.retain(|(component, _)| unrecognized.iter().any(|h| h.comp.name == *component));
    if !unknown.is_empty() {
        let built_in: Vec<&str> = tables.iter().map(|t| t.name.as_str()).collect();
        let why: Vec<&str> = unknown.iter().map(|(_, why)| why.as_str()).collect();
        progress(
            &format!(
                "warning: no format reads this layout: {}. Name one to see what the source lacks (--source-format \
                 <format>; built in: {})",
                why.join("; "),
                built_in.join(", ")
            ),
            0,
            0,
        );
        imported.format.formats.push(AS_IS.to_owned());
    }
    if let Some(archs) = req.to_run {
        held::runnable(&held, archs)?;
    }
    for note in held.iter().flat_map(held::Held::notes) {
        progress(&note, 0, 0);
    }
    stopped(req)?;
    // Nothing refused: the bulk lands, each download resuming from its header.
    let rest: Vec<remote::Member> = members.iter().filter(|m| header_first(m)).cloned().collect();
    land(&rest, &area.join("source"), req)?;
    stopped(req)?;
    sink.begin(&layout)?;
    let opened: Vec<File> = set
        .files
        .iter()
        .map(|f| {
            File::open(f).map_err(|e| crate::err::classify_io(format!("open {}", f.display()), e))
        })
        .collect::<Result<_>>()?;
    let total = held.iter().map(|h| h.plan.tensors.len() as u64).sum();
    let outs = held.iter().flat_map(|h| h.plan.tensors.iter().map(move |out| (h, out)));
    for (n, (h, out)) in outs.enumerate() {
        stopped(req)?;
        progress("converting", n as u64, total);
        stopped(req)?;
        let component = &h.comp.name;
        if sink.wants(component, out).map_err(Error::refusal)? {
            h.make(out, &opened, &mut |out, data| sink.put(component, out, data)).map_err(Error::refusal)?;
        }
    }
    // Reports completed conversion before publication: even the final progress callback
    // can refuse without committing a header. This is the final cooperative cancellation
    // boundary. Once commit starts, a
    // dropped future cannot promise to undo the writer's atomic finalization.
    progress("imported", total, total);
    stopped(req)?;
    sink.commit(imported.metadata(), &|done, total| progress("committing", done, total))?;
    drop(opened);
    match std::fs::remove_dir_all(&area) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
            return Err(crate::err::classify_io(
                format!("remove {}", area.display()),
                e,
            ));
        }
        _ => {}
    }
    Ok(imported)
}

#[cfg(test)]
mod tests {
    use std::io::Write as _;

    use serde_json::json;

    use super::{convert, plan, Access, Data, Layout, Request, Sink, AS_IS};
    use crate::err::{Code, Result};
    use crate::format::Metadata;

    fn safetensors(begin: u64, end: u64, payload: &[u8]) -> tempfile::NamedTempFile {
        let mut file = tempfile::Builder::new()
            .suffix(".safetensors")
            .tempfile()
            .unwrap();
        let head =
            serde_json::json!({"w": {"dtype": "U8", "shape": [1], "data_offsets": [begin, end]}})
                .to_string();
        file.write_all(&(head.len() as u64).to_le_bytes()).unwrap();
        file.write_all(head.as_bytes()).unwrap();
        file.write_all(payload).unwrap();
        file
    }

    #[derive(Default)]
    struct Collected {
        keys: Vec<String>,
        bytes: Vec<u8>,
        committed: bool,
        layout: Option<Layout>,
    }

    impl Sink for Collected {
        fn begin(&mut self, layout: &Layout) -> Result<()> {
            self.layout = Some(layout.clone());
            Ok(())
        }

        fn wants(&mut self, _: &str, _: &plan::Out) -> crate::store::Result<bool> {
            Ok(true)
        }

        fn put(&mut self, _: &str, out: &plan::Out, data: Data<'_>) -> crate::store::Result<()> {
            self.keys.push(out.key.clone());
            match data {
                Data::Plain(data) => drop(data.read_to_end(&mut self.bytes).unwrap()),
                Data::Encoded { parts, .. } => parts.into_iter().for_each(|p| drop(p.data.read_to_end(&mut self.bytes).unwrap())),
            }
            Ok(())
        }

        fn commit(&mut self, _: Metadata, _: &dyn Fn(u64, u64)) -> Result<()> {
            self.committed = true;
            Ok(())
        }
    }

    fn weights(path: &std::path::Path, keys: &[&str], value: u8) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let head: std::collections::BTreeMap<_, _> = keys.iter().enumerate().map(|(i, key)| (*key,
            serde_json::json!({"dtype":"U8", "shape":[1], "data_offsets":[i,i+1]}))).collect();
        let head = serde_json::to_vec(&head).unwrap();
        let mut file = std::fs::File::create(path).unwrap();
        file.write_all(&(head.len() as u64).to_le_bytes()).unwrap();
        file.write_all(&head).unwrap();
        file.write_all(&vec![value; keys.len()]).unwrap();
    }

    fn import_local(path: &std::path::Path, sink: &mut Collected) -> Result<super::Imported> {
        let tmp = tempfile::tempdir().unwrap();
        convert(&Request {
            sources: &[path.display().to_string()], converter: Some(AS_IS), source_variant: None,
            trained_on: None, to_run: None, archs: &Default::default(), access: &Access::default(), tmp: tmp.path(), progress: &|_, _, _| {}, stop: None,
        }, sink)
    }

    /// Transformers' files of Qwen3.6 35B-A3B, small: a layer's experts and the draft head's become the banks that the kernels take, each
    /// expert's gate rows and up rows apart.
    #[test]
    fn a_mixtures_experts_are_stored_as_the_kernels_take_them() {
        let dir = tempfile::tempdir().unwrap();
        let (experts, hidden, width) = (3_u8, 4_u64, 2_u64);
        let config = json!({"architectures": ["Qwen3_5MoeForConditionalGeneration"], "model_type": "qwen3_5_moe", "text_config": {
            "model_type": "qwen3_5_moe_text", "hidden_size": hidden, "num_hidden_layers": 1, "num_attention_heads": 1, "head_dim": 4, "vocab_size": 8,
            "num_experts": experts, "num_experts_per_tok": 2, "moe_intermediate_size": width, "shared_expert_intermediate_size": width, "mtp_num_hidden_layers": 1}});
        std::fs::write(dir.path().join("config.json"), config.to_string()).unwrap();
        // Of one byte an element: `from` + 16 for each expert, + 0 in gate, + 1 in up, + 2 in down.
        let gate_up = |from: u8| (0..experts).flat_map(|e| [[from + 16 * e; 8], [from + 16 * e + 1; 8]].concat()).collect::<Vec<u8>>();
        let down = |from: u8| (0..experts).flat_map(|e| [from + 16 * e + 2; 8]).collect::<Vec<u8>>();
        let e = u64::from(experts);
        let tensors = [
            ("model.language_model.embed_tokens.weight", vec![8, hidden], vec![9; 32]),
            ("model.language_model.layers.0.mlp.experts.down_proj", vec![e, hidden, width], down(0)),
            ("model.language_model.layers.0.mlp.experts.gate_up_proj", vec![e, 2 * width, hidden], gate_up(0)),
            ("model.language_model.layers.0.mlp.gate.weight", vec![e, hidden], vec![9; 12]),
            ("mtp.layers.0.mlp.experts.down_proj", vec![e, hidden, width], down(100)),
            ("mtp.layers.0.mlp.experts.gate_up_proj", vec![e, 2 * width, hidden], gate_up(100)),
            ("mtp.layers.0.mlp.gate.weight", vec![e, hidden], vec![9; 12]),
            ("mtp.layers.0.mlp.shared_expert.up_proj.weight", vec![width, hidden], vec![9; 8]),
            ("mtp.layers.0.mlp.shared_expert_gate.weight", vec![1, hidden], vec![9; 4]),
        ];
        let (mut head, mut data) = (serde_json::Map::new(), Vec::<u8>::new());
        for (key, shape, bytes) in tensors {
            head.insert(key.to_owned(), json!({"dtype": "U8", "shape": shape, "data_offsets": [data.len(), data.len() + bytes.len()]}));
            data.extend(bytes);
        }
        let head = serde_json::to_vec(&head).unwrap();
        std::fs::write(dir.path().join("model.safetensors"), [&(head.len() as u64).to_le_bytes()[..], &head, &data].concat()).unwrap();

        #[derive(Default)]
        struct Stored(std::collections::BTreeMap<String, (Vec<u64>, Vec<u8>)>, String);
        impl Sink for Stored {
            fn begin(&mut self, layout: &Layout) -> Result<()> {
                self.1 = layout.components.iter().map(|c| c.arch.clone()).collect::<Vec<_>>().join(" ");
                Ok(())
            }
            fn wants(&mut self, _: &str, _: &plan::Out) -> crate::store::Result<bool> {
                Ok(true)
            }
            fn put(&mut self, _: &str, out: &plan::Out, data: Data<'_>) -> crate::store::Result<()> {
                let Data::Plain(data) = data else { panic!("{} is encoded", out.key) };
                let mut bytes = Vec::new();
                data.read_to_end(&mut bytes).unwrap();
                self.0.insert(out.key.clone(), (out.shape.clone(), bytes));
                Ok(())
            }
            fn commit(&mut self, _: Metadata, _: &dyn Fn(u64, u64)) -> Result<()> {
                Ok(())
            }
        }
        let mut stored = Stored::default();
        convert(&Request {
            sources: &[dir.path().display().to_string()], converter: None, source_variant: None, trained_on: None,
            to_run: Some(&super::Archs::from([("model".to_owned(), vec!["cozy.qwen3_5_moe.lm/1".to_owned()])])), archs: &Default::default(),
            access: &Access::default(), tmp: &dir.path().join("staging"), progress: &|_, _, _| {}, stop: None,
        }, &mut stored).unwrap();
        assert!(stored.1.contains("cozy.qwen3_5_moe.lm/1"), "{}", stored.1);
        for (prefix, from) in [("blk.0", 0), ("mtp", 100)] {
            for (at, (role, shape)) in (0..).zip([("gate", [e, width, hidden]), ("up", [e, width, hidden]), ("down", [e, hidden, width])]) {
                let want = (0..experts).flat_map(|e| [from + 16 * e + at; 8]).collect::<Vec<u8>>();
                assert_eq!(stored.0[&format!("{prefix}.ffn_{role}_exps.weight")], (shape.to_vec(), want), "{prefix} {role}");
            }
            assert!(stored.0.contains_key(&format!("{prefix}.ffn_gate_inp.weight")));
        }
        assert!(stored.0.contains_key("mtp.ffn_up_shexp.weight") && stored.0.contains_key("mtp.ffn_gate_inp_shexp.weight"));
        assert!(!stored.0.keys().any(|key| key.contains("experts")), "{:?}", stored.0.keys());
    }

    /// An adapter no table converts is stored in the names the engine applies it by, as `migrate-v2` stores it.
    #[test]
    fn an_adapter_kept_unconverted_has_its_architectures_names() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("lokr.safetensors");
        weights(&path, &["diffusion_model.proj.lokr_w1", "diffusion_model.proj.lokr_w2"], 7);
        for (named, arch, keys) in [
            (None, "cozy.lokr/1", ["proj.lokr_w1", "proj.lokr_w2"]),
            (Some("cozy.unrecognized/1"), "cozy.unrecognized/1", ["diffusion_model.proj.lokr_w1", "diffusion_model.proj.lokr_w2"]),
        ] {
            let mut sink = Collected::default();
            convert(&Request {
                sources: &[path.display().to_string()], converter: Some(AS_IS), source_variant: None, trained_on: None, to_run: None,
                archs: &named.map(|arch: &str| ("*".to_owned(), arch.to_owned())).into_iter().collect(),
                access: &Access::default(), tmp: &dir.path().join("staging"), progress: &|_, _, _| {}, stop: None,
            }, &mut sink).unwrap();
            assert_eq!((sink.layout.unwrap().components[0].arch.as_str(), sink.keys), (arch, keys.map(str::to_owned).to_vec()));
        }
    }

    fn factors(dir: &std::path::Path, keys: &[&str]) {
        let mut file = std::fs::File::create(dir.join("adapter_model.safetensors")).unwrap();
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for (i, key) in keys.iter().enumerate() {
            let begin = payload.len();
            payload.extend_from_slice(&(i as f32 + 1.0).to_le_bytes());
            let shape = if key.contains("magnitude") { vec![1] } else { vec![1, 1] };
            header.insert(format!("base_model.model.{key}"), serde_json::json!({
                "dtype":"F32", "shape": shape, "data_offsets": [begin, payload.len()]
            }));
        }
        let header = serde_json::to_vec(&header).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        file.write_all(&header).unwrap();
        file.write_all(&payload).unwrap();
    }

    fn peft_import(keys: &[&str], sink: &mut Collected) -> Result<super::Imported> {
        let dir = tempfile::tempdir().unwrap();
        let tmp = tempfile::tempdir().unwrap();
        factors(dir.path(), keys);
        std::fs::write(
            dir.path().join("adapter_config.json"),
            br#"{"peft_type":"LORA","r":1,"lora_alpha":2}"#,
        ).unwrap();
        convert(&Request {
            sources: &[dir.path().display().to_string()], converter: None, source_variant: None,
            trained_on: None, to_run: None, archs: &Default::default(), access: &Access::default(), tmp: tmp.path(), progress: &|_, _, _| {}, stop: None,
        }, sink)
    }

    #[test]
    fn peft_import_never_cross_pairs_distinct_named_adapters() {
        let mut valid = Collected::default();
        peft_import(&["proj.lora_A.red.weight", "proj.lora_B.red.weight"], &mut valid).unwrap();
        assert!(valid.committed);
        assert_eq!(valid.keys, ["proj.lora_A.weight", "proj.lora_B.weight"]);
        assert_eq!(valid.bytes, [1f32.to_le_bytes(), 2f32.to_le_bytes()].concat());

        let mut mixed = Collected::default();
        let err = peft_import(&["proj.lora_A.red.weight", "proj.lora_B.blue.weight"], &mut mixed)
            .expect_err("red A and blue B cannot describe one adapter");
        assert_eq!(err.code, Code::ADAPTER_TARGET_UNSUPPORTED);
        for word in ["proj", "red", "blue"] {
            assert!(err.detail.contains(word), "{}", err.detail);
        }
        assert!(mixed.layout.is_none() && mixed.keys.is_empty() && !mixed.committed);
    }

    #[test]
    fn peft_import_preserves_per_module_names_and_unnamed_factors() {
        let mut sink = Collected::default();
        peft_import(&[
            "q.lora_A.red.weight", "q.lora_B.red.weight",
            "k.lora_A.blue.weight", "k.lora_B.blue.weight",
            "v.lora_A.default.weight", "v.lora_B.weight",
        ], &mut sink).unwrap();
        sink.keys.sort();
        assert_eq!(sink.keys, [
            "k.lora_A.weight", "k.lora_B.weight", "q.lora_A.weight",
            "q.lora_B.weight", "v.lora_A.weight", "v.lora_B.weight",
        ]);
        assert!(sink.committed);
    }

    #[test]
    fn peft_import_checks_named_dora_magnitudes_and_still_refuses_duplicate_roles() {
        let mut sink = Collected::default();
        let err = peft_import(&[
            "x.lora_A.red.weight", "x.lora_B.red.weight", "x.lora_magnitude_vector.blue.weight",
        ], &mut sink).unwrap_err();
        assert_eq!(err.code, Code::ADAPTER_TARGET_UNSUPPORTED);
        assert!(!sink.committed);

        let err = peft_import(&[
            "x.lora_A.red.weight", "x.lora_A.blue.weight", "x.lora_B.red.weight",
        ], &mut sink).unwrap_err();
        assert_eq!(err.code, Code::DUPLICATE_KEY);
        assert!(!sink.committed);
    }

    #[test]
    fn model_selection_refuses_twelve_independent_loras_and_imports_only_one() {
        let dir = tempfile::tempdir().unwrap();
        for i in 0..12 { weights(&dir.path().join(format!("adapter-{i}.safetensors")), &["layer.lora_A.weight", "layer.lora_B.weight"], i); }
        let mut sink = Collected::default();
        let error = import_local(dir.path(), &mut sink).unwrap_err();
        assert!(error.detail.contains("multiple model selections"));
        assert!(error.detail.contains("adapter-11"));
        assert!(!sink.committed);
        assert!(sink.bytes.is_empty());
        import_local(&dir.path().join("adapter-7.safetensors"), &mut sink).unwrap();
        assert_eq!(sink.bytes, [7,7]);
        assert_eq!(sink.layout.unwrap().components.iter().filter(|c| c.name == "model").count(), 1);
    }

    #[test]
    fn model_selection_keeps_pipeline_and_indexed_shards_together() {
        let pipeline = tempfile::tempdir().unwrap();
        weights(&pipeline.path().join("transformer/model.safetensors"), &["w"], 7);
        weights(&pipeline.path().join("vae/model.safetensors"), &["w"], 9);
        std::fs::write(pipeline.path().join("model_index.json"), br#"{"_class_name":"FixturePipeline","transformer":["fixture","Transformer"],"vae":["fixture","VAE"]}"#).unwrap();
        let mut sink = Collected::default();
        import_local(pipeline.path(), &mut sink).unwrap();
        assert_eq!(sink.bytes, [7,9]);
        assert_eq!(sink.layout.unwrap().components.len(), 2);

        let shards = tempfile::tempdir().unwrap();
        weights(&shards.path().join("model-00001-of-00002.safetensors"), &["a"], 3);
        weights(&shards.path().join("model-00002-of-00002.safetensors"), &["b"], 4);
        std::fs::write(shards.path().join("model.safetensors.index.json"), br#"{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}"#).unwrap();
        let mut sink = Collected::default();
        import_local(shards.path(), &mut sink).unwrap();
        assert_eq!(sink.bytes, [3,4]);
        assert_eq!(sink.layout.unwrap().components.len(), 1);
    }

    #[test]
    fn model_selection_accepts_alternative_pipeline_indexes_for_the_selected_components() {
        let pipeline = tempfile::tempdir().unwrap();
        weights(&pipeline.path().join("transformer/model.safetensors"), &["w"], 7);
        weights(&pipeline.path().join("vae/model.safetensors"), &["w"], 9);
        let index = br#"{"_class_name":"FixturePipeline","transformer":["fixture","Transformer"],"vae":["fixture","VAE"]}"#;
        std::fs::write(pipeline.path().join("model_index.json"), index).unwrap();
        std::fs::write(pipeline.path().join("modular_model_index.json"), index).unwrap();
        std::fs::create_dir(pipeline.path().join("FL2VA")).unwrap();
        std::fs::write(pipeline.path().join("FL2VA/model_index.json"), br#"{"transformer":["fixture","OtherView"]}"#).unwrap();
        let mut sink = Collected::default();
        import_local(pipeline.path(), &mut sink).unwrap();
        assert_eq!(sink.bytes, [7, 9]);
        let layout = sink.layout.unwrap();
        assert_eq!(layout.components.iter().map(|component| component.name.as_str()).collect::<Vec<_>>(), ["transformer", "vae"]);
    }

    #[test]
    fn model_data_keeps_nested_tokenizers_and_unfamiliar_assets_in_header() {
        let files = std::collections::BTreeMap::from([
            ("config.json".into(), br#"{"architectures":["Fixture"],"width":2}"#.to_vec()),
            ("tokenizer/custom.vocab".into(), b"hello 0".to_vec()),
            ("tokenizer/spiece.spm".into(), vec![0,1,2]),
            ("tokenizer/template.custom".into(), b"{{input}}".to_vec()),
            ("README.md".into(), b"docs".to_vec()),
            ("LICENSE".into(), b"attribution".to_vec()),
            ("preview.webp".into(), b"preview".to_vec()),
        ]);
        let layout = super::layout(files, &["model".into()], &Default::default()).unwrap();
        let model = &layout.components[0];
        assert_eq!(model.config["width"].as_u64(), Some(2));
        assert_eq!(model.assets["tokenizer/custom.vocab"], b"hello 0");
        assert_eq!(model.assets["tokenizer/spiece.spm"], [0,1,2]);
        assert_eq!(model.assets["tokenizer/template.custom"], b"{{input}}");
        assert_eq!(layout.files.len(), 3);
    }

    #[test]
    fn latent_upscaler_import_carries_its_learned_normalization() {
        let table = super::tables().iter().find(|table| table.name == "h3.latent_upscaler").unwrap();
        let files = table.files.iter().map(|(path, config)| (path.clone(), serde_json::to_vec(config).unwrap())).collect();
        let layout = super::layout(files, &["upscaler".into()], &Default::default()).unwrap();
        let root = layout.components.iter().find(|component| component.name == "model").unwrap();
        let normalization = root.config["latent_normalization"].as_object().unwrap();
        assert_eq!(normalization["enabled"].as_bool(), Some(true));
        let mean = normalization["mean"].as_array().unwrap();
        let std = normalization["std"].as_array().unwrap();
        assert_eq!(mean.len(), 24);
        assert_eq!(std.len(), 24);
        assert!(mean.iter().all(|value| value.as_f64().is_some_and(f64::is_finite)));
        assert!(std.iter().all(|value| value.as_f64().is_some_and(|value| value.is_finite() && value > 0.0)));
    }

    #[test]
    fn native_checkpoint_import_preserves_identity_without_conversion_or_source_cache() {
        use std::io::{Seek, Write};
        use crate::format::{Body, ClassRef, Component, Dtype, Header, Location, ObjectRef, Tensor};

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("native.cozytensors");
        let weights: Vec<u8> = [1f32, 2., 3., 4.]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let tokenizer = br#"{"model":{"vocab":{"hello":0}}}"#.to_vec();
        let component = Component {
            name: "model".into(),
            class: ClassRef::new("fixture", "1", "Linear"),
            config: serde_json::from_str(r#"{"in_features":2,"out_features":2}"#).unwrap(),
            tensors: vec![Tensor {
                key: "weight".into(),
                dtype: Dtype::F32,
                shape: vec![2, 2],
                body: Body::Data(Location {
                    chunk: 0,
                    offset: 0,
                    length: weights.len() as u64,
                }),
            }],
            assets: std::collections::BTreeMap::from([
                ("tokenizer.json".into(), ObjectRef::of(&tokenizer)),
                ("same.json".into(), ObjectRef::of(&tokenizer)),
            ]),
            ..Default::default()
        };
        let header = Header::new(
            vec![ObjectRef::of(&weights)],
            None,
            vec![component],
            std::collections::BTreeMap::new(),
        )
        .unwrap();
        let bytes = header.to_cbor().unwrap();
        let (objects, _) = crate::store::file::layout(&header, bytes.len() as u64).unwrap();
        let mut file = std::fs::File::create(&path).unwrap();
        file.write_all(&bytes).unwrap();
        for (offset, object) in &objects {
            let cursor = file.stream_position().unwrap();
            file.write_all(&vec![0; (*offset - cursor) as usize])
                .unwrap();
            file.write_all(if *object == ObjectRef::of(&weights) {
                &weights
            } else {
                &tokenizer
            })
            .unwrap();
        }
        drop(file);

        let mut writer = crate::store::StoreWriter::open_exclusive(dir.path().join("fresh-store")).unwrap();
        writer.complete_reconciliation(&Default::default(), &Default::default()).unwrap();
        let store = writer.store().clone();
        let sources = [path.display().to_string()];
        let request = Request { sources: &sources, converter: None, source_variant: None, trained_on: None, to_run: None, archs: &Default::default(),
            access: &Access::default(), tmp: &dir.path().join("staging"), progress: &|_, _, _| {}, stop: None };
        let (id, ancillary) = super::into_store(&store, &request, Some("native-import")).unwrap();
        assert_eq!(id, crate::format::ObjectRef::of(&header.to_cbor().unwrap()));
        assert!(ancillary.is_empty());
        std::fs::remove_file(path).unwrap();
        let checkpoint = store.checkpoint(&id).unwrap();
        assert_eq!(checkpoint.read("model", "weight").unwrap(), weights);
        assert_eq!(checkpoint.asset("model", "tokenizer.json").unwrap(), tokenizer);
    }

    #[test]
    fn each_gguf_keeps_its_metadata_on_its_own_component() {
        let dir = tempfile::tempdir().unwrap();
        let mut writer = crate::store::StoreWriter::open_exclusive(dir.path().join("store")).unwrap();
        writer.complete_reconciliation(&Default::default(), &Default::default()).unwrap();
        let store = writer.store().clone();
        let f32 = crate::format::decode::ggml::Type::by_id(0).unwrap();
        let files = ["model", "vision"].map(|name| {
            let kv = [("general.type".into(), "string".into(), serde_json::json!(name))];
            let mut bytes = super::gguf::header(3, &kv, &[(format!("{name}.weight"), vec![8], f32)]).unwrap();
            bytes.extend([name.len() as u8; 32]);
            let path = dir.path().join(format!("{name}.gguf"));
            std::fs::write(&path, &bytes).unwrap();
            (name, path, bytes)
        });
        let sources = files.each_ref().map(|(_, path, _)| path.display().to_string());
        let request = Request { sources: &sources, converter: None, source_variant: None, trained_on: None, to_run: None, archs: &Default::default(),
            access: &Access::default(), tmp: &dir.path().join("staging"), progress: &|_, _, _| {}, stop: None };
        let (id, _) = super::into_store(&store, &request, None).unwrap();
        let checkpoint = store.checkpoint(&id).unwrap();
        for (name, _, _) in &files {
            let own: Vec<_> = (checkpoint.header().assets()).filter(|(c, _, _)| c == name).map(|(_, file, _)| file).collect();
            assert_eq!(own, [format!("{name}.gguf.json").as_str()]);
            let record: super::gguf::Meta =
                serde_json::from_slice(&checkpoint.asset(name, own[0]).unwrap()).unwrap();
            assert_eq!(record.kv[0].2, *name);
        }
        let out = dir.path().join("out");
        assert_eq!(crate::export::gguf(&checkpoint, &out).unwrap(), ["model.gguf", "vision/vision.gguf"]);
        assert_eq!(std::fs::read(out.join("model.gguf")).unwrap(), files[0].2);
        assert_eq!(std::fs::read(out.join("vision/vision.gguf")).unwrap(), files[1].2);
    }

    /// Paul, 09-28: stored as it is, never refused. That nothing runs it is said before anything is downloaded.
    #[test]
    fn a_gguf_that_nothing_runs_is_stored_as_it_is_and_says_so_first() {
        let dir = tempfile::tempdir().unwrap();
        let (_writer, store) = store(&dir.path().join("store"));
        let kv = [("general.type".into(), "string".into(), serde_json::json!("model"))];
        let tensors = ["q3_k", "iq4_xs", "q8_0"]
            .map(|name| (format!("{name}.weight"), vec![256, 2], crate::format::decode::ggml::Type::by_name(name).unwrap()));
        let mut file = super::gguf::header(3, &kv, &tensors).unwrap();
        for (i, (_, ne, ty)) in tensors.iter().enumerate() {
            file.resize(file.len() + ty.bytes(ne.iter().product()).unwrap() as usize, i as u8 + 1);
            file.resize(file.len().next_multiple_of(32), 0);
        }
        let path = dir.path().join("model.gguf");
        std::fs::write(&path, &file).unwrap();
        let said = std::sync::Mutex::new(Vec::new());
        let (id, _) = super::into_store(&store, &Request {
            sources: &[path.display().to_string()], converter: None, source_variant: None, trained_on: None, to_run: None, archs: &Default::default(),
            access: &Access::default(), tmp: &dir.path().join("staging"),
            progress: &|stage, _, _| said.lock().unwrap().push(stage.to_owned()), stop: None,
        }, None).unwrap();
        let said = said.into_inner().unwrap();
        let at = |what: &str| said.iter().position(|s| s.starts_with(what)).unwrap_or_else(|| panic!("{what}: {said:?}"));
        let warned = at("warning: Cozy can't run");
        assert_eq!(said[warned], "warning: Cozy can't run \"model\" yet: 2 of its 3 tensors are in IQ4_XS, Q3_K. It's stored as it \
            is. To run it, take the file in Q8_0, Q6_K, Q5_K or Q4_K");
        assert!(warned < at("converting"));

        let checkpoint = store.checkpoint(&id).unwrap();
        let refused = crate::ExecLayout::validate_header(checkpoint.header()).unwrap_err().to_string();
        assert!(refused.contains("is stored as ggml.q3_k, which this version of Cozy can't run"), "{refused}");
        let out = dir.path().join("out");
        crate::export::gguf(&checkpoint, &out).unwrap();
        assert!(std::fs::read(out.join("model.gguf")).unwrap() == file);
    }

    #[test]
    fn a_gguf_whose_tokenizer_is_of_an_unknown_kind_says_so_first() {
        let dir = tempfile::tempdir().unwrap();
        let q8 = crate::format::decode::ggml::Type::by_name("q8_0").unwrap();
        let said = |folder: &str, kind: &str, documents: &[&str]| {
            let kv = [("general.type", "model"), ("tokenizer.ggml.model", "gpt2"), ("tokenizer.ggml.pre", kind)]
                .map(|(key, value)| (key.to_owned(), "string".to_owned(), json!(value)));
            let mut file = super::gguf::header(3, &kv, &[("w.weight".into(), vec![32, 1], q8)]).unwrap();
            file.resize(file.len() + 64, 1);
            let source = dir.path().join(folder);
            std::fs::create_dir_all(&source).unwrap();
            std::fs::write(source.join("model.gguf"), file).unwrap();
            for document in documents {
                std::fs::create_dir_all(source.join(document).parent().unwrap()).unwrap();
                std::fs::write(source.join(document), "{}").unwrap();
            }
            let said = std::sync::Mutex::new(Vec::new());
            convert(&Request {
                sources: &[source.display().to_string()], converter: None, source_variant: None, trained_on: None, to_run: None,
                archs: &Default::default(), access: &Access::default(), tmp: &dir.path().join(format!("{folder}-staging")),
                progress: &|stage, _, _| said.lock().unwrap().push(stage.to_owned()), stop: None,
            }, &mut Collected::default()).unwrap();
            let said = said.into_inner().unwrap();
            let at = |what: &str| said.iter().position(|line| line.contains(what));
            [at("doesn't know its kind of tokenizer (\"glm4\")"), at("doesn't say how its tokenizer cuts a text"), at("converting")]
        };
        let [unknown, unsaid, converting] = said("unknown", "glm4", &[]);
        assert!(unknown.is_some() && unknown < converting && unsaid.is_none(), "{unknown:?} {converting:?}");
        assert!(matches!(said("unsaid", "default", &[]), [None, Some(_), _]));
        assert!(matches!(said("its-own", "glm4", &["tokenizer.json"]), [None, None, _]));
        assert!(matches!(said("in-two", "glm4", &["vocab.json", "merges.txt"]), [None, None, _]));
        assert!(matches!(said("where-no-run-looks", "glm4", &["original/tokenizer.json"]), [Some(_), None, _]));
        assert!(matches!(said("known", "qwen2", &[]), [None, None, _]));
    }

    #[test]
    fn a_language_model_whose_tokenizer_no_chat_finds_says_so_first() {
        let dir = tempfile::tempdir().unwrap();
        weights(&dir.path().join("model.safetensors"), &["proj.weight"], 1);
        std::fs::write(dir.path().join("config.json"), "{}").unwrap();
        let said = |arch: &str, tokenizer: &str| {
            let at = dir.path().join(tokenizer);
            std::fs::create_dir_all(at.parent().unwrap()).unwrap();
            std::fs::write(&at, "{}").unwrap();
            let (said, tmp) = (std::sync::Mutex::new(Vec::new()), tempfile::tempdir().unwrap());
            convert(&Request {
                sources: &[dir.path().display().to_string()], converter: None, source_variant: None, trained_on: None, to_run: None,
                archs: &[("model".to_owned(), arch.to_owned())].into(), access: &Access::default(), tmp: tmp.path(),
                progress: &|stage, _, _| said.lock().unwrap().push(stage.to_owned()), stop: None,
            }, &mut Collected::default()).unwrap();
            std::fs::remove_file(at).unwrap();
            let said = said.into_inner().unwrap();
            [format!("its tokenizer is in {}/", tokenizer.split('/').next().unwrap()), "converting".into()].map(|what| said.iter().position(|line| line.contains(&what)))
        };
        let [warned, converting] = said("alice/toy.lm/1", "tokenizer-compat/tokenizer.json");
        assert!(warned.is_some() && warned < converting, "{warned:?} {converting:?}");
        assert!(matches!(said("alice/toy.lm/1", "tokenizer.json"), [None, Some(_)]));
        assert!(matches!(said("alice/toy.lm/1", "processor/tokenizer.json"), [None, Some(_)]));
        assert!(matches!(said("alice/toy.dit/1", "tokenizer-compat/tokenizer.json"), [None, Some(_)]));
    }

    /// The file is 15 GB, and its server gives no more than the first MiB.
    #[test]
    fn a_remote_gguf_is_judged_by_its_header() {
        use std::io::BufRead as _;
        let ty = crate::format::decode::ggml::Type::by_name("q3_k").unwrap();
        let ne = vec![256, 140_000_000];
        let file = |kv: &[(&str, &str)], tensor: &str| {
            let kv: Vec<_> = kv.iter().map(|(key, value)| (key.to_string(), "string".to_owned(), json!(value))).collect();
            let mut head = super::gguf::header(3, &kv, &[(tensor.to_owned(), ne.clone(), ty)]).unwrap();
            let length = head.len() as u64 + ty.bytes(ne.iter().product()).unwrap();
            head.resize(1 << 20, 0);
            (head, length)
        };
        let toy = file(&[("general.type", "model")], "w.weight");
        let moe = file(&[("general.type", "model"), ("general.architecture", "qwen35moe")], "blk.0.ffn_up_exps.weight");
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        tensorfs::fetch::declare_local([&origin]).unwrap();
        let ranges = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let served = ranges.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream = stream.unwrap();
                let lines = std::io::BufReader::new(stream.try_clone().unwrap()).lines().map_while(|line| line.ok());
                let asked: Vec<String> = lines.take_while(|line| !line.is_empty()).map(|line| line.to_ascii_lowercase()).collect();
                let whole = "range: bytes=0-1048575".to_owned();
                let (head, length) = if asked.first().is_some_and(|line| line.contains("moe")) { &moe } else { &toy };
                if asked.first().is_some_and(|line| line.contains("/resolve/")) {
                    served.lock().unwrap().push(asked.iter().find(|line| line.starts_with("range:")).cloned().unwrap_or_default());
                }
                let (status, body) = match asked.first() {
                    Some(line) if line.contains("/revision/main") => ("200 OK", json!({"sha": "a".repeat(40)}).to_string().into_bytes()),
                    Some(line) if line.contains("/tree/") => ("200 OK", json!([{"type": "file", "path": "model.gguf",
                        "lfs": {"oid": "b".repeat(64), "size": length}}]).to_string().into_bytes()),
                    Some(_) if asked.contains(&whole) => ("206 Partial Content", head.clone()),
                    _ => ("403 Forbidden", Vec::new()),
                };
                let range = if status.starts_with("206") { format!("Content-Range: bytes 0-1048575/{length}\r\n") } else { String::new() };
                let _ = write!(stream, "HTTP/1.1 {status}\r\n{range}Content-Length: {}\r\nConnection: close\r\n\r\n", body.len());
                let _ = stream.write_all(&body);
            }
        });
        let access = Access { huggingface: origin, ..Access::default() };
        let (warned, at) = (std::sync::atomic::AtomicBool::new(false), std::sync::atomic::Ordering::SeqCst);
        let import = |repo: &str, named: Option<&str>, to_run: Option<&super::Archs>| {
            let tmp = tempfile::tempdir().unwrap();
            convert(&Request {
                sources: &[format!("hf://acme/{repo}/model.gguf")], converter: None, source_variant: None, trained_on: None, to_run,
                archs: &named.map(|arch| ("*".to_owned(), arch.to_owned())).into_iter().collect(), access: &access, tmp: tmp.path(),
                progress: &|stage, _, _| if stage.contains("1 of its 1 tensors are in Q3_K") { warned.store(true, at) },
                stop: Some(&|| warned.load(at)),
            }, &mut Collected::default()).map(|_| ())
        };
        let loads = |arch: &str| super::Archs::from([("model".to_owned(), vec![arch.to_owned()])]);
        // A package that doesn't say what it loads, one that says it of a model nobody recognized, and one that loads it.
        for (named, archs) in [(None, super::Archs::new()), (None, loads("cozy.qwen3.lm/1")), (Some("alice/chat/1"), loads("alice/chat/1"))] {
            let refused = import("toy", named, Some(&archs)).unwrap_err();
            assert_eq!((refused.code, refused.detail.as_str()), (Code::ENCODING_CANT_RUN, "its model is stored as Q3_K, which this version of Cozy can't compute with."));
        }
        let refused = import("toy", Some("alice/chat/1"), Some(&loads("cozy.qwen3.lm/1"))).unwrap_err();
        assert_eq!((refused.code, refused.detail.as_str()), (Code::ARCH_CANT_RUN, "its model is of a kind that this version of Cozy can't run here."));
        // A mixture of experts isn't the model without.
        let refused = import("moe", None, Some(&loads("cozy.qwen3_5.lm/1"))).unwrap_err();
        assert_eq!((refused.code, refused.detail.as_str()), (Code::ARCH_CANT_RUN, "its model is of a kind that this version of Cozy can't run here. A newer Cozy may run it (`cozy update`)."));
        assert!(!warned.load(at));
        let stopped = import("toy", Some("alice/chat/1"), None);
        assert!(warned.load(at), "{stopped:?}");
        // Each of the six read the header, and no weights.
        assert_eq!(*ranges.lock().unwrap(), ["range: bytes=0-1048575"; 6]);
    }

    #[test]
    fn an_architecture_for_several_components_says_which() {
        let dir = tempfile::tempdir().unwrap();
        for component in ["transformer", "vae"] {
            weights(&dir.path().join(component).join("model.safetensors"), &["proj.weight"], 1);
        }
        let index = json!({"_class_name": "ToyPipeline", "transformer": ["diffusers", "Toy"], "vae": ["diffusers", "ToyVAE"]});
        std::fs::write(dir.path().join("model_index.json"), index.to_string()).unwrap();
        let import = |archs: &[(&str, &str)]| {
            let mut sink = Collected::default();
            convert(&Request {
                sources: &[dir.path().display().to_string()], converter: None, source_variant: None, trained_on: None, to_run: None,
                archs: &archs.iter().map(|(c, a)| ((*c).to_owned(), (*a).to_owned())).collect(),
                access: &Access::default(), tmp: &dir.path().join("staging"), progress: &|_, _, _| {}, stop: None,
            }, &mut sink).map(|_| sink.layout.unwrap().components.iter().map(|c| c.arch.clone()).collect::<Vec<_>>())
        };
        let refused = import(&[("*", "alice/dit/1")]).unwrap_err().to_string();
        assert!(refused.contains("(transformer, vae): say which one it is, as in --arch transformer=alice/dit/1"), "{refused}");
        // The last is the pipeline's index, which has no weights.
        assert_eq!(import(&[("*", "alice/dit/1"), ("vae", "alice/vae/1")]).unwrap(), ["alice/dit/1", "alice/vae/1", "cozy.metadata/1"]);
    }

    fn store(dir: &std::path::Path) -> (crate::store::StoreWriter, crate::store::Store) {
        let mut writer = crate::store::StoreWriter::open_exclusive(dir).unwrap();
        writer.complete_reconciliation(&Default::default(), &Default::default()).unwrap();
        let store = writer.store().clone();
        (writer, store)
    }

    /// One file, or one folder, is one checkpoint wherever it was imported from, and its header says no path of that computer (tfs-327).
    #[test]
    fn a_local_source_is_one_checkpoint_from_any_folder() {
        let dir = tempfile::tempdir().unwrap();
        let (_writer, store) = store(&dir.path().join("store"));
        let import = |source: std::path::PathBuf, converter| {
            let request = Request { sources: &[source.display().to_string()], converter, source_variant: None, trained_on: None, to_run: None, archs: &Default::default(),
                access: &Access::default(), tmp: &dir.path().join("staging"), progress: &|_, _, _| {}, stop: None };
            super::into_store(&store, &request, None).unwrap().0
        };
        let [alice, bob] = ["alice", "bob"].map(|home| {
            let home = dir.path().join(home);
            let at = |path: &str| home.join(path).display().to_string();
            weights(&home.join("face.safetensors"), &["w"], 7);
            weights(&home.join("toy/transformer/model.safetensors"), &["w"], 7);
            for (path, document) in [
                ("toy/model_index.json", json!({"_class_name":"ToyPipeline", "_name_or_path":at("toy"),
                    "transformer":["diffusers","Toy"], "tokenizer":["transformers","ToyTokenizer"]})),
                ("toy/transformer/config.json", json!({"width":2, "_name_or_path":at("toy"),
                    "text_config":{"_name_or_path":"C:\\toy","depth":3}, "vision_config":{"_name_or_path":"author/eye"}})),
                ("toy/tokenizer/tokenizer_config.json", json!({"name_or_path":at("toy"), "tokenizer_file":at("toy/tokenizer.json"),
                    "special_tokens_map_file":"~/toy/special.json", "unk_token":"/", "pattern":"\\p{L}+"})),
                ("lora/adapter_config.json", json!({"peft_type":"LORA", "r":1, "lora_alpha":2, "base_model_name_or_path":at("models/base")})),
            ] {
                std::fs::create_dir_all(home.join(path).parent().unwrap()).unwrap();
                std::fs::write(home.join(path), document.to_string()).unwrap();
            }
            factors(&home.join("lora"), &["proj.lora_A.weight", "proj.lora_B.weight"]);
            [import(home.join("face.safetensors"), Some(AS_IS)), import(home.join("toy"), Some(AS_IS)), import(home.join("lora"), None)]
        });
        assert_eq!(alice, bob);
        let [face, toy, lora] = alice.map(|id| {
            let bytes = store.read(&id).unwrap();
            let said = String::from_utf8_lossy(&bytes).into_owned();
            for place in ["alice", "bob", dir.path().to_str().unwrap()] {
                assert!(!said.contains(place), "the header says {place}: {said}");
            }
            crate::format::Header::from_cbor(&bytes).unwrap()
        });
        assert_eq!(face.metadata[super::SOURCE].as_str(), Some("face.safetensors"));
        assert_eq!(toy.metadata[super::SOURCE].as_str(), Some("transformer/model.safetensors"));
        // The author's own absolute paths are left out, and nothing else of theirs is.
        let config = |header: &crate::format::Header, name: &str| serde_json::Value::Object(header.component(name).unwrap().config.clone());
        assert_eq!(config(&toy, "transformer"), json!({"width":2, "text_config":{"depth":3}, "vision_config":{"_name_or_path":"author/eye"}}));
        assert_eq!(config(&toy, "tokenizer"), json!({"unk_token":"/", "pattern":"\\p{L}+"}));
        let adapter = &lora.components()[0].config;
        assert_eq!((adapter.get("base_model_name_or_path"), &adapter["lora_alpha"]), (None, &json!(2.0)));
    }

    /// A header an earlier version wrote, with the path of a file in `source` and `composed`, is published without it, and so is one the
    /// Hub holds already when it's recorded under another model.
    #[tokio::test]
    async fn an_older_header_is_published_without_its_paths() {
        use crate::format::{Header, Value};
        let dir = tempfile::tempdir().unwrap();
        let (_writer, store) = store(&dir.path().join("store"));
        let chunk = store.put_bytes(&[7; 4096]).unwrap();
        let (hub, path) = ("hf://org/base@0123", "/home/alice/My Models/written-00/face.safetensors");
        let headed = |sources: [&str; 2], face: &str| {
            let map = |entries: Vec<(&str, Value)>| Value::Map(entries.into_iter().map(|(k, v)| (k.to_owned(), v)).collect());
            let metadata = Metadata::from([
                ("source".to_owned(), Value::List(sources.map(Value::from).to_vec())),
                ("composed".to_owned(), map(vec![("base", map(vec![("model", "org/base".into())])), ("components", map(vec![("face", face.into())]))])),
                // An author's file says what it says.
                ("safetensors_metadata".to_owned(), map(vec![("face", map(vec![("trained_in", "/workspace/author".into())]))])),
            ]);
            Header::new(vec![chunk.clone()], None, vec![], metadata).unwrap()
        };
        let old = store.put_bytes(&headed([hub, path], &format!("{hub} {path}")).to_cbor().unwrap()).unwrap();
        let config = crate::Config { cache_dir: store.root().to_path_buf(), ..crate::Config::from_env() };
        let endpoint = crate::Endpoint::with_config("local", &config).unwrap();
        let client = crate::Client::with_store(config, store.clone()).unwrap();
        let commit = client.publish_checkpoint(&"local/face".parse().unwrap(), &old, "u8").await.unwrap();
        let held = store.put_tree(&crate::format::Tree::of("u8", old, &Default::default()).unwrap()).unwrap();
        assert_eq!(endpoint.without_paths(&held).await.unwrap(), commit);
        assert_eq!(endpoint.without_paths(&commit).await.unwrap(), commit);
        let published = client.open("local/face", &crate::Open::default()).await.unwrap();
        let wanted = headed([hub, "face.safetensors"], &format!("{hub} face.safetensors")).to_cbor().unwrap();
        assert_eq!(store.read(published.id()).unwrap(), wanted);
    }

    #[test]
    fn converter_refuses_wrapped_header_bytes_and_keeps_valid_payload() {
        let tmp = tempfile::tempdir().unwrap();
        let access = Access::default();
        for (file, valid) in [
            (safetensors(u64::MAX - 32, u64::MAX - 31, &[]), false),
            (safetensors(0, 1, &[7]), true),
        ] {
            let sources = [file.path().display().to_string()];
            let request = Request {
                sources: &sources,
                converter: Some(AS_IS),
                source_variant: None,
                trained_on: None, to_run: None, archs: &Default::default(),
                access: &access,
                tmp: tmp.path(),
                progress: &|_, _, _| {},
                stop: None,
            };
            let mut sink = Collected::default();
            let result = convert(&request, &mut sink);
            if valid {
                result.unwrap();
                assert!(sink.committed);
                assert_eq!(sink.bytes, [7]);
            } else {
                assert_eq!(result.unwrap_err().code, Code::CARRIER_GEOMETRY);
                assert!(!sink.committed);
                assert!(sink.bytes.is_empty());
            }
        }
    }
}

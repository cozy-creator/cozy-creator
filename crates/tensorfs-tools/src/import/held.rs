//! An import's components as `cozytensors/2` holds them ([`crate::canonical`]): each one's architecture, the config its
//! loader reads, and its planned tensors under that architecture's names, in its groups and encodings.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{self, Read};

use super::{engine, gguf, Folder};
use crate::canonical::plan::{self, As, Foreign, Make};
use crate::canonical::{self, config, detect, COZY_ARCH_UNRECOGNIZED};
use crate::format::{Body, Component, Dtype, Encoding, Location, Metadata, ObjectRef, Part, Tensor};
use crate::store::{Error, Result};
use crate::writer::Data;
use crate::ExecLayout;

/// A tensor an import planned, its bytes in the source's files.
pub(crate) enum Input<'a> {
    Tensor(&'a engine::Planned),
    /// Of the GGUF that is the source's file `.0`.
    Gguf(usize, &'a gguf::Out),
}

/// One component: its tensors as the import planned them, and as they are stored.
pub(crate) struct Held<'a> {
    pub comp: Component,
    pub arch: String,
    /// Neither its source nor the caller says what it is.
    pub unrecognized: bool,
    pub plan: plan::Plan,
    inputs: Vec<Input<'a>>,
}

/// Each of `folders` with its tensors of `inputs`, as the architecture `archs` names for it, or else the one it is
/// detected as; a folder's `arch` and `config` become that architecture's.
pub(crate) fn hold<'a>(
    folders: &mut [Folder],
    mut inputs: BTreeMap<&'a str, Vec<Input<'a>>>,
    archs: &BTreeMap<String, String>,
    metadata: &Metadata,
) -> Result<Vec<Held<'a>>> {
    if let Some(name) = archs.keys().find(|name| *name != "*" && !folders.iter().any(|f| f.name == **name)) {
        let held: Vec<&str> = folders.iter().map(|f| f.name.as_str()).collect();
        return Err(canonical::bad(format!("--arch {name}=…: the source has no component {name:?}, only {}", held.join(", "))));
    }
    let comps: Vec<Component> =
        folders.iter().map(|f| component(f, inputs.get(f.name.as_str()).map_or(&[], Vec::as_slice))).collect();
    if let Some(arch) = archs.get("*") {
        let meant: Vec<&str> =
            comps.iter().filter(|c| !c.tensors.is_empty() && !archs.contains_key(&c.name)).map(|c| c.name.as_str()).collect();
        if let [first, _, ..] = meant[..] {
            return Err(canonical::bad(format!(
                "--arch {arch}: the source has several components with weights ({}): say which one it is, as in --arch {first}={arch}",
                meant.join(", ")
            )));
        }
    }
    let mut held = Vec::with_capacity(comps.len());
    for (folder, comp) in folders.iter_mut().zip(&comps) {
        let stated = canonical::stated(comp, &|name| folder.assets.get(name).cloned());
        let named = canonical::named(archs, comp)?;
        let detected = detect::detect(comp, &stated, &comps, metadata);
        let arch = named.or(detected).unwrap_or(COZY_ARCH_UNRECOGNIZED);
        if canonical::ours(arch) && !comp.tensors.is_empty() {
            folder.config = config::synthesize_config_for_arch(arch, comp, &stated)?;
        }
        folder.arch = arch.to_owned();
        held.push(Held {
            plan: plan::plan(comp, arch, Foreign::Keep)?,
            unrecognized: named.is_none() && detected.is_none(),
            inputs: inputs.remove(comp.name.as_str()).unwrap_or_default(),
            comp: comp.clone(),
            arch: arch.to_owned(),
        });
    }
    Ok(held)
}

/// `folder` with the tensors of `inputs`, for what is decided from names, shapes and encodings: it says no place of any bytes.
fn component(folder: &Folder, inputs: &[Input<'_>]) -> Component {
    let at = |dtype: &Dtype, shape: &[u64]| Location { length: dtype.byte_len(shape).unwrap_or(0), ..Location::default() };
    let part = |role: &str, dtype: &Dtype, shape: &[u64]| {
        let Location { chunk, offset, length } = at(dtype, shape);
        Part { role: role.to_owned(), dtype: dtype.clone(), shape: shape.to_vec(), chunk, offset, length }
    };
    let tensor = |key: &str, dtype: &Dtype, shape: &[u64], encoding: Option<&Encoding>, parts: Vec<Part>| Tensor {
        key: key.to_owned(),
        dtype: dtype.clone(),
        shape: shape.to_vec(),
        body: match encoding {
            Some(encoding) => Body::Encoded { encoding: encoding.clone(), parts },
            None => Body::Data(at(dtype, shape)),
        },
    };
    let tensors = (inputs.iter())
        .map(|input| match input {
            Input::Tensor(p) => {
                let parts = p.parts.iter().map(|p| part(&p.role, &p.dtype, &p.shape)).collect();
                tensor(&p.key, &p.dtype, &p.shape, p.encoding.as_ref(), parts)
            }
            Input::Gguf(_, o) => {
                let parts = o.parts.iter().map(|p| part(p.role, &p.dtype, &p.shape)).collect();
                tensor(&o.key, &o.dtype, &o.shape, o.encoding.as_ref(), parts)
            }
        })
        .collect();
    let asset = |bytes: &Vec<u8>| ObjectRef { sha256: String::new(), length: bytes.len() as u64 };
    Component {
        name: folder.name.clone(),
        class: folder.class.clone(),
        config: folder.config.clone(),
        config_file: folder.config_file.clone(),
        assets: folder.assets.iter().map(|(name, bytes)| (name.clone(), asset(bytes))).collect(),
        tensors,
    }
}

impl Held<'_> {
    /// Makes `out` from the source's open `files` and hands it to `put`.
    pub(crate) fn make(
        &self,
        out: &plan::Out,
        files: &[File],
        put: &mut dyn FnMut(&plan::Out, Data<'_>) -> Result<()>,
    ) -> Result<()> {
        plan::make(&self.comp, out, &Files { inputs: &self.inputs, files }, put)
    }

    /// Each tensor stored with the bytes its source has: its key there, and the one it is stored under.
    pub(crate) fn kept(&self) -> BTreeMap<&str, &str> {
        (self.plan.tensors.iter())
            .filter_map(|out| match &out.make {
                Make::Copy(i) => Some((*i, out)),
                Make::Parts(i, _, parts) if parts.iter().all(|p| p.read == As::Stored) => Some((*i, out)),
                _ => None,
            })
            .map(|(i, out)| (self.comp.tensors[i].key.as_str(), out.key.as_str()))
            .collect()
    }

    /// Its tensors' encodings that no kernel computes with, one a tensor.
    fn foreign(&self) -> impl Iterator<Item = &str> {
        self.plan.tensors.iter().filter_map(|out| match &out.make {
            Make::Parts(_, encoding, _) if !ExecLayout::computes(&encoding.scheme) => Some(encoding.scheme.as_str()),
            _ => None,
        })
    }

    /// What storing it changes that its owner would want to know, a line each.
    pub(crate) fn notes(&self) -> Vec<String> {
        let mut notes = Vec::new();
        let kept: Vec<&str> = self.foreign().collect();
        let mut decoded = Vec::new();
        for out in &self.plan.tensors {
            if let Make::Decode(i) = &out.make {
                if let Body::Encoded { encoding, .. } = &self.comp.tensors[*i].body {
                    decoded.push(encoding.scheme.as_str());
                }
            }
        }
        let (name, all) = (&self.comp.name, self.plan.tensors.len());
        let named = |schemes: &[&str]| {
            let named: BTreeSet<String> = schemes.iter().map(|scheme| ExecLayout::shown(scheme)).collect();
            named.into_iter().collect::<Vec<_>>().join(", ")
        };
        if !kept.is_empty() {
            let instead = match kept.iter().any(|s| s.starts_with("ggml.")) {
                true => "take the file in Q8_0, Q6_K, Q5_K or Q4_K",
                false => "take the model in another precision",
            };
            notes.push(format!(
                "warning: Cozy can't run {name:?} yet: {} of its {all} tensors are in {}. It's stored as it is. To run it, {instead}",
                kept.len(), named(&kept)
            ));
        }
        if !decoded.is_empty() {
            notes.push(format!(
                "warning: nothing reads {name:?}'s form of {}, so {} of its {all} tensors are stored decoded and take more room",
                named(&decoded), decoded.len()
            ));
        }
        if let Some(first) = self.plan.dropped.first() {
            notes.push(format!("{}: left out {} tensors that only training reads ({first}, …)", self.comp.name, self.plan.dropped.len()));
        }
        notes
    }
}

/// The architectures a package's slot loads, by component; `*`: it takes any component that is one of these. One it doesn't name can be anything.
pub type Archs = BTreeMap<String, Vec<String>>;

/// A part of a model that has weights, as a slot looks at it.
pub struct LoadPart<'a> {
    pub name: &'a str,
    pub arch: &'a str,
    /// [`experts_readable`]
    pub readable: bool,
}

/// Whether a loader here can read the experts of a language model with tensors of these names: a layer has one bank each for gate, up
/// and down (`blk.0.ffn_gate_exps.weight`). Cozy's imports before 0.1.0 stored every expert by itself, or a GGUF's banks without `.weight`.
pub fn experts_readable<'a>(arch: &str, mut keys: impl Iterator<Item = &'a str>) -> bool {
    let ours = arch.starts_with("cozy.") && arch.ends_with(".lm/1");
    !ours || !keys.any(|key| key.contains(".experts.") || key.ends_with("_exps") || key.contains("_gate_up_exps"))
}

/// Why a model with these `parts` isn't one that `archs` load, when that's certain: what an import didn't recognize may be one of them.
/// `again`: what to do about experts that can't be read.
pub fn cant_load(archs: &Archs, parts: &[LoadPart], again: &str) -> Option<String> {
    let may_run = |loaded: &[String], part: &LoadPart| part.arch == COZY_ARCH_UNRECOGNIZED || loaded.iter().any(|loaded| loaded == part.arch);
    // Every language model this version runs is one that a chat loads, so another kind of them may run in a newer one.
    let language = |arch: &str| arch.starts_with("cozy.") && arch.contains(".lm/");
    let newer = |part: &LoadPart, loaded: &[String]| language(part.arch) && loaded.iter().any(|loaded| language(loaded));
    let update = |may: bool| if may { " A newer Cozy may run it (`cozy update`)." } else { "" };
    let kind = |part: &LoadPart, loaded: &[String]| format!("its {} is of a kind that this version of Cozy can't run here.{}", part.name, update(newer(part, loaded)));
    let experts = |part: &str| format!("its {part}'s experts are stored in a way that this version of Cozy doesn't read.{again}");
    let named = || parts.iter().filter_map(|part| Some((part, archs.get(part.name)?)));
    if let Some((part, loaded)) = named().find(|(part, loaded)| !may_run(loaded, part)) {
        return Some(kind(part, loaded));
    }
    if let Some((part, _)) = named().find(|(part, _)| !part.readable) {
        return Some(experts(part.name));
    }
    let loaded = archs.get("*").filter(|_| !parts.is_empty())?;
    if !parts.iter().any(|part| may_run(loaded, part)) {
        return Some(match parts {
            [part] => kind(part, loaded),
            _ => format!("none of its parts is of a kind that this version of Cozy can run here.{}", update(parts.iter().any(|part| newer(part, loaded)))),
        });
    }
    // The loader takes the first one it knows, whatever its experts look like.
    let taken = parts.iter().find(|part| loaded.iter().any(|loaded| loaded == part.arch))?;
    (!taken.readable).then(|| experts(taken.name))
}

/// Refuses a model of an architecture that `archs` rule out, or some of whose parts are in encodings no kernel computes with.
pub(crate) fn runnable(held: &[Held], archs: &Archs) -> crate::err::Result<()> {
    let parts = held.iter().filter(|h| !h.comp.tensors.is_empty()).map(|h| LoadPart {
        name: &h.comp.name,
        arch: &h.arch,
        readable: experts_readable(&h.arch, h.plan.tensors.iter().map(|out| out.key.as_str())),
    });
    let parts: Vec<LoadPart> = parts.collect();
    if let Some(why) = cant_load(archs, &parts, "") {
        return crate::err::refuse(crate::err::Code::ARCH_CANT_RUN, why);
    }
    let foreign = held.iter().map(|h| (h.comp.name.clone(), h.foreign().map(ExecLayout::shown).collect::<BTreeSet<_>>()));
    let foreign: BTreeMap<_, _> = foreign.filter(|(_, encodings)| !encodings.is_empty()).collect();
    match foreign.is_empty() {
        true => Ok(()),
        false => crate::err::refuse(crate::err::Code::ENCODING_CANT_RUN, ExecLayout::cant_run(&foreign, held.len())),
    }
}

struct Files<'a> {
    inputs: &'a [Input<'a>],
    files: &'a [File],
}

impl plan::Bytes for Files<'_> {
    fn open(&self, tensor: usize, part: usize) -> Result<Box<dyn Read + '_>> {
        Ok(match &self.inputs[tensor] {
            Input::Tensor(p) => {
                let (read, what) = (&p.parts[part].read, format!("{}/{}", p.component, p.key));
                let reader = engine::TensorReader::new(&self.files[read.file], read, what.clone());
                Box::new(reader.map_err(|e| Error::Io { op: "read", path: what.into(), source: io::Error::other(e.detail) })?)
            }
            Input::Gguf(file, o) => Box::new(gguf::Ranges::new(&self.files[*file], &o.parts[part].ranges)),
        })
    }
}

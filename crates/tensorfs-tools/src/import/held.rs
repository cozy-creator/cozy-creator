//! An import's components as `cozytensors/2` holds them ([`crate::canonical`]): each one's architecture, the config its
//! loader reads, and its planned tensors under that architecture's names, in its groups and encodings.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{self, Read};

use super::{engine, gguf, Folder};
use crate::canonical::plan::{self, As, Make};
use crate::canonical::{self, config, detect, COZY_ARCH_UNRECOGNIZED};
use crate::format::{Body, Component, Dtype, Encoding, Location, Metadata, ObjectRef, Part, Tensor};
use crate::store::{Error, Result};
use crate::writer::Data;

/// A tensor an import planned, its bytes in the source's files.
pub(crate) enum Input<'a> {
    Tensor(&'a engine::Planned),
    /// Of the GGUF that is the source's file `.0`.
    Gguf(usize, &'a gguf::Out),
}

/// One component: its tensors as the import planned them, and as they are stored.
pub(crate) struct Held<'a> {
    pub comp: Component,
    /// Neither its source nor the caller says what it is.
    pub unrecognized: bool,
    pub plan: plan::Plan,
    inputs: Vec<Input<'a>>,
}

/// Each of `folders` with its tensors of `inputs`, as the architecture `archs` names for it, or else the one it is
/// detected as; a folder's `arch` and `config` become that architecture's. With `as_is`, nothing is detected or renamed.
pub(crate) fn hold<'a>(
    folders: &mut [Folder],
    mut inputs: BTreeMap<&'a str, Vec<Input<'a>>>,
    archs: &BTreeMap<String, String>,
    as_is: bool,
    metadata: &Metadata,
) -> Result<Vec<Held<'a>>> {
    if let Some(name) = archs.keys().find(|name| *name != "*" && !folders.iter().any(|f| f.name == **name)) {
        let held: Vec<&str> = folders.iter().map(|f| f.name.as_str()).collect();
        return Err(canonical::bad(format!("--arch {name}=…: the source has no component {name:?}, only {}", held.join(", "))));
    }
    let comps: Vec<Component> =
        folders.iter().map(|f| component(f, inputs.get(f.name.as_str()).map_or(&[], Vec::as_slice))).collect();
    let mut held = Vec::with_capacity(comps.len());
    for (folder, comp) in folders.iter_mut().zip(&comps) {
        let stated = canonical::stated(comp, &|name| folder.assets.get(name).cloned());
        let named = canonical::named(archs, comp)?;
        let detected = match as_is && !comp.tensors.is_empty() {
            true => None,
            false => detect::detect(comp, &stated, &comps, metadata),
        };
        let arch = named.or(detected).unwrap_or(COZY_ARCH_UNRECOGNIZED);
        if canonical::ours(arch) && !comp.tensors.is_empty() {
            folder.config = config::synthesize_config_for_arch(arch, comp, &stated)?;
        }
        folder.arch = arch.to_owned();
        held.push(Held {
            plan: plan::plan(comp, arch, as_is, true)?,
            unrecognized: named.is_none() && detected.is_none(),
            inputs: inputs.remove(comp.name.as_str()).unwrap_or_default(),
            comp: comp.clone(),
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

    /// What storing it changes that its owner would want to know, a line each.
    pub(crate) fn notes(&self) -> Vec<String> {
        let mut notes = Vec::new();
        let decoded: Vec<&Tensor> = (self.plan.tensors.iter())
            .filter_map(|out| if let Make::Decode(i) = out.make { Some(&self.comp.tensors[i]) } else { None })
            .collect();
        if !decoded.is_empty() {
            let schemes: BTreeSet<&str> = (decoded.iter())
                .filter_map(|t| if let Body::Encoded { encoding, .. } = &t.body { Some(encoding.scheme.as_str()) } else { None })
                .collect();
            let schemes = schemes.into_iter().collect::<Vec<_>>().join(", ");
            notes.push(format!(
                "warning: {}: nothing here computes with {schemes}, so its {} tensors in it are stored decoded and take more room",
                self.comp.name, decoded.len()
            ));
        }
        if let Some(first) = self.plan.dropped.first() {
            notes.push(format!("{}: left out {} tensors that only training reads ({first}, …)", self.comp.name, self.plan.dropped.len()));
        }
        notes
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

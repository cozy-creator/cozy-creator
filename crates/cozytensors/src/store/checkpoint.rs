//! An opened checkpoint's header and commit files. The bytes of its chunks and assets are read by
//! `tensorfs::store::Checkpoint`.

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;

use super::Result;
use crate::exec_layout::ExecLayout;
use crate::format::{self, Body, Header, Location, ObjectRef, Tensor, Value as FormatValue};
use crate::sha256::{hex as sha256_hex, Sha256};

/// What opening a checkpoint read: its header, parsed, and the files its commit carries beside it.
#[derive(Clone, Debug)]
pub struct OpenedCheckpoint {
    pub id: ObjectRef,
    pub header: Arc<Header>,
    /// Repository side-files of the commit tree; empty for a header opened by itself.
    pub repo_files: Arc<BTreeMap<String, ObjectRef>>,
}

impl OpenedCheckpoint {
    /// The checkpoint whose header is these bytes.
    pub fn of(header: &[u8]) -> Result<Self> {
        Ok(Self::new(ObjectRef::of(header), Header::from_cbor(header)?, BTreeMap::new()))
    }

    pub(super) fn new(id: ObjectRef, header: Header, repo_files: BTreeMap<String, ObjectRef>) -> Self {
        Self { id, header: Arc::new(header), repo_files: Arc::new(repo_files) }
    }

    /// Itself, unless a tensor's encoding is outside the closed set of
    /// [`ExecLayout::validate_canonical`] (e.g. ComfyUI's NVFP4 `high_first` or `cublas_128x4`).
    pub fn canonical(self) -> Result<Self> {
        for (_, tensor) in self.header.tensors() {
            ExecLayout::validate_canonical(tensor)?;
        }
        Ok(self)
    }
}

/// What to fetch or check: everything, some components, filtered tensors of a component,
/// repository side-files, explicit tensors, one part's range, or assets.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Selection {
    #[default]
    All,
    /// Legacy names. Includes automatically inferred companion components.
    Components(Vec<String>),
    /// All and only these declared components, including explicit tokenizers and processors.
    ExactComponents(Vec<String>),
    /// Only the header. No payload is required.
    MetadataOnly,
    /// Select a component's tensors via optional include patterns and exclude patterns
    /// (matched by [`crate::format::tensor_key_matches_pattern`]), plus optional assets.
    ComponentFilter {
        component: String,
        include: Option<Vec<String>>,
        exclude: Vec<String>,
        include_assets: bool,
    },
    /// Select specific repository side-files from the commit [`crate::format::Tree`] (e.g.
    /// `tables/index.json` and precomputed side-file tables).
    RepoFiles { paths: Vec<String> },
    Tensors {
        component: String,
        keys: Vec<String>,
    },
    Part {
        component: String,
        key: String,
        role: Option<String>,
        range: Option<Range<u64>>,
    },
    Assets {
        component: String,
        names: Option<Vec<String>>,
    },
}

/// Compute a deterministic SHA-256 fingerprint over the sorted weighted tensors of `component`
/// in `header` ONLY — strictly excluding tokenizer/processor/chat-template assets,
/// `component.config`, `component.class`, and checkpoint header metadata.
pub fn component_weights_fingerprint_header(header: &Header, component: &str) -> Result<String> {
    fn feed_str(h: &mut Sha256, s: &str) {
        h.update(&(s.len() as u64).to_le_bytes());
        h.update(s.as_bytes());
    }

    fn feed_shape(h: &mut Sha256, shape: &[u64]) {
        h.update(&(shape.len() as u64).to_le_bytes());
        for &d in shape {
            h.update(&d.to_le_bytes());
        }
    }

    fn feed_value(h: &mut Sha256, val: &FormatValue) {
        match val {
            FormatValue::Bool(b) => {
                h.update(b"B");
                h.update(&[u8::from(*b)]);
            }
            FormatValue::Int(i) => {
                h.update(b"I");
                h.update(&i.to_le_bytes());
            }
            FormatValue::Str(s) => {
                h.update(b"S");
                feed_str(h, s);
            }
            FormatValue::List(items) => {
                h.update(b"L");
                h.update(&(items.len() as u64).to_le_bytes());
                for item in items {
                    feed_value(h, item);
                }
            }
            FormatValue::Map(map) => {
                h.update(b"M");
                h.update(&(map.len() as u64).to_le_bytes());
                for (k, v) in map {
                    feed_str(h, k);
                    feed_value(h, v);
                }
            }
        }
    }

    fn feed_location(h: &mut Sha256, header: &Header, loc: &Location) -> Result<()> {
        let spans = header.spans(loc);
        h.update(&(spans.len() as u64).to_le_bytes());
        for span in spans {
            let chunk = header
                .chunks
                .get(span.chunk)
                .ok_or_else(|| format::Error::Invalid(format!("no chunk {}", span.chunk)))?;
            feed_str(h, &chunk.sha256);
            h.update(&span.start.to_le_bytes());
            h.update(&span.length.to_le_bytes());
        }
        Ok(())
    }

    let comp = header
        .component(component)
        .ok_or_else(|| format::Error::Invalid(format!("no component {component:?}")))?;
    if comp.tensors.is_empty() {
        return Err(format::Error::Invalid(format!(
            "component {component:?} has no weight tensors"
        ))
        .into());
    }
    let mut tensors: Vec<&Tensor> = comp.tensors.iter().collect();
    tensors.sort_by(|a, b| a.key.cmp(&b.key));

    let mut h = Sha256::new();
    h.update(b"tensorfs-component-weights-v1\0");
    h.update(&(tensors.len() as u64).to_le_bytes());
    for t in tensors {
        feed_str(&mut h, &t.key);
        feed_str(&mut h, t.dtype.name());
        feed_shape(&mut h, &t.shape);
        match &t.body {
            Body::Data(loc) => {
                h.update(b"D");
                feed_location(&mut h, header, loc)?;
            }
            Body::Encoded { encoding, parts } => {
                h.update(b"E");
                feed_str(&mut h, &encoding.scheme);
                h.update(&(encoding.params.len() as u64).to_le_bytes());
                for (k, v) in &encoding.params {
                    feed_str(&mut h, k);
                    feed_value(&mut h, v);
                }
                let mut sorted_parts: Vec<_> = parts.iter().collect();
                sorted_parts.sort_by(|a, b| a.role.cmp(&b.role));
                h.update(&(sorted_parts.len() as u64).to_le_bytes());
                for p in sorted_parts {
                    feed_str(&mut h, &p.role);
                    feed_str(&mut h, p.dtype.name());
                    feed_shape(&mut h, &p.shape);
                    feed_location(&mut h, header, &p.at())?;
                }
            }
        }
    }
    Ok(sha256_hex(&h.finish()))
}

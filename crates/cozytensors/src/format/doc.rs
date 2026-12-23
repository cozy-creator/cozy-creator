//! Objects, the header and the tensor model. The header parses through `cbor`; validation
//! happens once, in [`Header::new`].

use std::collections::{BTreeMap, HashMap};

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{cbor, invalid, Config, Dtype, Error, Result, Value, ALIGN};

/// Free-form metadata, and a scheme's params.
pub type Metadata = BTreeMap<String, Value>;

/// An immutable object: `{sha256, length}`, stored at `blobs/<aa>/<bb>/<sha256>`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "RefWire")]
pub struct ObjectRef {
    pub sha256: String,
    pub length: u64,
}

#[derive(Deserialize)]
struct RefWire {
    sha256: String,
    length: u64,
}

impl TryFrom<RefWire> for ObjectRef {
    type Error = Error;
    fn try_from(w: RefWire) -> Result<Self> {
        ObjectRef::new(w.sha256, w.length)
    }
}

impl ObjectRef {
    /// Construct a validated `ObjectRef`, rejecting digests that are not 64 lowercase hex digits.
    pub fn new(sha256: impl Into<String>, length: u64) -> Result<ObjectRef> {
        let sha256 = sha256.into();
        if !is_digest(&sha256) {
            return invalid(format!(
                "sha256 {sha256:?} is not 64 lowercase hex digits"
            ));
        }
        Ok(ObjectRef { sha256, length })
    }

    pub fn of(bytes: &[u8]) -> ObjectRef {
        let digest = Sha256::digest(bytes);
        let sha256 = digest.iter().map(|b| format!("{b:02x}")).collect();
        ObjectRef {
            sha256,
            length: bytes.len() as u64,
        }
    }

    /// `sha256:<hex>`, the object's name where a digest is named alone.
    pub fn id(&self) -> String {
        format!("sha256:{}", self.sha256)
    }

    /// The object's key in a store or static origin (`blobs/<aa>/<bb>/<sha256>`), rejecting
    /// malformed digests (`tfs-313` / TV-9).
    pub fn try_key(&self) -> Result<String> {
        let h = &self.sha256;
        if !is_digest(h) {
            return invalid(format!("sha256 {h:?} is not 64 lowercase hex digits"));
        }
        Ok(format!("blobs/{}/{}/{h}", &h[..2], &h[2..4]))
    }

    /// The object's key in a store or static origin. Never panics on malformed digests and never
    /// emits path-traversal segments (prefer [`ObjectRef::try_key`] in fallible paths).
    pub fn key(&self) -> String {
        self.try_key().unwrap_or_else(|_| "blobs/invalid".to_owned())
    }
}

/// `cozytensors/1`: one variant of a model, self-contained: its pipeline, its components (class,
/// config, tensors, assets), the chunk objects the tensors live in, and loading metadata.
/// Components, each component's tensors and each tensor's parts are in construction order (the
/// order a model builds and fills them), which the header's bytes and digest carry. Lookup by
/// name goes through an index built by [`Header::new`].
#[derive(Debug, Clone, Default)]
pub struct Header {
    pub chunks: Vec<ObjectRef>,
    pipeline: Option<Pipeline>,
    components: Vec<Component>,
    /// Loading metadata: `source`, `filled`, per-file safetensors `__metadata__`, `provenance`.
    pub metadata: Metadata,
    /// Component name → (its index, tensor key → tensor index).
    index: HashMap<String, (usize, HashMap<String, usize>)>,
    /// Pack-time logical group assignment per `(component_idx, tensor_idx)` (`tfs-315` / `tfs-316`).
    /// Strictly independent of `<= 64 MiB` physical chunk / transfer-window boundaries.
    tensor_groups: HashMap<(usize, usize), u32>,
}

/// Pack-time logical tensor group descriptor (`tfs-315` / `tfs-316`).
///
/// A logical group identifies a set of tensors packed together by explicit `group_id` metadata
/// (replacing hardcoded `"adaln"` / `"vision"` key-prefix heuristics). Its byte span may exceed
/// the `64 MiB` physical transfer window cap and stream cleanly across `1..N` contiguous chunks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupDescriptor {
    pub group_id: u32,
    pub component: String,
    pub tensor_keys: Vec<String>,
    pub chunks: Vec<usize>,
    pub total_bytes: u64,
}

/// The recipe that wrote a lane (`metadata.provenance`, spec §4): its package and release, its
/// name and fingerprint, the source header it read and its plan. No reader needs it to load the
/// lane, and a writer never carries it over from a base.
#[derive(Debug, Clone, PartialEq)]
pub struct Provenance {
    pub package: String,
    pub release: String,
    pub recipe: String,
    pub fingerprint: String,
    pub source: String,
    pub plan: Value,
}

impl Provenance {
    pub const KEY: &'static str = "provenance";
}

impl PartialEq for Header {
    fn eq(&self, other: &Header) -> bool {
        (
            &self.chunks,
            &self.pipeline,
            &self.components,
            &self.metadata,
            &self.tensor_groups,
        ) == (
            &other.chunks,
            &other.pipeline,
            &other.components,
            &other.metadata,
            &other.tensor_groups,
        )
    }
}

/// A class as `[library, version, name]`: a library, its version and the class's name in it
/// (`["diffusers", "0.35.1", "SD3Transformer2DModel"]`), for any implementation and never an
/// import path. `["", "", ""]` is an unknown model, the only class with an empty library;
/// `version` is `""` when nothing records it.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct ClassRef {
    pub library: String,
    pub version: String,
    pub name: String,
}

impl ClassRef {
    pub fn new(library: &str, version: &str, name: &str) -> ClassRef {
        let text = str::to_owned;
        ClassRef { library: text(library), version: text(version), name: text(name) }
    }

    /// An unknown model's class, `["", "", ""]`.
    pub fn is_unknown(&self) -> bool {
        self.library.is_empty()
    }

    /// Refuses an empty library with a name or version.
    pub fn check(&self, what: &str) -> Result<()> {
        if self.is_unknown() && (!self.version.is_empty() || !self.name.is_empty()) {
            return invalid(format!("{what}: a class with a name or version names its library"));
        }
        Ok(())
    }
}

/// What `model_index.json` held.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Pipeline {
    pub class: ClassRef,
    pub config: Config,
}

/// One model component, named by its folder: its class, config, tensors and assets.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Component {
    pub name: String,
    pub class: ClassRef,
    pub config: Config,
    pub tensors: Vec<Tensor>,
    /// Run data in the component's folder (`tokenizer.json`, `vocab.json`, ...), by path
    /// relative to it.
    pub assets: BTreeMap<String, ObjectRef>,
    /// The config's file name, when it isn't `config.json`.
    pub config_file: Option<String>,
}

impl Component {
    /// The config's file name: [`Component::config_file`] or `config.json`.
    pub fn config_name(&self) -> &str {
        self.config_file.as_deref().unwrap_or(CONFIG_FILE)
    }

    /// Deserialize the component's stored config directly into `T`, without round-tripping
    /// through JSON text.
    pub fn config_as<T: DeserializeOwned>(&self) -> Result<T> {
        T::deserialize(ConfigDeserializer(&self.config))
            .map_err(|e| Error::Invalid(format!("component {:?}: config: {e}", self.name)))
    }
}

/// Borrowing deserializer over a component's [`Config`] map with full JSON-object semantics
/// (`Option<T>` and newtype wrappers work the same as deserializing from `Value::Object`).
struct ConfigDeserializer<'de>(&'de Config);

impl<'de> serde::Deserializer<'de> for ConfigDeserializer<'de> {
    type Error = serde_json::Error;

    fn deserialize_any<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> std::result::Result<V::Value, Self::Error> {
        self.0.deserialize_any(visitor)
    }

    fn deserialize_option<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> std::result::Result<V::Value, Self::Error> {
        visitor.visit_some(self)
    }

    fn deserialize_newtype_struct<V: serde::de::Visitor<'de>>(
        self,
        _name: &'static str,
        visitor: V,
    ) -> std::result::Result<V::Value, Self::Error> {
        visitor.visit_newtype_struct(self)
    }

    fn deserialize_enum<V: serde::de::Visitor<'de>>(
        self,
        name: &'static str,
        variants: &'static [&'static str],
        visitor: V,
    ) -> std::result::Result<V::Value, Self::Error> {
        self.0.deserialize_enum(name, variants, visitor)
    }

    fn deserialize_ignored_any<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> std::result::Result<V::Value, Self::Error> {
        self.0.deserialize_ignored_any(visitor)
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
        bytes byte_buf unit unit_struct seq tuple tuple_struct map struct identifier
    }
}

/// A component config's file name unless `config_file` says otherwise.
pub const CONFIG_FILE: &str = "config.json";

/// A tensor: its key, logical dtype and shape, and either its bytes or its encoded parts.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    pub key: String,
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    pub body: Body,
}

/// Where a tensor's bytes are: one plain range, or an encoding's parts.
#[derive(Debug, Clone, PartialEq)]
pub enum Body {
    /// Plain: the bytes at `data` are the tensor, little-endian, row-major.
    Data(Location),
    /// Encoded: `encoding` names the scheme that turns `parts` into the logical tensor.
    Encoded {
        encoding: Encoding,
        parts: Vec<Part>,
    },
}

impl Tensor {
    /// An encoded tensor's part by role.
    pub fn part(&self, role: &str) -> Option<&Part> {
        match &self.body {
            Body::Encoded { parts, .. } => parts.iter().find(|p| p.role == role),
            Body::Data(_) => None,
        }
    }

    /// Every stored range, in order: a plain tensor's data (role `""`), or each part.
    pub fn locations(&self) -> Vec<(&str, Location)> {
        match &self.body {
            Body::Data(at) => vec![("", *at)],
            Body::Encoded { parts, .. } => {
                parts.iter().map(|p| (p.role.as_str(), p.at())).collect()
            }
        }
    }
}

/// `chunk` indexes `Header::chunks`. A range longer than the rest of its chunk continues at
/// offset 0 of the following chunks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Location {
    pub chunk: u64,
    pub offset: u64,
    pub length: u64,
}

/// One stored part of an encoded tensor.
#[derive(Debug, Clone, PartialEq)]
pub struct Part {
    pub role: String,
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    pub chunk: u64,
    pub offset: u64,
    pub length: u64,
}

impl Part {
    pub fn at(&self) -> Location {
        Location {
            chunk: self.chunk,
            offset: self.offset,
            length: self.length,
        }
    }
}

/// How row blocks' scales are stored; the param values of `scale_layout`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScaleLayout {
    /// `[lead…, W]`: element `i·W + b`.
    RowMajor,
    /// `[W, R]`: element `b·R + i` (GPTQ's and AWQ's `[K/g, N]`).
    Transposed,
    /// cuBLAS's tiles of 128 rows × 4 blocks, zero-padded, each matrix `[N, C]` of a stack on its own:
    /// `[…stack, 128·⌈N/128⌉, 4·⌈W/4⌉]` (ComfyUI). `at` takes one matrix's rows.
    Cublas128x4,
}

impl ScaleLayout {
    /// The rows one stored run of scales holds, for a read of some rows (tfs-303): each row's own
    /// run where they are stored row by row.
    pub fn row_tile(self) -> Option<u64> {
        match self {
            ScaleLayout::RowMajor => Some(1),
            ScaleLayout::Transposed | ScaleLayout::Cublas128x4 => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            ScaleLayout::RowMajor => "row_major",
            ScaleLayout::Transposed => "transposed",
            ScaleLayout::Cublas128x4 => "cublas_128x4",
        }
    }

    pub fn parse(name: &str) -> Option<ScaleLayout> {
        [Self::RowMajor, Self::Transposed, Self::Cublas128x4]
            .into_iter()
            .find(|l| l.name() == name)
    }
}

/// Which nibble of a byte holds an F4 pair's even element: ModelOpt's low, ComfyUI's high.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NibbleOrder {
    LowFirst,
    HighFirst,
}

impl NibbleOrder {
    pub fn name(self) -> &'static str {
        match self {
            NibbleOrder::LowFirst => "low_first",
            NibbleOrder::HighFirst => "high_first",
        }
    }
}

/// How nvfp4's global scales, `scale_2` and `input_scale`, apply: multiplied (ModelOpt,
/// ComfyUI) or divided, being reciprocals (compressed-tensors' `weight_global_scale` and
/// `input_global_scale`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GlobalScale {
    Multiply,
    Divide,
}

impl GlobalScale {
    pub fn name(self) -> &'static str {
        match self {
            GlobalScale::Multiply => "multiply",
            GlobalScale::Divide => "divide",
        }
    }
}

/// A scheme name from the spec's registry and its explicit params.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Encoding {
    pub scheme: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub params: Metadata,
}

impl Encoding {
    pub(crate) fn of(scheme: &str, params: &[(&str, Value)]) -> Encoding {
        Encoding {
            scheme: scheme.into(),
            params: params.iter().map(|(k, v)| ((*k).into(), v.clone())).collect(),
        }
    }

    /// One scale for the tensor, its part stored as the producer wrote it (`F32`, `BF16` or `F16`).
    pub fn fp8_tensorwise() -> Encoding {
        Self::of("fp8.tensorwise", &[])
    }

    /// A scale per row.
    pub fn fp8_rowwise() -> Encoding {
        Self::of("fp8.rowwise", &[])
    }

    pub fn int8_tensorwise() -> Encoding {
        Self::of("int8.tensorwise", &[])
    }

    pub fn int8_rowwise() -> Encoding {
        Self::of("int8.rowwise", &[])
    }

    pub fn int8_convrot(rotation_size: u64) -> Encoding {
        Self::of(
            "int8.convrot",
            &[
                ("rotation", "kron_regular_h4".into()),
                ("rotation_size", rotation_size.into()),
            ],
        )
    }

    pub fn w4a8_convrot(rotation_size: u64) -> Encoding {
        Self::of(
            "w4a8.convrot",
            &[
                ("group_size", 16u64.into()),
                ("rotation", "kron_regular_h4".into()),
                ("rotation_size", rotation_size.into()),
            ],
        )
    }

    pub fn nvfp4(global: GlobalScale, nibbles: NibbleOrder, layout: ScaleLayout) -> Encoding {
        Self::of(
            "nvfp4",
            &[
                ("block_size", 16u64.into()),
                ("global_scale", global.name().into()),
                ("nibble_order", nibbles.name().into()),
                ("scale_layout", layout.name().into()),
            ],
        )
    }

    pub fn mxfp8(scale_layout: ScaleLayout) -> Encoding {
        Self::of(
            "mxfp8",
            &[
                ("block_size", 32u64.into()),
                ("scale_layout", scale_layout.name().into()),
            ],
        )
    }

    /// Canonical GGML block quantization encoding (`ggml.q8_0`, `ggml.q4_k`, `ggml.q5_k`, `ggml.q6_k`).
    pub fn ggml(quant: crate::exec_layout::GgmlQuant) -> Encoding {
        Self::of(
            quant.scheme_name(),
            &[("block_size", quant.block_size().into())],
        )
    }
}

/// `nvfp4 {block_size: 16, global_scale: "multiply", ...}`: params in key order.
impl std::fmt::Display for Encoding {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{} {}", self.scheme, Value::Map(self.params.clone()))
    }
}

/// One chunk's share of a [`Location`]: bytes `start..start + length` of `chunk`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub chunk: usize,
    pub start: u64,
    pub length: u64,
}

impl Header {
    /// A header with `components` in the given (construction) order. Refuses repeated names,
    /// keys or roles, locations outside `chunks`, asset names that are not paths, and a
    /// `config_file` of `config.json` or that names an asset.
    pub fn new(
        chunks: Vec<ObjectRef>,
        pipeline: Option<Pipeline>,
        components: Vec<Component>,
        metadata: Metadata,
    ) -> Result<Header> {
        let mut header = Header {
            chunks,
            pipeline,
            components: Vec::new(),
            metadata,
            index: HashMap::new(),
            tensor_groups: HashMap::new(),
        };
        // rooms[i]: the bytes of chunks[i..].
        let mut rooms: Vec<u128> = header.chunks.iter().rev()
            .scan(0u128, |sum, c| {
                *sum += c.length as u128;
                Some(*sum)
            })
            .collect();
        rooms.reverse();
        if let Some(p) = &header.pipeline {
            p.class.check("the pipeline")?;
        }
        for (ci, component) in components.iter().enumerate() {
            let name = &component.name;
            component.class.check(name)?;
            if !segment(name) {
                return invalid(format!(
                    "component name {name:?} is not one plain path segment"
                ));
            }
            if let Some(file) = &component.config_file {
                if file == CONFIG_FILE || !path(file) {
                    return invalid(format!("component {name:?}: config_file {file:?}"));
                }
            }
            if let Some(asset) = (component.assets.keys())
                .find(|a| !path(a) || *a == component.config_name())
            {
                return invalid(format!(
                    "component {name:?}: asset {asset:?} is not a path or is its config file"
                ));
            }
            let mut keys = HashMap::with_capacity(component.tensors.len());
            for (ti, t) in component.tensors.iter().enumerate() {
                let key = &t.key;
                if key.is_empty() || keys.insert(key.clone(), ti).is_some() {
                    return invalid(format!(
                        "component {name:?}: tensor key {key:?} is empty or repeated"
                    ));
                }
                match &t.body {
                    Body::Data(loc) => {
                        header.check(&rooms, loc, &t.dtype, &t.shape, || format!("{name}/{key}"))?
                    }
                    Body::Encoded { encoding, parts } => {
                        // The logical size is a format constraint, even for an unknown scheme.
                        if t.dtype.bits().is_some() && t.dtype.byte_len(&t.shape).is_none() {
                            return invalid(format!(
                                "{name}/{key}: {} {:?} overflows or is not whole bytes",
                                t.dtype, t.shape
                            ));
                        }
                        if encoding.scheme.is_empty() || parts.is_empty() {
                            return invalid(format!("{name}/{key}: no scheme or no parts"));
                        }
                        for (i, p) in parts.iter().enumerate() {
                            let role = &p.role;
                            if role.is_empty() || parts[..i].iter().any(|o| &o.role == role) {
                                return invalid(format!(
                                    "{name}/{key}: part role {role:?} is empty or repeated"
                                ));
                            }
                            let what = || format!("{name}/{key} part {role}");
                            header.check(&rooms, &p.at(), &p.dtype, &p.shape, what)?;
                        }
                    }
                }
            }
            if header.index.insert(name.clone(), (ci, keys)).is_some() {
                return invalid(format!("component {name:?} is repeated"));
            }
        }
        header.components = components;
        Ok(header)
    }

    /// A header from its bytes (spec §9), read strictly.
    pub fn from_cbor(bytes: &[u8]) -> Result<Header> {
        cbor::read(bytes)
    }
    /// The header's deterministic bytes.
    pub fn to_cbor(&self) -> Result<Vec<u8>> {
        cbor::write(self)
    }

    /// What `model_index.json` held; `None` for a checkpoint of one model.
    pub fn pipeline(&self) -> Option<&Pipeline> {
        self.pipeline.as_ref()
    }

    /// The components, in construction order.
    pub fn components(&self) -> &[Component] {
        &self.components
    }

    /// Every component's assets: (component, asset path, object).
    pub fn assets(&self) -> impl Iterator<Item = (&str, &str, &ObjectRef)> {
        self.components.iter().flat_map(|c| {
            (c.assets.iter()).map(move |(path, r)| (c.name.as_str(), path.as_str(), r))
        })
    }

    /// The header's closure besides itself: its chunks, then every component's assets.
    pub fn objects(&self) -> impl Iterator<Item = &ObjectRef> {
        self.chunks.iter().chain(self.assets().map(|(_, _, r)| r))
    }

    /// The distinct encodings, in order of first citation by the tensors (the header's table).
    pub fn encodings(&self) -> Vec<&Encoding> {
        let mut out: Vec<&Encoding> = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for (_, t) in self.tensors() {
            if let Body::Encoded { encoding, .. } = &t.body {
                if seen.insert(encoding) {
                    out.push(encoding);
                }
            }
        }
        out
    }

    pub fn component(&self, name: &str) -> Option<&Component> {
        self.index.get(name).map(|(i, _)| &self.components[*i])
    }

    pub fn tensor(&self, component: &str, key: &str) -> Option<&Tensor> {
        let (ci, ti) = self.position(component, key)?;
        Some(&self.components[ci].tensors[ti])
    }

    /// Where a tensor is in construction order: (its component's index, its index there).
    pub fn position(&self, component: &str, key: &str) -> Option<(usize, usize)> {
        let (ci, keys) = self.index.get(component)?;
        Some((*ci, *keys.get(key)?))
    }

    /// Pack-time logical `group_id` assigned to `(component, key)`, if any (`tfs-315`, `tfs-316`).
    pub fn tensor_group_id(&self, component: &str, key: &str) -> Option<u32> {
        let pos = self.position(component, key)?;
        self.tensor_groups.get(&pos).copied()
    }

    /// Internal lookup by `(component_idx, tensor_idx)` used by deterministic CBOR serialization.
    pub(super) fn tensor_group_id_at(&self, component_idx: usize, tensor_idx: usize) -> Option<u32> {
        self.tensor_groups.get(&(component_idx, tensor_idx)).copied()
    }

    /// Assign or clear the pack-time logical `group_id` for `(component, key)`.
    ///
    /// Logical group identity is independent of `<= 64 MiB` physical chunk/transfer windows.
    pub fn set_tensor_group_id(
        &mut self,
        component: &str,
        key: &str,
        group_id: Option<u32>,
    ) -> Result<()> {
        let pos = self.position(component, key).ok_or_else(|| {
            Error::Invalid(format!("tensor {component}/{key} does not exist in header"))
        })?;
        match group_id {
            Some(gid) => {
                self.tensor_groups.insert(pos, gid);
            }
            None => {
                self.tensor_groups.remove(&pos);
            }
        }
        Ok(())
    }

    /// Internal setter used by CBOR decoding after [`Header::new`] validates structure.
    pub(super) fn set_tensor_groups_raw(&mut self, groups: HashMap<(usize, usize), u32>) {
        self.tensor_groups = groups;
    }

    /// All tensors in `component` tagged with `group_id`, in construction order.
    pub fn group_tensors(&self, component: &str, group_id: u32) -> Vec<&Tensor> {
        let Some((ci, _)) = self.index.get(component) else {
            return Vec::new();
        };
        self.components[*ci]
            .tensors
            .iter()
            .enumerate()
            .filter_map(|(ti, t)| {
                (self.tensor_groups.get(&(*ci, ti)).copied() == Some(group_id)).then_some(t)
            })
            .collect()
    }

    /// Summarize all distinct pack-time logical groups present in `component`, sorted by `group_id`.
    pub fn logical_groups(&self, component: &str) -> Vec<GroupDescriptor> {
        let Some((ci, _)) = self.index.get(component) else {
            return Vec::new();
        };
        let mut by_id: BTreeMap<u32, (Vec<String>, std::collections::BTreeSet<usize>, u64)> =
            BTreeMap::new();
        for (ti, tensor) in self.components[*ci].tensors.iter().enumerate() {
            let Some(&gid) = self.tensor_groups.get(&(*ci, ti)) else {
                continue;
            };
            let entry = by_id.entry(gid).or_default();
            entry.0.push(tensor.key.clone());
            for (_, loc) in tensor.locations() {
                entry.2 = entry.2.saturating_add(loc.length);
                for span in self.spans(&loc) {
                    entry.1.insert(span.chunk);
                }
            }
        }
        by_id
            .into_iter()
            .map(|(group_id, (tensor_keys, chunks, total_bytes))| GroupDescriptor {
                group_id,
                component: component.to_owned(),
                tensor_keys,
                chunks: chunks.into_iter().collect(),
                total_bytes,
            })
            .collect()
    }

    /// Every tensor with its component's name, in construction order.
    pub fn tensors(&self) -> impl Iterator<Item = (&str, &Tensor)> {
        self.components
            .iter()
            .flat_map(|c| c.tensors.iter().map(move |t| (c.name.as_str(), t)))
    }

    /// The per-chunk spans of a location that [`Header::new`] accepted.
    pub fn spans(&self, at: &Location) -> Vec<Span> {
        let mut out = Vec::new();
        let (mut chunk, mut start, mut left) = (at.chunk as usize, at.offset, at.length);
        while left > 0 {
            let length = left.min(self.chunks[chunk].length - start);
            out.push(Span {
                chunk,
                start,
                length,
            });
            (chunk, start, left) = (chunk + 1, 0, left - length);
        }
        out
    }

    /// Sizes known dtypes; an unknown dtype's `length` stands as written. `rooms[i]` is the
    /// bytes of `chunks[i..]`.
    fn check(
        &self,
        rooms: &[u128],
        at: &Location,
        dtype: &Dtype,
        shape: &[u64],
        what: impl Fn() -> String,
    ) -> Result<()> {
        match (dtype.bits(), dtype.byte_len(shape)) {
            (None, _) => {}
            (_, Some(n)) if n == at.length => {}
            (_, Some(n)) => {
                return invalid(format!(
                    "{}: length {} but {dtype} {shape:?} is {n} bytes",
                    what(),
                    at.length
                ))
            }
            (_, None) => {
                return invalid(format!(
                    "{}: {dtype} {shape:?} overflows or is not whole bytes",
                    what()
                ))
            }
        }
        if at.length == 0 {
            return Ok(());
        }
        let Some(first) = self.chunks.get(at.chunk as usize) else {
            return invalid(format!(
                "{}: chunk {} of {}",
                what(),
                at.chunk,
                self.chunks.len()
            ));
        };
        if !at.offset.is_multiple_of(ALIGN) {
            return invalid(format!("{}: offset {} is not 4 KiB aligned", what(), at.offset));
        }
        let room = rooms[at.chunk as usize];
        if at.offset >= first.length || at.offset as u128 + at.length as u128 > room {
            return invalid(format!(
                "{}: bytes {}+{} run past the chunks",
                what(),
                at.offset,
                at.length
            ));
        }
        Ok(())
    }
}

/// 64 lowercase hex digits: a sha256 as objects are named.
pub fn is_digest(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// A path segment: not empty, `.` or `..`, and no separator or NUL.
pub fn segment(s: &str) -> bool {
    !s.is_empty() && s != "." && s != ".." && !s.contains(['/', '\\', '\0'])
}

/// One or more segments joined by `/`.
pub(super) fn path(s: &str) -> bool {
    s.split('/').all(segment)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::config_json;

    fn diffusers_component() -> Component {
        let raw = serde_json::json!({
            "in_channels": 16,
            "patch_size": 2,
            "norm_eps": 1e-06,
            "scaling_factor": 1.0,
            "shift": -3,
            "use_bias": true,
            "optional_null": null,
            "axes_dims_rope": [16, 56, 56],
            "nested": { "mode": "exact", "ratio": 0.5 },
        });
        let config = raw.as_object().cloned().unwrap();
        let header = Header::new(
            Vec::new(),
            None,
            vec![Component {
                name: "transformer".into(),
                class: ClassRef::new("diffusers", "0.35.1", "DiTModel"),
                config,
                ..Default::default()
            }],
            Metadata::new(),
        )
        .unwrap();
        let roundtripped = Header::from_cbor(&header.to_cbor().unwrap()).unwrap();
        roundtripped.component("transformer").unwrap().clone()
    }

    #[test]
    fn config_as_matches_json_roundtrip_and_decodes_typed_structs() {
        let comp = diffusers_component();

        // Direct Value deserialization matches the legacy config_json -> from_slice round trip.
        let direct: serde_json::Value = comp.config_as().unwrap();
        let legacy: serde_json::Value = serde_json::from_slice(&config_json(&comp.config)).unwrap();
        assert_eq!(direct, legacy);

        #[derive(Debug, PartialEq, Deserialize)]
        struct Nested {
            mode: String,
            ratio: f64,
        }
        #[derive(Debug, PartialEq, Deserialize)]
        struct TypedCfg {
            in_channels: u64,
            norm_eps: f64,
            scaling_factor: f64,
            shift: i64,
            use_bias: bool,
            optional_null: Option<String>,
            axes_dims_rope: Vec<u64>,
            nested: Nested,
        }
        #[derive(Debug, PartialEq, Deserialize)]
        struct NewtypeCfg(TypedCfg);

        let typed: TypedCfg = comp.config_as().unwrap();
        assert_eq!(typed.in_channels, 16);
        assert_eq!(typed.norm_eps.to_bits(), 1e-06_f64.to_bits());
        assert_eq!(typed.scaling_factor.to_bits(), 1.0_f64.to_bits());
        assert_eq!(typed.shift, -3);
        assert!(typed.use_bias);
        assert_eq!(typed.optional_null, None);
        assert_eq!(typed.axes_dims_rope, vec![16, 56, 56]);
        assert_eq!(typed.nested.mode, "exact");
        assert_eq!(typed.nested.ratio.to_bits(), 0.5_f64.to_bits());

        let wrapped: NewtypeCfg = comp.config_as().unwrap();
        assert_eq!(wrapped.0, typed);
        let optional: Option<TypedCfg> = comp.config_as().unwrap();
        assert_eq!(optional, Some(typed));
    }

    #[test]
    fn config_as_error_names_component() {
        let comp = diffusers_component();

        #[derive(Debug, Deserialize)]
        struct MissingField {
            #[allow(dead_code)]
            required_absent: u64,
        }
        let err = comp.config_as::<MissingField>().unwrap_err();
        let msg = err.to_string();
        assert!(matches!(err, Error::Invalid(_)), "expected Error::Invalid, got {err:?}");
        assert!(msg.contains("transformer"), "error should name component: {msg}");
        assert!(msg.contains("required_absent"), "error should name missing field: {msg}");

        #[derive(Debug, Deserialize)]
        struct WrongType {
            #[allow(dead_code)]
            in_channels: String,
        }
        let err = comp.config_as::<WrongType>().unwrap_err();
        let msg = err.to_string();
        assert!(matches!(err, Error::Invalid(_)), "expected Error::Invalid, got {err:?}");
        assert!(msg.contains("transformer"), "error should name component: {msg}");
    }
}

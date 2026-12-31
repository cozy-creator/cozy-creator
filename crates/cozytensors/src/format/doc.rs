//! Objects, the header and the tensor model. The header parses through `cbor`; validation
//! happens once, in [`Header::new`].

use std::collections::{BTreeMap, HashMap};

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{
    cbor, invalid, Config, Dtype, Error, Result, Value, ALIGN, GROUP_ADAPTER_STAGE_BASE,
    GROUP_PINNED_SHARED, GROUP_STAGE_ONLY_BASE, HEADER_FORMAT, HEADER_FORMAT_V2, SLAB_ALIGN,
};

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

/// Major version of a [`Header`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum HeaderVersion {
    /// Legacy `cozytensors/1` header (4 KiB per-part alignment, optional `group_id`).
    #[default]
    V1,
    /// Execution-ready canonical `cozytensors/2` header (mandatory open namespaced `arch`,
    /// mandatory `group_id` + `GroupMeta`, canonical `ExecLayout`, pre-widened `F32` scales,
    /// 256B intra-slab alignment and 4 KiB group/chunk boundaries).
    V2,
}

/// Execution residency class for a pack-time logical tensor group in `cozytensors/2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GroupKind {
    /// Always-resident shared weights (embeddings, input/output projections, global norms).
    /// Canonical `group_id == 0` ([`GROUP_PINNED_SHARED`]).
    PinnedShared,
    /// One numbered execution block streamed as a contiguous slab (`group_id == index + 1`).
    StreamedBlock { index: u32 },
    /// Selectively-skippable or stage-only group (`group_id >= GROUP_STAGE_ONLY_BASE`).
    StageOnly,
}

impl GroupKind {
    /// Returns `true` when `group_id` obeys the canonical `cozytensors/2` namespace for this kind:
    /// - `PinnedShared` => `group_id == 0`
    /// - `StreamedBlock { index }` => `group_id == index + 1` (`< GROUP_STAGE_ONLY_BASE`)
    /// - `StageOnly` => `group_id >= GROUP_STAGE_ONLY_BASE`
    pub const fn matches_group_id(self, group_id: u32) -> bool {
        match self {
            Self::PinnedShared => group_id == GROUP_PINNED_SHARED,
            Self::StreamedBlock { index } => match index.checked_add(1) {
                Some(expected) => expected < GROUP_STAGE_ONLY_BASE && group_id == expected,
                None => false,
            },
            Self::StageOnly => group_id >= GROUP_STAGE_ONLY_BASE,
        }
    }
}

/// Pack-time metadata for one logical tensor group in a `cozytensors/2` component.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GroupMeta {
    pub kind: GroupKind,
    /// Exact contiguous slab byte length across this group's chunk(s), aligned to [`SLAB_ALIGN`]
    /// (256 bytes) and including any pre-zeroed 512-element GGML row tails.
    pub aligned_bytes: u64,
}

/// One `cozytensors/2` component declaration passed to [`Header::new_v2`].
#[derive(Debug, Clone, PartialEq)]
pub struct ComponentV2 {
    pub component: Component,
    /// Mandatory open, namespaced architecture tag (e.g. `"cozy.minimax_h3.dit/1"` or third-party
    /// `"alice/my_dit/1"` / `"org.example.my_dit/1"`).
    pub arch: String,
    /// Mandatory pack-time logical group metadata table keyed by `group_id`.
    pub groups: BTreeMap<u32, GroupMeta>,
    /// Mandatory per-tensor `group_id` aligned 1-to-1 with `component.tensors`.
    pub tensor_groups: Vec<u32>,
}

/// `cozytensors/1` or `cozytensors/2`: one variant of a model, self-contained: its pipeline, its
/// components (class, config, tensors, assets, plus `arch` & `groups` in v2), the chunk objects
/// the tensors live in, and loading metadata. Components, each component's tensors and each
/// tensor's parts are in construction order (the order a model builds and fills them), which the
/// header's bytes and digest carry. Lookup by name goes through an index built by [`Header::new`]
/// or [`Header::new_v2`].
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
    /// Optional in `cozytensors/1`, mandatory on every tensor in `cozytensors/2`.
    tensor_groups: HashMap<(usize, usize), u32>,
    /// Header format major version (`V1` = `"cozytensors/1"`, `V2` = `"cozytensors/2"`).
    version: HeaderVersion,
    /// Open namespaced component architecture tag per component index (mandatory in `cozytensors/2`).
    component_arches: HashMap<usize, String>,
    /// Pack-time logical group table per component index (mandatory in `cozytensors/2`).
    component_groups: HashMap<usize, BTreeMap<u32, GroupMeta>>,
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

/// One merged contiguous per-chunk byte span for a `cozytensors/2` logical `group_id` (e.g., a
/// paired MoE expert slab `(W_gate_up, W_down, scales)`), suitable for `O_DIRECT` / `io_uring`
/// slab streaming (`cr-805`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroupSlabSpan {
    pub chunk: usize,
    pub start: u64,
    /// Merged byte span length rounded up to [`ALIGN`] when within chunk bounds if the group
    /// itself starts at an [`ALIGN`] boundary, otherwise the exact byte span length.
    pub length: u64,
    /// Exact payload span end minus start before any trailing 4 KiB direct-read pad.
    pub payload_bytes: u64,
    /// `true` iff `start % ALIGN == 0 && length % ALIGN == 0` (eligible for zero-copy `O_DIRECT`).
    pub direct_aligned: bool,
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
            self.version,
            &self.component_arches,
            &self.component_groups,
        ) == (
            &other.chunks,
            &other.pipeline,
            &other.components,
            &other.metadata,
            &other.tensor_groups,
            other.version,
            &other.component_arches,
            &other.component_groups,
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

    /// Whether the tensors hold the values llama.cpp's converter wrote, whatever their names. For Qwen3.5 and later
    /// those aren't Hugging Face's: norms are `1 + w`, the delta net's value heads go round the key heads, and the decay
    /// is `-exp(A_log)`. The config says so (`cozytensors/2`, or a GGUF's own metadata), else the record an import keeps.
    pub fn gguf_values(&self) -> bool {
        self.config.get(GGUF_VALUES).and_then(serde_json::Value::as_bool).unwrap_or_else(|| {
            self.config.contains_key("general.architecture") || self.assets.keys().any(|name| is_gguf_record(name))
        })
    }
}

/// The config's key for [`Component::gguf_values`].
pub const GGUF_VALUES: &str = "cozy_gguf_canonical";

/// Whether an asset is the record of the GGUF its component was imported from: its metadata and tensor table.
pub fn is_gguf_record(asset: &str) -> bool {
    asset.to_ascii_lowercase().ends_with(".gguf.json")
}

/// By which rule a GGUF's own tokenizer cuts a text into words. The file only names it (`tokenizer.ggml.pre`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgufWords {
    Gpt2,
    Llama3,
    Qwen2,
    Qwen35,
    Qwen4,
    Tekken,
}

impl GgufWords {
    /// The rule llama.cpp takes for `name` (b13710, `src/llama-vocab.cpp`). None: one this version doesn't know, as llama.cpp
    /// refuses one that it doesn't. Two are ours: `gpt2`, as some files spell `gpt-2`, and GPT-2's rule for a file that names
    /// none or `default`, which is nearer than llama.cpp's to what such a model was trained with (cr-593).
    pub fn named(name: &str) -> Option<Self> {
        Some(match name {
            "" | "default" | "gpt-2" | "gpt2" => Self::Gpt2,
            "llama-bpe" | "llama3" | "llama-v3" => Self::Llama3,
            "qwen2" | "deepseek-r1-qwen" => Self::Qwen2,
            "qwen35" => Self::Qwen35,
            "qwen4" => Self::Qwen4,
            "tekken" => Self::Tekken,
            _ => return None,
        })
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

    pub fn int4_convrot(rotation_size: u64) -> Encoding {
        Self::of(
            "int4.convrot",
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
    /// A `cozytensors/1` header with `components` in the given (construction) order. Refuses
    /// repeated names, keys or roles, locations outside `chunks`, asset names that are not paths,
    /// and a `config_file` of `config.json` or that names an asset.
    pub fn new(
        chunks: Vec<ObjectRef>,
        pipeline: Option<Pipeline>,
        components: Vec<Component>,
        metadata: Metadata,
    ) -> Result<Header> {
        Self::build(chunks, pipeline, components, metadata, HeaderVersion::V1, ALIGN)
    }

    /// Construct and strictly validate a `cozytensors/2` execution-ready header (spec §12).
    ///
    /// Enforces:
    /// - Valid open, namespaced `arch` on every component (`is_valid_arch`)
    /// - Mandatory `group_id` on every tensor matching an entry in `groups`
    /// - Canonical `ExecLayout::validate_canonical_v2` on every tensor (including `F32` scales) in an encoding a kernel
    ///   computes with
    /// - 256B intra-slab part alignment, 4 KiB group boundary alignment, zero cross-group chunk
    ///   sharing, contiguous group chunk ranges, exact `aligned_bytes`, and GGML 512-elem zeroed
    ///   row tail room
    /// - Prohibition of legacy `metadata["native_quantization"]`
    pub fn new_v2(
        chunks: Vec<ObjectRef>,
        pipeline: Option<Pipeline>,
        components_v2: Vec<ComponentV2>,
        metadata: Metadata,
    ) -> Result<Header> {
        let mut plain_components = Vec::with_capacity(components_v2.len());
        let mut component_arches = HashMap::with_capacity(components_v2.len());
        let mut component_groups = HashMap::with_capacity(components_v2.len());
        let mut tensor_groups = HashMap::new();

        for (ci, c2) in components_v2.into_iter().enumerate() {
            if c2.tensor_groups.len() != c2.component.tensors.len() {
                return invalid(format!(
                    "component {:?}: {} tensor group_ids for {} tensors",
                    c2.component.name,
                    c2.tensor_groups.len(),
                    c2.component.tensors.len()
                ));
            }
            for (ti, gid) in c2.tensor_groups.into_iter().enumerate() {
                tensor_groups.insert((ci, ti), gid);
            }
            component_arches.insert(ci, c2.arch);
            component_groups.insert(ci, c2.groups);
            plain_components.push(c2.component);
        }

        let mut header = Self::build(
            chunks,
            pipeline,
            plain_components,
            metadata,
            HeaderVersion::V2,
            SLAB_ALIGN,
        )?;
        header.tensor_groups = tensor_groups;
        header.component_arches = component_arches;
        header.component_groups = component_groups;
        header.validate_v2()?;
        Ok(header)
    }

    fn build(
        chunks: Vec<ObjectRef>,
        pipeline: Option<Pipeline>,
        components: Vec<Component>,
        metadata: Metadata,
        version: HeaderVersion,
        align: u64,
    ) -> Result<Header> {
        let mut header = Header {
            chunks,
            pipeline,
            components: Vec::new(),
            metadata,
            index: HashMap::new(),
            tensor_groups: HashMap::new(),
            version,
            component_arches: HashMap::new(),
            component_groups: HashMap::new(),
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
                    Body::Data(loc) => header.check(
                        &rooms,
                        loc,
                        &t.dtype,
                        &t.shape,
                        align,
                        || format!("{name}/{key}"),
                    )?,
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
                            header.check(&rooms, &p.at(), &p.dtype, &p.shape, align, what)?;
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

    /// Strict `cozytensors/2` structural & execution-layout validation (spec §12).
    fn validate_v2(&self) -> Result<()> {
        if self.metadata.contains_key("native_quantization") {
            return invalid(
                "cozytensors/2 forbids legacy metadata[\"native_quantization\"]; use metadata[\"provenance\"]",
            );
        }

        let mut rooms: Vec<u128> = self
            .chunks
            .iter()
            .rev()
            .scan(0u128, |sum, c| {
                *sum += c.length as u128;
                Some(*sum)
            })
            .collect();
        rooms.reverse();

        // chunk_idx -> (component_idx, group_id): distinct groups never share a chunk.
        let mut chunk_owner: HashMap<usize, (usize, u32)> = HashMap::new();

        for (ci, component) in self.components.iter().enumerate() {
            let name = &component.name;
            let Some(arch) = self.component_arches.get(&ci) else {
                return invalid(format!("component {name:?}: cozytensors/2 requires arch"));
            };
            if !is_valid_arch(arch) {
                return invalid(format!(
                    "component {name:?}: invalid cozytensors/2 arch {arch:?} (expected open namespaced <ns>/<major>, e.g. \"cozy.minimax_h3.dit/1\" or \"alice/my_dit/1\")"
                ));
            }
            let Some(groups) = self.component_groups.get(&ci) else {
                return invalid(format!(
                    "component {name:?}: cozytensors/2 requires groups metadata"
                ));
            };
            // By-reference runtime LoRA adapter views (`adapter::compose`) graft adapter tensors
            // into an adapted base component carrying `model_adapters.json` under dedicated
            // `GroupKind::StageOnly` groups with `gid >= GROUP_ADAPTER_STAGE_BASE`. Base groups
            // (`PinnedShared`, `StreamedBlock`, and base `StageOnly` `< GROUP_ADAPTER_STAGE_BASE`)
            // still satisfy the full packed-slab contract; grafted adapter overlay groups may
            // start at a 256B intra-slab offset (when a non-grafted `.alpha` or skipped tensor sat
            // at offset 0 of an immutable v2 LoRA chunk) and may reference legacy v1 LoRA chunks
            // whose unpadded tail length rounds up to `SLAB_ALIGN`.
            let is_composed_adapter_view = component.assets.contains_key("model_adapters.json");
            for (&gid, meta) in groups {
                if !meta.kind.matches_group_id(gid) {
                    return invalid(format!(
                        "component {name:?}: group {gid} has mismatched kind {:?}",
                        meta.kind
                    ));
                }
                if !meta.aligned_bytes.is_multiple_of(SLAB_ALIGN) {
                    return invalid(format!(
                        "component {name:?}: group {gid} aligned_bytes {} is not {SLAB_ALIGN}-byte aligned",
                        meta.aligned_bytes
                    ));
                }
            }

            struct GroupTrack {
                chunks: Vec<usize>,
                first_non_empty: bool,
                last_pos: Option<(usize, u64)>,
            }
            let mut tracks: BTreeMap<u32, GroupTrack> = BTreeMap::new();

            for (ti, tensor) in component.tensors.iter().enumerate() {
                let Some(&gid) = self.tensor_groups.get(&(ci, ti)) else {
                    return invalid(format!(
                        "{name}/{}: cozytensors/2 requires explicit group_id on every tensor",
                        tensor.key
                    ));
                };
                let Some(group_meta) = groups.get(&gid) else {
                    return invalid(format!(
                        "{name}/{}: group_id {gid} is not declared in component groups",
                        tensor.key
                    ));
                };
                let is_adapter_stage_only = is_composed_adapter_view
                    && group_meta.kind == GroupKind::StageOnly
                    && gid >= GROUP_ADAPTER_STAGE_BASE;

                let ggml_tail = crate::exec_layout::ExecLayout::reserved_tail_v2(tensor)?;

                let track = tracks.entry(gid).or_insert_with(|| GroupTrack {
                    chunks: Vec::new(),
                    first_non_empty: true,
                    last_pos: None,
                });

                for (role, loc) in tensor.locations() {
                    let tail = if role == "blocks" { ggml_tail } else { 0 };
                    if loc.length == 0 {
                        continue;
                    }
                    if !loc.offset.is_multiple_of(SLAB_ALIGN) {
                        return invalid(format!(
                            "{name}/{}: offset {} is not {SLAB_ALIGN}-byte aligned",
                            tensor.key, loc.offset
                        ));
                    }
                    if track.first_non_empty {
                        if !is_adapter_stage_only && !loc.offset.is_multiple_of(ALIGN) {
                            return invalid(format!(
                                "{name}/{}: first location of group {gid} at offset {} is not 4 KiB aligned",
                                tensor.key, loc.offset
                            ));
                        }
                        track.first_non_empty = false;
                    }
                    let start_chunk = loc.chunk as usize;
                    if let Some((last_chunk, last_off)) = track.last_pos {
                        if (start_chunk, loc.offset) < (last_chunk, last_off) {
                            return invalid(format!(
                                "{name}/{}: non-monotonic or overlapping offset ({start_chunk}, {}) inside group {gid} (previous ended at ({last_chunk}, {last_off}))",
                                tensor.key, loc.offset
                            ));
                        }
                    }
                    let total_reserved = loc.length.checked_add(tail).ok_or_else(|| {
                        Error::Invalid(format!(
                            "{name}/{}: length + ggml row tail overflows u64",
                            tensor.key
                        ))
                    })?;
                    let room = rooms[start_chunk];
                    if loc.offset as u128 + total_reserved as u128 > room {
                        return invalid(format!(
                            "{name}/{}: bytes {}+{}+{tail} (including ggml 512-elem row tail) run past chunks",
                            tensor.key, loc.offset, loc.length
                        ));
                    }

                    let mut c = start_chunk;
                    let mut off = loc.offset;
                    let mut left = total_reserved;
                    while left > 0 {
                        let clen = self.chunks[c].length;
                        if clen <= off {
                            return invalid(format!(
                                "{name}/{}: zero-length or exhausted chunk {c} inside spanning range",
                                tensor.key
                            ));
                        }
                        if let Some(&prev) = chunk_owner.get(&c) {
                            if prev != (ci, gid) {
                                return invalid(format!(
                                    "{name}/{}: chunk {c} is shared between groups ({}, {}) and ({ci}, {gid})",
                                    tensor.key, prev.0, prev.1
                                ));
                            }
                        } else {
                            chunk_owner.insert(c, (ci, gid));
                        }
                        if track.chunks.last().copied() != Some(c) {
                            if track.chunks.contains(&c) {
                                return invalid(format!(
                                    "{name}/{}: chunk {c} revisited out of order in group {gid}",
                                    tensor.key
                                ));
                            }
                            track.chunks.push(c);
                        }
                        let take = left.min(clen - off);
                        left -= take;
                        off += take;
                        if left > 0 {
                            c += 1;
                            off = 0;
                        }
                    }
                    let end_pos = if off == self.chunks[c].length {
                        (c + 1, 0)
                    } else {
                        (c, off)
                    };
                    track.last_pos = Some(end_pos);
                }
            }

            for (&gid, meta) in groups {
                let Some(track) = tracks.get(&gid) else {
                    return invalid(format!(
                        "component {name:?}: declared group {gid} has no tensors"
                    ));
                };
                for pair in track.chunks.windows(2) {
                    if pair[1] != pair[0] + 1 {
                        return invalid(format!(
                            "component {name:?}: group {gid} chunks {:?} are not contiguous",
                            track.chunks
                        ));
                    }
                }
                let owned_bytes: u64 = track
                    .chunks
                    .iter()
                    .try_fold(0u64, |acc, &c| acc.checked_add(self.chunks[c].length))
                    .ok_or_else(|| {
                        Error::Invalid(format!(
                            "component {name:?}: group {gid} chunk byte sum overflows"
                        ))
                    })?;
                let expected_aligned = if is_composed_adapter_view
                    && meta.kind == GroupKind::StageOnly
                    && gid >= GROUP_ADAPTER_STAGE_BASE
                {
                    owned_bytes.checked_next_multiple_of(SLAB_ALIGN).ok_or_else(|| {
                        Error::Invalid(format!(
                            "component {name:?}: group {gid} aligned_bytes overflows"
                        ))
                    })?
                } else {
                    owned_bytes
                };
                if meta.aligned_bytes != expected_aligned {
                    return invalid(format!(
                        "component {name:?}: group {gid} aligned_bytes {} != owned chunk bytes {expected_aligned}",
                        meta.aligned_bytes
                    ));
                }
            }
        }
        Ok(())
    }

    /// Format major version of this header (`V1` or `V2`).
    pub fn version(&self) -> HeaderVersion {
        self.version
    }

    /// True when this header uses the `cozytensors/2` execution-ready contract.
    pub fn is_v2(&self) -> bool {
        self.version == HeaderVersion::V2
    }

    /// Canonical format tag written to CBOR (`"cozytensors/1"` or `"cozytensors/2"`).
    pub fn format_tag(&self) -> &'static str {
        match self.version {
            HeaderVersion::V1 => HEADER_FORMAT,
            HeaderVersion::V2 => HEADER_FORMAT_V2,
        }
    }

    /// Open, namespaced `cozytensors/2` architecture tag for `component`, if present.
    pub fn component_arch(&self, component: &str) -> Option<&str> {
        let (ci, _) = self.index.get(component)?;
        self.component_arches.get(ci).map(String::as_str)
    }

    pub(super) fn component_arch_at(&self, component_idx: usize) -> Option<&str> {
        self.component_arches.get(&component_idx).map(String::as_str)
    }

    /// Pack-time logical group metadata table for `component` (`cozytensors/2`), if present.
    pub fn component_groups(&self, component: &str) -> Option<&BTreeMap<u32, GroupMeta>> {
        let (ci, _) = self.index.get(component)?;
        self.component_groups.get(ci)
    }

    /// Extract a full [`ComponentV2`] snapshot for `component` when this header is `cozytensors/2`.
    pub fn component_v2(&self, component: &str) -> Option<ComponentV2> {
        if !self.is_v2() {
            return None;
        }
        let (ci, _) = self.index.get(component)?;
        let comp = self.components[*ci].clone();
        let arch = self.component_arches.get(ci)?.clone();
        let groups = self.component_groups.get(ci)?.clone();
        let mut tensor_groups = Vec::with_capacity(comp.tensors.len());
        for ti in 0..comp.tensors.len() {
            tensor_groups.push(*self.tensor_groups.get(&(*ci, ti))?);
        }
        Some(ComponentV2 {
            component: comp,
            arch,
            groups,
            tensor_groups,
        })
    }

    pub(super) fn component_groups_at(
        &self,
        component_idx: usize,
    ) -> Option<&BTreeMap<u32, GroupMeta>> {
        self.component_groups.get(&component_idx)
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
        if self.is_v2() && group_id.is_none() {
            return invalid("cozytensors/2 tensors require a group_id");
        }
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

    /// Takes out what names a place on one computer: it tells who made the checkpoint, and nobody else can open it. A source that was a
    /// local file (`source`, `composed.components`) keeps its name alone, and a config's absolute paths go ([`forget_places`]). The
    /// rest of an author's metadata stands. Whether the header held any. A header passes here when it is written and when it is published.
    pub fn forget_paths(&mut self) -> bool {
        let mut held = false;
        let listed = match self.metadata.get("source") {
            Some(Value::List(sources)) => sources.clone(),
            one => one.cloned().into_iter().collect(),
        };
        let mut kept: Vec<Value> = (listed.iter())
            .filter_map(|source| match source.as_str() {
                Some(text) => without_place(text).map(Value::from),
                None => Some(source.clone()),
            })
            .collect();
        if kept != listed {
            held = true;
            match kept.len() {
                0 => self.metadata.remove("source"),
                1 => self.metadata.insert("source".into(), kept.remove(0)),
                _ => self.metadata.insert("source".into(), Value::List(kept)),
            };
        }
        if let Some(Value::Map(composed)) = self.metadata.get_mut("composed")
            && let Some(Value::Map(components)) = composed.get_mut("components")
        {
            for from in components.values_mut() {
                let Some(text) = from.as_str() else { continue };
                // The component's sources, a space between two; a path may hold spaces of its own.
                let mut sources: Vec<String> = Vec::new();
                for word in text.split(' ') {
                    match sources.last_mut() {
                        Some(last) if !absolute(word) && !word.contains("://") => last.extend([" ", word]),
                        _ => sources.push(word.to_owned()),
                    }
                }
                let named: Vec<&str> = sources.iter().filter_map(|source| without_place(source)).collect();
                let named = named.join(" ");
                if named != text {
                    held = true;
                    *from = Value::Str(named);
                }
            }
        }
        let configs = (self.pipeline.iter_mut().map(|p| &mut p.config))
            .chain(self.components.iter_mut().map(|c| &mut c.config));
        for config in configs {
            held |= forget_places(config);
        }
        held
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

    /// Resolve merged per-chunk slab spans for all tensors belonging to `(component, group_id)`,
    /// coalescing contiguous parts (and `<= ALIGN` intra-slab padding gaps) so paired slabs
    /// (`W_gate_up`, `W_down`, `scales` across `int4.convrot`, `w4a8.convrot`, `nvfp4`) stream in
    /// one 4 KiB-aligned `O_DIRECT` transfer per chunk.
    pub fn group_slab_spans(&self, component: &str, group_id: u32) -> Result<Vec<GroupSlabSpan>> {
        let tensors = self.group_tensors(component, group_id);
        if tensors.is_empty() {
            return Ok(Vec::new());
        }
        let mut raw_spans: Vec<(usize, u64, u64)> = Vec::new();
        for tensor in tensors {
            let spans = self.tensor_reserved_spans(tensor)?;
            for span in spans {
                if span.length > 0 {
                    raw_spans.push((span.chunk, span.start, span.start + span.length));
                }
            }
        }
        raw_spans.sort_unstable_by_key(|&(chunk, start, end)| (chunk, start, end));

        let mut merged: Vec<(usize, u64, u64)> = Vec::new();
        for (chunk, start, end) in raw_spans {
            if let Some(last) = merged.last_mut()
                && last.0 == chunk
                && start <= last.2.saturating_add(ALIGN)
            {
                last.2 = last.2.max(end);
            } else {
                merged.push((chunk, start, end));
            }
        }

        let mut out = Vec::with_capacity(merged.len());
        for (chunk, start, end) in merged {
            let payload_bytes = end.saturating_sub(start);
            let chunk_len = self.chunks.get(chunk).map_or(0, |c| c.length);
            let padded_len = if start.is_multiple_of(ALIGN) {
                let aligned = payload_bytes.next_multiple_of(ALIGN);
                if start.saturating_add(aligned) <= chunk_len {
                    aligned
                } else {
                    payload_bytes
                }
            } else {
                payload_bytes
            };
            let direct_aligned = start.is_multiple_of(ALIGN) && padded_len.is_multiple_of(ALIGN);
            out.push(GroupSlabSpan {
                chunk,
                start,
                length: padded_len,
                payload_bytes,
                direct_aligned,
            });
        }
        Ok(out)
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
            }
            if let Ok(spans) = self.tensor_reserved_spans(tensor) {
                for span in spans {
                    entry.1.insert(span.chunk);
                }
            } else {
                for (_, loc) in tensor.locations() {
                    for span in self.spans(&loc) {
                        entry.1.insert(span.chunk);
                    }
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

    /// All per-chunk spans reserved by `tensor` in this header, including any mandatory
    /// `cozytensors/2` GGML 512-element zeroed row tail (`zeroed_tail_bytes`) immediately
    /// following a `ggml.*` `"blocks"` part (which may spill into the next contiguous chunk).
    pub fn tensor_reserved_spans(&self, tensor: &Tensor) -> Result<Vec<Span>> {
        let ggml_tail = match self.is_v2() {
            true => crate::exec_layout::ExecLayout::reserved_tail_v2(tensor)?,
            false => 0,
        };
        let mut out = Vec::new();
        for (role, loc) in tensor.locations() {
            if loc.length == 0 {
                continue;
            }
            let tail = if role == "blocks" { ggml_tail } else { 0 };
            let mut left = loc.length.checked_add(tail).ok_or_else(|| {
                Error::Invalid(format!(
                    "{}: length + ggml row tail overflows u64",
                    tensor.key
                ))
            })?;
            let mut chunk = loc.chunk as usize;
            let mut start = loc.offset;
            while left > 0 {
                let clen = self
                    .chunks
                    .get(chunk)
                    .ok_or_else(|| {
                        Error::Invalid(format!(
                            "{}: reserved span chunk {chunk} out of range ({})",
                            tensor.key,
                            self.chunks.len()
                        ))
                    })?
                    .length;
                if start >= clen {
                    return invalid(format!(
                        "{}: reserved span offset {start} >= chunk {chunk} length {clen}",
                        tensor.key
                    ));
                }
                let take = left.min(clen - start);
                out.push(Span {
                    chunk,
                    start,
                    length: take,
                });
                chunk += 1;
                start = 0;
                left -= take;
            }
        }
        Ok(out)
    }

    /// Sizes known dtypes; an unknown dtype's `length` stands as written. `rooms[i]` is the
    /// bytes of `chunks[i..]`.
    fn check(
        &self,
        rooms: &[u128],
        at: &Location,
        dtype: &Dtype,
        shape: &[u64],
        align: u64,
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
        if !at.offset.is_multiple_of(align) {
            let label = if align == ALIGN { "4 KiB" } else { "256-byte" };
            return invalid(format!("{}: offset {} is not {label} aligned", what(), at.offset));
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

/// Validate an open, namespaced `cozytensors/2` component architecture tag (`<namespace>/<major>`).
///
/// Built-in Cozy architectures use the `cozy.` namespace (e.g. `"cozy.minimax_h3.dit/1"`,
/// `"cozy.flux_3_klein.dit/1"`, `"cozy.qwen4.lm/1"`, `"cozy.lora/1"`). Third-party `.wasm`
/// packages may use any custom namespace with at least two lowercase `[a-z0-9_-]` segments
/// separated by `.` or `/` (e.g. `"alice/my_dit/1"` or `"org.example.my_dit/1"`).
pub fn is_valid_arch(arch: &str) -> bool {
    if arch.is_empty() || arch.len() > 128 {
        return false;
    }
    let Some((namespace, ver)) = arch.rsplit_once('/') else {
        return false;
    };
    if ver.is_empty()
        || ver.starts_with('0')
        || !ver.bytes().all(|b| b.is_ascii_digit())
        || ver.parse::<u32>().is_err()
    {
        return false;
    }
    if namespace.is_empty()
        || namespace.starts_with(['.', '/'])
        || namespace.ends_with(['.', '/'])
    {
        return false;
    }
    let mut count = 0usize;
    for seg in namespace.split(['.', '/']) {
        if seg.is_empty() {
            return false;
        }
        let bytes = seg.as_bytes();
        if !matches!(bytes[0], b'a'..=b'z' | b'0'..=b'9') {
            return false;
        }
        if !bytes
            .iter()
            .all(|b| matches!(b, b'a'..=b'z' | b'0'..=b'9' | b'_' | b'-'))
        {
            return false;
        }
        count += 1;
    }
    count >= 2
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

/// Whether `text` is an absolute path on any system, not only this one: `/home/…`, `~/…`, `C:\…`, `\\server\…`, `file:/…`.
fn absolute(text: &str) -> bool {
    text.starts_with(['/', '\\', '~'])
        || text.get(..5).is_some_and(|scheme| scheme.eq_ignore_ascii_case("file:"))
        || matches!(text.as_bytes(), [drive, b':', b'/' | b'\\', ..] if drive.is_ascii_alphabetic())
}

/// A source without its place: an absolute path's file name, nothing for a folder's (its name can be a person's); any other as it is.
fn without_place(source: &str) -> Option<&str> {
    if !absolute(source) {
        return Some(source);
    }
    let name = source.rsplit(['/', '\\']).next()?;
    let lower = name.to_ascii_lowercase();
    [".safetensors", ".gguf", ".json"].iter().any(|end| lower.ends_with(end)).then_some(name)
}

/// Drops from `config`, and the configs in it (`text_config`), each absolute path under a key that names a place: `_name_or_path`, an
/// adapter's `base_model_name_or_path`, a tokenizer's `tokenizer_file`. Whether there was one. The key decides, not where the path is:
/// training machines keep people's folders under `/raid` or `/cpfs01` too, and a token or a pattern may start with `/` or `\`.
fn forget_places(config: &mut Config) -> bool {
    let before = config.len();
    config.retain(|key, value| !(["path", "file", "dir"].iter().any(|end| key.ends_with(end)) && value.as_str().is_some_and(absolute)));
    let held = config.len() < before;
    config.values_mut().filter_map(|value| value.as_object_mut()).fold(held, |held, nested| forget_places(nested) || held)
}

#[cfg(test)]
mod tests {
    use super::*;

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

        // Direct Value deserialization matches a JSON text round trip.
        let direct: serde_json::Value = comp.config_as().unwrap();
        let legacy: serde_json::Value =
            serde_json::from_slice(&serde_json::to_vec(&comp.config).unwrap()).unwrap();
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

    #[test]
    fn open_namespaced_arch_validator_accepts_cozy_and_third_party_tags() {
        for ok in [
            "cozy.qwen_image_2.dit/1",
            "cozy.flux_3_klein.dit/1",
            "cozy.minimax_h3.dit/1",
            "cozy.birefnet/1",
            "cozy.qwen3_vl.lm/1",
            "cozy.qwen4.lm/1",
            "cozy.lora/1",
            "alice/my_dit/1",
            "org.example.my-dit/2",
            "acme/vision.v2/10",
        ] {
            assert!(is_valid_arch(ok), "expected valid open arch {ok:?}");
        }
        for bad in [
            "",
            "dit/1",
            "cozy.dit",
            "cozy.dit/0",
            "cozy.dit/01",
            "cozy.dit/abc",
            "Cozy.dit/1",
            "cozy..dit/1",
            ".cozy.dit/1",
            "alice//my_dit/1",
            "../escape/1",
            "_bad.dit/1",
        ] {
            assert!(!is_valid_arch(bad), "expected invalid arch {bad:?}");
        }
    }

    #[test]
    fn header_v2_strictly_rejects_contract_violations() {
        let chunk_256 = ObjectRef { sha256: "a".repeat(64), length: 256 };
        let chunk_4k = ObjectRef { sha256: "b".repeat(64), length: 4096 };
        let plain_tensor = |key: &str, chunk: u64, offset: u64, elems: u64| Tensor {
            key: key.into(),
            dtype: Dtype::BF16,
            shape: vec![elems],
            body: Body::Data(Location { chunk, offset, length: elems * 2 }),
        };

        // 1. Missing/invalid arch rejected.
        let bad_arch = ComponentV2 {
            component: Component {
                name: "dit".into(),
                tensors: vec![plain_tensor("w", 0, 0, 64)],
                ..Default::default()
            },
            arch: "dit/1".into(),
            groups: BTreeMap::from([(0, GroupMeta { kind: GroupKind::PinnedShared, aligned_bytes: 256 })]),
            tensor_groups: vec![0],
        };
        assert!(Header::new_v2(vec![chunk_256.clone()], None, vec![bad_arch], Metadata::new()).is_err());

        // 2. Non-F32 floating-point scale (BF16) rejected in v2.
        let bad_scale = ComponentV2 {
            component: Component {
                name: "dit".into(),
                tensors: vec![Tensor {
                    key: "blocks.0.q.weight".into(),
                    dtype: Dtype::BF16,
                    shape: vec![64, 64],
                    body: Body::Encoded {
                        encoding: Encoding::fp8_rowwise(),
                        parts: vec![
                            Part {
                                role: "weight".into(),
                                dtype: Dtype::F8_E4M3,
                                shape: vec![64, 64],
                                chunk: 0,
                                offset: 0,
                                length: 4096,
                            },
                            Part {
                                role: "scale".into(),
                                dtype: Dtype::BF16,
                                shape: vec![64],
                                chunk: 0,
                                offset: 4096,
                                length: 128,
                            },
                        ],
                    },
                }],
                ..Default::default()
            },
            arch: "cozy.qwen_image_2.dit/1".into(),
            groups: BTreeMap::from([(1, GroupMeta { kind: GroupKind::StreamedBlock { index: 0 }, aligned_bytes: 4352 })]),
            tensor_groups: vec![1],
        };
        let chunk_4352 = ObjectRef { sha256: "c".repeat(64), length: 4352 };
        let err = Header::new_v2(vec![chunk_4352], None, vec![bad_scale], Metadata::new()).unwrap_err();
        assert!(err.to_string().contains("F32 scale"), "got: {err}");

        // 3. Unaligned first group offset (256 instead of 4 KiB multiple) rejected.
        let bad_group_align = ComponentV2 {
            component: Component {
                name: "dit".into(),
                tensors: vec![plain_tensor("w", 0, 256, 64)],
                ..Default::default()
            },
            arch: "cozy.birefnet/1".into(),
            groups: BTreeMap::from([(0, GroupMeta { kind: GroupKind::PinnedShared, aligned_bytes: 4096 })]),
            tensor_groups: vec![0],
        };
        let err = Header::new_v2(vec![chunk_4k.clone()], None, vec![bad_group_align], Metadata::new()).unwrap_err();
        assert!(err.to_string().contains("4 KiB"), "got: {err}");

        // 4. Unaligned intra-slab offset (128 instead of 256) rejected.
        let bad_slab_align = ComponentV2 {
            component: Component {
                name: "dit".into(),
                tensors: vec![plain_tensor("a", 0, 0, 64), plain_tensor("b", 0, 128, 64)],
                ..Default::default()
            },
            arch: "cozy.birefnet/1".into(),
            groups: BTreeMap::from([(0, GroupMeta { kind: GroupKind::PinnedShared, aligned_bytes: 256 })]),
            tensor_groups: vec![0, 0],
        };
        assert!(Header::new_v2(vec![chunk_256.clone()], None, vec![bad_slab_align], Metadata::new()).is_err());

        // 5. Cross-group chunk sharing rejected (even when both group starts are 4 KiB aligned).
        let chunk_8k = ObjectRef { sha256: "f".repeat(64), length: 8192 };
        let shared_chunk = ComponentV2 {
            component: Component {
                name: "dit".into(),
                tensors: vec![plain_tensor("a", 0, 0, 64), plain_tensor("b", 0, 4096, 64)],
                ..Default::default()
            },
            arch: "cozy.birefnet/1".into(),
            groups: BTreeMap::from([
                (0, GroupMeta { kind: GroupKind::PinnedShared, aligned_bytes: 8192 }),
                (1, GroupMeta { kind: GroupKind::StreamedBlock { index: 0 }, aligned_bytes: 8192 }),
            ]),
            tensor_groups: vec![0, 1],
        };
        let err = Header::new_v2(vec![chunk_8k], None, vec![shared_chunk], Metadata::new()).unwrap_err();
        assert!(err.to_string().contains("shared between groups"), "got: {err}");

        // 6. Legacy metadata["native_quantization"] rejected.
        let ok_comp = ComponentV2 {
            component: Component {
                name: "dit".into(),
                tensors: vec![plain_tensor("w", 0, 0, 64)],
                ..Default::default()
            },
            arch: "cozy.birefnet/1".into(),
            groups: BTreeMap::from([(0, GroupMeta { kind: GroupKind::PinnedShared, aligned_bytes: 256 })]),
            tensor_groups: vec![0],
        };
        let mut legacy_meta = Metadata::new();
        legacy_meta.insert("native_quantization".into(), Value::Bool(true));
        let err = Header::new_v2(vec![chunk_256.clone()], None, vec![ok_comp.clone()], legacy_meta).unwrap_err();
        assert!(err.to_string().contains("native_quantization"), "got: {err}");

        // 7. GGML tensor missing 512-element row tail room rejected; passes when tail reserved.
        // Q8_0 shape [2, 256]: row_bytes = 8 * 34 = 272, data_bytes = 544, zeroed_tail_bytes = 8 * 34 = 272 -> need >= 816 B (padded to 1024 B).
        let ggml_tensor = Tensor {
            key: "blk.0.attn_q.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![2, 256],
            body: Body::Encoded {
                encoding: Encoding::ggml(crate::exec_layout::GgmlQuant::Q8_0),
                parts: vec![Part {
                    role: "blocks".into(),
                    dtype: Dtype::U8,
                    shape: vec![2, 8, 34],
                    chunk: 0,
                    offset: 0,
                    length: 544,
                }],
            },
        };
        let ggml_no_tail = ComponentV2 {
            component: Component { name: "lm".into(), tensors: vec![ggml_tensor.clone()], ..Default::default() },
            arch: "cozy.qwen4.lm/1".into(),
            groups: BTreeMap::from([(1, GroupMeta { kind: GroupKind::StreamedBlock { index: 0 }, aligned_bytes: 768 })]),
            tensor_groups: vec![1],
        };
        let chunk_768 = ObjectRef { sha256: "d".repeat(64), length: 768 };
        let err = Header::new_v2(vec![chunk_768], None, vec![ggml_no_tail], Metadata::new()).unwrap_err();
        assert!(err.to_string().contains("row tail"), "got: {err}");

        let ggml_with_tail = ComponentV2 {
            component: Component { name: "lm".into(), tensors: vec![ggml_tensor], ..Default::default() },
            arch: "cozy.qwen4.lm/1".into(),
            groups: BTreeMap::from([(1, GroupMeta { kind: GroupKind::StreamedBlock { index: 0 }, aligned_bytes: 1024 })]),
            tensor_groups: vec![1],
        };
        let chunk_1024 = ObjectRef { sha256: "e".repeat(64), length: 1024 };
        assert!(Header::new_v2(vec![chunk_1024], None, vec![ggml_with_tail], Metadata::new()).is_ok());
    }

    #[test]
    fn header_v2_adapter_view_relaxation_fails_closed_outside_adapter_stage_range() {
        let chunk_4k = ObjectRef { sha256: "a".repeat(64), length: 4096 };
        // Unpadded v1-style chunk length (384 + 128 = 512 -> 384 is not 256B aligned).
        let chunk_unpadded = ObjectRef { sha256: "b".repeat(64), length: 384 };
        let graph_asset = BTreeMap::from([(
            "model_adapters.json".to_owned(),
            ObjectRef { sha256: "c".repeat(64), length: 2 },
        )]);
        let mk_tensor = |key: &str, offset: u64| Tensor {
            key: key.into(),
            dtype: Dtype::BF16,
            shape: vec![8],
            body: Body::Data(Location { chunk: 0, offset, length: 16 }),
        };

        // 1. Non-adapter component (no model_adapters.json) with gid >= GROUP_ADAPTER_STAGE_BASE:
        //    both non-4KiB first offset AND unpadded chunk length MUST be rejected.
        let non_adapter_256 = ComponentV2 {
            component: Component {
                name: "dit".into(),
                tensors: vec![mk_tensor("w", SLAB_ALIGN)],
                ..Default::default()
            },
            arch: "cozy.minimax_h3.dit/1".into(),
            groups: BTreeMap::from([(
                GROUP_ADAPTER_STAGE_BASE,
                GroupMeta { kind: GroupKind::StageOnly, aligned_bytes: 4096 },
            )]),
            tensor_groups: vec![GROUP_ADAPTER_STAGE_BASE],
        };
        assert!(Header::new_v2(vec![chunk_4k.clone()], None, vec![non_adapter_256], Metadata::new()).is_err());

        let non_adapter_unpadded = ComponentV2 {
            component: Component {
                name: "dit".into(),
                tensors: vec![mk_tensor("w", 0)],
                ..Default::default()
            },
            arch: "cozy.minimax_h3.dit/1".into(),
            groups: BTreeMap::from([(
                GROUP_ADAPTER_STAGE_BASE,
                GroupMeta { kind: GroupKind::StageOnly, aligned_bytes: 512 },
            )]),
            tensor_groups: vec![GROUP_ADAPTER_STAGE_BASE],
        };
        assert!(Header::new_v2(vec![chunk_unpadded.clone()], None, vec![non_adapter_unpadded], Metadata::new()).is_err());

        // 2. Composed adapter component (model_adapters.json present) MUST still fail closed on
        //    PinnedShared (0), StreamedBlock (1), and base StageOnly (< GROUP_ADAPTER_STAGE_BASE).
        for (gid, kind) in [
            (GROUP_PINNED_SHARED, GroupKind::PinnedShared),
            (1, GroupKind::StreamedBlock { index: 0 }),
            (GROUP_STAGE_ONLY_BASE, GroupKind::StageOnly),
            (GROUP_ADAPTER_STAGE_BASE - 1, GroupKind::StageOnly),
        ] {
            let bad_off = ComponentV2 {
                component: Component {
                    name: "dit".into(),
                    tensors: vec![mk_tensor("w", SLAB_ALIGN)],
                    assets: graph_asset.clone(),
                    ..Default::default()
                },
                arch: "cozy.minimax_h3.dit/1".into(),
                groups: BTreeMap::from([(gid, GroupMeta { kind, aligned_bytes: 4096 })]),
                tensor_groups: vec![gid],
            };
            assert!(
                Header::new_v2(vec![chunk_4k.clone()], None, vec![bad_off], Metadata::new()).is_err(),
                "gid {gid:#x} ({kind:?}) must reject 256B first offset"
            );

            let bad_unpadded = ComponentV2 {
                component: Component {
                    name: "dit".into(),
                    tensors: vec![mk_tensor("w", 0)],
                    assets: graph_asset.clone(),
                    ..Default::default()
                },
                arch: "cozy.minimax_h3.dit/1".into(),
                groups: BTreeMap::from([(gid, GroupMeta { kind, aligned_bytes: 512 })]),
                tensor_groups: vec![gid],
            };
            assert!(
                Header::new_v2(vec![chunk_unpadded.clone()], None, vec![bad_unpadded], Metadata::new()).is_err(),
                "gid {gid:#x} ({kind:?}) must reject unpadded chunk length"
            );
        }

        // 3. Composed adapter component with StageOnly gid >= GROUP_ADAPTER_STAGE_BASE accepts
        //    256B first offset and rounded aligned_bytes == owned_bytes.next_multiple_of(256).
        let ok_adapter_stage = ComponentV2 {
            component: Component {
                name: "dit".into(),
                tensors: vec![mk_tensor("img_in.lora_A.adapter_0.weight", SLAB_ALIGN)],
                assets: graph_asset,
                ..Default::default()
            },
            arch: "cozy.minimax_h3.dit/1".into(),
            groups: BTreeMap::from([(
                GROUP_ADAPTER_STAGE_BASE,
                GroupMeta { kind: GroupKind::StageOnly, aligned_bytes: 512 },
            )]),
            tensor_groups: vec![GROUP_ADAPTER_STAGE_BASE],
        };
        assert!(Header::new_v2(vec![chunk_unpadded], None, vec![ok_adapter_stage], Metadata::new()).is_ok());
    }

    #[test]
    fn group_slab_spans_coalesces_paired_w4a8_and_nvfp4_expert_slabs_to_4k_direct_reads() {
        let chunk = ObjectRef::new("1".repeat(64), 8192).unwrap();
        // Paired expert slab in group 1: gate_up (`w4a8.convrot`) + down (`nvfp4`) packed
        // contiguously at 256B intra-slab boundaries inside a 4 KiB-aligned chunk slice.
        let gate_up = Tensor {
            key: "layers.2.moe.head0.expert0.gate_up".into(),
            dtype: Dtype::BF16,
            shape: vec![16, 256],
            body: Body::Encoded {
                encoding: Encoding::w4a8_convrot(256),
                parts: vec![
                    Part {
                        role: "weight".into(),
                        dtype: Dtype::I8,
                        shape: vec![16, 128],
                        chunk: 0,
                        offset: 0,
                        length: 2048,
                    },
                    Part {
                        role: "group_scale".into(),
                        dtype: Dtype::F8_E4M3,
                        shape: vec![16, 16],
                        chunk: 0,
                        offset: 2048,
                        length: 256,
                    },
                    Part {
                        role: "scale".into(),
                        dtype: Dtype::F32,
                        shape: vec![16],
                        chunk: 0,
                        offset: 2304,
                        length: 64,
                    },
                ],
            },
        };
        let down = Tensor {
            key: "layers.2.moe.head0.expert0.down".into(),
            dtype: Dtype::BF16,
            shape: vec![16, 256],
            body: Body::Encoded {
                encoding: Encoding::nvfp4(
                    GlobalScale::Multiply,
                    NibbleOrder::LowFirst,
                    ScaleLayout::RowMajor,
                ),
                parts: vec![
                    Part {
                        role: "weight".into(),
                        dtype: Dtype::F4,
                        shape: vec![16, 256],
                        chunk: 0,
                        offset: 2560,
                        length: 2048,
                    },
                    Part {
                        role: "scale".into(),
                        dtype: Dtype::F8_E4M3,
                        shape: vec![16, 16],
                        chunk: 0,
                        offset: 4608,
                        length: 256,
                    },
                    Part {
                        role: "scale_2".into(),
                        dtype: Dtype::F32,
                        shape: vec![1],
                        chunk: 0,
                        offset: 4864,
                        length: 4,
                    },
                ],
            },
        };
        let comp = ComponentV2 {
            component: Component {
                name: "transformer".into(),
                tensors: vec![gate_up, down],
                ..Default::default()
            },
            arch: "cozy.magi2.preview/1".into(),
            groups: BTreeMap::from([(
                1,
                GroupMeta {
                    kind: GroupKind::StreamedBlock { index: 0 },
                    aligned_bytes: 8192,
                },
            )]),
            tensor_groups: vec![1, 1],
        };
        let header = Header::new_v2(vec![chunk], None, vec![comp], Metadata::new()).unwrap();
        let spans = header.group_slab_spans("transformer", 1).unwrap();
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].chunk, 0);
        assert_eq!(spans[0].start, 0);
        assert_eq!(spans[0].payload_bytes, 4868);
        assert_eq!(spans[0].length, 8192);
        assert!(spans[0].direct_aligned);
    }
}

//! A tool: a public function declared `@app.tool`, as `GET /v1/tools` lists it. What it makes comes from its result, and its box from its
//! struct's typed fields. Nothing here knows a model.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    choices,
    interface::{Callable, Constraints, Field, Interface, Snap, Struct, Type, When, Wire},
    names::shown,
    workflow::{Flow, Workflows},
};
pub use crate::interface::ToolRole;

fn is_zero_i32(n: &i32) -> bool {
    *n == 0
}

/// Semantic UI role of a [`ToolField`] emitted from `cozy.package/1` metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum FieldRole {
    /// Primary prompt text field.
    Prompt,
    /// Negative prompt text field.
    NegativePrompt,
    /// Multi-turn chat conversation history (`messages`).
    ChatHistory,
    /// Output resolution / megapixels selector.
    Resolution,
    /// Clip duration / length selector.
    Duration,
    /// Output aspect ratio / canvas shape.
    Shape,
    /// Random seed.
    Seed,
}

/// The kinds of file a box can be.
pub const MEDIA: [&str; 3] = ["image", "video", "audio"];
/// The platform's words on any box, whatever made it: no tool's field goes by one.
pub const PLATFORM: [&str; 16] = ["tool", "approved", "description", "models", "lora", "text", "node_kind", "asset_type", "video_timeline", "scene", "selected_version", "selected_version_id", "starred", "enhanced", "rewriter", "drafts"];

/// The Edit: what Calcifer makes itself, free, with no machine.
pub const EDIT: &str = "cozy/edit";
/// Auto: Qwen4-35B expert router that chooses the best concrete tool, checkpoint, LoRAs,
/// parameters, and compiled model-native prompt at render time.
pub const AUTO: &str = "cozy/auto";

/// Whether `tool` names the built-in opt-in Auto router (`cozy/auto`).
pub fn is_auto(tool: &str) -> bool {
    super::node::plain(tool.trim()).trim_start_matches("_/") == AUTO
}

/// `GET /v1/tools`: the same for every machine, and told changed on `/v1/events` (`tools.changed`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Tools {
    pub tools: Vec<Tool>,
}

/// `GET /v1/tools/catalog`: unified expert catalog combining installed tools (joined with
/// TensorHub expert metadata for their default checkpoints), compatible fine-tune checkpoints,
/// and compatible LoRAs.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ToolCatalog {
    pub tools: Vec<CatalogTool>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub checkpoints: Vec<CatalogCheckpoint>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub loras: Vec<CatalogLora>,
}

/// One installed tool entry in [`ToolCatalog`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CatalogTool {
    pub id: String,
    pub package: String,
    pub function: String,
    pub label: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub package_title: String,
    pub makes: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub description: String,
    pub supports_negative_prompt: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lineage: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub slots: Vec<CatalogToolSlot>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fields: Vec<CatalogToolField>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expert: Option<super::hub::ModelExpert>,
    /// Declarative functional role (`generate`, `edit`, `upscale`, `remove_background`, `face`, `orbit`, `post_process`, `utility`, `llm`).
    #[serde(default, skip_serializing_if = "ToolRole::is_default")]
    pub role: ToolRole,
    /// Explicit instruction-edit capability (`<edit:...>`), when declared by the package manifest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supports_edit: Option<bool>,
    /// Deterministic fallback priority for `cozy/auto` routing (higher wins ties).
    #[serde(default, skip_serializing_if = "is_zero_i32")]
    pub router_priority: i32,
}

/// One model slot summary on a [`CatalogTool`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CatalogToolSlot {
    pub slot: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family: Option<String>,
}

/// Compact field summary on a [`CatalogTool`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CatalogToolField {
    pub field: String,
    #[serde(rename = "type")]
    pub ty: FieldType,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub required: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accept: Option<String>,
}

/// One TensorHub fine-tune checkpoint (`role == "model"`) in [`ToolCatalog`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CatalogCheckpoint {
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lineage: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expert: Option<super::hub::ModelExpert>,
}

/// One TensorHub LoRA (`role == "lora"`) in [`ToolCatalog`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CatalogLora {
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub triggers: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strength: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expert: Option<super::hub::ModelExpert>,
}

/// Your changes to the tools, the same in every project: these packages beside what the Hub lists, and `without`, tools taken off, by a tool's `id`. Installing has nothing to do with it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct ToolList {
    pub packages: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub without: Vec<String>,
}

/// `POST /v1/tools/list`: a package on the list, all its functions with it, or these tools off it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct ToolListChange {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub add: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub remove: Vec<String>,
}

/// One row of `GET /v1/tools/browse`: a package of the Hub that makes media.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct BrowsedPackage {
    pub package: String,
    /// Its newest release on the Hub.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub release: String,
    /// What it does, in a line.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub summary: String,
    /// The `id`s of its tools.
    pub tools: Vec<String>,
    /// Whether this package is already installed locally (built-in or `.wasm`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub installed: bool,
    /// Whether this package ships built-in with Cozy.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub builtin: bool,
    /// Whether this Hub release carries a `.wasm` package artifact (false for legacy Python packages).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub wasm: bool,
    /// The Cozy that every release of it needs, if this one isn't: `Cozy 0.31.0 or newer`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub needs_cozy: String,
    /// Whether installing it updates Cozy first.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub updates_cozy: bool,
}

/// `GET /v1/tools/browse`: a page of the Hub's packages that make media.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Browsed {
    pub packages: Vec<BrowsedPackage>,
    /// How many more a bigger `limit` reads.
    pub older: i64,
}

/// Where an installed package comes from (`GET /v1/packages/installed`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum PackageSource {
    /// Embedded built-in Strassen or native LLM package shipped with Cozy.
    Builtin,
    /// Locally installed `.wasm` package stored under `~/.cozy/packages/<sha256>/`.
    Wasm,
}

/// One installed package returned by `GET /v1/packages/installed` and `POST /v1/packages/install`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct InstalledPackage {
    /// Canonical `org/name` identifier (`_/flux-2`, `acme/my-filter`).
    pub package: String,
    /// Display name without `_/` (`flux-2`, `acme/my-filter`).
    pub name: String,
    /// Human-readable package title (`FLUX.2`, `MiniMax H3`).
    pub title: String,
    /// One-line description.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub summary: String,
    /// Whether this package is built-in or a locally installed `.wasm` module.
    pub source: PackageSource,
    /// Native runtime executing this package (`strassen`, `llm`, or `wasm`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime: Option<String>,
    /// Installed release version (`0.13.2`).
    pub version: String,
    /// Lowercase 64-hex SHA-256 of `module.wasm` (for `source: "wasm"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// Size of `module.wasm` in bytes (for `source: "wasm"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_bytes: Option<u64>,
    /// Declared WIT contract version (`cozy:package@0.3.0`), when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wit_version: Option<String>,
    /// Unix epoch milliseconds when installed (for `source: "wasm"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub installed_at_ms: Option<u64>,
    /// Canvas tool IDs exposed by this package (`flux-2/image`, `acme/my-filter/apply`).
    pub tools: Vec<String>,
    /// Whether `DELETE /v1/packages/installed/{org}/{name}` may remove it (`false` for built-ins).
    pub removable: bool,
    /// Why an install took this release and not the newest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// `GET /v1/packages/installed`: every built-in Strassen/LLM package and locally installed `.wasm` package.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct InstalledPackages {
    pub packages: Vec<InstalledPackage>,
}

/// `POST /v1/packages/install`'s answer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(untagged)]
#[allow(clippy::large_enum_variant)]
pub enum InstallAnswer {
    /// Every release of it needs a newer Cozy (cl-978), so this run (`cozy/update`) updates Cozy to `cozy`, which restarts, and installs it then.
    Updating { cozy: String, run: super::Run },
    Installed(InstalledPackage),
}

/// `POST /v1/packages/install`: install a `.wasm` package from a local path, inline base64 module, or TensorHub release.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct InstallPackageRequest {
    /// Package name (`org/name` or bare `name`).
    pub package: String,
    /// Release version (`0.1.0`); optional for Hub installs (defaults to newest release) or local dev (defaults to `0.1.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    /// Optional one-line summary (used for local dev installs).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    /// Path to a local `.wasm` file on this computer (read via `open_nofollow`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    /// Optional path to a local `cozy.package/1` JSON file (defaults to sibling `interface.json` / `package_interface.json`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interface_path: Option<String>,
    /// Optional base64-encoded `.wasm` bytes (max 32 MiB decoded).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wasm_base64: Option<String>,
    /// Inline `cozy.package/1` JSON document.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub package_interface: Option<Value>,
    /// Optional expected lowercase 64-hex SHA-256 of the `.wasm` bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// Optional WIT contract version (defaults to `cozy:package@0.3.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wit_version: Option<String>,
    /// Optional signature document to store beside the package as `signature.json`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signature: Option<Value>,
    /// TensorHub origin when installing from a Hub; defaults to the configured Hub.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hub: Option<String>,
}

/// `DELETE /v1/packages/installed/{org}/{name}`: confirmation of an uninstalled `.wasm` package.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct UninstalledPackage {
    pub package: String,
    pub sha256: String,
    /// True when no other installed package referenced `sha256` and its blob directory was garbage-collected.
    pub removed_blob: bool,
}

/// One tool, as `GET /v1/tools` lists it: what it makes and what its box asks for.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Tool {
    /// What a box names as its `tool`: a model, `minimax-h3`, or one function of it, `minimax-h3/edit`.
    pub id: String,
    pub package: String,
    /// Empty: a model. Its boxes' words say which of its functions runs (`workflows`), and `fields` are what any of those takes.
    pub function: String,
    /// The release this box was read from: the one its machine holds, else the Hub's newest.
    pub release: String,
    /// What a new box of it is called: `shot_1`, counting up as it's taken.
    #[serde(default)]
    pub name: String,
    /// What it does within its package: `Image`, `Edit`, `Upscale`.
    pub label: String,
    /// Its package in words, as its description writes its name (`MiniMax H3`, `Qwen Image 2.1`), else as `title` spells it (`SDXL`).
    #[serde(default)]
    pub package_title: String,
    /// What a box of it is: `image`, `video`, `audio` or `text`, by its result's first such field.
    pub makes: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub description: String,
    /// Local code, named by a box of the project asked about.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub local: bool,
    /// The package a machine installs, where `package` is local code's path: its own name (`local/<name>`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub installs: Option<String>,
    /// From a dev home's packages checkout (xs-195): its branch and commit, `rc/0.26.0 @ 1a2b3c4d`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// What its package says it needs of cozy that this one isn't: `Cozy 0.31.0 or newer`. It runs all the same.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lacks_cozy: Option<String>,
    /// What its box asks for, in its struct's order.
    pub fields: Vec<ToolField>,
    /// It takes a pickup, which Pick up from here fills: the frames one may land on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pickup: Option<Snap>,
    /// A video longer than its model makes in one go is one render of it, on the Canvas's timeline too.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub any_length: bool,
    /// What a checkpoint dropped on its box goes on: the one model its function runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<ToolModel>,
    /// Every declared model slot, including the full paths of slots in child calls.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub models: Vec<ToolModel>,
    /// Optional native prompt rewriter / expander exposed by this tool.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native_rewriter: Option<ToolRewriter>,
    /// Declarative functional role (`generate`, `edit`, `upscale`, `remove_background`, `face`, `orbit`, `post_process`, `utility`, `llm`).
    #[serde(default, skip_serializing_if = "ToolRole::is_default")]
    pub role: ToolRole,
    /// Canvas palette category (`image`, `upscale_image`, `video`, `upscale_video`, `audio`, `timeline`, `chat`, `text_tool`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub category: String,
    /// Omit this tool from the Canvas palette and node switcher (e.g. workflow-only utilities or `cozy/auto`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub hidden_in_palette: bool,
    /// Disable automatic prompt enhancement for this tool.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub no_enhance: bool,
    /// Ephemeral / lightweight tool execution hint.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub ephemeral: bool,
    /// Explicit instruction-edit capability (`<edit:...>`), derived from `cozy.package/1`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supports_edit: Option<bool>,
    /// Deterministic fallback priority for `cozy/auto` routing (higher wins ties).
    #[serde(default, skip_serializing_if = "is_zero_i32")]
    pub router_priority: i32,
    /// Optional per-media-kind field lists for multi-kind tools (`cozy/auto`: `"image"`, `"video"`, `"audio"`),
    /// allowing `GET /v1/tools` to emit a single unique `cozy/auto` descriptor without colliding IDs.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub kind_fields: BTreeMap<String, Vec<ToolField>>,
    /// The words before a mention that ask for a function: a model's own, or this function's.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub workflows: Vec<Flow>,
}

impl Tool {
    /// What a person reads it as, as the page names it (`toolName`): `Qwen Image 1 · Image`, and its label alone where that names its
    /// package already, `MiniMax H3 Edit`.
    pub fn named(&self) -> String {
        if self.package_title.is_empty() || self.label.to_lowercase().contains(&self.package_title.to_lowercase()) {
            return self.label.clone();
        }
        format!("{} · {}", self.package_title, self.label)
    }
}

/// The model a tool runs.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct ToolModel {
    /// Its key in a node's `models`.
    pub slot: String,
    /// What its package loads unless told otherwise: `[org/]model@release`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<String>,
    /// That checkpoint's family, as its header says.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family: Option<String>,
    /// The kind of checkpoint this slot names by default, verified from its catalog or header.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<crate::model_ref::ModelKind>,
    /// The model class declared by the package; absent when an older interface did not name it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub class: Option<String>,
    /// This slot reads raw weights rather than constructing a model.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub weights: bool,
    /// Human-readable label for Canvas `ModelPicker` (computed from manifest metadata).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// Primary slot promoted out of "More components" in Canvas `ModelPicker` and preferred by Auto routing.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub primary: bool,
    /// Hide this slot from the Canvas `ModelPicker` UI.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub hidden: bool,
    /// Checkpoint or LoRA identities (`org/name`) incompatible with this slot in Canvas `ModelPicker`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub incompatible_models: Vec<String>,
    /// Declarative visibility predicate for Canvas `ModelPicker` (`"has_image_refs"`, `"!has_image_refs"`, etc.).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visible_when: Option<String>,
}

/// A tool's native prompt rewriter / expander that can replace Cozy's default Qwen-4 rewriter.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct ToolRewriter {
    /// Stable selector value sent as `rewriter` (e.g. `"native"`).
    pub id: String,
    /// Human-readable label shown in Overrides (e.g. `"MiniMax-H3-Image PE"`).
    pub label: String,
    /// Concise description of what backs this native rewriter.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Model slot(s) in `Tool.models` backing this native rewriter.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub slots: Vec<String>,
}

/// The control a box draws for a field.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum FieldType {
    #[default]
    Words,
    /// Text with mention chips.
    Prompt,
    Toggle,
    Number,
    Choice,
    /// The box's own shape.
    Shape,
    /// A drop target for a file.
    Slot,
    /// A block of fields, or a list of rows of them.
    Group,
    Seed,
    /// An Edit's clips.
    Timeline,
    /// Any mapping, kept as written: a hidden field's alone, as no box draws one.
    Mapping,
}

/// One thing a box asks for: a field of its tool's struct.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct ToolField {
    /// Its key in the box's fields.
    pub field: String,
    #[serde(rename = "type")]
    pub ty: FieldType,
    pub label: String,
    /// What it's for, in its author's words.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub required: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<Value>,
    /// `| None`: unset is Auto, the tool's choice.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub auto: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placeholder: Option<String>,
    /// `Advanced()`: drawn in a collapsed Advanced section under More.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub advanced: bool,
    /// Words that a person writes: two changes of them merge by character, where any other value is one of the two.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub prose: bool,
    /// `Hidden()`: kept in API/CLI schema and validation, hidden from the Focus UI.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub hidden: bool,
    /// Opts into LLM invocation-parameter inference when left unset (`#[cozy(inferable)]`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub inferable: bool,
    /// A choice whose `options` are presets: any value its tool can use is kept, one not listed said; only one it can't is refused.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub presets: bool,
    /// `When()`: it applies only while a field beside it has a value; else the box dulls it and keeps its value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub when: Option<When>,
    /// A prompt that takes only these kinds of file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub takes: Option<Vec<String>>,
    /// A number's and a shape's ends.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
    /// The most of a length that's made in several goes once it's over `max`, which is what one makes (`Tool::any_length`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub longest: Option<f64>,
    /// The seconds that each of those goes after the first adds at most.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adds: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<f64>,
    /// What a number counts: `s`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub integer: bool,
    /// A number in a list of rows whose sum the box shows.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub total: bool,
    /// A choice's values.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub options: Option<Vec<Value>>,
    /// A choice's own words for its values, by value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub words: Option<BTreeMap<String, String>>,
    /// What each of `options` does, by value: drawn as a menu.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub descriptions: Option<BTreeMap<String, String>>,
    /// A shape that allows only these.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ratios: Option<Vec<Value>>,
    /// A slot: `image`, `video` or `audio`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accept: Option<String>,
    /// A slot that takes the file's description with it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub described: bool,
    /// A slot of several, in order.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub multiple: bool,
    /// A group's fields.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub members: Vec<ToolField>,
    /// A group of rows rather than one block.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub list: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_items: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_items: Option<u64>,
    /// Semantic UI role (`prompt`, `negative_prompt`, `chat_history`, `resolution`, `duration`, `shape`, `seed`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<FieldRole>,
    /// Promote this control into the Focus model bar (e.g. `megapixels`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub promoted: bool,
    /// Declarative visibility predicate evaluated by Canvas UI (`"has_image_refs"`, `"!has_image_refs"`, etc.).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visible_when: Option<String>,
}

/// An Edit's frame rate when its box sets none: what its points count in.
pub const EDIT_FPS: u64 = 24;
/// What an Edit's film may be: its rate, its shape (clean whole-number standard ratios) and its short edge. Unset, its short edge is its
/// first clip's.
const EDIT_RATES: [u64; 6] = [EDIT_FPS, 25, 30, 48, 50, 60];
/// NTSC's rates, each kept exactly (24000/1001, 30000/1001, 60000/1001), and said as people say them.
const NTSC_RATES: [(f64, &str); 3] = [(24000.0 / 1001.0, "23.976"), (30000.0 / 1001.0, "29.97"), (60000.0 / 1001.0, "59.94")];
/// Clean whole-number standard ratios (video, TV, photo, social, ultrawide); the more common first, as a tie goes.
/// What a shape is said as: the page holds them as `calcifer.ts` `STANDARD_RATIOS`, written from this.
pub const STANDARD_RATIOS: [&str; 13] = ["16:9", "9:16", "1:1", "4:3", "3:4", "4:5", "5:4", "3:2", "2:3", "21:9", "9:21", "2:1", "1:2"];
const EDIT_SIZES: [&str; 4] = ["720p", "1080p", "1440p", "2160p"];
/// The Edit's field for the length its person asked for.
pub const EDIT_LENGTH: &str = "asked_length_s";
const FIRST_CLIP: &str = "Same as the first clip";

/// A choice of the Edit's: presets, as its cut reads any value it can (`Canvas::of`).
fn edit_choice(field: &str, label: &str, options: Vec<Value>, default: Option<Value>) -> ToolField {
    let unset = default.is_none();
    ToolField { field: field.to_owned(), ty: FieldType::Choice, label: label.to_owned(), default, auto: unset, presets: true, placeholder: unset.then(|| FIRST_CLIP.to_owned()), options: Some(options), ..ToolField::default() }
}

/// The Edit's frame, which its clips lie in. Unset, one by hand or from before it had any: the ratio nearest its first clip's.
fn edit_shape() -> ToolField {
    ToolField {
        field: "aspect_ratio".to_owned(),
        ty: FieldType::Shape,
        label: "Aspect ratio".to_owned(),
        description: Some("The frame its clips lie in. Unset: the one nearest its first clip's own.".to_owned()),
        ratios: Some(STANDARD_RATIOS.map(Value::from).to_vec()),
        presets: true,
        role: Some(FieldRole::Shape),
        ..ToolField::default()
    }
}

/// How the clips of another shape lie in that frame (`project::Framing`). The page has it on the film, by the shape.
fn edit_framing() -> ToolField {
    ToolField {
        field: "framing".to_owned(),
        ty: FieldType::Choice,
        label: "Clips".to_owned(),
        description: Some("Clips of another shape: fill crops them at the middle, fit shows them whole with black beside them. A clip can have its own.".to_owned()),
        default: Some(Value::from("fill")),
        options: Some(vec![Value::from("fill"), Value::from("fit")]),
        words: Some(BTreeMap::from([("fill", "Fill"), ("fit", "Fit")].map(|(value, said)| (value.to_owned(), said.to_owned())))),
        hidden: true,
        ..ToolField::default()
    }
}

/// How long the film is meant to be: what its person asked for. Its cut doesn't read it; whoever plans it is told how far off it is.
fn edit_length() -> ToolField {
    ToolField {
        field: EDIT_LENGTH.to_owned(),
        ty: FieldType::Number,
        label: "Length asked for".to_owned(),
        description: Some("How long the film is meant to be, in seconds. Its clips decide how long it is.".to_owned()),
        min: Some(0.0),
        unit: Some("s".to_owned()),
        hidden: true,
        ..ToolField::default()
    }
}

/// The Edit's frame rates, slowest first, NTSC's among them.
fn edit_rates() -> ToolField {
    let mut rates: Vec<(f64, Value)> = EDIT_RATES.iter().map(|rate| (*rate as f64, Value::from(*rate))).collect();
    rates.extend(NTSC_RATES.iter().map(|(rate, _)| (*rate, Value::from(*rate))));
    rates.sort_by(|a, b| a.0.total_cmp(&b.0));
    let words = NTSC_RATES.iter().map(|(rate, said)| (Value::from(*rate).to_string(), (*said).to_owned())).collect();
    ToolField { words: Some(words), ..edit_choice("fps", "Frame rate", rates.into_iter().map(|(_, value)| value).collect(), Some(Value::from(EDIT_FPS))) }
}

/// Timeline, the built-in video composition tool: clips on a track, rendered here, and the film they make.
pub fn edit() -> Tool {
    Tool {
        id: EDIT.to_owned(),
        package: "cozy".to_owned(),
        function: "edit".to_owned(),
        release: String::new(),
        name: "Timeline".to_owned(),
        label: "Timeline".to_owned(),
        package_title: "Cozy".to_owned(),
        makes: "video".to_owned(),
        description: "Put videos and stills together into one video, free, with no machine".to_owned(),
        local: false,
        installs: None,
        source: None,
        lacks_cozy: None,
        pickup: None,
        any_length: false,
        model: None,
        models: vec![],
        native_rewriter: None,
        role: ToolRole::Generate,
        category: "timeline".to_owned(),
        hidden_in_palette: false,
        no_enhance: true,
        ephemeral: false,
        supports_edit: None,
        router_priority: 0,
        kind_fields: BTreeMap::new(),
        workflows: vec![],
        fields: vec![
            ToolField { field: "timeline".to_owned(), ty: FieldType::Timeline, label: "Timeline".to_owned(), ..ToolField::default() },
            edit_rates(),
            edit_shape(),
            edit_framing(),
            edit_choice("resolution", "Resolution", EDIT_SIZES.map(Value::from).to_vec(), None),
            edit_length(),
        ],
    }
}

/// Synthetic descriptor for the opt-in `cozy/auto` expert router (`"image"`, `"video"`, or `"audio"`).
pub fn auto_tool(kind: &str) -> Tool {
    let makes = match kind.trim().to_ascii_lowercase().as_str() {
        "video" => "video",
        "audio" => "audio",
        _ => "image",
    };
    let name = first_of(match makes {
        "video" => "shot",
        "audio" => "audio",
        _ => "image",
    });
    let mut fields = vec![ToolField {
        field: "prompt".to_owned(),
        ty: FieldType::Prompt,
        label: "Prompt".to_owned(),
        required: true,
        placeholder: Some("Describe what you want to create...".to_owned()),
        role: Some(FieldRole::Prompt),
        ..ToolField::default()
    }];
    match makes {
        "image" => {
            fields.push(ToolField {
                field: "aspect_ratio".to_owned(),
                ty: FieldType::Shape,
                label: "Aspect ratio".to_owned(),
                auto: true,
                role: Some(FieldRole::Shape),
                ..ToolField::default()
            });
            fields.push(ToolField {
                field: "megapixels".to_owned(),
                ty: FieldType::Number,
                label: "Megapixels".to_owned(),
                auto: true,
                min: Some(1.0),
                max: Some(4.0),
                step: Some(0.25),
                unit: Some("MP".to_owned()),
                role: Some(FieldRole::Resolution),
                promoted: true,
                ..ToolField::default()
            });
        }
        "video" => {
            fields.push(ToolField {
                field: "aspect_ratio".to_owned(),
                ty: FieldType::Shape,
                label: "Aspect ratio".to_owned(),
                auto: true,
                role: Some(FieldRole::Shape),
                ..ToolField::default()
            });
            fields.push(ToolField {
                field: "duration".to_owned(),
                ty: FieldType::Number,
                label: "Duration".to_owned(),
                auto: true,
                hidden: true,
                inferable: true,
                min: Some(1.0),
                max: Some(20.0),
                step: Some(1.0),
                unit: Some("s".to_owned()),
                role: Some(FieldRole::Duration),
                ..ToolField::default()
            });
        }
        "audio" => {
            fields.push(ToolField {
                field: "duration".to_owned(),
                ty: FieldType::Number,
                label: "Duration".to_owned(),
                auto: true,
                hidden: true,
                inferable: true,
                min: Some(1.0),
                max: Some(120.0),
                step: Some(1.0),
                unit: Some("s".to_owned()),
                role: Some(FieldRole::Duration),
                ..ToolField::default()
            });
        }
        _ => {}
    }
    fields.push(ToolField {
        field: "seed".to_owned(),
        ty: FieldType::Seed,
        label: "Seed".to_owned(),
        auto: true,
        advanced: true,
        role: Some(FieldRole::Seed),
        ..ToolField::default()
    });
    Tool {
        id: AUTO.to_owned(),
        package: "cozy".to_owned(),
        function: "auto".to_owned(),
        release: String::new(),
        name,
        label: "Auto".to_owned(),
        package_title: "Cozy".to_owned(),
        makes: makes.to_owned(),
        description: "Automatically choose the best model, checkpoint, LoRAs, and prompt for your intent at render time.".to_owned(),
        local: false,
        installs: None,
        source: None,
        lacks_cozy: None,
        pickup: None,
        any_length: false,
        model: None,
        models: vec![],
        native_rewriter: None,
        role: ToolRole::Generate,
        category: String::new(),
        hidden_in_palette: true,
        no_enhance: true,
        ephemeral: false,
        supports_edit: Some(true),
        router_priority: 0,
        kind_fields: BTreeMap::new(),
        workflows: vec![],
        fields,
    }
}

/// Single unified descriptor for `GET /v1/tools` representing the multi-kind opt-in `cozy/auto`
/// router without emitting duplicate `"cozy/auto"` tool IDs:
/// - `fields` exposes the union (`prompt`, `aspect_ratio`, `megapixels`, `duration`, `seed`) so
///   JSON Schema (`cozy explain --schema`) and agent tools (`explain_tool`) validate every kind cleanly.
/// - `kind_fields` maps `"image"`, `"video"`, and `"audio"` to their exact kind-scoped UI fields.
pub fn auto_tool_unified() -> Tool {
    let image = auto_tool("image");
    let video = auto_tool("video");
    let audio = auto_tool("audio");
    let fields = vec![
        ToolField {
            field: "prompt".to_owned(),
            ty: FieldType::Prompt,
            label: "Prompt".to_owned(),
            required: true,
            placeholder: Some("Describe what you want to create...".to_owned()),
            role: Some(FieldRole::Prompt),
            ..ToolField::default()
        },
        ToolField {
            field: "aspect_ratio".to_owned(),
            ty: FieldType::Shape,
            label: "Aspect ratio".to_owned(),
            auto: true,
            role: Some(FieldRole::Shape),
            ..ToolField::default()
        },
        ToolField {
            field: "megapixels".to_owned(),
            ty: FieldType::Number,
            label: "Megapixels".to_owned(),
            auto: true,
            min: Some(1.0),
            max: Some(4.0),
            step: Some(0.25),
            unit: Some("MP".to_owned()),
            role: Some(FieldRole::Resolution),
            promoted: true,
            ..ToolField::default()
        },
        ToolField {
            field: "duration".to_owned(),
            ty: FieldType::Number,
            label: "Duration".to_owned(),
            auto: true,
            hidden: true,
            inferable: true,
            min: Some(1.0),
            max: Some(120.0),
            step: Some(1.0),
            unit: Some("s".to_owned()),
            role: Some(FieldRole::Duration),
            ..ToolField::default()
        },
        ToolField {
            field: "seed".to_owned(),
            ty: FieldType::Seed,
            label: "Seed".to_owned(),
            auto: true,
            advanced: true,
            role: Some(FieldRole::Seed),
            ..ToolField::default()
        },
    ];
    let kind_fields = BTreeMap::from([
        ("image".to_owned(), image.fields),
        ("video".to_owned(), video.fields),
        ("audio".to_owned(), audio.fields),
    ]);
    Tool {
        fields,
        kind_fields,
        ..image
    }
}

/// What `callable` makes: the first field of its output that is a picture, a video or a sound, by its type, or a plain file by its name, as a
/// version takes it. None: it makes no media.
pub fn output_kind(callable: &Callable) -> Option<&str> {
    let of = |field: &'_ Field| {
        let (kind, _) = field.ty.media()?;
        MEDIA.iter().copied().find(|media| *media == kind || (kind == "file" && *media == field.name))
    };
    callable.result.fields.iter().find_map(of)
}

/// What of `callable`'s result stays on its machine: its `Latents` fields, by name.
pub fn stays(callable: &Callable) -> Vec<String> {
    callable.result.fields.iter().filter(|field| matches!(field.ty.plain(), Type::Asset(kind) if kind == "latents")).map(|field| field.name.clone()).collect()
}

/// The field of `callable`'s result its words are in, for a box of text: its first plain text but `warnings`.
pub fn text_field(callable: &Callable) -> Option<&str> {
    callable.result.fields.iter().find(|field| field.name != "warnings" && *field.ty.plain() == Type::Str).map(|field| field.name.as_str())
}

/// The words `result` holds in `field`. None: none.
pub fn text_in(result: &Value, field: &str) -> Option<String> {
    result.get(field)?.as_str().filter(|text| !text.trim().is_empty()).map(str::to_owned)
}

/// What a box of `callable` is: its result's first picture, video or sound, else `text` for a result with words.
pub fn makes(callable: &Callable) -> Option<&str> {
    output_kind(callable).or_else(|| text_field(callable).map(|_| "text"))
}

/// A box's main text, where its words are written: its first prompt, else its first words (`str`), as the page's `mainText` finds it.
pub fn main_text(fields: &[ToolField]) -> Option<&ToolField> {
    fields.iter().find(|field| field.ty == FieldType::Prompt).or_else(|| fields.iter().find(|field| field.ty == FieldType::Words))
}

/// Where a box of a tool with `fields` reads a box of `kind`: its first required slot of that kind, else its first prompt. With `able`, only
/// a prompt that takes that kind: words (`text`) any prompt takes, as a mention of them is them.
pub fn reads_kind<'a>(fields: &'a [ToolField], kind: &str, able: bool) -> Option<&'a ToolField> {
    let slot = fields.iter().find(|field| field.required && field.ty == FieldType::Slot && field.accept.as_deref() == Some(kind));
    let takes = |field: &&ToolField| !able || kind == "text" || field.takes.as_ref().is_none_or(|kinds| kinds.iter().any(|one| one == kind));
    slot.or_else(|| fields.iter().filter(|field| field.ty == FieldType::Prompt).find(takes))
}

fn canonical_package_name(package_or_tool: &str) -> &str {
    let trimmed = package_or_tool.trim();
    let without_version = trimmed.split('@').next().unwrap_or(trimmed);
    let without_scope = without_version
        .strip_prefix("_/")
        .or_else(|| without_version.strip_prefix("local/"))
        .unwrap_or(without_version);
    without_scope.split('/').next().unwrap_or(without_scope)
}

/// Actionable user-facing remedy when instruction-based editing (`<edit:name>`) is requested on a
/// model family that does not support it (such as base SDXL / Pony / Illustrious checkpoints).
pub const INSTRUCTION_EDIT_UNSUPPORTED_REMEDY: &str = "Use an instruction-editing model such as Qwen-Image 2.1, FLUX.3 Klein, MiniMax H3 Image, or P-H3-Image instead, or pass a reference with `<name>` or an explicit `image` / ControlNet `inpaint` input on SDXL.";

/// Whether `package_or_tool` supports instruction-based image editing (`<edit:name>` / `role: "edit"`),
/// derived declaratively from the package's `cozy.package/1` manifest (`Callable::supports_instruction_edit`).
/// Callers that already hold a parsed [`Callable`] should call [`Callable::supports_instruction_edit`] directly.
pub fn supports_instruction_edit(package_or_tool: &str) -> bool {
    let pkg = canonical_package_name(package_or_tool);
    let Some(builtin) = crate::builtins::find(pkg) else {
        return true;
    };
    let iface = builtin.interface();
    let target_fn = package_or_tool
        .trim()
        .split('@')
        .next()
        .unwrap_or_default()
        .strip_prefix("_/")
        .unwrap_or_else(|| package_or_tool.trim().split('@').next().unwrap_or_default())
        .split_once('/')
        .map(|(_, f)| f);
    if let Some(ep) = target_fn
        && let Some(callable) = iface.callables.iter().find(|c| c.name == ep)
    {
        return callable.supports_instruction_edit();
    }
    iface
        .callables
        .iter()
        .filter(|c| c.tool.is_some() || c.request.fields.iter().any(|f| matches!(f.ty.plain(), Type::Prompt(_))))
        .all(Callable::supports_instruction_edit)
}

/// Retired universal or package-declared request options that are no longer exposed or accepted
/// (universal `face_identity` plus any `retired_fields` declared on a built-in [`cozy_plugin_spec::ModelSpec`]).
/// Callers with a parsed [`Interface`] / [`Callable`] also consult its manifest `retired_fields` directly.
pub fn retired_option_reason(package_or_tool: &str, field: &str) -> Option<String> {
    if field == "face_identity" {
        return Some(
            "The universal `face_identity` option has been removed. \
             Pass portrait references directly in `prompt` (e.g. `<portrait>`) on a \
             reference-capable model such as Qwen-Image 2.1, FLUX.3 Klein, MiniMax H3 Image, or P-H3-Image instead."
                .to_owned(),
        );
    }
    let trimmed = package_or_tool.trim();
    if !trimmed.is_empty() {
        if let Some(reason) = crate::builtins::retired_field_reason(trimmed, field) {
            return Some(reason);
        }
        // Preserve legacy underscore/turbo package aliases used in older saved projects/CLI calls.
        let pkg = canonical_package_name(trimmed).to_ascii_lowercase();
        let canonical_alias = match pkg.as_str() {
            "qwen_image_2"
            | "qwen-image2"
            | "qwen_image2"
            | "qwen-image-2-turbo"
            | "qwen_image_2_turbo" => Some("qwen-image-2"),
            "flux_3_klein" | "flux3_klein" => Some("flux.3-klein"),
            _ => None,
        };
        if let Some(alias) = canonical_alias
            && let Some(reason) = crate::builtins::retired_field_reason(alias, field)
        {
            return Some(reason);
        }
    }
    None
}

/// Actionable remedy paired with [`retired_option_reason`] for a retired request field.
pub fn retired_option_remedy(field: &str) -> &'static str {
    match field {
        "face_identity" => {
            "Remove `face_identity` and pass portrait references directly in `prompt` (e.g. `<portrait>`) on a reference-capable model."
        }
        "transparent" => {
            "Remove `transparent` and use `_/birefnet/remove_background` for transparent cutouts."
        }
        "guidance_scale" => "Use `guidance` instead of `guidance_scale`.",
        "instructions" => "Use `prompt` instead of `instructions`.",
        "strength" => "Use `denoise` instead of `strength`: `strength` is a LoRA's weight.",
        "summary" | "beats" | "soundscape" | "music" => {
            "Use `prompt` and `duration_s` instead of retired multi-beat fields."
        }
        _ => {
            "Remove this option and use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference."
        }
    }
}

/// Documented host/runtime envelope fields accepted alongside a callable's declared request
/// schema across Calcifer, Engine, and `gpu-worker` (`Owner decision 2026-12-22 / cr-455`).
pub const RUNTIME_ENVELOPE_FIELDS: &[&str] = &[
    "profile",
    "attention_backend",
    "attention_kernel",
    "lora_mode",
    "edit_frame",
];

/// Valid `profile` execution policy values (mirrors `strassen::adapter::InferenceProfile`).
pub const VALID_INFERENCE_PROFILES: &[&str] = &["exact", "quality", "fast", "aggressive"];

/// Valid `attention_backend` / `attention_kernel` values (mirrors `strassen::adapter::AttentionBackend`).
pub const VALID_ATTENTION_BACKENDS: &[&str] = &[
    "auto",
    "cudnn",
    "flash-attention",
    "fp16-accum",
    "int8-mma",
    "int8-fp8-wgmma",
    "fp8-tcgen05",
    "block-sparse-int8-mma",
    "block-sparse-int8-fp8-wgmma",
    "block-sparse-fp8-tcgen05",
];

/// Retired attention backend names that must fail loudly rather than be ignored.
pub const RETIRED_ATTENTION_BACKENDS: &[&str] = &[
    "flash-attn3-fp8",
    "sageattention-fp16pv",
    "flashinfer-bf16-fp8",
    "sol-bf16-pv",
    "sage3",
    "sageattention3",
    "attn4",
    "int4",
];

/// Validate a `profile` envelope field value (`exact | quality | fast | aggressive`, or null/blank).
pub fn validate_profile_value(value: &Value) -> Result<(), String> {
    match value {
        Value::Null => Ok(()),
        Value::String(s) if s.trim().is_empty() => Ok(()),
        Value::String(s) => {
            let trimmed = s.trim();
            if VALID_INFERENCE_PROFILES.contains(&trimmed.to_ascii_lowercase().as_str()) {
                Ok(())
            } else {
                Err(format!(
                    "profile: unknown inference profile {trimmed:?}; expected one of: {}",
                    VALID_INFERENCE_PROFILES.join(", ")
                ))
            }
        }
        _ => Err("profile must be a string (exact | quality | fast | aggressive)".to_owned()),
    }
}

/// Validate an `attention_backend` or `attention_kernel` payload value (or null/blank), refusing
/// retired and unknown backend names loudly.
pub fn validate_attention_backend_value(field: &str, value: &Value) -> Result<(), String> {
    match value {
        Value::Null => Ok(()),
        Value::String(s) if s.trim().is_empty() => Ok(()),
        Value::String(s) => {
            let trimmed = s.trim();
            let lower = trimmed.to_ascii_lowercase();
            let retired_norm = lower.replace('_', "-");
            if RETIRED_ATTENTION_BACKENDS.contains(&retired_norm.as_str()) {
                return Err(format!(
                    "{field}: attention backend {trimmed:?} has been retired and is refused; use one of: {}",
                    VALID_ATTENTION_BACKENDS.join(", ")
                ));
            }
            if VALID_ATTENTION_BACKENDS.contains(&lower.as_str()) {
                Ok(())
            } else {
                Err(format!(
                    "{field}: unknown attention backend {trimmed:?}; expected one of: {}",
                    VALID_ATTENTION_BACKENDS.join(", ")
                ))
            }
        }
        _ => Err(format!("{field} must be a string")),
    }
}

/// Validate a `lora_mode` envelope field value (`"bake"` or `"per_step"`).
pub fn validate_lora_mode_value(value: &Value) -> Result<(), String> {
    if matches!(value.as_str(), Some("bake" | "per_step")) {
        Ok(())
    } else {
        Err("lora_mode must be \"bake\" or \"per_step\"".to_owned())
    }
}

/// Whether a parsed callable result schema outputs a single image asset (and not an image list).
pub fn is_single_image_result(result: &Struct) -> bool {
    let has_single_image = result
        .fields
        .iter()
        .any(|f| matches!(f.ty.plain(), Type::Asset(kind) if kind == "image"));
    let has_image_list = result.fields.iter().any(|f| {
        matches!(f.ty.plain(), Type::List(item) if matches!(item.plain(), Type::Asset(kind) if kind == "image"))
    });
    has_single_image && !has_image_list
}

/// Whether a raw `cozy.package/1` entrypoint JSON document declares a single-image result schema.
pub fn is_single_image_result_json(entry: &Value) -> bool {
    let Some(result) = entry.get("result") else {
        return false;
    };
    serde_json::from_value::<Struct>(result.clone())
        .map(|s| is_single_image_result(&s))
        .unwrap_or(false)
}

/// Every tool of a package's interface: each public function that declares `@app.tool`. `summary` is what the package does in a line, its
/// pyproject's description, which spells its name (`title`).
pub fn tools_of(package: &str, release: &str, interface: &Interface, summary: &str) -> Vec<Tool> {
    let callables = interface.public().into_iter().filter_map(|name| interface.callables.iter().find(|c| c.name == name));
    let mut tools: Vec<Tool> = callables.filter_map(|callable| tool_of(package, release, interface, callable, summary)).collect();
    let flows = Workflows::of(interface);
    for tool in &mut tools {
        tool.workflows = flows.flows.iter().filter(|flow| flow.function == tool.function).cloned().collect();
    }
    let model = model_of(&tools, &flows);
    for tool in &mut tools {
        // Its model's boxes lead to it, or something finished offers it.
        tool.hidden_in_palette |= model.is_some() && flows.leads(&tool.function) || tool.workflows.iter().any(|flow| flow.workflow.on_take);
    }
    tools.extend(model);
    tools
}

/// The model that `tools`, one package's, belong to: what a new box holds. None: they only work on something finished, or none is offered.
fn model_of(tools: &[Tool], flows: &Workflows) -> Option<Tool> {
    let ordinary = |tool: &Tool| flows.ordinary.get(&tool.makes) == Some(&tool.function) && flows.leads(&tool.function);
    let first = tools.iter().filter(|tool| ordinary(tool) && !tool.hidden_in_palette).max_by_key(|tool| (tool.router_priority, tool.makes == "video"))?.clone();
    // What each kind's boxes can hold: the ordinary function's fields, then what only the others have. A file of theirs comes from the words.
    let mut kinds: BTreeMap<String, Vec<ToolField>> = BTreeMap::new();
    let mut models = first.models.clone();
    let (mains, others): (Vec<&Tool>, Vec<&Tool>) = tools.iter().filter(|tool| flows.leads(&tool.function)).partition(|tool| ordinary(tool));
    for tool in mains.into_iter().chain(others) {
        let fields = kinds.entry(tool.makes.clone()).or_default();
        // The file that a word is for comes from the words.
        for field in tool.fields.iter().filter(|field| field.ty == FieldType::Prompt || !tool.workflows.iter().any(|flow| flow.workflow.field == field.field)) {
            if !fields.iter().any(|held| held.field == field.field) {
                fields.push(ToolField { required: field.required && ordinary(tool), ..field.clone() });
            }
        }
        for slot in &tool.models {
            if !models.iter().any(|held| held.slot == slot.slot) {
                models.push(slot.clone());
            }
        }
    }
    let fields = kinds.get(&first.makes).cloned().unwrap_or_default();
    Some(Tool {
        id: first.package.clone(),
        function: String::new(),
        label: first.package_title.clone(),
        fields,
        models,
        kind_fields: if kinds.len() > 1 { kinds } else { BTreeMap::new() },
        workflows: flows.flows.clone(),
        ..first
    })
}

/// `tools`, one package's, by the function named; none: the model, or the only one.
pub fn named_in(tools: Vec<Tool>, function: Option<&str>) -> Option<Tool> {
    let alone = tools.len() == 1;
    tools.into_iter().find(|tool| tool.function == function.unwrap_or_default() || alone && function.is_none())
}

fn tool_of(package: &str, release: &str, interface: &Interface, callable: &Callable, summary: &str) -> Option<Tool> {
    let declared = callable.tool.as_ref()?;
    let makes = makes(callable)?;
    let package = shown(package);
    let default = |field: &Field| callable.invocable.defaults.get(&format!("request/{}", field.name)).cloned().or_else(|| field.default.clone());
    let is_retired = |name: &str| {
        interface.retired_fields.contains_key(name)
            || callable.retired_fields.contains_key(name)
            || retired_option_reason(&package, name).is_some()
    };
    let mut fields: Vec<ToolField> = callable
        .request
        .fields
        .iter()
        .filter(|field| !PLATFORM.contains(&field.name.as_str()) && !is_retired(&field.name))
        .filter_map(|field| field_of(field, default(field)))
        .collect();
    if let Some((on, length)) = callable.goes_on.as_ref().and_then(|on| Some((on, fields.iter_mut().find(|field| field.field == on.length)?))) {
        (length.longest, length.adds) = (on.longest(), on.adds());
    }
    let called = interface.call_slots(callable);
    let main_slot = choices::main_model(&callable.models, &called);
    let mut seen = std::collections::BTreeSet::new();
    let raw_slots: Vec<(&String, &crate::interface::Slot)> = callable
        .models
        .iter()
        .map(|slot| (&slot.param, slot))
        .chain(called.iter().map(|slot| (&slot.path, *slot)))
        .filter(|(key, _)| seen.insert((*key).clone()))
        .collect();
    // When a package omits explicit `slot.primary`, prefer a well-known/non-auxiliary checkpoint
    // slot (skipping text_encoder/vae/lora/upscaler regardless of declaration order) before
    // falling back to `choices::main_model`.
    let has_explicit_primary = raw_slots.iter().any(|(_, s)| s.primary == Some(true));
    let fallback_primary_param: Option<&str> = if has_explicit_primary {
        None
    } else {
        crate::model_ref::find_primary_slot(&raw_slots, |(_, s)| s.param.as_str())
            .map(|(_, s)| s.param.as_str())
            .or_else(|| main_slot.map(|slot| slot.param.as_str()))
    };
    let has_full = raw_slots.iter().any(|(_, s)| s.param == "full");
    let has_edit_upsampler = raw_slots.iter().any(|(_, s)| s.param == "edit_upsampler");
    let models: Vec<ToolModel> = raw_slots
        .iter()
        .map(|(key, slot)| {
            model_slot(key, slot, fallback_primary_param, has_full, has_edit_upsampler)
        })
        .collect();
    let package_title = title(&package, summary);
    let native_rewriter =
        native_rewriter_for_callable(&package, &package_title, interface, callable, &models);
    let role = callable.effective_role();
    let category = declared
        .category
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| default_tool_category(makes, role, &fields));
    let hidden_in_palette = declared.hidden_in_palette || role == ToolRole::Face;
    let no_enhance = !callable.allows_prompt_enhancement();
    let supports_edit = derive_supports_edit(callable, makes, role);
    let router_priority = if crate::builtins::is_builtin(&package) {
        declared.router_priority
    } else {
        0
    };
    Some(Tool {
        id: format!("{package}/{}", callable.name),
        name: box_name(&package, callable),
        label: if declared.label.is_empty() { capitalized(&words(&callable.name)) } else { declared.label.clone() },
        package_title,
        package,
        function: callable.name.clone(),
        release: release.to_owned(),
        makes: makes.to_owned(),
        description: callable.description.clone(),
        local: false,
        installs: None,
        source: None,
        lacks_cozy: interface.cozy.as_deref().and_then(|req| crate::package_manifest::lacked_cozy(req, crate::release())),
        fields,
        pickup: pickup(&callable.request),
        any_length: callable.goes_on.is_some(),
        model: main_slot.map(|slot| {
            model_slot(&slot.param, slot, fallback_primary_param, has_full, has_edit_upsampler)
        }),
        models,
        native_rewriter,
        role,
        category,
        hidden_in_palette,
        no_enhance,
        ephemeral: callable.ephemeral,
        supports_edit,
        router_priority,
        kind_fields: BTreeMap::new(),
        workflows: vec![],
    })
}

fn default_tool_category(makes: &str, role: ToolRole, fields: &[ToolField]) -> String {
    match makes {
        "text" => {
            if fields.iter().any(|f| f.role == Some(FieldRole::ChatHistory)) {
                "chat".to_owned()
            } else {
                "text_tool".to_owned()
            }
        }
        "image" => {
            if role == ToolRole::Upscale {
                "upscale_image".to_owned()
            } else {
                "image".to_owned()
            }
        }
        "video" => {
            if role == ToolRole::Upscale {
                "upscale_video".to_owned()
            } else {
                "video".to_owned()
            }
        }
        "audio" => "audio".to_owned(),
        _ => String::new(),
    }
}

fn derive_supports_edit(callable: &Callable, makes: &str, role: ToolRole) -> Option<bool> {
    if let Some(explicit) = callable.supports_edit {
        return Some(explicit);
    }
    if role == ToolRole::Edit {
        return Some(true);
    }
    if role != ToolRole::Generate || !matches!(makes, "image" | "video") {
        return None;
    }
    if let Some(spec) = callable.request.fields.iter().find_map(|f| match f.ty.plain() {
        Type::Prompt(spec) => Some(spec),
        _ => None,
    }) {
        if !spec.supports_edit {
            return Some(false);
        }
        if makes == "video" {
            let takes_video = spec.kinds.iter().any(|k| k == "video")
                || callable.request.fields.iter().any(|f| {
                    matches!(f.name.as_str(), "plate" | "video" | "video_input")
                });
            return Some(takes_video);
        }
        return Some(spec.kinds.iter().any(|k| k == "image"));
    }
    None
}

pub fn resolve_native_rewriter_config(
    package: &str,
    iface: Option<&Interface>,
    entrypoint: &str,
) -> Option<crate::package_manifest::NativeRewriterConfig> {
    if let Some(iface) = iface {
        let set_name = (!entrypoint.is_empty())
            .then(|| {
                iface
                    .callables
                    .iter()
                    .find(|c| c.name.eq_ignore_ascii_case(entrypoint))
                    .and_then(|c| c.prompting.as_deref())
            })
            .flatten()
            .or_else(|| iface.callables.iter().find_map(|c| c.prompting.as_deref()))
            .or_else(|| iface.prompting.keys().next().map(String::as_str));
        if let Some(dialects) = set_name.and_then(|s| iface.prompting.get(s))
            && let Some(cfg) = dialects
                .get("default")
                .and_then(|d| d.native_rewriter.as_ref())
            && cfg.applies_to_entrypoint(entrypoint)
        {
            return Some(cfg.clone());
        }
    }
    let spec = crate::builtins::find(package)?.spec;
    let nr = spec.prompting.native_rewriter.as_ref()?;
    nr.applies_to_entrypoint(entrypoint)
        .then(|| crate::package_manifest::NativeRewriterConfig::from(nr))
}

/// Declaratively derive a tool's optional native prompt rewriter metadata from its
/// `cozy.package/1` [`Interface`] / [`cozy_plugin_spec::ModelSpec`] (zero hardcoded model-name
/// switches; generic custom/WASM tools with an expander slot remain supported automatically).
pub fn native_rewriter_for_callable(
    package: &str,
    package_title: &str,
    interface: &Interface,
    callable: &Callable,
    models: &[ToolModel],
) -> Option<ToolRewriter> {
    let has_slot = |want: &str| {
        models
            .iter()
            .any(|m| crate::model_ref::slot_leaf(&m.slot).eq_ignore_ascii_case(want))
    };

    if let Some(cfg) = resolve_native_rewriter_config(
        package,
        Some(interface),
        &callable.name,
    ) {
        if !cfg.matches_slots(has_slot) {
            return None;
        }
        let slots: Vec<String> = cfg
            .candidate_slots()
            .into_iter()
            .filter(|slot| has_slot(slot))
            .map(str::to_owned)
            .collect();
        return Some(ToolRewriter {
            id: "native".to_owned(),
            label: cfg.label,
            description: (!cfg.description.is_empty()).then_some(cfg.description),
            slots,
        });
    }

    // Only built-ins without a declared `native_rewriter` (or custom/WASM packages) reach here:
    // if a built-in spec explicitly exists and declares no native rewriter (or excludes this
    // entrypoint), do not fabricate one from generic slot heuristics.
    if crate::builtins::find(package).is_some() {
        return None;
    }

    // Generic declarative fallback for custom/WASM tools that declare a dedicated expander/upsampler slot.
    const GENERIC_EXPANDER_SLOTS: &[&str] = &[
        "expander",
        "expander_t2i",
        "expander_i2i",
        "upsampler",
        "edit_upsampler",
    ];
    let generic_slots: Vec<String> = GENERIC_EXPANDER_SLOTS
        .iter()
        .copied()
        .filter(|slot| has_slot(slot))
        .map(str::to_owned)
        .collect();
    if generic_slots.is_empty() {
        return None;
    }
    let pkg = canonical_package_name(package).to_ascii_lowercase();
    let prefix = if package_title.trim().is_empty() {
        capitalized(&words(&pkg))
    } else {
        package_title.trim().to_owned()
    };
    Some(ToolRewriter {
        id: "native".to_owned(),
        label: format!("{prefix} Native Enhancer"),
        description: Some("Model's native prompt expander".to_owned()),
        slots: generic_slots,
    })
}

/// Whether `tool` is eligible for automatic prompt enhancement (native enhancer or Qwen-4 fallback),
/// driven strictly by declarative `cozy.package/1` capability flags (`no_enhance`, `role`, and prompt field).
pub fn enhancement_eligible(tool: &Tool) -> bool {
    if tool.local || is_auto(&tool.id) || tool.package == "cozy" || tool.no_enhance {
        return false;
    }
    if !matches!(tool.role, ToolRole::Generate | ToolRole::Edit) {
        return false;
    }
    tool.fields.iter().any(|f| {
        f.field != "negative_prompt"
            && (matches!(f.ty, FieldType::Prompt) || f.field == "prompt")
    })
}

fn default_slot_label(param: &str, has_full: bool, has_edit_upsampler: bool) -> String {
    match param {
        "model" | "base_model" => {
            if has_full { "Fast model".to_owned() } else { "Model".to_owned() }
        }
        "full" => "Full model".to_owned(),
        "turbo_lora" => "Speed-up LoRA".to_owned(),
        "text_encoder" => "Text encoder".to_owned(),
        "upsampler" => {
            if has_edit_upsampler {
                "Prompt helper (Text-to-Image)".to_owned()
            } else {
                "Prompt helper".to_owned()
            }
        }
        "edit_upsampler" => "Prompt helper (Image Edit)".to_owned(),
        "expander" => "Prompt helper".to_owned(),
        "expander_t2i" => "Prompt helper (Text-to-Image)".to_owned(),
        "expander_i2i" => "Prompt helper (Image Edit)".to_owned(),
        "drafter" => "Draft helper".to_owned(),
        "vae" => "VAE".to_owned(),
        "vae_decoder" => "VAE decoder".to_owned(),
        "vae_encoder" => "VAE encoder".to_owned(),
        other => capitalized(&words(other)),
    }
}

fn model_slot(
    key: &str,
    slot: &crate::interface::Slot,
    main_param: Option<&str>,
    has_full: bool,
    has_edit_upsampler: bool,
) -> ToolModel {
    let primary = slot
        .primary
        .unwrap_or_else(|| main_param == Some(slot.param.as_str()));
    let label = slot
        .label
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| Some(default_slot_label(&slot.param, has_full, has_edit_upsampler)));
    ToolModel {
        slot: key.to_owned(),
        default: slot.default.clone(),
        family: None,
        kind: None,
        class: (!slot.class.is_empty()).then(|| slot.class.clone()),
        weights: slot.weights,
        label,
        primary,
        hidden: slot.hidden,
        incompatible_models: slot.incompatible_models.clone(),
        visible_when: slot.visible_when.clone(),
    }
}

/// The frames a pickup of `request` may land on, when it takes one.
pub(crate) fn pickup(request: &Struct) -> Option<Snap> {
    request.fields.iter().find_map(|field| match field.ty.plain() {
        Type::Pickup(members) => Some(snap(members)),
        _ => None,
    })
}

/// The frames a pickup's `out_frame` may land on, as the Runtime writes them on it (`Snap`, cl-1317); any frame when it says none.
pub fn snap(pickup: &Struct) -> Snap {
    let out_frame = pickup.fields.iter().find(|member| member.name == "out_frame");
    out_frame.and_then(|member| member.extra.get("snap")).and_then(|snap| serde_json::from_value(snap.clone()).ok()).unwrap_or_default()
}

/// What a new box of `callable` is called, which counts up as it's taken: its `Node`'s word, else its package's, numbered.
pub fn box_name(package: &str, callable: &Callable) -> String {
    let said = callable.tool.as_ref().map(|tool| tool.named.as_str()).filter(|name| !name.is_empty());
    first_of(said.unwrap_or_else(|| package_word(package)))
}

/// The word of a package: the last of its path, with no `.py` if it's a script.
pub fn package_word(package: &str) -> &str {
    let last = package.rsplit('/').find(|word| !word.is_empty()).unwrap_or(package);
    last.strip_suffix(".py").unwrap_or(last)
}

/// `shot` as the first of its boxes.
pub fn first_of(word: &str) -> String {
    format!("{word}_1")
}

/// A package in words: its name as its own description (`summary`) writes it, `minimax-h3`'s "MiniMax H3 video with sound…" MiniMax H3 and
/// `qwen-image-2`'s "…with Qwen Image 2.1" Qwen Image 2.1. One whose description doesn't name it: its last part's words, `krea-2` Krea 2,
/// and a word with no vowel upper case, `sdxl` SDXL.
pub fn title(package: &str, summary: &str) -> String {
    let name = package_word(package);
    if let Some(written) = written_in(name, summary) {
        return written.to_owned();
    }
    let words = name.split(['-', '_']).filter(|word| !word.is_empty());
    let word = |word: &str| match word.chars().any(|c| "aeiouAEIOU".contains(c)) {
        true => capitalized(word),
        false => word.to_uppercase(),
    };
    words.map(word).collect::<Vec<_>>().join(" ")
}

/// `name` where `text` first writes it: its letters and digits in any case, from the start of a word to the end of one, each `-`, `_`, `.`
/// or space of it written as any one of those or none, and its version: after a last number its `.1` (`qwen-image-2` as Qwen Image 2.1), after
/// a letter a number of its own (`qwen-image` as Qwen Image 1).
fn written_in<'a>(name: &str, text: &'a str) -> Option<&'a str> {
    const GAPS: [char; 4] = ['-', '_', '.', ' '];
    let wanted: Vec<char> = name.chars().collect();
    if wanted.iter().all(|c| GAPS.contains(c)) {
        return None;
    }
    let starts = text.char_indices().map(|(at, _)| at).filter(|&at| text[..at].chars().next_back().is_none_or(|before| !before.is_alphanumeric()));
    'start: for start in starts {
        let mut rest = text[start..].chars().peekable();
        let mut end = start;
        for want in wanted.iter().copied() {
            if GAPS.contains(&want) {
                if let Some(gap) = rest.next_if(|next| GAPS.contains(next)) {
                    end += gap.len_utf8();
                }
                continue;
            }
            match rest.next() {
                Some(next) if next.eq_ignore_ascii_case(&want) => end += next.len_utf8(),
                _ => continue 'start,
            }
        }
        if wanted.last().is_some_and(|last| last.is_ascii_digit()) {
            loop {
                let mut ahead = rest.clone();
                if !(ahead.next() == Some('.') && ahead.next().is_some_and(|digit| digit.is_ascii_digit())) {
                    break;
                }
                rest.next();
                end += 1;
                while rest.next_if(|digit| digit.is_ascii_digit()).is_some() {
                    end += 1;
                }
            }
        }
        if rest.peek().is_some_and(|next| next.is_alphanumeric()) {
            continue;
        }
        if !wanted.last().is_some_and(char::is_ascii_digit) {
            end += version_word(&text[end..]);
        }
        return Some(&text[start..end]);
    }
    None
}

/// The bytes of a version that starts `text` as a word of its own after a space, ` 1` or ` 2.1`; 0: none.
fn version_word(text: &str) -> usize {
    let Some(number) = text.strip_prefix(' ') else { return 0 };
    let bytes = number.as_bytes();
    let mut end = 0;
    loop {
        let digits = bytes[end..].iter().take_while(|byte| byte.is_ascii_digit()).count();
        if digits == 0 {
            break;
        }
        end += digits;
        if bytes.get(end) != Some(&b'.') || !bytes.get(end + 1).is_some_and(u8::is_ascii_digit) {
            break;
        }
        end += 1;
    }
    if end > 0 && number[end..].chars().next().is_none_or(|next| !next.is_alphanumeric()) { 1 + end } else { 0 }
}

fn capitalized(text: &str) -> String {
    let mut chars = text.chars();
    chars.next().map_or_else(String::new, |first| first.to_uppercase().chain(chars).collect())
}

/// `field` as the box draws it, its author's `default` over its own. None: no box can draw it, so it keeps its default.
fn field_of(field: &Field, default: Option<Value>) -> Option<ToolField> {
    let extra = |key: &str| field.extra.get(key);
    let text = |key: &str| extra(key).and_then(Value::as_str).map(str::to_owned);
    let mut out = ToolField {
        field: field.name.clone(),
        label: text("label").unwrap_or_else(|| capitalized(&words(&field.name))),
        description: text("description"),
        required: field.wire == Wire::Required,
        default: default.filter(|value| !value.is_null()),
        auto: field.ty.optional(),
        placeholder: text("placeholder"),
        advanced: extra("advanced").and_then(Value::as_bool) == Some(true),
        prose: extra("prose").and_then(Value::as_bool) == Some(true),
        hidden: field.is_hidden(),
        inferable: field.is_inferable(),
        when: field.when(),
        role: extra("role").and_then(|v| serde_json::from_value::<FieldRole>(v.clone()).ok()),
        promoted: extra("promoted").and_then(Value::as_bool) == Some(true),
        visible_when: text("visible_when"),
        ..ToolField::default()
    };
    let slot = |out: &mut ToolField, kind: &str, described: bool, multiple: bool| {
        out.ty = FieldType::Slot;
        out.accept = Some(kind.to_owned());
        (out.described, out.multiple, out.auto) = (described, multiple, false);
    };
    match field.ty.plain() {
        Type::Str => out.auto = false,
        Type::Prompt(spec) => {
            out.ty = FieldType::Prompt;
            out.prose = true;
            out.auto = false;
            // A prompt is written as its text.
            out.default = out.default.take().map(|value| value.get("text").cloned().unwrap_or(value)).filter(|text| text.as_str() != Some(""));
            out.takes = Some(spec.kinds.clone()).filter(|kinds| !MEDIA.iter().all(|media| kinds.iter().any(|kind| kind == media)));
        }
        Type::Bool => out.ty = FieldType::Toggle,
        ty @ (Type::Int | Type::Float) => {
            let (min, max) = bounds(field)?;
            out.ty = FieldType::Number;
            (out.min, out.max) = (Some(min), Some(max));
            out.integer = *ty == Type::Int;
            out.step = field.constraints.multiple_of.or_else(|| number(field, "step"));
            out.unit = text("unit");
            out.total = extra("total").and_then(Value::as_bool) == Some(true);
        }
        Type::Literal(_) => {
            out.ty = FieldType::Choice;
            out.options = choices(field.ty.plain());
            let said = extra("options").and_then(Value::as_object);
            let key = |value: &Value| value.as_str().map_or_else(|| value.to_string(), str::to_owned);
            let of = |value: &Value| said.and_then(|said| said.get(&key(value)));
            let options = out.options.clone().unwrap_or_default();
            let words: BTreeMap<String, String> = options.iter().filter_map(|value| Some((key(value), of(value).and_then(|said| said.get("words").or(Some(said)))?.as_str()?.to_owned()))).collect();
            let descriptions: BTreeMap<String, String> = options.iter().filter_map(|value| Some((key(value), of(value)?.get("description")?.as_str()?.to_owned()))).collect();
            out.words = Some(words).filter(|words| !words.is_empty());
            out.descriptions = Some(descriptions).filter(|said| !said.is_empty());
            out.auto = false;
        }
        Type::Shape => {
            out.ty = FieldType::Shape;
            let ratios = extra("ratios");
            out.ratios = ratios.and_then(|ratios| ratios["allowed"].as_array()).cloned().filter(|allowed| !allowed.is_empty());
            (out.min, out.max) = (ratios.and_then(|ratios| ratios["min"].as_f64()), ratios.and_then(|ratios| ratios["max"].as_f64()));
            out.auto = true;
        }
        Type::Asset(kind) if MEDIA.contains(&kind.as_str()) => slot(&mut out, kind, false, false),
        Type::Media { kind, .. } => slot(&mut out, kind, true, false),
        Type::List(item) => match item.plain() {
            Type::Asset(kind) if MEDIA.contains(&kind.as_str()) => slot(&mut out, kind, false, true),
            Type::Media { kind, .. } => slot(&mut out, kind, true, true),
            Type::Struct(row) => {
                out.ty = FieldType::Group;
                out.list = true;
                out.auto = false;
                out.members = members(row);
                if out.members.is_empty() {
                    return None;
                }
                out.min_items = field.constraints.min_length;
                out.max_items = field.constraints.max_length;
            }
            _ => return None,
        },
        Type::Struct(row) => {
            out.ty = FieldType::Group;
            out.members = members(row);
            if out.members.is_empty() {
                return None;
            }
        }
        Type::Seed => {
            out.ty = FieldType::Seed;
            out.auto = false;
        }
        Type::Map(_) if out.hidden => out.ty = FieldType::Mapping,
        _ => return None,
    }
    if out.role.is_none() {
        out.role = match out.ty {
            FieldType::Prompt => Some(FieldRole::Prompt),
            FieldType::Shape => Some(FieldRole::Shape),
            FieldType::Seed => Some(FieldRole::Seed),
            FieldType::Group if out.list && out.field == "messages" => Some(FieldRole::ChatHistory),
            _ if out.field == "negative_prompt" => Some(FieldRole::NegativePrompt),
            _ if out.field == "megapixels" => Some(FieldRole::Resolution),
            _ if matches!(out.field.as_str(), "duration" | "duration_s") => Some(FieldRole::Duration),
            _ => None,
        };
    }
    if extra("promoted").is_none()
        && !out.hidden
        && out.role == Some(FieldRole::Resolution)
        && (out.ty == FieldType::Number
            || (out.ty == FieldType::Choice
                && out.descriptions.is_none()
                && out.options.as_ref().is_some_and(|opts| !opts.is_empty())))
    {
        out.promoted = true;
    }
    Some(out)
}

/// What a box asks of a required `field` it has nothing in, in the words the box draws it with: the step (`choose`, `write`, …), its
/// label, and a choice's options as it shows them, `Character swap, Head swap or Style transfer`.
pub fn asked(field: &Field) -> (&'static str, String, Option<String>) {
    let Some(drawn) = field_of(field, None) else { return ("write", capitalized(&words(&field.name)), None) };
    let step = match drawn.ty {
        FieldType::Choice => "choose",
        FieldType::Slot => "add",
        FieldType::Number | FieldType::Toggle | FieldType::Shape | FieldType::Seed => "set",
        FieldType::Group => "fill in",
        FieldType::Words | FieldType::Prompt | FieldType::Timeline | FieldType::Mapping => "write",
    };
    let key = |value: &Value| value.as_str().map_or_else(|| value.to_string(), str::to_owned);
    let shown: Vec<String> = (drawn.options.iter().flatten())
        .map(|value| drawn.words.as_ref().and_then(|words| words.get(&key(value))).cloned().unwrap_or_else(|| key(value)))
        .collect();
    let options = match shown.split_last() {
        None => None,
        Some((only, [])) => Some(only.clone()),
        Some((last, rest)) => Some(format!("{} or {last}", rest.join(", "))),
    };
    (step, drawn.label, options)
}

/// A group's members as the box draws them.
fn members(row: &Struct) -> Vec<ToolField> {
    row.fields.iter().filter_map(|member| field_of(member, member.default.clone())).collect()
}

fn words(name: &str) -> String {
    name.replace('_', " ")
}

fn choices(ty: &Type) -> Option<Vec<Value>> {
    let Type::Literal(members) = ty else { return None };
    Some(members.iter().filter(|member| !member.is_null()).cloned().collect())
}

/// A number's two ends, if it has them: what it declares, else what its author told a box, which a run clamps to rather than refuses.
fn bounds(field: &Field) -> Option<(f64, f64)> {
    let Constraints { ge, gt, le, lt, .. } = &field.constraints;
    Some(((*ge).or(*gt).or_else(|| number(field, "min"))?, (*le).or(*lt).or_else(|| number(field, "max"))?))
}

fn number(field: &Field, hint: &str) -> Option<f64> {
    field.extra.get(hint).and_then(Value::as_f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn tools_of_hides_retired_preserve_toggles_from_older_hub_manifests() {
        let doc = json!({
            "format": "cozy.package/1",
            "package": "_/qwen-image-2",
            "release": "0.17.0",
            "functions": [{
                "name": "image",
                "tool": {"label": "Image", "named": "image"},
                "module": "qwen_image_2",
                "export": "image",
                "request": {
                    "fields": [
                        {"name": "prompt", "type": {"prompt": {"kinds": ["image"]}}, "wire": "optional"},
                        {"name": "keep_unchanged", "type": "bool", "wire": "optional", "default": true},
                        {"name": "transparent", "type": "bool", "wire": "optional", "default": false}
                    ]
                },
                "result": {
                    "fields": [{"name": "image", "type": {"asset": "image"}}]
                }
            }]
        });
        let iface = Interface::parse(&doc).expect("valid interface");
        let tools = tools_of("_/qwen-image-2", "0.17.0", &iface, "Qwen-Image 2.1");
        assert_eq!(tools.iter().map(|tool| tool.id.as_str()).collect::<Vec<_>>(), ["qwen-image-2/image", "qwen-image-2"], "its function and its model");
        assert!(
            tools[0].fields.iter().all(|f| f.field != "keep_unchanged"),
            "older Hub manifest must not expose retired keep_unchanged toggle: {:?}",
            tools[0].fields
        );
        assert!(
            tools[0].fields.iter().all(|f| f.field != "transparent"),
            "older Hub manifest must not expose retired transparent toggle: {:?}",
            tools[0].fields
        );
        let reason = retired_option_reason("_/qwen-image-2@0.17.0", "keep_unchanged").unwrap();
        assert!(reason.contains("<edit:name>"));
        assert!(!reason.contains("Owner decision"));
        assert!(!reason.contains("2026-"));
        let transparent_reason =
            retired_option_reason("_/qwen-image-2@0.17.0", "transparent").unwrap();
        assert!(transparent_reason.contains("birefnet"));
        assert!(!transparent_reason.contains("Owner decision"));
        assert!(!transparent_reason.contains("2026-"));
    }

    #[test]
    fn auto_tool_descriptors_cover_image_video_and_audio() {
        assert!(is_auto("cozy/auto"));
        assert!(is_auto("_/cozy/auto"));
        assert!(is_auto("cozy/auto@1.0.0"));
        assert!(!is_auto("cozy/edit"));
        assert!(!is_auto("flux-2/image"));

        let img = auto_tool("image");
        assert_eq!(img.id, AUTO);
        assert_eq!(img.makes, "image");
        assert_eq!(img.label, "Auto");
        assert_eq!(main_text(&img.fields).map(|f| f.field.as_str()), Some("prompt"));
        assert!(img.fields.iter().any(|f| f.field == "aspect_ratio" && f.ty == FieldType::Shape));
        let mp = img.fields.iter().find(|f| f.field == "megapixels").expect("cozy/auto image exposes megapixels");
        assert_eq!(mp.ty, FieldType::Number);
        assert!(mp.auto);
        assert_eq!(mp.default, None);
        assert_eq!(mp.min, Some(1.0));
        assert_eq!(mp.max, Some(4.0));
        assert_eq!(mp.step, Some(0.25));
        assert_eq!(mp.unit.as_deref(), Some("MP"));
        assert!(!img.fields.iter().any(|f| f.field == "face_identity"));

        let vid = auto_tool("video");
        assert_eq!(vid.id, AUTO);
        assert_eq!(vid.makes, "video");
        assert_eq!(main_text(&vid.fields).map(|f| f.field.as_str()), Some("prompt"));
        assert!(vid.fields.iter().any(|f| f.field == "aspect_ratio"));
        assert!(vid.fields.iter().any(|f| f.field == "duration" && f.hidden && f.inferable));
        assert!(!vid.fields.iter().any(|f| f.field == "megapixels"));

        let aud = auto_tool("audio");
        assert_eq!(aud.id, AUTO);
        assert_eq!(aud.makes, "audio");
        assert!(aud.fields.iter().any(|f| f.field == "duration" && f.hidden && f.inferable));
        assert!(!aud.fields.iter().any(|f| f.field == "aspect_ratio"));
    }

    #[test]
    fn native_rewriter_metadata_derives_declaratively_from_builtin_manifests() {
        for (tool_id, expected_label, expected_slot) in [
            ("minimax-h3-image/generate", "MiniMax-H3-Image PE", "expander"),
            ("qwen-image-2/image", "Qwen-Image 2.1 Enhancer", "expander_t2i"),
            ("flux.3-klein/image", "FLUX.3 Klein Upsampler", "expander"),
            ("p-h3-image/generate", "P-H3-Image Upsampler", "expander"),
        ] {
            let tool = crate::builtins::tool_of(tool_id)
                .unwrap_or_else(|| panic!("expected built-in tool {tool_id}"));
            let rw = tool
                .native_rewriter
                .as_ref()
                .unwrap_or_else(|| panic!("expected native_rewriter on {tool_id}"));
            assert_eq!(rw.id, "native");
            assert_eq!(rw.label, expected_label);
            assert!(
                rw.slots.iter().any(|s| s == expected_slot),
                "expected slot {expected_slot} on {tool_id}, got {:?}",
                rw.slots
            );
        }

        for tool_id in [
            "minimax-h3/generate",
            "qwen-image-2/upscale",
            "flux.3-klein/upscale",
            "birefnet/remove_background",
        ] {
            let tool = crate::builtins::tool_of(tool_id)
                .unwrap_or_else(|| panic!("expected built-in tool {tool_id}"));
            assert!(
                tool.native_rewriter.is_none(),
                "expected no native_rewriter on {tool_id}, got {:?}",
                tool.native_rewriter
            );
        }

        assert!(edit().native_rewriter.is_none());
        assert!(auto_tool("image").native_rewriter.is_none());
    }

    #[test]
    fn auto_tool_unified_preserves_unique_id_union_fields_and_kind_fields() {
        let unified = auto_tool_unified();
        assert_eq!(unified.id, AUTO);
        assert_eq!(unified.makes, "image");
        for field in ["prompt", "aspect_ratio", "megapixels", "duration", "seed"] {
            assert!(
                unified.fields.iter().any(|f| f.field == field),
                "unified cozy/auto must expose {field}"
            );
        }
        assert!(unified.fields.iter().any(|f| f.field == "duration" && f.hidden && f.inferable));
        assert!(unified.kind_fields.contains_key("image"));
        assert!(unified.kind_fields.contains_key("video"));
        assert!(unified.kind_fields.contains_key("audio"));
        assert!(unified.kind_fields["image"].iter().any(|f| f.field == "megapixels"));
        assert!(!unified.kind_fields["image"].iter().any(|f| f.field == "duration"));
        assert!(unified.kind_fields["video"].iter().any(|f| f.field == "duration" && f.max == Some(20.0) && f.hidden && f.inferable));
        assert!(unified.kind_fields["audio"].iter().any(|f| f.field == "duration" && f.max == Some(120.0) && f.hidden && f.inferable));
        assert!(!unified.kind_fields["audio"].iter().any(|f| f.field == "aspect_ratio"));
    }

    #[test]
    fn cross_catalog_minimal_ui_hides_engine_knobs_and_keeps_core_controls_visible() {
        let visible_fields = |tool_id: &str| -> Vec<String> {
            crate::builtins::tool_of(tool_id)
                .unwrap_or_else(|| panic!("expected built-in tool {tool_id}"))
                .fields
                .into_iter()
                .filter(|f| !f.hidden && f.ty != FieldType::Seed)
                .map(|f| f.field)
                .collect()
        };

        let ltx = crate::builtins::tool_of("ltx-2.5/generate").expect("ltx-2.5/generate");
        let ltx_dur = ltx.fields.iter().find(|f| f.field == "duration_s").expect("duration_s");
        assert!(ltx_dur.hidden && ltx_dur.inferable);
        assert_eq!(visible_fields("ltx-2.5/generate"), vec!["prompt", "aspect_ratio", "resolution", "guide"]);

        assert_eq!(visible_fields("seedvr2/upscale"), vec!["video", "resolution"]);
        assert_eq!(visible_fields("seedvr2/upscale_image"), vec!["image", "resolution"]);
        assert_eq!(visible_fields("relayvsr/upscale"), vec!["video", "resolution"]);
        assert_eq!(visible_fields("p-h3-image/upscale"), vec!["image", "megapixels"]);
        assert_eq!(visible_fields("flux.3-klein/image"), vec!["prompt", "turbo", "aspect_ratio", "megapixels"]);
        assert_eq!(visible_fields("flux.3-klein/upscale"), vec!["image", "megapixels"]);
        assert_eq!(visible_fields("birefnet/remove_background"), vec!["image", "output_mode"]);
    }

    #[test]
    fn retired_aliases_supports_edit_primary_fallback_and_untrusted_priority_invariants() {
        // Legacy underscore/turbo aliases retain retired-option rejection.
        assert!(retired_option_reason("qwen_image_2", "keep_unchanged").is_some());
        assert!(retired_option_reason("qwen-image-2-turbo", "transparent").is_some());
        assert!(retired_option_reason("flux_3_klein", "keep_unchanged").is_some());

        // Non-generation/non-edit tools (Upscale, PostProcess, LLM) do not advertise supports_edit = Some(true).
        for tool_id in ["qwen-image-2/upscale", "minimax-h3/upscale", "minimax-h3/retake", "qwen4/write"] {
            let tool = crate::builtins::tool_of(tool_id)
                .unwrap_or_else(|| panic!("expected built-in tool {tool_id}"));
            assert_ne!(
                tool.supports_edit,
                Some(true),
                "{tool_id} ({:?}) must not falsely derive supports_edit = Some(true)",
                tool.role
            );
        }

        // NativeLlm quantize entrypoints emit ToolRole::Utility (not Llm), and caption is never ephemeral.
        for pkg in ["qwen3", "qwen3.5", "qwen4"] {
            let iface = crate::builtins::find(pkg).expect(pkg).interface();
            let quantize = iface.callables.iter().find(|c| c.name == "quantize").expect("quantize");
            assert_eq!(quantize.effective_role(), ToolRole::Utility, "{pkg}/quantize role");
            assert!(!quantize.ephemeral, "{pkg}/quantize must not be ephemeral");
            let caption = iface.callables.iter().find(|c| c.name == "caption").expect("caption");
            assert!(!caption.ephemeral, "{pkg}/caption must not be ephemeral");
        }
        // A model is offered, and none of the functions its boxes' words lead to. A box that is a caption keeps its tool (cl-1742).
        let offered = |id: &str| crate::builtins::tool_of(id).is_some_and(|tool| !tool.hidden_in_palette);
        assert!(crate::builtins::tool_of("qwen3/caption").is_some());
        assert_eq!(["qwen3/caption", "qwen4/caption", "qwen3/write", "qwen4/write", "qwen3", "qwen4"].map(offered), [false, false, false, false, true, true]);
        assert_eq!(["minimax-h3", "ltx-2.5", "minimax-h3/generate", "minimax-h3/edit", "minimax-h3/upscale", "seedvr2/upscale", "birefnet/remove_background"].map(offered), [true, true, false, false, false, false, false]);
        assert!(crate::builtins::tool_of("seedvr2").is_none(), "it only works on something finished");
        let h3 = crate::builtins::tool_of("minimax-h3").unwrap();
        let has = |field: &str| h3.fields.iter().any(|held| held.field == field);
        assert_eq!((h3.function.as_str(), h3.makes.as_str(), h3.name.as_str()), ("", "video", "shot_1"));
        assert!(has("first_frame") && has("edit") && !has("plate") && !has("video"), "what a new video or an edit asks for, but no file that a word is for");
        let slot = |name: &str| h3.models.iter().filter(|held| crate::model_ref::slot_leaf(&held.slot) == name).map(|held| held.default.clone()).collect::<std::collections::BTreeSet<_>>();
        assert_eq!((slot("base_model").len(), slot("motion_transfer").len()), (1, 1), "one base model for all of them, and an edit's own LoRA beside it");
        assert!(
            crate::builtins::find("qwen4")
                .unwrap()
                .interface()
                .callables
                .iter()
                .find(|c| c.name == "ask")
                .unwrap()
                .ephemeral
        );

        // Third-party .wasm omitting `primary` with `text_encoder` before `model` promotes `model`
        // (not `text_encoder`), and untrusted `router_priority` is clamped to 0.
        let doc = serde_json::json!({
            "format": "cozy.package/1",
            "package": "acme/order-test",
            "release": "1.0.0",
            "functions": [{
                "name": "render",
                "tool": { "label": "Render", "named": "frame", "router_priority": 999999 },
                "request": { "fields": [{ "name": "prompt", "type": "str" }] },
                "result": { "fields": [{ "name": "image", "type": { "asset": "image" } }] },
                "models": [
                    { "parameter": "text_encoder", "path": "render.models.text_encoder", "default": "acme/te@1.0.0" },
                    { "parameter": "model", "path": "render.models.model", "default": "acme/dit@1.0.0" }
                ]
            }]
        });
        let iface = Interface::parse(&doc).expect("valid interface");
        let tools = tools_of("acme/order-test", "1.0.0", &iface, "Order Test");
        assert_eq!(tools.iter().map(|tool| tool.id.as_str()).collect::<Vec<_>>(), ["acme/order-test/render", "acme/order-test"]);
        assert_eq!(tools[0].router_priority, 0);
        let te = tools[0].models.iter().find(|m| m.slot == "text_encoder").unwrap();
        let dit = tools[0].models.iter().find(|m| m.slot == "model").unwrap();
        assert!(!te.primary, "text_encoder must not become primary merely by being listed first");
        assert!(dit.primary, "model slot must be selected as primary fallback");
    }
}

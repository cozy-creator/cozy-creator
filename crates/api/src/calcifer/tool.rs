//! A tool: a public function declared `@app.tool`, as `GET /v1/tools` lists it. What it makes comes from its result, and its box from its
//! struct's typed fields. Nothing here knows a model.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    choices,
    interface::{Callable, Constraints, Field, Interface, Snap, Struct, Type, When, Wire},
    names::shown,
};

/// The kinds of file a box can be.
pub const MEDIA: [&str; 3] = ["image", "video", "audio"];
/// The platform's words on any box, whatever made it: no tool's field goes by one.
pub const PLATFORM: [&str; 14] = ["tool", "approved", "description", "models", "lora", "text", "node_kind", "asset_type", "selected_version", "selected_version_id", "starred", "works_on_project", "enhanced", "rewriter"];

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
    /// Declared WIT contract version (`cozy:plugin@0.2.0`), when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wit_version: Option<String>,
    /// Unix epoch milliseconds when installed (for `source: "wasm"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub installed_at_ms: Option<u64>,
    /// Canvas tool IDs exposed by this package (`flux-2/image`, `acme/my-filter/apply`).
    pub tools: Vec<String>,
    /// Whether `DELETE /v1/packages/installed/{org}/{name}` may remove it (`false` for built-ins).
    pub removable: bool,
}

/// `GET /v1/packages/installed`: every built-in Strassen/LLM package and locally installed `.wasm` package.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct InstalledPackages {
    pub packages: Vec<InstalledPackage>,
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
    /// Optional WIT contract version (defaults to `cozy:plugin@0.2.0`).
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
    /// What a box names as its `tool`: `qwen-image-2/image`, `acme/sketchlab/draw`.
    pub id: String,
    pub package: String,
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
    /// What its box asks for, in its struct's order.
    pub fields: Vec<ToolField>,
    /// It takes a pickup, which Pick up from here fills: the frames one may land on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pickup: Option<Snap>,
    /// What a checkpoint dropped on its box goes on: the one model its function runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<ToolModel>,
    /// Every declared model slot, including the full paths of slots in child calls.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub models: Vec<ToolModel>,
    /// Optional native prompt rewriter / expander exposed by this tool.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native_rewriter: Option<ToolRewriter>,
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
    /// `Hidden()`: kept in API/CLI schema and validation, hidden from the Focus UI.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub hidden: bool,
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
}

/// An Edit's frame rate when its box sets none: what its points count in.
pub const EDIT_FPS: u64 = 24;
/// What an Edit's film may be: its rate, its shape (clean whole-number standard ratios) and its short edge. Unset, its shape and size
/// are its first clip's.
const EDIT_RATES: [u64; 6] = [EDIT_FPS, 25, 30, 48, 50, 60];
/// NTSC's rates, each kept exactly (24000/1001, 30000/1001, 60000/1001), and said as people say them.
const NTSC_RATES: [(f64, &str); 3] = [(24000.0 / 1001.0, "23.976"), (30000.0 / 1001.0, "29.97"), (60000.0 / 1001.0, "59.94")];
/// Clean whole-number standard ratios (video, TV, photo, social, ultrawide); the more common first, as a tie goes.
/// What a shape is said as: the page holds them as `calcifer.ts` `STANDARD_RATIOS`, written from this.
pub const STANDARD_RATIOS: [&str; 13] = ["16:9", "9:16", "1:1", "4:3", "3:4", "4:5", "5:4", "3:2", "2:3", "21:9", "9:21", "2:1", "1:2"];
const EDIT_SIZES: [&str; 4] = ["720p", "1080p", "1440p", "2160p"];
const FIRST_CLIP: &str = "Same as the first clip";

/// A choice of the Edit's: presets, as its cut reads any value it can (`Canvas::of`).
fn edit_choice(field: &str, label: &str, options: Vec<Value>, default: Option<Value>) -> ToolField {
    let unset = default.is_none();
    ToolField { field: field.to_owned(), ty: FieldType::Choice, label: label.to_owned(), default, auto: unset, presets: true, placeholder: unset.then(|| FIRST_CLIP.to_owned()), options: Some(options), ..ToolField::default() }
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
        name: "Video Timeline".to_owned(),
        label: "Video Timeline".to_owned(),
        package_title: "Cozy".to_owned(),
        makes: "video".to_owned(),
        description: "Put videos and stills together into one video, free, with no machine".to_owned(),
        local: false,
        installs: None,
        source: None,
        pickup: None,
        model: None,
        models: vec![],
        native_rewriter: None,
        fields: vec![
            ToolField { field: "timeline".to_owned(), ty: FieldType::Timeline, label: "Video Timeline".to_owned(), ..ToolField::default() },
            edit_rates(),
            edit_choice("aspect_ratio", "Aspect ratio", STANDARD_RATIOS.map(Value::from).to_vec(), None),
            edit_choice("resolution", "Resolution", EDIT_SIZES.map(Value::from).to_vec(), None),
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
        ..ToolField::default()
    }];
    match makes {
        "image" => {
            fields.push(ToolField {
                field: "aspect_ratio".to_owned(),
                ty: FieldType::Shape,
                label: "Aspect ratio".to_owned(),
                auto: true,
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
                ..ToolField::default()
            });
        }
        "video" => {
            fields.push(ToolField {
                field: "aspect_ratio".to_owned(),
                ty: FieldType::Shape,
                label: "Aspect ratio".to_owned(),
                auto: true,
                ..ToolField::default()
            });
            fields.push(ToolField {
                field: "duration".to_owned(),
                ty: FieldType::Number,
                label: "Duration".to_owned(),
                auto: true,
                min: Some(1.0),
                max: Some(20.0),
                step: Some(1.0),
                unit: Some("s".to_owned()),
                ..ToolField::default()
            });
        }
        "audio" => {
            fields.push(ToolField {
                field: "duration".to_owned(),
                ty: FieldType::Number,
                label: "Duration".to_owned(),
                auto: true,
                min: Some(1.0),
                max: Some(120.0),
                step: Some(1.0),
                unit: Some("s".to_owned()),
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
        pickup: None,
        model: None,
        models: vec![],
        native_rewriter: None,
        fields,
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
pub const INSTRUCTION_EDIT_UNSUPPORTED_REMEDY: &str = "Use an instruction-editing model such as Qwen-Image 2.1, Fibo-2, MiniMax H3 Image, or P-Image instead, or pass a reference with `<name>` or an explicit `image` / ControlNet `inpaint` input on SDXL.";

/// Whether `package_or_tool` supports instruction-based image editing (`<edit:name>` / `role: "edit"`).
/// Base SDXL checkpoints (including Pony, Illustrious, and NoobAI) do not support instruction-based
/// editing and only accept plain `<name>` references, explicit `image` img2img inputs, or ControlNet
/// `inpaint` masks.
pub fn supports_instruction_edit(package_or_tool: &str) -> bool {
    !canonical_package_name(package_or_tool).eq_ignore_ascii_case("sdxl")
}

/// Retired request options that are no longer exposed or accepted (pixel-preservation toggles
/// replaced by `<edit:name>` in the prompt, and the universal `face_identity` option replaced by
/// explicit `_/face-identity` calls in client workflow scripts).
pub fn retired_option_reason(package_or_tool: &str, field: &str) -> Option<String> {
    if field == "face_identity" {
        return Some(
            "The universal `face_identity` option has been removed. \
             Call `_/face-identity` (`extract_faces`, `refine_faces`, or `swap_face`) \
             explicitly in a client workflow script instead."
                .to_owned(),
        );
    }
    let pkg = canonical_package_name(package_or_tool);
    if matches!(
        pkg.to_ascii_lowercase().as_str(),
        "qwen-image-2"
            | "qwen_image_2"
            | "qwen-image2"
            | "qwen_image2"
            | "qwen-image-2-turbo"
            | "qwen_image_2_turbo"
    ) {
        if field == "keep_unchanged" {
            return Some(
                "The `keep_unchanged` option is no longer needed on Qwen-Image 2.1. \
                 Use `<edit:name>` in your prompt to edit an image in place with automatic detail \
                 preservation, or `<name>` to use it as a reference."
                    .to_owned(),
            );
        }
        if field == "transparent" {
            return Some(
                "The `transparent` toggle has been removed; use `_/birefnet/remove_background` for transparent cutouts."
                    .to_owned(),
            );
        }
    }
    if matches!(
        pkg.to_ascii_lowercase().as_str(),
        "ideogram-4-6" | "ideogram-4.6" | "ideogram_4_6"
    ) && matches!(field, "snapback" | "diff_snapback")
    {
        return Some(format!(
            "The `{field}` option is no longer needed on Ideogram 4.6. \
             Use `<edit:name>` in your prompt to edit an image in place with automatic detail \
             preservation, or `<name>` to use it as a reference."
        ));
    }
    None
}

/// Actionable remedy paired with [`retired_option_reason`] for a retired request field.
pub fn retired_option_remedy(field: &str) -> &'static str {
    match field {
        "face_identity" => {
            "Remove `face_identity` and call `_/face-identity` (`extract_faces`, `refine_faces`, or `swap_face`) explicitly in a client workflow script."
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
/// schema across Calcifer, Engine, and `cozy-runtime` (`Owner decision 2026-12-22 / cr-455`).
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
    callables.filter_map(|callable| tool_of(package, release, interface, callable, summary)).collect()
}

fn tool_of(package: &str, release: &str, interface: &Interface, callable: &Callable, summary: &str) -> Option<Tool> {
    let declared = callable.tool.as_ref()?;
    let makes = makes(callable)?;
    let package = shown(package);
    let default = |field: &Field| callable.invocable.defaults.get(&format!("request/{}", field.name)).cloned().or_else(|| field.default.clone());
    let fields: Vec<ToolField> = callable
        .request
        .fields
        .iter()
        .filter(|field| !PLATFORM.contains(&field.name.as_str()) && retired_option_reason(&package, &field.name).is_none())
        .filter_map(|field| field_of(field, default(field)))
        .collect();
    let called = interface.call_slots(callable);
    let mut seen = std::collections::BTreeSet::new();
    let models: Vec<ToolModel> = callable.models.iter().map(|slot| (&slot.param, slot))
        .chain(called.iter().map(|slot| (&slot.path, *slot)))
        .filter(|(key, _)| seen.insert((*key).clone()))
        .map(|(key, slot)| model_slot(key, slot)).collect();
    let package_title = title(&package, summary);
    let native_rewriter =
        native_rewriter_for_callable(&package, &package_title, interface, callable, &models);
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
        fields,
        pickup: pickup(&callable.request),
        model: choices::main_model(&callable.models, &called).map(|slot| model_slot(&slot.param, slot)),
        models,
        native_rewriter,
    })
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

/// Declarative single source of truth for whether a tool callable is eligible for automatic
/// prompt enhancement (Owner decision 2026-12-18, `cl-1425` / `cl-1428`).
///
/// Eligible tools are generative image/video/audio callables that declare a prompt-bearing field
/// (`Type::Prompt(_)` or primary `prompt`). Utility/helper callables
/// (`quantize`, `upscale`, `think`, `retake`, `cozy/*`, VLM `ask`/`caption`/`write`, background
/// removers, face extractors) are excluded so they never run through prompt enhancement.
pub fn callable_enhancement_eligible(
    package: &str,
    callable_name: &str,
    has_prompt_field: bool,
) -> bool {
    if !has_prompt_field {
        return false;
    }
    let pkg = canonical_package_name(package).to_ascii_lowercase();
    let func = callable_name.trim().to_ascii_lowercase();
    if pkg.is_empty() || pkg == "cozy" || pkg == "auto" {
        return false;
    }
    // Never recursively enhance VLM/LLM packages or utility/non-generative packages.
    if matches!(
        pkg.as_str(),
        "qwen3"
            | "qwen3.5"
            | "qwen3.6"
            | "qwen4"
            | "gemma"
            | "gemma-3"
            | "gemma-4"
            | "birefnet"
            | "rmbg"
            | "rmbg-3"
            | "face-identity"
            | "realesrgan"
            | "seedvr2"
            | "upscaler"
            | "upscale-models"
            | "relayvsr"
            | "orbit"
    ) {
        return false;
    }
    // Exclude non-generative or pure utility entrypoints.
    if matches!(
        func.as_str(),
        "quantize"
            | "think"
            | "ask"
            | "caption"
            | "write"
            | "upscale"
            | "retake"
            | "segment"
            | "fl2va_segment"
            | "encode"
            | "decode"
            | "detect"
            | "extract"
    ) {
        return false;
    }
    true
}

/// Whether `tool` is eligible for automatic prompt enhancement (native enhancer or Qwen-4 fallback).
pub fn enhancement_eligible(tool: &Tool) -> bool {
    if tool.local || is_auto(&tool.id) {
        return false;
    }
    let has_prompt = tool.fields.iter().any(|f| {
        f.field != "negative_prompt"
            && (matches!(f.ty, FieldType::Prompt) || f.field == "prompt")
    });
    if !has_prompt {
        return false;
    }
    let trimmed = tool.id.trim();
    let without_ver = trimmed.split('@').next().unwrap_or(trimmed);
    let without_scope = without_ver
        .strip_prefix("_/")
        .or_else(|| without_ver.strip_prefix("local/"))
        .unwrap_or(without_ver);
    let (pkg, func) = without_scope
        .split_once('/')
        .unwrap_or((without_scope, ""));
    callable_enhancement_eligible(pkg, func, true)
}

fn model_slot(key: &str, slot: &crate::interface::Slot) -> ToolModel {
    ToolModel {
        slot: key.to_owned(),
        default: slot.default.clone(),
        family: None,
        kind: None,
        class: (!slot.class.is_empty()).then(|| slot.class.clone()),
        weights: slot.weights,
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
        required: field.wire == Wire::Required,
        default: default.filter(|value| !value.is_null()),
        auto: field.ty.optional(),
        placeholder: text("placeholder"),
        advanced: extra("advanced").and_then(Value::as_bool) == Some(true),
        hidden: extra("hidden").and_then(Value::as_bool) == Some(true),
        when: field.when(),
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
        assert_eq!(tools.len(), 1);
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
        assert!(vid.fields.iter().any(|f| f.field == "duration"));
        assert!(!vid.fields.iter().any(|f| f.field == "megapixels"));

        let aud = auto_tool("audio");
        assert_eq!(aud.id, AUTO);
        assert_eq!(aud.makes, "audio");
        assert!(aud.fields.iter().any(|f| f.field == "duration"));
        assert!(!aud.fields.iter().any(|f| f.field == "aspect_ratio"));
    }

    #[test]
    fn native_rewriter_metadata_derives_declaratively_from_builtin_manifests() {
        for (tool_id, expected_label, expected_slot) in [
            ("minimax-h3-image/generate", "MiniMax-H3-Image PE", "expander"),
            ("fibo-2/image", "Fibo-2 VLM", "upsampler"),
            ("qwen-image-2/image", "Qwen-Image 2.1 Enhancer", "expander_t2i"),
            ("flux.3-klein/image", "FLUX.3 Klein Upsampler", "expander"),
            ("p-h3-image/generate", "P-H3-Image Upsampler", "expander"),
            ("ideogram-4-6/image", "Ideogram 4.6 Magic Prompt", "magic_prompt_lora"),
            ("ltx-2.5/generate", "LTX-2.5 Gemma-4 Upsampler", "expander"),
            ("kandinsky-6/generate", "Kandinsky 6.0 Expander", "text_encoder"),
            ("hunyuan-image-3/image", "HunyuanImage 3.0 Think", "model"),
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
            "sdxl/image",
            "anima/image",
            "flux-2/image",
            "qwen-image-2/upscale",
            "flux.3-klein/upscale",
            "ltx-2.5/retake",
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
}

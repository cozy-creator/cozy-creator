//! A package's manifest (`cozy.package/1`), as the Runtime describes it: the one place
//! every Rust reader spells its paths. Each accessor is tolerant: a member absent, null or of
//! another shape reads as absent, so no reader refuses a member it does not use.
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value};

pub use crate::custom_kernels::{
    CustomKernelBundle, CustomKernelFormat, CustomKernelFunctionSignature, CustomKernelParamType,
    WasmTrustTier,
};
pub use crate::package_manifest::{
    LabelRule, ModuleArtifact, PackageKind, PackageManifest, PromptProfile, PromptProfileSet,
    PromptSpec,
};

/// The member that lists the entrypoints/functions, for a reader that rewrites the document.
pub const ENTRYPOINTS: &str = "entrypoints";

/// Canonical `cozy.package/1` functions key.
pub const FUNCTIONS: &str = "functions";

/// Its format, `cozy.package/<n>` or `cozy.package.interface/<n>`; empty when it names none.
pub fn format(document: &Value) -> &str {
    document["format"]
        .as_str()
        .or_else(|| document["schema"].as_str())
        .unwrap_or_default()
}

/// First-party model family declared on a `cozy.package/1` manifest.
pub fn family(document: &Value) -> Option<&str> {
    document["family"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

/// Minimum compatible `cozy` SemVer requirement declared on a `cozy.package/1` manifest.
pub fn cozy_req(document: &Value) -> Option<&str> {
    document["cozy"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

/// What `document`'s package says it needs of cozy that this one isn't, in words (`package_manifest::lacked_cozy`).
pub fn lacked_cozy(document: &Value) -> Option<String> {
    crate::package_manifest::lacked_cozy(cozy_req(document)?, crate::release())
}

/// Why `package`'s `release`, which lacks `cozy` in words, isn't installed here.
pub fn uninstallable(package: &str, release: &str, cozy: &str) -> String {
    format!("{} {release} needs {cozy}, and this is Cozy {}, so it isn't installed", package.trim_start_matches("_/"), crate::release())
}

/// The application label for an already selected executor. A package can use another
/// name for an existing native implementation without becoming a built-in package.
pub fn application(document: &Value) -> Option<&str> {
    let canonical = document["format"] == crate::package_manifest::FORMAT;
    let legacy = document["application"].as_str().map(str::trim).filter(|s| !s.is_empty());
    if canonical && legacy.is_some() {
        return None;
    }
    if !document["module"].is_null() {
        return (document["module"].is_object() && document["family"].is_null()).then_some("wasm:app");
    }
    if legacy.is_some() {
        return legacy;
    }
    let package = document["package"].as_str()?;
    if let Some(builtin) = crate::builtins::find(package) {
        if canonical && !document["family"].is_null() && document["family"] != builtin.spec.family_name() {
            return None;
        }
        return Some(builtin.application);
    }
    if !canonical || crate::model_ref::ModelId::parse(package).ok()?.to_string() != package {
        return None;
    }
    renamed_native_application(document)
}

/// Require an unambiguous embedded Strassen implementation. Never guess between
/// shared families (H3 / Orbit, LLMs), or reinterpret a module as native code.
fn renamed_native_application(document: &Value) -> Option<&'static str> {
    let family = document["family"].as_str()?;
    let mut candidates = crate::builtins::all().iter().filter(|b| b.model_family == Some(family));
    let builtin = candidates.next()?;
    if candidates.next().is_some() {
        return None;
    }
    PackageManifest::validate_for_publish(document).ok()?;
    let parsed = Interface::parse(document).ok()?;
    if parsed.callables.is_empty() || !parsed.unavailable.is_empty() {
        return None;
    }
    let template = builtin.interface_value();
    let supported = Interface::parse(&template).ok()?;
    for function in &parsed.callables {
        let native = supported.callables.iter().find(|c| c.name == function.name)?;
        let spec = builtin.spec.entrypoint(&function.name)?;
        let declared = entrypoint(document, &function.name)?;
        if (native.internal && !function.internal)
            || (function.accelerator == Some(false) && native.accelerator != Some(false))
            || declared.get("module").is_some_and(|m| m.as_str() != spec.module)
            || declared.get("export").is_some_and(|e| e != spec.export.unwrap_or(spec.name))
            || spec.fields.iter().any(|f| f.required && function.field(f.name).is_none())
        {
            return None;
        }
        for field in &function.request.fields {
            if native.field(&field.name)?.ty != field.ty {
                return None;
            }
        }
        let direct = spec.slots.unwrap_or(builtin.spec.slots);
        // Engine moves a composed CPU parent to the GPU and appends its children's slots.
        // Only accept a common set of identical, same-package native declarations.
        let promoted = if native.accelerator == Some(false)
            && function.accelerator != Some(false)
            && !spec.calls.is_empty()
        {
            let shared = spec.calls.first()?.models;
            if shared.is_empty()
                || declared["calls"] != entrypoint(&template, &function.name)?["calls"]
                || spec.calls.iter().any(|call| {
                    call.accelerator == Some(false) || !builtin.spec.matches_id(call.package) || call.models != shared
                })
            {
                return None;
            }
            shared
        } else {
            &[]
        };
        let declared_slot = |name: &str| function.models.iter().any(|slot| slot.param == name);
        if direct.iter().chain(promoted).any(|s| s.required && !declared_slot(s.name)) {
            return None;
        }
        // An image tool can expose two mutually exclusive checkpoints, both on demand.
        let mut alternatives = direct.iter().filter(|s| s.needs.is_some() && s.primary_transformer_component().is_some());
        if alternatives.clone().count() > 1 && !alternatives.any(|s| declared_slot(s.name)) {
            return None;
        }
        for (slot, raw) in function.models.iter().zip(models(declared)) {
            let expected = if let Some(own) = direct.iter().find(|s| s.name == slot.param) {
                own
            } else {
                let child = promoted.iter().find(|s| s.name == slot.param)?;
                if slot.components != child.components || !matches_child_sources(native, slot, raw) {
                    return None;
                }
                child
            };
            if slot.class != expected.class.unwrap_or(expected.kind.as_str())
                || slot.weights != expected.weights
                || (slot.on_demand && expected.required)
                || !compatible_projection(expected, slot, raw)
            {
                return None;
            }
        }
    }
    Some(builtin.application)
}

fn matches_child_sources(native: &Callable, slot: &Slot, raw: &Value) -> bool {
    let paths = native.calls.iter().flat_map(|c| &c.models)
        .filter(|m| m.param == slot.param).map(|m| m.path.as_str());
    let matches = |value: &Value| paths.clone().any(|path| value == path);
    matches(&raw["source_path"]) && raw.get("source_paths").is_none_or(|sources| {
        sources.as_array().is_some_and(|list| list.iter().all(matches))
    })
}

fn compatible_projection(native: &cozy_plugin_spec::SlotSpec, slot: &Slot, raw: &Value) -> bool {
    // Engine fetches the whole checkpoint for []. A missing or null list uses component_use.
    if native.weights || raw["components"].as_array().is_some_and(Vec::is_empty) {
        return true;
    }
    let selected = slot.fetched_components();
    if selected.is_empty() {
        return true;
    }
    let contains = |key: &str| selected.iter().any(|name| name == key);
    // Keep adapter, auxiliary and conversion slots outside the primary network check.
    if (native.required || native.needs.is_some())
        && native.component_use.iter().any(|(role, _)| {
            matches!(*role, "denoise" | "paint" | "think" | "render" | "generate")
        })
        && native.primary_transformer_component().is_some_and(|key| !contains(key))
    {
        return false;
    }
    // Some native denoisers additionally consume connectors or VAEs from this slot.
    !native.required || native.component_use.iter().filter(|(method, _)| *method == "denoise")
        .all(|(_, components)| components.iter().all(|key| !native.components.contains(key) || contains(key)))
}

/// Every entrypoint/function it declares, in its order (reads `functions` in `cozy.package/1` or `entrypoints`).
pub fn entrypoints(document: &Value) -> impl Iterator<Item = &Value> {
    let arr = document
        .get(FUNCTIONS)
        .and_then(Value::as_array)
        .or_else(|| document.get(ENTRYPOINTS).and_then(Value::as_array));
    arr.into_iter().flatten()
}

/// The entrypoint named `name`.
pub fn entrypoint<'a>(document: &'a Value, name: &str) -> Option<&'a Value> {
    entrypoints(document).find(|entry| self::name(entry) == Some(name))
}

/// Parse optional declarative [`cozy_plugin_spec::EntrypointCapabilities`] from a `cozy.package/1`
/// function JSON object (`entry["capabilities"]`, `cl-1499`).
pub fn function_capabilities(
    entry: &Value,
) -> Option<cozy_plugin_spec::EntrypointCapabilities> {
    let raw = entry.get("capabilities")?;
    cozy_plugin_spec::EntrypointCapabilities::from_json(
        raw,
        cozy_plugin_spec::EntrypointCapabilities::DEFAULT,
    )
}

/// `name`'s request contract (`cozy run … --describe --json`), with `accelerator: false` for a CPU
/// function: a release's card and local code's interface answer the same.
pub fn request(document: &Value, name: &str) -> Value {
    let Some(entry) = entrypoint(document, name) else {
        return Value::Null;
    };
    let Ok(entry) = normalized_function(entry) else { return Value::Null };
    let mut request = entry["request"].clone();
    if entry["accelerator"] == Value::Bool(false) {
        request["accelerator"] = Value::Bool(false);
    }
    request
}

/// Whether the package declares (or fails closed toward) custom GPU kernels
/// (`.fatbin` / `.cubin` / `.ptx` / `.metallib`) that require process-isolated execution
/// (`cozy __cozy_wasm_gpu_worker`, `#4591`).
///
/// Fails closed: any non-false / wrong-typed `uses_custom_gpu_kernels` OR any non-null,
/// non-empty (including malformed or wrong-typed) `custom_kernel_bundles` returns `true` so
/// isolation can never be bypassed via malformed manifest fields.
pub fn uses_custom_gpu_kernels(document: &Value) -> bool {
    let flag_triggers = match document.get("uses_custom_gpu_kernels") {
        None | Some(Value::Null) | Some(Value::Bool(false)) => false,
        Some(_) => true,
    };
    let bundles_trigger = match document.get("kernels").or_else(|| document.get("custom_kernel_bundles")) {
        None | Some(Value::Null) => false,
        Some(Value::Array(items)) => !items.is_empty(),
        Some(_) => true,
    };
    flag_triggers || bundles_trigger
}

/// Strictly parse top-level `kernels` / `custom_kernel_bundles`, failing closed on wrong-typed fields or
/// malformed bundle entries (never silently dropping invalid entries).
pub fn parse_custom_kernel_bundles(document: &Value) -> Result<Vec<CustomKernelBundle>, String> {
    match document.get("kernels").or_else(|| document.get("custom_kernel_bundles")) {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(items)) => items
            .iter()
            .enumerate()
            .map(|(idx, raw)| {
                CustomKernelBundle::deserialize(raw)
                    .map_err(|err| format!("invalid kernels[{idx}]: {err}"))
            })
            .collect(),
        Some(_) => Err("kernels must be a JSON array".into()),
    }
}

/// Any valid custom GPU kernel bundles declared at the top level of the package interface.
pub fn custom_kernel_bundles(document: &Value) -> Vec<CustomKernelBundle> {
    parse_custom_kernel_bundles(document).unwrap_or_default()
}

/// Its declared quantize recipes.
pub(crate) fn recipes(document: &Value) -> impl Iterator<Item = &Value> {
    document["recipes"].as_array().into_iter().flatten()
}

/// An entrypoint's name.
pub fn name(entry: &Value) -> Option<&str> {
    entry["name"].as_str()
}

/// Whether it is internal: callable by the package's own code, never offered to people.
pub fn internal(entry: &Value) -> bool {
    entry["internal"].as_bool() == Some(true)
}

/// Whether it publishes media while it runs (`Outputs.publish`).
pub fn publishes(entry: &Value) -> bool {
    entry["publishes"].as_bool() == Some(true)
}

/// Its model slots (`<entrypoint>.models.<param>`).
pub fn models(entry: &Value) -> &[Value] {
    entry["models"].as_array().map(Vec::as_slice).unwrap_or_default()
}

/// Canonical read view for a function, shared by package validation, description and runtime.
/// Keep the signed document and all extension fields intact. Borrow already normalized entries.
pub fn normalized_function(entry: &Value) -> Result<Cow<'_, Value>, String> {
    let function = name(entry).unwrap_or_default();
    let invalid = |detail: &str| format!("function {function:?}: {detail}");
    let mut view = Cow::Borrowed(entry);
    if !entry["request"].is_null() && !entry["request"].is_object() {
        return Err(invalid("request must be an object"));
    }
    let nested = &entry["request"]["fields"];
    let flat = &entry["fields"];
    if !flat.is_null() {
        if !nested.is_null() && flat != nested {
            return Err(invalid("fields and request.fields disagree"));
        }
        if let Some(fields) = view.to_mut().as_object_mut().and_then(|object| object.remove("fields")) {
            view.to_mut()["request"]["fields"] = fields;
        }
    }
    let fields = &view["request"]["fields"];
    if !fields.is_null() {
        let fields = fields.as_array().ok_or_else(|| invalid("request.fields must be an array"))?;
        let mut names = BTreeSet::new();
        for field in fields {
            let name = field["name"].as_str().filter(|n| !n.trim().is_empty())
                .ok_or_else(|| invalid("missing field name"))?;
            if !names.insert(name) {
                return Err(invalid(&format!("duplicate field {name:?}")));
            }
        }
    }
    let calls = entry["calls"].as_array().into_iter().flatten().enumerate()
        .map(|(i, call)| (Some(i), call, call["function"].as_str().unwrap_or_default()));
    for (index, scope, owner) in std::iter::once((None, entry, function)).chain(calls) {
        if !scope["models"].is_null() && !scope["models"].is_array() {
            return Err(invalid("models must be an array"));
        }
        let mut seen = BTreeSet::new();
        for (i, slot) in models(scope).iter().enumerate() {
            let (path, param) = checked_slot(owner, slot).map_err(|e| invalid(&e))?;
            if !seen.insert(param) {
                return Err(invalid(&format!("duplicate model slot {path:?}")));
            }
            if slot["slot"] == param && slot["path"] == path.as_ref() && slot.get("param").is_none() {
                continue;
            }
            let scope = match index {
                Some(i) => &mut view.to_mut()["calls"][i],
                None => view.to_mut(),
            };
            let slot = &mut scope["models"][i];
            slot["slot"] = Value::String(param.to_owned());
            slot["path"] = Value::String(path.into_owned());
            if let Some(slot) = slot.as_object_mut() {
                slot.remove("param");
            }
        }
    }
    Ok(view)
}

/// Canonicalize an owned working copy before Engine promotes child slots.
pub fn normalize_functions(document: &mut Value) -> Result<(), String> {
    let key = if document[FUNCTIONS].is_array() { FUNCTIONS } else { ENTRYPOINTS };
    if let Some(functions) = document.get_mut(key).and_then(Value::as_array_mut) {
        for function in functions {
            if let Cow::Owned(normalized) = normalized_function(function)? {
                *function = normalized;
            }
        }
    }
    Ok(())
}

fn slot_names(slot: &Value) -> Result<(Option<&str>, &str), String> {
    let string = |key: &str| match slot.get(key) {
        Some(Value::String(value)) if value.is_empty() => Ok(None),
        Some(Value::String(value)) if value.trim() == value => Ok(Some(value.as_str())),
        None | Some(Value::Null) => Ok(None),
        _ => Err(format!("invalid model slot {key}")),
    };
    let path = string("path")?;
    let short = string("slot")?;
    let legacy = string("param")?;
    if let (Some(a), Some(b)) = (short, legacy) && a != b {
        return Err(format!("model slot {a:?} disagrees with param {b:?}"));
    }
    let short = short.or(legacy);
    let param = match path {
        Some(p) => {
            let (_, param) = p.split_once(".models.").filter(|(owner, _)| !owner.is_empty())
                .ok_or_else(|| format!("invalid model path {p:?}"))?;
            if let Some(short) = short && short != param {
                return Err(format!("model slot {short:?} disagrees with path {p:?}"));
            }
            param
        }
        None => short.ok_or("missing model slot or path")?,
    };
    if param.is_empty() || param.contains('.') || param.trim() != param {
        return Err(format!("invalid model slot parameter {param:?}"));
    }
    Ok((path, param))
}

fn checked_slot<'a>(function: &str, slot: &'a Value) -> Result<(Cow<'a, str>, &'a str), String> {
    let (path, param) = slot_names(slot)?;
    match path {
        Some(p) if p.split_once(".models.").is_some_and(|(owner, _)| owner == function) => Ok((Cow::Borrowed(p), param)),
        Some(p) => Err(format!("model path {p:?} does not belong to {function:?}")),
        None if function.is_empty() => Err("a short model slot needs a function name".to_owned()),
        None => Ok((Cow::Owned(format!("{function}.models.{param}")), param)),
    }
}

/// Resolve a slot against its owning function before comparison, lookup or binding.
pub fn full_slot_path<'a>(function: &str, slot: &'a Value) -> Result<Cow<'a, str>, String> {
    checked_slot(function, slot).map(|(path, _)| path)
}

/// The spelling on the wire. Use [`full_slot_path`] for binding with an owning function.
pub fn slot_path(slot: &Value) -> Option<&str> {
    slot_names(slot).ok().map(|(path, name)| path.unwrap_or(name))
}

/// A model slot's parameter name, whether written as `path: "<fn>.models.<param>"` or `slot: "<param>"`.
pub fn slot_param(slot: &Value) -> Option<&str> {
    slot_names(slot).ok().map(|(_, name)| name)
}

/// What a native parent calls the slot `param` of its child `function` when another child's slot has that name already.
pub fn child_param(function: &str, param: &str) -> String {
    let function: String = function.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
    format!("{function}_{param}")
}

/// Whether it never opens a GPU (`accelerator: false`).
pub fn cpu(entry: &Value) -> bool {
    entry["accelerator"].as_bool() == Some(false)
}

/// Declarative functional role of a callable / canvas tool in `cozy.package/1`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum ToolRole {
    /// Primary generative model / creator (default when omitted).
    #[default]
    Generate,
    /// In-place editor / plate editor tool.
    Edit,
    /// Resolution upscaler / super-resolution post-processor.
    Upscale,
    /// Background removal / alpha matting post-processor.
    RemoveBackground,
    /// Face extraction / refinement / identity-swap utility.
    Face,
    /// Specialized 360-degree orbit / turntable post-processor.
    Orbit,
    /// General post-processor excluded from Auto unless requested.
    PostProcess,
    /// Quantization, thinking, or non-generative helper utility.
    Utility,
    /// Language / vision-language model (never recursively prompt-enhanced).
    Llm,
}

impl ToolRole {
    /// Whether this role is the default (`Generate`), for `skip_serializing_if`.
    pub fn is_default(&self) -> bool {
        *self == Self::Generate
    }
}

impl From<cozy_plugin_spec::ToolRole> for ToolRole {
    fn from(role: cozy_plugin_spec::ToolRole) -> Self {
        match role {
            cozy_plugin_spec::ToolRole::Generate => Self::Generate,
            cozy_plugin_spec::ToolRole::Edit => Self::Edit,
            cozy_plugin_spec::ToolRole::Upscale => Self::Upscale,
            cozy_plugin_spec::ToolRole::RemoveBackground => Self::RemoveBackground,
            cozy_plugin_spec::ToolRole::Face => Self::Face,
            cozy_plugin_spec::ToolRole::Orbit => Self::Orbit,
            cozy_plugin_spec::ToolRole::PostProcess => Self::PostProcess,
            cozy_plugin_spec::ToolRole::Utility => Self::Utility,
            cozy_plugin_spec::ToolRole::Llm => Self::Llm,
        }
    }
}

/// One declared model slot: `<callable>.models.<param>`.
#[derive(Clone, Debug, Deserialize)]
pub struct Slot {
    #[serde(default, deserialize_with = "or_default")]
    pub path: String,
    #[serde(default, alias = "slot", deserialize_with = "or_default")]
    pub param: String,
    #[serde(default, deserialize_with = "or_default")]
    pub class: String,
    /// A `Weights[M]` argument: the raw checkpoint, read and never constructed.
    #[serde(default, deserialize_with = "or_default")]
    pub weights: bool,
    /// The release a run that names none loads: `[org/]model@release`.
    #[serde(default, deserialize_with = "or_default")]
    pub default: Option<String>,
    /// The lane its default loads in; absent: the Hub's pick for the machine.
    #[serde(default, deserialize_with = "or_default")]
    pub lane: Option<String>,
    /// `decode` for an LM token loop; absent is compute.
    #[serde(default, deserialize_with = "or_default")]
    pub phase: Option<String>,
    /// Built, and its weights fetched, when the function first reads it.
    #[serde(default, deserialize_with = "or_default")]
    pub on_demand: bool,
    /// The components of its checkpoint the function fetches; none: every one its class uses.
    #[serde(default, deserialize_with = "or_default")]
    pub components: Vec<String>,
    /// The components each of its class's methods uses: what's fetched when it declares none.
    #[serde(default, deserialize_with = "or_default")]
    pub component_use: BTreeMap<String, Vec<String>>,
    /// The components of it that take LoRAs (its class's `Serving(loras=...)` that it fetches, cl-1241): where a LoRA naming
    /// no slot binds. Empty: it takes none. Absent: an interface written before the field.
    #[serde(default)]
    pub loras: Option<Vec<String>>,
    /// Optional human-readable label for Canvas `ModelPicker`.
    #[serde(default, deserialize_with = "or_default")]
    pub label: Option<String>,
    /// Marks a main model, the one `--lane` names (`choices::main_slots`), for Canvas `ModelPicker` and Auto routing too.
    #[serde(default, deserialize_with = "or_default")]
    pub primary: Option<bool>,
    /// Hide this slot from the Canvas `ModelPicker` UI.
    #[serde(default, deserialize_with = "or_default")]
    pub hidden: bool,
    /// Checkpoint / LoRA identities (`org/name`) incompatible with this slot in Canvas UI.
    #[serde(default, deserialize_with = "or_default")]
    pub incompatible_models: Vec<String>,
    /// Declarative visibility predicate for Canvas `ModelPicker` (e.g. `"has_image_refs"`, `"!has_image_refs"`).
    #[serde(default, deserialize_with = "or_default")]
    pub visible_when: Option<String>,
    /// Optional CEL boolean expression over `request` guarding whether this slot is needed (`cl-1103`).
    #[serde(default, deserialize_with = "or_default")]
    pub needs: Option<String>,
}

impl Slot {
    /// The components of its checkpoint a machine fetches for it, as Engine binds it: those declared, else every one its class's
    /// methods use. None: its checkpoint whole.
    pub fn fetched_components(&self) -> Vec<String> {
        match self.components.is_empty() {
            false => self.components.clone(),
            true => self.component_use.values().flatten().cloned().collect::<std::collections::BTreeSet<_>>().into_iter().collect(),
        }
    }

    /// A declared slot, its parameter read from its path; why when it is not
    /// `<callable>.models.<param>`.
    pub fn read(raw: &Value) -> Result<Self, String> {
        let (_, param) = slot_names(raw)?;
        let mut slot = Self::deserialize(raw).map_err(|e| e.to_string())?;
        slot.param = param.to_string();
        Ok(slot)
    }
}

/// A member written as `null` reads as absent: a Go writer spells an empty list that way.
pub(crate) fn or_default<'de, D: Deserializer<'de>, T: Default + Deserialize<'de>>(d: D) -> Result<T, D::Error> {
    Option::<T>::deserialize(d).map(Option::unwrap_or_default)
}

/// Canonical `cozy.package/1` flat function declaration (`module`, `export`, `memoize`, …).
///
/// Legacy nested `invocable` blocks were retired (`PackageManifest::validate_for_publish` rejects
/// `"invocable"`), so this accessor reads flat metadata directly on `entry`.
pub fn invocable(entry: &Value) -> &Value {
    entry
}

/// Its Files parameter (`assets`), which a caller fills through `call(..., assets=...)`.
pub fn files_parameter(entry: &Value) -> Option<&str> {
    entry["assets"]["parameter"].as_str()
}

/// The module and export its callable is invoked by.
pub fn callable(entry: &Value) -> Option<(&str, &str)> {
    let inv = invocable(entry);
    let module = inv["module"].as_str()?;
    let export = inv["export"].as_str().or_else(|| entry["name"].as_str())?;
    Some((module, export))
}

/// Whether its callable is memoized (`memoize=True`): its result is reusable for the same request.
pub fn memoized(entry: &Value) -> bool {
    invocable(entry)["memoize"].as_bool() == Some(true)
}

/// Its result schema.
pub fn result(entry: &Value) -> Option<&Value> {
    entry.get("result")
}

/// Whether its result holds a video.
pub fn makes_video(entry: &Value) -> bool {
    let fields = result(entry).and_then(|result| result["fields"].as_array());
    fields.into_iter().flatten().any(|field| Type::read(&field["type"]).media().is_some_and(|(kind, _)| kind == "video"))
}

/// Its weights outputs: each output's id and the most new bytes it may write, when declared.
pub fn weights_outputs(entry: &Value) -> impl Iterator<Item = (&str, Option<u64>)> {
    entry["weights_outputs"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|row| Some((row["output_id"].as_str()?, row["max_bytes"].as_u64())))
}

// A package's interface as the Hub's release card carries it, parsed once into typed records. A callable this
// build cannot read is unavailable alone, with why; the rest of the package still runs. Members it does not
// know are ignored, so newer Runtimes' cards load.

/// A package's parsed interface: its callables, those this build cannot read, its quantize recipes,
/// and whether it declares custom GPU kernels requiring isolated child-process execution.
#[derive(Debug, Default)]
pub struct Interface {
    pub callables: Vec<Callable>,
    /// Callables this build cannot read, and why.
    pub unavailable: Vec<(String, String)>,
    /// The package's declared quantize recipes, which its `quantize` runs.
    pub recipes: Vec<Recipe>,
    /// Whether this package bundles custom `.fatbin` / `.ptx` / `.metallib` GPU kernels (`#4591`).
    pub uses_custom_gpu_kernels: bool,
    /// Declared custom GPU kernel bundles for this package.
    pub custom_kernel_bundles: Vec<CustomKernelBundle>,
    /// Declared builtin model family (`cozy.package/1`), if this is a first-party manifest-only package.
    pub family: Option<String>,
    /// Declared minimum compatible `cozy` SemVer requirement (`cozy.package/1`).
    pub cozy: Option<String>,
    /// Declared `.wasm` module artifact (`cozy.package/1`), if this package ships a WebAssembly component.
    pub module: Option<ModuleArtifact>,
    /// Named prompting profile sets keyed by set name -> dialect (`xs-251`).
    pub prompting: BTreeMap<String, PromptProfileSet>,
    /// Plain-text Markdown prompting style guide (`PROMPT_GUIDE.md`, `cl-1454`); TensorHub release
    /// cards may override the built-in guide via `prompt_guide`.
    pub prompt_guide: Option<String>,
    /// Package-wide retired fields that fail loudly before warn-and-drop (Owner Rule #2).
    pub retired_fields: BTreeMap<String, String>,
}

/// The entrypoint a package with recipes runs them through (`cozy model quantize`).
pub const RECIPES: &str = "quantize";
/// One declared recipe: the lane it writes and the model it reads.
#[derive(Debug, Deserialize)]
pub struct Recipe {
    /// Older package cards can declare unnamed recipes. Only named recipes can be pinned.
    #[serde(default, deserialize_with = "or_default")]
    pub name: String,
    pub lane: String,
    pub model: RecipeModel,
}

/// The model a recipe reads: its class and the components it reads, by use.
#[derive(Debug, Deserialize)]
pub struct RecipeModel {
    pub class: String,
    #[serde(default, deserialize_with = "or_default")]
    pub component_use: BTreeMap<String, Vec<String>>,
}

impl Recipe {
    /// The `cozy model quantize` flag that runs it.
    pub fn flag(&self) -> String {
        format!("--lane {}", self.lane)
    }

    /// Whether a checkpoint holding `components` holds every component its model reads.
    pub fn reads(&self, components: &[String]) -> bool {
        self.model.component_use.values().flatten().all(|need| components.contains(need))
    }
}

/// One function of the interface: its models, request and result types, outputs and how it runs.
#[derive(Debug, Deserialize)]
pub struct Callable {
    pub name: String,
    /// Its docstring's first paragraph; empty in an interface written before Runtime had it.
    #[serde(default, deserialize_with = "text")]
    pub description: String,
    #[serde(default, deserialize_with = "or_default")]
    pub internal: bool,
    #[serde(default, deserialize_with = "or_default")]
    pub models: Vec<Slot>,
    #[serde(default, deserialize_with = "or_default")]
    pub request: Struct,
    /// Legacy flat input. `Interface::parse` normalizes this into `request.fields` before decoding.
    #[serde(default, deserialize_with = "or_default")]
    pub fields: Vec<Field>,
    #[serde(default, deserialize_with = "or_default")]
    pub result: Struct,
    #[serde(default, deserialize_with = "or_default")]
    pub weights_outputs: Vec<WeightsOutput>,
    #[serde(default, deserialize_with = "or_default")]
    pub assets: Option<AssetsSlot>,
    /// Written only as false: the function never opens a GPU.
    #[serde(default, deserialize_with = "or_default")]
    pub accelerator: Option<bool>,
    #[serde(default, deserialize_with = "or_default")]
    pub invocable: Invocable,
    /// `@app.tool`: it's a box. None: it's a function only `cozy run` and other tools call.
    #[serde(default, deserialize_with = "or_default")]
    pub tool: Option<ToolDecl>,
    /// Each function it calls, its own package's or a dependency's: what placement reads of a composed tool's GPU work.
    #[serde(default, deserialize_with = "or_default")]
    pub calls: Vec<Call>,
    /// `estimate=`: its size variables and its cost, as CEL over its request (cl-1286, `needs::Cost`). Null: none declared.
    #[serde(default)]
    pub estimate: Value,
    /// Explicitly retired input fields that fail loudly with their configured refusal message (Owner Rule #2).
    #[serde(default, deserialize_with = "or_default")]
    pub retired_fields: BTreeMap<String, String>,
    /// Named prompting profile set in [`Interface::prompting`] (`xs-251`).
    #[serde(default, deserialize_with = "or_default")]
    pub prompting: Option<String>,
    /// Declarative functional role (`generate`, `edit`, `upscale`, `remove_background`, `face`, `orbit`, `post_process`, `utility`, `llm`).
    #[serde(default, deserialize_with = "or_default")]
    pub role: Option<ToolRole>,
    /// Explicitly disable automatic prompt enhancement for this callable.
    #[serde(default, deserialize_with = "or_default")]
    pub no_enhance: bool,
    /// Mark this callable as ephemeral (e.g. lightweight router/enhancer LLM calls).
    #[serde(default, deserialize_with = "or_default")]
    pub ephemeral: bool,
    /// Optional explicit declaration of whether this callable supports instruction-based `<edit:...>` editing.
    #[serde(default, deserialize_with = "or_default")]
    pub supports_edit: Option<bool>,
    /// How it goes on from its own take, so that several goes make any length. None: a take is what one go makes.
    #[serde(default, deserialize_with = "or_default")]
    pub goes_on: Option<GoesOn>,
    /// Runs for a box of this model whose words ask for nothing else (`crate::workflow`).
    #[serde(default, deserialize_with = "or_default")]
    pub ordinary: bool,
    #[serde(default, deserialize_with = "or_default")]
    pub workflows: Vec<Workflow>,
}

/// A word before a mention that asks for a function (`cozy_plugin_spec::WorkflowSpec`): `<Motion:Video1>`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Workflow {
    pub keyword: String,
    #[serde(default)]
    pub does: String,
    /// The field that the mentioned file goes into.
    pub field: String,
    /// What may be mentioned with it: `video`, `image`, `character`.
    pub kinds: Vec<String>,
    /// The words have to mention one of these beside it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub beside: Vec<String>,
    /// The settings that come with it.
    #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
    #[cfg_attr(feature = "ts", ts(type = "Record<string, JsonValue>"))]
    pub sets: serde_json::Map<String, Value>,
    /// What the function is told where no language model writes it (`WorkflowSpec::text`). Empty: the person's words as they are.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub text: String,
    /// The mentioned file in the words, where the function has it in a field and not by name: `the guide video`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub called: String,
    /// The words of a file of `kinds` begin with it as this model is put on it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub bare: bool,
    /// Works on something finished: a button there too, and a keyword in any model's box.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub on_take: bool,
}

/// What a function makes in one go, and how the next goes on from it (`cozy_plugin_spec::GoesOnSpec`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GoesOn {
    /// The field that says how long, in seconds; its bounds are what one go makes.
    pub length: String,
    /// The field that takes the take it goes on from.
    pub pickup: String,
    /// Fields that mean one go's own time: a call with one of them filled in isn't made in several.
    #[serde(default)]
    pub alone: Vec<String>,
    pub fps: u32,
    /// A go makes `every * n + offset` frames, `least` to `most` of them, those carried into it included.
    pub every: u32,
    pub offset: u32,
    pub least: u32,
    pub most: u32,
    /// The frames carried in from the go before.
    pub carries: u32,
    /// How a go's words are put together from a divided description (`GoesOnSpec::words`).
    #[serde(default)]
    pub words: String,
}

impl GoesOn {
    /// The most seconds a run makes, which has at most 64 goes; None: its numbers don't work.
    pub fn longest(&self) -> Option<f64> {
        let adds = self.adds_frames()?;
        (self.fps > 0).then(|| ((f64::from(self.most) + 63.0 * f64::from(adds)) / f64::from(self.fps)).floor())
    }

    /// The most seconds a go adds to the one before.
    pub fn adds(&self) -> Option<f64> {
        (self.fps > 0).then(|| Some(f64::from(self.adds_frames()?) / f64::from(self.fps)))?
    }

    fn adds_frames(&self) -> Option<u32> {
        Some(self.most.saturating_sub(self.carries).checked_div(self.every)? * self.every)
    }
}

/// `@app.tool`: what a box of it is, beyond its types.
#[derive(Debug, Default, Clone, Deserialize)]
pub struct ToolDecl {
    /// Its name in the tool list. Empty: from its package and function.
    #[serde(default, deserialize_with = "or_default")]
    pub label: String,
    /// What a box of it is called, numbered: `shot` makes `shot_1`. Empty: its package.
    #[serde(default, deserialize_with = "or_default")]
    pub named: String,
    /// The model's own tags in a text: never mentions.
    #[serde(default, deserialize_with = "or_default")]
    pub reserved: Vec<String>,
    /// Optional explicit Canvas palette category (`image`, `upscale_image`, `video`, `upscale_video`, `audio`, `chat`, `text_tool`, `timeline`).
    #[serde(default, deserialize_with = "or_default")]
    pub category: Option<String>,
    /// Omit this tool from the Canvas palette and node switcher.
    #[serde(default, deserialize_with = "or_default")]
    pub hidden_in_palette: bool,
    /// Relative deterministic fallback priority for `cozy/auto` routing (higher wins ties).
    #[serde(default, deserialize_with = "or_default")]
    pub router_priority: i32,
}

/// One function a tool calls, each its own unit of placement.
#[derive(Debug, Clone, Deserialize)]
pub struct Call {
    pub package: String,
    pub function: String,
    /// Optional pinned release SemVer version (lockfile/digest pinning under `cozy.package/1`).
    #[serde(default, deserialize_with = "or_default")]
    pub release: Option<String>,
    /// Optional pinned release digest (`sha256:<64-hex>`) from `cozy.lock`.
    #[serde(default, deserialize_with = "or_default")]
    pub release_digest: Option<String>,
    /// Written only as false: it never opens a GPU.
    #[serde(default, deserialize_with = "or_default")]
    pub accelerator: Option<bool>,
    /// The GPU widths it runs at, `[1, 2, 4]`; absent is `[1]`, or none for a CPU callee.
    #[serde(default, deserialize_with = "or_default")]
    pub gpus: Vec<u32>,
    #[serde(default, deserialize_with = "or_default")]
    pub models: Vec<Slot>,
    /// Optional CEL boolean expression over `request` guarding whether this call is needed (`cl-1103`).
    #[serde(default, deserialize_with = "or_default")]
    pub needs: Option<String>,
}

impl Call {
    pub fn gpu(&self) -> bool {
        self.accelerator != Some(false)
    }
}

/// A pickup's frames: `offset + k * every`, from frame `first`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Snap {
    pub every: u32,
    pub offset: u32,
    pub first: u32,
}

impl Default for Snap {
    fn default() -> Self {
        Self { every: 1, offset: 0, first: 0 }
    }
}

/// A weights output a callable declares, by id.
#[derive(Debug, Deserialize)]
pub struct WeightsOutput {
    pub output_id: String,
}

/// The declared collection of attached files: `<parameter>: [{asset, label?, fidelity?}]`.
#[derive(Debug, Deserialize)]
pub struct AssetsSlot {
    pub parameter: String,
    #[serde(default, deserialize_with = "or_default")]
    pub kinds: Vec<AssetsKind>,
}

/// One kind of file the collection takes, with its media types and limits.
#[derive(Debug, Deserialize)]
pub struct AssetsKind {
    pub kind: String,
    #[serde(default, deserialize_with = "or_default")]
    pub media_types: Vec<String>,
    #[serde(default, deserialize_with = "or_default")]
    pub max_bytes: Option<u64>,
    #[serde(default, deserialize_with = "or_default")]
    pub max_count: Option<u64>,
}

/// Where a callable is declared, and its author's defaults.
#[derive(Debug, Default, Deserialize)]
pub struct Invocable {
    /// The module that declares it, dotted, from its package's root.
    #[serde(default, deserialize_with = "or_default")]
    pub module: String,
    /// `request/<field>` → the author's default, for people.
    #[serde(default, deserialize_with = "or_default")]
    pub defaults: BTreeMap<String, Value>,
}

/// A rendered msgspec struct; a result may instead be one model (`{"input": "model"}`).
#[derive(Debug, Default, Clone, Deserialize)]
pub struct Struct {
    #[serde(default, deserialize_with = "or_default")]
    pub fields: Vec<Field>,
    #[serde(default, deserialize_with = "or_default")]
    pub input: Option<String>,
    #[serde(default, deserialize_with = "or_default")]
    pub tag_field: Option<String>,
    #[serde(default, deserialize_with = "or_default")]
    pub tag: Option<Value>,
    /// When `true`, undeclared top-level request fields pass through unmodified (used by bare
    /// ad-hoc local `.wasm` packages that supply neither a sibling manifest nor `describe()`).
    #[serde(default, deserialize_with = "or_default")]
    pub open: bool,
}

/// One field of a struct: its name, type, wire presence, default and bounds.
#[derive(Debug, Clone, Deserialize)]
pub struct Field {
    pub name: String,
    #[serde(rename = "type")]
    pub ty: Type,
    #[serde(default, deserialize_with = "or_default")]
    pub wire: Wire,
    /// Present (even as null) only when the author wrote one.
    #[serde(default, deserialize_with = "present")]
    pub default: Option<Value>,
    #[serde(default, deserialize_with = "or_default")]
    pub constraints: Constraints,
    #[serde(default, deserialize_with = "or_default")]
    pub asset_bound: AssetBound,
    /// What the author added for readers: `msgspec.Meta(extra=...)`.
    #[serde(default, deserialize_with = "or_default")]
    pub extra: Map<String, Value>,
}

/// `When(field, *values)`: a field that applies only while its sibling `field` is truthy, or is one of `values`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct When {
    pub field: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub values: Vec<Value>,
    /// Only the prompt's rewriter goes by it: a value that somebody set counts all the same.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub for_rewriter: bool,
}

/// Conditional numeric upper bound (`extra.max_when`): tightens the effective upper bound of a
/// numeric field while `when` holds against a sibling field (e.g. LTX 2.5 `duration_s <= 12` at
/// `1080p`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MaxWhen {
    #[serde(flatten)]
    pub when: When,
    pub max: f64,
}

impl When {
    /// Whether it holds while its field is `value`: truthy as Python reads it, or one of its values.
    pub fn holds(&self, value: &Value) -> bool {
        if !self.values.is_empty() {
            let same = |v: &Value| match (v, value) {
                (Value::Number(a), Value::Number(b)) => a.as_f64() == b.as_f64(),
                _ => v == value,
            };
            return self.values.iter().any(same);
        }
        match value {
            Value::Null => false,
            Value::Bool(on) => *on,
            Value::Number(n) => n.as_f64() != Some(0.0),
            Value::String(text) => !text.is_empty(),
            Value::Array(items) => !items.is_empty(),
            Value::Object(members) => !members.is_empty(),
        }
    }

    /// In words, as the Runtime says it, its field a `toggle` or not: `only with prompt_upsampling on`, `only with
    /// batch_size set`, `only when mode is edit or inpaint`.
    pub fn words(&self, toggle: bool) -> String {
        let said = |value: &Value| value.as_str().map_or_else(|| value.to_string(), str::to_owned);
        match self.values.as_slice() {
            [] => format!("only with {} {}", self.field, if toggle { "on" } else { "set" }),
            [Value::Bool(on)] => format!("only with {} {}", self.field, if *on { "on" } else { "off" }),
            values => format!("only when {} is {}", self.field, values.iter().map(said).collect::<Vec<_>>().join(" or ")),
        }
    }
}

impl Field {
    /// Its `When`, if it has one.
    pub fn when(&self) -> Option<When> {
        serde_json::from_value(self.extra.get("when")?.clone()).ok()
    }

    /// Conditional numeric upper bounds (`extra.max_when`), if any.
    pub fn max_when(&self) -> Vec<MaxWhen> {
        self.extra
            .get("max_when")
            .and_then(|v| serde_json::from_value::<Vec<MaxWhen>>(v.clone()).ok())
            .unwrap_or_default()
    }

    /// Declared wire aliases for this field (`extra.aliases`), if any.
    pub fn aliases(&self) -> impl Iterator<Item = &str> {
        self.extra
            .get("aliases")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
    }

    /// Whether this field is hidden from the Focus Canvas parameter UI (`extra.hidden == true`),
    /// while remaining part of the API/CLI/schema contract.
    pub fn is_hidden(&self) -> bool {
        self.extra.get("hidden").and_then(Value::as_bool) == Some(true)
    }

    /// Whether this field opts into LLM invocation-parameter inference (`extra.inferable == true`).
    pub fn is_inferable(&self) -> bool {
        self.extra.get("inferable").and_then(Value::as_bool) == Some(true)
    }

    /// Whether an expansion of a box's words may hold a value for it, used while nobody has set it: all that a person could set, and what the model
    /// lets a rewriter choose. No seed, since each take draws its own.
    pub fn is_expandable(&self) -> bool {
        self.is_inferable() || !self.is_hidden() && *self.ty.plain() != Type::Seed
    }
}

impl Struct {
    /// The fields `values` gives where their `When` doesn't hold, each with it: a run takes their defaults. The field a
    /// `When` names, not given, is its default.
    pub fn inactive(&self, values: &Map<String, Value>) -> Vec<(String, When)> {
        let held = |name: &str| {
            let declared = self.fields.iter().find(|field| field.name == name)?;
            Some(values.get(name).or(declared.default.as_ref()).cloned().unwrap_or(Value::Null))
        };
        let given = self.fields.iter().filter(|field| values.contains_key(&field.name));
        let conditional = given.filter_map(|field| Some((field.name.clone(), field.when()?)));
        conditional.filter(|(_, when)| !when.for_rewriter && held(when.field.as_str()).is_some_and(|value| !when.holds(&value))).collect()
    }

    /// `when`, of one of its fields, in words.
    pub fn said(&self, when: &When) -> String {
        when.words(self.fields.iter().any(|field| field.name == when.field && *field.ty.plain() == Type::Bool))
    }
}

/// Whether a field must be sent: required, optional, or omissible for the model to choose.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Wire {
    #[default]
    Required,
    Optional,
    /// Optional, and the model chooses when absent.
    Omissible,
    #[serde(other)]
    Other,
}

/// A field's declared length bounds, numeric bounds and step.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct Constraints {
    pub min_length: Option<u64>,
    pub max_length: Option<u64>,
    pub gt: Option<f64>,
    pub ge: Option<f64>,
    pub lt: Option<f64>,
    pub le: Option<f64>,
    pub multiple_of: Option<f64>,
}

/// A file field's declared size limit and media types.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct AssetBound {
    pub max_bytes: Option<u64>,
    #[serde(default, deserialize_with = "or_default")]
    pub media_types: Vec<String>,
}

/// A rendered type. `Unknown` is a type this build cannot read: its values are left to Runtime.
#[derive(Debug, Clone, PartialEq)]
pub enum Type {
    Str,
    Int,
    Float,
    Bool,
    Null,
    Literal(Vec<Value>),
    Union {
        branches: Vec<Type>,
        tag_field: Option<String>,
    },
    List(Box<Type>),
    Map(Box<Type>),
    Struct(Box<Struct>),
    /// A file: `image`, `video`, `audio`, `latents` or `file`, by its hash.
    Asset(String),
    /// Text and what it mentions, with reference label rules and max count (`xs-253`).
    Prompt(PromptSpec),
    /// A file of `kind` with its description, and the extras of the version it holds.
    Media { kind: String, extras: Box<Struct> },
    /// What a gesture fills: a take and where it's picked up.
    Pickup(Box<Struct>),
    /// The box's own shape, `"16:9"`.
    Shape,
    Seed,
    Tree,
    Model,
    /// Dynamic JSON value (`"any"` or `"json"`).
    Json,
    Unknown,
}

impl PartialEq for Struct {
    fn eq(&self, other: &Self) -> bool {
        self.fields.len() == other.fields.len()
            && self
                .fields
                .iter()
                .zip(&other.fields)
                .all(|(a, b)| a.name == b.name && a.ty == b.ty)
            && self.tag == other.tag
    }
}

impl Interface {
    /// Reads a card's `manifest` (`cozy.package/1`), or a cached pre-`cozy.package/1`
    /// `package_interface` (`cozy.package.interface/1`) retained only so `hub::cards` can parse
    /// older cached cards and refuse letting them override embedded `cozy.package/1` builtins.
    /// Only a document that is neither refuses.
    pub fn parse(document: &Value) -> Result<Self, String> {
        let format = format(document);
        if !format.starts_with("cozy.package/") && !format.starts_with("cozy.package.interface/") {
            return Err(format!("not a package manifest/interface (format {format:?})"));
        }
        let mut out = Self {
            family: family(document).map(str::to_owned),
            cozy: cozy_req(document).map(str::to_owned),
            module: document
                .get("module")
                .and_then(|v| serde_json::from_value::<ModuleArtifact>(v.clone()).ok()),
            prompting: crate::package_manifest::extract_prompting(document),
            prompt_guide: document
                .get("prompt_guide")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned),
            retired_fields: document
                .get("retired_fields")
                .and_then(|v| serde_json::from_value::<BTreeMap<String, String>>(v.clone()).ok())
                .unwrap_or_default(),
            ..Self::default()
        };
        for raw in entrypoints(document) {
            let name = name(raw).unwrap_or_default().to_owned();
            let raw = match normalized_function(raw) {
                Ok(raw) => raw,
                Err(why) => {
                    out.unavailable.push((name, why));
                    continue;
                }
            };
            match Callable::deserialize(raw.as_ref()).map_err(|e| e.to_string()) {
                Ok(mut callable) => {
                    // Inherit package-level retired fields when not overridden per-function.
                    for (k, v) in &out.retired_fields {
                        callable
                            .retired_fields
                            .entry(k.clone())
                            .or_insert_with(|| v.clone());
                    }
                    out.callables.push(callable);
                }
                Err(why) => out.unavailable.push((name, why)),
            }
        }
        // A recipe this build cannot read is left out; `cozy model quantize` names those it can.
        out.recipes = recipes(document)
            .filter_map(|raw| Recipe::deserialize(raw).ok())
            .collect();
        let declared_flag = match document.get("uses_custom_gpu_kernels") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(flag)) => *flag,
            Some(_) => return Err("uses_custom_gpu_kernels must be a boolean".into()),
        };
        out.custom_kernel_bundles = parse_custom_kernel_bundles(document)?;
        let tier = crate::custom_kernels::validate_custom_kernel_declaration(
            declared_flag,
            &out.custom_kernel_bundles,
        )?;
        out.uses_custom_gpu_kernels = tier.requires_isolated_gpu_worker();
        Ok(out)
    }

    /// Execution trust tier derived from `uses_custom_gpu_kernels` / `custom_kernel_bundles`.
    pub fn trust_tier(&self) -> WasmTrustTier {
        if self.uses_custom_gpu_kernels || !self.custom_kernel_bundles.is_empty() {
            WasmTrustTier::IsolatedCustomGpuKernel
        } else {
            WasmTrustTier::PureStrassen
        }
    }

    /// The package's functions, GPU before CPU, each group sorted: never an internal callable or
    /// the recipes' `quantize`, which `cozy model quantize` runs.
    pub fn public(&self) -> Vec<&str> {
        let mut public: Vec<&Callable> = self.callables.iter().filter(|c| !c.internal && !self.runs_recipes(c)).collect();
        public.sort_unstable_by_key(|c| (c.accelerator == Some(false), c.name.as_str()));
        public.into_iter().map(|c| c.name.as_str()).collect()
    }
}

impl Interface {
    /// Whether `callable` is the `quantize` that runs this package's recipes.
    pub fn runs_recipes(&self, callable: &Callable) -> bool {
        callable.name == RECIPES && !self.recipes.is_empty()
    }

    /// Whether `callable` runs on a GPU: its own body, or a call it makes.
    pub fn gpu(&self, callable: &Callable) -> bool {
        callable.accelerator != Some(false) || callable.calls.iter().any(Call::gpu)
    }

    /// Whether `callable` can't run without a GPU: it builds a model on one, or calls a function that does (its declared `calls`;
    /// with none declared, a deviceless root of a package whose own child tasks build one, as Engine reads its GPU groups). One that
    /// opens a GPU but builds nothing runs on a CPU too.
    pub fn needs_gpu(&self, callable: &Callable) -> bool {
        let builds = |models: &[Slot]| models.iter().any(|slot| !slot.weights);
        if callable.accelerator != Some(false) && builds(&callable.models) {
            return true;
        }
        if !callable.calls.is_empty() {
            return callable.calls.iter().any(|call| {
                call.gpu() && (builds(&call.models) || call.accelerator == Some(true))
            });
        }
        callable.accelerator == Some(false)
            && self.callables.iter().any(|other| other.internal && other.accelerator != Some(false) && builds(&other.models))
    }

    /// Whether `callable` is a CPU tool that composes calls.
    pub(crate) fn composes(&self, callable: &Callable) -> bool {
        callable.accelerator == Some(false) && callable.calls.iter().any(Call::gpu)
    }

    /// The model slots of the calls `callable` makes: a run names one by its parameter, and each call declaring it gets that choice.
    pub fn call_slots<'a>(&self, callable: &'a Callable) -> Vec<&'a Slot> {
        callable.calls.iter().flat_map(|call| &call.models).collect()
    }
}

impl Callable {
    /// A conversion reads `<input-model> [<org/model>]`: it has model slots and writes weights.
    pub fn is_conversion(&self) -> bool {
        !self.models.is_empty() && !self.weights_outputs.is_empty()
    }

    pub fn field(&self, name: &str) -> Option<&Field> {
        self.request.fields.iter().find(|f| f.name == name)
    }

    /// Whether this callable declares a request field named `name`.
    pub fn has_field(&self, name: &str) -> bool {
        self.field(name).is_some()
    }

    /// Effective declarative role of this callable (`Generate` by default; `Utility` for conversion
    /// callables that omit an explicit role).
    pub fn effective_role(&self) -> ToolRole {
        self.role.unwrap_or_else(|| {
            if self.is_conversion() || !self.weights_outputs.is_empty() {
                ToolRole::Utility
            } else {
                ToolRole::Generate
            }
        })
    }

    /// Whether this callable is eligible for automatic prompt enhancement, driven solely by
    /// declarative manifest capability flags (`no_enhance`, `role`, `internal`, and prompt field).
    pub fn allows_prompt_enhancement(&self) -> bool {
        if self.no_enhance || self.internal {
            return false;
        }
        if !matches!(self.effective_role(), ToolRole::Generate | ToolRole::Edit) {
            return false;
        }
        self.request.fields.iter().any(|f| {
            f.name != "negative_prompt"
                && (matches!(f.ty.plain(), Type::Prompt(_)) || f.name == "prompt")
        })
    }

    /// Whether this callable supports instruction-based `<edit:name>` / `role: "edit"` editing,
    /// driven solely by declarative manifest flags (`Callable.supports_edit`, `PromptSpec.supports_edit`).
    pub fn supports_instruction_edit(&self) -> bool {
        if let Some(explicit) = self.supports_edit {
            return explicit;
        }
        for field in &self.request.fields {
            if let Type::Prompt(spec) = field.ty.plain() {
                return spec.supports_edit;
            }
        }
        true
    }

    /// Whether `field` is the declared Assets collection.
    pub fn is_assets(&self, field: &str) -> bool {
        self.assets.as_ref().is_some_and(|a| a.parameter == field)
    }
}

impl Type {
    /// It, or what it is when it's there: `T | None` is `T`.
    pub fn plain(&self) -> &Type {
        match self {
            Type::Union { branches, .. } if branches.len() == 2 && branches.contains(&Type::Null) => branches.iter().find(|branch| **branch != Type::Null).unwrap_or(self),
            _ => self,
        }
    }

    /// Whether it may be absent: `T | None`.
    pub(crate) fn optional(&self) -> bool {
        matches!(self, Type::Union { branches, .. } if branches.contains(&Type::Null))
    }

    /// An asset's kind, through an optional union with null; `list` is a list of them.
    pub fn media(&self) -> Option<(&str, bool)> {
        match self {
            Type::Asset(kind) => Some((kind, false)),
            Type::List(item) => match item.as_ref() {
                Type::Asset(kind) => Some((kind, true)),
                _ => None,
            },
            Type::Union { branches, .. } if branches.len() == 2 => {
                let other = branches.iter().find(|b| **b != Type::Null)?;
                if branches.contains(&Type::Null) {
                    other.media()
                } else {
                    None
                }
            }
            _ => None,
        }
    }
}

impl<'de> Deserialize<'de> for Type {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Ok(Type::read(&Value::deserialize(d)?))
    }
}

/// Canonical primitive wire type names recognized by [`Type::read`].
pub const VALID_PRIMITIVE_TYPES: &[&str] = &["str", "int", "float", "bool", "null", "any", "json"];

/// Whether `name` is a canonical primitive or dynamic JSON wire type name
/// (`"str"`, `"int"`, `"float"`, `"bool"`, `"null"`, `"any"`, `"json"`).
pub fn is_valid_primitive_type(name: &str) -> bool {
    VALID_PRIMITIVE_TYPES.contains(&name)
}

/// Compute the canonical 16-hex wire-schema compatibility hash for a normalized `cozy.package/1`
/// function declaration (`cl-1497`).
///
/// Deterministic across equivalent spellings (`fields` vs `request.fields`, `slot` vs `path`,
/// omitted vs explicit `"wire": "required"`, JSON object key ordering) and invariant to
/// documentation/UI metadata (`description`, `summary`, `tool`, `calls`, `estimate`, `prompting`,
/// `schema_hash`). Mutates whenever the canonical package ID, function name, any request/result
/// field name/type/wire/default/constraints/aliases, `accelerator`, `assets`, or declared model
/// slots change.
pub fn function_schema_hash(package: &str, entry: &Value) -> Option<String> {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    fn mix_bytes(mut h: u64, bytes: &[u8]) -> u64 {
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(PRIME);
        }
        h ^= 0xff;
        h.wrapping_mul(PRIME)
    }

    fn mix_json(mut h: u64, v: &Value) -> u64 {
        match v {
            Value::Null => mix_bytes(h, b"N"),
            Value::Bool(b) => mix_bytes(h, if *b { b"T" } else { b"F" }),
            Value::Number(n) => {
                h = mix_bytes(h, b"#");
                mix_bytes(h, n.to_string().as_bytes())
            }
            Value::String(s) => {
                h = mix_bytes(h, b"S");
                mix_bytes(h, s.as_bytes())
            }
            Value::Array(items) => {
                h = mix_bytes(h, b"[");
                h = mix_bytes(h, &(items.len() as u64).to_le_bytes());
                for item in items {
                    h = mix_json(h, item);
                }
                mix_bytes(h, b"]")
            }
            Value::Object(map) => {
                let mut keys: Vec<&str> = map.keys().map(String::as_str).collect();
                keys.sort_unstable();
                h = mix_bytes(h, b"{");
                h = mix_bytes(h, &(keys.len() as u64).to_le_bytes());
                for k in keys {
                    h = mix_bytes(h, k.as_bytes());
                    h = mix_json(h, &map[k]);
                }
                mix_bytes(h, b"}")
            }
        }
    }

    let normalized = normalized_function(entry).ok()?;
    let fn_name = name(normalized.as_ref())?.trim();
    if fn_name.is_empty() {
        return None;
    }
    let norm_pkg = crate::registry::normalize_package(package);
    let canonical_pkg = crate::builtins::find(&norm_pkg)
        .map(|b| b.package.to_owned())
        .unwrap_or(norm_pkg);

    let mut h = OFFSET;
    h = mix_bytes(h, b"cozy.package.function.schema/1");
    h = mix_bytes(h, canonical_pkg.as_bytes());
    h = mix_bytes(h, fn_name.as_bytes());
    let accelerator = normalized["accelerator"].as_bool().unwrap_or(true);
    h = mix_bytes(h, &[u8::from(accelerator)]);

    // Request fields (normalized into `request.fields`).
    let req_fields = normalized["request"]["fields"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default();
    h = mix_bytes(h, b"REQ");
    h = mix_bytes(h, &(req_fields.len() as u64).to_le_bytes());
    for field in req_fields {
        let fname = field.get("name").and_then(Value::as_str).unwrap_or_default();
        let wire = field
            .get("wire")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("required");
        h = mix_bytes(h, fname.as_bytes());
        h = mix_json(h, &field["type"]);
        h = mix_bytes(h, wire.as_bytes());
        match field.get("default") {
            Some(def) => {
                h = mix_bytes(h, b"DEF");
                h = mix_json(h, def);
            }
            None => {
                h = mix_bytes(h, b"NODEF");
            }
        }
        if let Some(c) = field.get("constraints").filter(|v| {
            v.as_object().is_some_and(|m| !m.is_empty())
        }) {
            h = mix_bytes(h, b"C");
            h = mix_json(h, c);
        }
        if let Some(ab) = field.get("asset_bound").filter(|v| {
            v.as_object().is_some_and(|m| !m.is_empty())
        }) {
            h = mix_bytes(h, b"AB");
            h = mix_json(h, ab);
        }
        if let Some(aliases) = field
            .get("extra")
            .and_then(|e| e.get("aliases"))
            .filter(|v| v.as_array().is_some_and(|a| !a.is_empty()))
        {
            h = mix_bytes(h, b"AL");
            h = mix_json(h, aliases);
        }
    }

    // Result schema (`result.input` and `result.fields`).
    h = mix_bytes(h, b"RES");
    if let Some(res_obj) = normalized.get("result").and_then(Value::as_object) {
        if let Some(inp) = res_obj.get("input").and_then(Value::as_str) {
            h = mix_bytes(h, b"IN");
            h = mix_bytes(h, inp.as_bytes());
        }
        let res_fields = res_obj
            .get("fields")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or_default();
        h = mix_bytes(h, &(res_fields.len() as u64).to_le_bytes());
        for field in res_fields {
            let fname = field.get("name").and_then(Value::as_str).unwrap_or_default();
            h = mix_bytes(h, fname.as_bytes());
            h = mix_json(h, &field["type"]);
        }
    }

    // Declared assets slot.
    if let Some(assets) = normalized.get("assets").filter(|v| !v.is_null()) {
        h = mix_bytes(h, b"ASSETS");
        h = mix_json(h, assets);
    }

    // Declared model slots (normalized `slot`/`path`, `class`, `weights`, `required`, `on_demand`, `components`).
    let slot_list = models(normalized.as_ref());
    h = mix_bytes(h, b"MODELS");
    h = mix_bytes(h, &(slot_list.len() as u64).to_le_bytes());
    for slot in slot_list {
        let param = slot_param(slot).unwrap_or_default();
        let class = slot.get("class").and_then(Value::as_str).unwrap_or_default();
        let weights = slot.get("weights").and_then(Value::as_bool).unwrap_or(false);
        let on_demand = slot.get("on_demand").and_then(Value::as_bool).unwrap_or(false);
        let required = slot.get("required").and_then(Value::as_bool).unwrap_or(!on_demand);
        h = mix_bytes(h, param.as_bytes());
        h = mix_bytes(h, class.as_bytes());
        h = mix_bytes(h, &[u8::from(weights), u8::from(required), u8::from(on_demand)]);
        if let Some(comps) = slot.get("components").filter(|v| v.as_array().is_some_and(|a| !a.is_empty())) {
            h = mix_json(h, comps);
        }
    }

    let final_hash = if h == 0 { 1 } else { h };
    Some(format!("{final_hash:016x}"))
}

/// Resolve the effective 16-hex `schema_hash` for a function entry: uses an explicitly stamped
/// valid 16-hex `schema_hash` (e.g. from Rust `#[entrypoint]` `--describe`), otherwise computes
/// the canonical [`function_schema_hash`] from the normalized `cozy.package/1` function schema.
pub fn resolved_schema_hash(package: &str, entry: &Value) -> Option<String> {
    if let Some(explicit) = entry
        .get("schema_hash")
        .and_then(Value::as_str)
        .and_then(crate::registry::normalize_schema_hash)
    {
        return Some(explicit);
    }
    function_schema_hash(package, entry)
}

impl Type {
    pub(crate) fn read(value: &Value) -> Self {
        match value {
            Value::String(name) => match name.as_str() {
                "str" => Type::Str,
                "int" => Type::Int,
                "float" => Type::Float,
                "bool" => Type::Bool,
                "null" => Type::Null,
                "any" | "json" => Type::Json,
                _ => Type::Unknown,
            },
            Value::Object(object) => Type::read_object(object),
            _ => Type::Unknown,
        }
    }

    fn read_object(object: &Map<String, Value>) -> Self {
        if let Some(kind) = object.get("asset") {
            return Type::Asset(kind.as_str().unwrap_or("file").to_owned());
        }
        if let Some(prompt_val) = object.get("prompt") {
            match prompt_val {
                Value::Array(kinds) => {
                    return Type::Prompt(PromptSpec::from_kinds(
                        kinds.iter().filter_map(Value::as_str).map(str::to_owned).collect(),
                    ));
                }
                Value::Object(_) => {
                    if let Ok(spec) = serde_json::from_value::<PromptSpec>(prompt_val.clone()) {
                        return Type::Prompt(spec);
                    }
                }
                _ => {}
            }
        }
        if let Some(kind) = object.get("media").and_then(Value::as_str) {
            let extras = Struct::deserialize(Value::Object(object.clone())).unwrap_or_default();
            return Type::Media { kind: kind.to_owned(), extras: Box::new(extras) };
        }
        if let Some(pickup) = object.get("pickup") {
            return Struct::deserialize(pickup.clone()).map_or(Type::Unknown, |read| Type::Pickup(Box::new(read)));
        }
        match object.get("input").and_then(Value::as_str) {
            Some("tree") => return Type::Tree,
            Some("model") => return Type::Model,
            Some("aspect_ratio") => return Type::Shape,
            Some("seed") => return Type::Seed,
            _ => {}
        }
        if let Some(Value::Array(members)) = object.get("literal") {
            return Type::Literal(members.clone());
        }
        if let Some(Value::Array(branches)) = object.get("union") {
            return Type::Union {
                branches: branches.iter().map(Type::read).collect(),
                tag_field: object
                    .get("tag_field")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
            };
        }
        if let Some(item) = object.get("list") {
            return Type::List(Box::new(Type::read(item)));
        }
        if let Some(pair) = object.get("map") {
            return Type::Map(Box::new(Type::read(&pair["value"])));
        }
        if object.contains_key("fields")
            && let Ok(nested) = Struct::deserialize(Value::Object(object.clone()))
        {
            return Type::Struct(Box::new(nested));
        }
        Type::Unknown
    }
}

fn present<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Value>, D::Error> {
    Value::deserialize(d).map(Some)
}

/// A string, else empty: text for people never makes a callable unreadable.
fn text<'de, D: Deserializer<'de>>(d: D) -> Result<String, D::Error> {
    Ok(Value::deserialize(d)?.as_str().unwrap_or_default().to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn invocable_reads_canonical_flat_fields_and_ignores_retired_invocable_block() {
        let canonical = json!({
            "name": "generate",
            "module": "flux2",
            "export": "generate",
            "memoize": true
        });
        assert_eq!(invocable(&canonical), &canonical);
        assert_eq!(callable(&canonical), Some(("flux2", "generate")));
        assert!(memoized(&canonical));

        let canonical_implicit_export = json!({
            "name": "edit",
            "module": "flux2"
        });
        assert_eq!(callable(&canonical_implicit_export), Some(("flux2", "edit")));
        assert!(!memoized(&canonical_implicit_export));

        // Retired nested `invocable` blocks must no longer be read.
        let retired_nested = json!({
            "name": "apply",
            "invocable": {
                "module": "demo",
                "export": "apply",
                "memoize": true
            }
        });
        assert_eq!(invocable(&retired_nested), &retired_nested);
        assert_eq!(callable(&retired_nested), None);
        assert!(!memoized(&retired_nested));
    }

    #[test]
    fn function_schema_hash_is_canonical_across_equivalent_spellings_and_mutates_on_wire_change() {
        let nested = json!({
            "name": "transform",
            "description": "Original docs",
            "tool": { "label": "Transform" },
            "accelerator": false,
            "request": {
                "fields": [
                    { "name": "prompt", "type": "str", "wire": "required" },
                    { "name": "strength", "type": "float", "wire": "optional", "default": 0.75 }
                ]
            },
            "result": {
                "fields": [
                    { "name": "image", "type": { "asset": "image" } }
                ]
            }
        });
        let flat_omitted_required = json!({
            "name": "transform",
            "description": "Different docs that do not change wire schema",
            "accelerator": false,
            "fields": [
                { "name": "prompt", "type": "str" },
                { "default": 0.75, "wire": "optional", "type": "float", "name": "strength" }
            ],
            "result": {
                "fields": [
                    { "type": { "asset": "image" }, "name": "image" }
                ]
            }
        });
        let h1 = function_schema_hash("acme/filter", &nested).expect("canonical hash");
        let h2 = function_schema_hash("acme/filter", &flat_omitted_required).expect("canonical hash");
        assert_eq!(h1.len(), 16);
        assert_eq!(h1, h2, "equivalent normalized spellings must produce identical schema_hash");

        // Changing field type mutates the hash.
        let mut mutated = nested.clone();
        mutated["request"]["fields"][1]["type"] = json!("int");
        let h3 = function_schema_hash("acme/filter", &mutated).expect("mutated hash");
        assert_ne!(h1, h3, "changing field type must mutate schema_hash");

        // Changing wire optionality mutates the hash.
        let mut wire_changed = nested.clone();
        wire_changed["request"]["fields"][0]["wire"] = json!("optional");
        assert_ne!(
            h1,
            function_schema_hash("acme/filter", &wire_changed).unwrap(),
            "changing wire optionality must mutate schema_hash"
        );

        // Changing package identity mutates the hash.
        assert_ne!(
            h1,
            function_schema_hash("other/filter", &nested).unwrap(),
            "changing package id must mutate schema_hash"
        );
    }

    #[test]
    fn prompt_enhancer_interface_is_weightless_gpu_composer_with_ephemeral_and_no_enhance_cl1496() {
        let builtin = crate::builtins::find("_/prompt-enhancer")
            .expect("_/prompt-enhancer must be registered in builtins");
        let iface = builtin.interface();
        let ep = iface
            .callables
            .iter()
            .find(|c| c.name == "enhance")
            .expect("enhance entrypoint must exist");
        assert_eq!(ep.accelerator, Some(false), "enhance itself holds 0 GPU lease");
        assert!(ep.models.is_empty(), "enhance itself binds 0 GPU model slots");
        assert!(ep.ephemeral, "enhance must declare ephemeral: true");
        assert!(ep.no_enhance, "enhance must declare no_enhance: true");
        assert!(iface.composes(ep), "enhance composes GPU child calls");
        assert!(iface.gpu(ep), "enhance runs GPU child calls");
        assert!(
            iface.needs_gpu(ep),
            "enhance needs a GPU-capable host so its qwen4/ask child can execute"
        );
    }
}


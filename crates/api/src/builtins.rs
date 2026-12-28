//! Built-in `cozy.package/1` manifests projected directly from [`cozy_model_catalog::CATALOG`]
//! (`cr-402` S3).
//!
//! Every built-in Strassen and native LLM package declares its typed input/output/slot/prompting
//! contract once in pure Rust inside `crates/cozy-model-catalog`. This module projects those
//! specs directly for `api`, `cli`, `calcifer`, `engine`, `cozy-runtime`, and `cozy-eval` with
//! zero static JSON copies.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use cozy_model_catalog::CATALOG;
use cozy_plugin_spec::{LlmUnavailable, ModelSpec, RuntimeKind};
use serde_json::Value;

use crate::{
    calcifer::{
        node,
        tool::{self, Tool},
    },
    interface::Interface,
    names::{ROOT, shown},
    target::Published,
};

/// Which native runtime executes a built-in package.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BuiltinRuntime {
    /// Native Strassen diffusion / video DiT / vision worker (`cozy-runtime`).
    Strassen,
    /// Language / vision-language package (`strassen-llm` / `qwen-lm`).
    Llm,
}

impl BuiltinRuntime {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Strassen => "strassen",
            Self::Llm => "llm",
        }
    }
}

/// Canonical Strassen package IDs compiled and registered in `cozy-runtime`'s
/// `PluginRegistry::default_builtin()`.
///
/// Unmigrated Strassen models removed from the workspace build during `#5423` (`cr-446`) are
/// omitted so Calcifer and Engine refuse them upfront before renting a GPU or downloading weights.
/// Re-add each model here as its `#[entrypoint]` port lands.
pub const SERVABLE_STRASSEN_PACKAGES: &[&str] = &[
    "_/birefnet",
    "_/character",
    "_/flux.3-klein",
    "_/ideogram-4-6",
    "_/ltx-2.5",
    "_/qwen-image-2",
    "_/minimax-h3",
    "_/orbit",
    "_/minimax-h3-image",
    "_/p-h3-image",
    "_/prompt-enhancer",
    "_/relayvsr",
    "_/seedvr2",
];

/// Canonical native LLM package IDs served by `strassen-llm` / `qwen-lm`.
pub const SERVABLE_LLM_PACKAGES: &[&str] = &[
    "_/qwen3.5",
    "_/qwen3",
    "_/qwen4",
];

/// Why a built-in package in [`BUILTINS`] cannot run in this build.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuiltinUnavailable {
    /// Native LLM/VLM package without a runtime implementation yet (e.g. `_/qwen3.6`).
    Llm(LlmUnavailable),
    /// Built-in Strassen model not yet migrated onto the `#[entrypoint]` runtime (`cr-446` / `#5423`).
    Unmigrated { package: &'static str },
    /// A model that left the catalog ([`removed`]).
    Removed(&'static Removed),
}

impl BuiltinUnavailable {
    /// Stable refusal code on the wire for unmigrated Strassen models.
    pub const UNMIGRATED_CODE: &'static str = "model_unmigrated";

    /// Stable refusal code on the wire (`llm_unavailable` or `model_unmigrated`).
    pub const fn code(self) -> &'static str {
        match self {
            Self::Llm(_) => LlmUnavailable::CODE,
            Self::Unmigrated { .. } | Self::Removed(_) => Self::UNMIGRATED_CODE,
        }
    }
}

impl std::fmt::Display for BuiltinUnavailable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Llm(err) => err.fmt(f),
            Self::Unmigrated { package } => write!(
                f,
                "built-in package `{package}` is not yet enabled in this build (pending migration to the native #[entrypoint] runtime)"
            ),
            Self::Removed(model) => {
                write!(f, "{} isn't in this version of Cozy", model.title)?;
                model.instead.map_or(Ok(()), |tool| write!(f, "; use {tool} instead"))
            }
        }
    }
}

impl std::error::Error for BuiltinUnavailable {}

/// A model that left the catalog.
#[derive(Debug, PartialEq, Eq)]
pub struct Removed {
    pub package: &'static str,
    aliases: &'static [&'static str],
    pub title: &'static str,
    /// The built-in `package/function` to use in its place.
    pub instead: Option<&'static str>,
}

const fn gone(package: &'static str, aliases: &'static [&'static str], title: &'static str, instead: Option<&'static str>) -> Removed {
    Removed { package, aliases, title, instead }
}

/// Models that left the catalog, and Cozy's packages on the Hub from before it. Saved boxes and takes still have these names.
const REMOVED: &[Removed] = &[
    gone("_/anima", &[], "Anima", None),
    gone("_/face-identity", &["_/face-detailer", "_/face-swap", "_/refine-faces", "_/swap-face"], "Face Identity", None),
    gone("_/fibo-2", &[], "Fibo 2.0", None),
    gone("_/flux-2", &["_/flux-2-klein"], "FLUX.2 Klein", Some("flux.3-klein/image")),
    gone("_/hidream-o1", &[], "HiDream-O1", None),
    gone("_/hunyuan-image-3", &[], "HunyuanImage 3.0", None),
    gone("_/hy-nomas", &[], "Hy-Nomas", None),
    gone("_/ideogram-4", &[], "Ideogram 4", None),
    gone("_/kandinsky-6", &["_/kandinsky-6.0"], "Kandinsky 6.0", None),
    gone("_/krea-2", &[], "Krea 2", None),
    gone("_/minimax-h3-tools", &[], "MiniMax H3 Tools", None),
    gone("_/moss-image", &[], "MOSS-Image", None),
    gone("_/pan2", &[], "Pan2", None),
    gone("_/qwen-image", &[], "Qwen-Image", Some("qwen-image-2/image")),
    gone("_/qwen3.6", &[], "Qwen3.6", Some("qwen3/write")),
    gone("_/rmbg-3", &["_/rmbg-3.0", "_/fibo-edit-rmbg"], "RMBG 3.0", None),
    gone("_/sdxl", &["_/stable-diffusion-xl"], "SDXL", None),
    gone("_/upscale-models", &["_/upscale-dat2"], "DAT2", Some("seedvr2/upscale_image")),
];

/// Whether `name` is a package of Cozy's own, built in or removed. `name/x` is then always its function `x`.
pub fn is_own(name: &str) -> bool {
    is_builtin(name) || removed_named(&normalize_package(name)).is_some()
}

/// Whether two packages have one name. Case, `-`, `_` and `.` make no difference: `flux_3_klein` is `flux.3-klein`, and `qwen-3.5` is
/// `qwen3.5`.
fn same_name(one: &str, other: &str) -> bool {
    let letters = |name: &str| name.bytes().filter(|byte| !b"-_.".contains(byte)).map(|byte| byte.to_ascii_lowercase()).collect::<Vec<_>>();
    match (one.split_once('/'), other.split_once('/')) {
        (Some((org, name)), Some((other_org, other))) => org.eq_ignore_ascii_case(other_org) && letters(name) == letters(other),
        _ => false,
    }
}

/// One built-in package shipped natively with Cozy, projected from a [`ModelSpec`].
#[derive(Clone, Copy, Debug)]
pub struct BuiltinPackage {
    /// Canonical Hub package name (`_/flux-2`).
    pub package: &'static str,
    /// Additional accepted package names / legacy spellings (`_/flux-3-klein`).
    pub aliases: &'static [&'static str],
    /// Application entrypoint (`module:app`) passed in `executor_api::Start.application`.
    pub application: &'static str,
    /// Human-readable one-line summary (also drives `tool::title`).
    pub summary: &'static str,
    /// Native runtime that executes this package.
    pub runtime: BuiltinRuntime,
    /// Canonical Strassen model family slug (`ModelSpec::family`), when backed by a Strassen plugin.
    pub model_family: Option<&'static str>,
    /// Single-source-of-truth [`ModelSpec`] from [`cozy_model_catalog::CATALOG`].
    pub spec: &'static ModelSpec,
}

const fn eq_str_const(a: &str, b: &str) -> bool {
    let (ab, bb) = (a.as_bytes(), b.as_bytes());
    if ab.len() != bb.len() {
        return false;
    }
    let mut i = 0;
    while i < ab.len() {
        if ab[i] != bb[i] {
            return false;
        }
        i += 1;
    }
    true
}

const fn contains_str_const(list: &[&str], needle: &str) -> bool {
    let mut i = 0;
    while i < list.len() {
        if eq_str_const(list[i], needle) {
            return true;
        }
        i += 1;
    }
    false
}

const fn project_spec(spec: &'static ModelSpec) -> BuiltinPackage {
    let runtime = match spec.runtime {
        RuntimeKind::Strassen => BuiltinRuntime::Strassen,
        RuntimeKind::NativeLlm => BuiltinRuntime::Llm,
    };
    let model_family = match spec.runtime {
        RuntimeKind::Strassen => Some(spec.family),
        RuntimeKind::NativeLlm => None,
    };
    BuiltinPackage {
        package: spec.id,
        aliases: spec.aliases,
        application: spec.application,
        summary: spec.summary,
        runtime,
        model_family,
        spec,
    }
}

impl BuiltinPackage {
    /// The family of its checkpoints as the Hub and their headers spell it (`flux-3-klein`).
    pub fn checkpoint_family(&self) -> Option<&'static str> {
        self.model_family.map(cozy_model_catalog::shared::canonical_tensorfs_family)
    }

    /// Whether this build can run this specific built-in package natively.
    ///
    /// Matches the exact packages compiled and registered in `cozy-runtime`'s
    /// `PluginRegistry::default_builtin()`: migrated `#[entrypoint]` Strassen models in
    /// [`SERVABLE_STRASSEN_PACKAGES`] and native LLMs in [`SERVABLE_LLM_PACKAGES`]. Unmigrated
    /// Strassen models refuse early with `model_unmigrated` and unimplemented LLM families
    /// (`_/qwen3.6`) refuse early with `llm_unavailable` before any download or GPU
    /// rental.
    pub const fn servable(&self) -> Result<(), BuiltinUnavailable> {
        match self.runtime {
            BuiltinRuntime::Strassen => {
                if contains_str_const(SERVABLE_STRASSEN_PACKAGES, self.package) {
                    Ok(())
                } else {
                    Err(BuiltinUnavailable::Unmigrated {
                        package: self.package,
                    })
                }
            }
            BuiltinRuntime::Llm => {
                if contains_str_const(SERVABLE_LLM_PACKAGES, self.package) {
                    Ok(())
                } else {
                    Err(BuiltinUnavailable::Llm(LlmUnavailable))
                }
            }
        }
    }

    /// Display name without the official `_/` prefix (`flux-2`).
    pub fn shown(&self) -> String {
        shown(self.package)
    }

    /// Human-readable package title (`FLUX.3 Klein`, `MiniMax H3`, `Qwen Image 2.1`),
    /// read directly from [`ModelSpec::title`] when declared.
    pub fn title(&self) -> String {
        if !self.spec.title.trim().is_empty() {
            return self.spec.title.trim().to_owned();
        }
        tool::title(&self.shown(), self.summary)
    }

    /// Project the canonical `cozy.package/1` manifest JSON directly from [`Self::spec`], its release
    /// [`crate::RELEASE`], stamping any verified runtime `OperationDescriptor::schema_hash` registered for this
    /// built-in package's entrypoints (`GEMINI-NEXT-11` §4 #6).
    pub fn interface_value(&self) -> Value {
        let mut doc = self.spec.to_package_manifest_json();
        doc["release"] = crate::RELEASE.into();
        stamp_interface_schema_hashes(&mut doc);
        doc
    }

    /// Return this built-in package's pre-cached normalized descriptor (`cl-1495`), performing
    /// zero per-call JSON projection or serialization after first initialization per
    /// [`schema_hash_epoch`].
    pub fn cached_descriptor(&self) -> Arc<CachedBuiltinDescriptor> {
        let all = cached_descriptors();
        all.iter()
            .find(|d| d.package == self.package)
            .cloned()
            .unwrap_or_else(|| Arc::new(build_cached_descriptor(self)))
    }

    /// Look up the verified runtime `OperationDescriptor::schema_hash` (16 lowercase hex chars)
    /// published for `entrypoint` on this built-in package, if registered.
    pub fn schema_hash(&self, entrypoint: &str) -> Option<String> {
        schema_hash(self.package, entrypoint)
    }

    /// Resolve the declarative [`cozy_plugin_spec::EntrypointCapabilities`] for `entrypoint` on
    /// this built-in package (`cl-1499`).
    pub fn entrypoint_capabilities(
        &self,
        entrypoint: &str,
    ) -> cozy_plugin_spec::EntrypointCapabilities {
        self.spec.entrypoint_capabilities(entrypoint)
    }

    /// Parse the projected `cozy.package/1` JSON into a typed [`Interface`].
    pub fn interface(&self) -> Interface {
        let value = self.interface_value();
        Interface::parse(&value)
            .expect("projected built-in package manifest parses cleanly")
    }

    /// All canvas tools (`@app.tool` entrypoints producing media or text) declared by this package.
    pub fn tools(&self) -> Vec<Tool> {
        let interface = self.interface();
        let mut tools = tool::tools_of(self.package, crate::RELEASE, &interface, self.summary);
        let title = self.title();
        for t in &mut tools {
            t.package_title = title.clone();
        }
        tools
    }
}

const BUILTINS_LEN: usize = CATALOG.len();
const BUILTINS_ARRAY: [BuiltinPackage; BUILTINS_LEN] = {
    let mut out = [project_spec(CATALOG[0]); BUILTINS_LEN];
    let mut i = 1;
    while i < BUILTINS_LEN {
        out[i] = project_spec(CATALOG[i]);
        i += 1;
    }
    out
};

/// All built-in Strassen and native LLM packages bundled with Cozy.
pub const BUILTINS: &[BuiltinPackage] = &BUILTINS_ARRAY;

/// Every built-in Strassen and LLM package shipped with Cozy.
pub fn all() -> &'static [BuiltinPackage] {
    BUILTINS
}

/// Normalize a package identifier (`flux-2`, `_/flux-2`, `_/flux-2@0.13.2`) into canonical lowercase `org/name`.
fn normalize_package(raw: &str) -> String {
    let trimmed = raw.trim().split('@').next().unwrap_or_default().trim();
    let lower = trimmed.to_ascii_lowercase();
    if lower.contains('/') {
        lower
    } else if lower.is_empty() {
        String::new()
    } else {
        format!("{ROOT}/{lower}")
    }
}

/// Canonical package key resolving built-in aliases (`flux-3-klein` -> `_/flux.3-klein`).
fn canonical_schema_package(raw: &str) -> String {
    find(raw)
        .map(|b| b.package.to_owned())
        .unwrap_or_else(|| normalize_package(raw))
}

type SchemaHashes = BTreeMap<(String, String), String>;

static BUILT_IN: OnceLock<fn() -> Vec<(String, String, String)>> = OnceLock::new();
static RUNTIME_SCHEMA_HASHES: OnceLock<RwLock<SchemaHashes>> = OnceLock::new();

/// What a built-in package answers to `(package, function, attention kernel, request)` before its weights and the request's files are
/// there: the words it refuses with.
pub type Asked = fn(&str, &str, &str, &serde_json::Value) -> Option<String>;

static ASKED: OnceLock<Asked> = OnceLock::new();

/// Who asks the packages built into this program ([`refuses`]).
pub fn asked_through(ask: Asked) {
    let _ = ASKED.set(ask);
}

/// Why the built-in `package` doesn't take this request, in the words its worker would use once everything is downloaded. None: it
/// takes it, knows nothing yet, or nobody here can ask it.
pub fn refuses(package: &str, function: &str, attention_kernel: &str, request: &serde_json::Value) -> Option<String> {
    ASKED.get().and_then(|ask| ask(find(package)?.package, function, attention_kernel, request))
}

/// Where the hashes of the runtime built into this program come from: read at the first look-up, since building its registry takes
/// tens of milliseconds and most commands look none up.
pub fn schema_hashes_from(built_in: fn() -> Vec<(String, String, String)>) {
    if BUILT_IN.set(built_in).is_ok() {
        if let Some(lock) = RUNTIME_SCHEMA_HASHES.get() {
            let mut map = lock.write().unwrap_or_else(|e| e.into_inner());
            let (_, changed) = insert_schema_hashes(&mut map, built_in());
            drop(map);
            if changed {
                SCHEMA_HASH_EPOCH.fetch_add(1, Ordering::AcqRel);
            }
        } else {
            // Bump epoch so any early `cached_descriptors()` snapshot taken before registration
            // refreshes on next read (triggering lazy `BUILT_IN` initialization).
            SCHEMA_HASH_EPOCH.fetch_add(1, Ordering::AcqRel);
        }
    }
}

/// Pre-cached normalized descriptor for a built-in package (`cl-1495`).
///
/// Built once per [`schema_hash_epoch`] so child dispatch and Wasm invocable discovery incur
/// zero per-call `to_package_manifest_json()` / `serde_json::to_vec` / `serde_json::from_slice`
/// overhead.
#[derive(Debug)]
pub struct CachedBuiltinDescriptor {
    pub package: &'static str,
    pub application: &'static str,
    pub interface: Arc<Value>,
    pub interface_bytes: Arc<[u8]>,
}

fn build_cached_descriptor(builtin: &BuiltinPackage) -> CachedBuiltinDescriptor {
    let value = builtin.interface_value();
    let bytes = serde_json::to_vec(&value).unwrap_or_default();
    CachedBuiltinDescriptor {
        package: builtin.package,
        application: builtin.application,
        interface: Arc::new(value),
        interface_bytes: Arc::from(bytes),
    }
}

static SCHEMA_HASH_EPOCH: AtomicU64 = AtomicU64::new(1);

/// Monotonic epoch bumped whenever [`register_schema_hashes`] changes any built-in schema hash.
pub fn schema_hash_epoch() -> u64 {
    SCHEMA_HASH_EPOCH.load(Ordering::Acquire)
}

/// Pre-cached descriptors for every built-in package (`cl-1495`), refreshed automatically if
/// [`register_schema_hashes`] updates any schema hash.
pub fn cached_descriptors() -> Arc<Vec<Arc<CachedBuiltinDescriptor>>> {
    static CACHE: OnceLock<RwLock<(u64, Arc<Vec<Arc<CachedBuiltinDescriptor>>>)>> = OnceLock::new();
    let epoch = schema_hash_epoch();
    let lock = CACHE.get_or_init(|| {
        let built: Vec<_> = BUILTINS
            .iter()
            .map(|b| Arc::new(build_cached_descriptor(b)))
            .collect();
        RwLock::new((epoch, Arc::new(built)))
    });
    if let Ok(guard) = lock.read()
        && guard.0 == epoch
    {
        return Arc::clone(&guard.1);
    }
    let mut guard = lock.write().unwrap_or_else(|e| e.into_inner());
    let fresh_epoch = schema_hash_epoch();
    if guard.0 != fresh_epoch {
        let built: Vec<_> = BUILTINS
            .iter()
            .map(|b| Arc::new(build_cached_descriptor(b)))
            .collect();
        *guard = (fresh_epoch, Arc::new(built));
    }
    Arc::clone(&guard.1)
}

fn runtime_schema_hashes() -> &'static RwLock<SchemaHashes> {
    RUNTIME_SCHEMA_HASHES.get_or_init(|| {
        let mut hashes = SchemaHashes::new();
        if let Some(built_in) = BUILT_IN.get() {
            let _ = insert_schema_hashes(&mut hashes, built_in());
        }
        RwLock::new(hashes)
    })
}

/// Register verified runtime `OperationDescriptor::schema_hash` values (`(package, entrypoint,
/// 16-hex hash)`) published by `cozy-runtime` (`OperationRegistration`) or parsed via
/// [`crate::registry::Registry::from_describe`] (`GEMINI-NEXT-11` §4 #6, `cr-426`).
pub fn register_schema_hashes<I>(entries: I) -> usize
where
    I: IntoIterator<Item = (String, String, String)>,
{
    let (inserted, changed) = {
        let mut map = runtime_schema_hashes()
            .write()
            .unwrap_or_else(|e| e.into_inner());
        insert_schema_hashes(&mut map, entries)
    };
    if changed {
        SCHEMA_HASH_EPOCH.fetch_add(1, Ordering::AcqRel);
    }
    inserted
}

fn insert_schema_hashes(
    map: &mut SchemaHashes,
    entries: impl IntoIterator<Item = (String, String, String)>,
) -> (usize, bool) {
    let mut inserted = 0usize;
    let mut changed = false;
    for (pkg, ep, hash) in entries {
        let canonical = canonical_schema_package(&pkg);
        let ep_trimmed = ep.trim();
        let Some(norm_hash) = crate::registry::normalize_schema_hash(&hash) else {
            continue;
        };
        if canonical.is_empty() || ep_trimmed.is_empty() {
            continue;
        }
        let prev = map.insert((canonical, ep_trimmed.to_owned()), norm_hash.clone());
        if prev.as_deref() != Some(norm_hash.as_str()) {
            changed = true;
        }
        inserted += 1;
    }
    (inserted, changed)
}

/// Number of built-in `(package, entrypoint)` schema hashes currently published in-process.
pub fn registered_schema_hash_count() -> usize {
    runtime_schema_hashes()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .len()
}

/// Look up the verified runtime `OperationDescriptor::schema_hash` for `(package, entrypoint)`.
pub fn schema_hash(package: &str, entrypoint: &str) -> Option<String> {
    let canonical = canonical_schema_package(package);
    let ep = entrypoint.trim();
    if canonical.is_empty() || ep.is_empty() {
        return None;
    }
    runtime_schema_hashes()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(&(canonical, ep.to_owned()))
        .cloned()
}

/// Look up the verified runtime `OperationDescriptor::schema_hash` by application string
/// (`flux_3_klein:app`, `qwen_image_2:app`, etc.) and entrypoint name.
pub fn schema_hash_for_application(application: &str, entrypoint: &str) -> Option<String> {
    let builtin = find_by_application(application)?;
    schema_hash(builtin.package, entrypoint)
}

/// Stamp `schema_hash` onto functions in a `cozy.package/1` (or normalized) interface document
/// using `lookup(canonical_package, entrypoint_name)` whenever a function omits `schema_hash`.
pub fn stamp_interface_schema_hashes_with(
    interface: &mut Value,
    mut lookup: impl FnMut(&str, &str) -> Option<String>,
) {
    let canonical = interface
        .get("package")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(canonical_schema_package)
        .or_else(|| {
            interface
                .get("application")
                .and_then(Value::as_str)
                .and_then(find_by_application)
                .map(|b| b.package.to_owned())
        });
    let Some(pkg) = canonical.filter(|s| !s.is_empty()) else {
        return;
    };
    for key in ["functions", "entrypoints"] {
        if let Some(arr) = interface.get_mut(key).and_then(Value::as_array_mut) {
            for func in arr {
                let Some(obj) = func.as_object_mut() else {
                    continue;
                };
                if obj
                    .get("schema_hash")
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.is_empty())
                {
                    continue;
                }
                let Some(name) = obj
                    .get("name")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
                else {
                    continue;
                };
                if let Some(hash) = lookup(&pkg, &name) {
                    obj.insert("schema_hash".into(), Value::String(hash));
                }
            }
        }
    }
}

/// Stamp registered runtime `schema_hash` values onto a built-in package interface JSON document.
pub fn stamp_interface_schema_hashes(interface: &mut Value) {
    if registered_schema_hash_count() == 0 {
        return;
    }
    stamp_interface_schema_hashes_with(interface, schema_hash);
}

/// Look up a built-in package by canonical name (`_/flux-2`), short name (`flux-2`), or alias (`flux-3-klein`).
pub fn find(package: &str) -> Option<&'static BuiltinPackage> {
    let needle = normalize_package(package);
    if needle.is_empty() {
        return None;
    }
    BUILTINS.iter().find(|builtin| std::iter::once(&builtin.package).chain(builtin.aliases).any(|name| same_name(name, &needle)))
}

/// Whether Cozy removes `model` (`org/name`, in any release) from a person's own computer only when they say so, whatever it came for:
/// what Qwen4 and MiniMax H3's video and image tools read (cl-1762; Paul, 2026-12-26: "we're almost always going to want qwen-4 on
/// their hard drive, along with minimax h3 video and image").
pub fn stays(model: &str) -> bool {
    ["_/qwen4", "_/minimax-h3", "_/minimax-h3-image"].into_iter().filter_map(find)
        .flat_map(|builtin| builtin.spec.entrypoints.iter().flat_map(|spec| spec.slots.unwrap_or(builtin.spec.slots)))
        .filter_map(|slot| slot.default_ref)
        .any(|held| held.split('@').next().is_some_and(|held| held.eq_ignore_ascii_case(model)))
}

/// Whether one of Cozy's own functions reads `model` (`org/name`) unless told otherwise.
pub fn reads_by_default(model: &str) -> bool {
    BUILTINS.iter()
        .flat_map(|builtin| builtin.spec.entrypoints.iter().flat_map(|spec| spec.slots.unwrap_or(builtin.spec.slots)))
        .filter_map(|slot| slot.default_ref)
        .any(|held| held.split('@').next().is_some_and(|held| held.eq_ignore_ascii_case(model)))
}

/// Look up a built-in package by its `executor_api::Start.application` entrypoint (`flux_2:app`,
/// `h3:app`, `orbit:app`). Only matches `module:attribute` strings so synthetic test labels do not
/// accidentally override explicit schema defaults.
pub fn find_by_application(application: &str) -> Option<&'static BuiltinPackage> {
    let trimmed = application.trim();
    if !trimmed.contains(':') {
        return None;
    }
    BUILTINS
        .iter()
        .find(|builtin| builtin.application.eq_ignore_ascii_case(trimmed))
}

/// Whether `package` names one of Cozy's built-in Strassen/LLM packages.
pub fn is_builtin(package: &str) -> bool {
    find(package).is_some()
}

/// Resolve declarative [`cozy_plugin_spec::EntrypointCapabilities`] for a built-in
/// `(package, entrypoint)` pair (`cl-1499`).
pub fn entrypoint_capabilities(
    package: &str,
    entrypoint: &str,
) -> Option<cozy_plugin_spec::EntrypointCapabilities> {
    find(package).map(|b| b.entrypoint_capabilities(entrypoint))
}

/// All canvas tools across every built-in Strassen and LLM package.
pub fn tools() -> Vec<Tool> {
    BUILTINS.iter().flat_map(BuiltinPackage::tools).collect()
}

/// Look up a single built-in tool by its tool id (`flux-2/image`, `_/flux-2/image`, `orbit/orbit`,
/// or a single-function package name like `orbit`).
pub fn tool_of(tool_id: &str) -> Option<Tool> {
    let plain = node::plain(tool_id.trim());
    let parsed = Published::parse(plain).ok()?;
    let builtin = find(&parsed.package)?;
    let tools = builtin.tools();
    match parsed.function.as_deref() {
        Some(function) => tools.into_iter().find(|tool| tool.function == function),
        None if tools.len() == 1 => tools.into_iter().next(),
        None => None,
    }
}

/// Whether this build can run the built-in callable `tool_id` (`flux.3-klein/image`,
/// `qwen3.5/ask`, `birefnet/remove_background`, `qwen4/ask`); a package that isn't built in is
/// Engine's to judge.
pub fn servable(tool_id: &str) -> Result<(), BuiltinUnavailable> {
    let plain = node::plain(tool_id.trim());
    let package = Published::parse(plain).map_or_else(|_| plain.to_owned(), |parsed| parsed.package);
    find(&package).map_or(Ok(()), BuiltinPackage::servable)
}

/// The model `tool_or_pkg` names, if it left the catalog.
pub fn removed(tool_or_pkg: &str) -> Option<&'static Removed> {
    let plain = node::plain(tool_or_pkg.trim()).trim();
    removed_named(&normalize_package(&Published::parse(plain).map_or_else(|_| plain.to_owned(), |parsed| parsed.package)))
}

fn removed_named(package: &str) -> Option<&'static Removed> {
    REMOVED.iter().find(|model| std::iter::once(&model.package).chain(model.aliases).any(|name| same_name(name, package)))
}

/// Look up a retired-field refusal reason declared by a built-in [`ModelSpec`] for `tool_or_pkg`
/// (`flux-2/image`, `_/minimax-h3/generate@0.29.0`, `minimax-h3`, etc.).
pub fn retired_field_reason(tool_or_pkg: &str, field: &str) -> Option<String> {
    let plain = node::plain(tool_or_pkg.trim());
    let (pkg, ep) = match Published::parse(plain) {
        Ok(parsed) => (parsed.package, parsed.function),
        Err(_) => (plain.to_owned(), None),
    };
    let builtin = find(&pkg)?;
    match builtin.spec.check_retired_field(ep.as_deref(), field) {
        Ok(()) => None,
        Err(cozy_plugin_spec::SchemaError::RetiredField { reason, .. }) => Some(reason),
        Err(_) => None,
    }
}

/// Fills what `input` leaves out of a sampling callable with deterministic plain settings (cr-445),
/// strictly driven by the callable's declared request schema (`max_tokens`, `temperature`, `top_p`,
/// `presence_penalty`, `seed`, and optional `top_k`).
pub fn plain_sampling_for_callable(
    callable: &crate::interface::Callable,
    input: &mut serde_json::Map<String, Value>,
) {
    if !callable.has_field("temperature") || !callable.has_field("max_tokens") {
        return;
    }
    let mut plain = |field: &str, value: Value| {
        if callable.has_field(field) {
            input.entry(field).or_insert(value);
        }
    };
    plain("max_tokens", 1024.into());
    plain("temperature", 0.0.into());
    plain("top_p", 1.0.into());
    plain("presence_penalty", 0.0.into());
    plain("seed", 0.into());
    plain("top_k", 0.into());
}

/// Fills what `input` leaves out of a built-in LLM `ask` target with deterministic plain settings
/// (cr-445), driven by the target callable's declared `cozy.package/1` schema (including `top_k`
/// only when declared by that callable). Unset, they mean the model's own published sampling, which
/// suits a chat; a judge, a router or an enhancer needs the same answer to the same question, and
/// its seed so that answer is reused.
pub fn plain_sampling(target: &str, input: &mut serde_json::Map<String, Value>) {
    let plain_target = node::plain(target.trim());
    let Ok(parsed) = Published::parse(plain_target) else {
        return;
    };
    let Some(builtin) = find(&parsed.package) else {
        return;
    };
    let ep_name = parsed.function.as_deref().unwrap_or("ask");
    let iface = builtin.interface();
    let Some(callable) = iface.callables.iter().find(|c| c.name == ep_name) else {
        return;
    };
    if callable.effective_role() != crate::interface::ToolRole::Llm {
        return;
    }
    plain_sampling_for_callable(callable, input);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn a_removed_model_is_known_by_every_name_it_had() {
        for model in REMOVED {
            for name in std::iter::once(&model.package).chain(model.aliases) {
                assert!(find(name).is_none(), "{name} is in the catalog");
            }
            assert!(model.instead.is_none_or(|tool| tool_of(tool).is_some_and(|found| found.id == tool) && servable(tool).is_ok()), "{:?}", model.instead);
        }
        for name in ["sdxl", "_/sdxl", "SDXL/image", "_/sdxl/image@0.13.2", "stable-diffusion-xl/upscale"] {
            assert_eq!(removed(name).map(|model| model.title), Some("SDXL"), "{name}");
        }
        for (name, title) in [("flux2_klein/image", "FLUX.2 Klein"), ("Qwen_Image/image", "Qwen-Image")] {
            assert_eq!(removed(name).map(|model| model.title), Some(title), "{name}");
        }
        for name in ["acme/sdxl/image", "sdxl/image/generate", "acme/sdxl@1.0.0", "flux.3-klein/image", "ideogram-4-6/image", "qwen3.5/ask", ""] {
            assert_eq!(removed(name), None, "{name}");
        }
    }

    #[test]
    fn all_builtin_manifests_parse_and_produce_tools() {
        assert_eq!(BUILTINS.len(), 16);
        let mut packages = HashSet::new();
        let mut apps = HashSet::new();
        for builtin in BUILTINS {
            assert!(
                packages.insert(builtin.package),
                "duplicate built-in package {}",
                builtin.package
            );
            assert!(
                apps.insert(builtin.application),
                "duplicate built-in application {}",
                builtin.application
            );
            let value = builtin.interface_value();
            assert_eq!(
                crate::interface::format(&value),
                "cozy.package/1",
                "{} must declare cozy.package/1",
                builtin.package
            );
            assert_eq!(
                crate::interface::application(&value),
                Some(builtin.application),
                "{} application mismatch",
                builtin.package
            );
            crate::package_manifest::PackageManifest::validate_for_publish(&value)
                .unwrap_or_else(|errs| {
                    panic!(
                        "{} failed strict cozy.package/1 publish validation: {errs:?}",
                        builtin.package
                    )
                });
            let interface = builtin.interface();
            assert!(
                !interface.callables.is_empty(),
                "{} must expose callables",
                builtin.package
            );
            assert!(
                interface.unavailable.is_empty(),
                "{} has unavailable callables: {:?}",
                builtin.package,
                interface.unavailable
            );
            let tools = builtin.tools();
            if builtin.spec.slots.is_empty() && builtin.spec.canvas.is_none() {
                // Workflow / composable enhancer entrypoints are callable without pretending to be a single model tool.
                assert!(interface.callables.iter().any(|c| !c.internal && !c.calls.is_empty()));
                if builtin.package == "_/prompt-enhancer" {
                    assert!(
                        tools.is_empty(),
                        "{} is a composable enhancer and must not expose a canvas tool",
                        builtin.package
                    );
                }
            } else {
                assert!(!tools.is_empty(), "{} must expose at least one canvas tool", builtin.package);
            }
            for tool in &tools {
                assert!(!tool.id.is_empty());
                assert!(!tool.makes.is_empty());
                assert!(!tool.label.is_empty());
            }
        }
    }

    #[test]
    fn lookup_by_package_alias_and_application() {
        assert_eq!(
            find("flux-3-klein").map(|b| b.package),
            Some("_/flux.3-klein")
        );
        assert_eq!(
            find("_/flux.3-klein@0.13.2").map(|b| b.package),
            Some("_/flux.3-klein")
        );
        assert_eq!(
            find_by_application("h3:app").map(|b| b.package),
            Some("_/minimax-h3")
        );
        assert_eq!(
            find_by_application("flux_3_klein:app").map(|b| b.package),
            Some("_/flux.3-klein")
        );
        assert_eq!(
            find_by_application("qwen_image_2:app").map(|b| b.package),
            Some("_/qwen-image-2")
        );
        assert_eq!(find("qwen4").map(|b| b.package), Some("_/qwen4"));
        assert_eq!(find("_/qwen4").map(|b| b.package), Some("_/qwen4"));
        assert_eq!(find("qwen-4").map(|b| b.package), Some("_/qwen4"));
        assert_eq!(
            find_by_application("qwen4:app").map(|b| b.package),
            Some("_/qwen4")
        );
        assert_eq!(
            find("qwen4").map(|b| b.runtime),
            Some(BuiltinRuntime::Llm)
        );
        assert!(tool_of("flux.3-klein/image").is_some());
        assert!(tool_of("qwen4/write").is_some());
        assert!(tool_of("_/minimax-h3/generate").is_some());
        assert!(tool_of("orbit").is_some());
    }

    #[test]
    fn builtin_image_models_expose_owner_approved_default_megapixels() {
        let check_default = |pkg: &str, ep_name: &str, expected: serde_json::Value| {
            let builtin = find(pkg).unwrap_or_else(|| panic!("missing builtin {pkg}"));
            let parsed = builtin.interface_value();
            let ep = parsed["functions"]
                .as_array()
                .expect("functions array")
                .iter()
                .find(|e| e["name"] == ep_name)
                .unwrap_or_else(|| panic!("{pkg} missing entrypoint {ep_name}"));
            let field = ep["request"]["fields"]
                .as_array()
                .expect("request fields")
                .iter()
                .find(|f| f["name"] == "megapixels")
                .unwrap_or_else(|| panic!("{pkg}/{ep_name} missing megapixels field"));
            assert_eq!(
                field["default"], expected,
                "{pkg}/{ep_name} field default megapixels mismatch"
            );
        };

        // Owner decision (2026-12-18): Default all image generation/edit models to 4 MP
        // (keeping explicit `megapixels` overrides and dedicated `upscale` defaults at 4 MP / 8 MP).
        check_default("qwen-image-2", "generate", serde_json::json!(4));
        check_default("qwen-image-2", "generate_turbo", serde_json::json!(4));
        check_default("qwen-image-2", "image", serde_json::json!(4));
        check_default("qwen-image-2", "upscale", serde_json::json!(4));

        check_default("flux.3-klein", "image", serde_json::json!(4));
        check_default("flux.3-klein", "upscale", serde_json::json!(4));

        check_default("ideogram-4-6", "generate", serde_json::Value::Null);
        check_default("ideogram-4-6", "image", serde_json::json!(4));

        check_default("p-h3-image", "generate", serde_json::Value::Null);
        check_default("p-h3-image", "upscale", serde_json::json!(8));

        check_default("minimax-h3-image", "generate", serde_json::Value::Null);
    }

    #[test]
    fn qwen_image_2_builtin_omits_retired_preserve_and_transparent_toggles() {
        // Owner decision (2026-12-13): hard-cut raw `keep_unchanged` in favor of `<edit:name>`.
        // Owner decision (2026-12-23): remove the `transparent` toggle on qwen-image-2 and retire loudly.
        for (pkg, eps, retired_key) in [
            ("qwen-image-2", &["generate", "generate_turbo", "image"][..], "keep_unchanged"),
            ("qwen-image-2", &["generate", "generate_turbo", "image"][..], "transparent"),
        ] {
            let builtin = find(pkg).unwrap_or_else(|| panic!("missing builtin {pkg}"));
            let parsed = builtin.interface_value();
            assert!(
                parsed["retired_fields"].get(retired_key).is_some(),
                "{pkg} must declare retired_fields.{retired_key}"
            );
            let entrypoints = parsed["functions"].as_array().expect("functions array");
            for ep_name in eps {
                let ep = entrypoints
                    .iter()
                    .find(|e| e["name"] == *ep_name)
                    .unwrap_or_else(|| panic!("{pkg} missing entrypoint {ep_name}"));
                assert!(
                    !ep["request"]["fields"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|f| f["name"] == retired_key),
                    "{pkg}/{ep_name} must not expose retired field `{retired_key}`"
                );
            }
        }
    }

    #[test]
    fn edit_capable_builtins_declare_edit_frame() {
        for (pkg, eps) in [
            ("qwen-image-2", &["generate", "generate_turbo", "image"][..]),
            ("flux.3-klein", &["generate", "generate_turbo", "image"][..]),
            ("ideogram-4-6", &["generate", "image"][..]),
            ("minimax-h3-image", &["generate"][..]),
            ("p-h3-image", &["generate"][..]),
        ] {
            let builtin = find(pkg).unwrap_or_else(|| panic!("missing builtin {pkg}"));
            let parsed = builtin.interface_value();
            let entrypoints = parsed["functions"].as_array().expect("functions array");
            for ep_name in eps {
                let ep = entrypoints
                    .iter()
                    .find(|e| e["name"] == *ep_name)
                    .unwrap_or_else(|| panic!("{pkg} missing entrypoint {ep_name}"));
                let field = ep["request"]["fields"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|f| f["name"] == "edit_frame")
                    .unwrap_or_else(|| panic!("{pkg}/{ep_name} missing edit_frame field"));
                assert_eq!(field["default"], serde_json::Value::Null);
                assert_eq!(field["wire"], "optional");
                assert_eq!(field["extra"]["hidden"], true);
                assert_eq!(field["extra"]["advanced"], true);
            }
            let iface = builtin.interface();
            for ep_name in eps {
                let callable = iface
                    .callables
                    .iter()
                    .find(|c| c.name == *ep_name)
                    .unwrap_or_else(|| panic!("{pkg} parsed interface missing {ep_name}"));
                assert!(
                    callable.field("edit_frame").is_some(),
                    "{pkg}/{ep_name} parsed callable missing edit_frame"
                );
            }
        }
    }

    /// However it's written, one name is one package's.
    #[test]
    fn no_two_packages_have_one_name() {
        let names: Vec<(&str, &str)> = (BUILTINS.iter().map(|held| (held.package, held.aliases)))
            .chain(REMOVED.iter().map(|held| (held.package, held.aliases)))
            .flat_map(|(package, aliases)| std::iter::once(&package).chain(aliases).map(|name| (package, *name)).collect::<Vec<_>>())
            .collect();
        for (package, name) in &names {
            for (other, same) in &names {
                assert!(package == other || !same_name(name, same), "{package} and {other}: {name}, {same}");
            }
        }
        for (name, package) in [("flux_3_klein", "_/flux.3-klein"), ("flux-3.klein", "_/flux.3-klein"), ("qwen-3.5", "_/qwen3.5"), ("_/QWEN-3", "_/qwen3")] {
            assert_eq!(find(name).map(|held| held.package), Some(package), "{name}");
        }
        for name in ["acme/flux.3-klein", "./flux.3-klein", "flux.3-klein/image", "qwen", "-", ""] {
            assert!(find(name).is_none(), "{name}");
        }
    }

    /// `spec/names.json` has every name, built in or removed.
    #[test]
    fn the_file_of_names_is_current() {
        let names: std::collections::BTreeSet<&str> = (BUILTINS.iter().map(|held| (held.package, held.aliases)))
            .chain(REMOVED.iter().map(|held| (held.package, held.aliases)))
            .flat_map(|(package, aliases)| std::iter::once(package).chain(aliases.iter().copied()))
            .map(|name| name.trim_start_matches("_/"))
            .collect();
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/spec/names.json");
        let now = serde_json::to_string_pretty(&names).unwrap() + "\n";
        assert_eq!(std::fs::read_to_string(path).unwrap(), now, "write this to {path}");
    }

    #[test]
    fn recipe_lanes_are_declared_quantize_weights_outputs() {
        for builtin in BUILTINS {
            let doc = builtin.interface_value();
            let recipes = doc["recipes"]
                .as_array()
                .map(Vec::as_slice)
                .unwrap_or_default();
            let quantize_ep = doc["functions"]
                .as_array()
                .and_then(|eps| eps.iter().find(|e| e["name"] == "quantize"));
            let weights_outputs: HashSet<&str> = quantize_ep
                .and_then(|ep| ep["weights_outputs"].as_array())
                .into_iter()
                .flatten()
                .filter_map(|w| w["output_id"].as_str())
                .collect();

            for recipe in recipes {
                let rname = recipe["name"].as_str().unwrap_or("<unnamed>");
                let lane = recipe["lane"].as_str().unwrap_or_default();
                assert!(
                    weights_outputs.contains(lane),
                    "{} recipe {rname} lane {lane:?} missing from quantize.weights_outputs ({weights_outputs:?})",
                    builtin.package
                );
            }
        }

        for pkg in ["qwen3", "qwen3.5"] {
            let doc = find(pkg).expect("qwen builtin").interface_value();
            let lanes: HashSet<&str> = doc["recipes"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(|r| r["lane"].as_str())
                .collect();
            assert_eq!(
                lanes,
                HashSet::from(["q8_0", "q4_k"]),
                "{pkg} lanes mismatch"
            );
        }
        for (pkg, expected_lanes) in [
            ("flux.3-klein", &["fp8", "int8", "nvfp4", "w4a8"][..]),
            ("ideogram-4-6", &["fp8", "int8"][..]),
            ("qwen-image-2", &["int8", "w4a8"][..]),
            ("p-h3-image", &["fp8", "int8", "nvfp4"][..]),
            ("minimax-h3", &["bf16", "fp8", "int8", "nvfp4"][..]),
            ("seedvr2", &["fp8", "int8"][..]),
            ("relayvsr", &["fp8", "int8"][..]),
        ] {
            let doc = find(pkg).expect("strassen builtin").interface_value();
            let lanes: HashSet<&str> = doc["recipes"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(|r| r["lane"].as_str())
                .collect();
            for lane in expected_lanes {
                assert!(
                    lanes.contains(*lane),
                    "{pkg} Strassen recipe lane {lane:?} must stay intact"
                );
            }
        }
    }

    #[test]
    fn force_bf16_components_are_not_quantized_in_builtin_recipes() {
        let ph3 = find("p-h3-image").expect("p-h3-image builtin");
        let ph3_doc = ph3.interface_value();
        let ph3_gen = ph3_doc["functions"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["name"] == "generate")
            .expect("p-h3-image/generate");
        let ph3_exp = ph3_gen["models"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["path"] == "generate.models.expander")
            .expect("p-h3-image/generate missing expander slot");
        assert_eq!(ph3_exp["on_demand"], true);
        assert_eq!(ph3_exp["needs"], "false");
        assert_eq!(ph3_exp["components"], serde_json::json!(["prompt_upsampler"]));

        let f3 = find("flux.3-klein").expect("flux.3-klein builtin");
        let f3_doc = f3.interface_value();
        for ep_name in ["generate", "generate_turbo", "image"] {
            let ep = f3_doc["functions"]
                .as_array()
                .unwrap()
                .iter()
                .find(|e| e["name"] == ep_name)
                .unwrap_or_else(|| panic!("flux.3-klein missing {ep_name}"));
            let exp_path = format!("{ep_name}.models.expander");
            let slot = ep["models"]
                .as_array()
                .unwrap()
                .iter()
                .find(|m| m["path"] == exp_path)
                .unwrap_or_else(|| panic!("flux.3-klein/{ep_name} missing expander slot"));
            assert_eq!(slot["on_demand"], true);
            assert_eq!(slot["needs"], "false");
            assert_eq!(
                slot["default"],
                "black-forest-labs/flux-3-klein-upsampler@0.2.0"
            );
        }

        for recipe in ph3_doc["recipes"].as_array().expect("recipes array") {
            let comps = recipe["plan"]["components"]
                .as_array()
                .expect("plan.components");
            assert!(
                !comps.iter().any(|c| c == "vae"),
                "p-h3-image recipe {} must not quantize force_bf16 vae",
                recipe["name"]
            );
            if let Some(include) = recipe["plan"]["include"].as_array() {
                assert!(
                    !include
                        .iter()
                        .filter_map(|p| p.as_str())
                        .any(|p| p.starts_with("vae.")),
                    "p-h3-image recipe {} must not include vae patterns",
                    recipe["name"]
                );
            }
        }
        assert_eq!(ph3.interface().recipes.len(), 3);

        let h3 = find("minimax-h3").expect("minimax-h3 builtin");
        let h3_doc = h3.interface_value();
        assert!(
            !h3_doc["recipes"]
                .as_array()
                .expect("recipes array")
                .iter()
                .any(|r| r["name"] == "upscaler_int8" || r["name"] == "w4a8"),
            "minimax-h3 must not declare upscaler_int8 (force_bf16) or retired w4a8 recipes"
        );
        assert_eq!(h3.interface().recipes.len(), 5);
    }

    #[test]
    fn qwen_llm_builtins_expose_optional_schema_field_on_ask() {
        for pkg in ["qwen4", "qwen3.5", "qwen3"] {
            let builtin = find(pkg).expect("qwen builtin");
            let interface = builtin.interface();
            let ask = interface
                .callables
                .iter()
                .find(|c| c.name == "ask")
                .unwrap_or_else(|| panic!("{pkg} missing ask entrypoint"));
            let schema_field = ask
                .field("schema")
                .unwrap_or_else(|| panic!("{pkg}/ask missing optional `schema` field"));
            assert_eq!(schema_field.wire, crate::interface::Wire::Optional);
            assert_eq!(schema_field.default, Some(serde_json::Value::Null));
            assert!(
                ask.result.fields.iter().any(|f| f.name == "texts"),
                "{pkg}/ask must preserve `texts` result field"
            );
        }
    }

    #[test]
    fn runtime_wiring_audit_builtins_expose_boxes_and_regions() {
        // FLUX.3 Klein exposes `boxes` and `regions` on generate/turbo/image.
        let klein = find("flux.3-klein").expect("flux.3-klein builtin");
        let klein_iface = klein.interface();
        assert!(klein_iface.unavailable.is_empty());
        for ep_name in ["generate", "generate_turbo", "image"] {
            let c = klein_iface
                .callables
                .iter()
                .find(|c| c.name == ep_name)
                .unwrap_or_else(|| panic!("flux.3-klein missing {ep_name}"));
            assert!(c.field("boxes").is_some(), "flux.3-klein/{ep_name} missing boxes");
            assert!(c.field("regions").is_some(), "flux.3-klein/{ep_name} missing regions");
        }
    }

    #[test]
    fn rgba_transparency_and_matting_builtins_expose_expected_fields() {
        // 1. birefnet exposes optional `output_mode` ("rgba"|"white"|"mask") + `output_format`.
        let biref = find("birefnet").expect("birefnet builtin");
        let biref_iface = biref.interface();
        let rb = biref_iface
            .callables
            .iter()
            .find(|c| c.name == "remove_background")
            .expect("birefnet/remove_background");
        assert!(rb.field("output_mode").is_some());
        assert!(rb.field("output_format").is_some());

        // 2. Owner decision (2026-12-23): qwen-image-2 omits the removed `transparent` toggle and
        //    registers it loudly in `retired_fields` on generate / generate_turbo / image.
        let qwen = find("qwen-image-2").expect("qwen-image-2 builtin");
        let qwen_iface = qwen.interface();
        assert!(
            qwen_iface
                .retired_fields
                .get("transparent")
                .is_some_and(|r| r.contains("birefnet")),
            "qwen-image-2 package must register retired `transparent` field"
        );
        for ep_name in ["generate", "generate_turbo", "image"] {
            let ep = qwen_iface
                .callables
                .iter()
                .find(|c| c.name == ep_name)
                .unwrap_or_else(|| panic!("qwen-image-2 missing {ep_name}"));
            assert!(
                ep.field("transparent").is_none(),
                "qwen-image-2/{ep_name} must not expose removed transparent field"
            );
            assert!(
                ep.retired_fields
                    .get("transparent")
                    .is_some_and(|r| r.contains("birefnet")),
                "qwen-image-2/{ep_name} must register retired transparent field"
            );
        }
    }

    #[test]
    fn prompt_bearing_builtins_use_prompt_and_retire_instructions_and_multibeat() {
        const FORBIDDEN_INPUT_FIELDS: &[&str] = &[
            "instructions",
            "summary",
            "beats",
            "soundscape",
            "music",
        ];

        let mut prompt_bearing_count = 0usize;
        for builtin in BUILTINS {
            let iface = builtin.interface();
            let mut has_prompt_entrypoint = false;

            for callable in &iface.callables {
                let callable_has_prompt = callable.request.fields.iter().any(|f| {
                    f.name != "negative_prompt"
                        && (matches!(f.ty.plain(), crate::interface::Type::Prompt(_))
                            || f.name == "prompt")
                });
                if callable_has_prompt {
                    has_prompt_entrypoint = true;
                }
                for field in &callable.request.fields {
                    assert!(
                        !FORBIDDEN_INPUT_FIELDS.contains(&field.name.as_str()),
                        "{}/{} must not declare retired field {:?}",
                        builtin.package,
                        callable.name,
                        field.name
                    );
                    for alias in field.aliases() {
                        assert!(
                            !matches!(alias, "instructions" | "prompt"),
                            "{}/{}.{} must not alias {:?}",
                            builtin.package,
                            callable.name,
                            field.name,
                            alias
                        );
                    }
                }
                if callable_has_prompt {
                    assert!(
                        callable.retired_fields.contains_key("instructions"),
                        "{}/{} prompt-bearing entrypoint must register `instructions` in retired_fields",
                        builtin.package,
                        callable.name
                    );
                }
            }

            if has_prompt_entrypoint {
                prompt_bearing_count += 1;
                assert!(
                    iface.retired_fields.contains_key("instructions"),
                    "{} prompt-bearing builtin must register `instructions` in retired_fields",
                    builtin.package
                );
                assert!(
                    retired_field_reason(builtin.package, "instructions").is_some(),
                    "{} retired_field_reason must refuse `instructions`",
                    builtin.package
                );
            }
        }
        assert!(prompt_bearing_count >= 9, "expected >=9 prompt-bearing builtins, got {prompt_bearing_count}");

        // MiniMax-H3 hard-cut: single `prompt` + `duration_s` and all 5 retired keys refused loudly.
        let h3 = find("minimax-h3").expect("minimax-h3 builtin");
        let h3_iface = h3.interface();
        for ep in ["generate", "edit"] {
            let callable = h3_iface
                .callables
                .iter()
                .find(|c| c.name == ep)
                .unwrap_or_else(|| panic!("minimax-h3 missing {ep}"));
            assert!(callable.field("prompt").is_some(), "minimax-h3/{ep} must declare `prompt`");
            assert!(callable.field("duration_s").is_some(), "minimax-h3/{ep} must declare `duration_s`");
            for retired in FORBIDDEN_INPUT_FIELDS {
                assert!(
                    callable.retired_fields.contains_key(*retired),
                    "minimax-h3/{ep} must register `{retired}` in retired_fields"
                );
                assert!(
                    retired_field_reason(&format!("minimax-h3/{ep}"), retired).is_some(),
                    "retired_field_reason must refuse `{retired}` on minimax-h3/{ep}"
                );
            }
        }
    }

    #[test]
    fn servable_matches_migrated_runtime_packages_and_refuses_unmigrated_upfront() {
        let mut expected_servable: Vec<&str> = SERVABLE_STRASSEN_PACKAGES
            .iter()
            .chain(SERVABLE_LLM_PACKAGES)
            .copied()
            .collect();
        expected_servable.sort_unstable();
        let mut actual_servable: Vec<&str> = BUILTINS
            .iter()
            .filter(|b| b.servable().is_ok())
            .map(|b| b.package)
            .collect();
        actual_servable.sort_unstable();
        assert_eq!(actual_servable, expected_servable);
        assert_eq!(actual_servable.len(), 16);

        for target in [
            "_/birefnet",
            "birefnet/remove_background",
            "_/character",
            "_/relayvsr",
            "relayvsr/upscale",
            "relay-vsr/upscale",
            "_/seedvr2",
            "seedvr2/upscale",
            "seedvr2/upscale_image",
            "seedvr2-7b/upscale",
            "_/flux.3-klein",
            "flux.3-klein/image",
            "flux-3-klein/generate",
            "_/ideogram-4-6",
            "ideogram-4-6/image",
            "ideogram-4.6/generate",
            "_/ltx-2.5",
            "ltx-2.5/generate",
            "_/qwen-image-2",
            "qwen-image-2/image",
            "_/minimax-h3",
            "minimax-h3/generate",
            "_/orbit",
            "orbit/orbit",
            "_/minimax-h3-image",
            "minimax-h3-image/generate",
            "_/p-h3-image",
            "p-h3-image/generate",
            "_/prompt-enhancer",
            "prompt-enhancer/enhance",
            "_/qwen3.5",
            "qwen3.5/ask",
            "_/qwen3",
            "qwen3/ask",
            "_/qwen4",
            "qwen4/ask",
            "qwen-4/caption",
            // Non-builtin / third-party packages are left for Engine to judge.
            "acme/custom-wasm/run",
        ] {
            assert_eq!(servable(target), Ok(()), "expected `{target}` to be servable");
        }
    }

    #[test]
    fn builtin_schema_hashes_parse_describe_and_stamp_interface_value() {
        // GEMINI-NEXT-11 §4 #6 + cr-426: Built-in packages parse `cozy.describe/1` through the
        // single `api::registry::Registry::from_describe` parser (normalizing 0x prefixes &
        // resolving aliases), reject malformed/zero hashes, and stamp `schema_hash` onto
        // `cozy.package/1` functions while remaining publish-valid.
        let describe_json = serde_json::json!({
            "format": "cozy.describe/1",
            "packages": [
                {
                    "aliases": ["_/flux-3-klein"],
                    "interface": {
                        "package": "_/flux.3-klein",
                        "functions": [
                            { "name": "image", "schema_hash": "0123456789abcdef" },
                            { "name": "upscale", "schema_hash": "0xFEDCBA9876543210" }
                        ]
                    }
                },
                {
                    "interface": {
                        "package": "_/qwen-image-2",
                        "functions": [
                            { "name": "generate", "schema_hash": "1122334455667788" }
                        ]
                    }
                }
            ]
        })
        .to_string();

        let digest = format!("sha256:{}", "0".repeat(64));
        let registry =
            crate::registry::Registry::from_describe(&describe_json, &digest).expect("valid describe JSON");
        assert_eq!(
            registry.schema_hashes(),
            vec![
                ("_/flux.3-klein".to_owned(), "image".to_owned(), "0123456789abcdef".to_owned()),
                ("_/flux.3-klein".to_owned(), "upscale".to_owned(), "fedcba9876543210".to_owned()),
                ("_/qwen-image-2".to_owned(), "generate".to_owned(), "1122334455667788".to_owned()),
            ]
        );

        let klein = find("flux.3-klein").expect("flux.3-klein builtin");
        let mut manifest = klein.interface_value();
        stamp_interface_schema_hashes_with(&mut manifest, |pkg, ep| {
            registry.schema_hash(pkg, ep).map(str::to_owned)
        });
        let funcs = manifest["functions"].as_array().expect("functions array");
        let image_fn = funcs.iter().find(|f| f["name"] == "image").expect("image fn");
        let upscale_fn = funcs.iter().find(|f| f["name"] == "upscale").expect("upscale fn");
        assert_eq!(image_fn["schema_hash"], "0123456789abcdef");
        assert_eq!(upscale_fn["schema_hash"], "fedcba9876543210");
        crate::package_manifest::PackageManifest::validate_for_publish(&manifest)
            .expect("stamped built-in manifest must remain strict cozy.package/1 publish-valid");

        // Zero and non-hex hashes must be rejected loudly by the single describe parser.
        let bad_zero = serde_json::json!({
            "format": "cozy.describe/1",
            "packages": [{
                "interface": {
                    "package": "_/flux.3-klein",
                    "functions": [{ "name": "image", "schema_hash": "0000000000000000" }]
                }
            }]
        })
        .to_string();
        assert!(crate::registry::Registry::from_describe(&bad_zero, &digest).is_err());

        let bad_hex = serde_json::json!({
            "format": "cozy.describe/1",
            "packages": [{
                "interface": {
                    "package": "_/flux.3-klein",
                    "functions": [{ "name": "image", "schema_hash": "not-a-hash" }]
                }
            }]
        })
        .to_string();
        assert!(crate::registry::Registry::from_describe(&bad_hex, &digest).is_err());
    }
}

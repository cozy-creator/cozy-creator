//! Sealed host-only operation dispatch (`DispatchToken`), real schema-derived
//! [`OperationDescriptor`], and unified [`OperationRegistry`] (`cr-444` Spec #1,
//! `review-5400-author.md` S5, `API-REVISION.md` A8/A14/A18).
//!
//! One `#[entrypoint]` declaration feeds BOTH `describe()` AND runtime `dispatch()`.
//! Ordinary packages can NEVER construct [`DispatchToken`] or invoke another package's body
//! directly across crates. Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use std::any::Any;
use std::collections::BTreeMap;
use std::future::Future;
use std::marker::PhantomData;
use std::pin::Pin;

use cozy_plugin_spec::{MediaKind, ModelInputs, SchemaError, StagedInputs};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::author::child::Operation;
use crate::author::facade::Request;
use crate::author::media::{
    Audio, Bounded, Canvas, Image, Mask, Outcome, Prompt, TensorArtifact, Text, Video,
};
use crate::author::needs::Needs;
use crate::author::net::{AuthorError, AuthorResult};
use crate::author::pipeline::OperationId;

/// Sealed host-only capability token required to invoke an `#[entrypoint]` registration thunk.
///
/// Has a private field and NO public constructor anywhere outside `crates/strassen`, and is
/// NEVER exported in `strassen::prelude` or obtainable from `&mut Request<'_>` (`cr-444` Spec #1).
pub struct DispatchToken {
    _sealed: (),
}

impl DispatchToken {
    /// Construct a sealed dispatch token exclusively inside `strassen`.
    #[inline]
    pub(crate) const fn new() -> Self {
        Self { _sealed: () }
    }
}

/// Deterministic canonical wire-schema compatibility hash (`AUDIT.md` / `Codex #5423` item 1).
///
/// Hashes `(package, name, input_schema, output_kind, output_schema, output_selector, media_roles,
/// defaults, ranks)` with sorted JSON object keys — **NEVER** Rust type spellings. Changing any
/// input or output wire field, primitive type (`u64` vs `String`), bounded list element type or
/// limit (`Bounded<Image, 4>` vs `Bounded<Image, 8>`), required flag, default, media role,
/// output selector, or rank mutates the hash; renaming a Rust struct while preserving wire schema
/// produces the exact same hash.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn compute_wire_schema_hash(
    package: &str,
    name: &str,
    input_schema: &Value,
    output_kind: OperationOutputKind,
    output_schema: &Value,
    output_selector: Option<&str>,
    media_roles: &[MediaRoleSpec],
    defaults: &Map<String, Value>,
    ranks: &[usize],
) -> u64 {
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

    fn mix_schema_object(mut h: u64, schema: &Value) -> u64 {
        // Strip the struct-derived `entrypoint` label because the real wire operation `name` is
        // already hashed explicitly; renaming a Rust struct without changing wire fields must
        // preserve `schema_hash` (`AUDIT.md` #2).
        if let Value::Object(map) = schema {
            let mut keys: Vec<&str> = map
                .keys()
                .map(String::as_str)
                .filter(|&k| k != "entrypoint")
                .collect();
            keys.sort_unstable();
            h = mix_bytes(h, b"{");
            h = mix_bytes(h, &(keys.len() as u64).to_le_bytes());
            for k in keys {
                h = mix_bytes(h, k.as_bytes());
                h = mix_json(h, &map[k]);
            }
            mix_bytes(h, b"}")
        } else {
            mix_json(h, schema)
        }
    }

    let mut h = OFFSET;
    h = mix_bytes(h, b"strassen.entrypoint.wire/3");
    h = mix_bytes(h, package.as_bytes());
    h = mix_bytes(h, name.as_bytes());
    h = mix_schema_object(h, input_schema);
    h = mix_bytes(h, output_kind.as_str().as_bytes());
    h = mix_schema_object(h, output_schema);
    match output_selector {
        Some(sel) => {
            h = mix_bytes(h, b"SEL");
            h = mix_bytes(h, sel.as_bytes());
        }
        None => {
            h = mix_bytes(h, b"NOSEL");
        }
    }
    h = mix_bytes(h, &(media_roles.len() as u64).to_le_bytes());
    for mr in media_roles {
        h = mix_bytes(h, mr.field.as_bytes());
        h = mix_bytes(h, mr.kind.as_str().as_bytes());
        h = mix_bytes(h, &[u8::from(mr.is_list), u8::from(mr.required)]);
    }
    let mut def_keys: Vec<&str> = defaults.keys().map(String::as_str).collect();
    def_keys.sort_unstable();
    h = mix_bytes(h, &(def_keys.len() as u64).to_le_bytes());
    for k in def_keys {
        h = mix_bytes(h, k.as_bytes());
        h = mix_json(h, &defaults[k]);
    }
    h = mix_bytes(h, &(ranks.len() as u64).to_le_bytes());
    for &r in ranks {
        h = mix_bytes(h, &(r as u64).to_le_bytes());
    }
    if h == 0 { 1 } else { h }
}

/// Compile-time deterministic FNV-1a 64-bit schema hash helper.
#[doc(hidden)]
pub const fn fnv1a_entrypoint_hash(
    package: &str,
    name: &str,
    input_sig: &str,
    output_sig: &str,
    ranks: &[usize],
) -> u64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    const fn mix_bytes(mut h: u64, bytes: &[u8]) -> u64 {
        let mut i = 0usize;
        while i < bytes.len() {
            h ^= bytes[i] as u64;
            h = h.wrapping_mul(PRIME);
            i += 1;
        }
        h ^= 0xff;
        h.wrapping_mul(PRIME)
    }

    let mut h = OFFSET;
    h = mix_bytes(h, b"strassen.entrypoint/1");
    h = mix_bytes(h, package.as_bytes());
    h = mix_bytes(h, name.as_bytes());
    h = mix_bytes(h, input_sig.as_bytes());
    h = mix_bytes(h, output_sig.as_bytes());
    let mut i = 0usize;
    while i < ranks.len() {
        let bytes = (ranks[i] as u64).to_le_bytes();
        h = mix_bytes(h, &bytes);
        i += 1;
    }
    if h == 0 { 1 } else { h }
}

/// Top-level output kind advertised by an [`OperationDescriptor`] (`cr-444` Spec #1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OperationOutputKind {
    Image,
    Video,
    Audio,
    Text,
    Mask,
    Tensor,
    Json,
    Structured,
}

impl OperationOutputKind {
    #[inline]
    pub const fn default_selector(self) -> Option<&'static str> {
        match self {
            Self::Image => Some("image"),
            Self::Video => Some("video"),
            Self::Audio => Some("audio"),
            Self::Text => Some("text"),
            Self::Mask => Some("mask"),
            Self::Tensor => Some("tensor"),
            Self::Json | Self::Structured => None,
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Video => "video",
            Self::Audio => "audio",
            Self::Text => "text",
            Self::Mask => "mask",
            Self::Tensor => "tensor",
            Self::Json => "json",
            Self::Structured => "structured",
        }
    }
}

/// Declared media role extracted from an operation's typed input schema.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MediaRoleSpec {
    pub field: String,
    pub kind: MediaKind,
    pub is_list: bool,
    pub required: bool,
}

/// Real schema-derived operation descriptor emitted by `#[entrypoint]` (`cr-444` Spec #1).
///
/// Replaces `std::any::type_name` placeholders with the exact wire input schema, output kind,
/// media roles, defaults, multi-GPU rank restrictions, optional descriptive `enhance` metadata,
/// and schema hash.
#[derive(Debug, Clone, PartialEq)]
pub struct OperationDescriptor {
    pub package: &'static str,
    pub name: &'static str,
    pub summary: &'static str,
    pub schema_hash: u64,
    pub input_schema: Value,
    pub output_kind: OperationOutputKind,
    /// Exact wire schema of the operation's result type (`Codex #5423` item 1).
    pub output_schema: Value,
    /// Optional Engine result envelope selector (`"image"`, `"images"`, `"video"`, etc.).
    pub output_selector: Option<&'static str>,
    pub media_roles: Vec<MediaRoleSpec>,
    pub defaults: Map<String, Value>,
    pub ranks: &'static [usize],
    /// Purely optional descriptive metadata naming a suggested prompt enhancer operation
    /// (zero implicit call-service enhancement per `5187cc69d`).
    pub enhance: Option<OperationId>,
    pub has_needs: bool,
}

impl OperationDescriptor {
    /// Canonical `OperationId` (`(package, name)`).
    #[inline]
    pub const fn id(&self) -> OperationId {
        OperationId::new(self.package, self.name)
    }

    /// Emit a canonical `cozy.package/1`-compatible function entry JSON object directly from this
    /// single declaration (`cr-444` Spec #1 — zero second catalog).
    pub fn to_package_function_json(&self) -> Value {
        let mut func = Map::new();
        func.insert("name".into(), Value::String(self.name.to_owned()));
        func.insert("module".into(), Value::String(self.package.to_owned()));
        func.insert("export".into(), Value::String(self.name.to_owned()));
        if !self.summary.is_empty() {
            func.insert("description".into(), Value::String(self.summary.to_owned()));
        }
        func.insert(
            "schema_hash".into(),
            Value::String(format!("{:016x}", self.schema_hash)),
        );
        func.insert("request".into(), self.input_schema.clone());
        func.insert(
            "result".into(),
            json!({
                "kind": self.output_kind.as_str(),
                "schema": self.output_schema,
            }),
        );
        if let Some(selector) = self.output_selector {
            func.insert("output_selector".into(), Value::String(selector.to_owned()));
        }
        if !self.media_roles.is_empty() {
            func.insert("media_roles".into(), json!(self.media_roles));
        }
        if !self.defaults.is_empty() {
            func.insert("defaults".into(), Value::Object(self.defaults.clone()));
        }
        if !self.ranks.is_empty() {
            func.insert("parallel_degrees".into(), json!(self.ranks));
        }
        if let Some(enh) = self.enhance {
            func.insert(
                "enhance".into(),
                json!({ "package": enh.package, "operation": enh.operation }),
            );
        }
        if self.has_needs {
            func.insert("has_needs".into(), Value::Bool(true));
        }
        Value::Object(func)
    }
}

/// Sealed invoke function pointer type emitted inside [`OperationRegistration`].
pub type EntrypointInvokeFn =
    for<'t, 'a, 'r> fn(
        &'t DispatchToken,
        &'a mut Request<'r>,
        Value,
    ) -> Pin<Box<dyn Future<Output = AuthorResult<Value>> + 'a>>;

/// Decode a normalized wire JSON payload ONCE into a boxed concrete `#input_ty` (`cr-455`).
pub type EntrypointDecodeFn =
    fn(Value) -> std::result::Result<Box<dyn Any + Send + Sync>, SchemaError>;

/// Resolve all `StagedMedia` / `PromptInput` references in a decoded `#input_ty` in-place (`cr-455`).
pub type EntrypointResolveStagedFn =
    fn(&mut (dyn Any + Send + Sync), &StagedInputs) -> std::result::Result<(), SchemaError>;

/// Sealed invoke taking an ALREADY-DECODED boxed `#input_ty` — ZERO JSON re-parsing (`cr-455`).
pub type EntrypointInvokeTypedFn =
    for<'t, 'a, 'r> fn(
        &'t DispatchToken,
        &'a mut Request<'r>,
        Box<dyn Any + Send + Sync>,
    ) -> Pin<Box<dyn Future<Output = AuthorResult<Value>> + 'a>>;

/// Pure pre-load needs evaluation function pointer emitted when `#[entrypoint(needs = f)]` is set.
pub type EntrypointNeedsFn = fn(Value) -> AuthorResult<Needs>;

/// Single static registration record emitted by `#[entrypoint]` feeding BOTH `describe()` AND
/// runtime `dispatch()` (`cr-444` Spec #1, `cr-455` typed boundary).
pub struct OperationRegistration {
    pub package: &'static str,
    pub name: &'static str,
    pub schema_hash_fn: fn() -> u64,
    pub descriptor: fn() -> OperationDescriptor,
    pub invoke: EntrypointInvokeFn,
    pub decode_input: EntrypointDecodeFn,
    pub resolve_staged: EntrypointResolveStagedFn,
    pub invoke_typed: EntrypointInvokeTypedFn,
    pub needs: Option<EntrypointNeedsFn>,
    pub ranks: &'static [usize],
    pub enhance: Option<OperationId>,
}

impl OperationRegistration {
    #[inline]
    pub fn schema_hash(&self) -> u64 {
        (self.schema_hash_fn)()
    }
}

impl std::fmt::Debug for OperationRegistration {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OperationRegistration")
            .field("package", &self.package)
            .field("name", &self.name)
            .field("schema_hash", &format_args!("{:#018x}", self.schema_hash()))
            .field("ranks", &self.ranks)
            .field("enhance", &self.enhance)
            .field("has_needs", &self.needs.is_some())
            .finish()
    }
}

/// Single authoritative runtime registry of `#[entrypoint]` operations (`cr-444` Spec #1).
///
/// External packages register `&pkg::<OP>_REGISTRATION`; the same registry drives package
/// discovery (`describe*`), schema-hash validation, pre-Load `needs` evaluation, and sealed
/// `DispatchToken`-gated runtime dispatch.
#[derive(Default, Clone)]
pub struct OperationRegistry {
    entries: BTreeMap<(String, String), &'static OperationRegistration>,
}

impl std::fmt::Debug for OperationRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OperationRegistry")
            .field("operations", &self.entries.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl OperationRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register one `#[entrypoint]` operation, rejecting empty or duplicate `(package, name)`.
    pub fn register(&mut self, reg: &'static OperationRegistration) -> AuthorResult<()> {
        if reg.package.trim().is_empty() || reg.name.trim().is_empty() {
            return Err(AuthorError::InvalidOp {
                op: "OperationRegistry::register".into(),
                detail: "package and operation name must be non-empty".into(),
            });
        }
        let key = (reg.package.to_owned(), reg.name.to_owned());
        if self.entries.contains_key(&key) {
            return Err(AuthorError::InvalidOp {
                op: "OperationRegistry::register".into(),
                detail: format!("duplicate operation '{}.{}'", reg.package, reg.name),
            });
        }
        let desc = (reg.descriptor)();
        let reg_hash = reg.schema_hash();
        if desc.schema_hash != reg_hash {
            return Err(AuthorError::SchemaMismatch {
                op: format!("{}.{}", reg.package, reg.name),
                expected: reg_hash,
                actual: desc.schema_hash,
            });
        }
        self.entries.insert(key, reg);
        Ok(())
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn get(&self, package: &str, name: &str) -> Option<&'static OperationRegistration> {
        self.entries
            .get(&(package.to_owned(), name.to_owned()))
            .copied()
    }

    /// Describe a single registered operation.
    pub fn describe(&self, package: &str, name: &str) -> Option<OperationDescriptor> {
        self.get(package, name).map(|reg| (reg.descriptor)())
    }

    /// Describe every registered operation in deterministic `(package, name)` order.
    pub fn describe_all(&self) -> Vec<OperationDescriptor> {
        self.entries
            .values()
            .map(|reg| (reg.descriptor)())
            .collect()
    }

    /// Emit a `cozy.package/1`-shaped manifest JSON object for all operations registered under `package`.
    pub fn describe_package_json(&self, package: &str) -> Option<Value> {
        let funcs: Vec<Value> = self
            .entries
            .iter()
            .filter(|((pkg, _), _)| pkg == package)
            .map(|(_, reg)| (reg.descriptor)().to_package_function_json())
            .collect();
        if funcs.is_empty() {
            return None;
        }
        let canonical_pkg = if package.contains('/') {
            package.to_owned()
        } else {
            format!("_/{package}")
        };
        Some(json!({
            "format": cozy_plugin_spec::PACKAGE_FORMAT,
            "package": canonical_pkg,
            "functions": funcs,
        }))
    }

    /// Emit a `cozy.describe/1` JSON document covering every package registered in this registry.
    pub fn describe_document_json(&self) -> Value {
        let mut by_pkg: BTreeMap<&str, Vec<Value>> = BTreeMap::new();
        for reg in self.entries.values() {
            by_pkg
                .entry(reg.package)
                .or_default()
                .push((reg.descriptor)().to_package_function_json());
        }
        let packages: Vec<Value> = by_pkg
            .into_iter()
            .map(|(pkg, funcs)| {
                let canonical = if pkg.contains('/') {
                    pkg.to_owned()
                } else {
                    format!("_/{pkg}")
                };
                json!({
                    "aliases": [pkg],
                    "application": format!("{pkg}:app"),
                    "interface": {
                        "format": cozy_plugin_spec::PACKAGE_FORMAT,
                        "package": canonical,
                        "functions": funcs,
                    },
                    "revision": 1,
                    "updated_at": "",
                })
            })
            .collect();
        json!({
            "format": "cozy.describe/1",
            "packages": packages,
        })
    }

    /// Validate that `op` is registered and (when `op.schema_hash() != 0`) matches the registered
    /// `schema_hash` (`cr-444` Spec #1 / `review-5400-author.md` S5).
    pub fn validate_operation<I, O>(
        &self,
        op: Operation<I, O>,
    ) -> AuthorResult<&'static OperationRegistration> {
        let reg = self
            .get(op.module(), op.export())
            .ok_or_else(|| AuthorError::InvalidOp {
                op: "OperationRegistry::validate_operation".into(),
                detail: format!("unregistered operation '{}.{}'", op.module(), op.export()),
            })?;
        let reg_hash = reg.schema_hash();
        if op.schema_hash() != 0 && reg_hash != op.schema_hash() {
            return Err(AuthorError::SchemaMismatch {
                op: format!("{}.{}", op.module(), op.export()),
                expected: reg_hash,
                actual: op.schema_hash(),
            });
        }
        Ok(reg)
    }

    /// Evaluate the operation's declared `#[entrypoint(needs = f)]` on a wire payload before Ready.
    pub fn evaluate_needs(
        &self,
        package: &str,
        name: &str,
        payload: Value,
    ) -> AuthorResult<Option<Needs>> {
        let reg = self
            .get(package, name)
            .ok_or_else(|| AuthorError::InvalidOp {
                op: "OperationRegistry::evaluate_needs".into(),
                detail: format!("unregistered operation '{package}.{name}'"),
            })?;
        match reg.needs {
            Some(f) => {
                let needs = f(payload)?;
                needs.validate()?;
                Ok(Some(needs))
            }
            None => Ok(None),
        }
    }

    /// Host-only sealed dispatch of a registered operation (`review-5400-delta` §2 #4 & §4 #11).
    ///
    /// Requires a host-minted [`DispatchToken`] (never exported in `strassen::prelude` or
    /// obtainable from `&mut Request<'_>`) so ordinary model crates cannot construct an
    /// `OperationRegistry` and bypass Engine scheduling.
    #[doc(hidden)]
    pub fn dispatch<'a, 'r>(
        &self,
        token: &DispatchToken,
        package: &str,
        name: &str,
        expected_schema_hash: Option<u64>,
        req: &'a mut Request<'r>,
        payload: Value,
    ) -> Pin<Box<dyn Future<Output = AuthorResult<Value>> + 'a>> {
        let reg = match self.get(package, name) {
            Some(r) => r,
            None => {
                let msg = format!("unregistered operation '{package}.{name}'");
                return Box::pin(async move {
                    Err(AuthorError::InvalidOp {
                        op: "OperationRegistry::dispatch".into(),
                        detail: msg,
                    })
                });
            }
        };
        let actual = reg.schema_hash();
        if let Some(expected) = expected_schema_hash
            && expected != 0
            && actual != expected
        {
            let op_label = format!("{package}.{name}");
            return Box::pin(async move {
                Err(AuthorError::SchemaMismatch {
                    op: op_label,
                    expected,
                    actual,
                })
            });
        }
        (reg.invoke)(token, req, payload)
    }

    /// Host-only sealed dispatch passing an ALREADY-DECODED, staged-resolved boxed `#input_ty`
    /// straight into `#[entrypoint]` with ZERO JSON re-parsing (`cr-455`).
    #[doc(hidden)]
    pub fn dispatch_decoded<'a, 'r>(
        &self,
        token: &DispatchToken,
        package: &str,
        name: &str,
        expected_schema_hash: Option<u64>,
        req: &'a mut Request<'r>,
        decoded: Box<dyn Any + Send + Sync>,
    ) -> Pin<Box<dyn Future<Output = AuthorResult<Value>> + 'a>> {
        let reg = match self.get(package, name) {
            Some(r) => r,
            None => {
                let msg = format!("unregistered operation '{package}.{name}'");
                return Box::pin(async move {
                    Err(AuthorError::InvalidOp {
                        op: "OperationRegistry::dispatch_decoded".into(),
                        detail: msg,
                    })
                });
            }
        };
        let actual = reg.schema_hash();
        if let Some(expected) = expected_schema_hash
            && expected != 0
            && actual != expected
        {
            let op_label = format!("{package}.{name}");
            return Box::pin(async move {
                Err(AuthorError::SchemaMismatch {
                    op: op_label,
                    expected,
                    actual,
                })
            });
        }
        (reg.invoke_typed)(token, req, decoded)
    }

    /// Host-only sealed typed dispatch through this registry validating `op.schema_hash()`
    /// (`review-5400-delta` §2 #4 & §4 #11).
    #[doc(hidden)]
    pub fn dispatch_typed<'a, 'r, I, O>(
        &self,
        token: &DispatchToken,
        op: Operation<I, O>,
        req: &'a mut Request<'r>,
        input: I,
    ) -> Pin<Box<dyn Future<Output = AuthorResult<O>> + 'a>>
    where
        O: DeserializeOwned + 'a,
    {
        let payload = match op
            .encode_input(&input)
            .and_then(|s| serde_json::from_str::<Value>(&s).map_err(|e| e.to_string()))
        {
            Ok(v) => v,
            Err(e) => {
                let msg = format!("{}.{}: {e}", op.module(), op.export());
                return Box::pin(async move { Err(AuthorError::ChildSerialization(msg)) });
            }
        };
        let expected_hash = (op.schema_hash() != 0).then_some(op.schema_hash());
        let fut = self.dispatch(token, op.module(), op.export(), expected_hash, req, payload);
        let op_label = format!("{}.{}", op.module(), op.export());
        Box::pin(async move {
            let raw = fut.await?;
            serde_json::from_value::<O>(raw)
                .map_err(|e| AuthorError::ChildSerialization(format!("{op_label}: {e}")))
        })
    }
}

// ============================================================================
// Exact Wire Schema System & Autoref Probes for `#[entrypoint]` (`Codex #5423` item 1)
//
// Every input and output type in `#[entrypoint]` MUST provide an exact wire schema
// (`ModelInputs` or `WireSchema`). Opaque fallback records are rejected at compile time.
// ============================================================================

/// Exact wire schema trait for all representable non-`ModelInputs` I/O types (primitives, media
/// handles, bounded/unbounded containers, outcomes, and `#[derive(WireSchema)]` records).
pub trait WireSchema {
    /// Canonical JSON wire schema independent of Rust struct spellings.
    fn wire_schema_json() -> Value;

    /// Coarse top-level output kind advertised in [`OperationDescriptor::output_kind`].
    fn wire_output_kind() -> OperationOutputKind {
        OperationOutputKind::Structured
    }

    /// Optional Engine result envelope selector (`"image"`, `"images"`, `"video"`, etc.).
    fn wire_output_selector() -> Option<&'static str> {
        Self::wire_output_kind().default_selector()
    }

    /// Declared staged media roles when used as an entrypoint input.
    fn wire_media_roles() -> Vec<MediaRoleSpec> {
        Vec::new()
    }
}

impl WireSchema for () {
    fn wire_schema_json() -> Value {
        json!({ "type": "null" })
    }
    fn wire_output_kind() -> OperationOutputKind {
        OperationOutputKind::Json
    }
}
impl WireSchema for bool {
    fn wire_schema_json() -> Value {
        json!({ "type": "bool" })
    }
    fn wire_output_kind() -> OperationOutputKind {
        OperationOutputKind::Json
    }
}
impl WireSchema for String {
    fn wire_schema_json() -> Value {
        json!({ "type": "string" })
    }
    fn wire_output_kind() -> OperationOutputKind {
        OperationOutputKind::Json
    }
}
impl WireSchema for Value {
    fn wire_schema_json() -> Value {
        json!({ "type": "json_any" })
    }
    fn wire_output_kind() -> OperationOutputKind {
        OperationOutputKind::Json
    }
}

macro_rules! impl_scalar_wire_schema {
    ($kind:literal, $bits:literal, $ty:ty) => {
        impl WireSchema for $ty {
            fn wire_schema_json() -> Value {
                json!({ "type": $kind, "bits": $bits })
            }
            fn wire_output_kind() -> OperationOutputKind {
                OperationOutputKind::Json
            }
        }
    };
}

impl_scalar_wire_schema!("int", 8, i8);
impl_scalar_wire_schema!("int", 16, i16);
impl_scalar_wire_schema!("int", 32, i32);
impl_scalar_wire_schema!("int", 64, i64);
impl_scalar_wire_schema!("int", 64, isize);
impl_scalar_wire_schema!("uint", 8, u8);
impl_scalar_wire_schema!("uint", 16, u16);
impl_scalar_wire_schema!("uint", 32, u32);
impl_scalar_wire_schema!("uint", 64, u64);
impl_scalar_wire_schema!("uint", 64, usize);
impl_scalar_wire_schema!("float", 32, f32);
impl_scalar_wire_schema!("float", 64, f64);

impl WireSchema for Image {
    fn wire_schema_json() -> Value {
        json!({ "asset": "image" })
    }
    fn wire_output_kind() -> OperationOutputKind {
        OperationOutputKind::Image
    }
    fn wire_media_roles() -> Vec<MediaRoleSpec> {
        vec![MediaRoleSpec {
            field: "input".into(),
            kind: MediaKind::Image,
            is_list: false,
            required: true,
        }]
    }
}
impl WireSchema for Mask {
    fn wire_schema_json() -> Value {
        json!({ "asset": "mask" })
    }
    fn wire_output_kind() -> OperationOutputKind {
        OperationOutputKind::Mask
    }
    fn wire_media_roles() -> Vec<MediaRoleSpec> {
        vec![MediaRoleSpec {
            field: "input".into(),
            kind: MediaKind::Image,
            is_list: false,
            required: true,
        }]
    }
}
impl WireSchema for Video {
    fn wire_schema_json() -> Value {
        json!({ "asset": "video" })
    }
    fn wire_output_kind() -> OperationOutputKind {
        OperationOutputKind::Video
    }
    fn wire_media_roles() -> Vec<MediaRoleSpec> {
        vec![MediaRoleSpec {
            field: "input".into(),
            kind: MediaKind::Video,
            is_list: false,
            required: true,
        }]
    }
}
impl WireSchema for Audio {
    fn wire_schema_json() -> Value {
        json!({ "asset": "audio" })
    }
    fn wire_output_kind() -> OperationOutputKind {
        OperationOutputKind::Audio
    }
    fn wire_media_roles() -> Vec<MediaRoleSpec> {
        vec![MediaRoleSpec {
            field: "input".into(),
            kind: MediaKind::Audio,
            is_list: false,
            required: true,
        }]
    }
}
impl WireSchema for Text {
    fn wire_schema_json() -> Value {
        json!({ "asset": "text" })
    }
    fn wire_output_kind() -> OperationOutputKind {
        OperationOutputKind::Text
    }
}
impl WireSchema for TensorArtifact {
    fn wire_schema_json() -> Value {
        json!({ "asset": "tensor" })
    }
    fn wire_output_kind() -> OperationOutputKind {
        OperationOutputKind::Tensor
    }
}
impl WireSchema for Canvas {
    fn wire_schema_json() -> Value {
        json!({
            "kind": "record",
            "fields": [
                { "name": "width", "schema": { "type": "uint", "bits": 32 } },
                { "name": "height", "schema": { "type": "uint", "bits": 32 } }
            ]
        })
    }
}
impl WireSchema for Prompt {
    fn wire_schema_json() -> Value {
        json!({ "prompt": { "kinds": ["image"], "enhance": true } })
    }
    fn wire_media_roles() -> Vec<MediaRoleSpec> {
        vec![MediaRoleSpec {
            field: "references".into(),
            kind: MediaKind::Image,
            is_list: true,
            required: false,
        }]
    }
}
impl<T: WireSchema> WireSchema for Option<T> {
    fn wire_schema_json() -> Value {
        json!({ "optional": T::wire_schema_json() })
    }
    fn wire_output_selector() -> Option<&'static str> {
        T::wire_output_selector()
    }
    fn wire_media_roles() -> Vec<MediaRoleSpec> {
        T::wire_media_roles()
            .into_iter()
            .map(|mut r| {
                r.required = false;
                r
            })
            .collect()
    }
}
impl<T: WireSchema> WireSchema for Vec<T> {
    fn wire_schema_json() -> Value {
        json!({ "list": T::wire_schema_json() })
    }
    fn wire_output_selector() -> Option<&'static str> {
        match T::wire_output_kind() {
            OperationOutputKind::Image => Some("images"),
            OperationOutputKind::Video => Some("videos"),
            OperationOutputKind::Audio => Some("audios"),
            _ => None,
        }
    }
    fn wire_media_roles() -> Vec<MediaRoleSpec> {
        T::wire_media_roles()
            .into_iter()
            .map(|mut r| {
                r.is_list = true;
                r
            })
            .collect()
    }
}
impl<T: WireSchema, const N: usize> WireSchema for [T; N] {
    fn wire_schema_json() -> Value {
        json!({ "array": T::wire_schema_json(), "len": N })
    }
}
impl<T: WireSchema, const N: usize> WireSchema for Bounded<T, N> {
    fn wire_schema_json() -> Value {
        json!({ "list": T::wire_schema_json(), "max_items": N })
    }
    fn wire_output_selector() -> Option<&'static str> {
        match T::wire_output_kind() {
            OperationOutputKind::Image => Some("images"),
            OperationOutputKind::Video => Some("videos"),
            OperationOutputKind::Audio => Some("audios"),
            _ => None,
        }
    }
    fn wire_media_roles() -> Vec<MediaRoleSpec> {
        T::wire_media_roles()
            .into_iter()
            .map(|mut r| {
                r.is_list = true;
                r
            })
            .collect()
    }
}
impl<T: WireSchema> WireSchema for Outcome<T> {
    fn wire_schema_json() -> Value {
        json!({ "outcome": T::wire_schema_json() })
    }
    fn wire_output_selector() -> Option<&'static str> {
        T::wire_output_selector()
    }
}
impl<A: WireSchema, B: WireSchema> WireSchema for (A, B) {
    fn wire_schema_json() -> Value {
        json!({ "tuple": [A::wire_schema_json(), B::wire_schema_json()] })
    }
}
impl<A: WireSchema, B: WireSchema, C: WireSchema> WireSchema for (A, B, C) {
    fn wire_schema_json() -> Value {
        json!({
            "tuple": [
                A::wire_schema_json(),
                B::wire_schema_json(),
                C::wire_schema_json()
            ]
        })
    }
}

/// 2-tier strict autoref probe extracting exact input schema from `ModelInputs` or `WireSchema`.
/// Opaque structs implementing neither trait fail to compile (`Codex #5423` item 1).
#[doc(hidden)]
pub struct PayloadSchemaProbe<T>(pub PhantomData<fn() -> T>);

#[doc(hidden)]
pub trait ModelInputsPayloadSchema<T> {
    fn input_schema(&self) -> Value;
    fn media_roles(&self) -> Vec<MediaRoleSpec>;
    fn defaults(&self) -> Map<String, Value>;
    fn summary(&self) -> &'static str;
}

impl<T: ModelInputs> ModelInputsPayloadSchema<T> for &PayloadSchemaProbe<T> {
    fn input_schema(&self) -> Value {
        T::wire_schema_json()
    }
    fn media_roles(&self) -> Vec<MediaRoleSpec> {
        T::runtime_fields()
            .into_iter()
            .filter_map(|f| {
                f.media_kind.map(|kind| MediaRoleSpec {
                    field: f.name.to_owned(),
                    kind,
                    is_list: f.is_list || f.is_prompt,
                    required: f.required,
                })
            })
            .collect()
    }
    fn defaults(&self) -> Map<String, Value> {
        let mut out = Map::new();
        for f in T::runtime_fields() {
            if let Some(d) = f.default {
                out.insert(f.name.to_owned(), d);
            }
        }
        out
    }
    fn summary(&self) -> &'static str {
        T::SUMMARY
    }
}

#[doc(hidden)]
pub trait WireSchemaPayloadProbe<T> {
    fn input_schema(&self) -> Value;
    fn media_roles(&self) -> Vec<MediaRoleSpec>;
    fn defaults(&self) -> Map<String, Value>;
    fn summary(&self) -> &'static str;
}

impl<T: WireSchema> WireSchemaPayloadProbe<T> for PayloadSchemaProbe<T> {
    fn input_schema(&self) -> Value {
        T::wire_schema_json()
    }
    fn media_roles(&self) -> Vec<MediaRoleSpec> {
        T::wire_media_roles()
    }
    fn defaults(&self) -> Map<String, Value> {
        Map::new()
    }
    fn summary(&self) -> &'static str {
        ""
    }
}

/// 2-tier strict autoref probe extracting exact output kind, schema, and selector from
/// `ModelInputs` or `WireSchema`. Opaque fallback outputs fail to compile (`Codex #5423` item 1).
#[doc(hidden)]
pub struct OutputSchemaProbe<T>(pub PhantomData<fn() -> T>);

#[doc(hidden)]
pub trait ModelInputsOutputSchema<T> {
    fn output_kind(&self) -> OperationOutputKind;
    fn output_schema(&self) -> Value;
    fn output_selector(&self) -> Option<&'static str>;
}

impl<T: ModelInputs> ModelInputsOutputSchema<T> for &OutputSchemaProbe<T> {
    fn output_kind(&self) -> OperationOutputKind {
        OperationOutputKind::Structured
    }
    fn output_schema(&self) -> Value {
        let mut v = T::wire_schema_json();
        if let Value::Object(ref mut map) = v {
            map.remove("entrypoint");
        }
        v
    }
    fn output_selector(&self) -> Option<&'static str> {
        None
    }
}

#[doc(hidden)]
pub trait WireSchemaOutputProbe<T> {
    fn output_kind(&self) -> OperationOutputKind;
    fn output_schema(&self) -> Value;
    fn output_selector(&self) -> Option<&'static str>;
}

impl<T: WireSchema> WireSchemaOutputProbe<T> for OutputSchemaProbe<T> {
    fn output_kind(&self) -> OperationOutputKind {
        T::wire_output_kind()
    }
    fn output_schema(&self) -> Value {
        T::wire_schema_json()
    }
    fn output_selector(&self) -> Option<&'static str> {
        T::wire_output_selector()
    }
}

/// 3-tier autoref probe decoding wire JSON inputs inside `#[entrypoint]` thunks:
/// 1. `ModelInputs::from_wire_value` (strict validation without requiring `#[derive(Deserialize)]`),
/// 2. `()` accepting `null` or `{}`,
/// 3. `serde_json::from_value` for scalars, artifacts, and custom `DeserializeOwned` structs.
#[doc(hidden)]
pub struct InputDecodeProbe<T>(pub PhantomData<fn() -> T>);

#[doc(hidden)]
pub trait ModelInputsInputDecode<T> {
    fn decode_input(&self, op: &str, value: Value) -> AuthorResult<T>;
}

impl<T: ModelInputs> ModelInputsInputDecode<T> for &&InputDecodeProbe<T> {
    fn decode_input(&self, op: &str, value: Value) -> AuthorResult<T> {
        T::from_wire_value(value).map_err(|e| AuthorError::InvalidOp {
            op: op.into(),
            detail: e.to_string(),
        })
    }
}

#[doc(hidden)]
pub trait UnitInputDecode<T> {
    fn decode_input(&self, op: &str, value: Value) -> AuthorResult<T>;
}

impl UnitInputDecode<()> for &InputDecodeProbe<()> {
    fn decode_input(&self, op: &str, value: Value) -> AuthorResult<()> {
        match value {
            Value::Null => Ok(()),
            Value::Object(map) if map.is_empty() => Ok(()),
            other => Err(AuthorError::ChildSerialization(format!(
                "{op}: expected null or empty object for unit input, got {other}"
            ))),
        }
    }
}

#[doc(hidden)]
pub trait FallbackInputDecode<T> {
    fn decode_input(&self, op: &str, value: Value) -> AuthorResult<T>;
}

impl<T: DeserializeOwned> FallbackInputDecode<T> for InputDecodeProbe<T> {
    fn decode_input(&self, op: &str, value: Value) -> AuthorResult<T> {
        serde_json::from_value(value)
            .map_err(|e| AuthorError::ChildSerialization(format!("{op}: {e}")))
    }
}

/// 3-tier autoref probe encoding typed wire inputs in `#[entrypoint]`-generated `Operation<I, O>`:
/// 1. `ModelInputs::to_wire_value` (zero caller `serde` / `#[derive(Serialize)]` requirement!),
/// 2. `()` -> `"null"`,
/// 3. `serde_json::to_string` for scalars, artifacts, and custom `Serialize` structs.
#[doc(hidden)]
pub struct InputEncodeProbe<T>(pub PhantomData<fn() -> T>);

#[doc(hidden)]
pub trait ModelInputsInputEncode<T> {
    fn encode_input(&self, input: &T) -> Result<String, String>;
}

impl<T: ModelInputs> ModelInputsInputEncode<T> for &&InputEncodeProbe<T> {
    fn encode_input(&self, input: &T) -> Result<String, String> {
        let val = input.to_wire_value().map_err(|e| e.to_string())?;
        serde_json::to_string(&val).map_err(|e| e.to_string())
    }
}

#[doc(hidden)]
pub trait UnitInputEncode<T> {
    fn encode_input(&self, input: &T) -> Result<String, String>;
}

impl UnitInputEncode<()> for &InputEncodeProbe<()> {
    fn encode_input(&self, _input: &()) -> Result<String, String> {
        Ok("null".to_owned())
    }
}

#[doc(hidden)]
pub trait FallbackInputEncode<T> {
    fn encode_input(&self, input: &T) -> Result<String, String>;
}

impl<T: Serialize> FallbackInputEncode<T> for InputEncodeProbe<T> {
    fn encode_input(&self, input: &T) -> Result<String, String> {
        serde_json::to_string(input).map_err(|e| e.to_string())
    }
}

/// 3-tier autoref probe decoding wire JSON inputs ONCE at the runtime boundary while preserving
/// structured [`SchemaError`] variants loss-free (`cr-455`).
#[doc(hidden)]
pub struct InputDecodeSchemaProbe<T>(pub PhantomData<fn() -> T>);

#[doc(hidden)]
pub trait ModelInputsInputDecodeSchema<T> {
    fn decode_input_schema(&self, op: &str, value: Value) -> std::result::Result<T, SchemaError>;
}

impl<T: ModelInputs> ModelInputsInputDecodeSchema<T> for &&InputDecodeSchemaProbe<T> {
    fn decode_input_schema(&self, _op: &str, value: Value) -> std::result::Result<T, SchemaError> {
        T::from_wire_value(value)
    }
}

#[doc(hidden)]
pub trait UnitInputDecodeSchema<T> {
    fn decode_input_schema(&self, op: &str, value: Value) -> std::result::Result<T, SchemaError>;
}

impl UnitInputDecodeSchema<()> for &InputDecodeSchemaProbe<()> {
    fn decode_input_schema(&self, op: &str, value: Value) -> std::result::Result<(), SchemaError> {
        match value {
            Value::Null => Ok(()),
            Value::Object(map) if map.is_empty() => Ok(()),
            other => Err(SchemaError::InvalidType {
                field: op.to_owned(),
                message: format!("expected null or empty object for unit input, got {other}"),
            }),
        }
    }
}

#[doc(hidden)]
pub trait FallbackInputDecodeSchema<T> {
    fn decode_input_schema(&self, op: &str, value: Value) -> std::result::Result<T, SchemaError>;
}

impl<T: DeserializeOwned> FallbackInputDecodeSchema<T> for InputDecodeSchemaProbe<T> {
    fn decode_input_schema(&self, op: &str, value: Value) -> std::result::Result<T, SchemaError> {
        serde_json::from_value(value).map_err(|e| SchemaError::InvalidType {
            field: op.to_owned(),
            message: e.to_string(),
        })
    }
}

/// 2-tier autoref probe resolving all `StagedMedia` / `PromptInput` fields in-place on an
/// already-decoded `#[entrypoint]` input (`cr-455`).
#[doc(hidden)]
pub struct InputResolveStagedProbe<T>(pub PhantomData<fn() -> T>);

#[doc(hidden)]
pub trait ModelInputsResolveStaged<T> {
    fn resolve_staged_input(
        &self,
        input: &mut T,
        staged: &StagedInputs,
    ) -> std::result::Result<(), SchemaError>;
}

impl<T: ModelInputs> ModelInputsResolveStaged<T> for &InputResolveStagedProbe<T> {
    fn resolve_staged_input(
        &self,
        input: &mut T,
        staged: &StagedInputs,
    ) -> std::result::Result<(), SchemaError> {
        input.resolve_staged(staged)
    }
}

#[doc(hidden)]
pub trait FallbackResolveStaged<T> {
    fn resolve_staged_input(
        &self,
        input: &mut T,
        staged: &StagedInputs,
    ) -> std::result::Result<(), SchemaError>;
}

impl<T> FallbackResolveStaged<T> for InputResolveStagedProbe<T> {
    fn resolve_staged_input(
        &self,
        _input: &mut T,
        _staged: &StagedInputs,
    ) -> std::result::Result<(), SchemaError> {
        Ok(())
    }
}

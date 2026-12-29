//! Typed Engine child-call helpers for composable Strassen packages (`cr-499`, `cl-1496`).
//!
//! Keeps internal serving-envelope wire markers (`SERVING_ENVELOPE_MARKER`, `SERVING_SAVED_KEY`),
//! atomic request-folder spooling (`spool_child_bytes`), model/LoRA override encoding
//! (`build_child_model_override`), and schema-hashed child `Operation` construction in ONE shared
//! `#![forbid(unsafe_code)]` module so model packages never touch `strassen::__private` or raw IPC
//! wire framing directly.

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use cozy_plugin_spec::ModelInputs;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use strassen::author::Operation;
use strassen::prelude::{AuthorError, AuthorResult, Request, WireSchema};

use crate::{SPOOL_DIR_RESOURCE_KEY, TextBatchOutput};

/// Internal serving-envelope marker distinguishing pre-wrapped serving envelopes from arbitrary
/// typed operation inputs that happen to contain a `"payload"` field (`cozy-runtime` IPC protocol).
pub const SERVING_ENVELOPE_MARKER: &str = "__cozy_serving_envelope__";

/// Optional saved-file list carried inside a [`SERVING_ENVELOPE_MARKER`] envelope and lifted onto
/// `executor_api::ChildCall.saved` so weightless parents can pass derived files to child calls.
pub const SERVING_SAVED_KEY: &str = "__cozy_saved__";

static SPOOL_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Saved child input file metadata matching `executor_api::SavedFile`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SavedChildFile {
    pub asset_ref: String,
    pub digest: String,
    pub media_type: String,
}

/// Pre-wrapped serving-envelope request encoded for `Engine::calls` (`req.spawn(...)`).
#[derive(Clone, Debug, Serialize)]
pub struct ChildCallEnvelope {
    #[serde(rename = "__cozy_serving_envelope__")]
    envelope: bool,
    pub payload: Value,
    pub models: Value,
    #[serde(rename = "__cozy_saved__", skip_serializing_if = "Vec::is_empty")]
    pub saved: Vec<SavedChildFile>,
}

impl ChildCallEnvelope {
    /// Wrap a JSON `payload` with empty `models` overrides and no saved files.
    pub fn new(payload: Value) -> Self {
        Self {
            envelope: true,
            payload,
            models: json!({}),
            saved: Vec::new(),
        }
    }

    /// Attach per-slot model/LoRA overrides (e.g. from [`build_child_model_override`]).
    pub fn with_models(mut self, models: Value) -> Self {
        self.models = models;
        self
    }

    /// Attach derived spool files (e.g. from [`spool_child_bytes`]) lifted onto `ChildCall.saved`.
    pub fn with_saved(mut self, saved: Vec<SavedChildFile>) -> Self {
        self.saved = saved;
        self
    }
}

/// Standard wire response document returned by child LLM `ask` operations
/// (`{ texts, text, finish_reason }`).
#[derive(Clone, Debug, Default, Deserialize)]
pub struct ChildCallResponse {
    #[serde(default)]
    pub texts: Vec<String>,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub finish_reason: Option<String>,
}

impl ChildCallResponse {
    /// First returned text completion (preferring `texts[0]`, falling back to `text` or `""`).
    #[inline]
    pub fn raw_text(&self) -> &str {
        self.texts
            .first()
            .map(String::as_str)
            .or(self.text.as_deref())
            .unwrap_or_default()
    }
}

/// Typed child LLM `ask` operation descriptor (`Operation<ChildCallEnvelope, ChildCallResponse>`).
pub type LlmAskChildOp = Operation<ChildCallEnvelope, ChildCallResponse>;

fn encode_child_envelope(env: &ChildCallEnvelope) -> std::result::Result<String, String> {
    serde_json::to_string(env).map_err(|e| e.to_string())
}

fn no_output_selector() -> Option<&'static str> {
    None
}

/// Compute the exact wire-schema compatibility hash for a child operation accepting `ModelInputs`
/// type `I` and returning `WireSchema` output type `O`.
pub fn child_schema_hash<I: ModelInputs, O: WireSchema>(
    package: &'static str,
    op: &'static str,
) -> u64 {
    let probe_in = strassen::__private::PayloadSchemaProbe::<I>(std::marker::PhantomData);
    let probe_out = strassen::__private::OutputSchemaProbe::<O>(std::marker::PhantomData);
    use strassen::__private::{ModelInputsPayloadSchema as _, WireSchemaOutputProbe as _};
    let input_schema = (&probe_in).input_schema();
    let media_roles = (&probe_in).media_roles();
    let defaults = (&probe_in).defaults();
    let output_kind = (&probe_out).output_kind();
    let output_schema = (&probe_out).output_schema();
    let output_selector = (&probe_out).output_selector();
    strassen::__private::compute_wire_schema_hash(
        package,
        op,
        &input_schema,
        output_kind,
        &output_schema,
        output_selector,
        &media_roles,
        &defaults,
        &[],
    )
}

/// Construct a typed child [`Operation`] that sends a [`ChildCallEnvelope`] and decodes `R`.
pub const fn child_operation<R>(
    package: &'static str,
    op: &'static str,
    schema_hash: fn() -> u64,
) -> Operation<ChildCallEnvelope, R> {
    Operation::__from_macro(
        package,
        op,
        schema_hash,
        encode_child_envelope,
        no_output_selector,
    )
}

/// Compute the exact wire-schema compatibility hash for a standard LLM `ask` child operation
/// returning [`TextBatchOutput`].
pub fn llm_ask_schema_hash<I: ModelInputs>(package: &'static str) -> u64 {
    child_schema_hash::<I, TextBatchOutput>(package, "ask")
}

/// Construct a standard LLM `ask` child [`LlmAskChildOp`] (`Operation<ChildCallEnvelope, ChildCallResponse>`).
pub const fn llm_ask_child_op(
    package: &'static str,
    schema_hash: fn() -> u64,
) -> LlmAskChildOp {
    child_operation(package, "ask", schema_hash)
}

fn normalize_media_type(ext_or_media_type: &str) -> String {
    let trimmed = ext_or_media_type.trim();
    if trimmed.contains('/') {
        return trimmed.to_owned();
    }
    match trimmed.trim_start_matches('.').to_ascii_lowercase().as_str() {
        "png" => "image/png",
        "webp" => "image/webp",
        "jpg" | "jpeg" => "image/jpeg",
        "mp4" => "video/mp4",
        "wav" => "audio/wav",
        "json" => "application/json",
        "txt" => "text/plain",
        _ => "application/octet-stream",
    }
    .to_owned()
}

/// Atomically write content-addressed `bytes` as `sha256-<hex>` into `spool_dir` (the request's
/// private call folder, never a shared tmpdir) and return a [`SavedChildFile`] ready for
/// [`ChildCallEnvelope::with_saved`].
pub fn spool_child_bytes_in_dir(
    spool_dir: &Path,
    bytes: &[u8],
    ext_or_media_type: &str,
) -> AuthorResult<SavedChildFile> {
    let hex_sha = tensorfs::sha256::hex(&tensorfs::sha256::digest(bytes));
    let digest = format!("sha256:{hex_sha}");
    let spool_path = spool_dir.join(format!("sha256-{hex_sha}"));
    if !spool_path.exists() {
        let seq = SPOOL_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = spool_dir.join(format!(
            ".sha256-{hex_sha}.{}.{seq}.tmp",
            std::process::id()
        ));
        fs::write(&tmp_path, bytes).map_err(|e| AuthorError::InvalidOp {
            op: "spool_child_bytes".into(),
            detail: format!("write temp child spool file {}: {e}", tmp_path.display()),
        })?;
        if let Err(e) = fs::rename(&tmp_path, &spool_path) {
            let _ = fs::remove_file(&tmp_path);
            if !spool_path.exists() {
                return Err(AuthorError::InvalidOp {
                    op: "spool_child_bytes".into(),
                    detail: format!("finalize child spool file {}: {e}", spool_path.display()),
                });
            }
        }
    }
    Ok(SavedChildFile {
        asset_ref: digest.clone(),
        digest,
        media_type: normalize_media_type(ext_or_media_type),
    })
}

/// Returns `true` when the current request has a private child spool directory configured.
pub fn has_child_spool(req: &Request<'_>) -> bool {
    req.host_resource::<PathBuf>(SPOOL_DIR_RESOURCE_KEY)
        .is_some()
}

/// Atomically write content-addressed `bytes` into the current request's private child spool
/// directory (`SPOOL_DIR_RESOURCE_KEY`) and return a [`SavedChildFile`] ready for
/// [`ChildCallEnvelope::with_saved`].
pub fn spool_child_bytes(
    req: &Request<'_>,
    bytes: &[u8],
    ext_or_media_type: &str,
) -> AuthorResult<SavedChildFile> {
    let spool_dir = req
        .host_resource::<PathBuf>(SPOOL_DIR_RESOURCE_KEY)
        .ok_or_else(|| AuthorError::InvalidOp {
            op: "spool_child_bytes".into(),
            detail: "child spool directory is not configured on this request".into(),
        })?;
    spool_child_bytes_in_dir(&spool_dir, bytes, ext_or_media_type)
}

/// Encode a child serving-envelope `models` override object for `slot` (e.g. `"model"`),
/// attaching `model_ref` and optional `loras` (`"[slot=]<ref>[,<strength>]"`, preserving
/// component-qualified LoRA refs such as `org/lora@0.1.0:a,b` and `org/lora@0.1.0:a,b,0.5`).
pub fn build_child_model_override(slot: &str, model_ref: &str, loras: &[String]) -> Value {
    let slot = slot.trim();
    if slot.is_empty() {
        return json!({});
    }
    let mut entry = Map::new();
    if !model_ref.trim().is_empty() {
        entry.insert("ref".into(), Value::String(model_ref.trim().to_owned()));
    }
    if !loras.is_empty() {
        let lora_items: Vec<Value> = loras
            .iter()
            .filter_map(|raw| {
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    return None;
                }
                let stripped = trimmed.split_once('=').map_or(trimmed, |(_, rhs)| rhs.trim());
                let (ref_part, strength) = match stripped.rsplit_once(',') {
                    Some((r, s)) => match s.trim().parse::<f64>() {
                        Ok(val) => (r.trim(), Some(val)),
                        Err(_) => (stripped, None),
                    },
                    None => (stripped, None),
                };
                if ref_part.is_empty() {
                    return None;
                }
                let mut obj = Map::new();
                obj.insert("ref".into(), Value::String(ref_part.to_owned()));
                if let Some(val) = strength {
                    obj.insert("strength".into(), json!(val));
                }
                Some(Value::Object(obj))
            })
            .collect();
        if !lora_items.is_empty() {
            entry.insert("lora".into(), Value::Array(lora_items));
        }
    }
    if entry.is_empty() {
        json!({})
    } else {
        let mut root = Map::new();
        root.insert(slot.to_owned(), Value::Object(entry));
        Value::Object(root)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn child_call_envelope_serializes_serving_markers_and_omits_empty_saved() {
        let plain = ChildCallEnvelope::new(json!({ "prompt": "hi" }))
            .with_models(build_child_model_override("model", "org/base@0.1.0", &[]));
        let v = serde_json::to_value(&plain).unwrap();
        assert_eq!(v[SERVING_ENVELOPE_MARKER], json!(true));
        assert_eq!(v["payload"]["prompt"], json!("hi"));
        assert_eq!(v["models"]["model"]["ref"], json!("org/base@0.1.0"));
        assert!(v.get(SERVING_SAVED_KEY).is_none());

        let with_saved = plain.with_saved(vec![SavedChildFile {
            asset_ref: "sha256:aa".into(),
            digest: "sha256:aa".into(),
            media_type: "image/png".into(),
        }]);
        let v2 = serde_json::to_value(&with_saved).unwrap();
        assert_eq!(v2[SERVING_SAVED_KEY].as_array().unwrap().len(), 1);
    }

    #[test]
    fn build_child_model_override_preserves_component_qualified_loras() {
        let out = build_child_model_override(
            "model",
            "org/base@0.1.0",
            &[
                "model=org/lora-weighted@0.1.0,0.75".into(),
                "org/lora-components@0.1.0:a,b".into(),
                "org/lora-both@0.1.0:a,b,0.5".into(),
                "org/lora-plain@0.1.0".into(),
            ],
        );
        assert_eq!(
            out,
            json!({
                "model": {
                    "ref": "org/base@0.1.0",
                    "lora": [
                        { "ref": "org/lora-weighted@0.1.0", "strength": 0.75 },
                        { "ref": "org/lora-components@0.1.0:a,b" },
                        { "ref": "org/lora-both@0.1.0:a,b", "strength": 0.5 },
                        { "ref": "org/lora-plain@0.1.0" },
                    ]
                }
            })
        );
        assert_eq!(build_child_model_override("model", "  ", &[]), json!({}));
        assert_eq!(build_child_model_override("", "org/base@0.1.0", &[]), json!({}));
    }

    #[test]
    fn spool_child_bytes_in_dir_writes_content_addressed_file_idempotently() {
        let dir = tempfile::tempdir().unwrap();
        let bytes = b"hello child spool";
        let first = spool_child_bytes_in_dir(dir.path(), bytes, "png").unwrap();
        assert_eq!(first.media_type, "image/png");
        assert_eq!(first.asset_ref, first.digest);
        let hex = first.digest.strip_prefix("sha256:").unwrap();
        assert_eq!(fs::read(dir.path().join(format!("sha256-{hex}"))).unwrap(), bytes);

        let second = spool_child_bytes_in_dir(dir.path(), bytes, "image/png").unwrap();
        assert_eq!(second, first);
    }

    #[test]
    fn child_call_response_raw_text_prefers_texts_then_text() {
        let r1: ChildCallResponse =
            serde_json::from_value(json!({ "texts": ["first", "second"], "text": "fallback" }))
                .unwrap();
        assert_eq!(r1.raw_text(), "first");

        let r2: ChildCallResponse =
            serde_json::from_value(json!({ "text": "fallback" })).unwrap();
        assert_eq!(r2.raw_text(), "fallback");

        let r3 = ChildCallResponse::default();
        assert_eq!(r3.raw_text(), "");
    }
}

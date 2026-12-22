//! Native in-process Strassen chat & multimodal VLM plugin (`qwen3.5/ask`, `qwen3.5/caption`,
//! `qwen3.5/write`, `qwen3/ask`, etc.) powered by [`strassen_llm`] (`qwen3`, `qwen3_vl`,
//! `qwen3_5`) executing inside `cozy-runtime`'s shared `Engine` / `varena::GpuMemoryManager`
//! via [`AuthorSession`] + [`LiveExecBackend`] (`cr-445`).
//!
//! Strictly `#![forbid(unsafe_code)]`:
//! - Routes `Qwen3`, `Qwen3-VL`, and `Qwen3.5` checkpoints through `Request::{template, session,
//!   generate}` with CUDA-graphed single-token decode ON, `DraftPolicy::Off` default (Owner
//!   decision 2026-12-22), live streaming `Kind::Text` deltas, reasoning/thinking support, and
//!   optional `llguidance` JSON Schema constrained decoding.
//! - Registers a `varena::HookPriority::WarmCache` reclaim hook so downstream diffusion models
//!   (`FLUX.3 Klein`, `Qwen-Image 2.1`, etc.) cleanly evict idle LLM weights without OOM or hang.
//! - Refuses unimplemented LLM architectures (`Qwen4Exp`, `Qwen35Moe`, `Qwen3VlMoe`, `Gemma4`,
//!   `Mistral3`, `Qwen25Vl`) honestly with [`ModelError::LlmUnavailable`] before any GPU work.

#![forbid(unsafe_code)]

use std::any::Any;
use std::collections::BTreeMap;
use std::future::{Future, IntoFuture};
use std::path::PathBuf;
use std::pin::pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::task::{Context, Poll, Wake, Waker};
use std::thread::Thread;
use std::time::Instant;

use cozy_model_catalog::models::{qwen3, qwen3_5, qwen3_6, qwen4};
use cozy_plugin_spec::{
    InputFieldSpec, LlmUnavailable, MediaKind, ModelInputs, ModelOutput, ModelSpec, OutputArtifact,
    StagedInputs, TextArtifact,
};
use qwen_lm::{
    DEFAULT_CAPTION_PROMPT, ENCODE_ONLY_GEMMA4_DETAIL, GrammarState, H3ImagePeAssets,
    NativeLlmResponseKind, QwenTokenizer, TokEnv, build_tok_env, is_encode_only_gemma4_unified,
    llm_seed, load_checkpoint_system_prompt, sanitize_llm_seed, validate_json_value,
};
use serde_json::{Map, Value, json};
use strassen::adapter::{InferenceProfile, LoraAdapter, LoraSet};
use strassen::author::facade::{LlmLogitFilter, SessionRequestHost, with_request};
use strassen::author::{
    AdapterOverlay, ArtifactStore, AuthorError, AuthorResult, AuthorSession, CheckpointWeightStore,
    OperationId, RequestSpec, configured_max_context_len, hf_llm_to_gguf_key,
};
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::exec::{ExecError, HardwareBudget, LiveBackendConfig, LiveExecBackend, PinnedDmaConfig};
use strassen::nn::has_ggml_ops;
use strassen::prelude::{
    Bounded, Chat, DType, DraftPolicy, GenerateOptions, Grammar, HostTensor, Media, Part,
    Penalties, RationalFps, Reasoning, Sampling, StopReason, Stream, TensorDesc, TextDelta,
    TokenizeOpts, Turn, UserPart, VideoSpec,
};
use strassen::tokenizer::EncodeOptions;
use strassen::{DenoiseGeometry, Error};
use strassen_media::image::decode_image_file_rgb;
use strassen_media::mux::Mp4Reader;
use strassen_media::resize::{RoundingMode, resize_lanczos3_rgb8};
use strassen_model::native_llm::{
    MountedNativeLlm, NativeLlmArch, cozytensors_uses_ggml_encoding, inspect_cozytensors_llm_arch,
    mount_cozytensors_llm_into_store,
};
use strassen_model::{
    ModelError, ModelPlugin, ModelSession, PrepareMeta, PreparedInvocation, Result as ModelResult,
    RunCtx, VRAM_BUDGET_BYTES_RESOURCE_KEY, VRAM_CAP_BYTES_RESOURCE_KEY, WarmSessionKeySpec,
    WeightSlots,
};
use tensorfs::store::Checkpoint;

const LLM_SLOT_NAME: &str = "llm";
const DEFAULT_MEDIA_MARKER: &str = "<__media__>";
const MAX_TEXT: usize = 1_048_576;
const MAX_MEDIA: usize = 16;
const MAX_EDGE: u32 = 4096;
const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;

static NEXT_LLM_REQ_ID: AtomicU64 = AtomicU64::new(1);

/// Per-turn incremental text-delta hook: `(field, 1-based-or-0 index, visible_delta)`.
pub type TextDeltaSink<'a> = &'a mut dyn FnMut(&str, u32, &str);

#[derive(Clone, Debug, PartialEq, Eq)]
struct MediaRef {
    raw: String,
    field_key: String,
    resolved: Option<PathBuf>,
    dims: Option<(u32, u32)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum NamedRef {
    Image { name: String, asset: MediaRef },
    Video { name: String, asset: MediaRef },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChatRole {
    User,
    Assistant,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct LlmTurn {
    text: String,
    images: Vec<MediaRef>,
    videos: Vec<MediaRef>,
    refs: Vec<NamedRef>,
    /// Optional prior `(role, text)` conversation history preceding this user turn (populated when
    /// callers pass `messages: [...]` for interactive multi-turn chat).
    history: Vec<(ChatRole, String)>,
}

#[derive(Clone, Debug, Default, PartialEq)]
struct VideoParams {
    fps: Option<f64>,
    min_frames: Option<usize>,
    max_frames: Option<usize>,
    max_edge: Option<u32>,
    video_end: Option<f64>,
}

/// Validated zero-I/O chat/VLM request prepared by [`StrassenNativeLlmPlugin::prepare`].
#[derive(Clone, Debug, PartialEq)]
pub struct StrassenNativeLlmRequest {
    pub entrypoint: String,
    pub response_kind: NativeLlmResponseKind,
    turns: Vec<LlmTurn>,
    pub system: String,
    pub thinking: bool,
    pub is_qwen4: bool,
    pub reasoning_effort: Option<String>,
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: Option<i32>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub repeat_penalty: Option<f32>,
    pub seed: u32,
    pub stop: Vec<String>,
    video: VideoParams,
    pub n_ctx: Option<u32>,
    pub schema: Option<Value>,
}

fn bad(m: impl Into<String>) -> ModelError {
    ModelError::InvalidInput(m.into())
}

fn opt_str(o: &Map<String, Value>, k: &str) -> ModelResult<String> {
    match o.get(k) {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(s)) if s.len() <= MAX_TEXT => Ok(s.clone()),
        _ => Err(bad(format!("`{k}` must be string <= {MAX_TEXT} bytes"))),
    }
}

fn opt_f64(o: &Map<String, Value>, k: &str, ok: impl Fn(f64) -> bool) -> ModelResult<Option<f64>> {
    match o.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_f64()
            .filter(|&f| f.is_finite() && ok(f))
            .map(Some)
            .ok_or_else(|| bad(format!("invalid `{k}`"))),
    }
}

fn opt_u64(o: &Map<String, Value>, k: &str, lo: u64, hi: u64) -> ModelResult<Option<u64>> {
    match o.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_u64()
            .filter(|n| (lo..=hi).contains(n))
            .map(Some)
            .ok_or_else(|| bad(format!("`{k}` must be in {lo}..={hi}"))),
    }
}

fn parse_media_ref(val: &Value, key: &str) -> ModelResult<MediaRef> {
    let raw = match val {
        Value::String(s) => s.trim(),
        Value::Object(o) => ["file", "asset", "id"]
            .into_iter()
            .find_map(|k| {
                o.get(k)
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
            })
            .ok_or_else(|| bad(format!("invalid media `{key}`")))?,
        _ => return Err(bad(format!("invalid media `{key}`"))),
    };
    let lc = raw.to_ascii_lowercase();
    if lc.starts_with("data:") {
        return Err(bad(format!(
            "`{key}` does not accept inline data URIs; stage media via Invoke.inputs"
        )));
    }
    if raw.is_empty()
        || raw.len() > 256
        || raw.bytes().any(|b| b == 0 || b.is_ascii_control())
        || ["file:", "http://", "https://", "blob:"]
            .iter()
            .any(|p| lc.starts_with(p))
        || raw.contains("..")
        || raw.contains('/')
        || raw.contains('\\')
        || raw.starts_with('~')
    {
        return Err(bad(format!("`{key}` must be a staged media ref id")));
    }
    Ok(MediaRef {
        raw: raw.to_owned(),
        field_key: key.to_owned(),
        resolved: None,
        dims: None,
    })
}

fn parse_media_list(val: Option<&Value>, pfx: &str) -> ModelResult<Vec<MediaRef>> {
    let Some(v) = val.filter(|v| !v.is_null()) else {
        return Ok(Vec::new());
    };
    let a = v
        .as_array()
        .ok_or_else(|| bad(format!("`{pfx}` must be an array")))?;
    if a.len() > MAX_MEDIA {
        return Err(bad(format!("`{pfx}` accepts at most {MAX_MEDIA} items")));
    }
    a.iter()
        .enumerate()
        .map(|(i, x)| parse_media_ref(x, &format!("{pfx}.{i}")))
        .collect()
}

fn parse_refs(val: &Value, pfx: &str, out: &mut Vec<NamedRef>) -> ModelResult<()> {
    let mut add = |item: &Value, def: Option<&str>, ord: usize, key: &str| -> ModelResult<()> {
        let fb = || {
            def.map(str::to_owned)
                .unwrap_or_else(|| format!("ref{ord}"))
        };
        let chk = |n: &str| {
            if n.contains(DEFAULT_MEDIA_MARKER) || n.contains("__media__") {
                Err(bad(format!("reference name {n:?} contains reserved marker")))
            } else {
                Ok(())
            }
        };
        if let Some(s) = item.as_str() {
            if !s.trim().is_empty() {
                let n = fb();
                chk(&n)?;
                out.push(NamedRef::Image {
                    name: n,
                    asset: parse_media_ref(item, key)?,
                });
            }
            return Ok(());
        }
        let o = item
            .as_object()
            .ok_or_else(|| bad(format!("reference `{key}` must be string or object")))?;
        let name = ["key", "name", "id"]
            .into_iter()
            .find_map(|k| {
                o.get(k)
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
            })
            .map(str::to_owned)
            .unwrap_or_else(fb);
        chk(&name)?;
        let ty = o
            .get("type")
            .or_else(|| o.get("kind"))
            .and_then(Value::as_str)
            .map(|s| s.trim().to_ascii_lowercase());
        let is_vid =
            ty.as_deref() == Some("video") || o.get("video").is_some_and(|v| !v.is_null());
        if !is_vid && ty.as_deref().is_some_and(|t| t != "image") {
            return Err(bad(format!("unsupported reference type for `{name}`")));
        }
        let asset = parse_media_ref(
            o.get(if is_vid { "video" } else { "image" })
                .or_else(|| o.get("file"))
                .filter(|v| !v.is_null())
                .unwrap_or(item),
            key,
        )?;
        out.push(if is_vid {
            NamedRef::Video { name, asset }
        } else {
            NamedRef::Image { name, asset }
        });
        Ok(())
    };
    match val {
        Value::Array(a) => a
            .iter()
            .enumerate()
            .try_for_each(|(i, x)| add(x, None, i + 1, &format!("{pfx}.{i}.file"))),
        Value::Object(m) => m.iter().enumerate().try_for_each(|(i, (k, x))| {
            if x.is_null() {
                Ok(())
            } else {
                add(x, Some(k), i + 1, &format!("{pfx}.{k}.file"))
            }
        }),
        _ => Err(bad(format!("`{pfx}` must be a JSON array or object"))),
    }
}

fn parse_ask_turns(obj: &Map<String, Value>, is_caption: bool) -> ModelResult<Vec<LlmTurn>> {
    let (sp, si, sv) = (
        opt_str(obj, "prompt")?,
        parse_media_list(obj.get("images"), "images")?,
        parse_media_list(obj.get("videos"), "videos")?,
    );
    if let Some(v) = obj.get("prompts").filter(|v| !v.is_null()) {
        let arr = v
            .as_array()
            .ok_or_else(|| bad("`prompts` must be an array"))?;
        if !arr.is_empty() {
            if !sp.is_empty() || !si.is_empty() || !sv.is_empty() {
                return Err(bad(
                    "cannot combine `prompts` with top-level `prompt`/`images`/`videos`",
                ));
            }
            if arr.len() > 64 {
                return Err(bad("`prompts` accepts at most 64 items"));
            }
            return arr
                .iter()
                .enumerate()
                .map(|(i, item)| {
                    let m = item
                        .as_object()
                        .ok_or_else(|| bad(format!("`prompts[{i}]` must be object")))?;
                    let mut text = opt_str(
                        m,
                        if m.contains_key("text") {
                            "text"
                        } else {
                            "prompt"
                        },
                    )?;
                    let (images, videos) = (
                        parse_media_list(m.get("images"), &format!("prompts.{i}.images"))?,
                        parse_media_list(m.get("videos"), &format!("prompts.{i}.videos"))?,
                    );
                    if text.trim().is_empty() {
                        if is_caption && (!images.is_empty() || !videos.is_empty()) {
                            text = DEFAULT_CAPTION_PROMPT.to_owned();
                        } else {
                            return Err(bad(format!("`prompts[{i}].text` must be non-empty")));
                        }
                    }
                    Ok(LlmTurn {
                        text,
                        images,
                        videos,
                        refs: Vec::new(),
                        history: Vec::new(),
                    })
                })
                .collect();
        }
    }
    if let Some(v) = obj.get("messages").filter(|v| !v.is_null()) {
        let arr = v
            .as_array()
            .ok_or_else(|| bad("`messages` must be an array"))?;
        if arr.is_empty() {
            return Err(bad("`messages` must be non-empty"));
        }
        if !sp.is_empty() {
            return Err(bad("cannot combine `messages` with top-level `prompt`"));
        }
        let mut history: Vec<(ChatRole, String)> = Vec::new();
        for (i, item) in arr.iter().enumerate() {
            let m = item
                .as_object()
                .ok_or_else(|| bad(format!("`messages[{i}]` must be an object")))?;
            let role = m
                .get("role")
                .and_then(Value::as_str)
                .map(|s| s.trim().to_ascii_lowercase())
                .ok_or_else(|| bad(format!("`messages[{i}].role` must be a string")))?;
            let content = match m.get("content") {
                Some(Value::String(s)) if s.len() <= MAX_TEXT => s.clone(),
                Some(Value::Array(parts)) => {
                    let mut buf = String::new();
                    for p in parts {
                        if let Some(t) = p.get("text").and_then(Value::as_str) {
                            buf.push_str(t);
                        }
                    }
                    if buf.len() > MAX_TEXT {
                        return Err(bad(format!("`messages[{i}].content` exceeds {MAX_TEXT} bytes")));
                    }
                    buf
                }
                _ => return Err(bad(format!("`messages[{i}].content` must be string or parts array"))),
            };
            match role.as_str() {
                "system" => {
                    // System messages are merged in `from_payload` when building `system`.
                }
                "user" => history.push((ChatRole::User, content)),
                "assistant" => history.push((ChatRole::Assistant, content)),
                other => return Err(bad(format!("unsupported `messages[{i}].role` {other:?}"))),
            }
        }
        let Some((ChatRole::User, last_user_text)) = history.pop() else {
            return Err(bad("`messages` must end with a `user` message"));
        };
        let text = if !last_user_text.trim().is_empty() {
            last_user_text
        } else if !si.is_empty() || !sv.is_empty() {
            DEFAULT_CAPTION_PROMPT.to_owned()
        } else {
            return Err(bad("final `messages` user turn must be non-empty"));
        };
        return Ok(vec![LlmTurn {
            text,
            images: si,
            videos: sv,
            refs: Vec::new(),
            history,
        }]);
    }
    let text = if !sp.trim().is_empty() {
        sp
    } else if !si.is_empty() || !sv.is_empty() {
        DEFAULT_CAPTION_PROMPT.to_owned()
    } else {
        return Err(bad(
            "requires non-empty `prompt`, `images`, `videos`, `messages`, or `prompts`",
        ));
    };
    Ok(vec![LlmTurn {
        text,
        images: si,
        videos: sv,
        refs: Vec::new(),
        history: Vec::new(),
    }])
}

fn parse_textbox_turn(obj: &Map<String, Value>, is_caption: bool) -> ModelResult<LlmTurn> {
    let (mut text, mut refs) = (String::new(), Vec::new());
    match obj.get("prompt").filter(|v| !v.is_null()) {
        None => {}
        Some(Value::String(s)) if s.len() <= MAX_TEXT => text = s.clone(),
        Some(Value::Object(m)) => {
            text = opt_str(m, "text")?;
            if let Some(r) = m.get("references").filter(|v| !v.is_null()) {
                parse_refs(r, "prompt.references", &mut refs)?;
            }
        }
        _ => return Err(bad("`prompt` must be string or `{\"text\", \"references\"}`")),
    }
    if let Some(r) = obj.get("references").filter(|v| !v.is_null()) {
        parse_refs(r, "references", &mut refs)?;
    }
    let (images, videos) = (
        parse_media_list(obj.get("images"), "images")?,
        parse_media_list(obj.get("videos"), "videos")?,
    );
    if refs
        .iter()
        .filter(|r| matches!(r, NamedRef::Image { .. }))
        .count()
        + images.len()
        > MAX_MEDIA
        || refs
            .iter()
            .filter(|r| matches!(r, NamedRef::Video { .. }))
            .count()
            + videos.len()
            > MAX_MEDIA
    {
        return Err(bad("too many image/video inputs"));
    }
    if !refs.is_empty() && text.contains(DEFAULT_MEDIA_MARKER) {
        return Err(bad(format!(
            "`prompt` must not contain `{DEFAULT_MEDIA_MARKER}` with named references"
        )));
    }
    let has_media = !refs.is_empty() || !images.is_empty() || !videos.is_empty();
    let text = if is_caption {
        if !text.trim().is_empty() {
            format!("{DEFAULT_CAPTION_PROMPT}\n\n{text}")
        } else if has_media {
            DEFAULT_CAPTION_PROMPT.to_owned()
        } else {
            return Err(bad("caption requires media or prompt"));
        }
    } else if text.trim().is_empty() && !has_media {
        return Err(bad("write requires non-empty `prompt` or media"));
    } else {
        text
    };
    Ok(LlmTurn {
        text,
        images,
        videos,
        refs,
        history: Vec::new(),
    })
}

impl StrassenNativeLlmRequest {
    /// Parse & validate an `ask`, `caption`, `write`, or `generate` payload (zero disk/GPU work).
    pub fn from_payload(application: &str, entrypoint: &str, payload: &Value) -> ModelResult<Self> {
        let obj = payload
            .as_object()
            .ok_or_else(|| bad("invoke payload must be a JSON object"))?;
        if obj.contains_key("instructions") {
            return Err(bad(
                "The `instructions` field is retired; use `prompt` instead.",
            ));
        }
        if ["mmproj", "mmproj_path"]
            .iter()
            .any(|k| obj.get(*k).is_some_and(|v| !v.is_null()))
        {
            return Err(bad("mmproj/mmproj_path is not permitted in request payloads"));
        }
        if obj.get("grammar").is_some_and(|v| !v.is_null()) {
            return Err(bad(
                "raw `grammar` field is not supported; pass JSON Schema via `schema` instead",
            ));
        }
        let ep = match entrypoint.trim().to_ascii_lowercase().as_str() {
            "" | "generate" => "generate",
            "ask" => "ask",
            "caption" => "caption",
            "write" => "write",
            o => return Err(bad(format!("unsupported entrypoint `{o}`"))),
        }
        .to_owned();
        if ep == "generate" && obj.get("messages").is_some_and(|v| !v.is_null()) {
            return Err(bad("`messages` is not supported on generic `generate`"));
        }
        let mut system = opt_str(obj, "system")?;
        if let Some(arr) = obj.get("messages").and_then(Value::as_array) {
            for m in arr {
                if m.get("role")
                    .and_then(Value::as_str)
                    .is_some_and(|r| r.trim().eq_ignore_ascii_case("system"))
                    && let Some(c) = m.get("content").and_then(Value::as_str)
                    && !c.is_empty()
                {
                    if !system.is_empty() {
                        system.push('\n');
                    }
                    system.push_str(c);
                }
            }
        }
        if system.contains(DEFAULT_MEDIA_MARKER) {
            return Err(bad(format!(
                "`system` must not contain reserved media marker `{DEFAULT_MEDIA_MARKER}`"
            )));
        }
        let exp_think = match obj.get("thinking") {
            None | Some(Value::Null) => None,
            Some(Value::Bool(b)) => Some(*b),
            _ => return Err(bad("`thinking` must be boolean")),
        };
        let reasoning_effort = match obj.get("reasoning_effort") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => {
                let n = s.trim().to_ascii_lowercase();
                if matches!(
                    n.as_str(),
                    "off" | "minimal" | "low" | "medium" | "high" | "xhigh"
                ) {
                    Some(n)
                } else {
                    return Err(bad(format!("unsupported `reasoning_effort` {s:?}")));
                }
            }
            _ => return Err(bad("`reasoning_effort` must be string or null")),
        };
        let app = application.trim();
        let is_qwen4 = app.eq_ignore_ascii_case("qwen4:app");
        let thinking = if is_qwen4 {
            match (exp_think, reasoning_effort.as_deref()) {
                (Some(true), Some("off")) => {
                    return Err(bad(
                        "conflicting thinking settings: `thinking=true` + `reasoning_effort=\"off\"`",
                    ));
                }
                (Some(false), Some(e)) if e != "off" => {
                    return Err(bad(format!(
                        "conflicting thinking settings: `thinking=false` + `reasoning_effort=\"{e}\"`"
                    )));
                }
                (None, Some(e)) if e != "off" => true,
                (x, _) => x.unwrap_or(false),
            }
        } else {
            exp_think.unwrap_or(false)
        };
        let schema = match obj.get("schema") {
            None | Some(Value::Null) => None,
            Some(v) if v.is_object() => Some(v.clone()),
            _ => return Err(bad("`schema` must be a JSON object")),
        };
        if schema.is_some() && thinking {
            return Err(bad(
                "structured `schema` cannot be combined with `thinking=true`",
            ));
        }
        let is_tb = ep == "write"
            || (ep == "caption"
                && if !app.is_empty() {
                    app.eq_ignore_ascii_case("qwen3:app")
                } else {
                    !obj.get("prompts")
                        .and_then(Value::as_array)
                        .is_some_and(|a| !a.is_empty())
                        && obj.get("prompt").is_some_and(Value::is_object)
                });
        let (dtok, dt, dp, dpp) = if ep == "generate" {
            (256, 0.0, 1.0, None)
        } else if is_tb {
            (1024, 0.7, 0.8, Some(1.5))
        } else {
            (1024, 0.0, 1.0, None)
        };
        let max_tokens = opt_u64(obj, "max_tokens", 1, 32_768)?.map_or(dtok, |n| n as u32);
        let temperature =
            opt_f64(obj, "temperature", |t| (0.0..=2.0).contains(&t))?.map_or(dt, |t| t as f32);
        let top_p = opt_f64(obj, "top_p", |p| p > 0.0 && p <= 1.0)?.map_or(dp, |p| p as f32);
        let top_k = match obj.get("top_k") {
            None | Some(Value::Null) => None,
            Some(v) => Some(
                v.as_i64()
                    .and_then(|n| i32::try_from(n).ok())
                    .filter(|&n| n >= 0)
                    .ok_or_else(|| bad("`top_k` must be >= 0"))?,
            ),
        };
        let presence_penalty = opt_f64(obj, "presence_penalty", |p| (-2.0..=2.0).contains(&p))?
            .map_or(dpp, |p| (p != 0.0).then_some(p as f32));
        let frequency_penalty = opt_f64(obj, "frequency_penalty", |p| (-2.0..=2.0).contains(&p))?
            .and_then(|p| (p != 0.0).then_some(p as f32));
        let repeat_penalty = opt_f64(obj, "repeat_penalty", |p| p > 0.0 && p <= 10.0)?
            .and_then(|p| ((p - 1.0).abs() > 1e-6).then_some(p as f32));
        let seed = opt_u64(obj, "seed", 0, 9_007_199_254_740_991)?.map_or(0, llm_seed);
        let stop = match obj.get("stop") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::String(s)) => vec![s.clone()],
            Some(Value::Array(a)) if a.len() <= 32 => a
                .iter()
                .map(|v| {
                    v.as_str()
                        .map(str::to_owned)
                        .ok_or_else(|| bad("`stop` entries must be strings"))
                })
                .collect::<ModelResult<_>>()?,
            _ => return Err(bad("`stop` must be a string or <= 32 strings")),
        };
        let n_ctx = opt_u64(obj, "n_ctx", 1, 262_144)?.map(|n| n as u32);
        let (min_frames, max_frames) = (
            opt_u64(obj, "min_frames", 2, 768)?.map(|n| n as usize),
            opt_u64(obj, "max_frames", 2, 768)?.map(|n| n as usize),
        );
        if let (Some(lo), Some(hi)) = (min_frames, max_frames)
            && lo > hi
        {
            return Err(bad("`min_frames` > `max_frames`"));
        }
        let video = VideoParams {
            fps: opt_f64(obj, "fps", |f| f > 0.0 && f <= 30.0)?,
            min_frames,
            max_frames,
            max_edge: opt_u64(obj, "max_edge", 32, u64::from(MAX_EDGE))?.map(|n| n as u32),
            video_end: opt_f64(obj, "video_end", |s| s > 0.0)?,
        };
        let (response_kind, turns) = match ep.as_str() {
            "generate" => (
                NativeLlmResponseKind::SingleText,
                vec![LlmTurn {
                    text: obj
                        .get("prompt")
                        .and_then(Value::as_str)
                        .filter(|s| s.len() <= MAX_TEXT)
                        .ok_or_else(|| bad("`generate` requires string `prompt`"))?
                        .to_owned(),
                    images: parse_media_list(obj.get("images"), "images")?,
                    videos: parse_media_list(obj.get("videos"), "videos")?,
                    refs: Vec::new(),
                    history: Vec::new(),
                }],
            ),
            "write" => (
                NativeLlmResponseKind::SingleText,
                vec![parse_textbox_turn(obj, false)?],
            ),
            "caption" if is_tb => (
                NativeLlmResponseKind::SingleText,
                vec![parse_textbox_turn(obj, true)?],
            ),
            "caption" => (
                NativeLlmResponseKind::AskTexts,
                parse_ask_turns(obj, true)?,
            ),
            _ => (
                NativeLlmResponseKind::AskTexts,
                parse_ask_turns(obj, false)?,
            ),
        };
        Ok(Self {
            entrypoint: ep,
            response_kind,
            turns,
            system,
            thinking,
            is_qwen4,
            reasoning_effort,
            max_tokens,
            temperature,
            top_p,
            top_k,
            presence_penalty,
            frequency_penalty,
            repeat_penalty,
            seed,
            stop,
            video,
            n_ctx,
            schema,
        })
    }

    pub fn turn_count(&self) -> usize {
        self.turns.len()
    }

    /// Derive honest [`DenoiseGeometry`] from prompt text, `max_tokens`, `n_ctx`, and media.
    pub fn plan_geometry(&self) -> DenoiseGeometry {
        let mut best_toks = 0usize;
        let mut best_vis = (0u32, 0u32, 0u32, 0u32);
        let def_edge = self.video.max_edge.unwrap_or(1024).min(MAX_EDGE);
        let def_vf = self.video.max_frames.unwrap_or(8).max(1) as u32;
        for t in &self.turns {
            let (mut ni, mut nv, mut mw, mut mh) =
                (t.images.len() as u32, t.videos.len() as u32, 0u32, 0u32);
            let mut obs = |a: &MediaRef| {
                if let Some((w, h)) = a.dims {
                    mw = mw.max(w.min(def_edge));
                    mh = mh.max(h.min(def_edge));
                }
            };
            t.images.iter().chain(&t.videos).for_each(&mut obs);
            for r in &t.refs {
                match r {
                    NamedRef::Image { asset, .. } => {
                        ni += 1;
                        obs(asset);
                    }
                    NamedRef::Video { asset, .. } => {
                        nv += 1;
                        obs(asset);
                    }
                }
            }
            let frames = ni.saturating_add(nv.saturating_mul(def_vf));
            let (w, h, vt) = if frames > 0 {
                let (w, h) = (
                    if mw > 0 { mw } else { def_edge },
                    if mh > 0 { mh } else { def_edge },
                );
                (
                    w,
                    h,
                    ((w.div_ceil(28).max(1) as u64)
                        * (h.div_ceil(28).max(1) as u64)
                        * (frames as u64))
                        .clamp(1, u32::MAX as u64) as u32,
                )
            } else {
                (0, 0, 0)
            };
            let est = self
                .system
                .len()
                .saturating_add(t.text.len())
                .div_ceil(3)
                .max(1)
                + 64;
            best_toks = best_toks.max(
                (est + vt as usize + self.max_tokens as usize + 64)
                    .max(self.n_ctx.unwrap_or(0) as usize),
            );
            if vt > best_vis.3 || (vt == best_vis.3 && frames > best_vis.2) {
                best_vis = (w, h, frames, vt);
            }
        }
        DenoiseGeometry::new(
            best_vis.0,
            best_vis.1,
            best_vis.2,
            1,
            best_toks.clamp(1, u32::MAX as usize) as u32,
            best_vis.3,
        )
    }

    fn resolve_staged(&mut self, staged: &StagedInputs) -> ModelResult<()> {
        let res = |a: &mut MediaRef, kind: MediaKind| -> ModelResult<()> {
            if a.resolved.is_some() {
                return Ok(());
            }
            let e = staged
                .get(&a.field_key)
                .or_else(|| staged.get(&a.raw))
                .ok_or_else(|| bad(format!("unresolved staged {} `{}`", kind.as_str(), a.raw)))?;
            if e.kind != kind {
                return Err(bad(format!("staged `{}` kind mismatch", a.raw)));
            }
            a.resolved = Some(
                e.path()
                    .ok_or_else(|| bad(format!("staged `{}` missing path", a.raw)))?
                    .to_path_buf(),
            );
            if let (Some(w), Some(h)) = (e.width, e.height)
                && w > 0
                && h > 0
            {
                a.dims = Some((w, h));
            }
            Ok(())
        };
        for t in &mut self.turns {
            t.images
                .iter_mut()
                .try_for_each(|a| res(a, MediaKind::Image))?;
            t.videos
                .iter_mut()
                .try_for_each(|a| res(a, MediaKind::Video))?;
            t.refs.iter_mut().try_for_each(|r| match r {
                NamedRef::Image { asset, .. } => res(asset, MediaKind::Image),
                NamedRef::Video { asset, .. } => res(asset, MediaKind::Video),
            })?;
        }
        Ok(())
    }
}

struct ThreadWake(Thread);
impl Wake for ThreadWake {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}

fn block_on<F: IntoFuture>(fut: F) -> F::Output {
    let waker = Waker::from(Arc::new(ThreadWake(std::thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut fut = pin!(fut.into_future());
    loop {
        if let Poll::Ready(v) = fut.as_mut().poll(&mut cx) {
            return v;
        }
        std::thread::park();
    }
}

fn primary_checkpoint(w: &WeightSlots) -> ModelResult<&Arc<Checkpoint>> {
    w.checkpoint("model")
        .or_else(|| w.checkpoint("llm"))
        .or_else(|| w.checkpoint("text_encoder"))
        .or_else(|| w.checkpoint("primary"))
        .ok_or_else(|| ModelError::Weights("required checkpoint slot `model` is not bound".into()))
}

fn resolve_llm_hardware_budget(
    engine: &Engine,
    vram_cap_bytes: Option<u64>,
    own_pinned_bytes: u64,
    own_arena_bytes: u64,
) -> HardwareBudget {
    let live_free = engine
        .mem_info()
        .map(|(used, total)| {
            total
                .saturating_sub(used)
                .saturating_add(own_pinned_bytes)
                .saturating_add(own_arena_bytes)
                .min(total)
        })
        .filter(|&b| b > 0);
    let engine_budget = Some(engine.vram_budget_bytes())
        .filter(|&b| b > 0 && b < u64::MAX / 2);

    let raw_usable = if engine.is_cuda() {
        match (live_free, engine_budget) {
            (Some(free), Some(eng)) => {
                let safe_free = free.saturating_sub(1536 * MIB).max(512 * MIB);
                safe_free.min(eng)
            }
            (Some(free), None) => free.saturating_sub(1536 * MIB).max(512 * MIB),
            (None, Some(eng)) => eng,
            (None, None) => 4 * GIB,
        }
    } else {
        vram_cap_bytes.unwrap_or(128 * MIB)
    };

    let usable_vram_bytes = match vram_cap_bytes {
        Some(cap) if cap > 0 => raw_usable.min(cap),
        _ => raw_usable,
    };

    HardwareBudget {
        usable_vram_bytes,
        vram_cap_bytes,
        pcie_h2d_gbps: 16.0,
        steps: 1,
        block_compute_ms_hint: 1.0,
    }
}

fn probe_engine_has_ggml_ops(engine: &Arc<Engine>) -> bool {
    if !engine.is_cuda() {
        return false;
    }
    StepCtx::with_engine(Arc::clone(engine), 64 * 1024)
        .map(|ctx| has_ggml_ops(&ctx))
        .unwrap_or(false)
}

/// Per-step `llguidance` JSON Schema logit mask wired into `SessionRequestHost::with_logit_filter`.
/// When `in_thinking` is true, permits free reasoning tokens until `</think>` is committed, then
/// enforces the JSON Schema grammar strictly on visible output tokens.
struct LlguidanceLogitFilter {
    grammar: GrammarState,
    in_thinking: bool,
    end_think_id: Option<u32>,
    thinking_buf: String,
    tokenizer: strassen::tokenizer::Tokenizer,
}

impl LlmLogitFilter for LlguidanceLogitFilter {
    fn mask_logits(&mut self, logits: &mut [f32]) -> AuthorResult<()> {
        if self.in_thinking {
            return Ok(());
        }
        let mask = self.grammar.next_mask().map_err(|e| AuthorError::InvalidOp {
            op: "GrammarState::next_mask".into(),
            detail: e.to_string(),
        })?;
        for (id, slot) in logits.iter_mut().enumerate() {
            if !mask.is_allowed(id as u32) {
                *slot = f32::NEG_INFINITY;
            }
        }
        Ok(())
    }

    fn commit_token(&mut self, token_id: u32) -> AuthorResult<()> {
        if self.in_thinking {
            if self.end_think_id == Some(token_id) {
                self.in_thinking = false;
                self.thinking_buf.clear();
                return Ok(());
            }
            if let Some(bytes) = self.tokenizer.decode_token_bytes(token_id) {
                self.thinking_buf
                    .push_str(&String::from_utf8_lossy(&bytes));
                if let Some(pos) = self.thinking_buf.find("</think>") {
                    let after = self.thinking_buf[pos + "</think>".len()..].to_owned();
                    self.in_thinking = false;
                    self.thinking_buf.clear();
                    if !after.trim().is_empty() {
                        let tail_ids = self.tokenizer.encode_with_special_parsing(&after, false);
                        if !tail_ids.is_empty() {
                            self.grammar
                                .commit_tokens(&tail_ids)
                                .map_err(|e| AuthorError::InvalidOp {
                                    op: "GrammarState::commit_tokens".into(),
                                    detail: e.to_string(),
                                })?;
                        }
                    }
                } else if self.thinking_buf.len() > 64 {
                    let keep = self.thinking_buf.len().saturating_sub(16);
                    let mut cut = keep;
                    while cut < self.thinking_buf.len() && !self.thinking_buf.is_char_boundary(cut) {
                        cut += 1;
                    }
                    self.thinking_buf.drain(..cut);
                }
            }
            return Ok(());
        }
        if self.grammar.is_stopped() || self.grammar.is_eos_token(token_id) {
            return Ok(());
        }
        self.grammar
            .commit_tokens(&[token_id])
            .map_err(|e| AuthorError::InvalidOp {
                op: "GrammarState::commit_tokens".into(),
                detail: e.to_string(),
            })
    }
}

fn map_author_err(err: AuthorError) -> ModelError {
    match err {
        AuthorError::Cancelled => ModelError::Cancelled,
        AuthorError::InvalidOp { ref detail, .. }
            if detail.contains("context_length_exceeded") =>
        {
            ModelError::InvalidInput(detail.clone())
        }
        AuthorError::Unsupported { op, detail } => {
            ModelError::Strassen(Error::Unsupported(format!("{op}: {detail}")))
        }
        AuthorError::Exec(ExecError::Unsupported { context, detail }) => {
            ModelError::Strassen(Error::Unsupported(format!("{context}: {detail}")))
        }
        AuthorError::Exec(ref e) if e.to_string().to_ascii_lowercase().contains("cancelled") => {
            ModelError::Cancelled
        }
        other => ModelError::Execution(other.to_string()),
    }
}

fn fit_resize_rgb8(
    rgb: Vec<u8>,
    w: u32,
    h: u32,
    lim: u32,
) -> ModelResult<(u32, u32, Vec<u8>)> {
    let m = w.max(h);
    let (dw, dh) = if m <= lim || m == 0 {
        (w, h)
    } else {
        let s = f64::from(lim) / f64::from(m);
        (
            (f64::from(w) * s).round().max(1.0) as u32,
            (f64::from(h) * s).round().max(1.0) as u32,
        )
    };
    let out = if (dw, dh) == (w, h) {
        rgb
    } else {
        resize_lanczos3_rgb8(
            &rgb,
            w as usize,
            h as usize,
            dw as usize,
            dh as usize,
            RoundingMode::TiesToEven,
        )
        .map_err(|e| ModelError::Execution(e.to_string()))?
    };
    Ok((dw, dh, out))
}

fn decode_staged_image(
    a: &MediaRef,
    max_edge: Option<u32>,
    artifacts: &mut ArtifactStore,
) -> ModelResult<(Media, (u32, u32))> {
    let path = a
        .resolved
        .as_deref()
        .ok_or_else(|| bad(format!("staged image `{}` not resolved", a.raw)))?;
    let (w, h, rgb) = decode_image_file_rgb(path)
        .map_err(|e| ModelError::Execution(format!("decode image `{}`: {e}", a.raw)))?;
    let (dw, dh, resized) = fit_resize_rgb8(rgb, w, h, max_edge.unwrap_or(MAX_EDGE))?;
    let img = artifacts
        .register_image_rgb8(dw, dh, resized)
        .map_err(map_author_err)?;
    Ok((Media::Image(img), (dw, dh)))
}

fn decode_staged_video(
    a: &MediaRef,
    vs: &VideoParams,
    cancel: &AtomicBool,
    vision_sample_fps: f64,
    artifacts: &mut ArtifactStore,
) -> ModelResult<(Media, (u32, u32))> {
    let path = a
        .resolved
        .as_deref()
        .ok_or_else(|| bad(format!("staged video `{}` not resolved", a.raw)))?;
    // Preserve BOTH real source video FPS (from `ffprobe`) AND exact per-frame timestamps from
    // `sample_video_frames_rgb8` separately from target `vision_sample_fps` (`cr-445`) so long
    // clips (e.g. 5 min / 24 fps capped to 64 frames) retain true timestamps up to ~300s!
    let source_fps = Mp4Reader::probe(path)
        .ok()
        .filter(|p| p.fps_num > 0 && p.fps_den > 0)
        .map(|p| RationalFps::new(p.fps_num, p.fps_den))
        .unwrap_or_else(|| {
            let fps_num = ((vision_sample_fps * 1000.0).round().max(1.0)) as u32;
            RationalFps::new(fps_num, 1000)
        });
    let (frames, frame_times) = Mp4Reader::sample_video_frames_rgb8(
        path,
        vs.fps,
        vs.min_frames,
        vs.max_frames,
        vs.max_edge,
        vs.video_end,
        Some(cancel),
    )
    .map_err(|e| ModelError::Execution(format!("decode video `{}`: {e}", a.raw)))?;
    let first = frames
        .first()
        .ok_or_else(|| ModelError::Execution(format!("video `{}` decoded 0 frames", a.raw)))?;
    let (w, h) = (first.width as u32, first.height as u32);
    let host_frames: Vec<HostTensor> = frames
        .into_iter()
        .map(|f| {
            HostTensor::from_raw(
                TensorDesc::contiguous(vec![f.height, f.width, 3], DType::U8),
                f.data,
            )
            .map_err(map_author_err)
        })
        .collect::<ModelResult<_>>()?;
    let spec = VideoSpec::mp4(w, h, source_fps);
    let video = artifacts
        .register_video_with_timestamps(&spec, host_frames, &frame_times, None)
        .map_err(map_author_err)?;
    let target_sample_fps = vs.fps.unwrap_or(vision_sample_fps) as f32;
    Ok((
        Media::Video {
            video,
            fps: target_sample_fps,
        },
        (w, h),
    ))
}

fn configured_vision_fps(cfg: &Value) -> f64 {
    cfg.get("vision")
        .and_then(|v| v.get("video_sample_fps"))
        .and_then(Value::as_f64)
        .filter(|&f| f.is_finite() && f > 0.0)
        .unwrap_or(strassen_llm::qwen3_vl::DEFAULT_VIDEO_SAMPLE_FPS)
}

fn stop_reason_wire(stop: &StopReason) -> &'static str {
    match stop {
        StopReason::Eos | StopReason::StopString(_) | StopReason::StopToken(_) => "stop",
        StopReason::MaxTokens => "length",
        StopReason::Capacity { .. } => "capacity",
        StopReason::Cancelled => "cancelled",
    }
}

/// Warm in-process Strassen native LLM/VLM session powered by `AuthorSession` +
/// `LiveExecBackend` + `strassen_llm::{qwen3, qwen3_vl, qwen3_5}` (`cr-445`).
///
/// Field drop order is safety-critical: `_reclaim_guard` unregisters first, `session` drops next
/// so all `DeviceBuf`s, KV/prefix caches, and CUDA Graphs release while the CUDA context is live,
/// and `engine` drops last.
pub struct StrassenNativeLlmSession {
    #[cfg(feature = "cuda")]
    _reclaim_guard: Option<varena::HookGuard>,
    session: Arc<Mutex<AuthorSession>>,
    mounted: MountedNativeLlm,
    store: Arc<CheckpointWeightStore>,
    active_lora_digest: Option<u64>,
    tok_env: OnceLock<TokEnv>,
    h3_pe_assets: Option<H3ImagePeAssets>,
    default_system_prompt: Option<String>,
    vram_cap_bytes: Option<u64>,
    engine: Arc<Engine>,
}

impl std::fmt::Debug for StrassenNativeLlmSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StrassenNativeLlmSession")
            .field("mounted", &self.mounted)
            .field("vram_cap_bytes", &self.vram_cap_bytes)
            .finish()
    }
}

impl StrassenNativeLlmSession {
    /// Load a warm [`StrassenNativeLlmSession`] from the primary checkpoint bound in `weights`.
    pub fn load_from_weights(engine: Arc<Engine>, weights: &WeightSlots) -> ModelResult<Self> {
        let ckpt = primary_checkpoint(weights)?;
        if is_encode_only_gemma4_unified(ckpt) {
            return Err(bad(format!(
                "encode_only_checkpoint: {ENCODE_ONLY_GEMMA4_DETAIL}"
            )));
        }
        let comp_name = weights.component_name("model");
        let detected = inspect_cozytensors_llm_arch(ckpt, comp_name).map_err(|err| {
            tracing::warn!(error = %err, "{}", LlmUnavailable);
            ModelError::LlmUnavailable(LlmUnavailable)
        })?;
        if detected.to_native_llm().is_none() {
            tracing::warn!(
                arch = detected.as_str(),
                "architecture not natively supported by strassen-llm chat/VLM: {}",
                LlmUnavailable
            );
            return Err(ModelError::LlmUnavailable(LlmUnavailable));
        }
        if engine.is_cuda()
            && cozytensors_uses_ggml_encoding(ckpt, comp_name)
            && !probe_engine_has_ggml_ops(&engine)
        {
            tracing::warn!("GGML-encoded LLM checkpoint requires CUDA ggml-cuda sidecar ops");
            return Err(ModelError::LlmUnavailable(LlmUnavailable));
        }

        let vram_cap_bytes = weights
            .resource::<u64>(VRAM_CAP_BYTES_RESOURCE_KEY)
            .map(|b| *b)
            .filter(|&b| b > 0);
        let _vram_budget_hint = weights.resource::<u64>(VRAM_BUDGET_BYTES_RESOURCE_KEY);

        let store = Arc::new(CheckpointWeightStore::new());
        let mounted =
            mount_cozytensors_llm_into_store(&store, LLM_SLOT_NAME, ckpt, comp_name, false)
                .map_err(|e| match e {
                    Error::Unsupported(detail) => {
                        tracing::warn!(%detail, "{}", LlmUnavailable);
                        ModelError::LlmUnavailable(LlmUnavailable)
                    }
                    other => ModelError::Strassen(other),
                })?;

        let h3_pe_assets = H3ImagePeAssets::load(ckpt);
        let default_system_prompt = load_checkpoint_system_prompt(ckpt);
        Self::from_mounted(
            engine,
            store,
            mounted,
            vram_cap_bytes,
            h3_pe_assets,
            default_system_prompt,
        )
    }

    /// Construct directly from an already-mounted [`CheckpointWeightStore`] + [`MountedNativeLlm`]
    /// (also used by deterministic CPU unit tests).
    pub fn from_mounted(
        engine: Arc<Engine>,
        store: Arc<CheckpointWeightStore>,
        mounted: MountedNativeLlm,
        vram_cap_bytes: Option<u64>,
        h3_pe_assets: Option<H3ImagePeAssets>,
        default_system_prompt: Option<String>,
    ) -> ModelResult<Self> {
        let cfg = LiveBackendConfig {
            enable_cuda_graphs: engine.is_cuda(),
            oom_limit_bytes: vram_cap_bytes,
        };
        let mut backend = if engine.is_cuda() {
            LiveExecBackend::with_config_cuda(Arc::clone(&engine), cfg)
                .map_err(|e| ModelError::Execution(e.to_string()))?
        } else {
            LiveExecBackend::with_config(Arc::clone(&engine), cfg)
        };
        backend.set_pinned_dma_config(PinnedDmaConfig::default());
        // Retain pinned weights & warm CUDA Graphs across turns/plans when VRAM budget allows
        // (e.g. 9B Q8_0 on 16 GiB cards -> 0 weight reloads between chat turns!), relying on the
        // `varena::HookPriority::WarmCache` hook to evict cleanly when another model needs VRAM.
        backend.set_retain_pinned_within_budget(true);
        let budget = resolve_llm_hardware_budget(&engine, vram_cap_bytes, 0, 0);
        let spec = RequestSpec::new(1, OperationId::new("strassen-llm", "native-chat"), budget);
        let mut session = AuthorSession::with_backend(backend, spec);
        session.rebind_weights(Arc::clone(&store));
        let session = Arc::new(Mutex::new(session));

        // Register a `HookPriority::WarmCache` reclaim hook on `varena::GpuMemoryManager` so any
        // downstream diffusion model (`FLUX.3 Klein`, `Qwen-Image 2.1`, etc.) encountering VRAM
        // pressure automatically evicts resident LLM weights, KV/prefix caches, and CUDA Graphs
        // cleanly without hanging or OOM.
        #[cfg(feature = "cuda")]
        let reclaim_guard = if engine.is_cuda() {
            let dev = engine.device_ordinal();
            varena::GpuMemoryManager::get(dev).map(|mgr| {
                let weak_sess = Arc::downgrade(&session);
                let arch_name = mounted.arch.as_str();
                mgr.register_hook(Arc::new(varena::FnReclaimHook::new(
                    format!("gpu{dev}:native_llm_{arch_name}"),
                    varena::HookPriority::WarmCache,
                    move |_| {
                        let Some(sess_arc) = weak_sess.upgrade() else {
                            return 0;
                        };
                        let Ok(mut sess) = sess_arc.try_lock() else {
                            return 0;
                        };
                        let pinned_before = sess.backend().resident_pinned_bytes() as usize;
                        let arena_before = sess.backend().allocated_arena_bytes();
                        let before = pinned_before.saturating_add(arena_before);
                        if before == 0 {
                            return 0;
                        }
                        sess.drain_ephemeral();
                        tracing::info!(
                            device = dev,
                            arch = arch_name,
                            freed_mib = before / (1024 * 1024),
                            "varena WarmCache hook evicted resident native strassen-llm weights"
                        );
                        before
                    },
                )))
            })
        } else {
            None
        };

        Ok(Self {
            #[cfg(feature = "cuda")]
            _reclaim_guard: reclaim_guard,
            session,
            mounted,
            store,
            active_lora_digest: None,
            tok_env: OnceLock::new(),
            h3_pe_assets,
            default_system_prompt,
            vram_cap_bytes,
            engine,
        })
    }

    /// Resolve a LoRA layer target stem (raw GGUF/Strassen key OR HuggingFace PEFT key such as
    /// `base_model.model.model.layers.0.self_attn.q_proj`) to the exact mounted module stem in
    /// `self.store` (`LLM_SLOT_NAME`).
    fn resolve_lora_target_stem(&self, raw_target: &str) -> Option<String> {
        let trimmed = raw_target.trim().trim_end_matches(".weight");
        if self.store.contains(LLM_SLOT_NAME, &format!("{trimmed}.weight")) {
            return Some(trimmed.to_owned());
        }
        let stripped = trimmed
            .strip_prefix("base_model.model.")
            .or_else(|| trimmed.strip_prefix("base_model."))
            .unwrap_or(trimmed);
        if self
            .store
            .contains(LLM_SLOT_NAME, &format!("{stripped}.weight"))
        {
            return Some(stripped.to_owned());
        }
        if let Some(mapped) = hf_llm_to_gguf_key(&format!("{stripped}.weight"))
            && self.store.contains(LLM_SLOT_NAME, &mapped)
        {
            return Some(mapped.trim_end_matches(".weight").to_owned());
        }
        None
    }

    /// Canonicalize & validate a requested [`LoraSet`] against the mounted native LLM weights.
    /// Refuses loudly with a typed [`Error::Unsupported`] whenever an adapter is empty or targets
    /// keys absent from the checkpoint (NEVER silently ignores requested LoRAs!).
    fn canonicalize_llm_lora_set(&self, loras: &LoraSet) -> ModelResult<LoraSet> {
        let mut canonical = LoraSet::empty();
        for adapter in loras.adapters() {
            if adapter.layers.is_empty() {
                return Err(ModelError::Strassen(Error::Unsupported(format!(
                    "LLM LoRA `{}` contains 0 layer deltas; refusing to silently ignore empty LoRA",
                    adapter.name
                ))));
            }
            let mut unmatched: Vec<String> = Vec::new();
            let mut mapped_layers = Vec::with_capacity(adapter.layers.len());
            for delta in &adapter.layers {
                if let Some(stem) = self.resolve_lora_target_stem(&delta.target) {
                    let mut d = delta.clone();
                    d.target = stem;
                    mapped_layers.push(d);
                } else if unmatched.len() < 8 {
                    unmatched.push(delta.target.clone());
                }
            }
            if !unmatched.is_empty() {
                return Err(ModelError::Strassen(Error::Unsupported(format!(
                    "LLM LoRA `{}` targets unmatched weight(s) not present in mounted `{}` checkpoint: {:?}; refusing to silently ignore LoRA",
                    adapter.name,
                    self.mounted.arch.as_str(),
                    unmatched
                ))));
            }
            canonical.push(LoraAdapter {
                name: adapter.name.clone(),
                strength: adapter.strength,
                layers: mapped_layers,
            });
        }
        Ok(canonical)
    }

    /// Mount (or clear) runtime LoRAs onto this warm native LLM session via
    /// [`CheckpointWeightStore::set_adapter_stack`]. Rolls back atomically and refuses loudly on
    /// unmatched targets or non-bakeable quantized encodings (`cr-445`).
    pub fn apply_loras(&mut self, loras: &Arc<LoraSet>) -> ModelResult<()> {
        let incoming_digest = if loras.is_empty() {
            0
        } else {
            AdapterOverlay::from_lora_set(Arc::clone(loras)).digest()
        };
        if self.active_lora_digest == Some(incoming_digest) {
            return Ok(());
        }
        if loras.is_empty() {
            self.store.clear_adapters();
            let mut sess = self.session.lock().unwrap_or_else(|e| e.into_inner());
            sess.rebind_weights(Arc::clone(&self.store));
            self.active_lora_digest = Some(0);
            return Ok(());
        }
        let canonical = self.canonicalize_llm_lora_set(loras)?;
        let overlay = AdapterOverlay::from_lora_set(Arc::new(canonical));
        self.store
            .set_adapter_stack(vec![("llm_lora".to_owned(), overlay)])
            .map_err(map_author_err)?;
        let mut sess = self.session.lock().unwrap_or_else(|e| e.into_inner());
        sess.rebind_weights(Arc::clone(&self.store));
        self.active_lora_digest = Some(incoming_digest);
        Ok(())
    }

    #[inline]
    pub fn arch(&self) -> NativeLlmArch {
        self.mounted.arch
    }

    #[inline]
    pub fn is_vision_loaded(&self) -> bool {
        self.mounted.has_vision
    }

    fn ensure_tok_env(&self) -> ModelResult<&TokEnv> {
        if let Some(env) = self.tok_env.get() {
            return Ok(env);
        }
        let qt = QwenTokenizer::from_hf_tokenizer(
            self.mounted.tokenizer.clone(),
            EncodeOptions::default(),
        );
        let vocab_size = self
            .mounted
            .config_json
            .get("vocab_size")
            .and_then(Value::as_u64)
            .map(|v| v as usize);
        let env = build_tok_env(&qt, vocab_size)
            .map_err(|e| ModelError::Execution(format!("grammar tokenizer env: {e}")))?;
        let _ = self.tok_env.set(env);
        Ok(self.tok_env.get().expect("tok_env set"))
    }

    /// Execute a prepared & staged-resolved [`StrassenNativeLlmRequest`], invoking `on_delta`
    /// live for every visible streamed chunk.
    pub fn execute_request(
        &mut self,
        cancel: &Arc<AtomicBool>,
        req: &StrassenNativeLlmRequest,
        mut on_delta: Option<TextDeltaSink<'_>>,
    ) -> ModelResult<(ModelOutput, BTreeMap<String, Value>, u64)> {
        let mut artifacts = Vec::with_capacity(req.turns.len());
        let mut texts = Vec::with_capacity(req.turns.len());
        let mut p_sum = 0u32;
        let mut c_sum = 0u32;
        let mut pf_ms = 0.0_f64;
        let mut dc_ms = 0.0_f64;
        let mut tot_ms = 0.0_f64;
        let mut ttft0 = 0.0_f64;
        let mut first_int0: Option<f64> = None;
        let mut first_vis0: Option<f64> = None;
        let mut final_tok0 = 0.0_f64;
        let mut last_finish = "stop".to_owned();
        let mut graph_captures_delta = 0u64;
        let mut graph_replays_delta = 0u64;
        let mut cached_tokens_sum = 0u32;
        let mut prefix_hits_delta = 0u64;
        let mut prefix_misses_delta = 0u64;
        let mut pinned_evicted_delta = 0u64;
        let mut resident_pinned_after = 0u64;
        let vision_fps = configured_vision_fps(&self.mounted.config_json);

        for (idx, turn) in req.turns.iter().enumerate() {
            if cancel.load(Ordering::Acquire) {
                return Err(ModelError::Cancelled);
            }
            let t0 = Instant::now();

            // 1. Decode staged images & videos into a fresh request-scoped ArtifactStore.
            let artifact_store = Arc::new(Mutex::new(ArtifactStore::new()));
            let mut decoded_media: Vec<Media> = Vec::new();
            let mut media_dims: Vec<(u32, u32)> = Vec::new();
            let mut ref_prefix = String::new();
            let mut unnamed_count = 0usize;
            {
                let mut art = artifact_store.lock().unwrap_or_else(|e| e.into_inner());
                let fmt_lbl = |n: &str, o: usize| {
                    let t = n.trim();
                    if t.is_empty() {
                        format!("<ref{o}>")
                    } else if t.starts_with('<') && t.ends_with('>') {
                        t.to_owned()
                    } else {
                        format!("<{t}>")
                    }
                };
                for (i, nr) in turn.refs.iter().enumerate() {
                    if cancel.load(Ordering::Acquire) {
                        return Err(ModelError::Cancelled);
                    }
                    match nr {
                        NamedRef::Image { name, asset } => {
                            let (m, dims) =
                                decode_staged_image(asset, req.video.max_edge, &mut art)?;
                            decoded_media.push(m);
                            media_dims.push(dims);
                            ref_prefix.push_str(&format!(
                                "{}: {DEFAULT_MEDIA_MARKER}\n",
                                fmt_lbl(name, i + 1)
                            ));
                        }
                        NamedRef::Video { name, asset } => {
                            let (m, dims) = decode_staged_video(
                                asset,
                                &req.video,
                                cancel,
                                vision_fps,
                                &mut art,
                            )?;
                            decoded_media.push(m);
                            media_dims.push(dims);
                            ref_prefix.push_str(&format!(
                                "{}: {DEFAULT_MEDIA_MARKER}\n",
                                fmt_lbl(name, i + 1)
                            ));
                        }
                    }
                }
                for a in &turn.images {
                    if cancel.load(Ordering::Acquire) {
                        return Err(ModelError::Cancelled);
                    }
                    let (m, dims) = decode_staged_image(a, req.video.max_edge, &mut art)?;
                    decoded_media.push(m);
                    media_dims.push(dims);
                    unnamed_count += 1;
                }
                for a in &turn.videos {
                    if cancel.load(Ordering::Acquire) {
                        return Err(ModelError::Cancelled);
                    }
                    let (m, dims) =
                        decode_staged_video(a, &req.video, cancel, vision_fps, &mut art)?;
                    decoded_media.push(m);
                    media_dims.push(dims);
                    unnamed_count += 1;
                }
            }

            if !decoded_media.is_empty() && !self.mounted.has_vision {
                return Err(ModelError::Execution(format!(
                    "multimodal turn ({} media items) requires a vision tower, but `{}` checkpoint has none",
                    decoded_media.len(),
                    self.mounted.arch.as_str()
                )));
            }

            // 2. Compose system + user text with `<__media__>` placeholders.
            let existing = turn.text.matches(DEFAULT_MEDIA_MARKER).count();
            let total_media = decoded_media.len();
            let mut effective_sys = if req.system.trim().is_empty() {
                self.default_system_prompt.clone().unwrap_or_default()
            } else {
                req.system.clone()
            };
            let user_text = if let Some(h3) = self.h3_pe_assets.as_ref()
                && req.entrypoint != "generate"
                && req.system.trim().is_empty()
                && turn.refs.is_empty()
                && existing == 0
            {
                let (s, u) = h3.format_turn(&turn.text, &media_dims);
                effective_sys = s;
                u
            } else if !turn.refs.is_empty() {
                format!(
                    "{ref_prefix}{}{}",
                    DEFAULT_MEDIA_MARKER.repeat(unnamed_count),
                    turn.text
                )
            } else if existing == total_media && total_media > 0 {
                turn.text.clone()
            } else if existing == 0 {
                format!("{}{}", DEFAULT_MEDIA_MARKER.repeat(total_media), turn.text)
            } else {
                return Err(bad(format!(
                    "prompt has {existing} `{DEFAULT_MEDIA_MARKER}` markers for {total_media} visual inputs"
                )));
            };
            if effective_sys.contains(DEFAULT_MEDIA_MARKER) {
                return Err(bad(format!(
                    "`system` must not contain `{DEFAULT_MEDIA_MARKER}`"
                )));
            }

            // 3. Build optional `llguidance` JSON Schema logit filter + GenerateOptions.
            let logit_filter = if let Some(schema) = req.schema.as_ref() {
                let env = self.ensure_tok_env()?;
                let grammar = GrammarState::from_tokenizer_json_schema(env, schema)
                    .map_err(|e| bad(format!("invalid JSON schema: {e}")))?;
                let end_think_id = self.mounted.tokenizer.token_to_id("</think>");
                Some(LlguidanceLogitFilter {
                    grammar,
                    in_thinking: req.thinking,
                    end_think_id,
                    thinking_buf: String::new(),
                    tokenizer: self.mounted.tokenizer.clone(),
                })
            } else {
                None
            };
            let stop_bounded = Bounded::<String, 32>::new(req.stop.clone())
                .map_err(|e| bad(format!("invalid `stop` list: {e}")))?;
            let sampling = if req.temperature < 1e-3 {
                Sampling::Greedy
            } else {
                Sampling::Sample {
                    temperature: req.temperature,
                    top_k: req.top_k.unwrap_or(0).max(0) as u32,
                    top_p: req.top_p,
                    min_p: 0.0,
                    seed: u64::from(sanitize_llm_seed(req.seed.wrapping_add(idx as u32))),
                }
            };
            let penalties = Penalties {
                presence: req.presence_penalty.unwrap_or(0.0),
                frequency: req.frequency_penalty.unwrap_or(0.0),
                repeat: req.repeat_penalty.unwrap_or(1.0),
                last_n: u32::MAX,
            };
            // Owner decision (2026-12-22): Keep `DraftPolicy::Auto` OFF by default!
            let gen_opts = GenerateOptions {
                sampling,
                penalties,
                max_tokens: req.max_tokens,
                stop: stop_bounded,
                stop_tokens: Bounded::empty(),
                grammar: req
                    .schema
                    .as_ref()
                    .map(|s| Grammar::JsonSchema(s.to_string())),
                draft: DraftPolicy::Off,
                stream: Stream::Parts,
            };

            let reasoning = if req.thinking {
                Reasoning::On
            } else if self.mounted.arch == NativeLlmArch::Qwen3Vl {
                Reasoning::Default
            } else {
                Reasoning::Off
            };

            let (df, di) = match req.response_kind {
                NativeLlmResponseKind::AskTexts => ("texts", (idx + 1) as u32),
                NativeLlmResponseKind::SingleText => ("text", 0u32),
            };

            // 4. Execute through `AuthorSession` + `SessionRequestHost` + `Request::{template, session, generate}`!
            let mut visible_out = String::new();
            let mut trim_leading_ws = req.thinking;
            let mut first_vis_at: Option<Instant> = None;

            let (generated, llm_stats, caps_delta, reps_delta, evicted_d, resident_b) = {
                let mut sess = self.session.lock().unwrap_or_else(|e| e.into_inner());
                let own_pinned = sess.backend().resident_pinned_bytes();
                let own_arena = sess.backend().allocated_arena_bytes() as u64;
                let budget = resolve_llm_hardware_budget(
                    &self.engine,
                    self.vram_cap_bytes,
                    own_pinned,
                    own_arena,
                );
                let req_id = NEXT_LLM_REQ_ID.fetch_add(1, Ordering::Relaxed);
                let spec = RequestSpec::new(
                    req_id,
                    OperationId::new("strassen-llm", "native-chat"),
                    budget,
                )
                .with_cancel(Arc::clone(cancel));
                sess.set_request_spec(spec);

                let caps_before = sess.stats().cuda_graph_captures;
                let reps_before = sess.stats().cuda_graph_replays;
                let evicted_before = sess.stats().pinned_weights_evicted_total;
                let model_ref = self.mounted.model;
                let mut config_val = self.mounted.config_json.clone();
                let model_max_ctx = configured_max_context_len(&config_val);
                let effective_max_ctx = match (model_max_ctx, req.n_ctx.map(|n| n as usize)) {
                    (Some(m), Some(n)) => Some(m.min(n)),
                    (Some(m), None) => Some(m),
                    (None, Some(n)) => Some(n),
                    (None, None) => None,
                };
                if let Some(limit) = effective_max_ctx
                    && let Some(obj) = config_val.as_object_mut()
                {
                    obj.insert("max_position_embeddings".into(), json!(limit));
                }
                let tok_clone = self.mounted.tokenizer.clone();
                let is_raw_generate = req.entrypoint == "generate" && decoded_media.is_empty();

                let mut host = SessionRequestHost::new(&mut sess)
                    .with_default_slot(LLM_SLOT_NAME)
                    .with_artifact_store(Arc::clone(&artifact_store))
                    .with_slot_config_json(LLM_SLOT_NAME, config_val)
                    .with_tokenizer(LLM_SLOT_NAME, tok_clone)
                    .with_text_delta_cb(|delta: &TextDelta| {
                        if let Part::Text(chunk) = &delta.part {
                            let piece = if trim_leading_ws {
                                let trimmed = chunk.trim_start();
                                if trimmed.is_empty() {
                                    return;
                                }
                                trim_leading_ws = false;
                                trimmed
                            } else {
                                chunk.as_str()
                            };
                            if !piece.is_empty() {
                                first_vis_at.get_or_insert_with(Instant::now);
                                visible_out.push_str(piece);
                                if let Some(sink) = on_delta.as_deref_mut() {
                                    sink(df, di, piece);
                                }
                            }
                        }
                    });
                if let Some(filter) = logit_filter {
                    host = host.with_logit_filter(filter);
                }

                let run_res = with_request(&mut host, |author_req| {
                    let prompt_tokens = if is_raw_generate {
                        author_req.tokenize(
                            LLM_SLOT_NAME,
                            &user_text,
                            &TokenizeOpts {
                                add_special_tokens: false,
                                parse_special: true,
                                max_tokens: None,
                                pad_to: None,
                            },
                        )?
                    } else {
                        let mut parts: Vec<UserPart<'_>> =
                            Vec::with_capacity(decoded_media.len() * 2 + 1);
                        if decoded_media.is_empty() {
                            parts.push(UserPart::Text(&user_text));
                        } else {
                            let mut segs = user_text.split(DEFAULT_MEDIA_MARKER);
                            if let Some(first_seg) = segs.next()
                                && !first_seg.is_empty()
                            {
                                parts.push(UserPart::Text(first_seg));
                            }
                            for (media_item, seg) in decoded_media.iter().zip(segs) {
                                parts.push(UserPart::Media(media_item));
                                if !seg.is_empty() {
                                    parts.push(UserPart::Text(seg));
                                }
                            }
                        }
                        let hist_user_parts: Vec<Option<[UserPart<'_>; 1]>> = turn
                            .history
                            .iter()
                            .map(|(role, text)| match role {
                                ChatRole::User => Some([UserPart::Text(text.as_str())]),
                                ChatRole::Assistant => None,
                            })
                            .collect();
                        let hist_asst_parts: Vec<Option<[Part; 1]>> = turn
                            .history
                            .iter()
                            .map(|(role, text)| match role {
                                ChatRole::Assistant => Some([Part::Text(text.clone())]),
                                ChatRole::User => None,
                            })
                            .collect();
                        let mut turns = Vec::with_capacity(turn.history.len() + 2);
                        if !effective_sys.is_empty() {
                            turns.push(Turn::System(&effective_sys));
                        }
                        for i in 0..turn.history.len() {
                            if let Some(ref up) = hist_user_parts[i] {
                                turns.push(Turn::User(up));
                            } else if let Some(ref ap) = hist_asst_parts[i] {
                                turns.push(Turn::Assistant(ap));
                            }
                        }
                        turns.push(Turn::User(&parts));
                        let chat = Chat {
                            turns: &turns,
                            generation_prompt: true,
                            reasoning,
                            tools: None,
                        };
                        author_req.template(LLM_SLOT_NAME, model_ref, &chat)?
                    };
                    if let Some(limit) = effective_max_ctx
                        && (prompt_tokens.len() > limit
                            || (prompt_tokens.len() == limit && req.max_tokens > 0))
                    {
                        return Err(AuthorError::InvalidOp {
                            op: "StrassenNativeLlmSession::execute_request".into(),
                            detail: format!(
                                "context_length_exceeded: prompt length ({} tokens) exceeds context limit ({limit} tokens)",
                                prompt_tokens.len()
                            ),
                        });
                    }
                    let mut llm_session = author_req.session(LLM_SLOT_NAME).reusable();
                    let generating =
                        author_req.generate(&mut llm_session, &prompt_tokens, model_ref, &gen_opts);
                    block_on(generating)
                });

                let llm_stats = host.llm_stats();
                drop(host);
                let stats_after = sess.stats();
                let caps_d = stats_after
                    .cuda_graph_captures
                    .saturating_sub(caps_before);
                let reps_d = stats_after
                    .cuda_graph_replays
                    .saturating_sub(reps_before);
                let ev_d = stats_after
                    .pinned_weights_evicted_total
                    .saturating_sub(evicted_before);
                sess.settle_request_keep_warm();
                let res_b = sess.backend().resident_pinned_bytes();

                let gen_out = run_res.map_err(map_author_err)?;
                (gen_out, llm_stats, caps_d, reps_d, ev_d, res_b)
            };

            if matches!(generated.stop, StopReason::Cancelled) || cancel.load(Ordering::Acquire) {
                return Err(ModelError::Cancelled);
            }

            // Guarantee visible output matches the streamed delta concatenation verbatim.
            let final_text = if !visible_out.is_empty() || generated.text.is_empty() {
                visible_out
            } else if req.thinking {
                generated.text.trim_start().to_owned()
            } else {
                generated.text.clone()
            };

            let reason = stop_reason_wire(&generated.stop).to_owned();
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let turn_pf_ms = (llm_stats.last_prefill_us as f64) / 1000.0;
            let turn_dc_ms = (llm_stats.last_decode_us as f64) / 1000.0;
            let turn_ttft_ms = (llm_stats.last_ttft_us as f64) / 1000.0;
            let fv_ms = first_vis_at.map(|t| t.duration_since(t0).as_secs_f64() * 1000.0);
            if idx == 0 {
                ttft0 = fv_ms.unwrap_or(turn_ttft_ms);
                first_int0 = Some(turn_ttft_ms);
                first_vis0 = fv_ms;
                final_tok0 = ms;
            }
            pf_ms += turn_pf_ms;
            dc_ms += turn_dc_ms;
            tot_ms += ms;
            p_sum = p_sum.saturating_add(generated.usage.prompt);
            c_sum = c_sum.saturating_add(generated.usage.generated);
            cached_tokens_sum = cached_tokens_sum.saturating_add(generated.usage.cached);
            prefix_hits_delta = prefix_hits_delta.saturating_add(llm_stats.prefix_cache_hits);
            prefix_misses_delta = prefix_misses_delta.saturating_add(llm_stats.prefix_cache_misses);
            pinned_evicted_delta = pinned_evicted_delta.saturating_add(evicted_d);
            resident_pinned_after = resident_b;
            graph_captures_delta = graph_captures_delta.saturating_add(caps_delta);
            graph_replays_delta = graph_replays_delta.saturating_add(reps_delta);
            last_finish = reason.clone();

            texts.push(final_text.clone());
            artifacts.push(OutputArtifact::Text(TextArtifact {
                text: final_text,
                finish_reason: Some(reason),
                prompt_tokens: Some(generated.usage.prompt),
                completion_tokens: Some(generated.usage.generated),
            }));
        }

        let mut extra = BTreeMap::new();
        if let Some(schema) = req.schema.as_ref() {
            let vals: Vec<Value> = texts
                .iter()
                .enumerate()
                .map(|(i, t)| {
                    let v: Value = serde_json::from_str(t.trim()).map_err(|e| {
                        ModelError::Execution(format!("schema_validation_failed: turn {i}: {e}"))
                    })?;
                    validate_json_value(&v, schema).map_err(|e| {
                        ModelError::Execution(format!("schema_validation_failed: turn {i}: {e}"))
                    })?;
                    Ok(v)
                })
                .collect::<ModelResult<_>>()?;
            if req.response_kind == NativeLlmResponseKind::AskTexts {
                if vals.len() == 1 {
                    extra.insert("json".into(), vals[0].clone());
                }
                extra.insert("jsons".into(), Value::Array(vals));
            } else if let Some(first) = vals.into_iter().next() {
                extra.insert("json".into(), first);
            }
        }

        extra.extend([
            ("response_kind".into(), json!(req.response_kind.as_str())),
            ("finish_reason".into(), json!(last_finish)),
            ("arch".into(), json!(self.mounted.arch.as_str())),
            ("backend".into(), json!("strassen-llm")),
            (
                "usage".into(),
                json!({
                    "prompt_tokens": p_sum,
                    "cached_tokens": cached_tokens_sum,
                    "completion_tokens": c_sum,
                    "total_tokens": p_sum + c_sum,
                }),
            ),
            (
                "timing".into(),
                json!({
                    "ttft_ms": ttft0,
                    "first_internal_token_ms": first_int0,
                    "first_visible_delta_ms": first_vis0,
                    "final_token_ms": final_tok0,
                    "prefill_ms": pf_ms,
                    "decode_ms": dc_ms,
                    "total_ms": tot_ms,
                    "prompt_tok_per_s": if pf_ms > 0.0 { f64::from(p_sum) / (pf_ms / 1000.0) } else { 0.0 },
                    "decode_tok_per_s": if dc_ms > 0.0 { f64::from(c_sum) / (dc_ms / 1000.0) } else { 0.0 },
                    "graph_captures": graph_captures_delta,
                    "graph_replays": graph_replays_delta,
                    "prefix_cache_hits": prefix_hits_delta,
                    "prefix_cache_misses": prefix_misses_delta,
                    "pinned_weights_evicted": pinned_evicted_delta,
                    "resident_pinned_bytes": resident_pinned_after,
                }),
            ),
        ]);

        let peak_vram = self.engine.mem_info().map_or(0, |(u, _)| u);
        Ok((ModelOutput::Multi { artifacts }, extra, peak_vram))
    }
}

impl ModelSession for StrassenNativeLlmSession {
    fn engines(&self) -> Vec<Arc<Engine>> {
        vec![Arc::clone(&self.engine)]
    }

    fn set_loras(&mut self, loras: Arc<LoraSet>) -> ModelResult<()> {
        self.apply_loras(&loras)
    }

    fn handles_own_adapters(&self) -> bool {
        false
    }

    fn release_scratch(&mut self) {
        if let Ok(mut sess) = self.session.lock() {
            sess.drain_ephemeral_keep_pinned();
        }
    }

    fn demote(&mut self) {
        if let Ok(mut sess) = self.session.lock() {
            sess.drain_ephemeral();
        }
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Native Strassen LLM/VLM [`ModelPlugin`] serving `qwen3.5` and `qwen3` on `strassen-llm`
/// (`Qwen3`, `Qwen3-VL`, `Qwen3.5`) while keeping `qwen4` / `qwen3.6` / unsupported checkpoints
/// honestly refused as [`LlmUnavailable`] (`cr-445`).
#[derive(Debug, Default, Clone, Copy)]
pub struct StrassenNativeLlmPlugin;

const COMPANION_SPECS: &[&ModelSpec] = &[&qwen3::SPEC, &qwen3_5::SPEC, &qwen3_6::SPEC];

impl StrassenNativeLlmPlugin {
    /// Execute a prepared invocation with an optional streaming text-delta hook.
    pub fn run_prepared_with_sink(
        &self,
        ctx: &mut RunCtx<'_>,
        prepared: PreparedInvocation,
        mut on_delta: Option<TextDeltaSink<'_>>,
    ) -> ModelResult<ModelOutput> {
        let req = prepared.into_request::<StrassenNativeLlmRequest>()?;
        ctx.ensure_session::<StrassenNativeLlmSession>(self)?;
        let cancel = Arc::clone(ctx.cancellation());
        let active_loras = Arc::clone(ctx.loras());
        let (out, extra, peak) = {
            let (_step_ctx, sess_opt, progress) = ctx.run_parts_mut();
            let mut forward = |f: &str, i: u32, d: &str| {
                progress.on_text_delta(f, i, d);
                if let Some(cb) = on_delta.as_deref_mut() {
                    cb(f, i, d);
                }
            };
            let sess = sess_opt
                .and_then(|s| s.as_any_mut().downcast_mut::<StrassenNativeLlmSession>())
                .ok_or_else(|| ModelError::Execution("missing StrassenNativeLlmSession".into()))?;
            sess.apply_loras(&active_loras)?;
            sess.execute_request(&cancel, &req, Some(&mut forward))?
        };
        let meta = ctx.run_meta_mut();
        meta.prompt = req
            .turns
            .first()
            .map(|t| t.text.clone())
            .unwrap_or_default();
        meta.seed = u64::from(req.seed);
        meta.peak_vram_bytes = peak;
        meta.extra_doc_fields.extend(extra);
        Ok(out)
    }
}

impl ModelPlugin for StrassenNativeLlmPlugin {
    type Inputs = qwen4::AskInput;

    fn spec(&self) -> &'static ModelSpec {
        &qwen4::SPEC
    }

    fn companion_specs(&self) -> &'static [&'static ModelSpec] {
        COMPANION_SPECS
    }

    fn manages_own_adapters(&self) -> bool {
        false
    }

    fn wire_fields_for_entrypoint(&self, ep: &str) -> Option<&'static [InputFieldSpec]> {
        match ep {
            "" | "ask" | "caption" | "generate" => Some(qwen3::AskInput::FIELDS),
            "write" => Some(qwen3::WriteInput::FIELDS),
            _ => None,
        }
    }

    fn validate_before_load(&self, _: &PreparedInvocation, w: &WeightSlots) -> ModelResult<()> {
        let Ok(ckpt) = primary_checkpoint(w) else {
            return Ok(());
        };
        if is_encode_only_gemma4_unified(ckpt) {
            return Err(bad(format!(
                "encode_only_checkpoint: {ENCODE_ONLY_GEMMA4_DETAIL}"
            )));
        }
        let comp_name = w.component_name("model");
        let detected = inspect_cozytensors_llm_arch(ckpt, comp_name).map_err(|err| {
            tracing::warn!(error = %err, "{}", LlmUnavailable);
            ModelError::LlmUnavailable(LlmUnavailable)
        })?;
        if detected.to_native_llm().is_none() {
            tracing::warn!(
                arch = detected.as_str(),
                "refusing unsupported LLM architecture before load: {}",
                LlmUnavailable
            );
            return Err(ModelError::LlmUnavailable(LlmUnavailable));
        }
        Ok(())
    }

    fn warm_session_key(
        &self,
        _: &PreparedInvocation,
        w: &WeightSlots,
        _: InferenceProfile,
    ) -> Option<WarmSessionKeySpec> {
        primary_checkpoint(w)
            .ok()
            .map(|ck| WarmSessionKeySpec::new().with_primary_sha(ck.id().sha256.clone()))
    }

    fn load_session(
        &self,
        e: Arc<Engine>,
        w: &WeightSlots,
    ) -> ModelResult<Box<dyn ModelSession>> {
        Ok(Box::new(StrassenNativeLlmSession::load_from_weights(e, w)?))
    }

    fn load_session_for(
        &self,
        e: Arc<Engine>,
        w: &WeightSlots,
        _: Option<&WarmSessionKeySpec>,
    ) -> ModelResult<Box<dyn ModelSession>> {
        self.load_session(e, w)
    }

    fn prepare(
        &self,
        ep: &str,
        payload: Value,
        meta: &PrepareMeta,
    ) -> ModelResult<PreparedInvocation> {
        if meta.encode_only {
            return Err(bad(format!(
                "encode_only_checkpoint: {ENCODE_ONLY_GEMMA4_DETAIL}"
            )));
        }
        let r = StrassenNativeLlmRequest::from_payload(&meta.application, ep, &payload)?;
        let geom = r.plan_geometry();
        let mut prep = PreparedInvocation::new(r.entrypoint.clone(), r);
        prep.geometry = Some(geom);
        prep.lora_activations.insert("magic_prompt_lora".into(), 1.0);
        Ok(prep)
    }

    fn resolve_staged_prepared(
        &self,
        p: &mut PreparedInvocation,
        s: &StagedInputs,
    ) -> ModelResult<()> {
        let req = p.request_mut::<StrassenNativeLlmRequest>()?;
        req.resolve_staged(s)?;
        p.geometry = Some(req.plan_geometry());
        Ok(())
    }

    fn run_prepared(
        &self,
        ctx: &mut RunCtx<'_>,
        p: PreparedInvocation,
    ) -> ModelResult<ModelOutput> {
        self.run_prepared_with_sink(ctx, p, None)
    }

    fn run(&self, ctx: &mut RunCtx<'_>, inp: Self::Inputs) -> ModelResult<ModelOutput> {
        let mut staged = ctx.staged_inputs().clone();
        let mut ids = |v: &[cozy_plugin_spec::StagedMedia]| {
            Value::Array(
                v.iter()
                    .map(|m| {
                        if let Some(r) = m.resolved() {
                            staged.insert(r.clone());
                        }
                        Value::String(m.id().to_owned())
                    })
                    .collect(),
            )
        };
        let mut p = json!({
            "prompt": inp.prompt,
            "prompts": inp.prompts,
            "system": inp.system,
            "thinking": inp.thinking,
            "max_tokens": inp.max_tokens,
            "temperature": inp.temperature,
            "top_p": inp.top_p,
            "top_k": inp.top_k,
            "seed": inp.seed,
            "presence_penalty": inp.presence_penalty,
            "stop": inp.stop,
            "fps": inp.fps,
            "min_frames": inp.min_frames,
            "max_frames": inp.max_frames,
            "max_edge": inp.max_edge,
            "video_end": inp.video_end,
            "schema": inp.schema,
        });
        if !inp.images.is_empty() {
            p["images"] = ids(&inp.images);
        }
        if !inp.videos.is_empty() {
            p["videos"] = ids(&inp.videos);
        }
        let mut prep = self.prepare("ask", p, &PrepareMeta::default())?;
        self.resolve_staged_prepared(&mut prep, &staged)?;
        self.run_prepared(ctx, prep)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use strassen::SmArch;
    use strassen::tokenizer::Tokenizer;
    use strassen_llm::qwen3::Qwen3Config;
    use strassen_model::LocalRunHarness;
    use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Header, Location, Metadata, ObjectRef, Tensor};
    use tensorfs::store::{ReadOnlyStore, StoreWriter};

    fn meta(app: &str) -> PrepareMeta {
        PrepareMeta {
            application: app.into(),
            ..PrepareMeta::default()
        }
    }

    fn test_tokenizer() -> Tokenizer {
        let vocab = [
            "<unk>",
            "<|im_start|>",
            "<|im_end|>",
            "<|endoftext|>",
            "<think>",
            "</think>",
            "system",
            "user",
            "assistant",
            "hello",
            "world",
            "sky",
            "blue",
            "STOP",
            "\n",
            " ",
        ];
        Tokenizer::from_whitespace_vocab(&vocab)
    }

    #[test]
    fn request_parsing_and_validation_matches_qwen35_and_qwen3_contracts() {
        let p = StrassenNativeLlmPlugin;
        let q35 = p
            .prepare("caption", json!({"images": ["img0"]}), &meta("qwen3_5:app"))
            .unwrap()
            .into_request::<StrassenNativeLlmRequest>()
            .unwrap();
        assert_eq!(q35.response_kind, NativeLlmResponseKind::AskTexts);
        assert_eq!(q35.turns[0].text, DEFAULT_CAPTION_PROMPT);
        assert_eq!(q35.temperature, 0.0);

        let batch = p
            .prepare(
                "ask",
                json!({"prompts": [{"text": "one"}, {"prompt": "two"}]}),
                &meta("qwen3_5:app"),
            )
            .unwrap()
            .into_request::<StrassenNativeLlmRequest>()
            .unwrap();
        assert_eq!(batch.turn_count(), 2);

        // Retired & forbidden fields fail loudly.
        assert!(p.prepare("ask", json!({"instructions": "hi"}), &meta("qwen3_5:app")).is_err());
        assert!(
            p.prepare("ask", json!({"prompt": "hi", "thinking": true, "schema": {"type": "object"}}), &meta("qwen3_5:app"))
                .is_err()
        );
    }

    #[test]
    fn unsupported_llm_architectures_refuse_honestly_with_llm_unavailable() {
        let tmp = tempfile::tempdir().unwrap();
        let w = StoreWriter::open_exclusive(tmp.path()).unwrap();
        let h = w.handle();
        let make_ckpt = |model_type: &str| {
            let mut cfg = Config::new();
            cfg.insert("model_type".into(), json!(model_type));
            let dummy = h.put_bytes(&[0u8; 64]).unwrap();
            let hdr = Header::new(
                vec![ObjectRef::of(&[0u8; 64])],
                None,
                vec![Component {
                    name: "model".into(),
                    class: ClassRef::new("cozy", "1", "VisionLM"),
                    config: cfg,
                    tensors: vec![Tensor {
                        key: "token_embd.weight".into(),
                        dtype: Dtype::F32,
                        shape: vec![4, 4],
                        body: Body::Data(Location {
                            chunk: 0,
                            offset: 0,
                            length: 64,
                        }),
                    }],
                    assets: BTreeMap::new(),
                    config_file: None,
                }],
                Metadata::new(),
            )
            .unwrap();
            let _ = dummy;
            Arc::new(
                ReadOnlyStore::open(tmp.path())
                    .unwrap()
                    .checkpoint(&h.put_bytes(&hdr.to_cbor().unwrap()).unwrap())
                    .unwrap(),
            )
        };

        let plugin = StrassenNativeLlmPlugin;
        let prep = plugin
            .prepare("ask", json!({"prompt": "hi"}), &meta("qwen3_5:app"))
            .unwrap();
        for unsupported in ["qwen4exp", "qwen3_5_moe", "gemma4", "mistral3"] {
            let ck = make_ckpt(unsupported);
            let mut slots = WeightSlots::new();
            slots.insert_checkpoint("model", ck, Some("model".into()));
            let err = plugin.validate_before_load(&prep, &slots).unwrap_err();
            assert!(
                matches!(err, ModelError::LlmUnavailable(_)),
                "expected LlmUnavailable for `{unsupported}`, got {err:?}"
            );
        }
    }

    #[test]
    fn synthetic_cpu_e2e_qwen3_streams_deltas_verbatim_via_strassen_llm() {
        let tok = test_tokenizer();
        let vocab = tok.vocab_size();
        let cfg = Qwen3Config {
            layers: 1,
            hidden_size: 16,
            heads: 2,
            kv_heads: 2,
            head_dim: 8,
            intermediate_size: 32,
            vocab_size: vocab,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            tie_word_embeddings: true,
            fused_qkv: false,
            qkv_bias: false,
            max_position_embeddings: Some(256),
        };
        let store = Arc::new(CheckpointWeightStore::new());
        let insert_f32 = |key: &str, shape: &[usize], val: f32| {
            let numel: usize = shape.iter().product();
            let vals: Vec<f32> = (0..numel)
                .map(|i| val + ((i % 7) as f32) * 0.001)
                .collect();
            store
                .insert_f32(LLM_SLOT_NAME, key, shape.to_vec(), &vals)
                .unwrap();
        };
        insert_f32("token_embd.weight", &[vocab, 16], 0.05);
        insert_f32("blk.0.attn_norm.weight", &[16], 1.0);
        insert_f32("blk.0.attn_q.weight", &[16, 16], 0.02);
        insert_f32("blk.0.attn_k.weight", &[16, 16], 0.02);
        insert_f32("blk.0.attn_v.weight", &[16, 16], 0.02);
        insert_f32("blk.0.attn_q_norm.weight", &[8], 1.0);
        insert_f32("blk.0.attn_k_norm.weight", &[8], 1.0);
        insert_f32("blk.0.attn_output.weight", &[16, 16], 0.02);
        insert_f32("blk.0.ffn_norm.weight", &[16], 1.0);
        insert_f32("blk.0.ffn_gate.weight", &[32, 16], 0.02);
        insert_f32("blk.0.ffn_up.weight", &[32, 16], 0.02);
        insert_f32("blk.0.ffn_down.weight", &[16, 32], 0.02);
        insert_f32("output_norm.weight", &[16], 1.0);

        let mounted = MountedNativeLlm {
            arch: NativeLlmArch::Qwen3,
            model: NativeLlmArch::Qwen3.model(),
            config_json: serde_json::to_value(&cfg).unwrap(),
            tokenizer: tok,
            declared_layers: 1,
            retained_layers: 1,
            hidden_size: 16,
            has_vision: false,
            has_output_norm: true,
            uses_gguf_keys: true,
            approx_weight_bytes: 4096,
        };
        let engine = Engine::cpu(SmArch::Sm120);
        let sess = StrassenNativeLlmSession::from_mounted(
            Arc::clone(&engine),
            store,
            mounted,
            None,
            None,
            None,
        )
        .unwrap();

        let plugin = StrassenNativeLlmPlugin;
        let mut harness = LocalRunHarness::new()
            .with_engine(engine)
            .with_session(Box::new(sess));
        let mut ctx = harness.ctx().unwrap();
        let prep = plugin
            .prepare(
                "ask",
                json!({"prompts": [{"text": "hello"}, {"text": "world"}], "max_tokens": 3}),
                &meta("qwen3_5:app"),
            )
            .unwrap();
        let mut deltas = Vec::new();
        let ModelOutput::Multi { artifacts } = plugin
            .run_prepared_with_sink(
                &mut ctx,
                prep,
                Some(&mut |f, i, d| deltas.push((f.to_owned(), i, d.to_owned()))),
            )
            .unwrap()
        else {
            panic!("expected Multi");
        };
        assert_eq!(artifacts.len(), 2);
        for (i, art) in artifacts.iter().enumerate() {
            let OutputArtifact::Text(t) = art else {
                panic!("expected Text");
            };
            let joined: String = deltas
                .iter()
                .filter(|(_, idx, _)| *idx == (i + 1) as u32)
                .map(|(_, _, d)| d.as_str())
                .collect();
            assert_eq!(joined, t.text, "turn {i}: streamed deltas != final text");
        }
        assert_eq!(ctx.run_meta().extra_doc_fields["backend"], json!("strassen-llm"));
        assert_eq!(ctx.run_meta().extra_doc_fields["response_kind"], json!("ask_texts"));
    }

    fn build_synthetic_qwen3_session(
        max_pos: Option<usize>,
        vram_cap: Option<u64>,
    ) -> (Arc<Engine>, StrassenNativeLlmSession) {
        let tok = test_tokenizer();
        let vocab = tok.vocab_size();
        let cfg = Qwen3Config {
            layers: 1,
            hidden_size: 16,
            heads: 2,
            kv_heads: 2,
            head_dim: 8,
            intermediate_size: 32,
            vocab_size: vocab,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            tie_word_embeddings: true,
            fused_qkv: false,
            qkv_bias: false,
            max_position_embeddings: max_pos,
        };
        let store = Arc::new(CheckpointWeightStore::new());
        let insert_f32 = |key: &str, shape: &[usize], seed: usize| {
            let numel: usize = shape.iter().product();
            let vals: Vec<f32> = (0..numel)
                .map(|i| (((i.wrapping_mul(31).wrapping_add(seed)) % 19) as f32 - 9.0) * 0.03)
                .collect();
            store
                .insert_f32(LLM_SLOT_NAME, key, shape.to_vec(), &vals)
                .unwrap();
        };
        insert_f32("token_embd.weight", &[vocab, 16], 1);
        store
            .insert_f32(LLM_SLOT_NAME, "blk.0.attn_norm.weight", [16], &[1.0; 16])
            .unwrap();
        insert_f32("blk.0.attn_q.weight", &[16, 16], 2);
        insert_f32("blk.0.attn_k.weight", &[16, 16], 3);
        insert_f32("blk.0.attn_v.weight", &[16, 16], 4);
        store
            .insert_f32(LLM_SLOT_NAME, "blk.0.attn_q_norm.weight", [8], &[1.0; 8])
            .unwrap();
        store
            .insert_f32(LLM_SLOT_NAME, "blk.0.attn_k_norm.weight", [8], &[1.0; 8])
            .unwrap();
        insert_f32("blk.0.attn_output.weight", &[16, 16], 5);
        store
            .insert_f32(LLM_SLOT_NAME, "blk.0.ffn_norm.weight", [16], &[1.0; 16])
            .unwrap();
        insert_f32("blk.0.ffn_gate.weight", &[32, 16], 6);
        insert_f32("blk.0.ffn_up.weight", &[32, 16], 7);
        insert_f32("blk.0.ffn_down.weight", &[16, 32], 8);
        store
            .insert_f32(LLM_SLOT_NAME, "output_norm.weight", [16], &[1.0; 16])
            .unwrap();

        let mounted = MountedNativeLlm {
            arch: NativeLlmArch::Qwen3,
            model: NativeLlmArch::Qwen3.model(),
            config_json: serde_json::to_value(&cfg).unwrap(),
            tokenizer: tok,
            declared_layers: 1,
            retained_layers: 1,
            hidden_size: 16,
            has_vision: false,
            has_output_norm: true,
            uses_gguf_keys: true,
            approx_weight_bytes: 4096,
        };
        let engine = Engine::cpu(SmArch::Sm120);
        let sess = StrassenNativeLlmSession::from_mounted(
            Arc::clone(&engine),
            store,
            mounted,
            vram_cap,
            None,
            None,
        )
        .unwrap();
        (engine, sess)
    }

    #[test]
    fn llm_lora_mounts_hf_keyed_adapters_and_refuses_unmatched_loudly() {
        use strassen::adapter::{LoraFormat, LoraLayerDelta};
        let (_engine, mut sess) = build_synthetic_qwen3_session(Some(256), None);
        let plugin = StrassenNativeLlmPlugin;
        let cancel = Arc::new(AtomicBool::new(false));
        let req = plugin
            .prepare("ask", json!({"prompt": "hello world", "max_tokens": 4}), &meta("qwen3_5:app"))
            .unwrap()
            .into_request::<StrassenNativeLlmRequest>()
            .unwrap();

        // 1. Baseline generation with empty LoRA set.
        let (base_out, _, _) = sess.execute_request(&cancel, &req, None).unwrap();

        // 2. Unmatched LoRA target MUST fail loudly BEFORE execution (never silently ignored!).
        let mut bad_set = LoraSet::empty();
        bad_set.push(LoraAdapter {
            name: "bad_magic_prompt".into(),
            strength: 1.0,
            layers: vec![LoraLayerDelta {
                target: "base_model.model.model.layers.99.self_attn.q_proj".into(),
                down: vec![1.0; 16],
                up: vec![1.0; 16],
                rank: 1,
                in_features: 16,
                out_features: 16,
                alpha: 1.0,
                dora_magnitude: None,
                format: LoraFormat::Peft,
            }],
        });
        let err = sess.set_loras(Arc::new(bad_set)).unwrap_err();
        assert!(
            matches!(err, ModelError::Strassen(Error::Unsupported(_))),
            "unmatched LLM LoRA must fail loudly with Unsupported, got {err:?}"
        );

        // 3. Valid HF-keyed PEFT LoRA targeting `blk.0.attn_output` via HF key name mounts cleanly
        //    and actively modifies generation, then clearing restores exact baseline!
        let mut good_set = LoraSet::empty();
        let down: Vec<f32> = (0..16).map(|i| if i % 2 == 0 { 2.5 } else { -2.5 }).collect();
        let up: Vec<f32> = (0..16).map(|i| if i % 3 == 0 { 3.0 } else { -1.5 }).collect();
        good_set.push(LoraAdapter {
            name: "magic_prompt_lora".into(),
            strength: 1.0,
            layers: vec![LoraLayerDelta {
                target: "base_model.model.model.layers.0.self_attn.o_proj".into(),
                down,
                up,
                rank: 1,
                in_features: 16,
                out_features: 16,
                alpha: 4.0,
                dora_magnitude: None,
                format: LoraFormat::Peft,
            }],
        });
        sess.set_loras(Arc::new(good_set)).unwrap();
        let (lora_out, _, _) = sess.execute_request(&cancel, &req, None).unwrap();
        assert_ne!(
            format!("{base_out:?}"),
            format!("{lora_out:?}"),
            "mounted HF-keyed LLM LoRA must take effect on generation"
        );

        // Clearing LoRAs restores exact baseline output.
        sess.set_loras(LoraSet::empty_arc()).unwrap();
        let (restored_out, _, _) = sess.execute_request(&cancel, &req, None).unwrap();
        assert_eq!(format!("{base_out:?}"), format!("{restored_out:?}"));
    }

    #[test]
    fn context_limit_refuses_overlong_prompt_upfront_and_stops_cleanly_at_capacity() {
        let (_engine, mut sess) = build_synthetic_qwen3_session(Some(20), None);
        let plugin = StrassenNativeLlmPlugin;
        let cancel = Arc::new(AtomicBool::new(false));

        // 1. Prompt exceeding `max_position_embeddings = 20` is refused upfront with InvalidInput!
        let long_prompt = vec!["hello"; 25].join(" ");
        let over_req = plugin
            .prepare("ask", json!({"prompt": long_prompt, "max_tokens": 4}), &meta("qwen3_5:app"))
            .unwrap()
            .into_request::<StrassenNativeLlmRequest>()
            .unwrap();
        let err = sess.execute_request(&cancel, &over_req, None).unwrap_err();
        assert!(
            matches!(err, ModelError::InvalidInput(ref msg) if msg.contains("context_length_exceeded")),
            "expected context_length_exceeded InvalidInput, got {err:?}"
        );

        // 2. Prompt fitting inside `max_position_embeddings = 20` succeeds and stops cleanly at
        //    `capacity` instead of overrunning the model context window when `max_tokens` is huge!
        let ok_req = plugin
            .prepare("ask", json!({"prompt": "hello", "max_tokens": 64}), &meta("qwen3_5:app"))
            .unwrap()
            .into_request::<StrassenNativeLlmRequest>()
            .unwrap();
        let (ModelOutput::Multi { artifacts }, extra, _) =
            sess.execute_request(&cancel, &ok_req, None).unwrap()
        else {
            panic!("expected Multi");
        };
        let OutputArtifact::Text(t) = &artifacts[0] else {
            panic!("expected Text");
        };
        assert_eq!(extra["finish_reason"], json!("capacity"));
        assert!(
            t.prompt_tokens.unwrap_or(0) + t.completion_tokens.unwrap_or(0) <= 20,
            "generation must stop cleanly at max_position_embeddings=20"
        );
    }

    #[test]
    fn multiturn_chat_retains_weights_under_16gib_cap_and_hits_kv_prefix_cache() {
        let cap_16gib = Some(16 * GIB);
        let (_engine, mut sess) = build_synthetic_qwen3_session(Some(256), cap_16gib);
        let plugin = StrassenNativeLlmPlugin;
        let cancel = Arc::new(AtomicBool::new(false));

        // Turn 1: initial question via `messages`.
        let req1 = plugin
            .prepare(
                "ask",
                json!({
                    "system": "sky blue",
                    "messages": [{"role": "user", "content": "hello world"}],
                    "max_tokens": 3
                }),
                &meta("qwen3_5:app"),
            )
            .unwrap()
            .into_request::<StrassenNativeLlmRequest>()
            .unwrap();
        let (ModelOutput::Multi { artifacts: a1 }, extra1, _) =
            sess.execute_request(&cancel, &req1, None).unwrap()
        else {
            panic!("expected Multi");
        };
        let OutputArtifact::Text(t1) = &a1[0] else {
            panic!("expected Text");
        };
        assert_eq!(extra1["timing"]["pinned_weights_evicted"], json!(0));

        // Turn 2: follow-up turn extending Turn 1 -> MUST hit KV prefix cache AND evict 0 weights!
        let req2 = plugin
            .prepare(
                "ask",
                json!({
                    "system": "sky blue",
                    "messages": [
                        {"role": "user", "content": "hello world"},
                        {"role": "assistant", "content": t1.text},
                        {"role": "user", "content": "sky blue"}
                    ],
                    "max_tokens": 3
                }),
                &meta("qwen3_5:app"),
            )
            .unwrap()
            .into_request::<StrassenNativeLlmRequest>()
            .unwrap();
        let (_out2, extra2, _) = sess.execute_request(&cancel, &req2, None).unwrap();
        assert_eq!(
            extra2["timing"]["pinned_weights_evicted"],
            json!(0),
            "multi-turn chat under 16 GiB cap must NOT evict/reload pinned weights between turns"
        );
        assert!(
            extra2["usage"]["cached_tokens"].as_u64().unwrap_or(0) > 0,
            "Turn 2 must hit reusable KV prefix cache! usage={}",
            extra2["usage"]
        );
        assert!(
            extra2["timing"]["prefix_cache_hits"].as_u64().unwrap_or(0) >= 1,
            "Turn 2 must record prefix_cache_hits >= 1! timing={}",
            extra2["timing"]
        );
    }
}

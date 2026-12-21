//! Unified Strassen v1 [`ModelPlugin`] & [`ModelSession`] for native single-process LLM/VLM
//! inference across `_/qwen4`, `_/qwen3`, `_/qwen3.5`, `_/qwen3.6`, and Gemma-4 (`cr-401`, M0).
//!
//! Owner decision (2026-12-20): "no I want the llama (llm inference) single process, unified with the rest"

#![forbid(unsafe_code)]

use std::{any::Any, collections::BTreeMap, path::PathBuf, sync::{Arc, OnceLock, atomic::{AtomicBool, Ordering}}, time::Instant};
use cozy_model_catalog::models::{qwen3, qwen3_5, qwen3_6, qwen4};
use cozy_plugin_spec::{InputFieldSpec, MediaKind, ModelInputs, ModelOutput, ModelSpec, OutputArtifact, StagedInputs, TextArtifact};
use cozytensors::{Header, format::Component as CozyComponent};
use serde_json::{Map, Value, json};
use strassen::{DType, DenoiseGeometry, Error, WeightLoader, adapter::{InferenceProfile, parse_lora_key}, ctx::StepCtx, engine::Engine, nn::{add_in_place, copy_into, gelu_tanh, has_ggml_ops, mul, row_softmax_in_place, sigmoid_mul, silu, swiglu_split}, tokenizer::{EncodeOptions, Tokenizer}};
use strassen_media::{image::decode_image_file_rgb, mux::Mp4Reader, resize::{RoundingMode, resize_lanczos3_rgb8}};
use strassen_model::{ADAPTER_SLOTS_RESOURCE_KEY, AdapterCheckpointSlot, ModelError, ModelPlugin, ModelSession, PrepareMeta, PreparedInvocation, Result as ModelResult, RunCtx, VRAM_BUDGET_BYTES_RESOURCE_KEY, VRAM_CAP_BYTES_RESOURCE_KEY, WarmSessionKeySpec, WeightSlots};
use tensorfs::store::Checkpoint;
use crate::{TokEnv, build_tok_env, validate_json_value, chat_format::{ENCODE_ONLY_GEMMA4_DETAIL, H3ImagePeAssets, PromptTextSegment, StopStreamBuffer, ThinkStreamFilter, filter_thinking_text, format_chat_segments, is_encode_only_gemma4_unified, llm_seed, load_checkpoint_system_prompt, sanitize_llm_seed, tokenize_prompt_segments}, config::{LayerAttentionKind, LayerFfnKind, QwenArch}, cuda_decode::{DecodeGenerateRequest, DecodeGraphBuffers, GgmlWeightBank, QwenDecodeSession}, kv_cache::{DeviceKvCache, KvCachePlan, KvDType}, lora::{COMPOSED_ADAPTER_GRAPH_ASSET, LlmLoraAdapter, LlmLoraSet}, model::QwenLmModel, moe_stream::{MemoryRegime, StreamedExpertRuntime}, mtp::{MtpDisableReason, MtpSpeculativeDecoder}, state_machine::{DecodeStepMode, GrammarState, SamplingParams}, te_service::{DEFAULT_MEDIA_MARKER, LoadedVisionTower, load_vision_from_tensorfs_checkpoint, resolve_cozytensors_config_and_kv, select_llm_component}, tokenizer::{GgufValue, QwenTokenizer}, vision::{VisionPrefillInjection, VisionRgbImage, VisionTower, gemma4v::{Gemma4VisionConfig, preprocess_gemma4v_images}, preprocess_still_images, vision_config_from_cozy_component}};

/// Default captioning question matching `qwen3` / `qwen3.5` / `qwen3.6` / `qwen4` packages.
pub const DEFAULT_CAPTION_PROMPT: &str = "Say what this shows, in one or two plain sentences, for someone who can't see it: who or what it is and how it looks. Say only what you can see.";
/// Per-turn incremental text-delta hook: `(field, 1-based-or-0 index, visible_delta)`.
pub type TextDeltaSink<'a> = &'a mut dyn FnMut(&str, u32, &str);

const MAX_TEXT: usize = 1_048_576;
const MAX_MEDIA: usize = 16;
const MAX_EDGE: u32 = 4096;

/// Returns `true` when `header` contains a `Qwen3`/`Qwen3Vl`/`Qwen25Vl`/`Qwen35`/`Qwen35Moe`/
/// `Qwen4Exp`/`Gemma4` native LLM component (including `model.language_model.embed_tokens.weight`).
pub fn looks_like_qwen_lm_component(header: &Header) -> bool {
    header.components().iter().any(|c| {
        if c.tensors.is_empty() || c.name.eq_ignore_ascii_case("vision") { return false; }
        let ok = |t: &str| QwenArch::from_hf_tag(t).map_or_else(|| { let l = t.to_ascii_lowercase(); !l.ends_with("vision") && !l.contains("vision_tower") && ["qwen3", "qwen4", "qwen2_5_vl", "qwen25vl", "qwen2vl", "gemma4"].iter().any(|p| l.starts_with(p)) }, |a| a != QwenArch::Mistral3);
        let mut saw = false;
        for t in [c.config.get("general.architecture"), c.config.get("model_type"), c.config.get("text_config").and_then(|v| v.get("model_type"))].into_iter().flatten().filter_map(Value::as_str).chain(c.config.get("architectures").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str)) { saw = true; if ok(t) { return true; } }
        !saw && c.tensors.iter().any(|t| matches!(t.key.as_str(), "token_embd.weight" | "model.embed_tokens.weight" | "model.language_model.embed_tokens.weight" | "language_model.model.embed_tokens.weight" | "embed_tokens.weight"))
            && c.tensors.iter().any(|t| ["blk.0.", "model.layers.0.", "model.language_model.layers.0.", "language_model.model.layers.0.", "layers.0."].iter().any(|p| t.key.starts_with(p)))
    })
}

/// Wire output shape expected by Calcifer / `cozy-runtime`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeLlmResponseKind { AskTexts, SingleText }
impl NativeLlmResponseKind { pub const fn as_str(self) -> &'static str { match self { Self::AskTexts => "ask_texts", Self::SingleText => "single_text" } } }

#[derive(Clone, Debug, PartialEq, Eq)] struct MediaRef { raw: String, field_key: String, resolved: Option<PathBuf>, dims: Option<(u32, u32)> }
#[derive(Clone, Debug, PartialEq, Eq)] enum NamedRef { Image { name: String, asset: MediaRef }, Video { name: String, asset: MediaRef } }
#[derive(Clone, Debug, PartialEq, Eq)] struct LlmTurn { text: String, images: Vec<MediaRef>, videos: Vec<MediaRef>, refs: Vec<NamedRef> }
#[derive(Clone, Debug, Default, PartialEq)] struct VideoParams { fps: Option<f64>, min_frames: Option<usize>, max_frames: Option<usize>, max_edge: Option<u32>, video_end: Option<f64> }

/// Validated zero-I/O request prepared by [`NativeLlmPlugin::prepare`].
#[derive(Clone, Debug, PartialEq)]
pub struct NativeLlmRequest {
    pub entrypoint: String, pub response_kind: NativeLlmResponseKind, turns: Vec<LlmTurn>,
    pub system: String, pub thinking: bool, pub is_qwen4: bool, pub reasoning_effort: Option<String>,
    pub max_tokens: u32, pub temperature: f32, pub top_p: f32, pub top_k: Option<i32>,
    pub presence_penalty: Option<f32>, pub seed: u32, pub stop: Vec<String>,
    video: VideoParams, pub n_ctx: Option<u32>, pub schema: Option<Value>,
}

fn bad(m: impl Into<String>) -> ModelError { ModelError::InvalidInput(m.into()) }
fn opt_str(o: &Map<String, Value>, k: &str) -> ModelResult<String> { match o.get(k) { None | Some(Value::Null) => Ok(String::new()), Some(Value::String(s)) if s.len() <= MAX_TEXT => Ok(s.clone()), _ => Err(bad(format!("`{k}` must be string <= {MAX_TEXT} bytes"))) } }
fn opt_f64(o: &Map<String, Value>, k: &str, ok: impl Fn(f64) -> bool) -> ModelResult<Option<f64>> { match o.get(k) { None | Some(Value::Null) => Ok(None), Some(v) => v.as_f64().filter(|&f| f.is_finite() && ok(f)).map(Some).ok_or_else(|| bad(format!("invalid `{k}`"))) } }
fn opt_u64(o: &Map<String, Value>, k: &str, lo: u64, hi: u64) -> ModelResult<Option<u64>> { match o.get(k) { None | Some(Value::Null) => Ok(None), Some(v) => v.as_u64().filter(|n| (lo..=hi).contains(n)).map(Some).ok_or_else(|| bad(format!("`{k}` must be in {lo}..={hi}"))) } }
fn parse_media_ref(val: &Value, key: &str) -> ModelResult<MediaRef> {
    let raw = match val {
        Value::String(s) => s.trim(),
        Value::Object(o) => ["file", "asset", "id"].into_iter().find_map(|k| o.get(k).and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty())).ok_or_else(|| bad(format!("invalid media `{key}`")))?,
        _ => return Err(bad(format!("invalid media `{key}`"))),
    };
    let lc = raw.to_ascii_lowercase();
    if lc.starts_with("data:") { return Err(bad(format!("`{key}` does not accept inline data URIs; stage media via Invoke.inputs"))); }
    if raw.is_empty() || raw.len() > 256 || raw.bytes().any(|b| b == 0 || b.is_ascii_control()) || ["file:", "http://", "https://", "blob:"].iter().any(|p| lc.starts_with(p)) || raw.contains("..") || raw.contains('/') || raw.contains('\\') || raw.starts_with('~') { return Err(bad(format!("`{key}` must be a staged media ref id"))); }
    Ok(MediaRef { raw: raw.to_owned(), field_key: key.to_owned(), resolved: None, dims: None })
}
fn parse_media_list(val: Option<&Value>, pfx: &str) -> ModelResult<Vec<MediaRef>> {
    let Some(v) = val.filter(|v| !v.is_null()) else { return Ok(Vec::new()); };
    let a = v.as_array().ok_or_else(|| bad(format!("`{pfx}` must be an array")))?;
    if a.len() > MAX_MEDIA { return Err(bad(format!("`{pfx}` accepts at most {MAX_MEDIA} items"))); }
    a.iter().enumerate().map(|(i, x)| parse_media_ref(x, &format!("{pfx}.{i}"))).collect()
}
fn parse_refs(val: &Value, pfx: &str, out: &mut Vec<NamedRef>) -> ModelResult<()> {
    let mut add = |item: &Value, def: Option<&str>, ord: usize, key: &str| -> ModelResult<()> {
        let fb = || def.map(str::to_owned).unwrap_or_else(|| format!("ref{ord}"));
        let chk = |n: &str| if n.contains(DEFAULT_MEDIA_MARKER) || n.contains("__media__") { Err(bad(format!("reference name {n:?} contains reserved marker"))) } else { Ok(()) };
        if let Some(s) = item.as_str() { if !s.trim().is_empty() { let n = fb(); chk(&n)?; out.push(NamedRef::Image { name: n, asset: parse_media_ref(item, key)? }); } return Ok(()); }
        let o = item.as_object().ok_or_else(|| bad(format!("reference `{key}` must be string or object")))?;
        let name = ["key", "name", "id"].into_iter().find_map(|k| o.get(k).and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty())).map(str::to_owned).unwrap_or_else(fb);
        chk(&name)?;
        let ty = o.get("type").or_else(|| o.get("kind")).and_then(Value::as_str).map(|s| s.trim().to_ascii_lowercase());
        let is_vid = ty.as_deref() == Some("video") || o.get("video").is_some_and(|v| !v.is_null());
        if !is_vid && ty.as_deref().is_some_and(|t| t != "image") { return Err(bad(format!("unsupported reference type for `{name}`"))); }
        let asset = parse_media_ref(o.get(if is_vid { "video" } else { "image" }).or_else(|| o.get("file")).filter(|v| !v.is_null()).unwrap_or(item), key)?;
        out.push(if is_vid { NamedRef::Video { name, asset } } else { NamedRef::Image { name, asset } }); Ok(())
    };
    match val {
        Value::Array(a) => a.iter().enumerate().try_for_each(|(i, x)| add(x, None, i + 1, &format!("{pfx}.{i}.file"))),
        Value::Object(m) => m.iter().enumerate().try_for_each(|(i, (k, x))| if x.is_null() { Ok(()) } else { add(x, Some(k), i + 1, &format!("{pfx}.{k}.file")) }),
        _ => Err(bad(format!("`{pfx}` must be a JSON array or object"))),
    }
}

impl NativeLlmRequest {
    /// Parse & validate an `ask`, `caption`, `write`, or `generate` payload (zero disk/GPU work).
    pub fn from_payload(application: &str, entrypoint: &str, payload: &Value) -> ModelResult<Self> {
        let obj = payload.as_object().ok_or_else(|| bad("invoke payload must be a JSON object"))?;
        if obj.contains_key("instructions") { return Err(bad("The `instructions` field is retired; use `prompt` instead.")); }
        if ["mmproj", "mmproj_path"].iter().any(|k| obj.get(*k).is_some_and(|v| !v.is_null())) { return Err(bad("mmproj/mmproj_path is not permitted in request payloads")); }
        if obj.get("grammar").is_some_and(|v| !v.is_null()) { return Err(bad("raw `grammar` field is not supported; pass JSON Schema via `schema` instead")); }
        let ep = match entrypoint.trim().to_ascii_lowercase().as_str() { "" | "generate" => "generate", "ask" => "ask", "caption" => "caption", "write" => "write", o => return Err(bad(format!("unsupported entrypoint `{o}`"))) }.to_owned();
        if ep == "generate" && obj.get("messages").is_some_and(|v| !v.is_null()) { return Err(bad("`messages` is not supported on generic `generate`")); }
        let system = opt_str(obj, "system")?;
        if system.contains(DEFAULT_MEDIA_MARKER) { return Err(bad(format!("`system` must not contain reserved media marker `{DEFAULT_MEDIA_MARKER}`"))); }
        let exp_think = match obj.get("thinking") { None | Some(Value::Null) => None, Some(Value::Bool(b)) => Some(*b), _ => return Err(bad("`thinking` must be boolean")) };
        let reasoning_effort = match obj.get("reasoning_effort") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => { let n = s.trim().to_ascii_lowercase(); matches!(n.as_str(), "off" | "minimal" | "low" | "medium" | "high" | "xhigh").then_some(n).ok_or_else(|| bad(format!("unsupported `reasoning_effort` {s:?}")))?.into() }
            _ => return Err(bad("`reasoning_effort` must be string or null")),
        };
        let (app, is_qwen4) = (application.trim(), application.trim().eq_ignore_ascii_case("qwen4:app"));
        let thinking = if is_qwen4 {
            match (exp_think, reasoning_effort.as_deref()) {
                (Some(true), Some("off")) => return Err(bad("conflicting thinking settings: `thinking=true` + `reasoning_effort=\"off\"`")),
                (Some(false), Some(e)) if e != "off" => return Err(bad(format!("conflicting thinking settings: `thinking=false` + `reasoning_effort=\"{e}\"`"))),
                (None, Some(e)) if e != "off" => true, (x, _) => x.unwrap_or(false),
            }
        } else { exp_think.unwrap_or(false) };
        let schema = match obj.get("schema") { None | Some(Value::Null) => None, Some(v) if v.is_object() => Some(v.clone()), _ => return Err(bad("`schema` must be a JSON object")) };
        if schema.is_some() && thinking { return Err(bad("structured `schema` cannot be combined with `thinking=true`")); }
        let is_tb = ep == "write" || (ep == "caption" && if !app.is_empty() { app.eq_ignore_ascii_case("qwen3:app") } else { !obj.get("prompts").and_then(Value::as_array).is_some_and(|a| !a.is_empty()) && obj.get("prompt").is_some_and(Value::is_object) });
        let (dtok, dt, dp, dpp) = if ep == "generate" { (256, 0.0, 1.0, None) } else if is_tb { (1024, 0.7, 0.8, Some(1.5)) } else { (1024, 0.0, 1.0, None) };
        let max_tokens = opt_u64(obj, "max_tokens", 1, 32_768)?.map_or(dtok, |n| n as u32);
        let temperature = opt_f64(obj, "temperature", |t| (0.0..=2.0).contains(&t))?.map_or(dt, |t| t as f32);
        let top_p = opt_f64(obj, "top_p", |p| p > 0.0 && p <= 1.0)?.map_or(dp, |p| p as f32);
        let top_k = match obj.get("top_k") { None | Some(Value::Null) => None, Some(v) => Some(v.as_i64().and_then(|n| i32::try_from(n).ok()).filter(|&n| n >= 0).ok_or_else(|| bad("`top_k` must be >= 0"))?) };
        let presence_penalty = opt_f64(obj, "presence_penalty", |p| (-2.0..=2.0).contains(&p))?.map_or(dpp, |p| (p != 0.0).then_some(p as f32));
        let seed = opt_u64(obj, "seed", 0, 9_007_199_254_740_991)?.map_or(0, llm_seed);
        let stop = match obj.get("stop") {
            None | Some(Value::Null) => Vec::new(), Some(Value::String(s)) => vec![s.clone()],
            Some(Value::Array(a)) if a.len() <= 32 => a.iter().map(|v| v.as_str().map(str::to_owned).ok_or_else(|| bad("`stop` entries must be strings"))).collect::<ModelResult<_>>()?,
            _ => return Err(bad("`stop` must be a string or <= 32 strings")),
        };
        let n_ctx = opt_u64(obj, "n_ctx", 1, 262_144)?.map(|n| n as u32);
        let (min_frames, max_frames) = (opt_u64(obj, "min_frames", 2, 768)?.map(|n| n as usize), opt_u64(obj, "max_frames", 2, 768)?.map(|n| n as usize));
        if let (Some(lo), Some(hi)) = (min_frames, max_frames) && lo > hi { return Err(bad("`min_frames` > `max_frames`")); }
        let video = VideoParams { fps: opt_f64(obj, "fps", |f| f > 0.0 && f <= 30.0)?, min_frames, max_frames, max_edge: opt_u64(obj, "max_edge", 32, u64::from(MAX_EDGE))?.map(|n| n as u32), video_end: opt_f64(obj, "video_end", |s| s > 0.0)? };
        let (response_kind, turns) = match ep.as_str() {
            "generate" => (NativeLlmResponseKind::SingleText, vec![LlmTurn { text: obj.get("prompt").and_then(Value::as_str).filter(|s| s.len() <= MAX_TEXT).ok_or_else(|| bad("`generate` requires string `prompt`"))?.to_owned(), images: parse_media_list(obj.get("images"), "images")?, videos: parse_media_list(obj.get("videos"), "videos")?, refs: Vec::new() }]),
            "write" => (NativeLlmResponseKind::SingleText, vec![parse_textbox_turn(obj, false)?]),
            "caption" if is_tb => (NativeLlmResponseKind::SingleText, vec![parse_textbox_turn(obj, true)?]),
            "caption" => (NativeLlmResponseKind::AskTexts, parse_ask_turns(obj, true)?),
            _ => (NativeLlmResponseKind::AskTexts, parse_ask_turns(obj, false)?),
        };
        Ok(Self { entrypoint: ep, response_kind, turns, system, thinking, is_qwen4, reasoning_effort, max_tokens, temperature, top_p, top_k, presence_penalty, seed, stop, video, n_ctx, schema })
    }
    pub fn turn_count(&self) -> usize { self.turns.len() }
    /// Derive honest Stage-1 dry-run [`DenoiseGeometry`] from prompt text, `max_tokens`, `n_ctx`, and media.
    pub fn plan_geometry(&self) -> DenoiseGeometry {
        let (mut best_toks, mut best_vis, def_edge, def_vf) = (0usize, (0u32, 0u32, 0u32, 0u32), self.video.max_edge.unwrap_or(1024).min(MAX_EDGE), self.video.max_frames.unwrap_or(8).max(1) as u32);
        for t in &self.turns {
            let (mut ni, mut nv, mut mw, mut mh) = (t.images.len() as u32, t.videos.len() as u32, 0u32, 0u32);
            let mut obs = |a: &MediaRef| { if let Some((w, h)) = a.dims { mw = mw.max(w.min(def_edge)); mh = mh.max(h.min(def_edge)); } };
            t.images.iter().chain(&t.videos).for_each(&mut obs);
            for r in &t.refs { match r { NamedRef::Image { asset, .. } => { ni += 1; obs(asset); } NamedRef::Video { asset, .. } => { nv += 1; obs(asset); } } }
            let frames = ni.saturating_add(nv.saturating_mul(def_vf));
            let (w, h, vt) = if frames > 0 {
                let (w, h) = (if mw > 0 { mw } else { def_edge }, if mh > 0 { mh } else { def_edge });
                (w, h, ((w.div_ceil(28).max(1) as u64) * (h.div_ceil(28).max(1) as u64) * frames as u64).clamp(1, u32::MAX as u64) as u32)
            } else { (0, 0, 0) };
            let est = self.system.len().saturating_add(t.text.len()).div_ceil(3).max(1) + 64;
            best_toks = best_toks.max((est + vt as usize + self.max_tokens as usize + 64).max(self.n_ctx.unwrap_or(0) as usize));
            if vt > best_vis.3 || (vt == best_vis.3 && frames > best_vis.2) { best_vis = (w, h, frames, vt); }
        }
        DenoiseGeometry::new(best_vis.0, best_vis.1, best_vis.2, 1, best_toks.clamp(1, u32::MAX as usize) as u32, best_vis.3)
    }
    fn resolve_staged(&mut self, staged: &StagedInputs) -> ModelResult<()> {
        let res = |a: &mut MediaRef, kind: MediaKind| -> ModelResult<()> {
            if a.resolved.is_some() { return Ok(()); }
            let e = staged.get(&a.field_key).or_else(|| staged.get(&a.raw)).ok_or_else(|| bad(format!("unresolved staged {} `{}`", kind.as_str(), a.raw)))?;
            if e.kind != kind { return Err(bad(format!("staged `{}` kind mismatch", a.raw))); }
            a.resolved = Some(e.path().ok_or_else(|| bad(format!("staged `{}` missing path", a.raw)))?.to_path_buf());
            if let (Some(w), Some(h)) = (e.width, e.height) && w > 0 && h > 0 { a.dims = Some((w, h)); }
            Ok(())
        };
        for t in &mut self.turns {
            t.images.iter_mut().try_for_each(|a| res(a, MediaKind::Image))?;
            t.videos.iter_mut().try_for_each(|a| res(a, MediaKind::Video))?;
            t.refs.iter_mut().try_for_each(|r| match r { NamedRef::Image { asset, .. } => res(asset, MediaKind::Image), NamedRef::Video { asset, .. } => res(asset, MediaKind::Video) })?;
        }
        Ok(())
    }
}

fn parse_ask_turns(obj: &Map<String, Value>, is_caption: bool) -> ModelResult<Vec<LlmTurn>> {
    let (sp, si, sv) = (opt_str(obj, "prompt")?, parse_media_list(obj.get("images"), "images")?, parse_media_list(obj.get("videos"), "videos")?);
    if let Some(v) = obj.get("prompts").filter(|v| !v.is_null()) {
        let arr = v.as_array().ok_or_else(|| bad("`prompts` must be an array"))?;
        if !arr.is_empty() {
            if !sp.is_empty() || !si.is_empty() || !sv.is_empty() { return Err(bad("cannot combine `prompts` with top-level `prompt`/`images`/`videos`")); }
            if arr.len() > 64 { return Err(bad("`prompts` accepts at most 64 items")); }
            return arr.iter().enumerate().map(|(i, item)| {
                let m = item.as_object().ok_or_else(|| bad(format!("`prompts[{i}]` must be object")))?;
                let mut text = opt_str(m, if m.contains_key("text") { "text" } else { "prompt" })?;
                let (images, videos) = (parse_media_list(m.get("images"), &format!("prompts.{i}.images"))?, parse_media_list(m.get("videos"), &format!("prompts.{i}.videos"))?);
                if text.trim().is_empty() { if is_caption && (!images.is_empty() || !videos.is_empty()) { text = DEFAULT_CAPTION_PROMPT.to_owned(); } else { return Err(bad(format!("`prompts[{i}].text` must be non-empty"))); } }
                Ok(LlmTurn { text, images, videos, refs: Vec::new() })
            }).collect();
        }
    }
    let text = if !sp.trim().is_empty() { sp } else if !si.is_empty() || !sv.is_empty() { DEFAULT_CAPTION_PROMPT.to_owned() } else { return Err(bad("requires non-empty `prompt`, `images`, `videos`, or `prompts`")); };
    Ok(vec![LlmTurn { text, images: si, videos: sv, refs: Vec::new() }])
}

fn parse_textbox_turn(obj: &Map<String, Value>, is_caption: bool) -> ModelResult<LlmTurn> {
    let (mut text, mut refs) = (String::new(), Vec::new());
    match obj.get("prompt").filter(|v| !v.is_null()) {
        None => {}
        Some(Value::String(s)) if s.len() <= MAX_TEXT => text = s.clone(),
        Some(Value::Object(m)) => { text = opt_str(m, "text")?; if let Some(r) = m.get("references").filter(|v| !v.is_null()) { parse_refs(r, "prompt.references", &mut refs)?; } }
        _ => return Err(bad("`prompt` must be string or `{\"text\", \"references\"}`")),
    }
    if let Some(r) = obj.get("references").filter(|v| !v.is_null()) { parse_refs(r, "references", &mut refs)?; }
    let (images, videos) = (parse_media_list(obj.get("images"), "images")?, parse_media_list(obj.get("videos"), "videos")?);
    if refs.iter().filter(|r| matches!(r, NamedRef::Image { .. })).count() + images.len() > MAX_MEDIA || refs.iter().filter(|r| matches!(r, NamedRef::Video { .. })).count() + videos.len() > MAX_MEDIA { return Err(bad("too many image/video inputs")); }
    if !refs.is_empty() && text.contains(DEFAULT_MEDIA_MARKER) { return Err(bad(format!("`prompt` must not contain `{DEFAULT_MEDIA_MARKER}` with named references"))); }
    let has_media = !refs.is_empty() || !images.is_empty() || !videos.is_empty();
    let text = if is_caption { if !text.trim().is_empty() { format!("{DEFAULT_CAPTION_PROMPT}\n\n{text}") } else if has_media { DEFAULT_CAPTION_PROMPT.to_owned() } else { return Err(bad("caption requires media or prompt")); } } else if text.trim().is_empty() && !has_media { return Err(bad("write requires non-empty `prompt` or media")); } else { text };
    Ok(LlmTurn { text, images, videos, refs })
}

/// Warm in-process Strassen LLM/VLM session reused across requests (`cr-401`, M0).
pub struct NativeLlmSession {
    engine: Arc<Engine>, checkpoint: Option<Arc<Checkpoint>>, primary_sha256: String, component_name: String,
    model: Arc<QwenLmModel>, bank: Option<Arc<GgmlWeightBank>>, tokenizer: QwenTokenizer, add_bos: bool,
    tok_env: OnceLock<TokEnv>, vision: Option<LoadedVisionTower>, h3_pe_assets: Option<H3ImagePeAssets>,
    default_system_prompt: Option<String>, streamed_runtime: Option<StreamedExpertRuntime>,
    mtp_decoder: Option<MtpSpeculativeDecoder>, mtp_downgrade_reason: Option<String>, memory_regime: MemoryRegime,
    decode_session: Option<QwenDecodeSession>, lora: Option<Arc<LlmLoraSet>>, active_adapter_keys: Vec<(String, String)>,
}
impl std::fmt::Debug for NativeLlmSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.debug_struct("NativeLlmSession").field("arch", &self.model.config.arch).field("regime", &self.memory_regime).field("mtp_downgrade_reason", &self.mtp_downgrade_reason).finish() }
}

fn init_mtp_with_explicit_downgrade(model: &QwenLmModel, bank: Option<&GgmlWeightBank>, steps: usize, regime: MemoryRegime) -> (Option<MtpSpeculativeDecoder>, Option<String>) {
    match MtpSpeculativeDecoder::new(model, bank, steps, regime) {
        Ok(dec) if dec.is_enabled() => (Some(dec), None),
        Ok(dec) => {
            let reason = match dec.disabled_reason() {
                Some(MtpDisableReason::DisabledForStreamedExperts) => { tracing::warn!(arch = ?model.config.arch, regime = %regime.as_str(), steps, reason = "disabled_for_streamed_experts", "MTP downgraded"); "disabled_for_streamed_experts".into() }
                Some(MtpDisableReason::NoMtpWeightsInCheckpoint) => { if model.config.mtp.is_some() { tracing::warn!(arch = ?model.config.arch, regime = %regime.as_str(), steps, reason = "no_mtp_weights_in_checkpoint", "MTP config present without weights; downgraded"); } "no_mtp_weights_in_checkpoint".into() }
                Some(MtpDisableReason::RequestedZeroSteps) => "requested_zero_steps".into(),
                None => { tracing::warn!(arch = ?model.config.arch, regime = %regime.as_str(), steps, "MTP inactive; downgraded"); "mtp_inactive".into() }
            };
            (None, Some(reason))
        }
        Err(err) => { tracing::warn!(arch = ?model.config.arch, regime = %regime.as_str(), steps, error = %err, "MTP init failed; downgrading to undrafted decode"); (None, Some(format!("init_error: {err}"))) }
    }
}

impl NativeLlmSession {
    pub fn from_parts(engine: Arc<Engine>, model: Arc<QwenLmModel>, bank: Option<Arc<GgmlWeightBank>>, tokenizer: QwenTokenizer, add_bos: bool) -> Self {
        Self { engine, checkpoint: None, primary_sha256: String::new(), component_name: "model".into(), model, bank, tokenizer, add_bos, tok_env: OnceLock::new(), vision: None, h3_pe_assets: None, default_system_prompt: None, streamed_runtime: None, mtp_decoder: None, mtp_downgrade_reason: None, memory_regime: MemoryRegime::Resident, decode_session: None, lora: None, active_adapter_keys: Vec::new() }
    }
    #[inline] pub fn is_vision_loaded(&self) -> bool { self.vision.is_some() }
    #[inline] pub fn memory_regime(&self) -> MemoryRegime { self.memory_regime }
    #[inline] pub fn mtp_downgrade_reason(&self) -> Option<&str> { self.mtp_downgrade_reason.as_deref() }

    /// Load a warm [`NativeLlmSession`] from the primary checkpoint bound in `weights`.
    pub fn load_from_weights(engine: Arc<Engine>, weights: &WeightSlots) -> ModelResult<Self> {
        let ckpt = primary_checkpoint(weights)?;
        if is_encode_only_gemma4_unified(ckpt) { return Err(bad(format!("encode_only_checkpoint: {ENCODE_ONLY_GEMMA4_DETAIL}"))); }
        let comp = select_llm_component(ckpt, weights.component_name("model"))?;
        let (mut cfg, gguf_kv) = resolve_cozytensors_config_and_kv(ckpt, comp, true)?;
        let gguf = comp.tensors.iter().any(|t| t.key == "token_embd.weight" || t.key.starts_with("blk."));
        if gguf { cfg.zero_centered_rmsnorm = false; }
        if cfg.arch == QwenArch::Mistral3 { cfg.rope_is_neox = !gguf; }
        let (tokenizer, add_bos) = load_qwen_tokenizer(ckpt, comp, cfg.arch, gguf_kv.as_ref())?;
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 64 << 20)?;
        let vram = weights.resource::<u64>(VRAM_CAP_BYTES_RESOURCE_KEY).or_else(|| weights.resource::<u64>(VRAM_BUDGET_BYTES_RESOURCE_KEY)).map(|b| *b as usize)
            .or_else(|| (engine.vram_budget_bytes() > 0 && engine.vram_budget_bytes() < u64::MAX / 2).then_some(engine.vram_budget_bytes() as usize))
            .or_else(|| engine.mem_info().map(|(_, tot)| tot as usize));
        let kv_res = { let r = KvCachePlan::from_config(&cfg, KvDType::F16, cfg.max_position_embeddings.clamp(256, 4096), 2, 1).map_or(0, |p| p.total_payload_bytes).saturating_add(256 << 20); vram.map_or(r, |c| r.min(c / 4)) };
        let (mut bank, plan, host_experts) = GgmlWeightBank::load_from_cozytensors_with_streamed_plan(&ctx, ckpt.header(), &comp.name, &cfg, kv_res, vram, false, |loc, dst| ckpt.bytes_into(loc, dst).map_err(|e| Error::Weights(format!("cozytensors read: {e}"))))?;
        bank.tie_lm_head_to_embed_tokens_if_missing();
        if cfg.arch == QwenArch::Gemma4 && !cfg.attention_k_eq_v && cfg.layer_attention.iter().enumerate().any(|(i, a)| matches!(a, LayerAttentionKind::FullAttention { sliding_window: None, shared_kv_source_layer: None, .. }) && bank.get(&format!("model.layers.{i}.self_attn.k_proj.weight")).is_some() && bank.get(&format!("model.layers.{i}.self_attn.v_proj.weight")).is_none()) { cfg.attention_k_eq_v = true; }
        let mut model = QwenLmModel::load(cfg, &WeightLoader::from_persistent_tensors(bank.plain_tensors_map()))?;
        model.ple_scale = bank.ple_scale();
        for (i, l) in model.layers.iter_mut().enumerate() { if l.layer_scalar.is_none() { l.layer_scalar = bank.layer_scalar(i); } }
        if has_ggml_ops(&ctx) { let _ = bank.fuse_qkv_projections(&ctx, &model.config)?; }
        let streamed_runtime = host_experts.map(|s| StreamedExpertRuntime::new(&ctx, plan.clone(), s)).transpose()?;
        let (mtp_decoder, mtp_downgrade_reason) = init_mtp_with_explicit_downgrade(&model, Some(&bank), 2, plan.regime);
        Ok(Self { engine, checkpoint: Some(Arc::clone(ckpt)), primary_sha256: ckpt.id().sha256.clone(), component_name: comp.name.clone(), model: Arc::new(model), bank: Some(Arc::new(bank)), tokenizer, add_bos, tok_env: OnceLock::new(), vision: None, h3_pe_assets: H3ImagePeAssets::load(ckpt), default_system_prompt: load_checkpoint_system_prompt(ckpt), streamed_runtime, mtp_decoder, mtp_downgrade_reason, memory_regime: plan.regime, decode_session: None, lora: None, active_adapter_keys: Vec::new() })
    }

    fn sync_adapters(&mut self, ctx: &StepCtx, weights: &WeightSlots) -> ModelResult<()> {
        let slots = weights.resource::<Vec<AdapterCheckpointSlot>>(ADAPTER_SLOTS_RESOURCE_KEY);
        let cands: Vec<_> = slots.as_deref().map(Vec::as_slice).unwrap_or(&[]).iter().filter(|s| s.checkpoint.components().iter().any(|c| c.assets.contains_key(COMPOSED_ADAPTER_GRAPH_ASSET)) || (s.checkpoint.id().sha256 != self.primary_sha256 && s.checkpoint.components().iter().any(|c| c.tensors.iter().any(|t| parse_lora_key(&t.key).is_some())))).collect();
        let keys: Vec<_> = cands.iter().map(|s| (s.slot_name.clone(), s.checkpoint.id().sha256.clone())).collect();
        if keys == self.active_adapter_keys { return Ok(()); }
        let mut set = LlmLoraSet::new();
        for s in cands { set.push(LlmLoraAdapter::from_tensorfs_checkpoint(ctx, &s.checkpoint, None, 1.0)?); }
        self.lora = (!set.is_empty()).then(|| Arc::new(set)); self.active_adapter_keys = keys;
        if let Some(ds) = self.decode_session.as_mut() { ds.set_lora(self.lora.clone()); }
        Ok(())
    }
    fn ensure_tok_env(&self) -> ModelResult<&TokEnv> {
        if let Some(env) = self.tok_env.get() { return Ok(env); }
        let _ = self.tok_env.set(build_tok_env(&self.tokenizer, Some(self.model.config.vocab_size)).map_err(|e| ModelError::Execution(format!("grammar tokenizer env: {e}")))?);
        Ok(self.tok_env.get().expect("tok_env set"))
    }
    fn ensure_vision(&mut self, ctx: &StepCtx) -> ModelResult<LoadedVisionTower> {
        if let Some(ref v) = self.vision { return Ok(v.clone()); }
        if let Some(ref qv) = self.model.vision { return Ok(LoadedVisionTower::Qwen(Arc::new(qv.clone()))); }
        if let Some(ref gv) = self.model.gemma4_vision { return Ok(LoadedVisionTower::Gemma4(Arc::new(gv.clone()))); }
        let ck = self.checkpoint.as_ref().ok_or_else(|| ModelError::Execution("multimodal turn requires vision checkpoint".into()))?;
        let v = load_vision_from_tensorfs_checkpoint(ctx, ck, Some(&self.component_name), self.model.config.arch)?;
        self.vision = Some(v.clone()); Ok(v)
    }
    fn ensure_decode(&mut self, ctx: &StepCtx, needed: usize, mode: DecodeStepMode, grammar: Option<GrammarState>) -> ModelResult<()> {
        if let Some(ds) = self.decode_session.as_mut() && ds.kv_cache.kv_capacity() >= needed && ds.session.decode.step_mode == mode { ds.reset(ctx, &self.model, grammar)?; ds.set_lora(self.lora.clone()); return Ok(()); }
        self.decode_session = None;
        let mut ds = QwenDecodeSession::new(ctx, &self.model, "native-llm", 1, mode, KvDType::F16, needed.max(256).next_multiple_of(256), grammar, self.engine.is_cuda())?;
        ds.set_lora(self.lora.clone()); self.decode_session = Some(ds); Ok(())
    }

    /// Execute a prepared & staged-resolved [`NativeLlmRequest`], invoking `on_delta` per streamed chunk.
    pub fn execute_request(&mut self, step_ctx: &mut StepCtx, weights: &WeightSlots, cancel: &AtomicBool, req: &NativeLlmRequest, mut on_delta: Option<TextDeltaSink<'_>>) -> ModelResult<(ModelOutput, BTreeMap<String, Value>, u64)> {
        self.sync_adapters(step_ctx, weights)?;
        let (mut artifacts, mut texts) = (Vec::with_capacity(req.turns.len()), Vec::with_capacity(req.turns.len()));
        let (mut p_sum, mut c_sum, mut pf_ms, mut dc_ms, mut tot_ms, mut ttft0) = (0u32, 0u32, 0.0, 0.0, 0.0, 0.0);
        let (mut first_int0, mut first_vis0, mut final_tok0, mut replays_sum, mut readback_sum) = (None, None, 0.0, 0u64, 0u64);
        let (mut last_finish, eos_ids, primary_eos) = ("stop".to_owned(), self.tokenizer.eos_token_ids().to_vec(), primary_eos_id(&self.tokenizer, self.model.config.arch));
        for (idx, turn) in req.turns.iter().enumerate() {
            if cancel.load(Ordering::Acquire) { return Err(ModelError::Cancelled); }
            let t0 = Instant::now();
            let (ids, vis) = self.prepare_turn_tokens(step_ctx, req, turn, cancel)?;
            let grammar = req.schema.as_ref().map(|s| GrammarState::from_tokenizer_json_schema(self.ensure_tok_env()?, s).map_err(|e| bad(format!("invalid JSON schema: {e}")))).transpose()?;
            let use_mtp = grammar.is_none() && self.streamed_runtime.is_none() && self.mtp_decoder.as_ref().is_some_and(MtpSpeculativeDecoder::is_enabled);
            let mode = if use_mtp { DecodeStepMode::HostSyncMtp { draft_len: self.mtp_decoder.as_ref().map_or(0, |d| d.active_steps()) } } else { DecodeStepMode::SingleStepOverlap };
            let needed = (ids.len() + req.max_tokens as usize + 64).max(req.n_ctx.map_or(self.model.config.max_position_embeddings.clamp(256, 4096), |n| n as usize));
            self.ensure_decode(step_ctx, needed, mode, grammar)?;
            let gen_req = DecodeGenerateRequest {
                max_new_tokens: req.max_tokens as usize, eos_token_id: primary_eos, stop_sequence: None, draft_override: None,
                sampling: SamplingParams { temperature: if req.temperature < 1e-3 { 0.0 } else { req.temperature }, top_k: req.top_k.map_or(0, |k| k as usize), top_p: req.top_p, presence_penalty: req.presence_penalty.unwrap_or(0.0), frequency_penalty: 0.0, seed: u64::from(sanitize_llm_seed(req.seed.wrapping_add(idx as u32))) },
            };
            let (df, di) = match req.response_kind { NativeLlmResponseKind::AskTexts => ("texts", (idx + 1) as u32), NativeLlmResponseKind::SingleText => ("text", 0u32) };
            let (mut sbuf, mut tfilt, mut raw, mut n_gen) = (StopStreamBuffer::new(&req.stop), (req.entrypoint != "generate").then(|| ThinkStreamFilter::new(req.thinking)), String::new(), 0u32);
            let (mut hit_eos, mut hit_stop, mut cancelled, mut first_int, mut first_vis) = (false, false, false, None, None);
            let mut emit_vis = |v: &str| { if !v.is_empty() { first_vis.get_or_insert_with(Instant::now); if let Some(s) = on_delta.as_deref_mut() { s(df, di, v); } } };
            let mut emit = |c: &str| { if !c.is_empty() { raw.push_str(c); match tfilt.as_mut() { Some(f) => { let v = f.push(c); emit_vis(&v); } None => emit_vis(c) } } };
            let out = self.decode_session.as_mut().expect("decode session").generate_streaming(step_ctx, &self.model, self.bank.as_deref(), &ids, vis.as_ref(), self.streamed_runtime.as_mut(), if use_mtp { self.mtp_decoder.as_mut() } else { None }, &gen_req, |tok| {
                if cancel.load(Ordering::Acquire) { cancelled = true; return Ok(false); }
                first_int.get_or_insert_with(Instant::now);
                if eos_ids.contains(&tok) { hit_eos = true; return Ok(false); }
                n_gen = n_gen.saturating_add(1);
                let bytes = token_piece_bytes(&self.tokenizer, tok);
                if !bytes.is_empty() { let (chunk, stopped) = sbuf.push_bytes(&bytes); emit(&chunk); if stopped { hit_stop = true; return Ok(false); } }
                Ok(true)
            })?;
            emit(&sbuf.finish());
            if let Some(f) = tfilt.as_mut() { let tail = f.finish(); emit_vis(&tail); }
            if cancelled { return Err(ModelError::Cancelled); }
            let final_text = if req.entrypoint == "generate" { raw } else { postprocess_vlm(req.thinking, &raw) };
            let reason = if hit_eos || out.stopped_on_eos || hit_stop { "stop" } else { "length" }.to_owned();
            let (ms, fi_ms, fv_ms) = (t0.elapsed().as_secs_f64() * 1000.0, first_int.map(|t| t.duration_since(t0).as_secs_f64() * 1000.0), first_vis.map(|t| t.duration_since(t0).as_secs_f64() * 1000.0));
            if idx == 0 { ttft0 = fv_ms.or(fi_ms).unwrap_or(ms); first_int0 = fi_ms; first_vis0 = fv_ms; final_tok0 = ms; }
            replays_sum = replays_sum.saturating_add(out.graph_replays); readback_sum = readback_sum.saturating_add(out.host_readback_bytes);
            pf_ms += fi_ms.unwrap_or(ms); dc_ms += (ms - fi_ms.unwrap_or(ms)).max(0.0); tot_ms += ms; p_sum = p_sum.saturating_add(ids.len() as u32); c_sum = c_sum.saturating_add(n_gen); last_finish = reason.clone();
            texts.push(final_text.clone());
            artifacts.push(OutputArtifact::Text(TextArtifact { text: final_text, finish_reason: Some(reason), prompt_tokens: Some(ids.len() as u32), completion_tokens: Some(n_gen) }));
        }
        let mut extra = BTreeMap::new();
        if let Some(schema) = req.schema.as_ref() {
            let vals: Vec<Value> = texts.iter().enumerate().map(|(i, t)| {
                let v: Value = serde_json::from_str(t).map_err(|e| ModelError::Execution(format!("schema_validation_failed: turn {i}: {e}")))?;
                validate_json_value(&v, schema).map_err(|e| ModelError::Execution(format!("schema_validation_failed: turn {i}: {e}")))?; Ok(v)
            }).collect::<ModelResult<_>>()?;
            if req.response_kind == NativeLlmResponseKind::AskTexts { if vals.len() == 1 { extra.insert("json".into(), vals[0].clone()); } extra.insert("jsons".into(), Value::Array(vals)); }
            else if let Some(first) = vals.into_iter().next() { extra.insert("json".into(), first); }
        }
        let mtp_active = self.mtp_decoder.as_ref().is_some_and(MtpSpeculativeDecoder::is_enabled);
        let mtp_steps = self.mtp_decoder.as_ref().map_or(0, MtpSpeculativeDecoder::active_steps);
        extra.extend([
            ("response_kind".into(), json!(req.response_kind.as_str())), ("finish_reason".into(), json!(last_finish)),
            ("usage".into(), json!({"prompt_tokens": p_sum, "completion_tokens": c_sum, "total_tokens": p_sum + c_sum})),
            ("mtp".into(), json!({"enabled": mtp_active, "active_steps": mtp_steps, "downgrade_reason": self.mtp_downgrade_reason})),
            ("timing".into(), json!({"ttft_ms": ttft0, "first_internal_token_ms": first_int0, "first_visible_delta_ms": first_vis0, "final_token_ms": final_tok0, "prefill_ms": pf_ms, "decode_ms": dc_ms, "total_ms": tot_ms, "prompt_tok_per_s": if pf_ms > 0.0 { f64::from(p_sum) / (pf_ms / 1000.0) } else { 0.0 }, "decode_tok_per_s": if dc_ms > 0.0 { f64::from(c_sum) / (dc_ms / 1000.0) } else { 0.0 }, "graph_replays": replays_sum, "host_readback_bytes": readback_sum})),
        ]);
        Ok((ModelOutput::Multi { artifacts }, extra, self.engine.mem_info().map_or(0, |(u, _)| u)))
    }

    fn prepare_turn_tokens(&mut self, ctx: &StepCtx, req: &NativeLlmRequest, turn: &LlmTurn, cancel: &AtomicBool) -> ModelResult<(Vec<u32>, Option<VisionPrefillInjection>)> {
        let (mut media, mut pfx, mut unnamed) = (Vec::<VisionRgbImage>::new(), String::new(), 0usize);
        let fmt_lbl = |n: &str, o: usize| { let t = n.trim(); if t.is_empty() { format!("<ref{o}>") } else if t.starts_with('<') && t.ends_with('>') { t.to_owned() } else { format!("<{t}>") } };
        for (i, nr) in turn.refs.iter().enumerate() {
            if cancel.load(Ordering::Acquire) { return Err(ModelError::Cancelled); }
            match nr {
                NamedRef::Image { name, asset } => { media.push(decode_image(asset, req.video.max_edge)?); pfx.push_str(&format!("{}: {DEFAULT_MEDIA_MARKER}\n", fmt_lbl(name, i + 1))); }
                NamedRef::Video { name, asset } => { let fs = decode_video(asset, &req.video, cancel)?; pfx.push_str(&format!("{}: {}\n", fmt_lbl(name, i + 1), DEFAULT_MEDIA_MARKER.repeat(fs.len()))); media.extend(fs); }
            }
        }
        for a in &turn.images { if cancel.load(Ordering::Acquire) { return Err(ModelError::Cancelled); } media.push(decode_image(a, req.video.max_edge)?); unnamed += 1; }
        for a in &turn.videos { if cancel.load(Ordering::Acquire) { return Err(ModelError::Cancelled); } let fs = decode_video(a, &req.video, cancel)?; unnamed += fs.len(); media.extend(fs); }
        let (existing, total) = (turn.text.matches(DEFAULT_MEDIA_MARKER).count(), media.len());
        let mut sys = if req.system.trim().is_empty() { self.default_system_prompt.clone().unwrap_or_default() } else { req.system.clone() };
        let user = if let Some(h3) = self.h3_pe_assets.as_ref() && req.entrypoint != "generate" && req.system.trim().is_empty() && turn.refs.is_empty() && existing == 0 {
            let (s, u) = h3.format_turn(&turn.text, &media.iter().map(|m| (m.width, m.height)).collect::<Vec<_>>()); sys = s; u
        } else if !turn.refs.is_empty() { format!("{pfx}{}{}", DEFAULT_MEDIA_MARKER.repeat(unnamed), turn.text) }
        else if existing == total && total > 0 { turn.text.clone() }
        else if existing == 0 { format!("{}{}", DEFAULT_MEDIA_MARKER.repeat(total), turn.text) }
        else { return Err(bad(format!("prompt has {existing} `{DEFAULT_MEDIA_MARKER}` markers for {total} visual inputs"))); };
        if sys.contains(DEFAULT_MEDIA_MARKER) { return Err(bad(format!("`system` must not contain `{DEFAULT_MEDIA_MARKER}`"))); }
        let segs = if req.entrypoint == "generate" { vec![PromptTextSegment { text: user, parse_special: true }] } else { format_chat_segments(self.model.config.arch, req.is_qwen4, &sys, &user, req.thinking, req.reasoning_effort.as_deref()) };
        if media.is_empty() {
            let ids = tokenize_prompt_segments(self.tokenizer.inner(), &segs, self.add_bos);
            return if ids.is_empty() { Err(bad("prompt tokenized to 0 tokens")) } else { Ok((ids, None)) };
        }
        let tower = self.ensure_vision(ctx)?;
        let (prep, vs, pad, ve, vpad) = match &tower {
            LoadedVisionTower::Qwen(vt) => {
                let step = (vt.config().patch_size * vt.config().spatial_merge_size).max(1) as u32;
                let snapped: Vec<_> = media.into_iter().map(|m| fit_resize(m.rgb, m.width, m.height, req.video.max_edge.unwrap_or(MAX_EDGE), step)).collect::<ModelResult<_>>()?;
                let pad = self.tokenizer.token_to_id("<|image_pad|>").ok_or_else(|| ModelError::Execution("missing `<|image_pad|>`".into()))?;
                (preprocess_still_images(&snapped, vt.config())?, self.tokenizer.token_to_id("<|vision_start|>"), pad, self.tokenizer.token_to_id("<|vision_end|>"), self.tokenizer.token_to_id("<|video_pad|>"))
            }
            LoadedVisionTower::Gemma4(gt) => {
                let pad = self.tokenizer.token_to_id("<|image|>").or_else(|| self.tokenizer.token_to_id("<image_soft_token>")).ok_or_else(|| ModelError::Execution("missing `<|image|>`".into()))?;
                (preprocess_gemma4v_images(&media, &gt.config, None)?, None, pad, None, None)
            }
        };
        let counts: Vec<_> = prep.merged_grids.iter().map(|&(t, h, w)| t * h * w).collect();
        let ids = tokenize_with_media(self.tokenizer.inner(), &segs, self.add_bos, &counts, vs, pad, ve)?;
        let inj = tower.encode_and_build_injection(ctx, &ids, Some(pad), vpad, &prep.patch_batch)?;
        Ok((ids, Some(inj)))
    }
}

impl ModelSession for NativeLlmSession {
    fn engines(&self) -> Vec<Arc<Engine>> { vec![Arc::clone(&self.engine)] }
    fn handles_own_adapters(&self) -> bool { true }
    fn release_scratch(&mut self) { let _ = self.engine.sync_compute(); self.decode_session = None; self.engine.release_ephemeral_buffers(); }
    fn as_any_mut(&mut self) -> &mut dyn Any { self }
}

/// Strassen v1 [`ModelPlugin`] serving `_/qwen4`, `_/qwen3`, `_/qwen3.5`, `_/qwen3.6`, and Gemma-4.
#[derive(Debug, Default, Clone, Copy)]
pub struct NativeLlmPlugin;
impl NativeLlmPlugin {
    /// Execute a prepared invocation with an optional streaming text-delta hook (`PR-L7c`).
    pub fn run_prepared_with_sink(&self, ctx: &mut RunCtx<'_>, prepared: PreparedInvocation, mut on_delta: Option<TextDeltaSink<'_>>) -> ModelResult<ModelOutput> {
        let req = prepared.into_request::<NativeLlmRequest>()?;
        ctx.ensure_session::<NativeLlmSession>(self)?;
        let (weights, cancel) = (ctx.weights(), Arc::clone(ctx.cancellation()));
        let (out, extra, peak) = {
            let (step_ctx, sess_opt, progress) = ctx.run_parts_mut();
            let mut forward = |f: &str, i: u32, d: &str| {
                progress.on_text_delta(f, i, d);
                if let Some(cb) = on_delta.as_deref_mut() { cb(f, i, d); }
            };
            sess_opt.and_then(|s| s.as_any_mut().downcast_mut::<NativeLlmSession>()).ok_or_else(|| ModelError::Execution("missing NativeLlmSession".into()))?.execute_request(step_ctx, weights, &cancel, &req, Some(&mut forward))?
        };
        let meta = ctx.run_meta_mut();
        meta.prompt = req.turns.first().map(|t| t.text.clone()).unwrap_or_default();
        meta.seed = u64::from(req.seed); meta.peak_vram_bytes = peak; meta.extra_doc_fields.extend(extra);
        Ok(out)
    }
}

const COMPANION_SPECS: &[&ModelSpec] = &[&qwen3::SPEC, &qwen3_5::SPEC, &qwen3_6::SPEC];
impl ModelPlugin for NativeLlmPlugin {
    type Inputs = qwen4::AskInput;
    fn spec(&self) -> &'static ModelSpec { &qwen4::SPEC }
    fn companion_specs(&self) -> &'static [&'static ModelSpec] { COMPANION_SPECS }
    fn manages_own_adapters(&self) -> bool { true }
    fn wire_fields_for_entrypoint(&self, ep: &str) -> Option<&'static [InputFieldSpec]> { match ep { "" | "ask" | "caption" | "generate" => Some(qwen3::AskInput::FIELDS), "write" => Some(qwen3::WriteInput::FIELDS), _ => None } }
    fn validate_before_load(&self, _: &PreparedInvocation, w: &WeightSlots) -> ModelResult<()> { if let Ok(ck) = primary_checkpoint(w) && is_encode_only_gemma4_unified(ck) { return Err(bad(format!("encode_only_checkpoint: {ENCODE_ONLY_GEMMA4_DETAIL}"))); } Ok(()) }
    fn warm_session_key(&self, _: &PreparedInvocation, w: &WeightSlots, _: InferenceProfile) -> Option<WarmSessionKeySpec> { primary_checkpoint(w).ok().map(|ck| WarmSessionKeySpec::new().with_primary_sha(ck.id().sha256.clone())) }
    fn load_session(&self, e: Arc<Engine>, w: &WeightSlots) -> ModelResult<Box<dyn ModelSession>> { Ok(Box::new(NativeLlmSession::load_from_weights(e, w)?)) }
    fn load_session_for(&self, e: Arc<Engine>, w: &WeightSlots, _: Option<&WarmSessionKeySpec>) -> ModelResult<Box<dyn ModelSession>> { self.load_session(e, w) }
    fn prepare(&self, ep: &str, payload: Value, meta: &PrepareMeta) -> ModelResult<PreparedInvocation> {
        if meta.encode_only { return Err(bad(format!("encode_only_checkpoint: {ENCODE_ONLY_GEMMA4_DETAIL}"))); }
        let r = NativeLlmRequest::from_payload(&meta.application, ep, &payload)?;
        let geom = r.plan_geometry();
        let mut prep = PreparedInvocation::new(r.entrypoint.clone(), r);
        prep.geometry = Some(geom);
        Ok(prep)
    }
    fn resolve_staged_prepared(&self, p: &mut PreparedInvocation, s: &StagedInputs) -> ModelResult<()> {
        let req = p.request_mut::<NativeLlmRequest>()?;
        req.resolve_staged(s)?;
        p.geometry = Some(req.plan_geometry());
        Ok(())
    }
    fn run_prepared(&self, ctx: &mut RunCtx<'_>, p: PreparedInvocation) -> ModelResult<ModelOutput> { self.run_prepared_with_sink(ctx, p, None) }
    fn run(&self, ctx: &mut RunCtx<'_>, inp: Self::Inputs) -> ModelResult<ModelOutput> {
        let mut staged = ctx.staged_inputs().clone();
        let mut ids = |v: &[cozy_plugin_spec::StagedMedia]| Value::Array(v.iter().map(|m| { if let Some(r) = m.resolved() { staged.insert(r.clone()); } Value::String(m.id().to_owned()) }).collect());
        let mut p = json!({"prompt": inp.prompt, "prompts": inp.prompts, "system": inp.system, "thinking": inp.thinking, "max_tokens": inp.max_tokens, "temperature": inp.temperature, "top_p": inp.top_p, "top_k": inp.top_k, "seed": inp.seed, "presence_penalty": inp.presence_penalty, "stop": inp.stop, "fps": inp.fps, "min_frames": inp.min_frames, "max_frames": inp.max_frames, "max_edge": inp.max_edge, "video_end": inp.video_end, "schema": inp.schema});
        if !inp.images.is_empty() { p["images"] = ids(&inp.images); }
        if !inp.videos.is_empty() { p["videos"] = ids(&inp.videos); }
        let mut prep = self.prepare("ask", p, &PrepareMeta::default())?;
        self.resolve_staged_prepared(&mut prep, &staged)?;
        self.run_prepared(ctx, prep)
    }
    fn dry_run_step(&self, ctx: &mut StepCtx, geom: &DenoiseGeometry, weights: &WeightSlots) -> ModelResult<()> {
        let ck = primary_checkpoint(weights)?;
        if is_encode_only_gemma4_unified(ck) { return Err(bad(format!("encode_only_checkpoint: {ENCODE_ONLY_GEMMA4_DETAIL}"))); }
        let comp = select_llm_component(ck, weights.component_name("model"))?;
        let (cfg, _) = resolve_cozytensors_config_and_kv(ck, comp, true)?;
        cfg.validate()?;
        let seq = geom.text_tokens as usize;
        if seq == 0 || seq > cfg.max_position_embeddings { return Err(bad(format!("invalid dry-run context {seq} for max_position_embeddings {}", cfg.max_position_embeddings))); }
        let kv_plan = KvCachePlan::from_config(&cfg, KvDType::F16, seq, 1, 1)?;
        let (_kv, _bufs) = (DeviceKvCache::allocate(ctx, kv_plan.clone())?, DecodeGraphBuffers::allocate(ctx, &cfg, &kv_plan, 1)?);
        let qwen_vis = cfg.vision.clone().or_else(|| vision_config_from_cozy_component(comp).ok()).or_else(|| ck.header().components().iter().find_map(|c| vision_config_from_cozy_component(c).ok()));
        let gemma_vis = resolve_dry_run_gemma4_vision(ck, comp);
        let has_vis = qwen_vis.is_some() || gemma_vis.is_some();
        if geom.reference_tokens > 0 && !has_vis { return Err(bad("multimodal dry-run requested for text-only checkpoint without vision tower config")); }
        if geom.reference_tokens > 0 || (geom.frames > 0 && geom.width > 0 && geom.height > 0 && has_vis) { record_vision_dry_run(ctx, geom, qwen_vis.as_ref(), gemma_vis.as_ref())?; }
        let (d, hc) = (cfg.hidden_size, cfg.hyper_connection_count.max(1));
        let mut hidden = ctx.alloc([seq, hc * d], DType::F32)?;
        for (attn, ffn) in cfg.layer_attention.iter().zip(&cfg.layer_ffn) {
            ctx.scope(|s| {
                match *attn {
                    LayerAttentionKind::FullAttention { head_dim, num_kv_heads, .. } => {
                        let (qd, kvd) = (cfg.num_attention_heads * head_dim, num_kv_heads * head_dim);
                        let (q, k, v, mut ao, mut kt) = (s.alloc([seq, qd], DType::F32)?, s.alloc([seq, kvd], DType::F32)?, s.alloc([seq, kvd], DType::F32)?, s.alloc([seq, qd], DType::F32)?, s.alloc([seq, kvd], DType::F32)?);
                        copy_into(s, &q, &mut ao)?; copy_into(s, &k, &mut kt)?; add_in_place(s, &mut kt, &v)?;
                        if cfg.output_gated_attention { let g = s.alloc([seq, qd], DType::F32)?; let _ = sigmoid_mul(s, &ao, &g)?; }
                    }
                    LayerAttentionKind::GatedDeltaNet { num_k_heads, num_v_heads, key_head_dim, value_head_dim, .. } => {
                        let _ = silu(s, &s.alloc([seq, 2 * num_k_heads * key_head_dim + num_v_heads * value_head_dim], DType::F32)?)?;
                        let (gs, mut go) = (s.alloc([num_v_heads, key_head_dim, value_head_dim], DType::F32)?, s.alloc([num_v_heads, key_head_dim, value_head_dim], DType::F32)?);
                        copy_into(s, &gs, &mut go)?;
                    }
                    LayerAttentionKind::QsaSparseAttention { head_dim, num_kv_heads, indexer_dim, pool_size, .. } => {
                        let (q, mut ao) = (s.alloc([seq, cfg.num_attention_heads * head_dim], DType::F32)?, s.alloc([seq, cfg.num_attention_heads * head_dim], DType::F32)?); copy_into(s, &q, &mut ao)?;
                        let mut scores = s.alloc([seq, seq.div_ceil(pool_size.max(1)).max(1)], DType::F32)?; row_softmax_in_place(s, &mut scores)?;
                        let (ik, mut it) = (s.alloc([seq, indexer_dim.max(num_kv_heads * head_dim)], DType::F32)?, s.alloc([seq, indexer_dim.max(num_kv_heads * head_dim)], DType::F32)?); copy_into(s, &ik, &mut it)?;
                    }
                }
                match *ffn {
                    LayerFfnKind::DenseSwiGlu { intermediate_size: i } => { let _ = swiglu_split(s, &s.alloc([seq, i], DType::F32)?, &s.alloc([seq, i], DType::F32)?)?; }
                    LayerFfnKind::DenseGeGlu { intermediate_size: i } => { let a = gelu_tanh(s, &s.alloc([seq, i], DType::F32)?)?; let _ = mul(s, &a, &s.alloc([seq, i], DType::F32)?)?; }
                    LayerFfnKind::MoeSwiGlu { num_experts, top_k, expert_intermediate_size: ei, shared_expert_intermediate_size } => {
                        let mut router = s.alloc([seq, num_experts], DType::F32)?; row_softmax_in_place(s, &mut router)?;
                        let rows = seq.saturating_mul(top_k.max(1));
                        let (ri, mut ro) = (s.alloc([rows, d], DType::F32)?, s.alloc([rows, d], DType::F32)?); copy_into(s, &ri, &mut ro)?;
                        let _ = swiglu_split(s, &s.alloc([rows, ei], DType::F32)?, &s.alloc([rows, ei], DType::F32)?)?;
                        if let Some(sh) = shared_expert_intermediate_size { let _ = swiglu_split(s, &s.alloc([seq, sh], DType::F32)?, &s.alloc([seq, sh], DType::F32)?)?; }
                    }
                }
                let mut delta = s.alloc([seq, hc * d], DType::F32)?; copy_into(s, &hidden, &mut delta)?; add_in_place(s, &mut hidden, &delta)
            })?;
        }
        ctx.scope(|s| { let mut lo = s.alloc([1, cfg.vocab_size], DType::F32)?; copy_into(s, &s.alloc([1, cfg.vocab_size], DType::F32)?, &mut lo) })?;
        Ok(())
    }
}

fn resolve_dry_run_gemma4_vision(ck: &Checkpoint, comp: &CozyComponent) -> Option<Gemma4VisionConfig> {
    let parse = |c: &CozyComponent| Gemma4VisionConfig::from_cozytensors_config(&c.config.iter().map(|(k, v)| (k.clone(), v.clone())).collect(), Some(70), false, false).ok();
    parse(comp).or_else(|| ck.header().components().iter().find_map(parse))
}

fn record_vision_dry_run(ctx: &StepCtx, geom: &DenoiseGeometry, qv: Option<&crate::config::VisionTowerConfig>, gv: Option<&Gemma4VisionConfig>) -> ModelResult<()> {
    let (n_patches, patch_in, vh, vinter, merged, out_h, geglu) = if let Some(v) = qv {
        let (f, ps, m) = (geom.frames.max(1) as usize, v.patch_size.max(1), v.spatial_merge_size.max(1));
        let np = (f.div_ceil(v.temporal_patch_size.max(1)) * ((geom.height as usize).max(ps * m) / ps) * ((geom.width as usize).max(ps * m) / ps)).max((geom.reference_tokens as usize) * m * m).max(m * m);
        (np, v.patch_in_features(), v.hidden_size, v.intermediate_size, np.div_ceil(m * m).max(1), v.out_hidden_size, false)
    } else if let Some(g) = gv {
        let (f, ps, p) = (geom.frames.max(1) as usize, g.patch_size.max(1), g.pooling_kernel_size.max(1));
        let np = (f * ((geom.height as usize).max(ps) / ps) * ((geom.width as usize).max(ps) / ps)).max((geom.reference_tokens as usize) * p * p).max(p * p);
        (np, g.patch_in_features(), g.hidden_size, g.intermediate_size, np.div_ceil(p * p).max(1), g.out_hidden_size, true)
    } else { return Ok(()); };
    ctx.scope(|s| {
        let (pa, mut pb) = (s.alloc([n_patches, patch_in], DType::F32)?, s.alloc([n_patches, patch_in], DType::F32)?); copy_into(s, &pa, &mut pb)?;
        let (qa, mut qb) = (s.alloc([n_patches, 3 * vh], DType::F32)?, s.alloc([n_patches, 3 * vh], DType::F32)?); copy_into(s, &qa, &mut qb)?;
        if geglu { let (g, u) = (s.alloc([n_patches, vinter], DType::F32)?, s.alloc([n_patches, vinter], DType::F32)?); let a = gelu_tanh(s, &g)?; let _ = mul(s, &a, &u)?; }
        else { let m = s.alloc([n_patches, vinter], DType::F32)?; let _ = gelu_tanh(s, &m)?; }
        let (po, mut pc) = (s.alloc([merged, out_h], DType::F32)?, s.alloc([merged, out_h], DType::F32)?); copy_into(s, &po, &mut pc)
    })?;
    Ok(())
}

fn primary_checkpoint(w: &WeightSlots) -> ModelResult<&Arc<Checkpoint>> { w.checkpoint("model").or_else(|| w.checkpoint("llm")).or_else(|| w.checkpoint("text_encoder")).ok_or_else(|| ModelError::Weights("required checkpoint slot `model` is not bound".into())) }
fn load_qwen_tokenizer(ck: &Checkpoint, comp: &CozyComponent, arch: QwenArch, kv: Option<&BTreeMap<String, GgufValue>>) -> ModelResult<(QwenTokenizer, bool)> {
    let asset = |n: &str| ck.asset(&comp.name, n).ok().or_else(|| ck.components().iter().find_map(|c| ck.asset(&c.name, n).ok()));
    let tc = asset("tokenizer_config.json").and_then(|b| serde_json::from_slice::<Value>(&b).ok());
    let add_bos = tc.as_ref().and_then(|v| v.get("add_bos_token")).and_then(Value::as_bool).or_else(|| kv.and_then(|m| m.get("tokenizer.ggml.add_bos_token")).and_then(GgufValue::as_bool)).unwrap_or(matches!(arch, QwenArch::Mistral3 | QwenArch::Gemma4));
    let add_eos = tc.as_ref().and_then(|v| v.get("add_eos_token")).and_then(Value::as_bool).or_else(|| kv.and_then(|m| m.get("tokenizer.ggml.add_eos_token")).and_then(GgufValue::as_bool)).unwrap_or(false);
    if let Some(tok) = asset("tokenizer.json").and_then(|b| Tokenizer::from_json_bytes(&b).ok()) { return Ok((QwenTokenizer::from_hf_tokenizer(tok, EncodeOptions { add_bos, add_eos, ..EncodeOptions::default() }), add_bos)); }
    if let Some(m) = kv && let Ok(qt) = QwenTokenizer::from_gguf_kv(m) { return Ok((qt, add_bos)); }
    Err(ModelError::Weights(format!("component `{}` missing tokenizer.json and GGUF tokenizer metadata", comp.name)))
}
fn primary_eos_id(tok: &QwenTokenizer, arch: QwenArch) -> Option<u32> { (if arch == QwenArch::Gemma4 { &["<turn|>", "<eos>"][..] } else { &["<|im_end|>", "<|endoftext|>"][..] }).iter().find_map(|t| tok.token_to_id(t)).or_else(|| tok.eos_token_id()) }
fn token_piece_bytes(tok: &QwenTokenizer, id: u32) -> Vec<u8> { let inner = tok.inner(); if inner.is_special_token(id) && !inner.id_to_token(id).is_some_and(|s| matches!(s, "<think>" | "</think>" | "<|channel>" | "<channel|>" | "<|thought|>" | "<|/thought|>" | "<unused94>" | "<unused95>")) { Vec::new() } else { inner.decode_token_bytes(id).unwrap_or_default() } }
fn postprocess_vlm(thinking: bool, raw: &str) -> String { filter_thinking_text(thinking, raw) }
fn fit_resize(rgb: Vec<u8>, w: u32, h: u32, lim: u32, step: u32) -> ModelResult<VisionRgbImage> {
    let m = w.max(h);
    let (mut dw, mut dh) = if m <= lim || m == 0 { (w, h) } else { let s = f64::from(lim) / f64::from(m); ((f64::from(w) * s).round().max(1.0) as u32, (f64::from(h) * s).round().max(1.0) as u32) };
    if step > 1 { let sn = |v: u32| { let r = ((v + step / 2) / step).max(1) * step; if r > lim { (lim / step).max(1) * step } else { r } }; dw = sn(dw); dh = sn(dh); }
    let out = if (dw, dh) == (w, h) { rgb } else { resize_lanczos3_rgb8(&rgb, w as usize, h as usize, dw as usize, dh as usize, RoundingMode::TiesToEven).map_err(|e| ModelError::Execution(e.to_string()))? };
    Ok(VisionRgbImage::new(dw, dh, out)?)
}
fn decode_image(a: &MediaRef, max_edge: Option<u32>) -> ModelResult<VisionRgbImage> {
    let (w, h, rgb) = decode_image_file_rgb(a.resolved.as_deref().ok_or_else(|| bad(format!("staged image `{}` not resolved", a.raw)))?).map_err(|e| ModelError::Execution(format!("decode image `{}`: {e}", a.raw)))?;
    fit_resize(rgb, w, h, max_edge.unwrap_or(MAX_EDGE), 1)
}
fn decode_video(a: &MediaRef, vs: &VideoParams, cancel: &AtomicBool) -> ModelResult<Vec<VisionRgbImage>> {
    let p = a.resolved.as_deref().ok_or_else(|| bad(format!("staged video `{}` not resolved", a.raw)))?;
    let (frames, _) = Mp4Reader::sample_video_frames_rgb8(p, vs.fps, vs.min_frames, vs.max_frames, vs.max_edge, vs.video_end, Some(cancel)).map_err(|e| ModelError::Execution(format!("decode video `{}`: {e}", a.raw)))?;
    frames.into_iter().map(|f| Ok(VisionRgbImage::new(f.width as u32, f.height as u32, f.data)?)).collect()
}
fn tokenize_with_media(tok: &Tokenizer, segs: &[PromptTextSegment], add_bos: bool, counts: &[usize], vs: Option<u32>, pad: u32, ve: Option<u32>) -> ModelResult<Vec<u32>> {
    let (mut ids, mut mi) = (Vec::new(), 0usize);
    if add_bos && let Some((_, bos)) = tok.special_tokens().bos { ids.push(bos); }
    for seg in segs {
        let parts: Vec<&str> = seg.text.split(DEFAULT_MEDIA_MARKER).collect();
        for (i, part) in parts.iter().enumerate() {
            if !part.is_empty() { ids.extend(tok.encode_with_special_parsing(part, seg.parse_special)); }
            if i + 1 < parts.len() {
                let &n = counts.get(mi).ok_or_else(|| bad("media marker count exceeds visual inputs"))?;
                if let Some(s) = vs { ids.push(s); }
                ids.extend(std::iter::repeat_n(pad, n));
                if let Some(e) = ve { ids.push(e); }
                mi += 1;
            }
        }
    }
    if mi != counts.len() { Err(bad(format!("expanded {mi} media markers, expected {}", counts.len()))) } else { Ok(ids) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::QwenLmConfig;
    use cozytensors::format::{Body, ClassRef, Component, Config, Dtype, Location, Metadata, ObjectRef, Tensor};
    use strassen::SmArch; use strassen_model::LocalRunHarness; use tensorfs::store::{ReadOnlyStore, StoreWriter};
    fn meta(app: &str) -> PrepareMeta { PrepareMeta { application: app.into(), ..PrepareMeta::default() } }
    fn test_tokenizer() -> QwenTokenizer {
        let mut vocab = Map::new();
        for (i, t) in ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"].into_iter().enumerate() { vocab.insert(t.into(), json!(i)); }
        for b in *b"\n {}\":,abcdehiklorw01STOP" { let id = vocab.len(); vocab.insert(if b == b'\n' { "\u{010A}".into() } else if b == b' ' { "\u{0120}".into() } else { (b as char).to_string() }, json!(id)); }
        QwenTokenizer::from_hf_tokenizer(Tokenizer::from_json_value(&json!({"added_tokens": [{"id": 0, "content": "<|im_start|>", "special": true}, {"id": 1, "content": "<|im_end|>", "special": true}, {"id": 2, "content": "<|endoftext|>", "special": true}, {"id": 3, "content": "<think>", "special": true}, {"id": 4, "content": "</think>", "special": true}], "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false}, "decoder": {"type": "ByteLevel"}, "model": {"type": "BPE", "vocab": vocab, "merges": []}})).unwrap(), EncodeOptions::default())
    }
    #[test] fn specs_cover_all_four_models_and_component_matcher() {
        let p = NativeLlmPlugin;
        assert_eq!(std::iter::once(p.spec().id).chain(p.companion_specs().iter().map(|s| s.id)).collect::<Vec<_>>(), vec!["_/qwen4", "_/qwen3", "_/qwen3.5", "_/qwen3.6"]);
        assert!(p.manages_own_adapters());
        let chunk = ObjectRef::of(&[0u8; 64]);
        let mk = |name: &str, cfg: &[(&str, Value)], keys: &[&str]| {
            let mut c = Config::new(); for (k, v) in cfg { c.insert((*k).into(), v.clone()); }
            let ts = keys.iter().map(|&k| Tensor { key: k.into(), dtype: Dtype::F32, shape: vec![4], body: Body::Data(Location { chunk: 0, offset: 0, length: 16 }) }).collect();
            Header::new(vec![chunk.clone()], None, vec![Component { name: name.into(), class: ClassRef::new("cozy", "1", "VisionLM"), config: c, tensors: ts, assets: BTreeMap::new(), config_file: None }], Metadata::new()).unwrap()
        };
        assert!(looks_like_qwen_lm_component(&mk("model", &[("general.architecture", json!("qwen4exp"))], &["token_embd.weight"])));
        assert!(looks_like_qwen_lm_component(&mk("model", &[("model_type", json!("gemma4"))], &["model.embed_tokens.weight"])));
        assert!(looks_like_qwen_lm_component(&mk("model", &[], &["model.language_model.embed_tokens.weight", "model.language_model.layers.0.self_attn.q_proj.weight"])));
        assert!(!looks_like_qwen_lm_component(&mk("vision", &[("model_type", json!("qwen3_5_vision"))], &["visual.blocks.0.attn.qkv.weight"])));
        assert!(!looks_like_qwen_lm_component(&mk("model", &[("model_type", json!("mistral3"))], &["model.embed_tokens.weight"])));
        assert!(!looks_like_qwen_lm_component(&mk("transformer", &[], &["transformer_blocks.0.attn.to_q.weight"])));
    }
    #[test] fn retired_forbidden_conflicts_and_encode_only_fail_loudly() {
        let p = NativeLlmPlugin;
        for (ep, app, v, needle) in [
            ("ask", "qwen4:app", json!({"instructions": "hi"}), "retired"), ("ask", "qwen4:app", json!({"prompt": "hi", "mmproj": "/tmp/x.gguf"}), "mmproj"),
            ("generate", "", json!({"prompt": "hi", "grammar": "root ::= \"a\""}), "grammar"), ("generate", "", json!({"messages": []}), "messages"),
            ("ask", "qwen3_5:app", json!({"prompt": "hi", "images": ["data:image/png;base64,AA=="]}), "data"), ("ask", "qwen3_5:app", json!({"prompt": "hi", "system": "x <__media__>"}), "<__media__>"),
            ("write", "qwen3_5:app", json!({"prompt": {"text": "<__media__>", "references": [{"name": "r1", "file": "img0"}]}}), "<__media__>"),
            ("ask", "qwen3_5:app", json!({"prompt": "hi", "thinking": true, "schema": {"type": "object"}}), "thinking=true"),
            ("ask", "qwen4:app", json!({"prompt": "hi", "thinking": true, "reasoning_effort": "off"}), "conflicting"), ("ask", "qwen4:app", json!({"prompt": "hi", "thinking": false, "reasoning_effort": "high"}), "conflicting"),
        ] { assert!(p.prepare(ep, v, &meta(app)).unwrap_err().to_string().contains(needle), "expected {needle}"); }
        let tmp = std::env::temp_dir().join(format!("qwen_lm_plugin_g4_{}", std::process::id())); let _ = std::fs::remove_dir_all(&tmp);
        let w = StoreWriter::open_exclusive(&tmp).unwrap(); let mut cfg = Config::new(); cfg.insert("model_type".into(), json!("gemma4_unified"));
        let hdr = Header::new(vec![], None, vec![Component { name: "model".into(), class: ClassRef::new("t", "1", "M"), config: cfg, tensors: vec![], assets: BTreeMap::new(), config_file: None }], Metadata::new()).unwrap();
        let ck = Arc::new(ReadOnlyStore::open(&tmp).unwrap().checkpoint(&w.handle().put_bytes(&hdr.to_cbor().unwrap()).unwrap()).unwrap());
        let mut slots = WeightSlots::new(); slots.insert_checkpoint("model", ck, Some("model".into()));
        let enc_meta = PrepareMeta { encode_only: true, ..meta("qwen4:app") };
        assert!(p.prepare("ask", json!({"prompt": "hi"}), &enc_meta).unwrap_err().to_string().contains("encode_only_checkpoint"));
        let prep = p.prepare("ask", json!({"prompt": "hi"}), &meta("qwen4:app")).unwrap();
        assert!(p.validate_before_load(&prep, &slots).unwrap_err().to_string().contains(ENCODE_ONLY_GEMMA4_DETAIL));
        assert!(NativeLlmSession::load_from_weights(Engine::cpu(SmArch::Sm120), &slots).unwrap_err().to_string().contains("encode_only_checkpoint"));
        let _ = std::fs::remove_dir_all(&tmp);
    }
    #[test] fn response_kinds_caption_modes_batch_refs_and_filters() {
        let p = NativeLlmPlugin;
        let q3 = p.prepare("caption", json!({"prompt": {"text": "colors", "references": [{"name": "ref1", "file": "img0"}]}}), &meta("qwen3:app")).unwrap().into_request::<NativeLlmRequest>().unwrap();
        assert!(q3.response_kind == NativeLlmResponseKind::SingleText && q3.turns[0].text.starts_with(DEFAULT_CAPTION_PROMPT) && q3.turns[0].text.ends_with("colors") && (q3.temperature - 0.7).abs() < 1e-6 && q3.presence_penalty == Some(1.5));
        let q35 = p.prepare("caption", json!({"images": ["img0"]}), &meta("qwen3_5:app")).unwrap().into_request::<NativeLlmRequest>().unwrap();
        assert_eq!((q35.response_kind, q35.turns[0].text.as_str(), q35.temperature, q35.presence_penalty), (NativeLlmResponseKind::AskTexts, DEFAULT_CAPTION_PROMPT, 0.0, None));
        let batch = p.prepare("ask", json!({"prompts": [{"text": "a"}, {"prompt": "b"}]}), &meta("qwen4:app")).unwrap().into_request::<NativeLlmRequest>().unwrap();
        assert_eq!((batch.response_kind, batch.turn_count()), (NativeLlmResponseKind::AskTexts, 2));
        assert!(p.prepare("ask", json!({"prompt": "x", "prompts": [{"text": "a"}]}), &meta("qwen4:app")).is_err());
        let wr = p.prepare("write", json!({"prompt": "compare <a1>", "references": {"a1": {"type": "image", "file": "img0"}}}), &meta("qwen4:app")).unwrap().into_request::<NativeLlmRequest>().unwrap();
        assert_eq!((wr.response_kind, wr.turns[0].refs.len()), (NativeLlmResponseKind::SingleText, 1));
        assert_eq!((postprocess_vlm(true, "plan</think>\n ok"), postprocess_vlm(true, "unclosed"), postprocess_vlm(false, "<think>x</think> hi")), ("ok".into(), "".into(), "hi".into()));
    }
    #[test] fn synthetic_cpu_e2e_dry_run_streaming_and_schema_validation() {
        let p = NativeLlmPlugin;
        // A5b: dry_run_step fails closed on missing checkpoint / empty WeightSlots (no silent BF16 fallback!).
        assert!(p.build_dry_run_tape(SmArch::Sm120, 1, 0, &DenoiseGeometry::image(64, 64), &WeightSlots::new()).is_err());
        let (engine, tok) = (Engine::cpu(SmArch::Sm120), test_tokenizer());
        let mut cfg = QwenLmConfig::tiny_for_arch(QwenArch::Qwen3); cfg.vocab_size = tok.vocab_size();
        let model = Arc::new(QwenLmModel::load(cfg, &WeightLoader::synthetic_on(Arc::clone(&engine), strassen::QuantLane::Bf16, 17)).unwrap());
        let sess = NativeLlmSession::from_parts(Arc::clone(&engine), model, None, tok, false);
        assert!(sess.handles_own_adapters() && !sess.is_vision_loaded());
        let mut harness = LocalRunHarness::new().with_engine(engine).with_session(Box::new(sess));
        let mut ctx = harness.ctx().unwrap();
        let prep = p.prepare("ask", json!({"prompts": [{"text": "hello"}, {"text": "world"}], "max_tokens": 3, "stop": ["STOP"]}), &meta("qwen4:app")).unwrap();
        assert!(prep.geometry.is_some_and(|g| g.text_tokens >= 68 && g.frames == 0 && g.reference_tokens == 0));
        let mut deltas = Vec::new();
        let ModelOutput::Multi { artifacts } = p.run_prepared_with_sink(&mut ctx, prep, Some(&mut |f, i, d| deltas.push((f.to_owned(), i, d.to_owned())))).unwrap() else { panic!("expected Multi") };
        assert_eq!(artifacts.len(), 2); assert!(artifacts.iter().all(|a| matches!(a, OutputArtifact::Text(_))));
        // Q3: concatenated streamed visible deltas per turn MUST equal final returned text verbatim!
        for (i, art) in artifacts.iter().enumerate() {
            let OutputArtifact::Text(t) = art else { panic!("expected Text") };
            let joined: String = deltas.iter().filter(|(_, idx, _)| *idx == (i + 1) as u32).map(|(_, _, d)| d.as_str()).collect();
            assert_eq!(joined, t.text, "turn {i}: streamed visible deltas diverged from final text");
        }
        assert_eq!(ctx.run_meta().extra_doc_fields["response_kind"], json!("ask_texts"));
        assert!(ctx.run_meta().extra_doc_fields["usage"]["completion_tokens"].as_u64().unwrap() > 0);
        let timing = &ctx.run_meta().extra_doc_fields["timing"];
        for k in ["first_internal_token_ms", "first_visible_delta_ms", "final_token_ms", "graph_replays", "host_readback_bytes"] {
            assert!(timing.get(k).is_some(), "missing timing field {k}");
        }
        let fi = timing["first_internal_token_ms"].as_f64().unwrap();
        let ft = timing["final_token_ms"].as_f64().unwrap();
        assert!(fi >= 0.0 && fi <= ft);
        if let Some(fv) = timing["first_visible_delta_ms"].as_f64() { assert!(fv >= fi && fv <= ft); }
        assert!(timing["host_readback_bytes"].as_u64().unwrap() > 0);
        assert!(!deltas.is_empty() && deltas.iter().all(|(f, i, _)| f == "texts" && (*i == 1 || *i == 2)));
        let bad_s = p.prepare("generate", json!({"prompt": "hello", "max_tokens": 2, "schema": {"type": "object", "required": ["k"]}}), &meta("")).unwrap();
        assert!(p.run_prepared(&mut ctx, bad_s).unwrap_err().to_string().contains("schema_validation_failed"));
        drop(ctx);
        assert!(harness.sink.text_deltas.starts_with(&deltas) && harness.sink.text_deltas.len() > deltas.len());
    }

    #[test] fn q2_mtp_init_downgrade_is_explicitly_recorded() {
        let engine = Engine::cpu(SmArch::Sm120);
        let cfg = QwenLmConfig::tiny_for_arch(QwenArch::Qwen4Exp);
        let model = QwenLmModel::load(cfg, &WeightLoader::synthetic_on(engine, strassen::QuantLane::Bf16, 5)).unwrap();
        let (dec_s, r_s) = init_mtp_with_explicit_downgrade(&model, None, 2, MemoryRegime::StreamedExperts);
        assert!(dec_s.is_none() && r_s.as_deref() == Some("disabled_for_streamed_experts"));
        let (dec_err, r_err) = init_mtp_with_explicit_downgrade(&model, None, 99, MemoryRegime::Resident);
        assert!(dec_err.is_none() && r_err.as_deref().is_some_and(|s| s.starts_with("init_error:")));
    }

    #[test] fn a5b_dry_run_honest_planning_short_vs_16k_dense_vs_moe_text_vs_vision() {
        use strassen::plan::{DevicePrepPlan, OfflineUnknownResolver};
        let p = NativeLlmPlugin;
        let tmp = std::env::temp_dir().join(format!("qwen_lm_a5b_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let w = StoreWriter::open_exclusive(&tmp).unwrap();
        let h = w.handle();
        let make_slots = |v: Value| -> WeightSlots {
            let mut cfg = Config::new();
            for (k, val) in v.as_object().unwrap() { cfg.insert(k.clone(), val.clone()); }
            let hdr = Header::new(vec![], None, vec![Component { name: "model".into(), class: ClassRef::new("cozy", "1", "Qwen"), config: cfg, tensors: vec![], assets: BTreeMap::new(), config_file: None }], Metadata::new()).unwrap();
            let ck = Arc::new(ReadOnlyStore::open(&tmp).unwrap().checkpoint(&h.put_bytes(&hdr.to_cbor().unwrap()).unwrap()).unwrap());
            let mut slots = WeightSlots::new(); slots.insert_checkpoint("model", ck, Some("model".into())); slots
        };
        let plan_for = |slots: &WeightSlots, g: DenoiseGeometry| {
            let t = p.build_dry_run_tape(SmArch::Sm120, 1, 0, &g, slots).unwrap();
            assert!(!t.ops.is_empty()); DevicePrepPlan::prepare(&t, &OfflineUnknownResolver, 1)
        };

        // Fail closed on unknown arch & multimodal request against text-only checkpoint.
        assert!(p.build_dry_run_tape(SmArch::Sm120, 1, 0, &DenoiseGeometry::new(0, 0, 0, 1, 256, 0), &make_slots(json!({"model_type": "unknown_arch"}))).is_err());
        let dense = make_slots(json!({"model_type": "qwen3", "vocab_size": 32768, "hidden_size": 512, "num_hidden_layers": 4, "num_attention_heads": 8, "num_key_value_heads": 4, "head_dim": 64, "intermediate_size": 1024, "max_position_embeddings": 32768}));
        let (p_short, p_16k) = (plan_for(&dense, DenoiseGeometry::new(0, 0, 0, 1, 256, 0)), plan_for(&dense, DenoiseGeometry::new(0, 0, 0, 1, 16384, 0)));
        assert!(p_16k.persistent_state_bytes > p_short.persistent_state_bytes && p_16k.activation_peak_bytes > p_short.activation_peak_bytes && p_16k.per_rank_total_bytes[0] > p_short.per_rank_total_bytes[0]);
        assert!(p.build_dry_run_tape(SmArch::Sm120, 1, 0, &DenoiseGeometry::new(1024, 1024, 1, 1, 2048, 512), &dense).is_err());

        // Dense vs Hybrid GDN + MoE (same hidden size & layer count).
        let moe = make_slots(json!({"model_type": "qwen3_5_moe", "vocab_size": 32768, "hidden_size": 512, "num_hidden_layers": 4, "num_attention_heads": 8, "num_key_value_heads": 4, "head_dim": 64, "intermediate_size": 1024, "max_position_embeddings": 32768, "num_experts": 64, "num_experts_per_tok": 8, "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512, "linear_num_key_heads": 4, "linear_num_value_heads": 8, "linear_key_head_dim": 64, "linear_value_head_dim": 64, "linear_conv_kernel_dim": 4}));
        let mid = DenoiseGeometry::new(0, 0, 0, 1, 1024, 0);
        let (p_dm, p_mm) = (plan_for(&dense, mid), plan_for(&moe, mid));
        assert!(p_mm.activation_peak_bytes > p_dm.activation_peak_bytes && p_mm.op_count > p_dm.op_count);

        // Text-only vs Vision-attached on a Qwen3-VL checkpoint via real `prepare()`.
        let vlm = make_slots(json!({"model_type": "qwen3_vl", "vocab_size": 32768, "hidden_size": 512, "num_hidden_layers": 4, "num_attention_heads": 8, "num_key_value_heads": 4, "head_dim": 64, "intermediate_size": 1024, "max_position_embeddings": 32768, "vision_config": {"in_channels": 3, "patch_size": 14, "temporal_patch_size": 2, "spatial_merge_size": 2, "hidden_size": 1024, "out_hidden_size": 512, "depth": 4, "num_heads": 16, "intermediate_size": 4096}}));
        let g_txt = p.prepare("ask", json!({"prompt": "describe", "max_tokens": 256}), &meta("qwen3_5:app")).unwrap().geometry.unwrap();
        let g_vis = p.prepare("ask", json!({"prompt": "describe", "images": ["img0"], "max_tokens": 256}), &meta("qwen3_5:app")).unwrap().geometry.unwrap();
        assert!(g_vis.reference_tokens > 0 && g_vis.text_tokens > g_txt.text_tokens);
        let (p_txt, p_vis) = (plan_for(&vlm, g_txt), plan_for(&vlm, g_vis));
        assert!(p_vis.activation_peak_bytes > p_txt.activation_peak_bytes && p_vis.per_rank_total_bytes[0] > p_txt.per_rank_total_bytes[0]);
        let _ = std::fs::remove_dir_all(&tmp);
    }
}

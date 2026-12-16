//! Project HTTP endpoints backed by the shared fast VLM client (`crate::vlm`):
//! - `GET /v1/projects/{id}/assets/{name}/prompt-context` (saved rewrite inputs, no VLM)
//! - `POST /v1/projects/{id}/rewrite` (SSE streaming Universal Live Prompt Rewriter, `#4406` Phase 1)
//! - `POST /v1/projects/{id}/route` (Qwen4-35B `cozy/auto` Expert Router preview/dry-run, `#4504` PR 3)
//! - `POST /v1/projects/{id}/assets/{name}/caption` (per-asset VLM auto-description, `#4408` Phase 3)
use std::{
    collections::{HashMap, VecDeque},
    convert::Infallible,
    path::{Path as FsPath, PathBuf},
    sync::Arc,
    time::Duration,
};

use ::api::{
    calcifer::tool::Tool,
    error::{Error, Kind},
};
use axum::{
    Json,
    body::Bytes,
    extract::{Path, State, rejection::BytesRejection},
    http::StatusCode,
    response::{
        IntoResponse as _, Response,
        sse::{self, KeepAlive, Sse},
    },
};
use futures_util::{StreamExt as _, stream};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tokio::sync::watch;

use super::{Doc, folder, format, graph, thumbs, vault};
use crate::{
    api::{Api, Refusal, parse},
    rewrite::{self, RewriteMention, RewriteMode, RewriteRequest, SplitStreamParser, StreamChunk},
    vlm::{self, ChatRequest, VlmBackend, VlmImage},
};

/// Maximum number of referenced image assets attached as vision context to a single rewrite call.
const MAX_REWRITE_IMAGES: usize = 4;
/// Maximum raw image file size read into memory for VLM vision input (10 MiB).
const MAX_VLM_IMAGE_BYTES: u64 = 10 << 20;
/// Maximum draft prompt length accepted by `POST /v1/projects/{id}/rewrite` (64 KiB, matching `qwen4.json`).
const MAX_REWRITE_PROMPT_BYTES: usize = 65_536;
/// Maximum tokens requested for a single 1–2 sentence asset caption.
const CAPTION_MAX_TOKENS: u32 = 160;
/// Interval between SSE keepalive comments (`: keepalive\n\n`) emitted by
/// `POST /v1/projects/{id}/rewrite` while waiting for cold weight downloads or model loads.
const REWRITE_SSE_KEEPALIVE_INTERVAL: Duration = Duration::from_secs(10);

/// Returns a cancellation signal that fires on Calcifer shutdown OR when an encrypted project's
/// vault locks while a long-running VLM call is in flight.
pub(super) fn project_cancel_signal(api: &Api, root: &FsPath) -> watch::Receiver<bool> {
    let mut stop = api.stop_signal();
    if !vault::encrypted(root) {
        return stop;
    }
    let already = *stop.borrow() || vault::require_path(root).is_err();
    let (tx, rx) = watch::channel(already);
    if already {
        return rx;
    }
    let root = root.to_owned();
    let mut revoked = vault::subscribe_revoked();
    tokio::spawn(async move {
        loop {
            tokio::select! {
                () = tx.closed() => break,
                res = stop.wait_for(|stopped| *stopped) => {
                    if res.is_ok() {
                        let _ = tx.send(true);
                    }
                    break;
                }
                res = revoked.changed() => {
                    if res.is_err() || vault::require_path(&root).is_err() {
                        let _ = tx.send(true);
                        break;
                    }
                }
            }
        }
    });
    rx
}

fn default_true() -> bool {
    true
}

#[derive(Deserialize)]
struct RewriteHttpRequest {
    /// Tool target (e.g. `"minimax-h3/generate"`, `"qwen-image-2/image"`, `"sdxl/image"`).
    /// Optional when `asset` is supplied (inferred from the asset's configured tool).
    #[serde(default)]
    tool: Option<String>,
    /// Optional asset name in the project used to infer `tool`, `model`, and `aspect_ratio`.
    #[serde(default)]
    asset: Option<String>,
    /// Optional checkpoint/model identifier (e.g. `"pony-diffusion-v6-xl"`).
    #[serde(default, alias = "checkpoint")]
    model: Option<String>,
    /// Optional checkpoint/model discovery tags (e.g. `["dialect-pony"]`).
    #[serde(default)]
    model_tags: Vec<String>,
    /// Target prompt field name (e.g. `"instructions"`, `"summary"`, `"beats.0.description"`).
    #[serde(default)]
    field: String,
    /// Raw draft prompt to rewrite.
    prompt: String,
    /// Desired rewrite intensity (`auto`, `expand`, `polish`, `shorten`).
    #[serde(default)]
    mode: RewriteMode,
    /// Optional aspect ratio framing hint (e.g. `"16:9"`, `"3:4"`).
    #[serde(default)]
    aspect_ratio: Option<String>,
    /// Whether to attach referenced image assets as vision inputs (default: true).
    #[serde(default = "default_true")]
    include_images: bool,
    /// Optional explicit override for whether the target tool supports a separate `negative_prompt`.
    /// When omitted, Calcifer inspects the tool's declared fields authoritatively.
    #[serde(default)]
    supports_negative: Option<bool>,
}

#[derive(Default, Deserialize)]
struct CaptionAssetRequest {
    /// Optional explicit version number to caption; defaults to the asset's standing version.
    #[serde(default)]
    version: Option<u32>,
    /// When true, generates and returns the caption without persisting it to the asset.
    #[serde(default)]
    dry_run: bool,
}

/// Resolves a safe, non-symlink image path on disk for `sha256`, preferring a pre-generated 512 px
/// project thumbnail (for lower latency and VLM token cost) before falling back to `files/`.
fn resolve_image_path(
    folder: &folder::Folder,
    lock: &folder::Lock,
    sha256: &str,
) -> Option<PathBuf> {
    let hex = folder::hex_of(sha256).to_ascii_lowercase();
    let thumb_dir = folder.dir.join(thumbs::STORE);
    for ext in ["jpg", "jpeg", "png", "webp"] {
        let candidate = thumb_dir.join(format!("{hex}-512-0.{ext}"));
        if is_bounded_regular_file(&candidate) {
            return Some(candidate);
        }
    }
    let file = lock.files.get(sha256)?;
    let full = folder.path(&file.path)?;
    is_bounded_regular_file(&full).then_some(full)
}

fn is_bounded_regular_file(path: &FsPath) -> bool {
    std::fs::symlink_metadata(path).is_ok_and(|meta| {
        meta.file_type().is_file() && meta.len() > 0 && meta.len() <= MAX_VLM_IMAGE_BYTES
    })
}

/// Picks the best image file (`(sha256, path)`) for asset index `i`, optionally preferring a
/// `.cleaned` background-removed cutout when `prefer_cleaned` is true.
fn asset_image_file(
    folder: &folder::Folder,
    doc: &Doc,
    lock: &folder::Lock,
    stand: &[format::Standing],
    i: usize,
    version: Option<u32>,
    prefer_cleaned: bool,
) -> Option<(String, PathBuf)> {
    let asset = &doc.assets[i];
    let files = match version {
        Some(number) => doc.version_files(i, number, lock)?,
        None => stand[i]
            .files
            .as_ref()
            .filter(|files| !files.is_empty())
            .cloned()
            .or_else(|| {
                lock.asset(&asset.name)
                    .and_then(|held| held.versions.last())
                    .map(|v| v.files.clone())
            })?,
    };

    if prefer_cleaned
        && let Some(cleaned) = files.get("cleaned")
        && let Some(path) = resolve_image_path(folder, lock, cleaned)
    {
        return Some((cleaned.clone(), path));
    }

    let main = folder::main_of(&files)?;
    let is_image = files
        .iter()
        .find(|(_, sha)| *sha == main)
        .is_some_and(|(role, _)| role == "image")
        || lock.files.get(main).and_then(folder::File::media) == Some("image");
    if !is_image {
        return None;
    }
    let path = resolve_image_path(folder, lock, main)?;
    Some((main.clone(), path))
}

fn infer_asset_model(asset: &format::Asset) -> Option<String> {
    rewrite::primary_model_ref(asset.made.get("models"))
        .or_else(|| rewrite::primary_model_ref(asset.inputs.get("checkpoint")))
        .or_else(|| rewrite::primary_model_ref(asset.inputs.get("model")))
}

/// Resolves checkpoint discovery tags for a rewrite request without any blocking network call:
/// explicit caller-supplied tags take precedence; otherwise reads Calcifer's local Hub model-tag cache.
fn resolve_model_tags_from(
    cache: &crate::hub::ModelTags,
    hub: &str,
    model: Option<&str>,
    asked_tags: Vec<String>,
) -> Vec<String> {
    let explicit: Vec<String> = asked_tags
        .into_iter()
        .map(|t| t.trim().to_owned())
        .filter(|t| !t.is_empty())
        .collect();
    if !explicit.is_empty() {
        return explicit;
    }
    let Some(model) = model else {
        return Vec::new();
    };
    cache.tags_for(hub, model)
}

/// Resolves cached TensorHub `expert` metadata for the active checkpoint without any blocking network call.
fn resolve_model_expert_from(
    cache: &crate::hub::ModelTags,
    hub: &str,
    model: Option<&str>,
) -> Option<::api::hub::ModelExpert> {
    let model = model?;
    cache.expert_for(hub, model)
}

/// Resolves mentions and optional reference image paths for a rewrite or Auto routing request from project state.
pub(super) fn collect_rewrite_context(
    folder: &folder::Folder,
    doc: &Doc,
    lock: &folder::Lock,
    stand: &[format::Standing],
    prompt: &str,
    include_images: bool,
) -> (Vec<RewriteMention>, Vec<(String, PathBuf)>) {
    collect_rewrite_context_from_prompts(folder, doc, lock, stand, &[prompt], include_images)
}

fn collect_rewrite_context_from_prompts(
    folder: &folder::Folder,
    doc: &Doc,
    lock: &folder::Lock,
    stand: &[format::Standing],
    prompts: &[&str],
    include_images: bool,
) -> (Vec<RewriteMention>, Vec<(String, PathBuf)>) {
    let mut mentions: Vec<RewriteMention> = Vec::new();
    let mut image_targets: Vec<(String, PathBuf)> = Vec::new();
    let mut edit_image_pos: Option<usize> = None;
    let mut seen_mentions: HashMap<(String, String), usize> = HashMap::new();
    let mut image_key_to_idx: HashMap<String, usize> = HashMap::new();

    for prompt in prompts {
        for inner in graph::mentions(prompt) {
            let Some(parsed) = graph::mention(inner) else {
                continue;
            };
            let role = if parsed.is_edit() {
                "edit".to_owned()
            } else if let Some(slot) = parsed.slot_key() {
                slot
            } else {
                "reference".to_owned()
            };
            let spelled_key = parsed
                .spelled(&graph::name_key(parsed.name))
                .to_ascii_lowercase();
            // Collapse `"reference"` and `"edit"` for the same underlying asset key into ONE entry
            // (promoting `"edit"` over `"reference"`, matching `binder.rs`), while keeping distinct
            // slot roles (`first_frame`, `last_frame`, ...) and distinct spans (`:0-48` vs `:48-96`)
            // separate.
            let dedup_bucket = if parsed.is_edit() || parsed.role.is_reference() {
                "media".to_owned()
            } else {
                role.clone()
            };
            let dedup_key = (dedup_bucket, spelled_key.clone());
            let found_idx = doc
                .find(parsed.name)
                .or_else(|| doc.dotted_box(parsed.name));

            if let Some(&existing_idx) = seen_mentions.get(&dedup_key) {
                if parsed.is_edit() && !mentions[existing_idx].role.eq_ignore_ascii_case("edit") {
                    mentions[existing_idx].role = "edit".to_owned();
                } else {
                    continue;
                }
            } else {
                let mention_idx = mentions.len();
                seen_mentions.insert(dedup_key, mention_idx);
                match found_idx {
                    Some(j) => {
                        let asset = &doc.assets[j];
                        let description = (!asset.description.trim().is_empty())
                            .then(|| asset.description.clone());
                        mentions.push(RewriteMention {
                            key: parsed.spelled(&asset.name),
                            role: role.clone(),
                            kind: asset.kind.clone(),
                            asset_type: asset.asset_type.clone(),
                            description,
                        });
                    }
                    None => {
                        mentions.push(RewriteMention {
                            key: parsed.spelled(parsed.name),
                            role: role.clone(),
                            kind: "unknown".to_owned(),
                            asset_type: None,
                            description: None,
                        });
                    }
                }
            }

            if include_images
                && let Some(j) = found_idx
                && doc.assets[j].kind == "image"
            {
                let asset = &doc.assets[j];
                let prefer_cleaned = parsed.role.is_reference()
                    && asset.asset_type.as_deref() != Some("environment");
                let needs_edit_slot = parsed.is_edit() && edit_image_pos.is_none();
                if let Some((sha, path)) = asset_image_file(
                    folder,
                    doc,
                    lock,
                    stand,
                    j,
                    parsed.version,
                    prefer_cleaned,
                ) {
                    if let Some(&existing_pos) = image_key_to_idx.get(&spelled_key) {
                        if needs_edit_slot {
                            image_targets[existing_pos] = (sha, path);
                            edit_image_pos = Some(existing_pos);
                        }
                    } else if let Some(existing_pos) = image_targets
                        .iter()
                        .position(|(held_sha, _)| *held_sha == sha)
                    {
                        if needs_edit_slot {
                            edit_image_pos = Some(existing_pos);
                        }
                    } else if image_targets.len() < MAX_REWRITE_IMAGES || needs_edit_slot {
                        if needs_edit_slot && image_targets.len() == MAX_REWRITE_IMAGES {
                            image_targets.pop();
                            image_key_to_idx.retain(|_, idx| *idx < image_targets.len());
                        }
                        let pos = image_targets.len();
                        if needs_edit_slot {
                            edit_image_pos = Some(pos);
                        }
                        image_targets.push((sha, path));
                        if parsed.is_edit() || parsed.role.is_reference() {
                            image_key_to_idx.insert(spelled_key, pos);
                        }
                    }
                }
            }
        }
    }

    // Match `cozy-runtime`'s `promote_edit_to_front()` so Image 1 / Picture 1 seen by the VLM
    // aligns 1-to-1 with the edit target image received by the diffusion model.
    if let Some(pos) = edit_image_pos
        && pos > 0
    {
        let edit_img = image_targets.remove(pos);
        image_targets.insert(0, edit_img);
    }

    (mentions, image_targets)
}

/// One project's inputs to the enhancer, without a backend, account or network client.
struct RewriteProject<'a> {
    folder: &'a folder::Folder,
    doc: &'a Doc,
    lock: &'a folder::Lock,
    cache: &'a crate::hub::ModelTags,
    hub: String,
}

struct PreparedRewrite {
    request: RewriteRequest,
    preserve_prompt: String,
    model_key: String,
    profile: &'static rewrite::PromptProfile,
    system: String,
    user: String,
    max_tokens: u32,
    image_targets: Vec<(String, PathBuf)>,
}

impl<'a> RewriteProject<'a> {
    fn new(api: &'a Api, folder: &'a folder::Folder, doc: &'a Doc, lock: &'a folder::Lock) -> Self {
        Self {
            folder,
            doc,
            lock,
            cache: &api.model_tags,
            hub: api.machines.hubs.default_origin(),
        }
    }

    fn tool(&self, asked: &RewriteHttpRequest) -> String {
        asked
            .tool
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or_else(|| {
                asked
                    .asset
                    .as_deref()
                    .and_then(|name| self.doc.find(name))
                    .and_then(|i| self.doc.assets[i].tool.clone())
            })
            .unwrap_or_default()
    }

    // Only the live route may fetch missing tool metadata. Both consumers use the
    // same fallback when no schema is available, the same cached TensorHub expert/tag
    // lookup, and the same ordered image selection.
    fn prepare(
        &self,
        asked: RewriteHttpRequest,
        tool: String,
        resolved_tool: Option<&Tool>,
    ) -> PreparedRewrite {
        let doc = self.doc;
        let asset_idx = asked.asset.as_deref().and_then(|name| doc.find(name));
        let model = asked
            .model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or_else(|| asset_idx.and_then(|i| infer_asset_model(&doc.assets[i])));
        let aspect_ratio = asked
            .aspect_ratio
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or_else(|| {
                asset_idx.and_then(|i| {
                    doc.assets[i]
                        .inputs
                        .get("aspect_ratio")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned)
                })
            });

        let is_primary_field = asked.field.trim().is_empty()
            || matches!(
                asked.field.trim(),
                format::INSTRUCTIONS | "prompt" | "summary"
            );
        let original_for_refs = is_primary_field
            .then_some(asset_idx)
            .flatten()
            .and_then(|i| {
                let raw = original_prompt_of(&doc.inputs_of(i))?;
                let tags = doc.tags(i).map_or(&[][..], Vec::as_slice);
                Some(doc.expand_text_mentions(&raw, tags))
            })
            .filter(|orig| orig != asked.prompt.trim());
        let mut prompt_sources: Vec<&str> = Vec::with_capacity(2);
        if let Some(orig) = original_for_refs.as_deref() {
            prompt_sources.push(orig);
        }
        prompt_sources.push(&asked.prompt);
        let preserve_prompt = prompt_sources.join("\n");
        let (mentions, image_targets) = collect_rewrite_context_from_prompts(
            self.folder,
            doc,
            self.lock,
            &doc.stand(self.lock),
            &prompt_sources,
            asked.include_images,
        );

        let supports_negative = asked.supports_negative.unwrap_or_else(|| match resolved_tool {
            Some(held) => held.fields.iter().any(|f| f.field == "negative_prompt"),
            None => rewrite::supports_negative_fallback(&tool),
        });
        let model_key = rewrite::model_key(&tool, model.as_deref().map(|m| json!(m)).as_ref());
        let effective_model = model.as_deref().or_else(|| {
            resolved_tool
                .and_then(|t| t.model.as_ref())
                .and_then(|m| m.default.as_deref())
        });
        let model_tags =
            resolve_model_tags_from(self.cache, &self.hub, effective_model, asked.model_tags);
        let expert = resolve_model_expert_from(self.cache, &self.hub, effective_model);
        let rewrite_req = RewriteRequest {
            tool,
            model,
            model_tags,
            expert,
            field: asked.field,
            prompt: asked.prompt,
            mentions,
            mode: asked.mode,
            aspect_ratio,
            supports_negative,
        };
        let (system, user, profile) = rewrite::build_messages(&rewrite_req);

        PreparedRewrite {
            request: rewrite_req,
            preserve_prompt,
            model_key,
            profile,
            system,
            user,
            image_targets,
            max_tokens: rewrite::max_tokens_for(profile, supports_negative),
        }
    }
}

pub(super) mod context;

/// `POST /v1/projects/{id}/rewrite`: streams SSE events (`event: delta`, `event: done`, `event: error`)
/// rewriting a draft prompt using the declarative per-tool/per-checkpoint Prompt Profile.
pub(super) async fn rewrite_prompt(
    State(api): State<Arc<Api>>,
    Path(id): Path<String>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Response, Refusal> {
    let asked: RewriteHttpRequest = parse(&body?)?;
    if asked.prompt.trim().is_empty() {
        return Err(Refusal(Error::new(
            Kind::Validation,
            "rewrite_prompt_empty",
            "Write a draft prompt before asking Cozy to rewrite it.",
        )));
    }
    if asked.prompt.len() > MAX_REWRITE_PROMPT_BYTES {
        return Err(Refusal(Error::new(
            Kind::Validation,
            "rewrite_prompt_too_long",
            format!(
                "Draft prompt exceeds the {MAX_REWRITE_PROMPT_BYTES}-byte limit for live rewriting."
            ),
        )));
    }

    let project = api.projects.get(&api, &id)?;
    let backend = VlmBackend::resolve(Some((&api, &project.id))).map_err(Refusal)?;
    let doc = Doc::load(&project.folder).map_err(Refusal)?;
    let lock = project.folder.lock().map_err(Refusal)?;
    let tool = RewriteProject::new(&api, &project.folder, &doc, &lock).tool(&asked);
    let resolved_tool = crate::toolbox::tool_of(&api, &tool, &project.folder.dir)
        .await
        .ok();
    let PreparedRewrite {
        request,
        preserve_prompt,
        model_key,
        profile,
        system,
        user,
        max_tokens,
        image_targets,
    } = RewriteProject::new(&api, &project.folder, &doc, &lock).prepare(
        asked,
        tool,
        resolved_tool.as_ref(),
    );
    let supports_negative = request.supports_negative;

    let images = load_vlm_images(&backend, image_targets).await.map_err(Refusal)?;

    let chat_req = ChatRequest {
        system,
        user,
        images,
        max_tokens,
        temperature: profile.temperature,
        timeout: vlm::DEFAULT_TIMEOUT,
        cancel: Some(project_cancel_signal(&api, &project.root)),
    };
    let vlm_stream = vlm::stream_chat(&backend, chat_req)
        .await
        .map_err(Refusal)?;

    Ok(rewrite_sse_response(
        vlm_stream,
        preserve_prompt,
        profile,
        model_key,
        supports_negative,
        REWRITE_SSE_KEEPALIVE_INTERVAL,
    ))
}

fn rewrite_sse_response(
    vlm_stream: futures_util::stream::BoxStream<'static, Result<String, Error>>,
    original_prompt: String,
    profile: &'static rewrite::PromptProfile,
    model_key: String,
    supports_negative: bool,
    keep_alive_interval: Duration,
) -> Response {
    struct SseState {
        inner: futures_util::stream::BoxStream<'static, Result<String, Error>>,
        original_prompt: String,
        profile_id: &'static str,
        profile_label: &'static str,
        model_key: String,
        supports_negative: bool,
        parser: SplitStreamParser,
        pending_events: VecDeque<sse::Event>,
        accumulated: String,
        finished: bool,
    }

    let state = SseState {
        inner: vlm_stream,
        original_prompt,
        profile_id: profile.id,
        profile_label: profile.label,
        model_key,
        supports_negative,
        parser: SplitStreamParser::new(supports_negative),
        pending_events: VecDeque::new(),
        accumulated: String::new(),
        finished: false,
    };

    let sse_stream = stream::unfold(state, |mut st| async move {
        loop {
            if let Some(ev) = st.pending_events.pop_front() {
                return Some((Ok::<_, Infallible>(ev), st));
            }
            if st.finished {
                return None;
            }
            match st.inner.next().await {
                Some(Ok(delta)) => {
                    st.accumulated.push_str(&delta);
                    for chunk in st.parser.push(&delta) {
                        st.pending_events.push_back(sse_delta_event(chunk));
                    }
                }
                Some(Err(err)) => {
                    st.finished = true;
                    let data = json!({
                        "code": err.code,
                        "message": err.message,
                    })
                    .to_string();
                    st.pending_events
                        .push_back(sse::Event::default().event("error").data(data));
                }
                None => {
                    st.finished = true;
                    for chunk in st.parser.finish() {
                        st.pending_events.push_back(sse_delta_event(chunk));
                    }
                    let done = rewrite_done_payload(
                        &st.original_prompt,
                        &st.accumulated,
                        st.profile_id,
                        st.profile_label,
                        &st.model_key,
                        st.supports_negative,
                    );
                    st.pending_events
                        .push_back(sse::Event::default().event("done").data(done.to_string()));
                }
            }
        }
    });

    Sse::new(sse_stream)
        .keep_alive(
            KeepAlive::new()
                .interval(keep_alive_interval)
                .text("keepalive"),
        )
        .into_response()
}

fn sse_delta_payload(chunk: StreamChunk) -> Value {
    match chunk {
        StreamChunk::Positive(delta) => json!({ "delta": delta }),
        StreamChunk::Negative(negative_delta) => json!({ "negative_delta": negative_delta }),
    }
}

fn sse_delta_event(chunk: StreamChunk) -> sse::Event {
    sse::Event::default()
        .event("delta")
        .data(sse_delta_payload(chunk).to_string())
}

fn rewrite_done_payload(
    original_prompt: &str,
    accumulated: &str,
    profile_id: &str,
    profile_label: &str,
    model_key: &str,
    supports_negative: bool,
) -> Value {
    let (pos, neg) =
        rewrite::parse_split_output_for_profile(accumulated, supports_negative, Some(profile_id));
    let (pos, warnings) = if rewrite::profile_preserves_angle_mentions(profile_id) {
        let (restored, missing) = rewrite::restore_missing_mentions(original_prompt, &pos);
        let warnings = if missing.is_empty() {
            Vec::new()
        } else {
            vec![format!(
                "Restored omitted mention(s): {}",
                missing.join(", ")
            )]
        };
        (restored, warnings)
    } else {
        (pos, Vec::new())
    };
    json!({
        "text": pos,
        "prompt": pos,
        "negative_prompt": neg,
        "profile": profile_id,
        "profile_label": profile_label,
        "model_key": model_key,
        "supports_negative": supports_negative,
        "warnings": warnings,
    })
}

/// `POST /v1/projects/{id}/assets/{name}/caption`: auto-describes an image asset via VLM,
/// persists the concise description into the asset's `description` field (emitting `ProjectChanged`),
/// and returns `{ "description": "..." }`.
pub(super) async fn caption_asset(
    State(api): State<Arc<Api>>,
    Path((id, name)): Path<(String, String)>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Json<Value>, Refusal> {
    let raw_body = body?;
    let asked: CaptionAssetRequest = if raw_body.iter().all(u8::is_ascii_whitespace) {
        CaptionAssetRequest::default()
    } else {
        parse(&raw_body)?
    };

    let project = api.projects.get(&api, &id)?;
    let backend = VlmBackend::resolve(Some((&api, &project.id))).map_err(Refusal)?;
    let doc = Doc::load(&project.folder).map_err(Refusal)?;
    let lock = project.folder.lock().map_err(Refusal)?;
    let stand = doc.stand(&lock);

    let i = doc.find(&name).ok_or_else(|| {
        Refusal(Error::new(
            Kind::NotFound,
            "asset_unknown",
            format!("There's no box called {name} in this project."),
        ))
    })?;
    let canonical_name = doc.assets[i].name.clone();
    let asset_type = doc.assets[i].asset_type.clone();
    let prefer_cleaned = asset_type.as_deref() != Some("environment");

    let (sha, image_path) = asset_image_file(
        &project.folder,
        &doc,
        &lock,
        &stand,
        i,
        asked.version,
        prefer_cleaned,
    )
    .ok_or_else(|| {
        Refusal(Error::new(
            Kind::Validation,
            "caption_no_image",
            format!("{canonical_name} has no image version on this computer to caption."),
        ))
    })?;

    let image = if matches!(backend, VlmBackend::CalciferRun { .. }) {
        VlmImage::from_sha256(sha)
    } else {
        let bytes = tokio::task::spawn_blocking(move || std::fs::read(&image_path))
            .await
            .map_err(|e| {
                Refusal(Error::new(
                    Kind::Internal,
                    "caption_read_task",
                    e.to_string(),
                ))
            })?
            .map_err(|e| {
                Refusal(Error::new(
                    Kind::Unavailable,
                    "caption_image_unreadable",
                    format!("Cozy couldn't read {canonical_name}'s image file: {e}"),
                ))
            })?;
        if bytes.is_empty() || (bytes.len() as u64) > MAX_VLM_IMAGE_BYTES {
            return Err(Refusal(Error::new(
                Kind::Validation,
                "caption_image_invalid",
                format!(
                    "{canonical_name}'s image file is empty or exceeds the {MAX_VLM_IMAGE_BYTES}-byte VLM limit."
                ),
            )));
        }
        VlmImage::from_bytes(&bytes, Some(sha))
    };

    let (system, user) = rewrite::caption_prompts(&canonical_name, asset_type.as_deref());
    let chat_req = ChatRequest {
        system,
        user,
        images: vec![image],
        max_tokens: CAPTION_MAX_TOKENS,
        temperature: 0.25,
        timeout: vlm::DEFAULT_TIMEOUT,
        cancel: Some(project_cancel_signal(&api, &project.root)),
    };

    let raw_caption = vlm::complete_chat(&backend, chat_req)
        .await
        .map_err(Refusal)?;
    let description = rewrite::clean_caption(&raw_caption);
    if description.is_empty() {
        return Err(Refusal(Error::new(
            Kind::Unavailable,
            "caption_empty",
            format!("VLM backend returned an empty description for {canonical_name}."),
        )));
    }

    let payload = json!({ "description": description });
    if !asked.dry_run {
        let desc_for_write = description;
        let name_for_write = canonical_name;
        let answered = payload.clone();
        project
            .folder
            .act(|| {
                project.folder.edit(|written| {
                    written
                        .set(
                            &name_for_write,
                            &Map::from_iter([("description".to_owned(), json!(desc_for_write))]),
                        )
                        .map(drop)
                })?;
                super::keyed::answering(StatusCode::OK, &answered);
                Ok(())
            })
            .map_err(Refusal)?;
    }

    Ok(Json(payload))
}

/// Loads bounded multimodal [`VlmImage`] thumbnails for `image_targets` (using digest-only
/// references for `VlmBackend::CalciferRun` and bounded disk reads for `VlmBackend::OpenAi`).
pub(super) async fn load_vlm_images(
    backend: &VlmBackend,
    image_targets: Vec<(String, PathBuf)>,
) -> Result<Vec<VlmImage>, Error> {
    if image_targets.is_empty() {
        return Ok(Vec::new());
    }
    if matches!(backend, VlmBackend::CalciferRun { .. }) {
        return Ok(image_targets
            .into_iter()
            .map(|(sha, _)| VlmImage::from_sha256(sha))
            .collect());
    }
    tokio::task::spawn_blocking(move || {
        let mut loaded = Vec::with_capacity(image_targets.len());
        for (sha, path) in image_targets {
            if let Ok(bytes) = std::fs::read(&path)
                && !bytes.is_empty()
                && (bytes.len() as u64) <= MAX_VLM_IMAGE_BYTES
            {
                loaded.push(VlmImage::from_bytes(&bytes, Some(sha)));
            }
        }
        loaded
    })
    .await
    .map_err(|e| Error::new(Kind::Internal, "vlm_image_read", e.to_string()))
}

/// Persists a compiled `{ prompt, negative_prompt }` into the node's per-model Automerge CRDT
/// `enhanced[model_key]` slot without ever overwriting the user's Original prompt.
pub(super) fn persist_enhanced_prompt(
    folder: &folder::Folder,
    name: &str,
    model_key: &str,
    prompt: &str,
    negative_prompt: Option<&str>,
) -> Result<(), Error> {
    let key = model_key.trim();
    if key.is_empty() || prompt.trim().is_empty() {
        return Ok(());
    }
    let next_entry = format::EnhancedPrompt {
        prompt: Some(prompt.trim_end().to_owned()),
        negative_prompt: negative_prompt
            .map(str::trim_end)
            .filter(|s| !s.is_empty())
            .map(str::to_owned),
    };
    folder.act(|| {
        folder.edit(|written| {
            let Some(boxed) = written.get(name) else {
                return Ok(());
            };
            let mut map = format::enhanced_map(boxed.get(format::ENHANCED))?;
            map.insert(key.to_owned(), next_entry.clone());
            let val = format::enhanced_to_value(&map);
            written
                .set(name, &Map::from_iter([(format::ENHANCED.to_owned(), val)]))
                .map(drop)
        })
    })
}

/// Extracts a box's Original prompt text from its inputs (`instructions`, `prompt`, or `summary`).
pub(super) fn original_prompt_of(inputs: &Map<String, Value>) -> Option<String> {
    for field in [format::INSTRUCTIONS, "prompt", "summary"] {
        if let Some(text) = inputs
            .get(field)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return Some(text.to_owned());
        }
    }
    None
}

/// Extracts non-prompt user-set node parameters (`aspect_ratio`, `megapixels`, `duration`,
/// `face_identity`, `seed`, etc.) so the Auto router preserves user intent.
pub(super) fn user_params_of(inputs: &Map<String, Value>) -> Map<String, Value> {
    inputs
        .iter()
        .filter(|(k, v)| {
            !v.is_null()
                && !matches!(
                    k.as_str(),
                    "instructions" | "prompt" | "summary" | "negative_prompt"
                )
        })
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

#[derive(Default, Deserialize)]
struct RouteHttpRequest {
    /// Optional asset name in the project to infer `kind`, `prompt`, and user-set `params`.
    #[serde(default)]
    asset: Option<String>,
    /// Target media kind (`"image"`, `"video"`, or `"audio"`). Optional when `asset` is supplied.
    #[serde(default)]
    kind: Option<String>,
    /// Raw Original prompt intent. Optional when `asset` is supplied.
    #[serde(default)]
    prompt: Option<String>,
    /// Optional explicit user-set parameters (`aspect_ratio`, `megapixels`, `duration`, `face_identity`).
    #[serde(default)]
    params: Map<String, Value>,
    /// Whether to attach referenced image assets as VLM vision context (default: true).
    #[serde(default = "default_true")]
    include_images: bool,
    /// Force a fresh TensorHub expert catalog sync before routing (default: false; uses short TTL cache).
    #[serde(default)]
    refresh_catalog: bool,
    /// When true (default), dry-runs without persisting `enhanced[model_key]` onto the asset.
    #[serde(default = "default_true")]
    dry_run: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub(super) struct RouteHttpResponse {
    model_key: String,
    #[serde(flatten)]
    provenance: ::api::calcifer::project::AutoRouteProvenance,
}

/// `POST /v1/projects/{id}/route`: runs the Qwen4-35B `cozy/auto` expert router against a project
/// node or draft prompt and returns the validated `AutoRouteProvenance` + `model_key`.
pub(super) async fn route_prompt(
    State(api): State<Arc<Api>>,
    Path(id): Path<String>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Json<RouteHttpResponse>, Refusal> {
    let asked: RouteHttpRequest = parse(&body?)?;
    let project = api.projects.get(&api, &id)?;
    let backend = VlmBackend::resolve(Some((&api, &project.id))).map_err(Refusal)?;
    let doc = Doc::load(&project.folder).map_err(Refusal)?;
    let lock = project.folder.lock().map_err(Refusal)?;
    let stand = doc.stand(&lock);

    let asset_idx = match asked.asset.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(name) => Some(doc.find(name).ok_or_else(|| {
            Refusal(Error::new(
                Kind::NotFound,
                "asset_unknown",
                format!("There's no box called {name} in this project."),
            ))
        })?),
        None => None,
    };

    let node_kind = asked
        .kind
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase)
        .or_else(|| asset_idx.map(|i| doc.assets[i].kind.clone()))
        .unwrap_or_else(|| "image".to_owned());
    if !format::KINDS.contains(&node_kind.as_str()) {
        return Err(Refusal(Error::new(
            Kind::Validation,
            "auto_kind_invalid",
            "Auto routing supports image, video, or audio boxes.",
        )));
    }

    let prompt = asked
        .prompt
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| asset_idx.and_then(|i| original_prompt_of(&doc.inputs_of(i))))
        .ok_or_else(|| {
            Refusal(Error::new(
                Kind::Validation,
                "auto_prompt_empty",
                "Write a prompt before routing with cozy/auto.",
            ))
        })?;
    if prompt.len() > MAX_REWRITE_PROMPT_BYTES {
        return Err(Refusal(Error::new(
            Kind::Validation,
            "auto_prompt_too_long",
            format!("Prompt exceeds the {MAX_REWRITE_PROMPT_BYTES}-byte limit for Auto routing."),
        )));
    }

    let mut user_params = asset_idx
        .map(|i| user_params_of(&doc.inputs_of(i)))
        .unwrap_or_default();
    for (k, v) in asked.params {
        if v.is_null() {
            user_params.remove(&k);
        } else {
            user_params.insert(k, v);
        }
    }

    let (mentions, image_targets) = collect_rewrite_context(
        &project.folder,
        &doc,
        &lock,
        &stand,
        &prompt,
        asked.include_images,
    );
    let images = load_vlm_images(&backend, image_targets)
        .await
        .map_err(Refusal)?;

    let route_input = crate::router::RouteInput {
        node_kind,
        original_prompt: prompt,
        mentions,
        user_params,
        images,
    };
    let cancel = Some(project_cancel_signal(&api, &project.root));
    let plan = crate::router::route_with_api(
        &api,
        &backend,
        &project.id,
        "",
        route_input,
        asked.refresh_catalog,
        cancel,
    )
    .await
    .map_err(Refusal)?;

    if !asked.dry_run
        && let Some(i) = asset_idx
    {
        let canonical_name = doc.assets[i].name.clone();
        persist_enhanced_prompt(
            &project.folder,
            &canonical_name,
            &plan.model_key,
            &plan.prompt,
            plan.negative_prompt.as_deref(),
        )
        .map_err(Refusal)?;
    }

    Ok(Json(RouteHttpResponse {
        model_key: plan.model_key,
        provenance: plan.provenance,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::project::{
        folder::{File, Files, Folder, Lock, Version},
        written::{Boxed, Written},
    };

    #[test]
    fn collect_rewrite_context_resolves_descriptions_roles_and_images() {
        let dir = tempfile::tempdir().unwrap();
        let files_dir = dir.path().join(folder::FILES);
        std::fs::create_dir_all(&files_dir).unwrap();

        let hero_hex = "a".repeat(64);
        let hero_clean_hex = "b".repeat(64);
        let coast_hex = "c".repeat(64);
        let hero_sha = format!("sha256:{hero_hex}");
        let hero_clean_sha = format!("sha256:{hero_clean_hex}");
        let coast_sha = format!("sha256:{coast_hex}");

        let png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR";
        std::fs::write(files_dir.join(format!("{hero_hex}.png")), png).unwrap();
        std::fs::write(files_dir.join(format!("{hero_clean_hex}.png")), png).unwrap();
        std::fs::write(files_dir.join(format!("{coast_hex}.png")), png).unwrap();

        let mut lock = Lock::default();
        for (sha, hex) in [
            (&hero_sha, &hero_hex),
            (&hero_clean_sha, &hero_clean_hex),
            (&coast_sha, &coast_hex),
        ] {
            lock.files.insert(
                sha.clone(),
                File {
                    sha256: sha.clone(),
                    path: format!("files/{hex}.png"),
                    here: true,
                    ..Default::default()
                },
            );
        }
        lock.asset_mut("hero", "image").versions.push(Version {
            number: 1,
            files: Files::from([
                ("image".to_owned(), hero_sha.clone()),
                ("cleaned".to_owned(), hero_clean_sha.clone()),
            ]),
            ..Default::default()
        });
        lock.asset_mut("coast", "image").versions.push(Version {
            number: 1,
            files: Files::from([("image".to_owned(), coast_sha.clone())]),
            ..Default::default()
        });

        let written = Written {
            head: vec![],
            boxes: vec![
                Boxed {
                    id: "hero-id".into(),
                    name: "hero".into(),
                    fields: vec![
                        ("node_kind".into(), json!("image")),
                        ("asset_type".into(), json!("character")),
                        (
                            "description".into(),
                            json!("Tall ranger in a waxed canvas coat."),
                        ),
                    ],
                    at: None,
                },
                Boxed {
                    id: "coast-id".into(),
                    name: "coast".into(),
                    fields: vec![
                        ("node_kind".into(), json!("image")),
                        ("asset_type".into(), json!("environment")),
                        (
                            "description".into(),
                            json!("Stormy basalt cliffs overlooking the sea."),
                        ),
                    ],
                    at: None,
                },
            ],
        };
        let folder = Folder::at(dir.path());
        let doc = Doc::of(&folder, &written, &lock).unwrap();
        let stand = doc.stand(&lock);

        // Edit mention keeps original hero image (not `.cleaned`), while reference coast keeps its image.
        let (mentions, images) = collect_rewrite_context(
            &folder,
            &doc,
            &lock,
            &stand,
            "Change <edit:hero>'s cloak beside <coast> and <uncreated>",
            true,
        );
        assert_eq!(mentions.len(), 3);
        assert_eq!(mentions[0].key, "hero");
        assert_eq!(mentions[0].role, "edit");
        assert_eq!(mentions[0].asset_type.as_deref(), Some("character"));
        assert_eq!(
            mentions[0].description.as_deref(),
            Some("Tall ranger in a waxed canvas coat.")
        );
        assert_eq!(mentions[1].key, "coast");
        assert_eq!(mentions[1].role, "reference");
        assert_eq!(mentions[1].asset_type.as_deref(), Some("environment"));
        assert_eq!(mentions[2].key, "uncreated");
        assert_eq!(mentions[2].kind, "unknown");

        assert_eq!(images.len(), 2);
        assert_eq!(images[0].0, hero_sha);
        assert_eq!(images[1].0, coast_sha);

        // Plain reference to character prefers `.cleaned` cutout when available.
        let (_mentions_ref, images_ref) = collect_rewrite_context(
            &folder,
            &doc,
            &lock,
            &stand,
            "<hero> runs along <coast>",
            true,
        );
        assert_eq!(images_ref[0].0, hero_clean_sha);
        assert_eq!(images_ref[1].0, coast_sha);

        // Distinct spans on the same asset are kept as separate entries in referenced project assets.
        let (span_mentions, _) = collect_rewrite_context(
            &folder,
            &doc,
            &lock,
            &stand,
            "Cut from <clip:0-48> into <clip:48-96> and repeat <clip:0-48>",
            false,
        );
        assert_eq!(span_mentions.len(), 2);
        assert_eq!(span_mentions[0].key, "clip:0-48");
        assert_eq!(span_mentions[1].key, "clip:48-96");

        // When `<edit:...>` appears AFTER a plain `<ref>`, the edit image is promoted to index 0
        // (matching `cozy-runtime`'s `promote_edit_to_front()` and Image 1 / Picture 1 numbering).
        let (_mentions_promoted, images_promoted) = collect_rewrite_context(
            &folder,
            &doc,
            &lock,
            &stand,
            "Place <hero> on <edit:coast>",
            true,
        );
        assert_eq!(images_promoted.len(), 2);
        assert_eq!(images_promoted[0].0, coast_sha);
        assert_eq!(images_promoted[1].0, hero_clean_sha);

        // Same asset mentioned as BOTH `<hero>` (reference) and `<edit:hero>` (edit) collapses into
        // ONE `edit` mention AND replaces the earlier `.cleaned` cutout with the un-cleaned original
        // image promoted to index 0 (matching `binder.rs` and `cozy-runtime`).
        let (same_asset_mentions, same_asset_images) = collect_rewrite_context(
            &folder,
            &doc,
            &lock,
            &stand,
            "Beside <coast>, use <hero> and repaint <edit:hero>'s cloak",
            true,
        );
        assert_eq!(same_asset_mentions.len(), 2);
        assert_eq!(same_asset_mentions[0].key, "coast");
        assert_eq!(same_asset_mentions[0].role, "reference");
        assert_eq!(same_asset_mentions[1].key, "hero");
        assert_eq!(same_asset_mentions[1].role, "edit");
        assert_eq!(same_asset_images.len(), 2);
        assert_eq!(same_asset_images[0].0, hero_sha);
        assert_eq!(same_asset_images[1].0, coast_sha);

        // Same asset without a `.cleaned` file (`<coast>` then `<edit:coast>`) also deduplicates
        // and promotes `<edit:coast>` to index 0 instead of leaving it behind `<hero>`.
        let (same_uncleaned_mentions, same_uncleaned_images) = collect_rewrite_context(
            &folder,
            &doc,
            &lock,
            &stand,
            "<hero> stands on <coast>; darken the sky in <edit:coast>",
            true,
        );
        assert_eq!(same_uncleaned_mentions.len(), 2);
        assert_eq!(same_uncleaned_mentions[1].key, "coast");
        assert_eq!(same_uncleaned_mentions[1].role, "edit");
        assert_eq!(same_uncleaned_images.len(), 2);
        assert_eq!(same_uncleaned_images[0].0, coast_sha);
        assert_eq!(same_uncleaned_images[1].0, hero_clean_sha);
    }

    #[test]
    fn infer_asset_model_reads_slot_refs_and_skips_lora_slots() {
        let dir = tempfile::tempdir().unwrap();
        let folder = Folder::at(dir.path());
        let lock = Lock::default();
        let written = Written {
            head: vec![],
            boxes: vec![
                Boxed {
                    id: "nova-id".into(),
                    name: "nova".into(),
                    fields: vec![
                        ("node_kind".into(), json!("image")),
                        (
                            "models".into(),
                            json!({
                                "lora": { "ref": "author/style-lora@0.1.0" },
                                "model": { "ref": "crody/nova-anime-xl@0.1.0" }
                            }),
                        ),
                    ],
                    at: None,
                },
                Boxed {
                    id: "lora-only-id".into(),
                    name: "lora_only".into(),
                    fields: vec![
                        ("node_kind".into(), json!("image")),
                        (
                            "models".into(),
                            json!({
                                "lora": { "ref": "author/style-lora@0.1.0" }
                            }),
                        ),
                    ],
                    at: None,
                },
                Boxed {
                    id: "string-id".into(),
                    name: "plain".into(),
                    fields: vec![
                        ("node_kind".into(), json!("image")),
                        (
                            "models".into(),
                            json!("purplesmartai/pony-diffusion-v6-xl"),
                        ),
                    ],
                    at: None,
                },
                Boxed {
                    id: "aux-only-id".into(),
                    name: "aux_only".into(),
                    fields: vec![
                        ("node_kind".into(), json!("image")),
                        (
                            "models".into(),
                            json!({
                                "controlnet": { "ref": "author/controlnet-depth@0.1.0" },
                                "vae": { "ref": "author/sdxl-vae@0.1.0" },
                                "text-encoder": { "ref": "author/clip-l@0.1.0" },
                                "upscaler": { "ref": "author/dat2@0.1.0" },
                                "refiner": { "ref": "author/sdxl-refiner@0.1.0" }
                            }),
                        ),
                    ],
                    at: None,
                },
                Boxed {
                    id: "string-slot-id".into(),
                    name: "string_slot".into(),
                    fields: vec![
                        ("node_kind".into(), json!("image")),
                        (
                            "models".into(),
                            json!({
                                "controlnet": { "ref": "author/controlnet-canny@0.1.0" },
                                "model": "cyberdelia/cyberrealistic-pony"
                            }),
                        ),
                    ],
                    at: None,
                },
            ],
        };
        let doc = Doc::of(&folder, &written, &lock).unwrap();
        assert_eq!(
            infer_asset_model(&doc.assets[0]).as_deref(),
            Some("crody/nova-anime-xl@0.1.0")
        );
        assert_eq!(infer_asset_model(&doc.assets[1]), None);
        assert_eq!(
            infer_asset_model(&doc.assets[2]).as_deref(),
            Some("purplesmartai/pony-diffusion-v6-xl")
        );
        assert_eq!(infer_asset_model(&doc.assets[3]), None);
        assert_eq!(
            infer_asset_model(&doc.assets[4]).as_deref(),
            Some("cyberdelia/cyberrealistic-pony")
        );
    }

    #[test]
    fn resolve_model_tags_reads_local_cache_and_honors_explicit_tags() {
        let dir = tempfile::tempdir().unwrap();
        let hub = "https://tensorhub.com";
        let cache = crate::hub::ModelTags::load(dir.path());
        let opaque_card: ::api::hub::types::ModelCard = serde_json::from_value(json!({
            "model": {
                "org": "studio",
                "name": "cel-shade-xl",
                "tags": ["anime", "dialect-illustrious", "sdxl"]
            }
        }))
        .unwrap();
        cache.record_card(hub, &opaque_card);

        // When Web UI omits model_tags, cached Hub metadata supplies them without network I/O.
        let cached = resolve_model_tags_from(
            &cache,
            hub,
            Some("studio/cel-shade-xl@0.1.0"),
            Vec::new(),
        );
        assert_eq!(
            rewrite::profile_for("sdxl/image", Some("studio/cel-shade-xl@0.1.0"), &cached, false)
                .id,
            "dialect-illustrious"
        );

        // Whitespace-only caller tags still fall back to the local cache.
        let from_blank = resolve_model_tags_from(
            &cache,
            hub,
            Some("studio/cel-shade-xl"),
            vec!["   ".to_owned()],
        );
        assert_eq!(from_blank, cached);

        // Non-empty explicit tags override the cache.
        let explicit = resolve_model_tags_from(
            &cache,
            hub,
            Some("studio/cel-shade-xl"),
            vec!["dialect-pony".to_owned()],
        );
        assert_eq!(
            rewrite::profile_for("sdxl/image", Some("studio/cel-shade-xl"), &explicit, false).id,
            "dialect-pony"
        );

        // Cold cache falls back gracefully to slug heuristics in `rewrite.rs`.
        let cold = resolve_model_tags_from(
            &cache,
            hub,
            Some("crody/nova-anime-xl@0.1.0"),
            Vec::new(),
        );
        assert!(cold.is_empty());
        assert_eq!(
            rewrite::profile_for("sdxl/image", Some("crody/nova-anime-xl@0.1.0"), &cold, false).id,
            "dialect-illustrious"
        );
    }

    #[test]
    fn rewrite_sse_delta_and_done_payloads_emit_positive_and_negative_cleanly() {
        let mut parser = SplitStreamParser::new(true);
        let mut events = Vec::new();
        for piece in ["POS", "ITIVE:\n", "score_9, <hero>, ", "moonlight\n", "NEG", "ATIVE:\n", "score_4, ", "blurry"] {
            for chunk in parser.push(piece) {
                events.push(sse_delta_payload(chunk));
            }
        }
        for chunk in parser.finish() {
            events.push(sse_delta_payload(chunk));
        }
        let pos_stream: String = events
            .iter()
            .filter_map(|v| v.get("delta").and_then(Value::as_str))
            .collect();
        let neg_stream: String = events
            .iter()
            .filter_map(|v| v.get("negative_delta").and_then(Value::as_str))
            .collect();
        assert_eq!(pos_stream, "score_9, <hero>, moonlight");
        assert_eq!(neg_stream, "score_4, blurry");

        let done = rewrite_done_payload(
            "<hero> under moonlight, no blur",
            "POSITIVE:\nscore_9, <hero>, moonlight\nNEGATIVE:\nscore_4, blurry",
            "dialect-pony",
            "SDXL (Pony v6)",
            "sdxl/image@purplesmartai/pony-diffusion-v6-xl",
            true,
        );
        assert_eq!(done["text"], json!("score_9, <hero>, moonlight"));
        assert_eq!(done["prompt"], json!("score_9, <hero>, moonlight"));
        assert_eq!(done["negative_prompt"], json!("score_4, blurry"));
        assert_eq!(done["model_key"], json!("sdxl/image@purplesmartai/pony-diffusion-v6-xl"));
        assert_eq!(done["supports_negative"], json!(true));
        assert_eq!(done["warnings"], json!([]));

        let done_single = rewrite_done_payload(
            "a fox",
            "**Prompt:** A red fox in winter snow",
            "flux-2",
            "Natural Visual",
            "flux.3-klein/image",
            false,
        );
        assert_eq!(done_single["text"], json!("A red fox in winter snow"));
        assert_eq!(done_single["prompt"], json!("A red fox in winter snow"));
        assert!(done_single["negative_prompt"].is_null());
        assert_eq!(done_single["model_key"], json!("flux.3-klein/image"));
        assert_eq!(done_single["supports_negative"], json!(false));

        let done_ideogram = rewrite_done_payload(
            "Poster reading \"ALPINE\"",
            "```json\n{\"compositional_deconstruction\":{\"elements\":[{\"desc\":\"Headline\",\"text\":\"ALPINE\",\"type\":\"text\"}],\"background\":\"Snowy peaks\"},\"high_level_description\":\"Mountain poster\"}\n```",
            "ideogram-4-6",
            "Ideogram 4.6",
            "ideogram-4-6/image",
            false,
        );
        assert_eq!(
            done_ideogram["prompt"],
            json!(
                r#"{"high_level_description":"Mountain poster","compositional_deconstruction":{"background":"Snowy peaks","elements":[{"type":"text","text":"ALPINE","desc":"Headline"}]}}"#
            )
        );
        assert!(done_ideogram["negative_prompt"].is_null());

        let with_checkpoint: RewriteHttpRequest = serde_json::from_value(json!({
            "tool": "sdxl/image",
            "checkpoint": "cyberdelia/cyberrealistic-pony",
            "prompt": "A woman in a neon alley"
        }))
        .unwrap();
        assert_eq!(
            with_checkpoint.model.as_deref(),
            Some("cyberdelia/cyberrealistic-pony")
        );

        // Non-bracket models (Ideogram 4.6, Qwen-Image 2.1, FLUX.2, SDXL) never inject `<...>`
        // brackets or emit false "omitted mention" warnings when the rewritten prompt uses native
        // positional/natural references instead of Cozy angle-bracket tokens.
        let done_ideogram_ref = rewrite_done_payload(
            "Portrait of <alice> drinking espresso at a cafe",
            "Warm natural-light portrait of the woman from the first image sipping espresso at a Parisian cafe.",
            "ideogram-4-6-edit",
            "Ideogram 4.6 (Edit)",
            "ideogram-4-6/image",
            false,
        );
        assert_eq!(
            done_ideogram_ref["prompt"],
            json!("Warm natural-light portrait of the woman from the first image sipping espresso at a Parisian cafe.")
        );
        assert_eq!(done_ideogram_ref["warnings"], json!([]));

        // Native-bracket models (`minimax-h3`, `minimax-h3-edit`) still restore any omitted `<...>`
        // mention tokens cleanly and surface a transparent warning.
        let done_h3_omitted = rewrite_done_payload(
            "<hero> runs across <coast>",
            "[Shot 1] Wide tracking shot across basalt cliffs.",
            "minimax-h3",
            "MiniMax-H3 Video",
            "minimax-h3/generate",
            false,
        );
        assert_eq!(
            done_h3_omitted["prompt"],
            json!("Featuring <hero>, <coast>: [Shot 1] Wide tracking shot across basalt cliffs.")
        );
        assert_eq!(
            done_h3_omitted["warnings"],
            json!(["Restored omitted mention(s): <hero>, <coast>"])
        );
    }

    #[test]
    fn resolve_model_expert_reads_cached_expert_without_network() {
        let dir = tempfile::tempdir().unwrap();
        let hub = "https://tensorhub.com";
        let cache = crate::hub::ModelTags::load(dir.path());
        let card: ::api::hub::types::ModelCard = serde_json::from_value(json!({
            "model": {
                "org": "studio",
                "name": "cel-shade-xl",
                "tags": ["anime"],
                "expert": {
                    "summary": "Cel-shaded anime checkpoint",
                    "prompting": {
                        "dialect": "illustrious",
                        "rules": "Use concise Danbooru tags."
                    }
                }
            }
        }))
        .unwrap();
        cache.record_card(hub, &card);

        let expert =
            resolve_model_expert_from(&cache, hub, Some("studio/cel-shade-xl@0.1.0")).unwrap();
        assert_eq!(expert.summary.as_deref(), Some("Cel-shaded anime checkpoint"));
        assert_eq!(
            expert.prompting.as_ref().and_then(|p| p.dialect.as_deref()),
            Some("illustrious")
        );
        assert!(resolve_model_expert_from(&cache, hub, Some("studio/unknown")).is_none());
        assert!(resolve_model_expert_from(&cache, hub, None).is_none());
    }

    #[tokio::test]
    async fn rewrite_sse_emits_keepalive_comments_while_waiting_for_cold_download() {
        let delayed_vlm: futures_util::stream::BoxStream<'static, Result<String, Error>> =
            stream::unfold(0u8, |step| async move {
                match step {
                    0 => {
                        tokio::time::sleep(Duration::from_millis(80)).await;
                        Some((Ok("A cinematic fox".to_owned()), 1))
                    }
                    1 => Some((Ok(" in snow.".to_owned()), 2)),
                    _ => None,
                }
            })
            .boxed();
        let profile = rewrite::profile_for("flux.3-klein/image", None, &[], false);
        let response = rewrite_sse_response(
            delayed_vlm,
            "a fox".to_owned(),
            profile,
            "flux.3-klein/image".to_owned(),
            false,
            Duration::from_millis(15),
        );
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), 64 * 1024)
            .await
            .unwrap();
        let body = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(
            body.contains(": keepalive\n\n"),
            "expected SSE keepalive comment while waiting for cold download, got: {body:?}"
        );
        assert!(body.contains("event: delta\n"));
        assert!(body.contains("event: done\n"));
        assert!(body.contains("A cinematic fox in snow."));
    }
}

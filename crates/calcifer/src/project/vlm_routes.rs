//! Project HTTP endpoints backed by the shared fast VLM client (`crate::vlm`):
//! - `GET /v1/projects/{id}/assets/{name}/prompt-context` (saved rewrite inputs, no VLM)
//! - `POST /v1/projects/{id}/rewrite` (SSE streaming Universal Live Prompt Rewriter, `#4406` Phase 1)
//! - `POST /v1/projects/{id}/assets/{name}/caption` (per-asset VLM auto-description, `#4408` Phase 3)
use std::{
    collections::{BTreeMap, HashMap, VecDeque},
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
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tokio::sync::watch;

use super::{Doc, folder, format, graph, thumbs, vault};
use crate::{
    api::{Api, Refusal, parse},
    rewrite::{
        self, NativeOutputUnwrap, RewriteMention, RewriteMode, RewriteRequest, SplitStreamParser,
        StreamChunk,
    },
    vlm::{self, ChatRequest, VlmBackend, VlmImage},
};

/// Maximum draft prompt length accepted by `POST /v1/projects/{id}/rewrite` (64 KiB, matching `qwen4.json`).
const MAX_REWRITE_PROMPT_BYTES: usize = 65_536;
/// Maximum tokens requested for a single asset caption (matching `qwen4.json` `caption` default).
const CAPTION_MAX_TOKENS: u32 = 1024;
/// Interval between SSE keepalive comments (`: keepalive\n\n`) emitted by
/// `POST /v1/projects/{id}/rewrite` while waiting for cold weight downloads or model loads.
const REWRITE_SSE_KEEPALIVE_INTERVAL: Duration = Duration::from_secs(10);

/// Returns a cancellation signal that fires on Calcifer shutdown OR when an encrypted project's
/// vault locks while a long-running VLM call is in flight (also invalidating cached speculative
/// prompt preparations for `project_id`).
pub(super) fn project_cancel_signal(api: &Api, root: &FsPath) -> watch::Receiver<bool> {
    project_cancel_signal_scoped(api, root, None)
}

pub(super) fn project_cancel_signal_scoped(
    api: &Api,
    root: &FsPath,
    project_id: Option<&str>,
) -> watch::Receiver<bool> {
    let mut stop = api.stop_signal();
    if !vault::encrypted(root) {
        return stop;
    }
    let already = *stop.borrow() || vault::require_path(root).is_err();
    let (tx, rx) = watch::channel(already);
    if already {
        if let Some(pid) = project_id {
            api.enhance_prep.invalidate_scope(pid);
        }
        return rx;
    }
    let root = root.to_owned();
    let prep = project_id.map(|pid| (Arc::clone(&api.enhance_prep), pid.to_owned()));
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
                        if let Some((ref enhance_prep, ref pid)) = prep {
                            enhance_prep.invalidate_scope(pid);
                        }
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
struct BeatDraftHttp {
    #[serde(default)]
    duration: Option<u32>,
    #[serde(default)]
    description: String,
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
    /// Optional prompt rewriter override (`"auto"`, `"native"`, `"qwen4"`, `"off"`, or model ref).
    /// When omitted and `asset` is supplied, inherits the asset's saved `rewriter` override.
    #[serde(default)]
    rewriter: Option<String>,
    /// When true, runs as speculative background draft preparation (`cl-1426`: low priority,
    /// never rents a GPU, skips busy machines, coalesces & caches for Render to consume/join).
    #[serde(default)]
    speculative: bool,
    /// When true, bypasses any cached prepared result and runs a fresh pass (e.g. Retry / Re-roll).
    #[serde(default)]
    force: bool,
    /// Optional ordered beat drafts for multi-beat video tools (`minimax-h3/generate`, `cl-1428`).
    #[serde(default)]
    beats: Vec<BeatDraftHttp>,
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
        if is_regular_non_empty_file(&candidate) {
            return Some(candidate);
        }
    }
    let file = lock.files.get(sha256)?;
    let full = folder.path(&file.path)?;
    is_regular_non_empty_file(&full).then_some(full)
}

fn is_regular_non_empty_file(path: &FsPath) -> bool {
    std::fs::symlink_metadata(path)
        .is_ok_and(|meta| meta.file_type().is_file() && meta.len() > 0)
}

/// The image file (`(sha256, path)`) a mention of asset `i` sends: the same file a render sends.
fn asset_image_file(
    folder: &folder::Folder,
    doc: &Doc,
    lock: &folder::Lock,
    stand: &[format::Standing],
    i: usize,
    version: Option<u32>,
) -> Option<(String, PathBuf)> {
    let asset = &doc.assets[i];
    let files = match version {
        Some(number) => doc.live_version_files(i, number, lock)?,
        None => stand[i]
            .files
            .as_ref()
            .filter(|files| !files.is_empty())
            .cloned()
            .or_else(|| {
                lock.asset(&asset.name)
                    .and_then(folder::Asset::latest_succeeded)
                    .map(|v| v.files.clone())
            })?,
    };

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
    let (mentions, image_targets, _image_slots) = collect_rewrite_context_from_prompts(
        folder,
        doc,
        lock,
        stand,
        None,
        &[prompt],
        &[],
        include_images,
    );
    (mentions, image_targets)
}

#[allow(clippy::too_many_arguments)]
fn collect_rewrite_context_from_prompts(
    folder: &folder::Folder,
    doc: &Doc,
    lock: &folder::Lock,
    stand: &[format::Standing],
    own_asset: Option<usize>,
    prompts: &[&str],
    tags: &[String],
    include_images: bool,
) -> (
    Vec<RewriteMention>,
    Vec<(String, PathBuf)>,
    BTreeMap<String, usize>,
) {
    let mut mentions: Vec<RewriteMention> = Vec::new();
    let mut image_targets: Vec<(String, PathBuf)> = Vec::new();
    let mut edit_image_pos: Option<usize> = None;
    let mut seen_mentions: HashMap<(String, String), usize> = HashMap::new();
    let mut image_key_to_idx: BTreeMap<String, usize> = BTreeMap::new();
    let mut slot_image_to_idx: HashMap<(String, String), usize> = HashMap::new();

    for prompt in prompts {
        for inner in graph::mentions(prompt) {
            if doc.literal_tag(tags, inner) || rewrite::native_image_label(inner) {
                continue;
            }
            let (role_prefix, stripped) = graph::strip_role(inner);
            let parsed = if doc.dotted_box(stripped).is_some() {
                graph::Mention {
                    role: role_prefix,
                    name: stripped,
                    version: None,
                    part: None,
                    span: None,
                }
            } else {
                let Some(m) = graph::mention(inner) else {
                    continue;
                };
                m
            };
            let role = if parsed.is_edit() {
                "edit".to_owned()
            } else if let Some(slot) = parsed.slot_key() {
                slot
            } else {
                "reference".to_owned()
            };
            let is_self = graph::name_key(parsed.name) == graph::SELF;
            let found_idx = if is_self {
                own_asset.filter(|_| parsed.version.is_some())
            } else {
                doc.find(parsed.name)
                    .or_else(|| doc.dotted_box(parsed.name))
            }
            .filter(|&j| {
                parsed
                    .version
                    .is_none_or(|number| doc.live_version_files(j, number, lock).is_some())
            });
            let spelled_key = parsed
                .spelled(&graph::name_key(parsed.name))
                .to_ascii_lowercase();
            // Collapse `"reference"` and `"edit"` for the same underlying asset key into ONE entry
            // (promoting `"edit"` over `"reference"`, matching `binder.rs`), while keeping distinct
            // slot roles (`first_frame`, `last_frame`, ...) and distinct spans (`:0-48` vs `:48-96`)
            // separate.
            let is_positional = parsed.is_edit() || parsed.role.is_reference();
            let dedup_bucket = if is_positional {
                "media".to_owned()
            } else {
                role.clone()
            };
            let dedup_key = (dedup_bucket, spelled_key.clone());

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
                        let key = if is_self {
                            parsed.spelled(parsed.name)
                        } else {
                            parsed.spelled(&asset.name)
                        };
                        mentions.push(RewriteMention {
                            key,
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
                let needs_edit_slot = parsed.is_edit() && edit_image_pos.is_none();
                if let Some((sha, path)) =
                    asset_image_file(folder, doc, lock, stand, j, parsed.version)
                {
                    if is_positional {
                        // Deduplicate strictly by logical mention key (matching `binder.rs`
                        // Render, cl-1431 / QP-6 / xs-266 case 1): repeated mentions of the same
                        // logical asset share one slot, while distinct named boxes or versioned
                        // mentions that happen to hold the same file bytes keep distinct slots so
                        // Enhance and Render never diverge on `<imageN>` numbering.
                        if let Some(&existing_pos) = image_key_to_idx.get(&spelled_key) {
                            if needs_edit_slot {
                                image_targets[existing_pos] = (sha, path);
                                edit_image_pos = Some(existing_pos);
                            }
                        } else {
                            let pos = image_targets.len();
                            if needs_edit_slot {
                                edit_image_pos = Some(pos);
                            }
                            image_targets.push((sha, path));
                            image_key_to_idx.insert(spelled_key, pos);
                        }
                    } else {
                        let slot_key = (role, spelled_key);
                        slot_image_to_idx.entry(slot_key).or_insert_with(|| {
                            let pos = image_targets.len();
                            image_targets.push((sha, path));
                            pos
                        });
                    }
                }
            }
        }
    }

    // Match `binder.rs`'s `promote_edit_to_front` so Image 1 / `<image1>` seen by the enhancer
    // aligns 1-to-1 with the edit target image sent by Render.
    if let Some(pos) = edit_image_pos
        && pos > 0
    {
        let edit_img = image_targets.remove(pos);
        image_targets.insert(0, edit_img);
        for idx in image_key_to_idx.values_mut() {
            if *idx == pos {
                *idx = 0;
            } else if *idx < pos {
                *idx += 1;
            }
        }
    }

    (mentions, image_targets, image_key_to_idx)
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
    source_is_enhanced: bool,
    model_key: String,
    profile: rewrite::PromptProfile,
    system: String,
    user: String,
    max_tokens: u32,
    image_targets: Vec<(String, PathBuf)>,
    rewriter: Option<String>,
    asset_models: Option<Value>,
    /// What the draft is written from (`Doc::basis`), when the prompt asked is the box's saved Original.
    basis: Option<String>,
    /// The reference labels the draft gives the enhancer, each of which its rewrite must keep.
    labels: Vec<String>,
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
        let tags = asset_idx.and_then(|i| doc.tags(i)).map_or(&[][..], Vec::as_slice);
        let original = asset_idx.filter(|_| is_primary_field)
            .and_then(|i| original_prompt_of(&doc.inputs_of(i)));
        let source_is_enhanced = is_primary_field && asset_idx
            .and_then(|i| doc.assets[i].shown_enhanced_effective())
            .and_then(|ep| ep.prompt_non_empty())
            .is_some_and(|text| text.trim() == asked.prompt.trim() || matches!(asked.mode, RewriteMode::Polish));
        let stand = doc.stand(self.lock);
        // A draft of the box's saved Original is stamped with what it's written from; any other draft is stale from the start.
        let basis = asset_idx
            .filter(|&i| is_primary_field && !source_is_enhanced && saved_original(doc, i).is_some_and(|text| text.trim() == asked.prompt.trim()))
            .and_then(|i| stand[i].basis.clone());
        let source = if source_is_enhanced {
            original.as_deref().unwrap_or_default()
        } else {
            asked.prompt.as_str()
        };
        let expanded = doc.expand_text_mentions(source, tags);
        let prompt_sources = [expanded.as_str()];
        let (mentions, image_targets, image_slots) = collect_rewrite_context_from_prompts(
            self.folder,
            doc,
            self.lock,
            &stand,
            asset_idx,
            &prompt_sources,
            tags,
            asked.include_images,
        );

        let supports_negative = asked.supports_negative.unwrap_or_else(|| match resolved_tool {
            Some(held) => held.fields.iter().any(|f| f.field == "negative_prompt"),
            None => rewrite::supports_negative_fallback(&tool),
        });
        let supports_aspect_ratio = match resolved_tool {
            Some(held) => held.fields.iter().any(|f| {
                f.field == "aspect_ratio" || f.ty == ::api::calcifer::tool::FieldType::Shape
            }),
            None => ::api::builtins::tool_of(&tool).is_some_and(|t| {
                t.fields.iter().any(|f| {
                    f.field == "aspect_ratio" || f.ty == ::api::calcifer::tool::FieldType::Shape
                })
            }),
        };
        let has_edit_frame = asset_idx.is_some_and(|i| {
            doc.assets[i]
                .inputs
                .get("edit_frame")
                .is_some_and(|v| !v.is_null())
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
        let mut rewrite_req = RewriteRequest {
            tool,
            model,
            model_tags,
            expert,
            field: asked.field,
            prompt: if source_is_enhanced { asked.prompt } else { expanded },
            mentions,
            image_slots,
            mode: asked.mode,
            aspect_ratio,
            supports_negative,
            suggest_aspect_ratio: false,
        };
        rewrite_req.suggest_aspect_ratio = is_primary_field
            && rewrite_req.aspect_ratio.is_none()
            && supports_aspect_ratio
            && !has_edit_frame
            && !rewrite::request_has_edit(&rewrite_req, source_is_enhanced);
        let (system, user, profile) = if source_is_enhanced {
            rewrite::build_messages_for_source(None, &rewrite_req, true)
        } else {
            rewrite::build_messages(&rewrite_req)
        };
        // Structured JSON profiles (`fibo-2`, `ideogram-4-6`) never emit plain-text `NEGATIVE:`
        // splits (e.g. `fibo-2/generate` uses structured JSON negatives internally).
        let supports_negative = supports_negative && !profile.json_output;
        rewrite_req.supports_negative = supports_negative;
        let labels = if source_is_enhanced || profile.visual_traits_only {
            Vec::new()
        } else {
            let all = rewrite::reference_labels(None, &rewrite_req);
            // Fibo-2's single-image wire schema names the sole reference `{name}` while its JSON
            // edit rules instruct `"the input image"`; enforce `<image_1>`, `<image_2>`, ... on
            // multi-image Fibo-2 edits and enforce every positional label (`image 1`, `<Picture 1>`,
            // `<image1>`, ...) across all other tools including Ideogram 4.6 JSON edits.
            if profile.id == "fibo-2-edit" && all.len() == 1 {
                Vec::new()
            } else {
                all
            }
        };
        let rewriter = asked
            .rewriter
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or_else(|| asset_idx.and_then(|i| doc.assets[i].rewriter.clone()));
        let asset_models = asset_idx.and_then(|i| doc.assets[i].made.get("models").cloned());

        PreparedRewrite {
            request: rewrite_req,
            source_is_enhanced,
            model_key,
            max_tokens: rewrite::max_tokens_for(&profile, supports_negative),
            profile,
            system,
            user,
            image_targets,
            rewriter,
            asset_models,
            basis,
            labels,
        }
    }
}

/// Asset `i`'s Original prompt as its box has it, text box mentions unexpanded: what the page sends to be enhanced.
fn saved_original(doc: &Doc, i: usize) -> Option<&str> {
    let asset = &doc.assets[i];
    let written = asset.written.as_ref().unwrap_or(&asset.inputs);
    format::PRIMARY_PROMPT_FIELDS.iter().find_map(|field| written.get(*field).and_then(Value::as_str).filter(|text| !text.trim().is_empty()))
}

pub(super) mod context;

/// Extracts multi-beat drafts from a node's inputs (`beats: [{ duration, description }]`).
pub(super) fn extract_beats_from_inputs(
    doc: &Doc,
    inputs: &Map<String, Value>,
    tags: &[String],
) -> Vec<crate::enhance_prep::BeatDraft> {
    let Some(arr) = inputs.get("beats").and_then(Value::as_array) else {
        return Vec::new();
    };
    arr.iter()
        .map(|item| {
            let duration = item
                .get("duration")
                .and_then(Value::as_u64)
                .and_then(|d| u32::try_from(d).ok());
            let raw_desc = item
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let description = doc.expand_text_mentions(raw_desc, tags);
            crate::enhance_prep::BeatDraft {
                duration,
                description,
            }
        })
        .collect()
}

/// Extracts non-beat video context (`soundscape`, `music`, `first_frame`, `last_frame`) so
/// multi-beat video enhancement preserves audio cues and frame anchors.
pub(super) fn video_context_from_inputs(inputs: &Map<String, Value>) -> Option<String> {
    let mut lines = Vec::new();
    if let Some(s) = inputs
        .get("soundscape")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        lines.push(format!("Soundscape: {s}"));
    }
    if let Some(m) = inputs
        .get("music")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        lines.push(format!("Music: {m}"));
    }
    if inputs.get("first_frame").is_some_and(|v| !v.is_null()) {
        lines.push("First frame anchor is attached; open seamlessly from that frame.".to_owned());
    }
    if inputs.get("last_frame").is_some_and(|v| !v.is_null()) {
        lines.push("Last frame anchor is attached; arrive cleanly at that final pose/frame.".to_owned());
    }
    (!lines.is_empty()).then(|| lines.join("\n"))
}

/// Unified single-shot prompt preparation for a project asset during Render (`cl-1425`, `cl-1426`,
/// `cl-1428`, `cl-1432`). Consumes warm cache, promotes & joins matching in-flight speculative
/// preparation, or runs one foreground enhancement pass.
#[allow(clippy::too_many_arguments)]
pub(super) async fn prepare_asset_enhancement(
    api: &Arc<Api>,
    project: &super::Project,
    doc: &Doc,
    lock: &folder::Lock,
    stand: &[format::Standing],
    asset_idx: usize,
    effective_tool: &str,
    resolved_tool: Option<&Tool>,
    choice: crate::rewrite_policy::EnhancementChoice,
    effective_fields: &Map<String, Value>,
    on: Vec<::api::calcifer::On>,
    hub: String,
    agreed: Option<::api::calcifer::Agreed>,
) -> Result<(String, crate::enhance_prep::PreparedOutcome), Error> {
    let asset = &doc.assets[asset_idx];
    let tags = doc.tags(asset_idx).map_or(&[][..], Vec::as_slice);
    let beats = extract_beats_from_inputs(doc, effective_fields, tags);
    let extra_video_context = video_context_from_inputs(effective_fields);
    let original_prompt = original_prompt_of(effective_fields).unwrap_or_default();
    if original_prompt.trim().is_empty() && beats.iter().all(|b| b.description.trim().is_empty()) {
        return Err(Error::new(
            Kind::Validation,
            "rewrite_prompt_empty",
            format!("{}: write a prompt before enhancing.", asset.name),
        ));
    }

    let asked = RewriteHttpRequest {
        tool: Some(effective_tool.to_owned()),
        asset: Some(asset.name.clone()),
        model: infer_asset_model(asset),
        model_tags: Vec::new(),
        field: String::new(),
        prompt: original_prompt.clone(),
        mode: RewriteMode::Auto,
        aspect_ratio: effective_fields
            .get("aspect_ratio")
            .and_then(Value::as_str)
            .map(str::to_owned),
        include_images: true,
        supports_negative: None,
        rewriter: choice.persisted_value(),
        speculative: false,
        force: false,
        beats: Vec::new(),
    };
    let prepared = RewriteProject::new(api, &project.folder, doc, lock).prepare(
        asked,
        effective_tool.to_owned(),
        resolved_tool,
    );

    // Collect any media mentions inside multi-beat descriptions as well as summary.
    let mut all_sources = vec![prepared.request.prompt.clone()];
    for b in &beats {
        if !b.description.trim().is_empty() {
            all_sources.push(b.description.clone());
        }
    }
    let source_refs: Vec<&str> = all_sources.iter().map(String::as_str).collect();
    let (all_mentions, image_targets, image_slots) = collect_rewrite_context_from_prompts(
        &project.folder,
        doc,
        lock,
        stand,
        Some(asset_idx),
        &source_refs,
        tags,
        true,
    );
    let mut request = prepared.request;
    if !beats.is_empty() {
        request.mentions = all_mentions;
        request.image_slots = image_slots;
    }

    let image_sizes: Vec<Option<(u32, u32)>> = image_targets
        .iter()
        .map(|(_, path)| strassen_media::image::probe_file(path).map(|h| (h.width, h.height)))
        .collect();
    let image_digests: Vec<String> = image_targets.iter().map(|(sha, _)| sha.clone()).collect();
    let backend = VlmBackend::resolve_with(api, Some(&project.id), on, hub, agreed)?;
    let images = load_vlm_images(&backend, image_targets).await?;

    let basis = stand
        .get(asset_idx)
        .and_then(|s| s.basis.clone())
        .unwrap_or_else(|| {
            crate::enhance_prep::standalone_basis(
                effective_tool,
                request.model.as_deref(),
                choice.basis_key(),
                &request.prompt,
                &beats,
                effective_fields.get("negative_prompt").and_then(Value::as_str),
                request.aspect_ratio.as_deref(),
                &image_digests,
                &request.mentions,
            )
        });
    let key = crate::enhance_prep::PrepKey {
        scope: project.id.clone(),
        tool: effective_tool.to_owned(),
        model_key: prepared.model_key.clone(),
        rewriter_key: choice.basis_key().to_owned(),
        basis,
    };
    let spec = crate::enhance_prep::PrepSpec {
        key,
        backend,
        choice,
        request,
        resolved_tool: resolved_tool.cloned(),
        asset_models: prepared.asset_models,
        source_is_enhanced: false,
        profile: prepared.profile,
        system: prepared.system,
        user: prepared.user,
        max_tokens: prepared.max_tokens,
        images,
        image_sizes,
        labels: prepared.labels,
        beats,
        extra_video_context,
        cancel: Some(project_cancel_signal_scoped(
            api,
            &project.root,
            Some(&project.id),
        )),
    };
    let outcome = api.enhance_prep.prepare_or_join(spec, false).await?;
    Ok((prepared.model_key, outcome))
}

fn single_event_sse(event_name: &'static str, data: Value) -> Response {
    let ev = sse::Event::default()
        .event(event_name)
        .data(data.to_string());
    let sse_stream = stream::once(async move { Ok::<_, Infallible>(ev) });
    Sse::new(sse_stream)
        .keep_alive(
            KeepAlive::new()
                .interval(REWRITE_SSE_KEEPALIVE_INTERVAL)
                .text("keepalive"),
        )
        .into_response()
}

/// `POST /v1/projects/{id}/rewrite`: streams SSE events (`event: delta`, `event: done`, `event: error`)
/// rewriting a draft prompt using the declarative per-tool/per-checkpoint Prompt Profile.
pub(super) async fn rewrite_prompt(
    State(api): State<Arc<Api>>,
    Path(id): Path<String>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Response, Refusal> {
    let asked: RewriteHttpRequest = parse(&body?)?;
    let has_beats_input = asked.beats.iter().any(|b| !b.description.trim().is_empty());
    if asked.prompt.trim().is_empty() && !has_beats_input {
        return Err(Refusal(Error::new(
            Kind::Validation,
            "rewrite_prompt_empty",
            "Write a draft prompt before asking Cozy to enhance it.",
        )));
    }
    if asked.prompt.len() > MAX_REWRITE_PROMPT_BYTES {
        return Err(Refusal(Error::new(
            Kind::Validation,
            "rewrite_prompt_too_long",
            format!(
                "Draft prompt exceeds the {MAX_REWRITE_PROMPT_BYTES}-byte limit for prompt enhancement."
            ),
        )));
    }

    let speculative = asked.speculative;
    let force = asked.force;
    let asset_name_for_beats = asked.asset.clone();
    let http_beats: Vec<crate::enhance_prep::BeatDraft> = asked
        .beats
        .iter()
        .map(|b| crate::enhance_prep::BeatDraft {
            duration: b.duration,
            description: b.description.clone(),
        })
        .collect();

    let project = api.projects.get(&api, &id)?;
    let backend = VlmBackend::resolve(&api, Some(&project.id)).map_err(Refusal)?;
    let doc = Doc::load(&project.folder).map_err(Refusal)?;
    let lock = project.folder.lock().map_err(Refusal)?;
    let tool = RewriteProject::new(&api, &project.folder, &doc, &lock).tool(&asked);
    let resolved_tool = crate::toolbox::tool_of(&api, &tool, &project.folder.dir)
        .await
        .ok();
    let asset_idx = asset_name_for_beats
        .as_deref()
        .and_then(|name| doc.find(name));
    let asset_inputs = asset_idx.map(|i| doc.inputs_of(i));
    let beats = if !http_beats.is_empty() {
        let tags = asset_idx
            .and_then(|i| doc.tags(i))
            .map_or(&[][..], Vec::as_slice);
        http_beats
            .into_iter()
            .map(|b| crate::enhance_prep::BeatDraft {
                duration: b.duration,
                description: doc.expand_text_mentions(&b.description, tags),
            })
            .collect()
    } else if let (Some(i), Some(inputs)) = (asset_idx, &asset_inputs) {
        let tags = doc.tags(i).map_or(&[][..], Vec::as_slice);
        extract_beats_from_inputs(&doc, inputs, tags)
    } else {
        Vec::new()
    };
    let extra_video_context = asset_inputs.as_ref().and_then(video_context_from_inputs);

    let PreparedRewrite {
        request,
        source_is_enhanced,
        model_key,
        profile,
        system,
        user,
        max_tokens,
        image_targets,
        rewriter,
        asset_models,
        basis,
        labels,
    } = RewriteProject::new(&api, &project.folder, &doc, &lock).prepare(
        asked,
        tool,
        resolved_tool.as_ref(),
    );

    let choice = crate::rewrite_policy::EnhancementChoice::parse(rewriter.as_deref(), false)
        .map_err(Refusal)?;
    if matches!(choice, crate::rewrite_policy::EnhancementChoice::Off) {
        return Err(Refusal(Error::new(
            Kind::Validation,
            "rewriter_disabled",
            "Prompt enhancement is turned off for this box.",
        )));
    }
    if speculative {
        let resolved_enh = crate::rewrite_policy::resolve_enhancer(
            &choice,
            &request.tool,
            resolved_tool.as_ref(),
            None,
        )
        .map_err(Refusal)?;
        if !resolved_enh.is_active() {
            return Err(Refusal(Error::new(
                Kind::Validation,
                "rewriter_ineligible",
                "This tool does not use automatic prompt enhancement.",
            )));
        }
    }

    let image_sizes: Vec<Option<(u32, u32)>> = image_targets
        .iter()
        .map(|(_, path)| strassen_media::image::probe_file(path).map(|h| (h.width, h.height)))
        .collect();
    let empty_slots = BTreeMap::new();
    let image_digests: Vec<String> = image_targets.iter().map(|(sha, _)| sha.clone()).collect();
    let pictures = image_targets.len();

    let prep_basis = basis.clone().unwrap_or_else(|| {
        crate::enhance_prep::standalone_basis(
            &request.tool,
            request.model.as_deref(),
            choice.basis_key(),
            &request.prompt,
            &beats,
            asset_inputs
                .as_ref()
                .and_then(|m| m.get("negative_prompt"))
                .and_then(Value::as_str),
            request.aspect_ratio.as_deref(),
            &image_digests,
            &request.mentions,
        )
    });
    let prep_key = crate::enhance_prep::PrepKey {
        scope: project.id.clone(),
        tool: request.tool.clone(),
        model_key: model_key.clone(),
        rewriter_key: choice.basis_key().to_owned(),
        basis: prep_basis,
    };

    // Speculative background drafting (`cl-1426`) or warm-cache hit on non-forced interactive call:
    // route through the unified `EnhancePrep` coordinator so typing & Render share exact results.
    let has_multibeat = beats.iter().any(|b| !b.description.trim().is_empty());
    if speculative || has_multibeat || (!force && !source_is_enhanced && api.enhance_prep.get_cached(&prep_key).is_some()) {
        let images = load_vlm_images(&backend, image_targets).await.map_err(Refusal)?;
        let picture_limit = crate::vlm::picture_limit(crate::vlm::QWEN4_ASK);
        let spec = crate::enhance_prep::PrepSpec {
            key: prep_key,
            backend,
            choice,
            request,
            resolved_tool,
            asset_models,
            source_is_enhanced,
            profile,
            system,
            user,
            max_tokens,
            images,
            image_sizes,
            labels,
            beats,
            extra_video_context,
            cancel: Some(project_cancel_signal_scoped(
                &api,
                &project.root,
                Some(&project.id),
            )),
        };
        return match api.enhance_prep.prepare_or_join(spec, speculative).await {
            Ok(outcome) => {
                let r = outcome.result;
                let mut done = json!({
                    "text": r.prompt,
                    "prompt": r.prompt,
                    "negative_prompt": r.negative_prompt,
                    "beats": r.beats,
                    "profile": r.profile_id,
                    "profile_label": r.profile_label,
                    "model_key": model_key,
                    "supports_negative": r.supports_negative,
                    "rewriter": r.rewriter_id,
                    "rewriter_label": r.rewriter_label,
                    "checkpoint": r.checkpoint,
                    "reused": outcome.reused,
                    "joined": outcome.joined,
                    "timing_ms": r.timing_ms,
                    "basis": basis,
                    "pictures": pictures,
                    "picture_limit": picture_limit,
                    "warnings": [],
                });
                if let Some(ratio) = r.aspect_ratio {
                    done["aspect_ratio"] = Value::String(ratio);
                }
                Ok(single_event_sse("done", done))
            }
            Err(err) => Ok(single_event_sse(
                "error",
                json!({ "code": err.code, "message": err.message }),
            )),
        };
    }
    let native_plan = rewrite::resolve_rewriter_override(
        rewriter.as_deref(),
        &request.tool,
        resolved_tool.as_ref(),
        asset_models.as_ref(),
        &request.prompt,
        if source_is_enhanced { &[] } else { &request.mentions },
        if source_is_enhanced {
            &empty_slots
        } else {
            &request.image_slots
        },
        image_targets.len(),
        &image_sizes,
        request.aspect_ratio.as_deref(),
        &system,
        &user,
        &profile,
        max_tokens,
        request.supports_negative,
    )
    .map_err(Refusal)?;
    // A native enhancer that reads Cozy's labelled draft keeps its labels too; one with its own dialect is checked by its maker's rules.
    let labels = match &native_plan {
        Some(plan) if plan.user != user => Vec::new(),
        _ => labels,
    };
    let (target, enhancer) = match &native_plan {
        Some(plan) => (plan.target.clone(), plan.rewriter_label.clone()),
        None => (crate::vlm::QWEN4_ASK.to_owned(), "Qwen-4".to_owned()),
    };
    let picture_limit = crate::vlm::picture_limit(&target);
    if let Some(limit) = picture_limit.filter(|&limit| image_targets.len() > limit) {
        return Err(Refusal(
            Error::new(
                Kind::Validation,
                "rewrite_pictures_over_limit",
                format!("{enhancer} sees at most {limit} pictures, and this prompt mentions {}.", image_targets.len()),
            )
            .remedy("Mention fewer pictures, or render the Original as you wrote it."),
        ));
    }

    let (
        backend,
        t2i_brief,
        system,
        user,
        max_tokens,
        temperature,
        top_p,
        top_k,
        presence_penalty,
        thinking,
        stop,
        supports_negative,
        rewriter_id,
        rewriter_label,
        checkpoint,
        unwrap_kind,
    ) = match native_plan {
        Some(plan) => {
            let ckpt = plan.checkpoint.clone();
            (
                backend.with_override(plan.target, plan.checkpoint, plan.loras),
                plan.t2i_brief,
                plan.system,
                plan.user,
                plan.max_tokens,
                plan.temperature,
                plan.top_p,
                plan.top_k,
                plan.presence_penalty,
                plan.thinking,
                plan.stop,
                plan.supports_negative,
                plan.rewriter_id,
                plan.rewriter_label,
                ckpt,
                plan.unwrap_kind,
            )
        }
        None => {
            let thinking = rewrite::thinking_enabled_for(&profile);
            let max_tokens = if thinking {
                max_tokens.max(rewrite::THINKING_MAX_TOKENS_FLOOR)
            } else {
                max_tokens
            };
            (
                backend,
                None,
                system,
                user,
                max_tokens,
                profile.temperature,
                profile.top_p,
                None,
                None,
                thinking,
                Vec::new(),
                request.supports_negative,
                "qwen4".to_owned(),
                "Qwen-4".to_owned(),
                crate::vlm::default_qwen4_checkpoint().to_owned(),
                NativeOutputUnwrap::None,
            )
        }
    };

    let images = load_vlm_images(&backend, image_targets).await.map_err(Refusal)?;
    let started = std::time::Instant::now();

    let mut chat_req = ChatRequest {
        system,
        user,
        images,
        max_tokens,
        temperature,
        top_p,
        top_k,
        presence_penalty,
        thinking,
        stop,
        priority: ::api::machine::RequestPriority::Interactive,
        allow_rent: true,
        cancel: Some(project_cancel_signal_scoped(
            &api,
            &project.root,
            Some(&project.id),
        )),
    };
    crate::enhance_prep::run_t2i_brief_stage(&backend, t2i_brief.as_ref(), &mut chat_req)
        .await
        .map_err(Refusal)?;
    let vlm_stream = vlm::stream_chat(&backend, chat_req)
        .await
        .map_err(Refusal)?;

    Ok(rewrite_sse_response(
        vlm_stream,
        profile,
        model_key,
        supports_negative,
        Enhancer {
            id: rewriter_id,
            label: rewriter_label,
            checkpoint,
            unwrap_kind,
        },
        Drafted {
            basis,
            labels,
            pictures,
            picture_limit,
            image_sizes,
            suggest_aspect_ratio: request.suggest_aspect_ratio,
            cache_target: (!source_is_enhanced).then(|| (Arc::clone(&api.enhance_prep), prep_key)),
            started: Some(started),
        },
        REWRITE_SSE_KEEPALIVE_INTERVAL,
    ))
}

/// The enhancer a rewrite ran.
struct Enhancer {
    id: String,
    label: String,
    checkpoint: String,
    unwrap_kind: NativeOutputUnwrap,
}

/// What a rewrite was written from, said with its draft.
#[derive(Default)]
struct Drafted {
    /// `Doc::basis` of the box's Original it was written from; None, the draft is stale from the start.
    basis: Option<String>,
    /// Reference labels its draft must keep.
    labels: Vec<String>,
    /// How many pictures the enhancer saw, of at most `picture_limit`.
    pictures: usize,
    picture_limit: Option<usize>,
    /// Ordered dimensions of the attached pictures (used to resolve Qwen-Image 2.1 PE `ratio_follow`).
    image_sizes: Vec<Option<(u32, u32)>>,
    /// Whether `rewrite_done` may emit an optional enhancer-suggested `aspect_ratio`
    /// (`aspect_ratio` unset, not an edit target / `edit_frame`, primary prompt field).
    suggest_aspect_ratio: bool,
    /// Optional cache sink so an interactive rewrite warms `EnhancePrep` for immediate Render.
    cache_target: Option<(Arc<crate::enhance_prep::EnhancePrep>, crate::enhance_prep::PrepKey)>,
    /// Start timestamp for elapsed `timing_ms` reporting.
    started: Option<std::time::Instant>,
}

fn rewrite_sse_response(
    vlm_stream: futures_util::stream::BoxStream<'static, Result<String, Error>>,
    profile: rewrite::PromptProfile,
    model_key: String,
    supports_negative: bool,
    enhancer: Enhancer,
    drafted: Drafted,
    keep_alive_interval: Duration,
) -> Response {
    struct SseState {
        inner: Option<futures_util::stream::BoxStream<'static, Result<String, Error>>>,
        profile_id: String,
        profile_label: String,
        model_key: String,
        supports_negative: bool,
        enhancer: Enhancer,
        drafted: Drafted,
        parser: SplitStreamParser,
        pending_events: VecDeque<sse::Event>,
        accumulated: String,
        finished: bool,
    }

    let state = SseState {
        inner: Some(vlm_stream),
        profile_id: profile.id,
        profile_label: profile.label,
        model_key,
        supports_negative,
        enhancer,
        drafted,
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
            let next = match st.inner.as_mut() {
                Some(inner) => inner.next().await,
                None => None,
            };
            match next {
                Some(Ok(delta)) => {
                    st.accumulated.push_str(&delta);
                    for chunk in st.parser.push(&delta) {
                        st.pending_events.push_back(sse_delta_event(chunk));
                    }
                }
                Some(Err(err)) => {
                    st.inner = None;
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
                    st.inner = None;
                    st.finished = true;
                    for chunk in st.parser.finish() {
                        st.pending_events.push_back(sse_delta_event(chunk));
                    }
                    let event = match rewrite_done(
                        &st.accumulated,
                        &st.profile_id,
                        &st.profile_label,
                        &st.model_key,
                        st.supports_negative,
                        &st.enhancer,
                        &st.drafted,
                    ) {
                        Ok(done) => sse::Event::default().event("done").data(done.to_string()),
                        Err(refused) => sse::Event::default().event("error").data(refused.to_string()),
                    };
                    st.pending_events.push_back(event);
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

/// The finished draft (`event: done`), or the refusal (`event: error`) when it drops or renumbers a reference label: a draft that
/// cites the wrong pictures is never kept.
fn rewrite_done(
    accumulated: &str,
    profile_id: &str,
    profile_label: &str,
    model_key: &str,
    supports_negative: bool,
    enhancer: &Enhancer,
    drafted: &Drafted,
) -> Result<Value, Value> {
    let unwrapped = rewrite::unwrap_native_output_with_aspect(
        accumulated,
        &enhancer.unwrap_kind,
        &drafted.image_sizes,
    );
    let cleaned = vlm::strip_think_blocks(&unwrapped.text);
    let (header_aspect_ratio, body) = rewrite::strip_leading_aspect_ratio(&cleaned);
    let (pos, neg) =
        rewrite::parse_split_output_for_profile(&body, supports_negative, Some(profile_id));
    if pos.trim().is_empty() {
        return Err(json!({
            "code": "rewrite_empty",
            "message": format!("{} returned an empty draft (it may have hit its thinking token limit). Enhance again.", enhancer.label),
        }));
    }
    let lost = rewrite::lost_labels(&drafted.labels, &pos);
    if !lost.is_empty() {
        return Err(json!({
            "code": "rewrite_lost_references",
            "message": format!("{} left out or renumbered {}, so Cozy didn't keep its draft. Enhance again.", enhancer.label, lost.join(", ")),
        }));
    }
    let recommended_aspect_ratio = drafted
        .suggest_aspect_ratio
        .then(|| unwrapped.aspect_ratio.or(header_aspect_ratio))
        .flatten();
    let timing_ms = drafted
        .started
        .map(|s| s.elapsed().as_millis() as u64)
        .unwrap_or(0);
    if let Some((ref prep, ref key)) = drafted.cache_target {
        prep.put_cached(
            key.clone(),
            crate::enhance_prep::PreparedResult {
                prompt: pos.clone(),
                negative_prompt: neg.clone(),
                beats: None,
                aspect_ratio: recommended_aspect_ratio.clone(),
                rewriter_id: enhancer.id.clone(),
                rewriter_label: enhancer.label.clone(),
                checkpoint: enhancer.checkpoint.clone(),
                profile_id: profile_id.to_owned(),
                profile_label: profile_label.to_owned(),
                supports_negative,
                timing_ms,
            },
        );
    }
    let mut done = json!({
        "text": pos,
        "prompt": pos,
        "negative_prompt": neg,
        "profile": profile_id,
        "profile_label": profile_label,
        "model_key": model_key,
        "supports_negative": supports_negative,
        "rewriter": enhancer.id,
        "rewriter_label": enhancer.label,
        "checkpoint": enhancer.checkpoint,
        "reused": false,
        "timing_ms": timing_ms,
        "basis": drafted.basis,
        "pictures": drafted.pictures,
        "picture_limit": drafted.picture_limit,
        "warnings": [],
    });
    if let Some(ratio) = recommended_aspect_ratio {
        done["aspect_ratio"] = Value::String(ratio);
    }
    Ok(done)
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
    let backend = VlmBackend::resolve(&api, Some(&project.id)).map_err(Refusal)?;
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

    let (sha, _image_path) = asset_image_file(&project.folder, &doc, &lock, &stand, i, asked.version)
    .ok_or_else(|| {
        Refusal(Error::new(
            Kind::Validation,
            "caption_no_image",
            format!("{canonical_name} has no image version on this computer to caption."),
        ))
    })?;

    let image = VlmImage::from_sha256(sha);

    let (system, user) = rewrite::caption_prompts(&canonical_name, asset_type.as_deref());
    let chat_req = ChatRequest {
        system,
        user,
        images: vec![image],
        max_tokens: CAPTION_MAX_TOKENS,
        temperature: 0.25,
        top_p: None,
        top_k: None,
        presence_penalty: None,
        thinking: false,
        stop: Vec::new(),
        priority: ::api::machine::RequestPriority::Interactive,
        allow_rent: true,
        cancel: Some(project_cancel_signal_scoped(
            &api,
            &project.root,
            Some(&project.id),
        )),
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

/// Builds digest-only [`VlmImage`] references for `image_targets`.
pub(super) async fn load_vlm_images(
    _backend: &VlmBackend,
    image_targets: Vec<(String, PathBuf)>,
) -> Result<Vec<VlmImage>, Error> {
    Ok(image_targets
        .into_iter()
        .map(|(sha, _)| VlmImage::from_sha256(sha))
        .collect())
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
/// `seed`, etc.) so the Auto router preserves user intent.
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

        // A plain reference sends the user's own file, never a cached cutout (xs-261).
        let (_mentions_ref, images_ref) = collect_rewrite_context(
            &folder,
            &doc,
            &lock,
            &stand,
            "<hero> runs along <coast>",
            true,
        );
        assert_eq!(images_ref[0].0, hero_sha);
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
        assert_eq!(images_promoted[1].0, hero_sha);

        // Same asset mentioned as BOTH `<hero>` (reference) and `<edit:hero>` (edit) collapses into
        // ONE `edit` mention, its image promoted to index 0 (matching `binder.rs` and `cozy-runtime`).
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

        // `<coast>` then `<edit:coast>` also deduplicates and promotes `<edit:coast>` to index 0 instead of leaving it behind `<hero>`.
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
        assert_eq!(same_uncleaned_images[1].0, hero_sha);
    }

    #[test]
    fn collect_rewrite_context_preserves_more_than_four_reference_images_up_to_sixteen() {
        let dir = tempfile::tempdir().unwrap();
        let files_dir = dir.path().join(folder::FILES);
        std::fs::create_dir_all(&files_dir).unwrap();
        let png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR";

        let mut lock = Lock::default();
        let mut expected_shas = Vec::new();
        for idx in 1u32..=6 {
            let hex = format!("{idx:064x}");
            let sha = format!("sha256:{hex}");
            std::fs::write(files_dir.join(format!("{hex}.png")), png).unwrap();
            lock.files.insert(
                sha.clone(),
                File {
                    sha256: sha.clone(),
                    path: format!("files/{hex}.png"),
                    here: true,
                    ..Default::default()
                },
            );
            lock.asset_mut("hero", "image").versions.push(Version {
                number: idx,
                files: Files::from([("image".to_owned(), sha.clone())]),
                ..Default::default()
            });
            expected_shas.push(sha);
        }

        let written = Written {
            head: vec![],
            boxes: vec![Boxed {
                id: "hero-id".into(),
                name: "hero".into(),
                fields: vec![
                    ("node_kind".into(), json!("image")),
                    ("asset_type".into(), json!("character")),
                ],
                at: None,
            }],
        };
        let folder = Folder::at(dir.path());
        let doc = Doc::of(&folder, &written, &lock).unwrap();
        let stand = doc.stand(&lock);

        let (mentions, images) = collect_rewrite_context(
            &folder,
            &doc,
            &lock,
            &stand,
            "Show <hero.1> <hero.2> <hero.3> <hero.4> <hero.5> <hero.6> at the beach.",
            true,
        );
        assert_eq!(mentions.len(), 6);
        assert_eq!(images.len(), 6, "5th and 6th reference images must not be dropped");
        let got_shas: Vec<String> = images.into_iter().map(|(sha, _)| sha).collect();
        assert_eq!(got_shas, expected_shas);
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

        // Cold cache with no Hub tags falls back to default `sdxl` (zero slug heuristics, xs-251).
        let cold = resolve_model_tags_from(
            &cache,
            hub,
            Some("crody/nova-anime-xl@0.1.0"),
            Vec::new(),
        );
        assert!(cold.is_empty());
        assert_eq!(
            rewrite::profile_for("sdxl/image", Some("crody/nova-anime-xl@0.1.0"), &cold, false).id,
            "sdxl"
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

        let done = rewrite_done(
            "POSITIVE:\nscore_9, <hero>, moonlight\nNEGATIVE:\nscore_4, blurry",
            "dialect-pony",
            "SDXL (Pony v6)",
            "sdxl/image@purplesmartai/pony-diffusion-v6-xl",
            true,
            &Enhancer { id: "default".into(), label: "Qwen-4".into(), checkpoint: String::new(), unwrap_kind: NativeOutputUnwrap::None },
            &Drafted::default(),
        )
        .unwrap();
        assert_eq!(done["text"], json!("score_9, <hero>, moonlight"));
        assert_eq!(done["prompt"], json!("score_9, <hero>, moonlight"));
        assert_eq!(done["negative_prompt"], json!("score_4, blurry"));
        assert_eq!(done["model_key"], json!("sdxl/image@purplesmartai/pony-diffusion-v6-xl"));
        assert_eq!(done["supports_negative"], json!(true));
        assert_eq!(done["rewriter"], json!("default"));
        assert_eq!(done["rewriter_label"], json!("Qwen-4"));
        assert_eq!(done["warnings"], json!([]));

        let done_single = rewrite_done(
            "**Prompt:** A red fox in winter snow",
            "flux-2",
            "Natural Visual",
            "flux.3-klein/image",
            false,
            &Enhancer { id: "native".into(), label: "FLUX.3 Klein Upsampler".into(), checkpoint: String::new(), unwrap_kind: NativeOutputUnwrap::None },
            &Drafted::default(),
        )
        .unwrap();
        assert_eq!(done_single["text"], json!("A red fox in winter snow"));
        assert_eq!(done_single["prompt"], json!("A red fox in winter snow"));
        assert!(done_single["negative_prompt"].is_null());
        assert_eq!(done_single["model_key"], json!("flux.3-klein/image"));
        assert_eq!(done_single["supports_negative"], json!(false));
        assert_eq!(done_single["rewriter"], json!("native"));
        assert_eq!(done_single["rewriter_label"], json!("FLUX.3 Klein Upsampler"));

        let done_ideogram = rewrite_done(
            "```json\n{\"compositional_deconstruction\":{\"elements\":[{\"desc\":\"Headline\",\"text\":\"ALPINE\",\"type\":\"text\"}],\"background\":\"Snowy peaks\"},\"high_level_description\":\"Mountain poster\"}\n```",
            "ideogram-4-6",
            "Ideogram 4.6",
            "ideogram-4-6/image",
            false,
            &Enhancer { id: "default".into(), label: "Qwen-4".into(), checkpoint: String::new(), unwrap_kind: NativeOutputUnwrap::None },
            &Drafted::default(),
        )
        .unwrap();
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

        // Preserve model-native output exactly, including literal labels.
        let done_ideogram_ref = rewrite_done(
            "Warm natural-light portrait of <alice> sipping espresso at a Parisian cafe.",
            "ideogram-4-6-edit",
            "Ideogram 4.6 (Edit)",
            "ideogram-4-6/image",
            false,
            &Enhancer { id: "default".into(), label: "Qwen-4".into(), checkpoint: String::new(), unwrap_kind: NativeOutputUnwrap::None },
            &Drafted::default(),
        )
        .unwrap();
        assert_eq!(
            done_ideogram_ref["prompt"],
            json!("Warm natural-light portrait of <alice> sipping espresso at a Parisian cafe.")
        );
        assert_eq!(done_ideogram_ref["warnings"], json!([]));

        // Attachment selection must not add words to the generated prompt.
        let done_ideogram_omitted = rewrite_done(
            "Warm natural-light portrait sipping espresso at a Parisian cafe.",
            "ideogram-4-6-edit",
            "Ideogram 4.6 (Edit)",
            "ideogram-4-6/image",
            false,
            &Enhancer { id: "default".into(), label: "Qwen-4".into(), checkpoint: String::new(), unwrap_kind: NativeOutputUnwrap::None },
            &Drafted::default(),
        )
        .unwrap();
        assert_eq!(done_ideogram_omitted["prompt"], json!("Warm natural-light portrait sipping espresso at a Parisian cafe."));
        assert_eq!(done_ideogram_omitted["warnings"], json!([]));

        let done_h3_omitted = rewrite_done(
            "[Shot 1] Wide tracking shot across basalt cliffs.",
            "minimax-h3",
            "MiniMax-H3 Video",
            "minimax-h3/generate",
            false,
            &Enhancer { id: "default".into(), label: "Qwen-4".into(), checkpoint: String::new(), unwrap_kind: NativeOutputUnwrap::None },
            &Drafted::default(),
        )
        .unwrap();
        assert_eq!(
            done_h3_omitted["prompt"],
            json!("[Shot 1] Wide tracking shot across basalt cliffs.")
        );
        assert_eq!(
            done_h3_omitted["warnings"],
            json!([])
        );

        // Enhancer-suggested aspect ratio is emitted ONLY when `suggest_aspect_ratio == true`.
        let suggest_drafted = Drafted {
            suggest_aspect_ratio: true,
            ..Drafted::default()
        };
        let mm_unwrap = ::api::prompt_compiler::resolve_native_rewriter_config(
            "minimax-h3-image",
            None,
            "generate",
        )
        .unwrap()
        .unwrap;
        let qwen_unwrap = ::api::prompt_compiler::resolve_native_rewriter_config(
            "qwen-image-2",
            None,
            "image",
        )
        .unwrap()
        .unwrap;
        let done_mm = rewrite_done(
            r#"{"expanded_caption":"A sunlit coastal cliff","aspect_ratio":"16:9"}"#,
            "minimax-h3-image",
            "MiniMax-H3-Image",
            "minimax-h3-image/generate",
            false,
            &Enhancer {
                id: "native".into(),
                label: "MiniMax-H3-Image PE".into(),
                checkpoint: String::new(),
                unwrap_kind: mm_unwrap,
            },
            &suggest_drafted,
        )
        .unwrap();
        assert_eq!(done_mm["prompt"], json!("A sunlit coastal cliff"));
        assert_eq!(done_mm["aspect_ratio"], json!("16:9"));

        let done_qwen_pe = rewrite_done(
            r#"{"rewritten_prompt":"A tall cathedral nave","wh_ratio":"3:4"}"#,
            "qwen-image-2",
            "Qwen-Image 2.1",
            "qwen-image-2/image",
            false,
            &Enhancer {
                id: "native".into(),
                label: "Qwen-Image 2.1 PE".into(),
                checkpoint: String::new(),
                unwrap_kind: qwen_unwrap.clone(),
            },
            &suggest_drafted,
        )
        .unwrap();
        assert_eq!(done_qwen_pe["prompt"], json!("A tall cathedral nave"));
        assert_eq!(done_qwen_pe["aspect_ratio"], json!("3:4"));

        // Qwen-Image 2.1 PE `ratio_follow` resolves against `drafted.image_sizes` ONLY when
        // `suggest_aspect_ratio == true`, preserving the neutral-canvas / explicit-AR / edit guard.
        let follow_drafted = Drafted {
            pictures: 2,
            image_sizes: vec![Some((768, 1344)), Some((1344, 768))],
            suggest_aspect_ratio: true,
            ..Drafted::default()
        };
        let done_qwen_follow = rewrite_done(
            r#"{"rewrited_prompt":"Place <image1> into <image2>","ratio_follow":"<image2>"}"#,
            "qwen-image-2",
            "Qwen-Image 2.1",
            "qwen-image-2/image",
            false,
            &Enhancer {
                id: "native".into(),
                label: "Qwen-Image 2.1 PE".into(),
                checkpoint: String::new(),
                unwrap_kind: qwen_unwrap.clone(),
            },
            &follow_drafted,
        )
        .unwrap();
        assert_eq!(done_qwen_follow["prompt"], json!("Place <image1> into <image2>"));
        assert_eq!(done_qwen_follow["aspect_ratio"], json!("7:4"));

        let follow_suppressed = Drafted {
            pictures: 2,
            image_sizes: vec![Some((768, 1344)), Some((1344, 768))],
            suggest_aspect_ratio: false,
            ..Drafted::default()
        };
        let done_qwen_follow_suppressed = rewrite_done(
            r#"{"rewritten_prompt":"Edit <image1>","ratio_follow":"<image2>"}"#,
            "qwen-image-2",
            "Qwen-Image 2.1",
            "qwen-image-2/image",
            false,
            &Enhancer {
                id: "native".into(),
                label: "Qwen-Image 2.1 PE".into(),
                checkpoint: String::new(),
                unwrap_kind: qwen_unwrap,
            },
            &follow_suppressed,
        )
        .unwrap();
        assert!(done_qwen_follow_suppressed.get("aspect_ratio").is_none());

        let done_ideo_ar = rewrite_done(
            r#"{"target_canvas":"2:3","instruction_caption":{"high_level_instruction":"Place hero on poster"}}"#,
            "ideogram-4-6-edit",
            "Ideogram 4.6 (Edit)",
            "ideogram-4-6/image",
            false,
            &Enhancer {
                id: "native".into(),
                label: "Ideogram Magic Prompt".into(),
                checkpoint: String::new(),
                unwrap_kind: NativeOutputUnwrap::None,
            },
            &suggest_drafted,
        )
        .unwrap();
        assert_eq!(done_ideo_ar["aspect_ratio"], json!("2:3"));
        assert!(!done_ideo_ar["prompt"].as_str().unwrap().contains("target_canvas"));

        let done_qwen4_ar = rewrite_done(
            "ASPECT_RATIO: 16:9\nA sweeping desert highway at sunset.",
            "flux-2",
            "FLUX.2",
            "flux-2/image",
            false,
            &Enhancer {
                id: "default".into(),
                label: "Qwen-4".into(),
                checkpoint: String::new(),
                unwrap_kind: NativeOutputUnwrap::None,
            },
            &suggest_drafted,
        )
        .unwrap();
        assert_eq!(done_qwen4_ar["prompt"], json!("A sweeping desert highway at sunset."));
        assert_eq!(done_qwen4_ar["aspect_ratio"], json!("16:9"));

        // Suppressed when `suggest_aspect_ratio == false` (explicit AR or `<edit:>` / `edit_frame`).
        let done_suppressed = rewrite_done(
            "ASPECT_RATIO: 16:9\nA sweeping desert highway at sunset.",
            "flux-2",
            "FLUX.2",
            "flux-2/image",
            false,
            &Enhancer {
                id: "default".into(),
                label: "Qwen-4".into(),
                checkpoint: String::new(),
                unwrap_kind: NativeOutputUnwrap::None,
            },
            &Drafted::default(),
        )
        .unwrap();
        assert_eq!(done_suppressed["prompt"], json!("A sweeping desert highway at sunset."));
        assert!(done_suppressed.get("aspect_ratio").is_none());

        // Ideogram 4.6 edit JSON that drops `image 1` (the edit target) is refused with
        // `rewrite_lost_references`, while one anchoring `image 1` and `image 2` succeeds.
        let ideo_edit_drafted = Drafted {
            labels: vec!["image 1".into(), "image 2".into(), "image 3".into()],
            pictures: 3,
            ..Drafted::default()
        };
        let ideo_dropped_target = rewrite_done(
            r#"{"instruction_caption":{"high_level_instruction":"Portrait of the woman from image 2 and image 3.","content_change_instructions":[{"type":"character_reference:character_modify","desc":"Show the woman from images 2 and 3 smiling."}],"content_that_stay_the_same":[],"style_change_instructions":[],"style_that_stay_the_same":[]}}"#,
            "ideogram-4-6-edit",
            "Ideogram 4.6 (Edit)",
            "ideogram-4-6/image",
            false,
            &Enhancer {
                id: "default".into(),
                label: "Qwen-4".into(),
                checkpoint: String::new(),
                unwrap_kind: NativeOutputUnwrap::None,
            },
            &ideo_edit_drafted,
        )
        .unwrap_err();
        assert_eq!(ideo_dropped_target["code"], json!("rewrite_lost_references"));
        assert!(
            ideo_dropped_target["message"]
                .as_str()
                .unwrap()
                .contains("image 1")
        );

        let ideo_kept_target = rewrite_done(
            r#"{"instruction_caption":{"high_level_instruction":"Replace the face of the woman in image 1 with the face of the woman shown across images 2 and 3.","content_change_instructions":[{"type":"character_reference:character_modify","desc":"Replace the face of the woman in image 1 with the facial identity from image 2 and image 3."}],"content_that_stay_the_same":[{"type":"background_reference","desc":"Keep the room, pose, clothing, and lighting of image 1 unchanged."}],"style_change_instructions":[],"style_that_stay_the_same":[]}}"#,
            "ideogram-4-6-edit",
            "Ideogram 4.6 (Edit)",
            "ideogram-4-6/image",
            false,
            &Enhancer {
                id: "default".into(),
                label: "Qwen-4".into(),
                checkpoint: String::new(),
                unwrap_kind: NativeOutputUnwrap::None,
            },
            &ideo_edit_drafted,
        )
        .unwrap();
        assert!(
            ideo_kept_target["prompt"]
                .as_str()
                .unwrap()
                .contains("image 1")
        );

        // Pre-opened thinking before an unmatched `</think>` is stripped cleanly, and an empty
        // result (e.g. exhausted thinking budget) is refused with `rewrite_empty`.
        let done_preopened = rewrite_done(
            "Let me analyze the three reference images: <Picture 1> is the edit target.\n</think>\nThe target image shows an edited version of <Picture 1>.",
            "minimax-h3-image-edit",
            "MiniMax-H3 Image Edit",
            "minimax-h3-image/generate",
            false,
            &Enhancer {
                id: "default".into(),
                label: "Qwen-4".into(),
                checkpoint: String::new(),
                unwrap_kind: NativeOutputUnwrap::None,
            },
            &Drafted {
                labels: vec!["<Picture 1>".into()],
                pictures: 1,
                ..Drafted::default()
            },
        )
        .unwrap();
        assert_eq!(
            done_preopened["prompt"],
            json!("The target image shows an edited version of <Picture 1>.")
        );

        let err_empty = rewrite_done(
            "   ",
            "minimax-h3-image-edit",
            "MiniMax-H3 Image Edit",
            "minimax-h3-image/generate",
            false,
            &Enhancer {
                id: "default".into(),
                label: "Qwen-4".into(),
                checkpoint: String::new(),
                unwrap_kind: NativeOutputUnwrap::None,
            },
            &Drafted::default(),
        )
        .unwrap_err();
        assert_eq!(err_empty["code"], json!("rewrite_empty"));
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
            profile,
            "flux.3-klein/image".to_owned(),
            false,
            Enhancer { id: "default".into(), label: "Qwen-4".into(), checkpoint: String::new(), unwrap_kind: NativeOutputUnwrap::None },
            Drafted::default(),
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

    #[test]
    fn collect_rewrite_context_keeps_distinct_named_assets_sharing_bytes_aligned_with_binder() {
        let dir = tempfile::tempdir().unwrap();
        let files_dir = dir.path().join(folder::FILES);
        std::fs::create_dir_all(&files_dir).unwrap();

        let shared_hex = "1".repeat(64);
        let cat_hex = "2".repeat(64);
        let shared_sha = format!("sha256:{shared_hex}");
        let cat_sha = format!("sha256:{cat_hex}");
        let png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR";
        std::fs::write(files_dir.join(format!("{shared_hex}.png")), png).unwrap();
        std::fs::write(files_dir.join(format!("{cat_hex}.png")), png).unwrap();

        let mut lock = Lock::default();
        for (sha, hex) in [(&shared_sha, &shared_hex), (&cat_sha, &cat_hex)] {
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
        // `hero` (v1) and `hero_copy` (v1) share the exact same file bytes (`shared_sha`),
        // and `hero` standing version is v1 so `<hero>` and `<hero.1>` also share `shared_sha`.
        lock.asset_mut("hero", "image").versions.push(Version {
            number: 1,
            files: Files::from([("image".to_owned(), shared_sha.clone())]),
            ..Default::default()
        });
        lock.asset_mut("hero_copy", "image").versions.push(Version {
            number: 1,
            files: Files::from([("image".to_owned(), shared_sha.clone())]),
            ..Default::default()
        });
        lock.asset_mut("cat", "image").versions.push(Version {
            number: 1,
            files: Files::from([("image".to_owned(), cat_sha.clone())]),
            ..Default::default()
        });

        let written = Written {
            head: vec![],
            boxes: vec![
                Boxed {
                    id: "hero-id".into(),
                    name: "hero".into(),
                    fields: vec![("node_kind".into(), json!("image"))],
                    at: None,
                },
                Boxed {
                    id: "hero-copy-id".into(),
                    name: "hero_copy".into(),
                    fields: vec![("node_kind".into(), json!("image"))],
                    at: None,
                },
                Boxed {
                    id: "cat-id".into(),
                    name: "cat".into(),
                    fields: vec![("node_kind".into(), json!("image"))],
                    at: None,
                },
            ],
        };
        let folder = Folder::at(dir.path());
        let doc = Doc::of(&folder, &written, &lock).unwrap();
        let stand = doc.stand(&lock);

        // 1. Two distinct named boxes sharing bytes (`<hero>`, `<hero_copy>`) + `<cat>` keep
        //    3 distinct slots (0, 1, 2) so `<cat>` is `<image3>` in both Enhance and Render.
        let (mentions, images, slots) = collect_rewrite_context_from_prompts(
            &folder,
            &doc,
            &lock,
            &stand,
            None,
            &["Combine <hero> and <hero_copy> beside <cat>"],
            &[],
            true,
        );
        assert_eq!(mentions.len(), 3);
        assert_eq!(images.len(), 3);
        assert_eq!(slots.get("hero"), Some(&0));
        assert_eq!(slots.get("hero copy"), Some(&1));
        assert_eq!(slots.get("cat"), Some(&2));
        let (ordered, key_to_idx) = rewrite::ordered_image_refs_with_slots(&mentions, &slots);
        assert_eq!(ordered.len(), 3);
        assert_eq!(key_to_idx.get("hero"), Some(&0));
        assert_eq!(key_to_idx.get("hero copy"), Some(&1));
        assert_eq!(key_to_idx.get("cat"), Some(&2));

        // 2. `<hero>` + `<hero.1>` (same standing version bytes) + `<cat>` also keep 3 slots.
        let (_v_mentions, v_images, v_slots) = collect_rewrite_context_from_prompts(
            &folder,
            &doc,
            &lock,
            &stand,
            None,
            &["Compare <hero> with <hero.1> next to <cat>"],
            &[],
            true,
        );
        assert_eq!(v_images.len(), 3);
        assert_eq!(v_slots.get("hero"), Some(&0));
        assert_eq!(v_slots.get("hero.1"), Some(&1));
        assert_eq!(v_slots.get("cat"), Some(&2));

        // 3. Repeated mentions of the SAME named asset still deduplicate cleanly.
        let (_r_mentions, r_images, r_slots) = collect_rewrite_context_from_prompts(
            &folder,
            &doc,
            &lock,
            &stand,
            None,
            &["Show <hero> beside <cat> and zoom on <hero>"],
            &[],
            true,
        );
        assert_eq!(r_images.len(), 2);
        assert_eq!(r_slots.get("hero"), Some(&0));
        assert_eq!(r_slots.get("cat"), Some(&1));

        // 4. Edit promotion on the second duplicate-byte box (`<edit:hero_copy>`) promotes
        //    `hero_copy` to slot 0 (`<image1>`), shifting `hero` to slot 1 and keeping `cat` at 2.
        let (_e_mentions, e_images, e_slots) = collect_rewrite_context_from_prompts(
            &folder,
            &doc,
            &lock,
            &stand,
            None,
            &["Put <hero> onto <edit:hero_copy> beside <cat>"],
            &[],
            true,
        );
        assert_eq!(e_images.len(), 3);
        assert_eq!(e_slots.get("hero copy"), Some(&0));
        assert_eq!(e_slots.get("hero"), Some(&1));
        assert_eq!(e_slots.get("cat"), Some(&2));
    }
}

//! Project HTTP endpoints backed by the shared fast VLM client (`crate::vlm`):
//! - `GET /v1/projects/{id}/assets/{name}/prompt-context` (saved prompt inputs, no VLM)
//! - `POST /v1/projects/{id}/assets/{name}/caption` (per-asset VLM auto-description, `#4408` Phase 3)
//! - `POST /v1/projects/{id}/assets/{name}/enhance` (memoized CRDT-backed prompt enhancement, `cl-1454`)
//!
//! Also provides project mention/image context helpers shared by the `cozy/auto` router.
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    path::{Path as FsPath, PathBuf},
    sync::Arc,
};

use ::api::{
    calcifer::project::FullText,
    canonical_prompt::EnhancerMode,
    error::{Error, Kind},
};
use axum::{
    Json,
    body::Bytes,
    extract::{Path, State, rejection::BytesRejection},
    http::StatusCode,
};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tokio::sync::watch;

use super::{Doc, binder, draft_takes, folder, format, graph, thumbs, vault};
use crate::{
    api::{Api, Refusal, parse},
    enhance::{EnhanceOutcome, Place, PromptFor, compile_project_bundle},
    router::RouteMention,
    vlm::{self, ChatRequest, VlmBackend, VlmImage},
};

pub(super) mod context;

/// Maximum tokens requested for a single asset caption (matching `qwen4.json` `caption` default).
const CAPTION_MAX_TOKENS: u32 = 1024;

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
    part: Option<&str>,
) -> Option<(String, PathBuf)> {
    if let Some(picture) = part.and_then(|part| super::kept::picture(doc, lock, stand, i, version, part)) {
        let path = lock.files.get(&picture).filter(|file| !folder.missing(file)).and_then(|file| folder.path(&file.path))?;
        return Some((picture, path));
    }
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

/// Resolves mentions and optional reference image paths for an Auto routing or prompt-context
/// request from project state.
pub(super) fn collect_rewrite_context(
    folder: &folder::Folder,
    doc: &Doc,
    lock: &folder::Lock,
    stand: &[format::Standing],
    prompt: &str,
    include_images: bool,
) -> Result<(Vec<RouteMention>, Vec<(String, PathBuf)>), Error> {
    let (mentions, image_targets, _image_slots) = collect_context_from_prompts(
        folder,
        doc,
        lock,
        stand,
        None,
        &[prompt],
        &[],
        include_images,
    )?;
    Ok((mentions, image_targets))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn collect_context_from_prompts(
    folder: &folder::Folder,
    doc: &Doc,
    lock: &folder::Lock,
    stand: &[format::Standing],
    own_asset: Option<usize>,
    prompts: &[&str],
    tags: &[String],
    include_images: bool,
) -> Result<(
    Vec<RouteMention>,
    Vec<(String, PathBuf)>,
    BTreeMap<String, usize>,
), Error> {
    let mut mentions: Vec<RouteMention> = Vec::new();
    let mut image_targets: Vec<(String, PathBuf)> = Vec::new();
    let mut edit_image_pos: Option<usize> = None;
    let mut seen_mentions: HashMap<(String, String), usize> = HashMap::new();
    let mut image_key_to_idx: BTreeMap<String, usize> = BTreeMap::new();
    let mut slot_image_to_idx: HashMap<(String, String), usize> = HashMap::new();
    let mut characters = HashMap::new();

    for prompt in prompts {
        for inner in graph::mentions(prompt) {
            if doc.literal_tag(tags, inner) || binder::native_image_label(inner) {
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
            };
            if let Some(j) = found_idx
                && doc.assets[j].character().is_some()
            {
                let asset = &doc.assets[j];
                let invalid = |why: &str| Error::new(
                    Kind::Validation, "character_reference", format!("<{inner}>: {why}."),
                );
                let selected = asset.character_reference(&parsed, lock).map_err(invalid)?;
                let binding = (selected.look, selected.body.is_some());
                if let Some(previous) = characters.insert(j, binding) {
                    if previous != binding {
                        return Err(invalid("use one Look and either Face or full references for each Character"));
                    }
                    continue;
                }
                let key = parsed.spelled(&asset.name);
                mentions.push(RouteMention {
                    key: key.clone(),
                    role: role.clone(),
                    kind: "image".into(),
                    asset_type: Some("character".into()),
                    description: (!selected.description.is_empty()).then_some(selected.description),
                });
                if include_images {
                    let mut add = |key: &str, digest: String| -> Result<(), Error> {
                        let path = lock.files.get(&digest).and_then(|file| folder.path(&file.path))
                            .ok_or_else(|| invalid("invalid sheet path"))?;
                        image_key_to_idx.insert(binder::canonical_media_key(key), image_targets.len());
                        image_targets.push((digest, path));
                        Ok(())
                    };
                    add(&key, selected.face)?;
                    if let Some(body) = selected.body {
                        let body_key = format!("@{key} body");
                        add(&body_key, body)?;
                        // CLI reports one authored mention. Auto labels every
                        // image position, including the second view of one actor.
                        if own_asset.is_none() {
                            mentions.push(RouteMention {
                                key: body_key, role, kind: "image".into(),
                                asset_type: Some("character".into()),
                                description: Some("Clothing and build of the person in the previous image.".into()),
                            });
                        }
                    }
                }
                continue;
            }
            if parsed.role.is_face() {
                return Err(Error::new(Kind::Validation, "character_reference", format!("<{inner}> needs a Character with an approved Look.")));
            }
            let found_idx = found_idx.filter(|&j| {
                parsed
                    .version
                    .is_none_or(|number| doc.live_version_files(j, number, lock).is_some())
            });
            let spelled_key = parsed
                .spelled(&graph::name_key(parsed.name))
                .to_ascii_lowercase();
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
                        mentions.push(RouteMention {
                            key,
                            role: role.clone(),
                            // A picture kept of a take is one, whatever its box makes.
                            kind: match parsed.part.and_then(|part| super::kept::picture(doc, lock, stand, j, parsed.version, part)) {
                                Some(_) => "image".to_owned(),
                                None => asset.kind.clone(),
                            },
                            asset_type: asset.asset_type.clone(),
                            description,
                        });
                    }
                    None => {
                        mentions.push(RouteMention {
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
                && (doc.assets[j].kind == "image" || parsed.part.is_some())
            {
                let needs_edit_slot = parsed.is_edit() && edit_image_pos.is_none();
                if let Some((sha, path)) =
                    asset_image_file(folder, doc, lock, stand, j, parsed.version, parsed.part)
                {
                    if is_positional {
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

    Ok((mentions, image_targets, image_key_to_idx))
}

/// Builds `(system_prompt, user_prompt)` for per-asset VLM auto-captioning (`#4408` Phase 3).
fn caption_prompts(name: &str, asset_type: Option<&str>) -> (String, String) {
    let focus = match asset_type
        .map(str::trim)
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("character") => {
            "Focus on the character's physical appearance, hair, face, build, clothing, colors, accessories, and distinctive visual traits. Ignore any plain or studio background."
        }
        Some("prop") => {
            "Focus on the object's shape, materials, colors, surface wear/finish, markings, and distinctive physical details. Ignore any plain or studio background."
        }
        Some("environment") => {
            "Focus on the setting, architecture or landscape, lighting, atmosphere, color palette, and key spatial landmarks."
        }
        _ => {
            "Focus on the main visual subject's appearance, clothing or materials, colors, and distinctive visual traits."
        }
    };
    let system = format!(
        "You write concise, factual visual reference descriptions for generative AI asset libraries.\n\
         Write 1 to 2 concise sentences (under 45 words) describing the visual subject clearly and objectively.\n\
         {focus}\n\
         Do not start with 'This image shows' or 'The image depicts'. Output ONLY the plain description text with no quotes, no bullet points, and no markdown."
    );
    let user = format!("Describe the visual asset `{name}` concisely in 1-2 sentences.");
    (system, user)
}

/// Cleans a raw VLM caption into a single tidy description string suitable for asset storage.
fn clean_caption(raw: &str) -> String {
    let stripped = vlm::strip_think_blocks(raw);
    let trimmed = stripped
        .trim()
        .trim_matches(|c| c == '"' || c == '\'')
        .trim();
    trimmed.split_whitespace().collect::<Vec<_>>().join(" ")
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

    let (sha, _image_path) =
        asset_image_file(&project.folder, &doc, &lock, &stand, i, asked.version, None).ok_or_else(
            || {
                Refusal(Error::new(
                    Kind::Validation,
                    "caption_no_image",
                    format!("{canonical_name} has no image version on this computer to caption."),
                ))
            },
        )?;

    let image = VlmImage::from_sha256(sha);
    let (system, user) = caption_prompts(&canonical_name, asset_type.as_deref());
    let chat_req = ChatRequest {
        system,
        user,
        plain: true,
        images: vec![image],
        max_edge: None,
        max_tokens: CAPTION_MAX_TOKENS,
        temperature: 0.25,
        top_p: None,
        top_k: None,
        presence_penalty: None,
        thinking: false,
        stop: Vec::new(),
        priority: ::api::machine::Priority::Interactive,
        allow_rent: true,
        downloads: Default::default(),
        cancel: Some(project_cancel_signal(&api, &project.root)),
    };

    let raw_caption = vlm::complete_chat(&backend, chat_req)
        .await
        .map_err(Refusal)?;
    let description = clean_caption(&raw_caption);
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

#[derive(Default, Deserialize)]
struct EnhanceAssetRequest {
    /// The box's draft it's for, by its id. None: what the box says itself.
    #[serde(default, skip_deserializing)]
    draft: Option<String>,
    /// Optional mode override (`"qwen4"`, `"official"`, `"off"`); defaults to global Settings.
    #[serde(default)]
    mode: Option<String>,
    /// True for background blur/idle pre-enhancement (it goes to an idle machine alone, and never rents one).
    #[serde(default)]
    speculative: bool,
    /// Asked for by Refresh: written again whatever is saved.
    #[serde(default)]
    force: bool,
    /// The machines it may use. None named: Calcifer picks.
    #[serde(default)]
    on: Vec<::api::calcifer::On>,
    /// Optional semantic reference IDs explicitly pinned via UI "Include" (`locked_include: true`, `cl-1851`).
    /// - `None` (omitted): preserve existing saved pins on this box/model.
    /// - `Some(ids)` (including `Some([])`): replace saved pins with `ids`, enabling toggle-off / unpinning.
    #[serde(default)]
    pinned_references: Option<Vec<String>>,
}

fn resolve_effective_pinned_references(
    existing: &[String],
    requested: Option<&[String]>,
) -> Vec<String> {
    let Some(requested) = requested else {
        return existing.to_vec();
    };
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for raw in requested {
        let trimmed = raw.trim();
        let key = trimmed.to_ascii_lowercase();
        if !trimmed.is_empty() && seen.insert(key) {
            out.push(trimmed.to_owned());
        }
    }
    out
}

pub(super) fn resolve_tool_interface(
    api: &Api,
    tool_id: &str,
) -> Option<(String, String, String, ::api::interface::Interface)> {
    let parsed = ::api::target::Published::parse(tool_id).ok()?;
    let (pkg, title, iface) = if let Some(builtin) = ::api::builtins::find(&parsed.package) {
        (
            builtin.package.to_owned(),
            builtin.spec.title.to_owned(),
            builtin.interface(),
        )
    } else if let Some((_release, iface)) = api.packages.interface_of(&parsed.package) {
        let title = ::api::calcifer::tool::title(&parsed.package, "");
        (parsed.package.clone(), title, iface)
    } else {
        return None;
    };
    let ep_name = parsed
        .function
        // A model: what makes a new one of the kind it's for.
        .or_else(|| ::api::workflow::Workflows::of(&iface).main().map(str::to_owned))
        .or_else(|| iface.callables.first().map(|c| c.name.clone()))?;
    if !iface.callables.iter().any(|c| c.name == ep_name) {
        return None;
    }
    Some((pkg, title, ep_name, iface))
}

/// Asset `i`'s full text for its model, if a render sends it as things stand: it holds (`Doc::enhanced_in_force`), and goes with what rewrites prompts
/// now, by its box's choice or Settings'. Who shows one, reads it or changes it asks this.
pub(super) fn sent<'a>(api: &Api, doc: &'a Doc, i: usize, stand: &[format::Standing]) -> Option<&'a format::EnhancedPrompt> {
    let held = doc.enhanced_in_force(i, stand)?;
    let mut mode = super::rewriter_of(None, &doc.assets[i], &api.machines.prompt_enhancer());
    if mode == EnhancerMode::Official && let Some((package, _, function, interface)) = resolve_tool_interface(api, &doc.target(i)) {
        mode = crate::enhance::effective_enhancer_mode(&mode, &package, Some(&interface), &function);
    }
    held.goes_with(&mode).then_some(held)
}

/// Who wrote the full text that asset `i` has for its model, and whether it's `sent`.
pub(super) fn full_text(api: &Api, doc: &Doc, i: usize, stand: &[format::Standing]) -> Option<FullText> {
    let by = doc.assets[i].shown_enhanced()?.by();
    Some(FullText { model: doc.assets[i].active_model_key()?, by, holds: sent(api, doc, i, stand).is_some() })
}

/// Atomically persists an enhanced prompt into project CRDT state under `enhanced[model_key]`,
/// guarding against overwriting newer prompt edits (`expected_basis`).
pub(super) fn persist_enhanced_prompt(
    folder: &folder::Folder,
    canonical_name: &str,
    model_key: &str,
    expected_basis: Option<&str>,
    entry: format::EnhancedPrompt,
) -> Result<bool, Error> {
    if model_key.trim().is_empty() {
        return Ok(false);
    }
    let name_owned = canonical_name.to_owned();
    let key_owned = model_key.to_owned();
    let expected = expected_basis.map(str::to_owned);
    folder.act(move || {
        let doc = Doc::load(folder)?;
        let lock = folder.lock()?;
        let stand = doc.stand(&lock);
        let Some(idx) = doc.find(&name_owned) else {
            return Ok(false);
        };
        if let Some(ref want) = expected
            && stand[idx].basis.as_deref() != Some(want.as_str())
        {
            return Ok(false);
        }
        let mut map = doc.assets[idx].enhanced.clone();
        map.insert(key_owned, entry);
        folder.edit(|written| {
            written
                .set(
                    &name_owned,
                    &Map::from_iter([(format::ENHANCED.to_owned(), format::enhanced_to_value(&map))]),
                )
                .map(drop)
        })?;
        Ok(true)
    })
}

/// Keeps `full`, box `name`'s prompt in its model's full form, as the assistant wrote it beside `short`: where a rewrite is kept, and sent as one until
/// the box's own words change. Not where somebody has written in the box since: then it's rewritten from what stands there.
pub(super) fn keep_expansion(folder: &folder::Folder, name: &str, short: &str, full: &str) -> Result<bool, Error> {
    folder.act(|| {
        let doc = Doc::load(folder)?;
        let Some(i) = doc.find(name) else { return Ok(false) };
        let asset = &doc.assets[i];
        let (Some(key), Some(basis)) = (asset.active_model_key(), doc.planned_basis(i)) else { return Ok(false) };
        if asset.typed().get("prompt").and_then(Value::as_str).map(str::trim) != Some(short.trim()) {
            return Ok(false);
        }
        let entry = format::EnhancedPrompt { prompt: Some(full.trim().to_owned()), active: true, basis: Some(basis), rewriter: Some(EnhancerMode::Qwen4.to_string()), ..Default::default() };
        let (name, mut all) = (asset.name.clone(), asset.enhanced.clone());
        all.insert(key, entry);
        folder.edit(|written| written.set(&name, &Map::from_iter([(format::ENHANCED.to_owned(), format::enhanced_to_value(&all))])).map(drop))?;
        Ok(true)
    })
}

/// `POST /v1/projects/{id}/assets/{name}/enhance`: compiles Layer 1 canonical prompt JSON,
/// runs memoized Layer 2 enhancement (`Qwen-4` + `PROMPT_GUIDE.md` or model's `Official`
/// enhancer), persists the result + input fingerprint into project CRDT state, and returns it.
pub(super) async fn enhance_asset(
    State(api): State<Arc<Api>>,
    Path((id, name)): Path<(String, String)>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Json<Value>, Refusal> {
    enhance_asked(api, id, name, None, &body?).await
}

/// `POST /v1/projects/{id}/assets/{name}/drafts/{draft}/plan`: the same of one of its drafts, open or not.
pub(super) async fn plan_draft(
    State(api): State<Arc<Api>>,
    Path((id, name, draft)): Path<(String, String, String)>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Json<Value>, Refusal> {
    enhance_asked(api, id, name, Some(draft), &body?).await
}

/// `DELETE` of the same: no longer made.
pub(super) async fn cancel_plan(State(api): State<Arc<Api>>, Path((id, name, draft)): Path<(String, String, String)>) -> Result<StatusCode, Refusal> {
    let project = api.projects.get(&api, &id)?;
    let _access = vault::admit_root(project.folder_root()).await.map_err(Refusal)?;
    project.require_view().map_err(Refusal)?;
    let slots = project.folder.reading_boxes(|written| written.get(&name).map(|held| draft_takes::slots_of(held, Some(&draft)))).map_err(Refusal)?;
    slots.iter().flatten().for_each(|slot| drop(api.enhancer.cancel_box(&project.id, slot)));
    Ok(StatusCode::NO_CONTENT)
}

/// Draft `draft` of box `name` was written: its plan is made on a machine that's ready, before anybody renders it. A render meanwhile waits for this one.
pub(super) fn plan_ahead(api: &Arc<Api>, project: &super::Project, name: &str, draft: &str) {
    let asked = EnhanceAssetRequest { draft: Some(draft.to_owned()), speculative: true, ..Default::default() };
    match crate::private_io::of_path(&project.folder.dir) {
        Ok(scope) => drop(tokio::spawn(crate::private_io::context(scope, Box::pin(enhance(api.clone(), project.id.clone(), name.to_owned(), asked))))),
        Err(error) => tracing::warn!(code = %error.code, "a draft's plan is made at its render"),
    }
}

async fn enhance_asked(api: Arc<Api>, id: String, name: String, draft: Option<String>, raw_body: &Bytes) -> Result<Json<Value>, Refusal> {
    let asked: EnhanceAssetRequest = if raw_body.iter().all(u8::is_ascii_whitespace) {
        EnhanceAssetRequest::default()
    } else {
        parse(raw_body)?
    };
    let asked = EnhanceAssetRequest { draft, ..asked };
    if !asked.speculative {
        let project = api.projects.get(&api, &id)?;
        let _asked = api.projects.track_submit(&api, &project.root);
        return Box::pin(enhance(api, id, name, asked)).await.map(Json);
    }
    ahead(api, id, name, asked).await.unwrap_or_else(|error| Err(Refusal(super::unfinished(&error, "enhance")))).map(Json)
}

/// A rewrite made ahead is Calcifer's own: whoever asked for it only listens, and it keeps its place in line once they have gone on to
/// another box or closed the page. New words, another tool, a Cancel, the box's end or the project's lock end it.
fn ahead(api: Arc<Api>, id: String, name: String, asked: EnhanceAssetRequest) -> tokio::task::JoinHandle<Result<Value, Refusal>> {
    tokio::spawn(crate::private_io::context(crate::private_io::current(), Box::pin(enhance(api, id, name, asked))))
}

/// Box `name` was changed, but not its words: a rewrite it has waiting (`draft_takes::slot`) is asked for as the box is now. The same one keeps its place.
pub(super) fn follow(api: &Arc<Api>, project: &super::Project, name: &str, slot: &str) {
    let Some(was) = api.enhancer.ahead(&project.id, slot) else { return };
    let asking = ahead(api.clone(), project.id.clone(), name.to_owned(), EnhanceAssetRequest { speculative: true, ..Default::default() });
    let (api, project, slot) = (api.clone(), project.id.clone(), slot.to_owned());
    tokio::spawn(async move {
        let answer = asking.await;
        // It needs none any more, or can't have one: the old one's words are no longer the box's.
        let goes_on = matches!(&answer, Ok(Ok(said)) if matches!(said["status"].as_str(), Some("enhanced" | "superseded" | "canceled")));
        if !goes_on && api.enhancer.ahead(&project, &slot) == Some(was) {
            api.enhancer.cancel_box(&project, &slot);
        }
    });
}

async fn enhance(api: Arc<Api>, id: String, name: String, asked: EnhanceAssetRequest) -> Result<Value, Refusal> {
    let project = api.projects.get(&api, &id)?;
    let prepared = {
        let _access = vault::admit_root(project.folder_root())
            .await
            .map_err(Refusal)?;
        project.require_view().map_err(Refusal)?;

        // Only the draft itself is read: its words, settings and what they mention.
        let mut written = project.folder.written().map_err(Refusal)?;
        // What the box says is its open draft's.
        let draft = asked.draft.clone().or_else(|| written.get(&name).and_then(draft_takes::open_of).cloned());
        let slot = written.get(&name).map(|held| draft_takes::slot(held, draft.as_deref()));
        let drafted = match &draft {
            Some(draft) => Some(draft_takes::ask(&mut written, std::slice::from_ref(&name), draft).map_err(Refusal)?),
            None => None,
        };
        let doc = Doc::asked(&project.folder, &written).map_err(Refusal)?;
        let lock = project.folder.lock().map_err(Refusal)?;
        let stand = doc.stand(&lock);

        let i = doc.find(&name).ok_or_else(|| {
            Refusal(Error::new(
                Kind::NotFound,
                "asset_unknown",
                format!("There's no box called {name} in this project."),
            ))
        })?;
        let asset = &doc.assets[i];
        let canonical_name = asset.name.clone();
        let box_id = match slot {
            Some(slot) => slot,
            None => super::unseen::key_of(&asset.id, &asset.name),
        };

        let mode = asked
            .mode
            .as_deref()
            .and_then(EnhancerMode::parse_lenient)
            .or_else(|| asset.rewriter.as_deref().and_then(EnhancerMode::parse_lenient))
            .unwrap_or_else(|| api.machines.prompt_enhancer());
        if mode == EnhancerMode::Off {
            return Ok(json!({ "status": "off" }));
        }

        let Some(tool_id) = asset.tool.as_deref().filter(|t| !t.trim().is_empty()) else {
            return Ok(json!({ "status": "skipped", "note": "No tool selected on this box." }));
        };
        if ::api::calcifer::tool::is_auto(tool_id)
            || tool_id == ::api::calcifer::tool::EDIT
            || asset.kind == format::TEXT
        {
            return Ok(json!({ "status": "off" }));
        }
        if let Some(refused) = asset.refusal() {
            return Ok(json!({ "status": "skipped", "note": refused.into_message() }));
        }
        let Some((package, title, entrypoint, iface)) =
            resolve_tool_interface(&api, tool_id)
        else {
            return Ok(json!({
                "status": "skipped",
                "note": format!("Tool schema for {tool_id} is not available locally.")
            }));
        };
        let callable = iface
            .callables
            .iter()
            .find(|c| c.name == entrypoint)
            .expect("resolved entrypoint exists on interface");

        let model_key = asset
            .active_model_key()
            .unwrap_or_else(|| format::model_key(tool_id, asset.made.get("models")));
        let current_basis = stand[i].basis.clone();
        let effective_mode =
            crate::enhance::effective_enhancer_mode(&mode, &package, Some(&iface), &entrypoint);
        let fields = doc.inputs_for(i, callable);
        let explicit_fields = ::api::param_inference::collect_explicit_fields(&fields);

        let existing_pinned: Vec<String> = asset
            .enhanced
            .get(&model_key)
            .map(|ep| ep.pinned_references.clone())
            .unwrap_or_default();
        let effective_pinned = resolve_effective_pinned_references(
            &existing_pinned,
            asked.pinned_references.as_deref(),
        );
        let pins_changed = effective_pinned != existing_pinned;

        if !asked.force
            && !pins_changed
            && let Some(existing) = doc.enhanced_in_force(i, &stand)
            && existing.goes_with(&effective_mode)
            && ::api::param_inference::still_fits(callable, existing.inferred_params.keys(), &explicit_fields)
        {
            let mut reply = json!({
                "status": "cached",
                "model_key": model_key,
                "prompt": existing.prompt_non_empty().unwrap_or_default(),
                "rewriter": existing.rewriter,
                "rewriter_label": existing.rewriter_label,
                "reused": true,
                "timing_ms": 0,
            });
            if !existing.inferred_params.is_empty() {
                reply["inferred_params"] = json!(existing.inferred_params);
            }
            if !existing.selected_references.is_empty() {
                reply["selected_references"] = json!(existing.selected_references);
            }
            if !existing.omitted_references.is_empty() {
                reply["omitted_references"] = json!(existing.omitted_references);
            }
            if !existing.pinned_references.is_empty() {
                reply["pinned_references"] = json!(existing.pinned_references);
            }
            return Ok(reply);
        }

        let reserved = callable
            .tool
            .as_ref()
            .map(|t| t.reserved.clone())
            .unwrap_or_default();
        let gone = BTreeSet::new();
        let call = binder::Call {
            name: &canonical_name,
            tool: tool_id,
            package: &package,
            title: &title,
            callable,
            fields: &fields,
            reserved: &reserved,
            doc: &doc,
            own: Some(i),
            lock: &lock,
            stand: &stand,
            gone: &gone,
            pickup: None,
            inline: &[],
            enhanced: None,
        };
        let (bundle, canonical) = match compile_project_bundle(&call, &effective_pinned) {
            Ok(Some(compiled)) => compiled,
            Ok(None) => return Ok(json!({ "status": "skipped", "note": "Write a prompt first." })),
            // Its box says that already.
            Err(refused) if refused.code == binder::BROKEN => return Ok(json!({ "status": "skipped", "note": refused.into_message() })),
            Err(refused) => return Err(Refusal(refused)),
        };

        let made = asset.made.clone();
        (
            canonical_name,
            box_id,
            mode,
            package,
            entrypoint,
            iface,
            model_key,
            current_basis,
            bundle,
            canonical,
            effective_pinned,
            pins_changed,
            made,
            fields,
            explicit_fields,
            drafted,
        )
    };
    let (
        canonical_name,
        box_id,
        mode,
        package,
        entrypoint,
        iface,
        model_key,
        current_basis,
        bundle,
        canonical,
        effective_pinned,
        pins_changed,
        made,
        fields,
        explicit_fields,
        drafted,
    ) = prepared;
    let callable = iface
        .callables
        .iter()
        .find(|c| c.name == entrypoint)
        .expect("resolved entrypoint exists on interface");

    let hub = api.machines.hubs.default_origin();
    let cancel = Some(project_cancel_signal(&api, &project.root));

    let prompt = PromptFor {
        package: &package,
        entrypoint: &entrypoint,
        model_target: &model_key,
        callable,
        interface: Some(&iface),
        made: &made,
        canonical: &canonical,
        bundle: Some(&bundle),
        pinned_references: &effective_pinned,
        explicit_inputs: &fields,
        explicit_fields: Some(&explicit_fields),
        mode,
    };
    let Some(rewriting) = prompt.rewriting() else {
        return Ok(json!({ "status": "off" }));
    };
    let rewriting = if asked.force { rewriting.anew() } else { rewriting };
    let cache_key = rewriting.cache_key().to_owned();

    let (outcome, _speculative_guard) = if asked.speculative {
        let mut speculative_on: Vec<::api::calcifer::On> = asked
            .on
            .iter()
            .filter(|on| !matches!(on, ::api::calcifer::On::New(_)))
            .cloned()
            .collect();
        if speculative_on.contains(&::api::calcifer::On::Any) {
            speculative_on.clear();
        }
        let candidates = crate::placement::candidates(
            &api,
            &crate::placement::Work::named(Some(&project.id), &speculative_on),
        )
        .map_err(Refusal)?;
        let ready_machines: Vec<&str> = candidates
            .machines
            .iter()
            .filter_map(|on| match on {
                ::api::calcifer::On::Machine(name) if api.machines.ready(name) => Some(name.as_str()),
                _ => None,
            })
            .collect();
        if ready_machines.is_empty() {
            return Ok(json!({
                "status": "skipped",
                "model_key": model_key,
                "note": "No ready GPU machine is available; prompt enhancement will run when you press Render.",
            }));
        }
        let initial_phase = if ready_machines.iter().any(|name| api.machines.idle(name)) {
            crate::enhance::SpeculativePhase::Enhancing
        } else {
            crate::enhance::SpeculativePhase::Queued
        };
        let project_dir = project.folder.dir.clone();
        let on_change: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
            crate::events::project_settled(&project_dir);
        });
        let mut claim = api.enhancer.begin_speculative(
            &project.id,
            &box_id,
            cache_key,
            initial_phase,
            rewriting.label.clone(),
            model_key.clone(),
            Some(on_change),
        );
        // Wait until either an already-running waiter for this exact slot enters `in_flight`
        // (so we coalesce without blocking on its held turn) OR we acquire the box turn after
        // any superseded run finishes canceling — closing the coalesced turn-skip race (`cl-1855`).
        let turn = tokio::select! {
            biased;
            _ = claim.cancel_rx.wait_for(|canceled| *canceled) => {
                return Ok(json!({ "status": "superseded", "model_key": model_key }));
            }
            Ok(_) = claim.entered_rx.wait_for(|entered| *entered) => None,
            guard = claim.turn.clone().lock_owned() => Some(Arc::new(guard)),
        };
        if *claim.cancel_rx.borrow() {
            return Ok(json!({ "status": "superseded", "model_key": model_key }));
        }
        let phase_enhancer = api.enhancer.clone();
        let phase_project = project.id.clone();
        let phase_box = box_id.clone();
        let phase_gen = claim.generation;
        let phase_cb: crate::enhance::PhaseCallback = Arc::new(move |next_phase, machine| {
            phase_enhancer.update_speculative_phase(
                &phase_project,
                &phase_box,
                phase_gen,
                next_phase,
                machine,
            );
        });
        let place = Place {
            project: Some(project.id.clone()),
            on: asked.on,
            hub,
            priority: ::api::machine::Priority::Batch,
            queue_when_busy: true,
            cancel,
            turn,
            phase: Some(phase_cb),
            box_label: Some(crate::enhance::BoxLabel {
                box_id: box_id.clone(),
                box_name: canonical_name.clone(),
                generation: Some(claim.generation),
            }),
            ..Default::default()
        };
        let outcome = tokio::select! {
            biased;
            _ = claim.cancel_rx.wait_for(|canceled| *canceled) => {
                return Ok(json!({ "status": "superseded", "model_key": model_key }));
            }
            outcome = Box::pin(api.enhancer.rewritten(&api, rewriting, place, pins_changed, false)) => {
                outcome.map_err(Refusal)?
            }
        };
        (outcome, Some(claim.guard))
    } else {
        api.enhancer.cancel_box_if_different(&project.id, &box_id, &cache_key);
        let phase_enhancer = api.enhancer.clone();
        let phase_project = project.id.clone();
        let phase_box = box_id.clone();
        let phase_key = cache_key.clone();
        let phase_cb: crate::enhance::PhaseCallback = Arc::new(move |next_phase, machine| {
            phase_enhancer.update_speculative_phase_for_key(
                &phase_project,
                &phase_box,
                &phase_key,
                next_phase,
                machine,
            );
        });
        let place = Place {
            project: Some(project.id.clone()),
            on: asked.on,
            hub,
            priority: ::api::machine::Priority::Interactive,
            cancel,
            phase: Some(phase_cb),
            box_label: Some(crate::enhance::BoxLabel {
                box_id: box_id.clone(),
                box_name: canonical_name.clone(),
                generation: None,
            }),
            ..Default::default()
        };
        let outcome = Box::pin(api.enhancer.rewritten(&api, rewriting, place, asked.force || pins_changed, false))
            .await
            .map_err(Refusal)?;
        (outcome, None)
    };

    match outcome {
        EnhanceOutcome::Off => Ok(json!({ "status": "off" })),
        EnhanceOutcome::Canceled { .. } => Ok(json!({
            "status": "canceled",
            "model_key": model_key,
        })),
        EnhanceOutcome::Skipped { note, .. } => Ok(json!({
            "status": "skipped",
            "model_key": model_key,
            "note": note,
        })),
        EnhanceOutcome::Unwritten(error) => Ok(json!({
            "status": "skipped",
            "model_key": model_key,
            "note": format!("{} {}", error.message, error.remedy.as_deref().unwrap_or_default()),
        })),
        EnhanceOutcome::Enhanced(res) => {
            if let Ok(_access) = vault::admit_root(project.folder_root()).await {
                let entry = res.to_crdt_entry(current_basis.clone());
                let _ = match &drafted {
                    Some(drafted) => draft_takes::keep_rewrite(&project.folder, &canonical_name, drafted, &model_key, current_basis.as_deref(), entry),
                    None => persist_enhanced_prompt(
                        &project.folder,
                        &canonical_name,
                        &model_key,
                        current_basis.as_deref(),
                        entry,
                    ),
                };
            }
            let mut reply = json!({
                "status": "enhanced",
                "model_key": model_key,
                "prompt": res.prompt,
                "rewriter": res.rewriter,
                "rewriter_label": res.rewriter_label,
                "reused": res.reused,
                "timing_ms": res.timing_ms,
            });
            if !res.params.is_empty() {
                reply["inferred_params"] = json!(res.params);
            }
            if !res.selected_references.is_empty() {
                reply["selected_references"] = json!(res.selected_references);
            }
            if !res.omitted_references.is_empty() {
                reply["omitted_references"] = json!(res.omitted_references);
            }
            if !res.pinned_references.is_empty() {
                reply["pinned_references"] = json!(res.pinned_references);
            }
            Ok(reply)
        }
    }
}

/// `DELETE /v1/projects/{id}/assets/{name}/enhance`: cancels any active queued or running
/// speculative prompt enhancement for this box (`cl-1855`).
pub(super) async fn cancel_enhance_asset(
    State(api): State<Arc<Api>>,
    Path((id, name)): Path<(String, String)>,
) -> Result<StatusCode, Refusal> {
    let project = api.projects.get(&api, &id)?;
    let _access = vault::admit_root(project.folder_root())
        .await
        .map_err(Refusal)?;
    project.require_view().map_err(Refusal)?;
    let slots = project.folder.reading_boxes(|written| written.get(&name).map(|held| draft_takes::slots_of(held, None))).map_err(Refusal)?;
    slots.iter().flatten().for_each(|slot| drop(api.enhancer.cancel_box(&project.id, slot)));
    Ok(StatusCode::NO_CONTENT)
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

/// Extracts a box's Original prompt text from its canonical `prompt` input.
pub(super) fn original_prompt_of(inputs: &Map<String, Value>) -> Option<String> {
    inputs
        .get(format::PROMPT)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

/// Extracts non-prompt user-set node parameters (`aspect_ratio`, `megapixels`, `duration`,
/// `seed`, etc.) so the Auto router preserves user intent.
pub(super) fn user_params_of(inputs: &Map<String, Value>) -> Map<String, Value> {
    inputs
        .iter()
        .filter(|(k, v)| !v.is_null() && !matches!(k.as_str(), "prompt" | "negative_prompt"))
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

    const EDIT: &str = "minimax-h3/edit";
    const ASKED: &str = "Match the action with <Man>.";

    /// Puts the picture Man and the videos Turn and Walk in `lock`, each with its file in `dir`.
    fn film(dir: &FsPath, lock: &mut Lock) {
        std::fs::create_dir_all(dir.join(folder::FILES)).unwrap();
        for (name, kind, digit, ext) in [("Man", "image", "1", "png"), ("Turn", "video", "2", "mp4"), ("Walk", "video", "3", "mp4")] {
            let (sha, path) = (format!("sha256:{}", digit.repeat(64)), format!("{}/{}.{ext}", folder::FILES, digit.repeat(64)));
            std::fs::write(dir.join(&path), b"sample").unwrap();
            lock.files.insert(sha.clone(), File { sha256: sha.clone(), path, here: true, ..Default::default() });
            lock.asset_mut(name, kind).versions.push(Version { number: 1, files: Files::from([(kind.into(), sha)]), ..Default::default() });
        }
    }

    /// The rewriter is told which clip an edit follows, the part of it, and what to do with it: a change of any is another rewrite, both
    /// in the project and in memory.
    #[test]
    fn motion_guide_real_edit_binding() {
        let dir = tempfile::tempdir().unwrap();
        let folder = Folder::at(dir.path());
        let mut lock = Lock::default();
        film(dir.path(), &mut lock);
        let media = [("Man", "image"), ("Turn", "video"), ("Walk", "video")];
        let builtin = ::api::builtins::find("minimax-h3").unwrap();
        let interface = builtin.interface();
        let callable = interface.callables.iter().find(|callable| callable.name == "edit").unwrap();
        let ask = |fields: Value| {
            let mut boxes: Vec<Boxed> = media.iter()
                .map(|(name, kind)| Boxed { id: (*name).into(), name: (*name).into(), fields: vec![("node_kind".into(), json!(kind))], at: None })
                .collect();
            let shot = json!({"node_kind": "video", "tool": EDIT}).as_object().unwrap().clone().into_iter().chain(fields.as_object().unwrap().clone());
            boxes.push(Boxed { id: "shot".into(), name: "Shot".into(), fields: shot.collect(), at: None });
            let doc = Doc::of(&folder, &Written { head: vec![], boxes }, &lock).unwrap();
            let stand = doc.stand(&lock);
            let fields = doc.inputs_of(3);
            let call = binder::Call {
                name: "Shot", tool: EDIT, package: builtin.package, title: builtin.spec.title, callable, fields: &fields, reserved: &[],
                doc: &doc, own: Some(3), lock: &lock, stand: &stand, gone: &BTreeSet::new(), pickup: None, inline: &[], enhanced: None,
            };
            let (bundle, sent) = compile_project_bundle(&call, &[]).unwrap().unwrap();
            let asked = crate::enhance::build_bundle_enhancer_input(&bundle, "qwen4", EDIT, None, None, vec![], &[]);
            let shown = bundle.edit_mode.as_deref().is_some_and(|edit| ["motion_transfer", "previs"].contains(&edit)).then(|| bundle.available_assets[0].asset.clone());
            assert_eq!(asked.get("clip").and_then(Value::as_str), shown.as_deref(), "the clip, and its part behind the digest");
            let key = sent.cache_key(EDIT, &EnhancerMode::Qwen4, "same");
            (stand[3].basis.clone().unwrap(), key, serde_json::to_value(&sent).unwrap())
        };
        let guided = |plate: &str, mode: &str| ask(json!({"prompt": ASKED, "plate": plate, "edit": mode}));

        let first = guided("<Turn>", "motion_transfer");
        assert_eq!(first, guided("<Turn>", "motion_transfer"));
        assert_eq!(first.2["edit_mode"], "motion_transfer");
        let clip = format!("sha256:{}", "2".repeat(64));
        assert_eq!(first.2["media"][0], json!({"slot": 1, "role": "edit", "kind": "video", "label": "", "asset": clip}));
        assert_eq!(first.2["media"][1]["slot"], 2);
        assert_eq!((&first.2["media"][1]["kind"], &first.2["media"][1]["asset"]), (&json!("image"), &json!(format!("sha256:{}", "1".repeat(64)))));

        let trimmed = guided("<Turn:48-120>", "motion_transfer");
        assert_eq!(trimmed.2["edit_mode"], "motion_transfer");
        assert_eq!(trimmed.2["media"][0], json!({"slot": 1, "role": "edit", "kind": "video", "label": "", "asset": format!("{clip} frames 48-120")}));

        let in_words = |mode: &str| ask(json!({"prompt": format!("<Edit:Turn> {ASKED}"), "edit": mode}));
        let legacy = ask(json!({"prompt": format!("<plate:Turn> {ASKED}"), "edit": "motion_transfer"}));
        assert_eq!(in_words("motion_transfer").2, legacy.2);
        let all = [
            ("whole", first),
            ("another clip", guided("<Walk>", "motion_transfer")),
            ("another mode", guided("<Turn>", "character_swap")),
            ("a rough clip", guided("<Turn>", "previs")),
            ("trimmed", trimmed),
            ("trimmed, another mode", guided("<Turn:48-120>", "character_swap")),
            ("trimmed elsewhere", guided("<Turn:0-48>", "motion_transfer")),
            ("another clip trimmed", guided("<Walk:48-120>", "motion_transfer")),
        ];
        for (at, (one, a)) in all.iter().enumerate() {
            for (other, b) in &all[at + 1..] {
                assert_ne!(a.0, b.0, "one saved rewrite for {one} and {other}");
                assert_ne!(a.1, b.1, "one remembered rewrite for {one} and {other}");
            }
        }
        let (motion, swap) = (in_words("motion_transfer"), in_words("character_swap"));
        assert_ne!(motion.0, swap.0, "a plate its prompt names");
        assert_ne!(motion.1, swap.1, "a plate its prompt names");
    }

    /// A box's LoRA for one kind of edit asks for that kind, so the rewriter isn't asked for another, and the page names that kind's model.
    #[tokio::test]
    async fn a_boxs_lora_for_one_kind_of_edit_asks_for_that_kind() {
        let (dir, home) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let api = super::super::migrate_tests::build_test_api(home.path());
        let package = Arc::new(super::super::host::Host::new(&api).foreseen("", EDIT, dir.path(), &[]).await.unwrap());
        let heard = super::super::HeardPackage { name: package.name.clone(), title: package.title(), tags: package.reserved(), makes: true, callable: package.callable("edit"), local: false, package };
        let known = std::collections::HashMap::from([(EDIT.to_owned(), heard)]);
        let interface = ::api::builtins::find("minimax-h3").unwrap().interface();
        let callable = interface.callables.iter().find(|callable| callable.name == "edit").unwrap();
        let default = |slot: &str| callable.models.iter().find(|own| own.param == slot).unwrap().default.clone().unwrap();
        let lora = json!({"head_swap": {"lora": [{"ref": "author/look@1.0", "strength": 0.7}]}});
        for (fields, kind) in [
            (json!({"models": lora}), Some("head_swap")),
            (json!({"models": lora, "edit": "style_transfer"}), Some("style_transfer")),
            (json!({"models": {"head_swap": {"ref": "author/look@1.0"}}}), Some("head_swap")),
            (json!({"models": {"head_swap": {"ref": default("head_swap"), "lora": []}}}), None),
            (json!({"models": {"head_swap": {"ref": default("head_swap").split('@').next()}}}), None),
            (json!({"models": {"head_swap": {"ref": default("head_swap")}, "vfx_edit": {"lora": [{"ref": default("vfx_edit"), "strength": 0}]}}}), Some("vfx_edit")),
            (json!({"models": {"head_swap": {"ref": "author/look@1.0"}, "vfx_edit": {"ref": "author/glow@1.0"}}}), None),
            (json!({}), None),
        ] {
            let shot = json!({"node_kind": "video", "tool": EDIT, "prompt": ASKED}).as_object().unwrap().clone().into_iter().chain(fields.as_object().unwrap().clone());
            let boxes = vec![Boxed { id: "shot".into(), name: "Shot".into(), fields: shot.collect(), at: None }];
            let (folder, lock) = (Folder::at(dir.path()), Lock::default());
            let doc = Doc::of(&folder, &Written { head: vec![], boxes }, &lock).unwrap();
            let sent = doc.inputs_for(0, callable);
            assert_eq!(sent.get("edit").and_then(Value::as_str), kind, "{fields}");
            let asked = ::api::param_inference::collect_inferable_params(callable, &sent, &::api::param_inference::collect_explicit_fields(&sent));
            assert_eq!(asked.iter().any(|field| field.name == "edit"), kind.is_none(), "{fields}");
            let shown = super::super::chosen_of(&super::super::Reading { doc: &doc, folder: &folder, lock: &lock, stand: &doc.stand(&lock), known: &known }, 0).unwrap();
            let kinds: Vec<_> = shown.iter().map(|chosen| chosen.slot.as_str()).filter(|slot| slot.ends_with("_swap") || slot.ends_with("_transfer") || *slot == "vfx_edit").collect();
            assert_eq!(kinds, kind.into_iter().collect::<Vec<_>>(), "none while the kind is open: {fields}");
        }
    }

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

        let (mentions, images) = collect_rewrite_context(
            &folder,
            &doc,
            &lock,
            &stand,
            "Change <edit:hero>'s cloak beside <coast> and <uncreated>",
            true,
        ).unwrap();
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

        let (_mentions_ref, images_ref) = collect_rewrite_context(
            &folder,
            &doc,
            &lock,
            &stand,
            "<hero> runs along <coast>",
            true,
        ).unwrap();
        assert_eq!(images_ref[0].0, hero_sha);
        assert_eq!(images_ref[1].0, coast_sha);

        let (span_mentions, _) = collect_rewrite_context(
            &folder,
            &doc,
            &lock,
            &stand,
            "Cut from <clip:0-48> into <clip:48-96> and repeat <clip:0-48>",
            false,
        ).unwrap();
        assert_eq!(span_mentions.len(), 2);
        assert_eq!(span_mentions[0].key, "clip:0-48");
        assert_eq!(span_mentions[1].key, "clip:48-96");

        let (_mentions_promoted, images_promoted) = collect_rewrite_context(
            &folder,
            &doc,
            &lock,
            &stand,
            "Place <hero> on <edit:coast>",
            true,
        ).unwrap();
        assert_eq!(images_promoted.len(), 2);
        assert_eq!(images_promoted[0].0, coast_sha);
        assert_eq!(images_promoted[1].0, hero_sha);

        let (same_asset_mentions, same_asset_images) = collect_rewrite_context(
            &folder,
            &doc,
            &lock,
            &stand,
            "Beside <coast>, use <hero> and repaint <edit:hero>'s cloak",
            true,
        ).unwrap();
        assert_eq!(same_asset_mentions.len(), 2);
        assert_eq!(same_asset_mentions[0].key, "coast");
        assert_eq!(same_asset_mentions[0].role, "reference");
        assert_eq!(same_asset_mentions[1].key, "hero");
        assert_eq!(same_asset_mentions[1].role, "edit");
        assert_eq!(same_asset_images.len(), 2);
        assert_eq!(same_asset_images[0].0, hero_sha);
        assert_eq!(same_asset_images[1].0, coast_sha);

        let (same_uncleaned_mentions, same_uncleaned_images) = collect_rewrite_context(
            &folder,
            &doc,
            &lock,
            &stand,
            "<hero> stands on <coast>; darken the sky in <edit:coast>",
            true,
        ).unwrap();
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
        ).unwrap();
        assert_eq!(mentions.len(), 6);
        assert_eq!(images.len(), 6, "5th and 6th reference images must not be dropped");
        let got_shas: Vec<String> = images.into_iter().map(|(sha, _)| sha).collect();
        assert_eq!(got_shas, expected_shas);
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

        let (mentions, images, slots) = collect_context_from_prompts(
            &folder,
            &doc,
            &lock,
            &stand,
            None,
            &["Combine <hero> and <hero_copy> beside <cat>"],
            &[],
            true,
        ).unwrap();
        assert_eq!(mentions.len(), 3);
        assert_eq!(images.len(), 3);
        assert_eq!(slots.get("hero"), Some(&0));
        assert_eq!(slots.get("hero copy"), Some(&1));
        assert_eq!(slots.get("cat"), Some(&2));

        let (_v_mentions, v_images, v_slots) = collect_context_from_prompts(
            &folder,
            &doc,
            &lock,
            &stand,
            None,
            &["Compare <hero> with <hero.1> next to <cat>"],
            &[],
            true,
        ).unwrap();
        assert_eq!(v_images.len(), 3);
        assert_eq!(v_slots.get("hero"), Some(&0));
        assert_eq!(v_slots.get("hero.1"), Some(&1));
        assert_eq!(v_slots.get("cat"), Some(&2));

        let (_r_mentions, r_images, r_slots) = collect_context_from_prompts(
            &folder,
            &doc,
            &lock,
            &stand,
            None,
            &["Show <hero> beside <cat> and zoom on <hero>"],
            &[],
            true,
        ).unwrap();
        assert_eq!(r_images.len(), 2);
        assert_eq!(r_slots.get("hero"), Some(&0));
        assert_eq!(r_slots.get("cat"), Some(&1));

        let (_e_mentions, e_images, e_slots) = collect_context_from_prompts(
            &folder,
            &doc,
            &lock,
            &stand,
            None,
            &["Put <hero> onto <edit:hero_copy> beside <cat>"],
            &[],
            true,
        ).unwrap();
        assert_eq!(e_images.len(), 3);
        assert_eq!(e_slots.get("hero copy"), Some(&0));
        assert_eq!(e_slots.get("hero"), Some(&1));
        assert_eq!(e_slots.get("cat"), Some(&2));
    }

    #[test]
    fn layer1_compiles_cozy_edit_and_reference_mentions_into_canonical_json_with_promoted_slot1() {
        let dir = tempfile::tempdir().unwrap();
        let files_dir = dir.path().join(folder::FILES);
        std::fs::create_dir_all(&files_dir).unwrap();
        let png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR";

        let photo_hex = "1".repeat(64);
        let ref1_hex = "2".repeat(64);
        let ref2_hex = "3".repeat(64);
        let photo_sha = format!("sha256:{photo_hex}");
        let ref1_sha = format!("sha256:{ref1_hex}");
        let ref2_sha = format!("sha256:{ref2_hex}");

        let mut lock = Lock::default();
        for (name, sha, hex) in [
            ("Photo", &photo_sha, &photo_hex),
            ("Ref1", &ref1_sha, &ref1_hex),
            ("Ref2", &ref2_sha, &ref2_hex),
        ] {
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
            lock.asset_mut(name, "image").versions.push(Version {
                number: 1,
                files: Files::from([("image".to_owned(), sha.clone())]),
                ..Default::default()
            });
        }

        let make_written = |tool: &str, prompt: &str| Written {
            head: vec![],
            boxes: vec![
                Boxed {
                    id: "photo-id".into(),
                    name: "Photo".into(),
                    fields: vec![("node_kind".into(), json!("image"))],
                    at: None,
                },
                Boxed {
                    id: "ref1-id".into(),
                    name: "Ref1".into(),
                    fields: vec![("node_kind".into(), json!("image"))],
                    at: None,
                },
                Boxed {
                    id: "ref2-id".into(),
                    name: "Ref2".into(),
                    fields: vec![("node_kind".into(), json!("image"))],
                    at: None,
                },
                Boxed {
                    id: "shot-id".into(),
                    name: "Shot".into(),
                    fields: vec![
                        ("node_kind".into(), json!("image")),
                        ("tool".into(), json!(tool)),
                        ("prompt".into(), json!(prompt)),
                    ],
                    at: None,
                },
            ],
        };

        // 1. MiniMax-H3-Image: `<Edit:Photo> swap person-1 with <Ref1> and person-2 with <Ref2>`
        let folder = Folder::at(dir.path());
        let written = make_written(
            "minimax-h3-image/generate",
            "<Edit:Photo> swap person-1 with <Ref1> and person-2 with <Ref2>",
        );
        let doc = Doc::of(&folder, &written, &lock).unwrap();
        let stand = doc.stand(&lock);
        let builtin = ::api::builtins::find("minimax-h3-image").unwrap();
        let iface = builtin.interface();
        let callable = iface.callables.iter().find(|c| c.name == "generate").unwrap();
        let fields = doc.inputs_of(3);
        let gone = BTreeSet::new();
        let call = binder::Call {
            name: "Shot",
            tool: "minimax-h3-image/generate",
            package: builtin.package,
            title: builtin.spec.title,
            callable,
            fields: &fields,
            reserved: &[],
            doc: &doc,
            own: Some(3),
            lock: &lock,
            stand: &stand,
            gone: &gone,
            pickup: None,
            inline: &[],
            enhanced: None,
        };
        let (bundle, compiled) = compile_project_bundle(&call, &[]).unwrap().unwrap();
        assert_eq!(
            bundle.human_prompt,
            "<Edit:Photo> swap person-1 with <Ref1> and person-2 with <Ref2>"
        );
        assert_eq!(bundle.available_assets.len(), 3);
        assert_eq!(bundle.available_assets[0].id, "Photo");
        assert!(bundle.available_assets[0].locked_edit);
        assert_eq!(
            compiled.prompt,
            "<Picture 1> swap person-1 with <Picture 2> and person-2 with <Picture 3>"
        );
        assert_eq!(compiled.media.len(), 3);
        assert_eq!(compiled.media[0].slot, 1);
        assert_eq!(compiled.media[0].role, "edit");
        assert_eq!(compiled.media[0].kind, "image");
        assert_eq!(compiled.media[0].label, "<Picture 1>");
        assert_eq!(compiled.media[0].asset, photo_sha);
        assert_eq!(compiled.media[1].slot, 2);
        assert_eq!(compiled.media[1].role, "reference");
        assert_eq!(compiled.media[1].label, "<Picture 2>");
        assert_eq!(compiled.media[1].asset, ref1_sha);
        assert_eq!(compiled.media[2].slot, 3);
        assert_eq!(compiled.media[2].role, "reference");
        assert_eq!(compiled.media[2].label, "<Picture 3>");
        assert_eq!(compiled.media[2].asset, ref2_sha);

        // 2. Out-of-order edit promotion on Qwen-Image 2.1 (`<image{n}>` labels):
        let written_qwen = make_written(
            "qwen-image-2/generate",
            "Swap <Ref1> and <Ref2> into <Edit:Photo>",
        );
        let doc_qwen = Doc::of(&folder, &written_qwen, &lock).unwrap();
        let stand_qwen = doc_qwen.stand(&lock);
        let qwen = ::api::builtins::find("qwen-image-2").unwrap();
        let qwen_iface = qwen.interface();
        let qwen_callable = qwen_iface
            .callables
            .iter()
            .find(|c| c.name == "generate")
            .unwrap();
        let qwen_fields = doc_qwen.inputs_of(3);
        let qwen_call = binder::Call {
            name: "Shot",
            tool: "qwen-image-2/generate",
            package: qwen.package,
            title: qwen.spec.title,
            callable: qwen_callable,
            fields: &qwen_fields,
            reserved: &[],
            doc: &doc_qwen,
            own: Some(3),
            lock: &lock,
            stand: &stand_qwen,
            gone: &gone,
            pickup: None,
            inline: &[],
            enhanced: None,
        };
        let (bundle_qwen, compiled_qwen) = compile_project_bundle(&qwen_call, &[]).unwrap().unwrap();
        assert_eq!(bundle_qwen.human_prompt, "Swap <Ref1> and <Ref2> into <Edit:Photo>");
        assert_eq!(bundle_qwen.available_assets[0].id, "Photo");
        assert!(bundle_qwen.available_assets[0].locked_edit);
        assert_eq!(compiled_qwen.prompt, "Swap <image2> and <image3> into <image1>");
        assert_eq!(compiled_qwen.media[0].slot, 1);
        assert_eq!(compiled_qwen.media[0].role, "edit");
        assert_eq!(compiled_qwen.media[0].label, "<image1>");
        assert_eq!(compiled_qwen.media[0].asset, photo_sha);
    }

    #[test]
    fn resolve_effective_pinned_references_preserves_on_none_and_supports_unpin_toggle_off() {
        let existing = vec!["ashlyn.face".to_owned(), "beach".to_owned()];
        // Omitted (`None`, e.g. speculative enhance or Refresh) keeps existing pins untouched.
        assert_eq!(
            resolve_effective_pinned_references(&existing, None),
            existing
        );
        // Explicit subset removes toggled-off pin.
        assert_eq!(
            resolve_effective_pinned_references(&existing, Some(&["beach".to_owned()])),
            vec!["beach".to_owned()]
        );
        // Explicit empty array clears all pins (toggle-off on last pinned reference).
        assert!(resolve_effective_pinned_references(&existing, Some(&[])).is_empty());
        // Deduplicates case-insensitively and trims whitespace.
        assert_eq!(
            resolve_effective_pinned_references(
                &[],
                Some(&[" ashlyn.face ".to_owned(), "ASHLYN.FACE".to_owned(), "".to_owned()])
            ),
            vec!["ashlyn.face".to_owned()]
        );
    }
}

//! Project HTTP endpoints backed by the shared fast VLM client (`crate::vlm`):
//! - `GET /v1/projects/{id}/assets/{name}/prompt-context` (saved prompt inputs, no VLM)
//! - `POST /v1/projects/{id}/assets/{name}/caption` (per-asset VLM auto-description, `#4408` Phase 3)
//!
//! Also provides project mention/image context helpers shared by the `cozy/auto` router.
use std::{
    collections::{BTreeMap, HashMap},
    path::{Path as FsPath, PathBuf},
    sync::Arc,
};

use ::api::error::{Error, Kind};
use axum::{
    Json,
    body::Bytes,
    extract::{Path, State, rejection::BytesRejection},
    http::StatusCode,
};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tokio::sync::watch;

use super::{Doc, binder, folder, format, graph, thumbs, vault};
use crate::{
    api::{Api, Refusal, parse},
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

/// Resolves mentions and optional reference image paths for an Auto routing or prompt-context
/// request from project state.
pub(super) fn collect_rewrite_context(
    folder: &folder::Folder,
    doc: &Doc,
    lock: &folder::Lock,
    stand: &[format::Standing],
    prompt: &str,
    include_images: bool,
) -> (Vec<RouteMention>, Vec<(String, PathBuf)>) {
    let (mentions, image_targets, _image_slots) = collect_context_from_prompts(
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
pub(super) fn collect_context_from_prompts(
    folder: &folder::Folder,
    doc: &Doc,
    lock: &folder::Lock,
    stand: &[format::Standing],
    own_asset: Option<usize>,
    prompts: &[&str],
    tags: &[String],
    include_images: bool,
) -> (
    Vec<RouteMention>,
    Vec<(String, PathBuf)>,
    BTreeMap<String, usize>,
) {
    let mut mentions: Vec<RouteMention> = Vec::new();
    let mut image_targets: Vec<(String, PathBuf)> = Vec::new();
    let mut edit_image_pos: Option<usize> = None;
    let mut seen_mentions: HashMap<(String, String), usize> = HashMap::new();
    let mut image_key_to_idx: BTreeMap<String, usize> = BTreeMap::new();
    let mut slot_image_to_idx: HashMap<(String, String), usize> = HashMap::new();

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
            }
            .filter(|&j| {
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
                            kind: asset.kind.clone(),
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
                && doc.assets[j].kind == "image"
            {
                let needs_edit_slot = parsed.is_edit() && edit_image_pos.is_none();
                if let Some((sha, path)) =
                    asset_image_file(folder, doc, lock, stand, j, parsed.version)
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

    (mentions, image_targets, image_key_to_idx)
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
        asset_image_file(&project.folder, &doc, &lock, &stand, i, asked.version).ok_or_else(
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
        );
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
        );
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
        );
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
        );
        assert_eq!(e_images.len(), 3);
        assert_eq!(e_slots.get("hero copy"), Some(&0));
        assert_eq!(e_slots.get("hero"), Some(&1));
        assert_eq!(e_slots.get("cat"), Some(&2));
    }
}

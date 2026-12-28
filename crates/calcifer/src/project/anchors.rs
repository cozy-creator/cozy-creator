//! Unified cross-shot visual anchor extraction & `SubjectExtractor` seam (`cl-1848` §1.3).
//!
//! Replaces `#6241`'s hidden `goes.rs` side-channel with inspectable `ShotAnchor` chips in each
//! shot's Reference Tray:
//! - `AnchorMode::Frame`: ~5 ms pure-CPU extraction via `Mp4Reader::read_video_frames_at` (0 GPU).
//! - `AnchorMode::SubjectCutout` / `CleanBackground`: transparent `SubjectExtractor` dispatch
//!   (`_/character/find_in_video` today; clean drop-in seam for future `_/sam3` once `cr-580` lands).
//! - All extracted anchor images live in `private_io::cache(..., "anchors")` so encrypted/private
//!   projects never leak plaintext frame bytes outside `.vault-calcifer/anchors` (J8 invariant).
use std::path::{Path, PathBuf};
use std::sync::Arc;

use api::{
    calcifer::On,
    error::{Error, Kind},
    machine::Priority,
};
use serde_json::{Map, Value, json};
use sha2::{Digest as _, Sha256};
use strassen_media::timeline::{
    AnchorMode, AnchorRole, AnchorTime, Rate, ShotAnchor, Timeline, extract_single_frame_png,
};
use tokio::sync::watch;

use super::{
    Project,
    folder::{self, Folder, Lock},
    format::{VIDEO_TIMELINE, invalid},
    vault,
};
use crate::{api::Api, vlm};

/// Standalone Strassen toolkit entrypoint invoked transparently by `CutoutBackend::FindInVideoV1`.
pub(crate) const FIND_IN_VIDEO: &str = "_/character/find_in_video";

/// Clean internal backend seam for isolated subject cutouts & clean background crops.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CutoutBackend {
    /// Production path: `_/character/find_in_video` (Qwen-4 best-frame + bbox + crop + BiRefNet white bg).
    FindInVideoV1,
    /// Future `cr-580` / `xs-293` seam: `_/sam3/segment` text-prompted mask + white-background composite.
    #[allow(dead_code)]
    Sam3V2,
}

impl CutoutBackend {
    pub(super) const fn tag(self) -> &'static str {
        match self {
            Self::FindInVideoV1 => "find_in_video_v1",
            Self::Sam3V2 => "sam3_v2",
        }
    }
}

/// Content-addressed materialized anchor image ready to stage into MiniMax-H3 or Qwen-4.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ResolvedAnchor {
    pub sha256: String,
    pub path: PathBuf,
    pub from_video_sha256: String,
    pub media_type: String,
    /// Actual metered micro-USD spent when known (`Some(0)` for CPU frames or cache hits;
    /// `Some(micros)` when a GPU rental rate & run duration were available; `None` if unpriced).
    pub actual_usd_micros: Option<u64>,
}

fn bad(why: impl ToString) -> Error {
    invalid(VIDEO_TIMELINE, why.to_string())
}

/// J8-safe content-addressed anchor cache directory:
/// - Plain projects: `~/.cache/cozy/anchors`
/// - Private/encrypted projects: `.vault-calcifer/anchors` (0o700, wiped on lock/unmount)
pub(super) fn anchor_cache_dir(
    folder: &Folder,
    home: &platform::paths::Home,
) -> Result<PathBuf, Error> {
    let scope = crate::private_io::of_path(&folder.dir)?;
    crate::private_io::cache(scope.as_ref(), home.cache_dir().join("anchors"), "anchors")
}

/// Deterministic content-addressed cache key:
/// `sha256(upstream_video_sha256 || content_offset_frames || mode || canonical_at || subject || backend_tag)`.
pub(super) fn anchor_cache_key(
    upstream_video_sha256: &str,
    content_offset_frames: u32,
    anchor: &ShotAnchor,
    backend: CutoutBackend,
) -> String {
    let payload = json!({
        "upstream_video_sha256": upstream_video_sha256,
        "content_offset_frames": content_offset_frames,
        "at": anchor.at,
        "mode": anchor.mode,
        "backend": backend.tag(),
    });
    hex::encode(Sha256::digest(payload.to_string().as_bytes()))
}

/// Look up an already-extracted anchor file by its content digest inside `anchor_cache_dir`.
pub(super) fn find_cached_anchor_file(
    folder: &Folder,
    home: &platform::paths::Home,
    sha256: &str,
) -> Option<PathBuf> {
    let hex = sha256.strip_prefix("sha256:")?;
    if hex.len() != 64 || !hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return None;
    }
    let dir = anchor_cache_dir(folder, home).ok()?;
    for ext in ["png", "webp", "jpg"] {
        let p = dir.join(format!("by-sha-{hex}.{ext}"));
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

/// Resolve an upstream shot's active (or pinned `take_id`) rendered take & local video path.
pub(super) fn resolve_upstream_video(
    folder: &Folder,
    timeline: &Timeline,
    lock: &Lock,
    anchor: &ShotAnchor,
) -> Result<(u32, u32, String, PathBuf), Error> {
    let up = timeline
        .shot(&anchor.from_shot)
        .ok_or_else(|| bad(format!("ShotAnchor `{}` names unknown upstream shot `{}`.", anchor.key, anchor.from_shot)))?;
    let take = match &anchor.take_id {
        Some(wanted) => up
            .take
            .iter()
            .chain(&up.take_history)
            .find(|t| t.take_id == *wanted)
            .ok_or_else(|| {
                bad(format!(
                    "ShotAnchor `{}` pinned take `{wanted}` not found on shot `{}`.",
                    anchor.key, up.id
                ))
            })?,
        None => up.take.as_ref().ok_or_else(|| {
            bad(format!(
                "Upstream shot `{}` has not rendered yet (required by anchor `{}`).",
                up.id, anchor.key
            ))
        })?,
    };
    let path = lock
        .files
        .get(&take.video_sha256)
        .filter(|f| folder.file_exists(&f.path))
        .and_then(|f| folder.path(&f.path))
        .ok_or_else(|| {
            bad(format!(
                "Upstream shot `{}` rendered video is not available locally.",
                up.id
            ))
        })?;
    Ok((up.frames, take.content_offset_frames, take.video_sha256.clone(), path))
}

/// Fast ~5 ms CPU full-frame anchor extraction (`AnchorMode::Frame`, zero GPU allocation).
pub(super) fn resolve_frame_anchor(
    folder: &Folder,
    home: &platform::paths::Home,
    timeline: &Timeline,
    lock: &Lock,
    anchor: &ShotAnchor,
) -> Result<ResolvedAnchor, Error> {
    let (up_frames, content_offset, video_sha256, video_path) =
        resolve_upstream_video(folder, timeline, lock, anchor)?;
    let selector = anchor.at.as_frame_selector().ok_or_else(|| {
        bad(format!(
            "Frame anchor `{}` needs an exact timestamp (`seconds`, `frame`, or `last`).",
            anchor.key
        ))
    })?;
    let local_frame = selector
        .resolve_editorial_frame(up_frames, timeline.fps)
        .map_err(bad)?;
    let file_frame = (content_offset + local_frame) as usize;

    let cache_dir = anchor_cache_dir(folder, home)?;
    std::fs::create_dir_all(&cache_dir).map_err(bad)?;
    let key = anchor_cache_key(&video_sha256, content_offset, anchor, CutoutBackend::FindInVideoV1);
    let key_path = cache_dir.join(format!("key-{key}.png"));
    if key_path.is_file() {
        let sha256 = folder::hash(&key_path)?;
        let by_sha = mirror_by_sha(&cache_dir, &key_path, &sha256, "png")?;
        return Ok(ResolvedAnchor {
            sha256,
            path: by_sha,
            from_video_sha256: video_sha256,
            media_type: "image/png".into(),
            actual_usd_micros: Some(0),
        });
    }

    let png_bytes = extract_single_frame_png(&video_path, file_frame).map_err(bad)?;
    write_atomic(&cache_dir, &key_path, &png_bytes)?;
    let sha256 = folder::hash(&key_path)?;
    let by_sha = mirror_by_sha(&cache_dir, &key_path, &sha256, "png")?;
    Ok(ResolvedAnchor {
        sha256,
        path: by_sha,
        from_video_sha256: video_sha256,
        media_type: "image/png".into(),
        actual_usd_micros: Some(0),
    })
}

/// Build the exact `_/character/find_in_video` request payload for a `SubjectCutout` or
/// `CleanBackground` anchor, shifting editorial timestamps by `content_offset_frames` so
/// continuation shots (which carry 22 / 39 / 56 prefix frames at the front of the MP4) search
/// the exact editorial window (`cl-1848`).
///
/// Fast single-timestamp optimization (`cl-1848` §1.3): when `anchor.at` specifies an exact
/// moment (e.g. `Seconds { at_s: 4.2 }` already spotted by Qwen-4 in `watch_shot`), pass a
/// narrow `[max(0, at_s - 0.2), min(dur_s, at_s + 0.2)]` editorial window shifted by `offset_s`.
pub(super) fn build_find_in_video_request(
    video_sha256: &str,
    shot_frames: u32,
    content_offset_frames: u32,
    fps: Rate,
    anchor: &ShotAnchor,
) -> Result<Map<String, Value>, Error> {
    let fps_f = fps.as_f64().max(1.0);
    let offset_s = f64::from(content_offset_frames) / fps_f;
    let dur_s = (f64::from(shot_frames.max(1)) / fps_f).max(0.2);
    let (rel_from_s, rel_until_s) = match &anchor.at {
        AnchorTime::Seconds { at_s } => {
            let t = at_s.clamp(0.0, dur_s);
            let lo = (t - 0.2).max(0.0);
            let hi = (t + 0.2).min(dur_s).max(lo + 0.05);
            (lo, hi)
        }
        AnchorTime::Frame { frame } => {
            let t = (f64::from(*frame) / fps_f).clamp(0.0, dur_s);
            let lo = (t - 0.2).max(0.0);
            let hi = (t + 0.2).min(dur_s).max(lo + 0.05);
            (lo, hi)
        }
        AnchorTime::Last => {
            let lo = (dur_s - 0.4).max(0.0);
            (lo, dur_s)
        }
        AnchorTime::Auto { from_s, until_s } => {
            let lo = from_s.unwrap_or(0.0).clamp(0.0, dur_s);
            let hi = until_s.unwrap_or(dur_s).clamp(lo + 0.05, dur_s.max(lo + 0.05));
            (lo, hi)
        }
    };
    let from_s = offset_s + rel_from_s;
    let until_s = offset_s + rel_until_s;
    let (looks, place) = match &anchor.mode {
        AnchorMode::SubjectCutout { subject } => (subject.trim().to_owned(), false),
        AnchorMode::CleanBackground { description } => (description.trim().to_owned(), true),
        AnchorMode::Frame => {
            return Err(bad(format!(
                "Anchor `{}` uses Frame mode and should extract on CPU without find_in_video.",
                anchor.key
            )));
        }
    };
    if looks.is_empty() {
        return Err(bad(format!(
            "Anchor `{}` needs a non-empty subject or background description.",
            anchor.key
        )));
    }
    Ok(Map::from_iter([
        ("video".to_owned(), json!(video_sha256)),
        (
            "look_for".to_owned(),
            json!([{
                "looks": looks,
                "place": place,
                "from_s": (from_s * 1000.0).round() / 1000.0,
                "until_s": (until_s * 1000.0).round() / 1000.0,
            }]),
        ),
    ]))
}

/// Materialize a `SubjectCutout` or `CleanBackground` anchor via `SubjectExtractor`
/// (`CutoutBackend::FindInVideoV1` -> `_/character/find_in_video`), using content-addressed
/// J8-safe caching so unchanged upstream takes require zero GPU calls.
#[allow(clippy::too_many_arguments)]
pub(super) async fn materialize_cutout_anchor(
    api: &Arc<Api>,
    project: &Arc<Project>,
    home: &platform::paths::Home,
    timeline: &Timeline,
    lock: &Lock,
    anchor: &ShotAnchor,
    on: Vec<On>,
    hub: String,
    cancel: Option<watch::Receiver<bool>>,
) -> Result<ResolvedAnchor, Error> {
    if matches!(anchor.mode, AnchorMode::Frame) {
        return resolve_frame_anchor(&project.folder, home, timeline, lock, anchor);
    }

    let (up_frames, content_offset, video_sha256, _video_path) =
        resolve_upstream_video(&project.folder, timeline, lock, anchor)?;
    let backend = CutoutBackend::FindInVideoV1;
    let cache_dir = anchor_cache_dir(&project.folder, home)?;
    let key = anchor_cache_key(&video_sha256, content_offset, anchor, backend);

    // O(1) cache hit check (`png`, `webp`, and `jpg` outputs from `_/character/find_in_video`).
    for (ext, media_type) in [
        ("png", "image/png"),
        ("webp", "image/webp"),
        ("jpg", "image/jpeg"),
    ] {
        let cached = cache_dir.join(format!("key-{key}.{ext}"));
        if cached.is_file() {
            let sha256 = folder::hash(&cached)?;
            let by_sha = mirror_by_sha(&cache_dir, &cached, &sha256, ext)?;
            return Ok(ResolvedAnchor {
                sha256,
                path: by_sha,
                from_video_sha256: video_sha256,
                media_type: media_type.into(),
                actual_usd_micros: Some(0),
            });
        }
    }

    let input = build_find_in_video_request(
        &video_sha256,
        up_frames,
        content_offset,
        timeline.fps,
        anchor,
    )?;
    let place = crate::enhance::Place {
        project: Some(project.id.clone()),
        on,
        hub,
        priority: Priority::Normal,
        cancel,
        ..Default::default()
    };
    let ended = Box::pin(vlm::run_call(api, place, FIND_IN_VIDEO, input)).await?;
    let ended = super::host::Host::for_project(api, &project.id)
        .wait(&ended.id)
        .await
        .unwrap_or(ended);
    let actual_usd_micros = super::director::metered_run_usd_micros(api, &ended);
    let picture = ended
        .output
        .iter()
        .find(|item| item.name == "pictures")
        .ok_or_else(|| {
            Error::new(
                Kind::NotFound,
                "anchor_not_found",
                format!(
                    "SubjectExtractor could not isolate `{}` in shot `{}`.",
                    anchor.key, anchor.from_shot
                ),
            )
        })?;
    let src_path = picture
        .path
        .as_deref()
        .map(vault::resolve_path)
        .transpose()?
        .filter(|p| p.is_file())
        .ok_or_else(|| {
            Error::new(
                Kind::Unavailable,
                "anchor_file_missing",
                format!("Extracted anchor `{}` image is not available locally.", anchor.key),
            )
        })?;

    let (ext, media_type) = match picture.media_type.as_str() {
        "image/webp" => ("webp", "image/webp"),
        "image/jpeg" => ("jpg", "image/jpeg"),
        _ => ("png", "image/png"),
    };
    let bytes = std::fs::read(&src_path).map_err(bad)?;
    std::fs::create_dir_all(&cache_dir).map_err(bad)?;
    let key_path = cache_dir.join(format!("key-{key}.{ext}"));
    write_atomic(&cache_dir, &key_path, &bytes)?;
    let sha256 = folder::hash(&key_path)?;
    let by_sha = mirror_by_sha(&cache_dir, &key_path, &sha256, ext)?;

    Ok(ResolvedAnchor {
        sha256,
        path: by_sha,
        from_video_sha256: video_sha256,
        media_type: media_type.into(),
        actual_usd_micros,
    })
}

/// Canonical MiniMax-H3 wire attributes `(asset_type, role, description)` for a `ShotAnchor`.
pub(super) fn h3_anchor_wire_meta(anchor: &ShotAnchor) -> (&'static str, &'static str, String) {
    let (asset_type, role) = match anchor.role {
        AnchorRole::WorldState => ("world_state", "reference"),
        AnchorRole::ReturnsSubject => ("character", "returns"),
        AnchorRole::ReturnsSetting => ("background", "returns"),
        AnchorRole::Reference => ("subject", "reference"),
    };
    let desc = if !anchor.description.trim().is_empty() {
        anchor.description.trim().to_owned()
    } else {
        match &anchor.mode {
            AnchorMode::SubjectCutout { subject } => subject.trim().to_owned(),
            AnchorMode::CleanBackground { description } => description.trim().to_owned(),
            AnchorMode::Frame => String::new(),
        }
    };
    (asset_type, role, desc)
}

/// Map a resolved `ShotAnchor` to the exact MiniMax-H3 `prompt.references` wire JSON object
/// consumed by `crates/models/minimax-h3/src/plugin_video_req.rs` and `prompt_format.rs`.
pub(super) fn h3_prompt_reference_json(anchor: &ShotAnchor, resolved_sha256: &str) -> Value {
    let (asset_type, role, desc) = h3_anchor_wire_meta(anchor);
    json!({
        "key": anchor.key,
        "type": "image",
        "asset_type": asset_type,
        "role": role,
        "description": desc,
        "file": resolved_sha256,
    })
}

fn write_atomic(dir: &Path, dest: &Path, bytes: &[u8]) -> Result<(), Error> {
    let mut temp = tempfile::NamedTempFile::new_in(dir).map_err(bad)?;
    std::io::Write::write_all(&mut temp, bytes).map_err(bad)?;
    match temp.persist_noclobber(dest) {
        Ok(_) => Ok(()),
        Err(err) if err.error.kind() == std::io::ErrorKind::AlreadyExists && dest.is_file() => Ok(()),
        Err(err) => Err(bad(err.error)),
    }
}

fn mirror_by_sha(dir: &Path, src: &Path, sha256: &str, ext: &str) -> Result<PathBuf, Error> {
    let hex = sha256.strip_prefix("sha256:").unwrap_or(sha256);
    let by_sha = dir.join(format!("by-sha-{hex}.{ext}"));
    if !by_sha.is_file() {
        let bytes = std::fs::read(src).map_err(bad)?;
        write_atomic(dir, &by_sha, &bytes)?;
    }
    Ok(by_sha)
}

#[cfg(test)]
mod tests {
    use super::*;
    use strassen_media::timeline::AnchorAuthor;

    fn sha(ch: char) -> String {
        format!("sha256:{}", ch.to_string().repeat(64))
    }

    fn cutout_anchor(at: AnchorTime) -> ShotAnchor {
        ShotAnchor {
            key: "bartender".into(),
            from_shot: "seg1".into(),
            take_id: None,
            at,
            mode: AnchorMode::SubjectCutout {
                subject: "bartender in olive canvas apron".into(),
            },
            role: AnchorRole::ReturnsSubject,
            description: "olive canvas apron, short beard".into(),
            resolved_sha256: None,
            resolved_from_video_sha256: None,
            added_by: AnchorAuthor::Qwen4,
        }
    }

    #[test]
    fn find_in_video_request_uses_narrow_window_for_exact_timestamp_and_full_window_for_auto() {
        let fps = Rate { num: 24, den: 1 };
        let exact = cutout_anchor(AnchorTime::Seconds { at_s: 4.2 });
        let req_exact = build_find_in_video_request(&sha('a'), 192, 0, fps, &exact).unwrap();
        let look = &req_exact["look_for"][0];
        assert_eq!(look["place"], false);
        assert!((look["from_s"].as_f64().unwrap() - 4.0).abs() < 1e-6);
        assert!((look["until_s"].as_f64().unwrap() - 4.4).abs() < 1e-6);

        let auto = cutout_anchor(AnchorTime::Auto {
            from_s: Some(1.0),
            until_s: Some(6.0),
        });
        let req_auto = build_find_in_video_request(&sha('a'), 192, 0, fps, &auto).unwrap();
        assert_eq!(req_auto["look_for"][0]["from_s"], json!(1.0));
        assert_eq!(req_auto["look_for"][0]["until_s"], json!(6.0));

        let bg = ShotAnchor {
            key: "bar_set".into(),
            from_shot: "seg1".into(),
            take_id: None,
            at: AnchorTime::Last,
            mode: AnchorMode::CleanBackground {
                description: "brick coffee bar".into(),
            },
            role: AnchorRole::ReturnsSetting,
            description: String::new(),
            resolved_sha256: None,
            resolved_from_video_sha256: None,
            added_by: AnchorAuthor::User,
        };
        let req_bg = build_find_in_video_request(&sha('a'), 192, 0, fps, &bg).unwrap();
        assert_eq!(req_bg["look_for"][0]["place"], true);
        assert!((req_bg["look_for"][0]["from_s"].as_f64().unwrap() - 7.6).abs() < 1e-6);
        assert!((req_bg["look_for"][0]["until_s"].as_f64().unwrap() - 8.0).abs() < 1e-6);
    }

    #[test]
    fn find_in_video_request_shifts_window_by_content_offset_frames_for_continuation_shots() {
        let fps = Rate { num: 24, den: 1 };
        // 56 carried frames @ 24 fps = 2.333333... s prefix at front of continuation MP4.
        let offset = 56u32;
        let offset_s: f64 = 56.0 / 24.0;

        let exact = cutout_anchor(AnchorTime::Seconds { at_s: 4.2 });
        let req_sec = build_find_in_video_request(&sha('a'), 192, offset, fps, &exact).unwrap();
        let look_sec = &req_sec["look_for"][0];
        let expected_lo = ((offset_s + 4.0) * 1000.0).round() / 1000.0;
        let expected_hi = ((offset_s + 4.4) * 1000.0).round() / 1000.0;
        assert!((look_sec["from_s"].as_f64().unwrap() - expected_lo).abs() < 1e-6);
        assert!((look_sec["until_s"].as_f64().unwrap() - expected_hi).abs() < 1e-6);

        let last = cutout_anchor(AnchorTime::Last);
        let req_last = build_find_in_video_request(&sha('a'), 192, offset, fps, &last).unwrap();
        let look_last = &req_last["look_for"][0];
        assert!(
            (look_last["from_s"].as_f64().unwrap() - (((offset_s + 7.6) * 1000.0).round() / 1000.0))
                .abs()
                < 1e-6
        );
        assert!(
            (look_last["until_s"].as_f64().unwrap() - (((offset_s + 8.0) * 1000.0).round() / 1000.0))
                .abs()
                < 1e-6
        );

        let auto_full = cutout_anchor(AnchorTime::Auto {
            from_s: None,
            until_s: None,
        });
        let req_auto = build_find_in_video_request(&sha('a'), 192, offset, fps, &auto_full).unwrap();
        let look_auto = &req_auto["look_for"][0];
        assert!(
            (look_auto["from_s"].as_f64().unwrap() - ((offset_s * 1000.0).round() / 1000.0)).abs()
                < 1e-6
        );
        assert!(
            (look_auto["until_s"].as_f64().unwrap()
                - (((offset_s + 8.0) * 1000.0).round() / 1000.0))
                .abs()
                < 1e-6
        );
    }

    #[test]
    fn h3_prompt_reference_binding_maps_every_anchor_role_cleanly() {
        let mut a = cutout_anchor(AnchorTime::Seconds { at_s: 2.0 });
        let r_subj = h3_prompt_reference_json(&a, &sha('1'));
        assert_eq!(r_subj["key"], "bartender");
        assert_eq!(r_subj["asset_type"], "character");
        assert_eq!(r_subj["role"], "returns");
        assert_eq!(r_subj["description"], "olive canvas apron, short beard");

        a.role = AnchorRole::WorldState;
        let r_ws = h3_prompt_reference_json(&a, &sha('2'));
        assert_eq!(r_ws["asset_type"], "world_state");
        assert_eq!(r_ws["role"], "reference");

        a.role = AnchorRole::ReturnsSetting;
        let r_set = h3_prompt_reference_json(&a, &sha('3'));
        assert_eq!(r_set["asset_type"], "background");
        assert_eq!(r_set["role"], "returns");

        a.role = AnchorRole::Reference;
        let r_ref = h3_prompt_reference_json(&a, &sha('4'));
        assert_eq!(r_ref["asset_type"], "subject");
        assert_eq!(r_ref["role"], "reference");
    }

    #[test]
    fn anchor_cache_key_invalidates_when_upstream_video_digest_or_offset_changes() {
        let a = cutout_anchor(AnchorTime::Seconds { at_s: 3.0 });
        let k1 = anchor_cache_key(&sha('a'), 0, &a, CutoutBackend::FindInVideoV1);
        let k2 = anchor_cache_key(&sha('b'), 0, &a, CutoutBackend::FindInVideoV1);
        let k3 = anchor_cache_key(&sha('a'), 56, &a, CutoutBackend::FindInVideoV1);
        assert_ne!(k1, k2);
        assert_ne!(k1, k3);
    }
}

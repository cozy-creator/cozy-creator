//! `POST /v1/projects/{id}/assets/{name}/crop`: instant non-destructive lossless image crop
//! (Owner decision 2026-12-13, `#4465` Phase 1).
//!
//! Decodes the asset's full-resolution image (pure-Rust RFC 9649 `VP8L` fast path with zero
//! subprocess overhead for lossless WebP, falling back to Calcifer's hardened `ffmpeg` for
//! PNG/JPEG/lossy-WebP/EXIF-rotated images), crops to the exact integer pixel rectangle, encodes
//! lossless `.webp` (preserving alpha if present), and commits the result as a new version on the
//! same asset while keeping `v1` and all prior versions intact.
use std::{
    cell::Cell,
    cmp::Reverse,
    collections::BinaryHeap,
    io::{Read as _, Write as _},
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
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

use super::{Doc, folder, format, history, host::Host, thumbs, tools, vault};
use crate::{
    api::{Api, Refusal, parse},
    tools::Media,
};

/// Tolerance for `x + w <= 1.0` and `y + h <= 1.0` floating-point rounding.
const CROP_BOUND_EPS: f64 = 1e-6;
/// Maximum raw lossless WebP file size decoded directly in memory on the pure-Rust fast path.
const MAX_PURE_RUST_WEBP_BYTES: u64 = 64 << 20;
/// Maximum pixel count decoded in memory on the pure-Rust fast path (64 MP -> 256 MiB RGBA).
const MAX_PURE_RUST_PIXELS: usize = 64_000_000;
/// Maximum width or height encodable in an RFC 9649 14-bit VP8L header (`2^14 = 16384`).
const WEBP_VP8L_MAX_DIMENSION: u32 = 16_384;
const VP8L_SIGNATURE: u8 = 0x2f;
const VP8L_TRANSFORM_PREDICTOR: u32 = 0;
const VP8L_TRANSFORM_SUBTRACT_GREEN: u32 = 2;
const VP8L_PREDICTOR_CANDIDATES: [u8; 5] = [1, 2, 7, 11, 12];
const VP8L_CODE_LENGTH_ORDER: [usize; 19] = [
    17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
];

#[derive(Debug, Deserialize)]
struct CropAssetRequest {
    /// Optional explicit version number to crop; defaults to the asset's standing version.
    #[serde(default)]
    version: Option<u32>,
    /// Normalized `[0, 1)` left edge in source image coordinates.
    x: f64,
    /// Normalized `[0, 1)` top edge in source image coordinates.
    y: f64,
    /// Normalized `(0, 1]` width (`x + w <= 1.0 + 1e-6`).
    w: f64,
    /// Normalized `(0, 1]` height (`y + h <= 1.0 + 1e-6`).
    h: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(super) struct CropAssetResponse {
    version: u32,
    width: u32,
    height: u32,
    sha256: String,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct CropRect {
    x: f64,
    y: f64,
    w: f64,
    h: f64,
}

impl CropRect {
    fn validate(self) -> Result<(), Error> {
        if !self.x.is_finite() || !self.y.is_finite() || !self.w.is_finite() || !self.h.is_finite()
        {
            return Err(Error::new(
                Kind::Validation,
                "crop_invalid",
                "Crop coordinates must be valid numbers.",
            ));
        }
        if self.x < 0.0 || self.x >= 1.0 || self.y < 0.0 || self.y >= 1.0 {
            return Err(Error::new(
                Kind::Validation,
                "crop_invalid",
                "Crop start position must stay inside the image.",
            ));
        }
        if self.w <= 0.0 || self.h <= 0.0 || self.w > 1.0 || self.h > 1.0 {
            return Err(Error::new(
                Kind::Validation,
                "crop_invalid",
                "Crop width and height must be greater than zero and fit inside the image.",
            ));
        }
        if self.x + self.w > 1.0 + CROP_BOUND_EPS || self.y + self.h > 1.0 + CROP_BOUND_EPS {
            return Err(Error::new(
                Kind::Validation,
                "crop_invalid",
                "Crop area extends past the edge of the image.",
            ));
        }
        Ok(())
    }
}

/// Computes the exact integer pixel crop rectangle `(px_x, px_y, px_w, px_h)` safely clamped to
/// `px_x in 0..src_w`, `px_y in 0..src_h`, `px_w in 1..=(src_w - px_x)`, `px_h in 1..=(src_h - px_y)`.
fn compute_crop_rect(
    src_w: u32,
    src_h: u32,
    rect: CropRect,
) -> Result<(u32, u32, u32, u32), Error> {
    if src_w == 0 || src_h == 0 {
        return Err(Error::new(
            Kind::Validation,
            "crop_image_empty",
            "This image has no pixels to crop.",
        ));
    }
    rect.validate()?;

    let px_x = (rect.x * f64::from(src_w))
        .round()
        .clamp(0.0, f64::from(src_w - 1)) as u32;
    let px_y = (rect.y * f64::from(src_h))
        .round()
        .clamp(0.0, f64::from(src_h - 1)) as u32;
    let px_right = ((rect.x + rect.w).min(1.0) * f64::from(src_w))
        .round()
        .clamp(f64::from(px_x + 1), f64::from(src_w)) as u32;
    let px_bottom = ((rect.y + rect.h).min(1.0) * f64::from(src_h))
        .round()
        .clamp(f64::from(px_y + 1), f64::from(src_h)) as u32;
    Ok((px_x, px_y, px_right - px_x, px_bottom - px_y))
}

/// Resolves the full-resolution source image file on disk for asset `i` (never a thumbnail, never
/// a symlink, never outside `files/`).
fn resolve_source_image(
    folder: &folder::Folder,
    doc: &Doc,
    lock: &folder::Lock,
    stand: &[format::Standing],
    i: usize,
    version: Option<u32>,
) -> Result<(String, PathBuf), Error> {
    let asset = &doc.assets[i];
    let files = match version {
        Some(number) => doc.version_files(i, number, lock).ok_or_else(|| {
            Error::new(
                Kind::NotFound,
                "crop_version_missing",
                format!("{} has no version {number} to crop.", asset.name),
            )
        })?,
        None => stand[i]
            .files
            .as_ref()
            .filter(|files| !files.is_empty())
            .cloned()
            .or_else(|| {
                lock.asset(&asset.name)
                    .and_then(folder::Asset::latest_succeeded)
                    .map(|v| v.files.clone())
            })
            .or_else(|| {
                asset
                    .pin
                    .as_ref()
                    .map(|pin| folder::Files::from([(asset.kind.clone(), pin.clone())]))
            })
            .ok_or_else(|| {
                Error::new(
                    Kind::Validation,
                    "crop_no_image",
                    format!("{} has no image to crop yet.", asset.name),
                )
            })?,
    };

    let main = folder::main_of(&files).ok_or_else(|| {
        Error::new(
            Kind::Validation,
            "crop_no_image",
            format!("{} has no image to crop yet.", asset.name),
        )
    })?;
    let is_image = files
        .iter()
        .find(|(_, sha)| *sha == main)
        .is_some_and(|(role, _)| role == "image")
        || lock.files.get(main).and_then(folder::File::media) == Some("image");
    if !is_image {
        return Err(Error::new(
            Kind::Validation,
            "crop_not_image",
            format!("Only images can be cropped; {} isn't an image.", asset.name),
        ));
    }

    let path = lock
        .files
        .get(main)
        .and_then(|file| folder.path(&file.path))
        .filter(|at| {
            std::fs::symlink_metadata(at)
                .is_ok_and(|meta| meta.file_type().is_file() && meta.len() > 0)
        })
        .ok_or_else(|| {
            Error::new(
                Kind::Validation,
                "crop_image_missing",
                format!("{}'s image file isn't on this computer yet.", asset.name),
            )
        })?;
    Ok((main.clone(), path))
}

/// `POST /v1/projects/{id}/assets/{name}/crop`: losslessly crops an image asset to the requested
/// normalized rectangle, saves the result as a lossless `.webp` new version (keeping `v1` and all
/// prior versions intact), selects the new version, and returns `{ version, width, height, sha256 }`.
pub(super) async fn crop_asset(
    State(api): State<Arc<Api>>,
    Path((id, name)): Path<(String, String)>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Json<CropAssetResponse>, Refusal> {
    let asked: CropAssetRequest = parse(&body?)?;
    let rect = CropRect {
        x: asked.x,
        y: asked.y,
        w: asked.w,
        h: asked.h,
    };
    rect.validate().map_err(Refusal)?;

    let project = api.projects.get(&api, &id)?;
    vault::require_path(&project.root).map_err(Refusal)?;

    let doc = Doc::load(&project.folder).map_err(Refusal)?;
    let lock = project.folder.lock().map_err(Refusal)?;
    let stand = doc.stand(&lock);
    let i = super::find(&doc, &name).map_err(Refusal)?;
    let canonical_name = doc.assets[i].name.clone();
    let (_, source_path) =
        resolve_source_image(&project.folder, &doc, &lock, &stand, i, asked.version)
            .map_err(Refusal)?;

    let files_dir = project.folder.dir.join(folder::FILES);
    let root_for_fast = project.root.clone();
    let source_for_fast = source_path.clone();
    let files_dir_for_fast = files_dir.clone();

    // Fast pure-Rust path for RFC 9649 lossless VP8L WebP (zero subprocess overhead).
    let pure_rust = tokio::task::spawn_blocking(move || {
        vault::require_path(&root_for_fast)?;
        try_crop_vp8l_to_temp(&source_for_fast, &files_dir_for_fast, rect)
    })
    .await
    .map_err(|e| {
        Refusal(Error::new(
            Kind::Internal,
            "crop_task_failed",
            format!("Cozy couldn't finish cropping {canonical_name}: {e}."),
        ))
    })?
    .map_err(Refusal)?;

    // Universal fallback via Calcifer's hardened ffmpeg for PNG/JPEG/lossy-WebP/EXIF/etc.
    let staged = match pure_rust {
        Some(staged) => staged,
        None => {
            vault::require_path(&project.root).map_err(Refusal)?;
            let (ffmpeg, ffprobe) = Host::new(&api).ffmpeg().await.map_err(Refusal)?;
            let root_for_ff = project.root.clone();
            let source_for_ff = source_path.clone();
            let files_dir_for_ff = files_dir.clone();
            tokio::task::spawn_blocking(move || {
                vault::require_path(&root_for_ff)?;
                crop_via_ffmpeg(&ffmpeg, &ffprobe, &source_for_ff, &files_dir_for_ff, rect)
            })
            .await
            .map_err(|e| {
                Refusal(Error::new(
                    Kind::Internal,
                    "crop_task_failed",
                    format!("Cozy couldn't finish cropping {canonical_name}: {e}."),
                ))
            })?
            .map_err(Refusal)?
        }
    };

    vault::require_path(&project.root).map_err(Refusal)?;
    let (response, stored_path) =
        persist_cropped_staged(&project.folder, &canonical_name, &staged).map_err(Refusal)?;

    if let Some(path) = stored_path {
        thumbs::landed(path, &response.sha256, "image", 0.0, false);
    }
    super::measure_soon(&api, &project);
    project
        .walker
        .lock()
        .expect("walker lock")
        .readings
        .values_mut()
        .for_each(|reading| reading.moved(&canonical_name));
    project.asked.notify_one();

    Ok(Json(response))
}

struct StagedCrop {
    temp: tempfile::NamedTempFile,
    sha256: String,
    width: u32,
    height: u32,
}

/// Attempts the pure-Rust lossless VP8L crop path, writing the resulting `.webp` into `files_dir`
/// (staying inside an encrypted project's mount so plaintext pixels never touch `/tmp`).
/// Returns `Ok(None)` when the source is another format (PNG/JPEG/lossy-WebP/external LZ77-VP8L)
/// that should fall back to ffmpeg.
fn try_crop_vp8l_to_temp(
    source_path: &FsPath,
    files_dir: &FsPath,
    rect: CropRect,
) -> Result<Option<StagedCrop>, Error> {
    let meta = std::fs::symlink_metadata(source_path).map_err(|e| {
        Error::new(
            Kind::Unavailable,
            "crop_io",
            format!("Cozy couldn't read the source image: {e}."),
        )
    })?;
    if !meta.file_type().is_file() || meta.len() == 0 || meta.len() > MAX_PURE_RUST_WEBP_BYTES {
        return Ok(None);
    }
    let mut head = [0u8; 16];
    {
        let mut f = std::fs::File::open(source_path).map_err(|e| {
            Error::new(
                Kind::Unavailable,
                "crop_io",
                format!("Cozy couldn't open the source image: {e}."),
            )
        })?;
        if f.read_exact(&mut head).is_err() {
            return Ok(None);
        }
    }
    if &head[0..4] != b"RIFF" || &head[8..12] != b"WEBP" || &head[12..16] != b"VP8L" {
        return Ok(None);
    }
    let raw = std::fs::read(source_path).map_err(|e| {
        Error::new(
            Kind::Unavailable,
            "crop_io",
            format!("Cozy couldn't read the source image: {e}."),
        )
    })?;
    let Ok((rgba, src_w, src_h)) = decode_webp_lossless_rgba(&raw) else {
        return Ok(None);
    };
    let (px_x, px_y, px_w, px_h) = compute_crop_rect(src_w, src_h, rect)?;
    let cropped = crop_rgba(&rgba, src_w, src_h, px_x, px_y, px_w, px_h);
    let encoded = encode_webp_rgba(&cropped, px_w, px_h).map_err(|why| {
        Error::new(
            Kind::Validation,
            "crop_encode_failed",
            format!("Cozy couldn't encode the cropped image: {why}."),
        )
    })?;
    let staged = stage_webp_bytes(files_dir, &encoded, px_w, px_h)?;
    Ok(Some(staged))
}

fn stage_webp_bytes(
    files_dir: &FsPath,
    bytes: &[u8],
    width: u32,
    height: u32,
) -> Result<StagedCrop, Error> {
    std::fs::create_dir_all(files_dir).map_err(|e| {
        Error::new(
            Kind::Unavailable,
            "crop_io",
            format!("Cozy couldn't prepare the project's files folder: {e}."),
        )
    })?;
    let mut temp = tempfile::Builder::new()
        .prefix(".crop-")
        .suffix(".webp")
        .tempfile_in(files_dir)
        .map_err(|e| {
            Error::new(
                Kind::Unavailable,
                "crop_io",
                format!("Cozy couldn't save the cropped image: {e}."),
            )
        })?;
    temp.write_all(bytes).map_err(|e| {
        Error::new(
            Kind::Unavailable,
            "crop_io",
            format!("Cozy couldn't write the cropped image: {e}."),
        )
    })?;
    temp.flush().map_err(|e| {
        Error::new(
            Kind::Unavailable,
            "crop_io",
            format!("Cozy couldn't flush the cropped image: {e}."),
        )
    })?;
    let sha256 = format!("sha256:{}", hex::encode(Sha256::digest(bytes)));
    Ok(StagedCrop {
        temp,
        sha256,
        width,
        height,
    })
}

/// Crops any image format supported by Calcifer's hardened `ffmpeg` (PNG, JPEG, lossy WebP,
/// VP8X, GIF, TIFF, BMP, EXIF-rotated photos) into a lossless `.webp` staged inside `files_dir`.
fn crop_via_ffmpeg(
    ffmpeg: &FsPath,
    ffprobe: &FsPath,
    source_path: &FsPath,
    files_dir: &FsPath,
    rect: CropRect,
) -> Result<StagedCrop, Error> {
    let (src_w, src_h) = match tools::image_header_info(source_path) {
        Some((w, h, _)) => (w, h),
        None => probe_image_dimensions(ffprobe, source_path)?,
    };
    let (px_x, px_y, px_w, px_h) = compute_crop_rect(src_w, src_h, rect)?;

    std::fs::create_dir_all(files_dir).map_err(|e| {
        Error::new(
            Kind::Unavailable,
            "crop_io",
            format!("Cozy couldn't prepare the project's files folder: {e}."),
        )
    })?;
    let temp = tempfile::Builder::new()
        .prefix(".crop-")
        .suffix(".webp")
        .tempfile_in(files_dir)
        .map_err(|e| {
            Error::new(
                Kind::Unavailable,
                "crop_io",
                format!("Cozy couldn't save the cropped image: {e}."),
            )
        })?;

    // Match browser display orientation on EXIF-rotated JPEGs (same mapping as `thumbs.rs`).
    let upright = match tools::orientation(source_path) {
        2 => "hflip,",
        3 => "hflip,vflip,",
        4 => "vflip,",
        5 => "transpose=cclock_flip,",
        6 => "transpose=clock,",
        7 => "transpose=clock_flip,",
        8 => "transpose=cclock,",
        _ => "",
    };
    let filter = format!("{upright}crop={px_w}:{px_h}:{px_x}:{px_y}");
    let done = Media::new(ffmpeg)
        .args(["-y", "-v", "error", "-nostdin", "-noautorotate"])
        .input(source_path)
        .args([
            "-frames:v",
            "1",
            "-vf",
            &filter,
            "-pix_fmt",
            "bgra",
            "-c:v",
            "libwebp",
            "-lossless",
            "1",
            "-q:v",
            "75",
            "-f",
            "webp",
        ])
        .arg(temp.path())
        .output()
        .map_err(|e| {
            Error::new(
                Kind::Unavailable,
                "crop_tool_failed",
                format!("Cozy couldn't start the image processor to crop this file: {e}."),
            )
        })?;
    let written = std::fs::metadata(temp.path()).is_ok_and(|meta| meta.len() > 0);
    if !done.status.success() || !written {
        let detail = String::from_utf8_lossy(&done.stderr)
            .lines()
            .next()
            .unwrap_or("the image could not be decoded")
            .trim()
            .to_owned();
        return Err(Error::new(
            Kind::Validation,
            "crop_decode_failed",
            format!("Cozy couldn't crop this image: {detail}."),
        ));
    }

    let sha256 = hash_file(temp.path())?;
    Ok(StagedCrop {
        temp,
        sha256,
        width: px_w,
        height: px_h,
    })
}

fn probe_image_dimensions(ffprobe: &FsPath, source_path: &FsPath) -> Result<(u32, u32), Error> {
    let done = Media::new(ffprobe)
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0",
        ])
        .input(source_path)
        .output()
        .map_err(|e| {
            Error::new(
                Kind::Unavailable,
                "crop_tool_failed",
                format!("Cozy couldn't inspect this image's dimensions: {e}."),
            )
        })?;
    if !done.status.success() {
        return Err(Error::new(
            Kind::Validation,
            "crop_decode_failed",
            "Cozy couldn't read this image's dimensions.",
        ));
    }
    let text = String::from_utf8_lossy(&done.stdout);
    let line = text.lines().next().unwrap_or("").trim();
    let (w, h) = line
        .split_once(',')
        .and_then(|(w, h)| Some((w.trim().parse::<u32>().ok()?, h.trim().parse::<u32>().ok()?)))
        .filter(|&(w, h)| w > 0 && h > 0)
        .ok_or_else(|| {
            Error::new(
                Kind::Validation,
                "crop_decode_failed",
                "Cozy couldn't determine this image's width and height.",
            )
        })?;
    let (w, h) = if tools::orientation(source_path) >= 5 {
        (h, w)
    } else {
        (w, h)
    };
    Ok((w, h))
}

fn hash_file(path: &FsPath) -> Result<String, Error> {
    let mut file = std::fs::File::open(path).map_err(|e| {
        Error::new(
            Kind::Unavailable,
            "crop_io",
            format!("Cozy couldn't read the cropped image: {e}."),
        )
    })?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf).map_err(|e| {
            Error::new(
                Kind::Unavailable,
                "crop_io",
                format!("Cozy couldn't hash the cropped image: {e}."),
            )
        })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("sha256:{}", hex::encode(hasher.finalize())))
}

/// Moves `staged` into `files/<hex>.webp`, appends it as a new non-destructive version on
/// `canonical_name` (promoting any unnumbered constant `pin` to `v1` first), records Undo history,
/// updates the standing/selected version to the new version, and commits via `folder.act` (which
/// also emits `project_changed` SSE updates).
fn persist_cropped_staged(
    folder: &folder::Folder,
    canonical_name: &str,
    staged: &StagedCrop,
) -> Result<(CropAssetResponse, Option<PathBuf>), Error> {
    let mut kept = folder
        .take_held(staged.temp.path(), &staged.sha256)
        .map_err(|why| {
            Error::new(
                Kind::Validation,
                "crop_store_failed",
                format!("Cozy couldn't store the cropped image: {why}."),
            )
        })?;
    kept.file.width = u64::from(staged.width);
    kept.file.height = u64::from(staged.height);
    kept.file.shape_only = true;

    let response = folder.act(|| {
        let doc = Doc::load(folder)?;
        let i = super::find(&doc, canonical_name)?;
        let asset = &doc.assets[i];
        let name = asset.name.clone();

        // Preserve any unnumbered constant image as v1 before appending the cropped version.
        if let Some(pin) = &asset.pin {
            let promoted = Cell::new((0u32, true));
            folder.update_lock(|lock| {
                let field = lock
                    .files
                    .get(pin)
                    .map_or_else(|| asset.kind.clone(), |file| file.field().to_owned());
                promoted.set(lock.joined(
                    &name,
                    &asset.kind,
                    folder::Files::from([(field, pin.clone())]),
                ));
            })?;
            let (pin_num, pin_already) = promoted.get();
            if !pin_already {
                let noun = super::noun(&doc, &folder.lock()?, i);
                history::take(
                    folder,
                    &name,
                    pin_num,
                    noun,
                    history::Took::Absent,
                    history::Took::Listed,
                );
            }
        }

        let joined = Cell::new((0u32, false));
        folder.update_lock(|lock| {
            let row = lock.files.entry(kept.file.sha256.clone()).or_default();
            (row.sha256, row.path, row.here) =
                (kept.file.sha256.clone(), kept.file.path.clone(), true);
            joined.set(lock.joined(
                &name,
                kept.field,
                folder::Files::from([(kept.field.to_owned(), kept.file.sha256.clone())]),
            ));
        })?;
        let (number, already) = joined.get();

        folder.keep_shapes([&kept])?;

        if !already {
            let noun = super::noun(&doc, &folder.lock()?, i);
            history::take(
                folder,
                &name,
                number,
                noun,
                history::Took::Absent,
                history::Took::Listed,
            );
        }

        let version_id = folder.lock()?.asset(&name).and_then(|held| held.version(number)).filter(|v| !v.id.is_empty()).map(|v| v.id.clone());
        folder.edit(|written| written.selected_version(&name, number, version_id.as_deref(), &kept.file.sha256))?;

        let answer = CropAssetResponse {
            version: number,
            width: staged.width,
            height: staged.height,
            sha256: kept.file.sha256.clone(),
        };
        super::keyed::answering(StatusCode::OK, &answer);
        Ok(answer)
    })?;

    let stored_path = folder.path(&kept.file.path);
    Ok((response, stored_path))
}

// ============================================================================
// Pure-Rust RGBA Pixel Crop & RFC 9649 Lossless WebP (`VP8L`) Codec
// ============================================================================

/// Losslessly slices `(px_x, px_y, px_w, px_h)` from packed RGBA8 `[src_h, src_w, 4]`.
fn crop_rgba(
    src_rgba: &[u8],
    src_w: u32,
    src_h: u32,
    px_x: u32,
    px_y: u32,
    px_w: u32,
    px_h: u32,
) -> Vec<u8> {
    debug_assert_eq!(src_rgba.len(), (src_w as usize) * (src_h as usize) * 4);
    debug_assert!(px_x + px_w <= src_w && px_y + px_h <= src_h);
    let src_stride = (src_w as usize) * 4;
    let dst_row_bytes = (px_w as usize) * 4;
    let x_off = (px_x as usize) * 4;
    let mut out = Vec::with_capacity(dst_row_bytes * (px_h as usize));
    for row in 0..(px_h as usize) {
        let src_start = ((px_y as usize) + row) * src_stride + x_off;
        out.extend_from_slice(&src_rgba[src_start..src_start + dst_row_bytes]);
    }
    out
}

enum Vp8lTransform {
    Predictor {
        size_bits: usize,
        bw: usize,
        modes: Vec<u8>,
    },
    SubtractGreen,
}

#[inline]
fn vp8l_avg2_ch(a: u8, b: u8) -> u8 {
    ((u16::from(a) + u16::from(b)) / 2) as u8
}

#[inline]
fn vp8l_avg2(a: [u8; 4], b: [u8; 4]) -> [u8; 4] {
    [
        vp8l_avg2_ch(a[0], b[0]),
        vp8l_avg2_ch(a[1], b[1]),
        vp8l_avg2_ch(a[2], b[2]),
        vp8l_avg2_ch(a[3], b[3]),
    ]
}

#[inline]
fn vp8l_clamp_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

#[inline]
fn vp8l_select_predictor(l: [u8; 4], t: [u8; 4], tl: [u8; 4]) -> [u8; 4] {
    let mut pl = 0i32;
    let mut pt = 0i32;
    for c in 0..4 {
        let lv = i32::from(l[c]);
        let tv = i32::from(t[c]);
        let tlv = i32::from(tl[c]);
        let p = lv + tv - tlv;
        pl += (p - lv).abs();
        pt += (p - tv).abs();
    }
    if pl < pt { l } else { t }
}

#[inline]
fn vp8l_clamp_add_subtract_full(l: [u8; 4], t: [u8; 4], tl: [u8; 4]) -> [u8; 4] {
    [
        vp8l_clamp_u8(i32::from(l[0]) + i32::from(t[0]) - i32::from(tl[0])),
        vp8l_clamp_u8(i32::from(l[1]) + i32::from(t[1]) - i32::from(tl[1])),
        vp8l_clamp_u8(i32::from(l[2]) + i32::from(t[2]) - i32::from(tl[2])),
        vp8l_clamp_u8(i32::from(l[3]) + i32::from(t[3]) - i32::from(tl[3])),
    ]
}

#[inline]
fn vp8l_clamp_add_subtract_half(a: [u8; 4], b: [u8; 4]) -> [u8; 4] {
    [
        vp8l_clamp_u8(i32::from(a[0]) + (i32::from(a[0]) - i32::from(b[0])) / 2),
        vp8l_clamp_u8(i32::from(a[1]) + (i32::from(a[1]) - i32::from(b[1])) / 2),
        vp8l_clamp_u8(i32::from(a[2]) + (i32::from(a[2]) - i32::from(b[2])) / 2),
        vp8l_clamp_u8(i32::from(a[3]) + (i32::from(a[3]) - i32::from(b[3])) / 2),
    ]
}

#[inline]
fn vp8l_predict_pixel(
    mode: u8,
    l: [u8; 4],
    t: [u8; 4],
    tr: [u8; 4],
    tl: [u8; 4],
) -> Result<[u8; 4], String> {
    Ok(match mode {
        0 => [0, 0, 0, 255],
        1 => l,
        2 => t,
        3 => tr,
        4 => tl,
        5 => vp8l_avg2(vp8l_avg2(l, tr), t),
        6 => vp8l_avg2(l, tl),
        7 => vp8l_avg2(l, t),
        8 => vp8l_avg2(tl, t),
        9 => vp8l_avg2(t, tr),
        10 => vp8l_avg2(vp8l_avg2(l, tl), vp8l_avg2(t, tr)),
        11 => vp8l_select_predictor(l, t, tl),
        12 => vp8l_clamp_add_subtract_full(l, t, tl),
        13 => vp8l_clamp_add_subtract_half(vp8l_avg2(l, t), tl),
        other => return Err(format!("invalid VP8L predictor mode {other}")),
    })
}

#[inline]
fn rgba_pixel_at(rgba: &[u8], idx: usize) -> [u8; 4] {
    let base = idx * 4;
    [rgba[base], rgba[base + 1], rgba[base + 2], rgba[base + 3]]
}

fn select_vp8l_predictor_modes(
    pixels: &[[u8; 4]],
    w: usize,
    h: usize,
    size_bits: usize,
    alpha_is_used: bool,
) -> (usize, Vec<u8>) {
    let block_size = 1usize << size_bits;
    let bw = w.div_ceil(block_size);
    let bh = h.div_ceil(block_size);
    let mut modes = vec![1u8; bw * bh];

    for by in 0..bh {
        let y0 = by << size_bits;
        let y1 = (y0 + block_size).min(h);
        let iy0 = y0.max(1);
        for bx in 0..bw {
            let x0 = bx << size_bits;
            let x1 = (x0 + block_size).min(w);
            let ix0 = x0.max(1);
            let mut best_mode = VP8L_PREDICTOR_CANDIDATES[0];
            let mut best_cost = u64::MAX;

            for &cand in &VP8L_PREDICTOR_CANDIDATES {
                let mut cost = 0u64;
                for y in iy0..y1 {
                    let row = y * w;
                    for x in ix0..x1 {
                        let idx = row + x;
                        let pred = vp8l_predict_pixel(
                            cand,
                            pixels[idx - 1],
                            pixels[idx - w],
                            pixels[idx - w + 1],
                            pixels[idx - w - 1],
                        )
                        .expect("candidate predictor mode is in 0..=13");
                        let px = pixels[idx];
                        let dr = px[0].wrapping_sub(pred[0]);
                        let dg = px[1].wrapping_sub(pred[1]);
                        let db = px[2].wrapping_sub(pred[2]);
                        let dr_sg = dr.wrapping_sub(dg);
                        let db_sg = db.wrapping_sub(dg);
                        cost += u64::from(dr_sg.min(dr_sg.wrapping_neg()));
                        cost += u64::from(dg.min(dg.wrapping_neg()));
                        cost += u64::from(db_sg.min(db_sg.wrapping_neg()));
                        if alpha_is_used {
                            let da = px[3].wrapping_sub(pred[3]);
                            cost += u64::from(da.min(da.wrapping_neg()));
                        }
                    }
                }
                if cost < best_cost {
                    best_cost = cost;
                    best_mode = cand;
                }
            }
            modes[by * bw + bx] = best_mode;
        }
    }

    (bw, modes)
}

/// Encodes interleaved 8-bit RGBA pixels (`width * height * 4` bytes) into a valid RFC 9649
/// lossless WebP (`RIFF` / `WEBP` / `VP8L`) byte stream, automatically setting `alpha_is_used`
/// when any pixel has `alpha < 255`.
fn encode_webp_rgba(rgba: &[u8], width: u32, height: u32) -> Result<Vec<u8>, String> {
    if width == 0
        || height == 0
        || width > WEBP_VP8L_MAX_DIMENSION
        || height > WEBP_VP8L_MAX_DIMENSION
    {
        return Err(format!(
            "WebP dimensions must be in 1..={WEBP_VP8L_MAX_DIMENSION}, got {width}x{height}"
        ));
    }
    let pixel_count = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| "WebP pixel count overflow".to_owned())?;
    let expected = pixel_count
        .checked_mul(4)
        .ok_or_else(|| "WebP RGBA buffer size overflow".to_owned())?;
    if rgba.len() != expected {
        return Err(format!(
            "invalid WebP RGBA buffer: {width}x{height} expects {expected} bytes, got {}",
            rgba.len()
        ));
    }
    let alpha_is_used = rgba.as_chunks::<4>().0.iter().any(|px| px[3] != 255);

    let mut pixels = Vec::with_capacity(pixel_count);
    for px in rgba.as_chunks::<4>().0 {
        pixels.push([px[0], px[1], px[2], px[3]]);
    }

    let mut bw = BitWriter::with_capacity(64 + pixel_count * 2);
    bw.write_bits(u32::from(VP8L_SIGNATURE), 8);
    bw.write_bits(width - 1, 14);
    bw.write_bits(height - 1, 14);
    bw.write_bits(u32::from(alpha_is_used), 1);
    bw.write_bits(0, 3);

    let w = width as usize;
    let h = height as usize;
    if w >= 4 && h >= 4 {
        let size_bits = if w >= 32 && h >= 32 { 4usize } else { 3usize };
        let (bw_blocks, modes) =
            select_vp8l_predictor_modes(&pixels, w, h, size_bits, alpha_is_used);

        let mut residuals = Vec::with_capacity(pixel_count);
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                let idx = row + x;
                let pred = if y == 0 && x == 0 {
                    [0, 0, 0, 255]
                } else if y == 0 {
                    pixels[idx - 1]
                } else if x == 0 {
                    pixels[idx - w]
                } else {
                    let mode = modes[(y >> size_bits) * bw_blocks + (x >> size_bits)];
                    vp8l_predict_pixel(
                        mode,
                        pixels[idx - 1],
                        pixels[idx - w],
                        pixels[idx - w + 1],
                        pixels[idx - w - 1],
                    )?
                };
                let p = pixels[idx];
                let dr = p[0].wrapping_sub(pred[0]);
                let dg = p[1].wrapping_sub(pred[1]);
                let db = p[2].wrapping_sub(pred[2]);
                let da = p[3].wrapping_sub(pred[3]);
                residuals.push([dr.wrapping_sub(dg), dg, db.wrapping_sub(dg), da]);
            }
        }

        bw.write_bits(1, 1);
        bw.write_bits(VP8L_TRANSFORM_PREDICTOR, 2);
        bw.write_bits((size_bits - 2) as u32, 3);
        let mode_pixels: Vec<[u8; 4]> = modes.iter().map(|&m| [0, m, 0, 255]).collect();
        write_vp8l_image_data(&mut bw, &mode_pixels, false);

        bw.write_bits(1, 1);
        bw.write_bits(VP8L_TRANSFORM_SUBTRACT_GREEN, 2);

        bw.write_bits(0, 1);
        write_vp8l_image_data(&mut bw, &residuals, true);
    } else if pixel_count >= 4 {
        for px in &mut pixels {
            px[0] = px[0].wrapping_sub(px[1]);
            px[2] = px[2].wrapping_sub(px[1]);
        }
        bw.write_bits(1, 1);
        bw.write_bits(VP8L_TRANSFORM_SUBTRACT_GREEN, 2);
        bw.write_bits(0, 1);
        write_vp8l_image_data(&mut bw, &pixels, true);
    } else {
        bw.write_bits(0, 1);
        write_vp8l_image_data(&mut bw, &pixels, true);
    }

    let vp8l = bw.finish();
    let pad = vp8l.len() & 1;
    let vp8l_len_u32 =
        u32::try_from(vp8l.len()).map_err(|_| "WebP VP8L payload exceeds u32 limit".to_owned())?;
    let riff_size = 4usize
        .checked_add(8)
        .and_then(|n| n.checked_add(vp8l.len()))
        .and_then(|n| n.checked_add(pad))
        .and_then(|n| u32::try_from(n).ok())
        .ok_or_else(|| "WebP RIFF container exceeds u32 limit".to_owned())?;

    let mut out = Vec::with_capacity(20 + vp8l.len() + pad);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WEBP");
    out.extend_from_slice(b"VP8L");
    out.extend_from_slice(&vp8l_len_u32.to_le_bytes());
    out.extend_from_slice(&vp8l);
    if pad == 1 {
        out.push(0);
    }
    Ok(out)
}

/// Pure-Rust decoder for RFC 9649 lossless WebP (`VP8L`) streams supporting Predictor and
/// SubtractGreen transforms (matching Cozy's generated lossless WebP output).
fn decode_webp_lossless_rgba(data: &[u8]) -> Result<(Vec<u8>, u32, u32), String> {
    if data.len() < 25 {
        return Err("WebP buffer too short".to_owned());
    }
    if &data[0..4] != b"RIFF" || &data[8..12] != b"WEBP" || &data[12..16] != b"VP8L" {
        return Err("not a bare VP8L WebP container".to_owned());
    }
    let riff_size = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
    if riff_size.checked_add(8) != Some(data.len()) {
        return Err("invalid WebP RIFF size".to_owned());
    }
    let vp8l_len = u32::from_le_bytes([data[16], data[17], data[18], data[19]]) as usize;
    let pad = vp8l_len & 1;
    let chunk_end = 20usize
        .checked_add(vp8l_len)
        .and_then(|n| n.checked_add(pad))
        .ok_or_else(|| "VP8L chunk length overflow".to_owned())?;
    if vp8l_len < 5 || chunk_end > data.len() {
        return Err("invalid VP8L chunk length".to_owned());
    }
    let payload = &data[20..20 + vp8l_len];
    if payload[0] != VP8L_SIGNATURE {
        return Err("invalid VP8L signature".to_owned());
    }
    let bits = u32::from_le_bytes([payload[1], payload[2], payload[3], payload[4]]);
    let width = (bits & 0x3fff) + 1;
    let height = ((bits >> 14) & 0x3fff) + 1;
    let version = ((bits >> 29) & 0x7) as u8;
    if version != 0 {
        return Err(format!("unsupported VP8L version {version}"));
    }

    let w = width as usize;
    let h = height as usize;
    let pixel_count = w
        .checked_mul(h)
        .filter(|&n| n <= MAX_PURE_RUST_PIXELS)
        .ok_or_else(|| "WebP dimensions exceed pure-Rust limit".to_owned())?;

    let mut br = BitReader::new(&payload[5..]);
    let mut transforms = Vec::new();
    let mut seen_transforms: u8 = 0;

    while br.read_bits(1)? == 1 {
        let ttype = br.read_bits(2)?;
        let bit = 1u8 << ttype;
        if (seen_transforms & bit) != 0 {
            return Err(format!("duplicate VP8L transform {ttype}"));
        }
        seen_transforms |= bit;
        match ttype {
            VP8L_TRANSFORM_PREDICTOR => {
                let size_bits = (br.read_bits(3)? as usize) + 2;
                let block_size = 1usize << size_bits;
                let bw = w.div_ceil(block_size);
                let bh = h.div_ceil(block_size);
                let mode_rgba = read_vp8l_image_data(&mut br, bw * bh, false)?;
                let mut modes = Vec::with_capacity(bw * bh);
                for px in mode_rgba.as_chunks::<4>().0 {
                    modes.push(px[1]);
                }
                transforms.push(Vp8lTransform::Predictor {
                    size_bits,
                    bw,
                    modes,
                });
            }
            VP8L_TRANSFORM_SUBTRACT_GREEN => {
                transforms.push(Vp8lTransform::SubtractGreen);
            }
            other => {
                return Err(format!("unsupported VP8L transform {other}"));
            }
        }
    }

    let mut rgba = read_vp8l_image_data(&mut br, pixel_count, true)?;

    for transform in transforms.into_iter().rev() {
        match transform {
            Vp8lTransform::SubtractGreen => {
                for px in rgba.as_chunks_mut::<4>().0 {
                    px[0] = px[0].wrapping_add(px[1]);
                    px[2] = px[2].wrapping_add(px[1]);
                }
            }
            Vp8lTransform::Predictor {
                size_bits,
                bw,
                modes,
            } => {
                for y in 0..h {
                    let row = y * w;
                    for x in 0..w {
                        let idx = row + x;
                        let pred = if y == 0 && x == 0 {
                            [0, 0, 0, 255]
                        } else if y == 0 {
                            rgba_pixel_at(&rgba, idx - 1)
                        } else if x == 0 {
                            rgba_pixel_at(&rgba, idx - w)
                        } else {
                            let mode = modes[(y >> size_bits) * bw + (x >> size_bits)];
                            vp8l_predict_pixel(
                                mode,
                                rgba_pixel_at(&rgba, idx - 1),
                                rgba_pixel_at(&rgba, idx - w),
                                rgba_pixel_at(&rgba, idx - w + 1),
                                rgba_pixel_at(&rgba, idx - w - 1),
                            )?
                        };
                        let base = idx * 4;
                        rgba[base] = rgba[base].wrapping_add(pred[0]);
                        rgba[base + 1] = rgba[base + 1].wrapping_add(pred[1]);
                        rgba[base + 2] = rgba[base + 2].wrapping_add(pred[2]);
                        rgba[base + 3] = rgba[base + 3].wrapping_add(pred[3]);
                    }
                }
            }
        }
    }

    Ok((rgba, width, height))
}

fn write_vp8l_image_data(bw: &mut BitWriter, pixels: &[[u8; 4]], is_main_image: bool) {
    let mut g_counts = [0u32; 280];
    let mut r_counts = [0u32; 256];
    let mut b_counts = [0u32; 256];
    let mut a_counts = [0u32; 256];
    for &[r, g, b, a] in pixels {
        g_counts[usize::from(g)] += 1;
        r_counts[usize::from(r)] += 1;
        b_counts[usize::from(b)] += 1;
        a_counts[usize::from(a)] += 1;
    }

    bw.write_bits(0, 1);
    if is_main_image {
        bw.write_bits(0, 1);
    }

    let g_table = write_vp8l_prefix_code(bw, &g_counts);
    let r_table = write_vp8l_prefix_code(bw, &r_counts);
    let b_table = write_vp8l_prefix_code(bw, &b_counts);
    let a_table = write_vp8l_prefix_code(bw, &a_counts);
    let mut dist_counts = [0u32; 40];
    dist_counts[0] = 1;
    let _ = write_vp8l_prefix_code(bw, &dist_counts);

    for &[r, g, b, a] in pixels {
        g_table.write(bw, usize::from(g));
        r_table.write(bw, usize::from(r));
        b_table.write(bw, usize::from(b));
        a_table.write(bw, usize::from(a));
    }
}

fn read_vp8l_image_data(
    br: &mut BitReader<'_>,
    pixel_count: usize,
    is_main_image: bool,
) -> Result<Vec<u8>, String> {
    if br.read_bits(1)? != 0 {
        return Err("VP8L color cache not handled on fast path".to_owned());
    }
    if is_main_image && br.read_bits(1)? != 0 {
        return Err("VP8L meta prefix codes not handled on fast path".to_owned());
    }

    let g_dec = read_vp8l_prefix_code(br, 280)?;
    let r_dec = read_vp8l_prefix_code(br, 256)?;
    let b_dec = read_vp8l_prefix_code(br, 256)?;
    let a_dec = read_vp8l_prefix_code(br, 256)?;
    let _d_dec = read_vp8l_prefix_code(br, 40)?;

    let mut rgba = Vec::with_capacity(pixel_count * 4);
    for _ in 0..pixel_count {
        let g = g_dec.decode(br)?;
        if g >= 256 {
            return Err("VP8L LZ77 symbol not handled on fast path".to_owned());
        }
        let r = r_dec.decode(br)?;
        let b = b_dec.decode(br)?;
        let a = a_dec.decode(br)?;
        rgba.push(r as u8);
        rgba.push(g as u8);
        rgba.push(b as u8);
        rgba.push(a as u8);
    }
    Ok(rgba)
}

struct BitWriter {
    buf: Vec<u8>,
    acc: u64,
    bits: u32,
}

impl BitWriter {
    fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
            acc: 0,
            bits: 0,
        }
    }

    #[inline]
    fn write_bits(&mut self, val: u32, nbits: u8) {
        if nbits == 0 {
            return;
        }
        let mask = (1u64 << nbits) - 1;
        self.acc |= (u64::from(val) & mask) << self.bits;
        self.bits += u32::from(nbits);
        while self.bits >= 8 {
            self.buf.push((self.acc & 0xff) as u8);
            self.acc >>= 8;
            self.bits -= 8;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.buf.push((self.acc & 0xff) as u8);
        }
        self.buf
    }
}

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    acc: u64,
    bits: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            acc: 0,
            bits: 0,
        }
    }

    fn refill(&mut self, needed: u32) {
        while self.bits < needed && self.byte_pos < self.data.len() {
            self.acc |= u64::from(self.data[self.byte_pos]) << self.bits;
            self.byte_pos += 1;
            self.bits += 8;
        }
    }

    fn read_bits(&mut self, nbits: u8) -> Result<u32, String> {
        let need = u32::from(nbits);
        if need == 0 {
            return Ok(0);
        }
        self.refill(need);
        if self.bits < need {
            return Err("unexpected EOF in VP8L bitstream".to_owned());
        }
        let mask = (1u64 << need) - 1;
        let val = (self.acc & mask) as u32;
        self.acc >>= need;
        self.bits -= need;
        Ok(val)
    }
}

struct PrefixEncodeTable {
    codes: Vec<u32>,
    lengths: Vec<u8>,
}

impl PrefixEncodeTable {
    #[inline]
    fn write(&self, bw: &mut BitWriter, sym: usize) {
        bw.write_bits(self.codes[sym], self.lengths[sym]);
    }
}

#[inline]
fn reverse_bits(mut val: u32, nbits: u8) -> u32 {
    let mut out = 0u32;
    for _ in 0..nbits {
        out = (out << 1) | (val & 1);
        val >>= 1;
    }
    out
}

fn build_limited_huffman_lengths(counts: &[u32], max_bits: u8) -> Vec<u8> {
    let n = counts.len();
    let mut active: Vec<(usize, u64)> = counts
        .iter()
        .enumerate()
        .filter_map(|(s, &c)| (c > 0).then_some((s, u64::from(c))))
        .collect();
    if active.is_empty() {
        return vec![0u8; n];
    }
    if active.len() == 1 {
        let mut lens = vec![0u8; n];
        lens[active[0].0] = 1;
        return lens;
    }

    loop {
        let mut heap: BinaryHeap<Reverse<(u64, usize)>> = BinaryHeap::new();
        let mut left = Vec::with_capacity(active.len() * 2);
        let mut right = Vec::with_capacity(active.len() * 2);
        let mut sym_of = Vec::with_capacity(active.len() * 2);
        for &(s, c) in &active {
            let id = left.len();
            left.push(usize::MAX);
            right.push(usize::MAX);
            sym_of.push(s);
            heap.push(Reverse((c, id)));
        }
        while heap.len() > 1 {
            let Reverse((w1, i1)) = heap.pop().expect("heap len > 1");
            let Reverse((w2, i2)) = heap.pop().expect("heap len > 0");
            let id = left.len();
            left.push(i1);
            right.push(i2);
            sym_of.push(usize::MAX);
            heap.push(Reverse((w1 + w2, id)));
        }
        let root = heap.pop().expect("non-empty heap").0.1;
        let mut lens = vec![0u8; n];
        let mut max_depth = 0u8;
        let mut stack = vec![(root, 0u8)];
        while let Some((node, depth)) = stack.pop() {
            if sym_of[node] != usize::MAX {
                lens[sym_of[node]] = depth;
                max_depth = max_depth.max(depth);
            } else {
                stack.push((left[node], depth + 1));
                stack.push((right[node], depth + 1));
            }
        }
        if max_depth <= max_bits {
            return lens;
        }
        for (_, w) in &mut active {
            *w = ((*w + 1) >> 1).max(1);
        }
    }
}

fn canonical_lsb_codes(lengths: &[u8], max_bits: usize) -> Vec<u32> {
    let mut bl_count = vec![0u32; max_bits + 1];
    for &l in lengths {
        if l > 0 {
            bl_count[usize::from(l)] += 1;
        }
    }
    let mut next_code = vec![0u32; max_bits + 1];
    let mut code = 0u32;
    for bits in 1..=max_bits {
        code = (code + bl_count[bits - 1]) << 1;
        next_code[bits] = code;
    }
    let mut out = vec![0u32; lengths.len()];
    for (sym, &l) in lengths.iter().enumerate() {
        if l > 0 {
            let msb = next_code[usize::from(l)];
            next_code[usize::from(l)] += 1;
            out[sym] = reverse_bits(msb, l);
        }
    }
    out
}

fn write_vp8l_prefix_code(bw: &mut BitWriter, counts: &[u32]) -> PrefixEncodeTable {
    let n = counts.len();
    let mut active: Vec<usize> = counts
        .iter()
        .enumerate()
        .filter_map(|(s, &c)| (c > 0).then_some(s))
        .collect();
    if active.is_empty() {
        active.push(0);
    }

    if active.len() <= 2 && active.iter().all(|&s| s < 256) {
        bw.write_bits(1, 1);
        let mut codes = vec![0u32; n];
        let mut lengths = vec![0u8; n];
        let s0 = active[0];
        if active.len() == 1 {
            bw.write_bits(0, 1);
            if s0 < 2 {
                bw.write_bits(0, 1);
                bw.write_bits(s0 as u32, 1);
            } else {
                bw.write_bits(1, 1);
                bw.write_bits(s0 as u32, 8);
            }
            codes[s0] = 0;
            lengths[s0] = 0;
        } else {
            let s1 = active[1];
            bw.write_bits(1, 1);
            if s0 < 2 {
                bw.write_bits(0, 1);
                bw.write_bits(s0 as u32, 1);
            } else {
                bw.write_bits(1, 1);
                bw.write_bits(s0 as u32, 8);
            }
            bw.write_bits(s1 as u32, 8);
            codes[s0] = 0;
            lengths[s0] = 1;
            codes[s1] = 1;
            lengths[s1] = 1;
        }
        return PrefixEncodeTable { codes, lengths };
    }

    bw.write_bits(0, 1);
    let lengths = build_limited_huffman_lengths(counts, 15);
    let codes = canonical_lsb_codes(&lengths, 15);

    let mut rle: Vec<(usize, u8, u32)> = Vec::with_capacity(n);
    let mut i = 0usize;
    let mut prev_nonzero = 8u8;
    while i < n {
        let len = lengths[i];
        let mut run = 1usize;
        while i + run < n && lengths[i + run] == len {
            run += 1;
        }
        if len == 0 {
            let mut rem = run;
            while rem > 0 {
                if rem >= 11 {
                    let take = rem.min(138);
                    rle.push((18, 7, (take - 11) as u32));
                    rem -= take;
                } else if rem >= 3 {
                    let take = rem.min(10);
                    rle.push((17, 3, (take - 3) as u32));
                    rem -= take;
                } else {
                    rle.push((0, 0, 0));
                    rem -= 1;
                }
            }
        } else {
            let mut rem = run;
            if len != prev_nonzero {
                rle.push((usize::from(len), 0, 0));
                prev_nonzero = len;
                rem -= 1;
            }
            while rem > 0 {
                if rem >= 3 {
                    let take = rem.min(6);
                    rle.push((16, 2, (take - 3) as u32));
                    rem -= take;
                } else {
                    rle.push((usize::from(len), 0, 0));
                    rem -= 1;
                }
            }
        }
        i += run;
    }

    let mut cl_counts = [0u32; 19];
    for &(sym, _, _) in &rle {
        cl_counts[sym] += 1;
    }
    let cl_active_count = cl_counts.iter().filter(|&&c| c > 0).count();
    let cl_lengths = build_limited_huffman_lengths(&cl_counts, 7);
    let cl_codes = canonical_lsb_codes(&cl_lengths, 7);

    let last_nonzero = VP8L_CODE_LENGTH_ORDER
        .iter()
        .rposition(|&sym| cl_lengths[sym] > 0)
        .unwrap_or(0);
    let num_code_lengths = (last_nonzero + 1).max(4);
    bw.write_bits((num_code_lengths - 4) as u32, 4);
    for &sym in &VP8L_CODE_LENGTH_ORDER[..num_code_lengths] {
        bw.write_bits(u32::from(cl_lengths[sym]), 3);
    }

    bw.write_bits(0, 1);
    for &(sym, extra_bits, extra_val) in &rle {
        if cl_active_count > 1 {
            bw.write_bits(cl_codes[sym], cl_lengths[sym]);
        }
        if extra_bits > 0 {
            bw.write_bits(extra_val, extra_bits);
        }
    }

    PrefixEncodeTable { codes, lengths }
}

enum PrefixDecoder {
    Single(usize),
    Canonical {
        max_len: usize,
        by_len: Vec<(u32, Vec<usize>)>,
    },
}

impl PrefixDecoder {
    fn from_lengths(lengths: &[u8], max_bits: usize) -> Result<Self, String> {
        let active: Vec<usize> = lengths
            .iter()
            .enumerate()
            .filter_map(|(s, &l)| (l > 0).then_some(s))
            .collect();
        if active.is_empty() {
            return Err("empty VP8L Huffman table".to_owned());
        }
        if active.len() == 1 {
            return Ok(Self::Single(active[0]));
        }

        let mut by_len: Vec<(u32, Vec<usize>)> = vec![(0, Vec::new()); max_bits + 1];
        let mut max_len = 0usize;
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let lu = usize::from(l);
                if lu > max_bits {
                    return Err(format!("VP8L code length {lu} exceeds {max_bits}"));
                }
                by_len[lu].1.push(sym);
                max_len = max_len.max(lu);
            }
        }
        let mut code = 0u32;
        for bits in 1..=max_len {
            code = (code + by_len[bits - 1].1.len() as u32) << 1;
            by_len[bits].0 = code;
        }
        Ok(Self::Canonical { max_len, by_len })
    }

    fn decode(&self, br: &mut BitReader<'_>) -> Result<usize, String> {
        match self {
            Self::Single(sym) => Ok(*sym),
            Self::Canonical { max_len, by_len } => {
                let mut code = 0u32;
                for (first, syms) in by_len.iter().take(*max_len + 1).skip(1) {
                    code = (code << 1) | br.read_bits(1)?;
                    if !syms.is_empty() && code >= *first {
                        let offset = (code - *first) as usize;
                        if offset < syms.len() {
                            return Ok(syms[offset]);
                        }
                    }
                }
                Err("invalid VP8L Huffman code".to_owned())
            }
        }
    }
}

fn read_vp8l_prefix_code(
    br: &mut BitReader<'_>,
    alphabet_size: usize,
) -> Result<PrefixDecoder, String> {
    let is_simple = br.read_bits(1)?;
    if is_simple == 1 {
        let num_symbols_m1 = br.read_bits(1)?;
        let is_first_8bits = br.read_bits(1)?;
        let sym0 = br.read_bits(if is_first_8bits == 1 { 8 } else { 1 })? as usize;
        if num_symbols_m1 == 0 {
            return Ok(PrefixDecoder::Single(sym0));
        }
        let sym1 = br.read_bits(8)? as usize;
        let mut by_len = vec![(0u32, Vec::new()); 2];
        by_len[1] = (0, vec![sym0, sym1]);
        return Ok(PrefixDecoder::Canonical { max_len: 1, by_len });
    }

    let num_code_lengths = (br.read_bits(4)? as usize) + 4;
    if num_code_lengths > VP8L_CODE_LENGTH_ORDER.len() {
        return Err(format!("invalid VP8L num_code_lengths {num_code_lengths}"));
    }
    let mut cl_lengths = [0u8; 19];
    for &sym in &VP8L_CODE_LENGTH_ORDER[..num_code_lengths] {
        cl_lengths[sym] = br.read_bits(3)? as u8;
    }
    let cl_dec = PrefixDecoder::from_lengths(&cl_lengths, 7)?;

    let max_symbol = if br.read_bits(1)? == 1 {
        let length_nbits = 2 + 2 * (br.read_bits(3)? as u8);
        let ms = (br.read_bits(length_nbits)? as usize) + 2;
        if ms > alphabet_size {
            return Err(format!("VP8L max_symbol {ms} exceeds {alphabet_size}"));
        }
        ms
    } else {
        alphabet_size
    };

    let mut lengths = vec![0u8; alphabet_size];
    let mut prev_nonzero = 8u8;
    let mut idx = 0usize;
    let mut rem_tokens = max_symbol;
    while idx < alphabet_size && rem_tokens > 0 {
        rem_tokens -= 1;
        let code = cl_dec.decode(br)?;
        match code {
            0..=15 => {
                lengths[idx] = code as u8;
                if code > 0 {
                    prev_nonzero = code as u8;
                }
                idx += 1;
            }
            16 => {
                let repeat = (br.read_bits(2)? as usize) + 3;
                if idx + repeat > alphabet_size {
                    return Err("VP8L code-length repeat 16 overflow".to_owned());
                }
                for _ in 0..repeat {
                    lengths[idx] = prev_nonzero;
                    idx += 1;
                }
            }
            17 => {
                let repeat = (br.read_bits(3)? as usize) + 3;
                if idx + repeat > alphabet_size {
                    return Err("VP8L code-length repeat 17 overflow".to_owned());
                }
                idx += repeat;
            }
            18 => {
                let repeat = (br.read_bits(7)? as usize) + 11;
                if idx + repeat > alphabet_size {
                    return Err("VP8L code-length repeat 18 overflow".to_owned());
                }
                idx += repeat;
            }
            other => return Err(format!("unexpected VP8L code-length symbol {other}")),
        }
    }
    PrefixDecoder::from_lengths(&lengths, 15)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::project::db;

    fn make_pattern_rgba(w: u32, h: u32, with_alpha: bool) -> Vec<u8> {
        let mut rgba = Vec::with_capacity((w as usize) * (h as usize) * 4);
        for y in 0..h {
            for x in 0..w {
                let r = ((x * 13 + y * 5) % 256) as u8;
                let g = ((x * 3 + y * 17 + 40) % 256) as u8;
                let b = ((x * 7 + y * 11 + 90) % 256) as u8;
                let a = if with_alpha {
                    ((x * 19 + y * 23) % 256) as u8
                } else {
                    255
                };
                rgba.extend_from_slice(&[r, g, b, a]);
            }
        }
        rgba
    }

    fn init_test_folder() -> (tempfile::TempDir, folder::Folder) {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join(db::DB);
        db::create(&db_path, &db::Stored::default(), &[], &[]).unwrap();
        db::set_identity(
            &mut db::open(&db_path).unwrap(),
            &db_path,
            "test-crop",
            "Test Crop",
            None,
        )
        .unwrap();
        let folder = folder::Folder::at(dir.path());
        (dir, folder)
    }

    #[test]
    fn compute_crop_rect_exact_pixel_math_and_clamping() {
        assert_eq!(
            compute_crop_rect(
                1000,
                800,
                CropRect {
                    x: 0.1,
                    y: 0.05,
                    w: 0.8,
                    h: 0.9,
                }
            )
            .unwrap(),
            (100, 40, 800, 720)
        );
        assert_eq!(
            compute_crop_rect(
                640,
                480,
                CropRect {
                    x: 0.0,
                    y: 0.0,
                    w: 1.0,
                    h: 1.0,
                }
            )
            .unwrap(),
            (0, 0, 640, 480)
        );
        // Right/bottom edge within 1e-6 floating-point tolerance clamps cleanly inside source bounds.
        assert_eq!(
            compute_crop_rect(
                1000,
                1000,
                CropRect {
                    x: 0.2,
                    y: 0.25,
                    w: 0.800_000_5,
                    h: 0.750_000_5,
                }
            )
            .unwrap(),
            (200, 250, 800, 750)
        );
        // Tiny sub-pixel crop near far edge clamps safely to at least 1x1 inside source bounds.
        assert_eq!(
            compute_crop_rect(
                100,
                100,
                CropRect {
                    x: 0.999,
                    y: 0.999,
                    w: 0.001,
                    h: 0.001,
                }
            )
            .unwrap(),
            (99, 99, 1, 1)
        );
    }

    #[test]
    fn crop_rect_validation_rejects_invalid_nan_and_out_of_bounds() {
        let invalid_cases = [
            CropRect {
                x: f64::NAN,
                y: 0.0,
                w: 0.5,
                h: 0.5,
            },
            CropRect {
                x: 0.0,
                y: f64::INFINITY,
                w: 0.5,
                h: 0.5,
            },
            CropRect {
                x: -0.01,
                y: 0.0,
                w: 0.5,
                h: 0.5,
            },
            CropRect {
                x: 0.0,
                y: -0.1,
                w: 0.5,
                h: 0.5,
            },
            CropRect {
                x: 1.0,
                y: 0.0,
                w: 0.1,
                h: 0.5,
            },
            CropRect {
                x: 0.0,
                y: 1.0,
                w: 0.5,
                h: 0.1,
            },
            CropRect {
                x: 0.0,
                y: 0.0,
                w: 0.0,
                h: 0.5,
            },
            CropRect {
                x: 0.0,
                y: 0.0,
                w: 0.5,
                h: -0.2,
            },
            CropRect {
                x: 0.0,
                y: 0.0,
                w: 1.1,
                h: 0.5,
            },
            CropRect {
                x: 0.5,
                y: 0.0,
                w: 0.6,
                h: 0.5,
            },
            CropRect {
                x: 0.0,
                y: 0.5,
                w: 0.5,
                h: 0.6,
            },
        ];
        for rect in invalid_cases {
            let err = compute_crop_rect(512, 512, rect).unwrap_err();
            assert_eq!(err.kind, Kind::Validation);
            assert_eq!(err.code, "crop_invalid");
        }
        let empty = compute_crop_rect(
            0,
            512,
            CropRect {
                x: 0.0,
                y: 0.0,
                w: 1.0,
                h: 1.0,
            },
        )
        .unwrap_err();
        assert_eq!(empty.kind, Kind::Validation);
        assert_eq!(empty.code, "crop_image_empty");
    }

    #[test]
    fn lossless_webp_crop_round_trip_preserves_rgb_and_alpha_exactly() {
        for with_alpha in [false, true] {
            let src_w = 40u32;
            let src_h = 32u32;
            let src_rgba = make_pattern_rgba(src_w, src_h, with_alpha);
            let src_webp = encode_webp_rgba(&src_rgba, src_w, src_h).unwrap();

            let dir = tempfile::tempdir().unwrap();
            let src_path = dir.path().join("source.webp");
            std::fs::write(&src_path, &src_webp).unwrap();

            let rect = CropRect {
                x: 0.25,
                y: 0.25,
                w: 0.5,
                h: 0.5,
            };
            let staged = try_crop_vp8l_to_temp(&src_path, dir.path(), rect)
                .unwrap()
                .expect("VP8L fast path should handle lossless WebP");
            assert_eq!(staged.width, 20);
            assert_eq!(staged.height, 16);

            let out_bytes = std::fs::read(staged.temp.path()).unwrap();
            let (decoded, out_w, out_h) = decode_webp_lossless_rgba(&out_bytes).unwrap();
            assert_eq!((out_w, out_h), (20, 16));
            let expected = crop_rgba(&src_rgba, src_w, src_h, 10, 8, 20, 16);
            assert_eq!(
                decoded, expected,
                "lossless crop round-trip must be bit-exact (with_alpha={with_alpha})"
            );

            // Verify VP8L header alpha_is_used flag reflects source transparency accurately.
            let (_, _, header_alpha) = tools::image_header_info(staged.temp.path()).unwrap();
            assert_eq!(header_alpha, with_alpha);
        }
    }

    #[test]
    fn non_destructive_crop_creates_new_version_and_keeps_v1_intact() {
        let (_dir, folder) = init_test_folder();
        let files_dir = folder.dir.join(folder::FILES);
        let src_rgba = make_pattern_rgba(32, 24, true);
        let src_webp = encode_webp_rgba(&src_rgba, 32, 24).unwrap();
        let v1_staged = stage_webp_bytes(&files_dir, &src_webp, 32, 24).unwrap();
        let mut v1_kept = folder
            .take_held(v1_staged.temp.path(), &v1_staged.sha256)
            .unwrap();
        v1_kept.file.width = 32;
        v1_kept.file.height = 24;
        v1_kept.file.shape_only = true;

        // Seed box "hero" as an imported constant image at v1.
        folder
            .act(|| {
                folder.edit(|written| written.constant("hero", &v1_kept.file.sha256))?;
                folder.update_lock(|lock| {
                    let row = lock.files.entry(v1_kept.file.sha256.clone()).or_default();
                    (row.sha256, row.path, row.here) =
                        (v1_kept.file.sha256.clone(), v1_kept.file.path.clone(), true);
                    lock.joined_import(
                        "hero",
                        "image",
                        folder::Files::from([("image".to_owned(), v1_kept.file.sha256.clone())]),
                    );
                })?;
                folder.keep_shapes([&v1_kept])?;
                folder.edit(|written| written.selected("hero", 1, &v1_kept.file.sha256))?;
                Ok(())
            })
            .unwrap();

        // Crop v1 to center half -> should create v2 while keeping v1 untouched.
        let doc = Doc::load(&folder).unwrap();
        let lock = folder.lock().unwrap();
        let stand = doc.stand(&lock);
        let idx = doc.find("hero").unwrap();
        let (resolved_sha, resolved_path) =
            resolve_source_image(&folder, &doc, &lock, &stand, idx, None).unwrap();
        assert_eq!(resolved_sha, v1_kept.file.sha256);

        let v2_staged = try_crop_vp8l_to_temp(
            &resolved_path,
            &files_dir,
            CropRect {
                x: 0.25,
                y: 0.25,
                w: 0.5,
                h: 0.5,
            },
        )
        .unwrap()
        .unwrap();
        let (v2_resp, _) = persist_cropped_staged(&folder, "hero", &v2_staged).unwrap();
        assert_eq!(v2_resp.version, 2);
        assert_eq!(v2_resp.width, 16);
        assert_eq!(v2_resp.height, 12);
        assert_ne!(v2_resp.sha256, v1_kept.file.sha256);

        // Verify v1 is still intact and v2 is now selected/standing.
        let doc_after = Doc::load(&folder).unwrap();
        let lock_after = folder.lock().unwrap();
        let held = lock_after.asset("hero").unwrap();
        assert_eq!(held.versions.len(), 2);
        assert_eq!(held.versions[0].number, 1);
        assert!(held.versions[0].imported);
        assert_eq!(held.versions[0].main(), Some(&v1_kept.file.sha256));
        assert_eq!(held.versions[1].number, 2);
        assert!(!held.versions[1].imported);
        assert_eq!(held.versions[1].main(), Some(&v2_resp.sha256));

        let hero_asset = &doc_after.assets[doc_after.find("hero").unwrap()];
        assert_eq!(hero_asset.selected_version, Some(2));
        let stand_after = doc_after.stand(&lock_after);
        assert_eq!(
            stand_after[doc_after.find("hero").unwrap()].version(),
            Some(2)
        );

        // Verify v1's file bytes on disk were never modified.
        let v1_disk = folder
            .path(&lock_after.files[&v1_kept.file.sha256].path)
            .unwrap();
        assert_eq!(std::fs::read(v1_disk).unwrap(), src_webp);

        // Verify explicit version=1 crop creates v3 while keeping v1 and v2 intact.
        let (v1_again_sha, v1_again_path) = resolve_source_image(
            &folder,
            &doc_after,
            &lock_after,
            &stand_after,
            doc_after.find("hero").unwrap(),
            Some(1),
        )
        .unwrap();
        assert_eq!(v1_again_sha, v1_kept.file.sha256);
        let v3_staged = try_crop_vp8l_to_temp(
            &v1_again_path,
            &files_dir,
            CropRect {
                x: 0.0,
                y: 0.0,
                w: 0.5,
                h: 1.0,
            },
        )
        .unwrap()
        .unwrap();
        let (v3_resp, _) = persist_cropped_staged(&folder, "hero", &v3_staged).unwrap();
        assert_eq!(v3_resp.version, 3);
        assert_eq!(v3_resp.width, 16);
        assert_eq!(v3_resp.height, 24);
        let lock_after_v3 = folder.lock().unwrap();
        let held_after_v3 = lock_after_v3.asset("hero").unwrap();
        assert_eq!(held_after_v3.versions.len(), 3);
        assert!(!held_after_v3.versions[2].imported);
    }
}

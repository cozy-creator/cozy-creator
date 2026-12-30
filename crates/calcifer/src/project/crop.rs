//! `POST /v1/projects/{id}/assets/{name}/crop`: instant non-destructive lossless image crop
//! (Owner decision 2026-12-13, `#4465` Phase 1; unified onto `strassen-media` in cl-1365).
//!
//! Decodes the asset's full-resolution image via `strassen-media` (header-first 200 MP pixel cap,
//! pure-Rust fast paths for PNG/VP8L WebP/PPM/PAM, and hardened `ffmpeg` with EXIF orientation
//! preservation for JPEG/lossy-WebP/VP8X/GIF/TIFF/BMP), crops to the exact integer pixel
//! rectangle, encodes lossless `.webp` via `strassen-media::encode_webp_rgba` (preserving alpha if
//! present), and commits the result as a new version on the same asset while keeping `v1` and all
//! prior versions intact.
use std::{
    cell::Cell,
    io::Write as _,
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
use strassen_media::{
    MediaError,
    image::{
        ImageFormat, PixelLayout, check_pixel_limit, decode_image_file_with_ffmpeg,
        encode_webp_rgba, probe_file,
    },
};

use super::{Doc, folder, format, history, host::Host, thumbs, vault};
use crate::api::{Api, Refusal, parse};

/// Tolerance for `x + w <= 1.0` and `y + h <= 1.0` floating-point rounding.
const CROP_BOUND_EPS: f64 = 1e-6;

#[derive(Debug, Deserialize)]
struct CropAssetRequest {
    /// Optional explicit version number to crop; defaults to the asset's standing version.
    #[serde(default)]
    version: Option<u32>,
    /// An upscale's id, where that's what is shown: it's cut in place of its take's own file.
    #[serde(default)]
    upscale: Option<String>,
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
    upscale: Option<&str>,
) -> Result<(String, PathBuf), Error> {
    let asset = &doc.assets[i];
    let files = match version {
        _ if let Some(id) = upscale => {
            lock.asset(&asset.name).and_then(|held| held.upscale(id)).ok_or_else(|| super::upscales::unknown(&asset.name))?.files.clone()
        }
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
        resolve_source_image(&project.folder, &doc, &lock, &stand, i, asked.version, asked.upscale.as_deref())
            .map_err(Refusal)?;

    let files_dir = project.folder.dir.join(folder::FILES);

    // Probe header first on the blocking pool: refuse >200 MP bombs immediately before touching
    // ffmpeg, and determine whether the format likely needs Calcifer's pinned ffmpeg binary.
    let root_for_probe = project.root.clone();
    let source_for_probe = source_path.clone();
    let needs_ffmpeg = tokio::task::spawn_blocking(move || -> Result<bool, Error> {
        vault::require_path(&root_for_probe)?;
        let header = probe_file(&source_for_probe);
        if let Some(hdr) = header {
            let label = source_for_probe
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| source_for_probe.display().to_string());
            check_pixel_limit(hdr.width, hdr.height, &label).map_err(map_media_error)?;
            Ok(!matches!(
                hdr.format,
                ImageFormat::Png | ImageFormat::WebpVp8l | ImageFormat::Ppm | ImageFormat::Pam
            ))
        } else {
            Ok(true)
        }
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

    let ffmpeg_bin = if needs_ffmpeg {
        vault::require_path(&project.root).map_err(Refusal)?;
        let (ffmpeg, _) = Host::new(&api).ffmpeg().await.map_err(Refusal)?;
        Some(ffmpeg)
    } else {
        platform::tools::ffmpeg(&api.machines.hubs.home().tools(), &crate::tools::path())
            .map(|(found, _)| found.path)
    };

    let root_for_crop = project.root.clone();
    let source_for_crop = source_path.clone();
    let files_dir_for_crop = files_dir.clone();
    let staged = tokio::task::spawn_blocking(move || {
        vault::require_path(&root_for_crop)?;
        crop_image_to_temp(&source_for_crop, &files_dir_for_crop, rect, ffmpeg_bin.as_deref())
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

    vault::require_path(&project.root).map_err(Refusal)?;
    let (response, stored_path) =
        persist_cropped_staged(&project.folder, &canonical_name, staged).map_err(Refusal)?;

    if let Some(path) = stored_path {
        thumbs::landed(path, &response.sha256, "image", 0.0, false);
    }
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
    /// The share of its pixels that are fully transparent.
    transparent: f64,
}

fn map_media_error(err: MediaError) -> Error {
    if err.is_image_too_large() {
        return Error::new(Kind::Validation, "image_too_large", err.to_string());
    }
    Error::new(
        Kind::Validation,
        "crop_decode_failed",
        format!("Cozy couldn't crop this image: {err}."),
    )
}

/// Decodes `source_path` via `strassen-media` (enforcing the 200 MP header limit and preserving
/// EXIF orientation), crops to `rect`, encodes lossless WebP via `strassen-media::encode_webp_rgba`,
/// and stages the output inside `files_dir` (staying inside encrypted project mounts).
fn crop_image_to_temp(
    source_path: &FsPath,
    files_dir: &FsPath,
    rect: CropRect,
    ffmpeg_bin: Option<&FsPath>,
) -> Result<StagedCrop, Error> {
    let (src_w, src_h, rgba) =
        decode_image_file_with_ffmpeg(source_path, PixelLayout::Rgba, ffmpeg_bin)
            .map_err(map_media_error)?;
    let (px_x, px_y, px_w, px_h) = compute_crop_rect(src_w, src_h, rect)?;
    let cropped = crop_rgba(&rgba, src_w, src_h, px_x, px_y, px_w, px_h);
    let encoded = encode_webp_rgba(&cropped, px_w, px_h).map_err(|why| {
        Error::new(
            Kind::Validation,
            "crop_encode_failed",
            format!("Cozy couldn't encode the cropped image: {why}."),
        )
    })?;
    let clear = cropped.as_chunks::<4>().0.iter().filter(|px| px[3] == 0).count();
    let transparent = clear as f64 / (f64::from(px_w) * f64::from(px_h));
    stage_webp_bytes(files_dir, &encoded, px_w, px_h, transparent)
}

fn stage_webp_bytes(
    files_dir: &FsPath,
    bytes: &[u8],
    width: u32,
    height: u32,
    transparent: f64,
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
        transparent,
    })
}

/// Moves `staged` into `files/<hex>.webp`, appends it as a new non-destructive version on
/// `canonical_name` (promoting any unnumbered constant `pin` to `v1` first), records Undo history,
/// updates the standing/selected version to the new version, and commits via `folder.act` (which
/// also emits `project_changed` SSE updates).
fn persist_cropped_staged(
    folder: &folder::Folder,
    canonical_name: &str,
    staged: StagedCrop,
) -> Result<(CropAssetResponse, Option<PathBuf>), Error> {
    let mut kept = crate::store::blocking(|| folder.take_staged(staged.temp, staged.sha256))
        .map_err(|why| {
            Error::new(
                Kind::Validation,
                "crop_store_failed",
                format!("Cozy couldn't store the cropped image: {why}."),
            )
        })?;
    // All there is to measure of a picture: nothing reads the file again, or writes to the project once more, to find it out.
    kept.file.width = u64::from(staged.width);
    kept.file.height = u64::from(staged.height);
    kept.file.alpha = staged.transparent;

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

#[cfg(test)]
mod tests {
    use strassen_media::image::decode_webp_lossless_rgba;

    use super::*;
    use crate::project::{db, tools};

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
            let staged = crop_image_to_temp(&src_path, dir.path(), rect, None)
                .expect("strassen-media should crop lossless WebP directly");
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
    fn cl_1365_crop_refuses_webp_bomb_and_handles_exif_rotated_jpeg() {
        let dir = tempfile::tempdir().unwrap();

        // 1. Crafted ~30-byte WebP VP8L declaring 16384x16384 (268.4 MP > 200 MP) is refused immediately.
        let mut vp8l = vec![0x2fu8];
        let bits: u32 = 16_383 | (16_383 << 14);
        vp8l.extend_from_slice(&bits.to_le_bytes());
        vp8l.extend_from_slice(&[0u8; 8]);
        let riff_size = (4 + 8 + vp8l.len() + (vp8l.len() & 1)) as u32;
        let mut bomb = Vec::new();
        bomb.extend_from_slice(b"RIFF");
        bomb.extend_from_slice(&riff_size.to_le_bytes());
        bomb.extend_from_slice(b"WEBP");
        bomb.extend_from_slice(b"VP8L");
        bomb.extend_from_slice(&(vp8l.len() as u32).to_le_bytes());
        bomb.extend_from_slice(&vp8l);
        if vp8l.len() & 1 == 1 {
            bomb.push(0);
        }
        let bomb_path = dir.path().join("bomb.webp");
        std::fs::write(&bomb_path, &bomb).unwrap();

        let err = crop_image_to_temp(
            &bomb_path,
            dir.path(),
            CropRect {
                x: 0.0,
                y: 0.0,
                w: 0.5,
                h: 0.5,
            },
            None,
        )
        .err()
        .expect("16384x16384 WebP bomb must be refused");
        assert_eq!(err.kind, Kind::Validation);
        assert_eq!(err.code, "image_too_large");

        // 2. EXIF orientation 6 (90 deg CW) JPEG (coded 16x8, top=red, bottom=blue -> upright 8x16,
        //    left=blue, right=red): cropping the right half (x=0.5, w=0.5) must produce a 4x16 red strip.
        if !strassen_media::mux::ffmpeg_available() {
            return;
        }
        let raw_jpg = dir.path().join("raw.jpg");
        let status = std::process::Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=red:s=16x4:d=1[a];color=c=blue:s=16x4:d=1[b];[a][b]vstack",
                "-frames:v",
                "1",
            ])
            .arg(&raw_jpg)
            .status()
            .unwrap();
        assert!(status.success());
        let raw = std::fs::read(&raw_jpg).unwrap();
        let mut tiff = Vec::new();
        tiff.extend_from_slice(b"II");
        tiff.extend_from_slice(&42u16.to_le_bytes());
        tiff.extend_from_slice(&8u32.to_le_bytes());
        tiff.extend_from_slice(&1u16.to_le_bytes());
        tiff.extend_from_slice(&0x0112u16.to_le_bytes());
        tiff.extend_from_slice(&3u16.to_le_bytes());
        tiff.extend_from_slice(&1u32.to_le_bytes());
        tiff.extend_from_slice(&6u32.to_le_bytes());
        tiff.extend_from_slice(&0u32.to_le_bytes());
        let mut app1 = b"Exif\0\0".to_vec();
        app1.extend_from_slice(&tiff);
        let mut rot6 = vec![0xff, 0xd8, 0xff, 0xe1];
        rot6.extend_from_slice(&((app1.len() + 2) as u16).to_be_bytes());
        rot6.extend_from_slice(&app1);
        rot6.extend_from_slice(&raw[2..]);
        let rot6_path = dir.path().join("rot6.jpg");
        std::fs::write(&rot6_path, &rot6).unwrap();

        let staged = crop_image_to_temp(
            &rot6_path,
            dir.path(),
            CropRect {
                x: 0.5,
                y: 0.0,
                w: 0.5,
                h: 1.0,
            },
            None,
        )
        .expect("EXIF-rotated JPEG crop should succeed");
        assert_eq!((staged.width, staged.height), (4, 16));
        let out_bytes = std::fs::read(staged.temp.path()).unwrap();
        let (rgba, w, h) = decode_webp_lossless_rgba(&out_bytes).unwrap();
        assert_eq!((w, h), (4, 16));
        let center = (8 * 4 + 2) * 4;
        assert!(
            rgba[center] > 180 && rgba[center + 2] < 80,
            "right half of orient-6 upright image should be red, got {:?}",
            &rgba[center..center + 4]
        );
    }

    #[test]
    fn non_destructive_crop_creates_new_version_and_keeps_v1_intact() {
        let (_dir, folder) = init_test_folder();
        let files_dir = folder.dir.join(folder::FILES);
        let src_rgba = make_pattern_rgba(32, 24, true);
        let src_webp = encode_webp_rgba(&src_rgba, 32, 24).unwrap();
        let v1_staged = stage_webp_bytes(&files_dir, &src_webp, 32, 24, 0.0).unwrap();
        let mut v1_kept = folder.take_staged(v1_staged.temp, v1_staged.sha256).unwrap();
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
            resolve_source_image(&folder, &doc, &lock, &stand, idx, None, None).unwrap();
        assert_eq!(resolved_sha, v1_kept.file.sha256);

        let v2_staged = crop_image_to_temp(
            &resolved_path,
            &files_dir,
            CropRect {
                x: 0.25,
                y: 0.25,
                w: 0.5,
                h: 0.5,
            },
            None,
        )
        .unwrap();
        let (v2_resp, _) = persist_cropped_staged(&folder, "hero", v2_staged).unwrap();
        assert_eq!(v2_resp.version, 2);
        assert_eq!(v2_resp.width, 16);
        assert_eq!(v2_resp.height, 12);
        assert_ne!(v2_resp.sha256, v1_kept.file.sha256);
        assert!(!folder.lock().unwrap().files[&v2_resp.sha256].unmeasured());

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
            None,
        )
        .unwrap();
        assert_eq!(v1_again_sha, v1_kept.file.sha256);
        let v3_staged = crop_image_to_temp(
            &v1_again_path,
            &files_dir,
            CropRect {
                x: 0.0,
                y: 0.0,
                w: 0.5,
                h: 1.0,
            },
            None,
        )
        .unwrap();
        let (v3_resp, _) = persist_cropped_staged(&folder, "hero", v3_staged).unwrap();
        assert_eq!(v3_resp.version, 3);
        assert_eq!(v3_resp.width, 16);
        assert_eq!(v3_resp.height, 24);
        let lock_after_v3 = folder.lock().unwrap();
        let held_after_v3 = lock_after_v3.asset("hero").unwrap();
        assert_eq!(held_after_v3.versions.len(), 3);
        assert!(!held_after_v3.versions[2].imported);

        // An upscale of v1 is cut from its own file, by its id.
        let take = held_after_v3.versions[0].id.clone();
        let large = encode_webp_rgba(&make_pattern_rgba(64, 48, true), 64, 48).unwrap();
        let staged = stage_webp_bytes(&files_dir, &large, 64, 48, 0.0).unwrap();
        let kept = folder.take_staged(staged.temp, staged.sha256).unwrap();
        folder.update_lock(|lock| {
            let row = lock.files.entry(kept.file.sha256.clone()).or_default();
            (row.sha256, row.path, row.here) = (kept.file.sha256.clone(), kept.file.path.clone(), true);
            let upscale_of = Some(folder::UpscaleOf { take, ..Default::default() });
            let mut version = folder::Version { id: "larger".into(), files: folder::Files::from([("image".to_owned(), kept.file.sha256.clone())]), upscale_of, ..Default::default() };
            version.number = lock.number_for("hero", "image", &version);
            lock.asset_mut("hero", "image").list(version);
        }).unwrap();
        let (doc, lock) = (Doc::load(&folder).unwrap(), folder.lock().unwrap());
        let stand = doc.stand(&lock);
        let source = |upscale| resolve_source_image(&folder, &doc, &lock, &stand, doc.find("hero").unwrap(), Some(1), upscale);
        assert_eq!(source(Some("larger")).unwrap().0, kept.file.sha256);
        assert_eq!(source(None).unwrap().0, v1_kept.file.sha256);
        assert_eq!(source(Some("gone")).unwrap_err().code, "upscale_unknown");
    }
}

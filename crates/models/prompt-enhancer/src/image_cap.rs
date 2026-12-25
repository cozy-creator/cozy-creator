//! CPU-only reference-image long-edge capping at 1024 px via `strassen-media` (`cl-1496`).
//!
//! Live RTX 4090 qualification (`kyouko`, 2026-12-23): uncapped 4 MP photos expanded to
//! 12.8k-19.9k prompt tokens (7.5-25.7s prefill) and caused empty completions on
//! `minimaxai/minimax-h3-image-pe`; capping at 1024 px on CPU keeps vision prefill bounded
//! and reliable with zero GPU lease held.

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

/// Longest-edge cap (pixels) for attached reference images sent to VLM prompt enhancers.
pub const ENHANCE_IMAGE_MAX_EDGE: u32 = 1024;

/// Saved child input file metadata matching `executor_api::SavedFile`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SavedChildFile {
    pub asset_ref: String,
    pub digest: String,
    pub media_type: String,
}

/// Result of inspecting and optionally resizing one attached reference image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CappedImage {
    /// Content digest (`sha256:<64-hex>`) passed in the child VLM request's `images` array.
    pub digest: String,
    /// Present when the image was resized and written into the parent's spool directory for
    /// `Engine::calls` (`ChildCall.saved`) adoption.
    pub saved: Option<SavedChildFile>,
    pub original_dims: (u32, u32),
    pub final_dims: (u32, u32),
    pub resized: bool,
}

/// Decode a local staged image into `(width, height, rgba8)` on CPU using `strassen-media`.
///
/// Delegates directly to [`strassen_media::decode_image_file_rgba`] so symlink rejection,
/// header-first 200 MP `MAX_IMAGE_PIXELS` bomb protection, `MAX_IMAGE_FILE_BYTES` capping,
/// pure-Rust fast paths (PNG, VP8L WebP, PPM P6, PAM P7), and EXIF-oriented `ffmpeg` fallback
/// all apply without ever reading unbounded files into RAM (`cl-1365`).
pub fn decode_rgba_file(path: &Path) -> Result<(u32, u32, Vec<u8>), String> {
    strassen_media::decode_image_file_rgba(path)
        .map_err(|e| format!("decode staged image {}: {e}", path.display()))
}

/// Inspect `path` and cap its longest edge to `max_edge` pixels on CPU using `strassen-media`.
///
/// - When `max(width, height) <= max_edge`, keeps `original_digest` untouched with zero re-encoding.
/// - When `max(width, height) > max_edge`, resizes with Lanczos-3 (`fit_resize_rgba8_lanczos`),
///   encodes PNG, writes `sha256-<hex>` into `spool_dir`, and returns a [`SavedChildFile`] so
///   `Engine::calls` adopts the resized bytes for the child VLM invocation.
pub fn cap_image_file(
    path: &Path,
    original_digest: &str,
    spool_dir: &Path,
    max_edge: u32,
) -> Result<CappedImage, String> {
    let max_edge = max_edge.max(1);
    let (w, h, rgba) = decode_rgba_file(path)?;
    if w.max(h) <= max_edge {
        return Ok(CappedImage {
            digest: original_digest.to_owned(),
            saved: None,
            original_dims: (w, h),
            final_dims: (w, h),
            resized: false,
        });
    }

    let (dw, dh, resized) = strassen_media::fit_resize_rgba8_lanczos(rgba, w, h, max_edge)
        .map_err(|e| format!("resize image ({w}x{h}) to max_edge={max_edge}: {e}"))?;
    let png = strassen_media::encode_png_rgba_auto(&resized, dw, dh)
        .map_err(|e| format!("encode resized PNG ({dw}x{dh}): {e}"))?;

    let hex_sha = hex::encode(Sha256::digest(&png));
    let digest = format!("sha256:{hex_sha}");
    fs::create_dir_all(spool_dir)
        .map_err(|e| format!("create spool dir {}: {e}", spool_dir.display()))?;
    let spool_path = spool_dir.join(format!("sha256-{hex_sha}"));
    if !spool_path.exists() {
        let tmp_path = spool_dir.join(format!(".sha256-{hex_sha}.tmp"));
        fs::write(&tmp_path, &png)
            .map_err(|e| format!("write temp resized image {}: {e}", tmp_path.display()))?;
        fs::rename(&tmp_path, &spool_path)
            .map_err(|e| format!("finalize resized image {}: {e}", spool_path.display()))?;
    }

    Ok(CappedImage {
        digest: digest.clone(),
        saved: Some(SavedChildFile {
            asset_ref: digest.clone(),
            digest,
            media_type: "image/png".to_owned(),
        }),
        original_dims: (w, h),
        final_dims: (dw, dh),
        resized: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cap_image_file_resizes_oversized_images_to_1024_and_keeps_small_images_untouched() {
        let dir = tempfile::tempdir().expect("tempdir");
        let spool = dir.path().join("spool");

        // 1. Oversized 2048x1024 lossless WebP (zero ffmpeg needed for decode) -> resized to 1024x512 PNG.
        let big_rgba = vec![120u8; 2048 * 1024 * 4];
        let big_webp =
            strassen_media::encode_webp_rgba(&big_rgba, 2048, 1024).expect("encode big webp");
        let big_path = dir.path().join("big.webp");
        fs::write(&big_path, &big_webp).expect("write big webp");
        let orig_digest = format!("sha256:{}", hex::encode(Sha256::digest(&big_webp)));

        let capped = cap_image_file(&big_path, &orig_digest, &spool, ENHANCE_IMAGE_MAX_EDGE)
            .expect("cap oversized image");
        assert!(capped.resized);
        assert_eq!(capped.original_dims, (2048, 1024));
        assert_eq!(capped.final_dims, (1024, 512));
        assert_ne!(capped.digest, orig_digest);
        let saved = capped.saved.expect("resized image must emit SavedChildFile");
        assert_eq!(saved.digest, capped.digest);
        assert_eq!(saved.asset_ref, capped.digest);
        assert_eq!(saved.media_type, "image/png");

        let hex_part = saved.digest.strip_prefix("sha256:").expect("sha256 prefix");
        let saved_bytes =
            fs::read(spool.join(format!("sha256-{hex_part}"))).expect("read saved PNG from spool");
        let hdr = strassen_media::probe_bytes(&saved_bytes).expect("probe saved PNG");
        assert_eq!((hdr.width, hdr.height), (1024, 512));

        // 2. Already <= 1024 px image -> untouched zero-copy passthrough.
        let small_rgba = vec![64u8; 640 * 480 * 4];
        let small_webp =
            strassen_media::encode_webp_rgba(&small_rgba, 640, 480).expect("encode small webp");
        let small_path = dir.path().join("small.webp");
        fs::write(&small_path, &small_webp).expect("write small webp");
        let small_digest = format!("sha256:{}", hex::encode(Sha256::digest(&small_webp)));

        let passthrough =
            cap_image_file(&small_path, &small_digest, &spool, ENHANCE_IMAGE_MAX_EDGE)
                .expect("passthrough small image");
        assert!(!passthrough.resized);
        assert_eq!(passthrough.original_dims, (640, 480));
        assert_eq!(passthrough.final_dims, (640, 480));
        assert_eq!(passthrough.digest, small_digest);
        assert!(passthrough.saved.is_none());

        // 3. Symlinks are rejected cleanly by `strassen_media::decode_image_file_rgba` (cl-1365).
        #[cfg(unix)]
        {
            let link_path = dir.path().join("link.webp");
            std::os::unix::fs::symlink(&small_path, &link_path).expect("create symlink");
            assert!(
                cap_image_file(&link_path, &small_digest, &spool, ENHANCE_IMAGE_MAX_EDGE).is_err(),
                "symlinked staged image must be rejected"
            );
        }
    }
}

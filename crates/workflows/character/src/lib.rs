//! Character preparation is a weightless Strassen package. Children own the
//! model calls. The parent only selects photographic evidence and describes poses.
#![forbid(unsafe_code)]

use std::borrow::Cow;

use cozy_model_catalog::models::{
    character::{CropInput, LookInput, PrepareInput, SPEC},
    qwen_image_2::ImageInput,
    qwen4::AskInput,
};
use cozy_plugin_spec::{ModelInputs as _, StagedMedia};
use serde::{Deserialize, Serialize};
use serde_json::json;
use strassen::prelude::*;
use strassen_media::{RoundingMode, resize_lanczos_rgba8_premultiplied};
use strassen_model::{EntrypointPrepareHints, TypedEntrypointPackage, TypedPrepareCtx};

mod expressions;
mod photos;

#[derive(Debug, Clone, Serialize, Deserialize, WireSchema)]
pub struct Sheets {
    pub body: Image,
    pub face: Image,
    pub description: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CropRect {
    pub(crate) x: u32,
    pub(crate) y: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
}

/// Minimum RGB channel value (`0..=255`) for a pixel to count as blank studio white when
/// auto-trimming generated full-body character reference sheets (`cr-677`).
const AUTO_TRIM_WHITE_MIN_CH: u8 = 240;
/// Maximum `max(R, G, B) - min(R, G, B)` spread for a pixel to count as neutral studio white.
const AUTO_TRIM_WHITE_MAX_SPREAD: u8 = 12;
/// Target white margin preserved around trimmed full-body subjects (~5% of subject span).
const BODY_AUTO_TRIM_MARGIN_FRACTION: f64 = 0.05;

#[inline]
fn is_studio_white_rgba(px: &[u8]) -> bool {
    if px[3] == 0 {
        return true;
    }
    let mn = px[0].min(px[1]).min(px[2]);
    let mx = px[0].max(px[1]).max(px[2]);
    mn >= AUTO_TRIM_WHITE_MIN_CH && (mx - mn) <= AUTO_TRIM_WHITE_MAX_SPREAD
}

fn subject_bbox_rgba8(rgba: &[u8], width: usize, height: usize) -> Option<CropRect> {
    if width == 0 || height == 0 || rgba.len() != width.checked_mul(height)?.checked_mul(4)? {
        return None;
    }
    let (mut min_x, mut min_y) = (width, height);
    let (mut max_x, mut max_y) = (0usize, 0usize);
    let mut found = false;
    for y in 0..height {
        let row = y * width * 4;
        for x in 0..width {
            let off = row + x * 4;
            if !is_studio_white_rgba(&rgba[off..off + 4]) {
                found = true;
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
        }
    }
    if !found {
        return None;
    }
    Some(CropRect {
        x: min_x as u32,
        y: min_y as u32,
        width: (max_x - min_x + 1) as u32,
        height: (max_y - min_y + 1) as u32,
    })
}

fn centered_crop_rect(
    subj: CropRect,
    out_w: usize,
    out_h: usize,
    img_w: usize,
    img_h: usize,
) -> CropRect {
    let out_w = out_w.clamp(1, img_w);
    let out_h = out_h.clamp(1, img_h);
    let cx = subj.x as usize + (subj.width as usize) / 2;
    let cy = subj.y as usize + (subj.height as usize) / 2;
    let x = cx.saturating_sub(out_w / 2).min(img_w - out_w);
    let y = cy.saturating_sub(out_h / 2).min(img_h - out_h);
    CropRect {
        x: x as u32,
        y: y as u32,
        width: out_w as u32,
        height: out_h as u32,
    }
}

#[inline]
fn snap_even_within(v: usize, limit: usize) -> usize {
    let clamped = v.clamp(1, limit);
    if clamped < limit && !clamped.is_multiple_of(2) {
        clamped + 1
    } else {
        clamped
    }
}

fn crop_panel_rgba8(rgba: &[u8], width: usize, height: usize, rect: CropRect) -> Result<Vec<u8>> {
    strassen_media::crop_rgba8(
        rgba,
        width,
        height,
        strassen_media::CropRegion {
            x: rect.x as usize,
            y: rect.y as usize,
            width: rect.width as usize,
            height: rect.height as usize,
        },
    )
    .map_err(invalid)
}

/// Auto-trim excess blank pure-white outer margins on front & back full-body panels using a
/// shared panel size so both views preserve exact 1:1 subject scale, zero aspect distortion, a
/// clean ~4–6% pure-white margin, and exact 50/50 split symmetry for `_/character/look` (`cr-677`).
fn stitch_body_panels_trimmed_rgba8(
    left: (&[u8], usize, usize),
    right: (&[u8], usize, usize),
    margin_fraction: f64,
) -> Result<(u32, u32, Vec<u8>)> {
    let (left_rgba, lw, lh) = left;
    let (right_rgba, rw, rh) = right;
    if lw == 0 || lh == 0 || rw == 0 || rh == 0 {
        return Err(invalid("Expected non-empty generated panels."));
    }
    let left_len = lw
        .checked_mul(lh)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| invalid("Left panel dimensions overflow."))?;
    let right_len = rw
        .checked_mul(rh)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| invalid("Right panel dimensions overflow."))?;
    if left_rgba.len() != left_len || right_rgba.len() != right_len {
        return Err(invalid("Panel RGBA buffer length mismatch."));
    }
    let right_norm: Cow<'_, [u8]> = if (rw, rh) == (lw, lh) {
        Cow::Borrowed(right_rgba)
    } else {
        resize_lanczos_rgba8_premultiplied(right_rgba, rw, rh, lw, lh, RoundingMode::TiesToEven)
            .map(Cow::Owned)
            .map_err(invalid)?
    };
    let (Some(lb), Some(rb)) = (
        subject_bbox_rgba8(left_rgba, lw, lh),
        subject_bbox_rgba8(&right_norm, lw, lh),
    ) else {
        return stitch_rgba8_side_by_side((left_rgba, lw, lh), (&right_norm, lw, lh), None);
    };
    let max_subj_w = (lb.width as usize).max(rb.width as usize);
    let max_subj_h = (lb.height as usize).max(rb.height as usize);
    let pad = ((max_subj_w.max(max_subj_h) as f64) * margin_fraction.max(0.0)).round() as usize;
    let out_pw = snap_even_within(max_subj_w.saturating_add(pad.saturating_mul(2)), lw);
    let out_ph = snap_even_within(max_subj_h.saturating_add(pad.saturating_mul(2)), lh);
    if out_pw == lw && out_ph == lh {
        return stitch_rgba8_side_by_side((left_rgba, lw, lh), (&right_norm, lw, lh), None);
    }
    let l_rect = centered_crop_rect(lb, out_pw, out_ph, lw, lh);
    let r_rect = centered_crop_rect(rb, out_pw, out_ph, lw, lh);
    let l_crop = crop_panel_rgba8(left_rgba, lw, lh, l_rect)?;
    let r_crop = crop_panel_rgba8(&right_norm, lw, lh, r_rect)?;
    stitch_rgba8_side_by_side(
        (&l_crop, out_pw, out_ph),
        (&r_crop, out_pw, out_ph),
        None,
    )
}

fn invalid(reason: impl ToString) -> AuthorError {
    AuthorError::InvalidOp {
        op: "character".into(),
        detail: reason.to_string(),
    }
}

fn split_side_by_side_bounds(width: u32, height: u32) -> Result<(CropRect, CropRect)> {
    if width < 2 || height == 0 {
        return Err(invalid(
            "Expected a side-by-side body sheet with width >= 2 and non-zero height.",
        ));
    }
    let mid = width / 2;
    Ok((
        CropRect {
            x: 0,
            y: 0,
            width: mid,
            height,
        },
        CropRect {
            x: mid,
            y: 0,
            width: width - mid,
            height,
        },
    ))
}

fn crop_input(source: &Image, rect: CropRect) -> Result<CropInput> {
    Ok(CropInput {
        image: StagedMedia::new(source.staged_ref()).map_err(invalid)?,
        x: rect.x,
        y: rect.y,
        width: rect.width,
        height: rect.height,
    })
}

fn stitch_rgba8_side_by_side(
    left: (&[u8], usize, usize),
    right: (&[u8], usize, usize),
    target: Option<(usize, usize)>,
) -> Result<(u32, u32, Vec<u8>)> {
    let (left_rgba, lw, lh) = left;
    let (right_rgba, rw, rh) = right;
    if lw == 0 || lh == 0 || rw == 0 || rh == 0 {
        return Err(invalid("Expected non-empty generated panels."));
    }
    let left_len = lw
        .checked_mul(lh)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| invalid("Left panel dimensions overflow."))?;
    let right_len = rw
        .checked_mul(rh)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| invalid("Right panel dimensions overflow."))?;
    if left_rgba.len() != left_len || right_rgba.len() != right_len {
        return Err(invalid("Panel RGBA buffer length mismatch."));
    }

    let (tw, th) = target.unwrap_or((lw, lh));
    if tw == 0 || th == 0 {
        return Err(invalid("Expected non-empty stitched panel dimensions."));
    }
    let out_w = tw
        .checked_mul(2)
        .ok_or_else(|| invalid("Stitched sheet width overflow."))?;
    let out_w_u32 = u32::try_from(out_w).map_err(|_| invalid("Stitched sheet width overflow."))?;
    let out_h_u32 = u32::try_from(th).map_err(|_| invalid("Stitched sheet height overflow."))?;
    let total_bytes = out_w
        .checked_mul(th)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| invalid("Stitched sheet byte length overflow."))?;

    fn normalize<'a>(
        rgba: &'a [u8],
        w: usize,
        h: usize,
        tw: usize,
        th: usize,
    ) -> Result<Cow<'a, [u8]>> {
        if (w, h) == (tw, th) {
            Ok(Cow::Borrowed(rgba))
        } else {
            resize_lanczos_rgba8_premultiplied(rgba, w, h, tw, th, RoundingMode::TiesToEven)
                .map(Cow::Owned)
                .map_err(invalid)
        }
    }
    let left_norm = normalize(left_rgba, lw, lh, tw, th)?;
    let right_norm = normalize(right_rgba, rw, rh, tw, th)?;

    let row_bytes = tw * 4;
    let out_stride = out_w * 4;
    let mut pixels = vec![0u8; total_bytes];
    for (y, out_row) in pixels.chunks_exact_mut(out_stride).enumerate() {
        let src = y * row_bytes;
        out_row[..row_bytes].copy_from_slice(&left_norm[src..src + row_bytes]);
        out_row[row_bytes..].copy_from_slice(&right_norm[src..src + row_bytes]);
    }
    Ok((out_w_u32, out_h_u32, pixels))
}

async fn stitch_side_by_side(
    req: &mut Request<'_>,
    left: &Image,
    right: &Image,
    target: Option<(usize, usize)>,
) -> Result<Image> {
    req.check_cancelled()?;
    let left_img = req.open_image(left).await?;
    req.check_cancelled()?;
    let right_img = req.open_image(right).await?;
    let left_rgba = left_img.to_rgba8()?;
    let right_rgba = right_img.to_rgba8()?;
    let (w, h, pixels) = stitch_rgba8_side_by_side(
        (
            &left_rgba,
            left_img.width() as usize,
            left_img.height() as usize,
        ),
        (
            &right_rgba,
            right_img.width() as usize,
            right_img.height() as usize,
        ),
        target,
    )?;
    req.image_from_host(
        HostImage::from_rgba8(w, h, pixels)?,
        &ImageEncode::rgba_png(),
    )
    .await
}

async fn stitch_body_side_by_side(
    req: &mut Request<'_>,
    left: &Image,
    right: &Image,
) -> Result<Image> {
    req.check_cancelled()?;
    let left_img = req.open_image(left).await?;
    req.check_cancelled()?;
    let right_img = req.open_image(right).await?;
    let left_rgba = left_img.to_rgba8()?;
    let right_rgba = right_img.to_rgba8()?;
    let (w, h, pixels) = stitch_body_panels_trimmed_rgba8(
        (
            &left_rgba,
            left_img.width() as usize,
            left_img.height() as usize,
        ),
        (
            &right_rgba,
            right_img.width() as usize,
            right_img.height() as usize,
        ),
        BODY_AUTO_TRIM_MARGIN_FRACTION,
    )?;
    req.image_from_host(
        HostImage::from_rgba8(w, h, pixels)?,
        &ImageEncode::rgba_png(),
    )
    .await
}

fn stage(
    ctx: &TypedPrepareCtx<'_>,
    images: &[StagedMedia],
    single: bool,
) -> strassen_model::Result<EntrypointPrepareHints> {
    let mut hints = EntrypointPrepareHints::typed(ctx.entrypoint);
    hints.output_meta.single_image_result = single;
    if ctx.is_staged {
        for (i, photo) in images.iter().enumerate() {
            hints.stage_image(&format!("source-{i}"), photo)?;
        }
    }
    Ok(hints)
}

pub fn package() -> TypedEntrypointPackage {
    TypedEntrypointPackage::new(&SPEC)
        .with_entrypoint(&PREPARE_REGISTRATION, |input: &PrepareInput, ctx| {
            stage(ctx, &input.images, false)
        })
        .with_entrypoint(&CROP_REGISTRATION, |input: &CropInput, ctx| {
            stage(ctx, std::slice::from_ref(&input.image), true)
        })
        .with_entrypoint(&LOOK_REGISTRATION, |input: &LookInput, ctx| {
            stage(ctx, &[input.body.clone(), input.face.clone()], true)
        })
}

async fn ask(
    req: &mut Request<'_>,
    images: &[String],
    prompt: &str,
    schema: Option<serde_json::Value>,
) -> Result<String> {
    let mut input = AskInput::from_wire_value(json!({
        "images": images, "prompt": prompt, "temperature": 0.0, "thinking": false, "max_tokens": 384,
    })).map_err(invalid)?;
    input.schema = schema;
    let reply = req.spawn(qwen_lm::qwen4_ops::ASK, input).await?;
    reply
        .texts
        .into_iter()
        .next()
        .filter(|t| !t.trim().is_empty())
        .ok_or_else(|| invalid("Empty response from the vision model."))
}

fn build_draw_input(
    images: &[String],
    text: &str,
    aspect_ratio: &str,
    seed: Option<u64>,
    megapixels: f64,
    edit: bool,
) -> Result<ImageInput> {
    let references: Vec<_> = images
        .iter()
        .enumerate()
        .map(|(i, file)| {
            json!({
                "key": format!("View{}", i + 1), "file": file, "type": "image",
                "role": if edit && i == 0 { "edit" } else { "reference" },
            })
        })
        .collect();
    ImageInput::from_wire_value(json!({
        "prompt": { "text": text, "references": references },
        "turbo": false,
        "aspect_ratio": aspect_ratio, "megapixels": megapixels, "seed": seed
    }))
    .map_err(invalid)
}

async fn draw(
    req: &mut Request<'_>,
    images: &[String],
    text: &str,
    aspect_ratio: &str,
    seed: Option<u64>,
    megapixels: f64,
    edit: bool,
) -> Result<Image> {
    let input = build_draw_input(images, text, aspect_ratio, seed, megapixels, edit)?;
    req.spawn(qwen_image_2::entrypoints::IMAGE, input).await
}

#[entrypoint(package = "_/character")]
async fn prepare(req: &mut Request<'_>, input: PrepareInput) -> Result<Sheets> {
    let photos = photos::select(req, input.images.len()).await?;
    let head = photos.neutral.as_ref().unwrap_or(&photos.head);
    req.stage("Generating the front view");
    let front = draw(
        req,
        &[photos.wide.clone(), head.staged_ref()],
        FRONT_VIEW,
        "3:4",
        input.seed,
        4.0,
        false,
    )
    .await?;
    req.stage("Generating the back view");
    let back = draw(
        req,
        &[front.staged_ref()],
        BACK_VIEW,
        "3:4",
        input.seed.map(|s| s.wrapping_add(1)),
        4.0,
        false,
    )
    .await?;
    let body = stitch_body_side_by_side(req, &front, &back).await?;
    let (face, neutral) = expressions::sheet(req, &photos, input.seed).await?;
    req.stage("Describing the appearance");
    // Pass Engine-granted child outputs (`front`, `back`, `neutral`) rather than locally stitched
    // sheets, which are not granted to child calls until returned by their producing entrypoint.
    let description = match ask(
        req,
        &[front.staged_ref(), back.staged_ref(), neutral.staged_ref()],
        DESCRIBE,
        None,
    )
    .await
    {
        Ok(text) => text.split_whitespace().collect::<Vec<_>>().join(" "),
        Err(err) => {
            req.check_cancelled()?;
            req.warn("description", format!("Both sheets were saved. Enter a description manually: {err}"));
            String::new()
        }
    };
    Ok(Sheets {
        body,
        face,
        description,
    })
}

/// The existing face stays with the Look. Split the body sheet into front and back
/// halves via the internal crop child so Engine grants each half to `qwen-image-2`,
/// edit front and back independently at 3:4, and stitch them side-by-side.
#[entrypoint(package = "_/character")]
async fn look(req: &mut Request<'_>, input: LookInput) -> Result<Image> {
    let change = input.instruction.trim();
    if change.is_empty() {
        return Err(invalid("Describe the new Look."));
    }
    let body = req.staged_image("source-0")?;
    let face = req.staged_image("source-1")?;
    let (left_box, right_box) = split_side_by_side_bounds(body.width(), body.height())?;
    let old_front = req.spawn(CROP, crop_input(&body, left_box)?).await?;
    let old_back = req.spawn(CROP, crop_input(&body, right_box)?).await?;

    req.stage("Generating the front view");
    let front_prompt = format!(
        "Edit the full-length front view of the person in <image1>. {change} Preserve this person's exact facial identity from <image2>. Keep a calm neutral resting facial expression with relaxed cheeks and closed lips at rest unless the requested Look explicitly asks for a different expression. Preserve their upright front-facing pose, head-to-toe framing, full shoes and top of head visible with comfortable margin, soft even lighting, and a plain solid pure white seamless studio background. No extra figures, split panels, lettering, or borders."
    );
    let new_front = draw(
        req,
        &[old_front.staged_ref(), face.staged_ref()],
        &front_prompt,
        "3:4",
        input.seed,
        4.0,
        true,
    )
    .await?;

    req.stage("Generating the back view");
    let back_prompt = format!(
        "Edit the full-length rear view of the person in <image1> so the back of their outfit, hair, and footwear match the updated front look in <image2> ({change}). Keep the person rotated strictly 180 degrees facing directly away from the camera, showing strictly the rear view — only the back of their head, hair, neck, shoulders, back of their outfit, back of their open hands, and heels and backs of their shoes visible; do NOT show their face, eyes, nose, mouth, or front torso, and do not turn the head back toward the camera. Match the exact body proportions, height, head-to-toe framing, scale, soft even lighting, and plain solid pure white seamless studio background of <image2>. Full shoes and top of head visible with comfortable margin. No extra figures, split panels, lettering, or borders."
    );
    let new_back = draw(
        req,
        &[old_back.staged_ref(), new_front.staged_ref()],
        &back_prompt,
        "3:4",
        input.seed.map(|s| s.wrapping_add(1)),
        4.0,
        true,
    )
    .await?;

    stitch_body_side_by_side(req, &new_front, &new_back).await
}

#[entrypoint(package = "_/character")]
async fn crop(req: &mut Request<'_>, input: CropInput) -> Result<Image> {
    let original = req.staged_image("source-0")?;
    let photo = req.open_image(&original).await?;
    let region = strassen_media::CropRegion {
        x: input.x as usize,
        y: input.y as usize,
        width: input.width as usize,
        height: input.height as usize,
    };
    let pixels = strassen_media::crop_rgba8(
        &photo.to_rgba8()?,
        photo.width() as usize,
        photo.height() as usize,
        region,
    )
    .map_err(invalid)?;
    req.image_from_host(
        HostImage::from_rgba8(input.width, input.height, pixels)?,
        &ImageEncode::rgba_png(),
    )
    .await
}

const FRONT_VIEW: &str = "Single head-to-toe studio catalog photograph of one adult standing upright and square to the camera. Head upright and level, eyes straight at the lens, with a calm neutral resting facial expression, relaxed cheeks, and closed lips at rest even if a source photo smiles. Arms relaxed slightly clear of the sides, open hands, feet shoulder-width apart, full shoes and top of head visible with comfortable margin. Copy this person's exact facial identity, facial proportions, skin texture, hairline, coloring, and age from <image2>. Take their clothing and build from <image1>. Pose them afresh with all props and scenery removed on a plain solid pure white seamless studio background with soft even light. No extra figures, split panels, lettering, or borders.";

const BACK_VIEW: &str = "Single head-to-toe studio catalog photograph of the exact same person from <image1> rotated 180 degrees to face directly away from the camera, showing strictly the rear view. Only the back of their head, hair, neck, shoulders, back of their outfit, back of their open hands, and heels and backs of their shoes are visible; do NOT show their face, eyes, nose, mouth, or front torso, and do not turn the head back toward the camera. Arms relaxed slightly clear of the sides and feet shoulder-width apart. Match the exact body proportions, height, head-to-toe framing, scale, footwear, outfit fabric and colors, soft even lighting, and plain solid pure white seamless studio background of <image1>. Full shoes and top of head visible with comfortable margin. No extra figures, split panels, lettering, or borders.";

const DESCRIBE: &str = "The front view in the first image, the back view in the second image, and the portrait in the third show the same person. Use the first two images for clothing and build, and the portrait for face details. In under 65 words describe distinguishing facial features, hair, build and clothing for use in other scenes. Omit uncertain details, background, expression, poses, props and page layout. Plain prose only.";

#[cfg(test)]
mod tests {
    use super::*;

    fn solid_rgba(w: usize, h: usize, px: [u8; 4]) -> Vec<u8> {
        let mut out = Vec::with_capacity(w * h * 4);
        for _ in 0..(w * h) {
            out.extend_from_slice(&px);
        }
        out
    }

    #[test]
    fn split_side_by_side_bounds_handles_even_odd_and_invalid_dimensions() {
        // High-MP 3:4 stitched sheet (3456x2304) and legacy 1:1 stitched sheet (2048x2048).
        assert_eq!(
            split_side_by_side_bounds(3456, 2304).unwrap(),
            (
                CropRect { x: 0, y: 0, width: 1728, height: 2304 },
                CropRect { x: 1728, y: 0, width: 1728, height: 2304 },
            )
        );
        assert_eq!(
            split_side_by_side_bounds(2048, 2048).unwrap(),
            (
                CropRect { x: 0, y: 0, width: 1024, height: 2048 },
                CropRect { x: 1024, y: 0, width: 1024, height: 2048 },
            )
        );
        // Odd width covers every column without overlap or dropped pixels.
        let (left, right) = split_side_by_side_bounds(2049, 1000).unwrap();
        assert_eq!(left, CropRect { x: 0, y: 0, width: 1024, height: 1000 });
        assert_eq!(right, CropRect { x: 1024, y: 0, width: 1025, height: 1000 });
        assert_eq!(left.width + right.width, 2049);

        assert!(split_side_by_side_bounds(0, 100).is_err());
        assert!(split_side_by_side_bounds(1, 100).is_err());
        assert!(split_side_by_side_bounds(100, 0).is_err());
    }

    #[test]
    fn stitch_and_split_round_trip_preserves_exact_pixels() {
        let (w, h) = (3usize, 2usize);
        let left: Vec<u8> = (0..(w * h))
            .flat_map(|i| [10 + i as u8, 20, 30, 255])
            .collect();
        let right: Vec<u8> = (0..(w * h))
            .flat_map(|i| [200 + i as u8, 120, 40, 255])
            .collect();

        let (out_w, out_h, stitched) =
            stitch_rgba8_side_by_side((&left, w, h), (&right, w, h), None).unwrap();
        assert_eq!((out_w, out_h), (6, 2));

        // Verify exact row-major placement of every pixel.
        for y in 0..h {
            let row = y * (out_w as usize) * 4;
            let src = y * w * 4;
            assert_eq!(&stitched[row..row + w * 4], &left[src..src + w * 4]);
            assert_eq!(
                &stitched[row + w * 4..row + 2 * w * 4],
                &right[src..src + w * 4]
            );
        }

        // Splitting via `split_side_by_side_bounds` + `crop_rgba8` recovers both halves exactly.
        let (lb, rb) = split_side_by_side_bounds(out_w, out_h).unwrap();
        let recovered_left = strassen_media::crop_rgba8(
            &stitched,
            out_w as usize,
            out_h as usize,
            strassen_media::CropRegion {
                x: lb.x as usize,
                y: lb.y as usize,
                width: lb.width as usize,
                height: lb.height as usize,
            },
        )
        .unwrap();
        let recovered_right = strassen_media::crop_rgba8(
            &stitched,
            out_w as usize,
            out_h as usize,
            strassen_media::CropRegion {
                x: rb.x as usize,
                y: rb.y as usize,
                width: rb.width as usize,
                height: rb.height as usize,
            },
        )
        .unwrap();
        assert_eq!(recovered_left, left);
        assert_eq!(recovered_right, right);
    }

    #[test]
    fn stitch_resizes_mismatched_panels_and_rejects_invalid_inputs() {
        let left = solid_rgba(4, 6, [10, 20, 30, 255]);
        let right = solid_rgba(2, 3, [200, 150, 100, 255]);

        // Default target matches left panel (4x6), resizing right from 2x3 to 4x6.
        let (out_w, out_h, stitched) =
            stitch_rgba8_side_by_side((&left, 4, 6), (&right, 2, 3), None).unwrap();
        assert_eq!((out_w, out_h), (8, 6));
        assert_eq!(&stitched[0..4], &[10, 20, 30, 255]);
        assert_eq!(&stitched[16..20], &[200, 150, 100, 255]);

        // Explicit fixed target (as used by the 1024x1024 expression panels) resizes both halves.
        let (tw, th, fixed) =
            stitch_rgba8_side_by_side((&left, 4, 6), (&right, 2, 3), Some((4, 4))).unwrap();
        assert_eq!((tw, th), (8, 4));
        assert_eq!(fixed.len(), 8 * 4 * 4);
        assert_eq!(&fixed[0..4], &[10, 20, 30, 255]);
        assert_eq!(&fixed[16..20], &[200, 150, 100, 255]);

        // Rejects zero dimensions and mismatched byte lengths.
        assert!(stitch_rgba8_side_by_side((&[], 0, 4), (&right, 2, 3), None).is_err());
        assert!(stitch_rgba8_side_by_side((&left, 4, 6), (&right, 2, 3), Some((0, 4))).is_err());
        assert!(stitch_rgba8_side_by_side((&left[..4], 4, 6), (&right, 2, 3), None).is_err());
    }

    #[test]
    fn prepare_quality_upgrade_uses_base_40_step_turbo_false_0_20_head_pad_and_2mp_expressions() {
        // 1. `build_draw_input` MUST explicitly pass `"turbo": false` (40-step Base `qwen-image-2`).
        let front_in = build_draw_input(
            &["wide.png".into(), "head.png".into()],
            FRONT_VIEW,
            "3:4",
            Some(42),
            4.0,
            false,
        )
        .unwrap();
        assert!(!front_in.turbo, "character reference generation must use 40-step Base (turbo: false)");
        assert_eq!(front_in.megapixels, 4.0);

        let expr_in = build_draw_input(
            &["head.png".into()],
            "Edit <image1>.",
            "1:1",
            Some(42),
            expressions::EXPRESSION_MEGAPIXELS,
            true,
        )
        .unwrap();
        assert!(!expr_in.turbo);
        assert_eq!(expressions::EXPRESSION_MEGAPIXELS, 2.0);
        assert_eq!(expr_in.megapixels, 2.0);

        // 2. Head-crop padding raised from 0.12 to 0.20 so hair silhouettes & ears stay intact.
        assert!((photos::HEAD_CROP_PAD_RATIO - 0.20).abs() < 1e-12);
        // 1000×1000 image with a 200×200 head at [400, 300, 600, 500]:
        // pad = round(200 * 0.20) = 40 -> x=360, y=260, w=280, h=280.
        let rect = photos::crop_rect_for_head(1000, 1000, [400.0, 300.0, 600.0, 500.0]).unwrap();
        assert_eq!(rect, CropRect { x: 360, y: 260, width: 280, height: 280 });
        // Clamps cleanly at image borders without underflow/overflow.
        let edge = photos::crop_rect_for_head(1000, 1000, [10.0, 10.0, 210.0, 210.0]).unwrap();
        assert_eq!(edge, CropRect { x: 0, y: 0, width: 250, height: 250 });
    }

    #[test]
    fn auto_trim_white_margins_tightens_body_sheets_preserving_subject_interior_white_and_50_50_split() {
        // Two 3:4 studio panels (300×400 each) with a standing figure (~100×320 centered)
        // including an interior pure-white shirt (`#FFFFFF`) inside a dark jacket outline.
        let (pw, ph) = (300usize, 400usize);
        let make_panel = |x0: usize, y0: usize, color: [u8; 4]| -> Vec<u8> {
            let mut img = solid_rgba(pw, ph, [253, 253, 253, 255]);
            for y in y0..(y0 + 320) {
                for x in x0..(x0 + 100) {
                    let off = (y * pw + x) * 4;
                    let is_white_shirt = (y0 + 60..y0 + 160).contains(&y) && (x0 + 25..x0 + 75).contains(&x);
                    img[off..off + 4].copy_from_slice(if is_white_shirt { &[255, 255, 255, 255] } else { &color });
                }
            }
            img
        };

        let left = make_panel(100, 40, [25, 70, 50, 255]);
        let right = make_panel(92, 44, [30, 65, 48, 255]);

        // Dual-panel body stitch: 100×320 figure + 5% of 320 (=16px) each side -> 132×352 per
        // panel -> 264×352 stitched (38.7% area, >61% white margin trimmed!) while keeping exact
        // 50/50 split symmetry for `split_side_by_side_bounds` / `look()`.
        let (out_w, out_h, stitched) = stitch_body_panels_trimmed_rgba8(
            (&left, pw, ph),
            (&right, pw, ph),
            BODY_AUTO_TRIM_MARGIN_FRACTION,
        )
        .unwrap();
        assert_eq!((out_w, out_h), (264, 352));
        let (lb, rb) = split_side_by_side_bounds(out_w, out_h).unwrap();
        assert_eq!((lb.width, rb.width), (132, 132));
        // Verify clean 16px white margin on outer corners AND intact jacket + interior white shirt!
        assert!(is_studio_white_rgba(&stitched[0..4]));
        let fg_off = ((16 * out_w as usize) + 16) * 4;
        assert_eq!(&stitched[fg_off..fg_off + 4], &[25, 70, 50, 255]);
        let shirt_off = (((16 + 80) * out_w as usize) + (16 + 40)) * 4;
        assert_eq!(&stitched[shirt_off..shirt_off + 4], &[255, 255, 255, 255]);

        // Both halves contain 100% of their non-white subject pixels.
        let count_non_white = |buf: &[u8]| buf.chunks_exact(4).filter(|p| !is_studio_white_rgba(p)).count();
        let expected_fg = count_non_white(&left) + count_non_white(&right);
        assert_eq!(count_non_white(&stitched), expected_fg, "auto-trim must clip ZERO subject pixels");

        // All-white panels fall back cleanly without shrinking or erroring.
        let blank = solid_rgba(64, 64, [255, 255, 255, 255]);
        let (bw, bh, b_out) = stitch_body_panels_trimmed_rgba8(
            (&blank, 64, 64),
            (&blank, 64, 64),
            BODY_AUTO_TRIM_MARGIN_FRACTION,
        )
        .unwrap();
        assert_eq!((bw, bh), (128, 64));
        assert_eq!(b_out.len(), 128 * 64 * 4);
    }

    /// Qwen-Image 2 gets a Character's sheets as one picture (cm-016), and finds the front and the back in a trimmed sheet too.
    #[test]
    fn a_trimmed_body_sheet_comes_apart_into_the_front_and_the_back() {
        let (pw, ph) = (300usize, 400usize);
        let panel = |figure_w: usize, color: [u8; 4]| {
            let mut img = solid_rgba(pw, ph, [255, 255, 255, 255]);
            for y in 40..360 {
                for x in (pw - figure_w) / 2..(pw + figure_w) / 2 {
                    img[(y * pw + x) * 4..][..4].copy_from_slice(&color);
                }
            }
            img
        };
        let (front, back, face) = ([25, 70, 50, 255], [160, 40, 30, 255], solid_rgba(400, 200, [90, 90, 90, 255]));
        for figure_w in [60, 150, 240] {
            let (l, r) = (panel(figure_w, front), panel(figure_w, back));
            let (w, h, body) = stitch_body_panels_trimmed_rgba8((&l, pw, ph), (&r, pw, ph), BODY_AUTO_TRIM_MARGIN_FRACTION).unwrap();
            let (picture, (all_w, all_h)) = strassen_media::character_picture((&face, (400, 200)), (&body, (w, h))).unwrap();
            let at = |y: u32| <[u8; 4]>::try_from(&picture[((y * all_w + (1024 + all_w) / 2) * 4) as usize..][..4]).unwrap();
            assert_eq!([at(all_h / 4), at(all_h * 3 / 4)], [front, back], "a sheet of {w}x{h}");
        }
    }
}

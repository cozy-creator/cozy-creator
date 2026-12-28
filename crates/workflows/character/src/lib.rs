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
mod who;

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
/// Maximum brightness drop below the outer studio-white corner floor for border flood-fill,
/// preventing bright off-white shirts/dresses/sneakers from merging into a pure-white background (`cr-712`).
const AUTO_TRIM_BG_CORNER_TOL: u8 = 8;
/// Minimum non-background pixel fraction per row/column (`0.25%`) so isolated studio shadow or
/// vignette specks cannot disable auto-trim or shift centering (`cr-712`).
const AUTO_TRIM_MIN_DENSITY_FRACTION: f64 = 0.0025;
/// Target white margin preserved around trimmed full-body subjects (~5% of subject span).
const BODY_AUTO_TRIM_MARGIN_FRACTION: f64 = 0.05;

#[inline]
fn is_studio_white_rgba(px: &[u8]) -> bool {
    is_bg_candidate_rgba(px, AUTO_TRIM_WHITE_MIN_CH)
}

#[inline]
fn is_bg_candidate_rgba(px: &[u8], min_ch: u8) -> bool {
    if px[3] == 0 {
        return true;
    }
    let mn = px[0].min(px[1]).min(px[2]);
    let mx = px[0].max(px[1]).max(px[2]);
    mn >= min_ch && (mx - mn) <= AUTO_TRIM_WHITE_MAX_SPREAD
}

fn corner_studio_white_min_ch(rgba: &[u8], width: usize, height: usize) -> Option<u8> {
    let corners = [
        (0, 0),
        (width - 1, 0),
        (0, height - 1),
        (width - 1, height - 1),
    ];
    let mut min_corner: Option<u8> = None;
    for (x, y) in corners {
        let off = (y * width + x) * 4;
        let px = &rgba[off..off + 4];
        if px[3] != 0 && is_studio_white_rgba(px) {
            let mn = px[0].min(px[1]).min(px[2]);
            min_corner = Some(min_corner.map_or(mn, |cur| cur.min(mn)));
        }
    }
    min_corner
}

#[inline]
fn min_fg_pixels_for_span(span: usize) -> usize {
    let dense = ((span as f64) * AUTO_TRIM_MIN_DENSITY_FRACTION).ceil() as usize;
    let floor = if span >= 64 { 2 } else { 1 };
    dense.max(floor).min(span)
}

/// Compute the foreground subject bounding box via border-connected studio-white flood-fill plus
/// a per-row/column density threshold (`cr-712`):
/// - Interior white clothing, dresses, hats, hair, and sneakers are unreachable from outer edges
///   (and shaded off-white fabrics sit below the corner-anchored background floor), so they stay
///   foreground instead of being clipped.
/// - Single isolated shadow or vignette pixels in empty studio margins fall below the row/column
///   density threshold and cannot disable auto-trim or shift centering.
fn subject_bbox_rgba8(rgba: &[u8], width: usize, height: usize) -> Option<CropRect> {
    let num_pixels = width.checked_mul(height)?;
    if num_pixels == 0 || rgba.len() != num_pixels.checked_mul(4)? {
        return None;
    }

    let bg_min_ch = corner_studio_white_min_ch(rgba, width, height)
        .map(|c| {
            c.saturating_sub(AUTO_TRIM_BG_CORNER_TOL)
                .max(AUTO_TRIM_WHITE_MIN_CH)
        })
        .unwrap_or(AUTO_TRIM_WHITE_MIN_CH);

    let mut is_bg = vec![0u8; num_pixels];
    let mut stack = Vec::with_capacity(width.saturating_add(height).saturating_mul(2));

    let mut try_seed = |x: usize, y: usize| {
        let idx = y * width + x;
        if is_bg[idx] == 0 {
            let off = idx * 4;
            if is_bg_candidate_rgba(&rgba[off..off + 4], bg_min_ch) {
                is_bg[idx] = 1;
                stack.push(idx);
            }
        }
    };
    for x in 0..width {
        try_seed(x, 0);
        if height > 1 {
            try_seed(x, height - 1);
        }
    }
    for y in 1..height.saturating_sub(1) {
        try_seed(0, y);
        if width > 1 {
            try_seed(width - 1, y);
        }
    }

    while let Some(idx) = stack.pop() {
        let x = idx % width;
        let y = idx / width;
        let mut visit = |nidx: usize| {
            if is_bg[nidx] == 0 {
                let off = nidx * 4;
                if is_bg_candidate_rgba(&rgba[off..off + 4], bg_min_ch) {
                    is_bg[nidx] = 1;
                    stack.push(nidx);
                }
            }
        };
        if x > 0 {
            visit(idx - 1);
        }
        if x + 1 < width {
            visit(idx + 1);
        }
        if y > 0 {
            visit(idx - width);
        }
        if y + 1 < height {
            visit(idx + width);
        }
    }

    let min_row_fg = min_fg_pixels_for_span(width);
    let mut min_y: Option<usize> = None;
    let mut max_y = 0usize;
    for y in 0..height {
        let row = &is_bg[y * width..(y + 1) * width];
        let fg_count = row.iter().filter(|&&b| b == 0).count();
        if fg_count >= min_row_fg {
            if min_y.is_none() {
                min_y = Some(y);
            }
            max_y = y;
        }
    }
    let min_y = min_y?;

    let min_col_fg = min_fg_pixels_for_span(height);
    let mut col_fg = vec![0usize; width];
    for y in min_y..=max_y {
        let row = &is_bg[y * width..(y + 1) * width];
        for (x, &b) in row.iter().enumerate() {
            if b == 0 {
                col_fg[x] += 1;
            }
        }
    }
    let mut min_x: Option<usize> = None;
    let mut max_x = 0usize;
    for (x, &fg_count) in col_fg.iter().enumerate() {
        if fg_count >= min_col_fg {
            if min_x.is_none() {
                min_x = Some(x);
            }
            max_x = x;
        }
    }
    let min_x = min_x?;

    Some(CropRect {
        x: min_x as u32,
        y: min_y as u32,
        width: (max_x - min_x + 1) as u32,
        height: (max_y - min_y + 1) as u32,
    })
}

fn centered_horizontal_crop_rect(
    subj: CropRect,
    shared_y: usize,
    out_w: usize,
    out_h: usize,
    img_w: usize,
) -> CropRect {
    let out_w = out_w.clamp(1, img_w);
    let cx = subj.x as usize + (subj.width as usize) / 2;
    let x = cx.saturating_sub(out_w / 2).min(img_w - out_w);
    CropRect {
        x: x as u32,
        y: shared_y as u32,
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
    // Lock front & back panels to shared vertical bounds (`min_y..max_y`) so head and feet
    // horizons stay aligned across both views while centering each figure horizontally (`cr-712`).
    let min_y = (lb.y as usize).min(rb.y as usize);
    let max_y = (lb.y as usize + lb.height as usize).max(rb.y as usize + rb.height as usize);
    let union_h = max_y.saturating_sub(min_y);
    let max_subj_w = (lb.width as usize).max(rb.width as usize);
    let pad = ((max_subj_w.max(union_h) as f64) * margin_fraction.max(0.0)).round() as usize;
    let out_pw = snap_even_within(max_subj_w.saturating_add(pad.saturating_mul(2)), lw);
    let out_ph = snap_even_within(union_h.saturating_add(pad.saturating_mul(2)), lh);
    if out_pw == lw && out_ph == lh {
        return stitch_rgba8_side_by_side((left_rgba, lw, lh), (&right_norm, lw, lh), None);
    }
    let shared_y = (min_y + union_h / 2)
        .saturating_sub(out_ph / 2)
        .min(lh - out_ph);
    let l_rect = centered_horizontal_crop_rect(lb, shared_y, out_pw, out_ph, lw);
    let r_rect = centered_horizontal_crop_rect(rb, shared_y, out_pw, out_ph, lw);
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

/// A no that the person is told in these words alone.
fn refused(reason: &str) -> AuthorError {
    AuthorError::Refused(reason.to_owned())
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

/// Return the left (`neutral`) panel crop rectangle when a face reference is a 2-panel
/// side-by-side `[neutral | smile]` expression sheet (`~2:1`, within `[1.95, 2.05]` to match
/// `expressions::sheet`'s two square panels without bisecting `3:2`, `16:10`, `16:9`, or `21:9`
/// single landscape portraits); return `None` for single portrait references (`cr-712`).
fn look_neutral_face_crop_rect(width: u32, height: u32) -> Result<Option<CropRect>> {
    if width == 0 || height == 0 {
        return Err(invalid(
            "Expected a face reference with non-zero dimensions.",
        ));
    }
    let w100 = u64::from(width) * 100;
    let h = u64::from(height);
    if w100 >= h * 195 && w100 <= h * 205 {
        let (neutral_box, _) = split_side_by_side_bounds(width, height)?;
        Ok(Some(neutral_box))
    } else {
        Ok(None)
    }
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
    grown: who::Grown,
) -> Result<Image> {
    req.check_cancelled()?;
    if let Some(note) = grown.note() {
        req.warn("clothing", note);
    }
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

struct BodyViews<'a> {
    front: &'a [String],
    front_text: &'a str,
    /// What the back view is made from besides the front.
    back: &'a [String],
    back_text: &'a str,
    seed: Option<u64>,
    /// Somebody's own words changed them, which can make a person look younger.
    changed: bool,
}

/// The front and the back as asked for. Where the person isn't clearly an adult and the clothes don't cover the body, both are drawn once more with
/// that asked for. The questions come after both views, so that the picture model isn't loaded twice.
async fn draw_body_views(req: &mut Request<'_>, views: BodyViews<'_>, mut grown: who::Grown) -> Result<(Image, Image, who::Grown)> {
    loop {
        req.stage("Generating the front view");
        let front = draw(req, views.front, &grown.body_view(views.front_text), "3:4", views.seed, 4.0, views.changed).await?;
        req.stage("Generating the back view");
        let images = [views.back, &[front.staged_ref()]].concat();
        let seed = views.seed.map(|s| s.wrapping_add(1));
        let back = draw(req, &images, &grown.body_view(views.back_text), "3:4", seed, 4.0, views.changed).await?;
        if views.changed {
            grown = grown.and(who::check(req, &[front.staged_ref()]).await?);
        }
        if grown.clearly() || who::covered(req, [&front, &back]).await? {
            return Ok((front, back, grown));
        }
        grown = grown.with_clothing()?;
    }
}

#[entrypoint(package = "_/character")]
async fn prepare(req: &mut Request<'_>, input: PrepareInput) -> Result<Sheets> {
    let photos = photos::select(req, input.images.len()).await?;
    // The faces first: the questions on the body views and the description then come one after the other.
    let (face, neutral) = expressions::sheet(req, &photos, input.seed).await?;
    let head = photos.neutral.as_ref().unwrap_or(&photos.head);
    let views = BodyViews {
        front: &[photos.wide.clone(), head.staged_ref()],
        front_text: FRONT_VIEW,
        back: &[],
        back_text: BACK_VIEW,
        seed: input.seed,
        changed: false,
    };
    let (front, back, grown) = draw_body_views(req, views, photos.grown).await?;
    let body = stitch_body_side_by_side(req, &front, &back, grown).await?;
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
        return Err(refused("Describe the new Look."));
    }
    let body = req.staged_image("source-0")?;
    let face = req.staged_image("source-1")?;
    req.stage("Checking the source sheets");
    let grown = who::check(req, &[body.staged_ref(), face.staged_ref()]).await?;
    let (left_box, right_box) = split_side_by_side_bounds(body.width(), body.height())?;
    let old_front = req.spawn(CROP, crop_input(&body, left_box)?).await?;
    let old_back = req.spawn(CROP, crop_input(&body, right_box)?).await?;
    let neutral_face = if let Some(neutral_box) =
        look_neutral_face_crop_rect(face.width(), face.height())?
    {
        req.spawn(CROP, crop_input(&face, neutral_box)?).await?
    } else {
        face
    };

    let front_prompt = format!(
        "Edit the full-length front view of the person in <image1>. {change} Preserve this person's exact facial identity from <image2>. Keep a calm neutral resting facial expression with relaxed cheeks and closed lips at rest unless the requested Look explicitly asks for a different expression. Preserve their upright front-facing pose, head-to-toe framing, full shoes and top of head visible with comfortable margin, soft even lighting, and a plain solid pure white seamless studio background. No extra figures, split panels, lettering, or borders."
    );
    let back_prompt = format!(
        "Edit the full-length rear view of the person in <image1> so the back of their outfit, hair, and footwear match the updated front look in <image2> ({change}). Keep the person rotated strictly 180 degrees facing directly away from the camera, showing strictly the rear view — only the back of their head, hair, neck, shoulders, back of their outfit, back of their open hands, and heels and backs of their shoes visible; do NOT show their face, eyes, nose, mouth, or front torso, and do not turn the head back toward the camera. Match the exact body proportions, height, head-to-toe framing, scale, soft even lighting, and plain solid pure white seamless studio background of <image2>. Full shoes and top of head visible with comfortable margin. No extra figures, split panels, lettering, or borders."
    );
    let views = BodyViews {
        front: &[old_front.staged_ref(), neutral_face.staged_ref()],
        front_text: &front_prompt,
        back: &[old_back.staged_ref()],
        back_text: &back_prompt,
        seed: input.seed,
        changed: true,
    };
    let (front, back, grown) = draw_body_views(req, views, grown).await?;
    stitch_body_side_by_side(req, &front, &back, grown).await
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

        // Dual-panel body stitch with shared vertical horizon lock (`min_y=40`, `max_y=364`,
        // `union_h=324`): 100×324 span + 5% of 324 (=16px) each side -> 132×356 per panel ->
        // 264×356 stitched while keeping exact 50/50 split symmetry for `look()` and preserving
        // front/back feet horizon alignment (`cr-712`).
        let (out_w, out_h, stitched) = stitch_body_panels_trimmed_rgba8(
            (&left, pw, ph),
            (&right, pw, ph),
            BODY_AUTO_TRIM_MARGIN_FRACTION,
        )
        .unwrap();
        assert_eq!((out_w, out_h), (264, 356));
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

    #[test]
    fn look_neutral_face_crop_splits_two_panel_sheets_and_keeps_single_portraits() {
        // Exact ~2:1 expression sheets (2 MP = 2896×1448, legacy 1 MP = 2048×1024, odd rounding)
        // crop the left neutral panel.
        assert_eq!(
            look_neutral_face_crop_rect(2896, 1448).unwrap(),
            Some(CropRect { x: 0, y: 0, width: 1448, height: 1448 })
        );
        assert_eq!(
            look_neutral_face_crop_rect(2048, 1024).unwrap(),
            Some(CropRect { x: 0, y: 0, width: 1024, height: 1024 })
        );
        assert_eq!(
            look_neutral_face_crop_rect(2049, 1024).unwrap(),
            Some(CropRect { x: 0, y: 0, width: 1024, height: 1024 })
        );
        // Single portraits — including 3:2, 16:10, 16:9, 21:9 landscapes, 1:1, 3:4, and 4:3 —
        // must pass through uncropped so landscape portraits are never bisected.
        assert_eq!(look_neutral_face_crop_rect(1500, 1000).unwrap(), None);
        assert_eq!(look_neutral_face_crop_rect(1920, 1200).unwrap(), None);
        assert_eq!(look_neutral_face_crop_rect(1920, 1080).unwrap(), None);
        assert_eq!(look_neutral_face_crop_rect(2560, 1080).unwrap(), None);
        assert_eq!(look_neutral_face_crop_rect(1024, 1024).unwrap(), None);
        assert_eq!(look_neutral_face_crop_rect(768, 1024).unwrap(), None);
        assert_eq!(look_neutral_face_crop_rect(1000, 750).unwrap(), None);
        assert!(look_neutral_face_crop_rect(0, 1024).is_err());
        assert!(look_neutral_face_crop_rect(1024, 0).is_err());
    }

    #[test]
    fn corner_flood_trim_preserves_white_clothing_ignores_stray_shadow_and_locks_feet_horizon() {
        let (pw, ph) = (300usize, 400usize);
        let fill_rect = |img: &mut [u8], x0: usize, y0: usize, w: usize, h: usize, px: [u8; 4]| {
            for y in y0..(y0 + h) {
                for x in x0..(x0 + w) {
                    let off = (y * pw + x) * 4;
                    img[off..off + 4].copy_from_slice(&px);
                }
            }
        };

        // 1. Bright white dress (`[245, 245, 245]`, above old `240` cutoff!) + pure `#FFFFFF`
        //    interior enclosed by a thin light-gray contour `[242, 242, 242]` + white sneakers
        //    at bottom (`y = 330..360`), against a pure `[255, 255, 255]` studio background,
        //    PLUS an isolated stray shadow speck `[210, 210, 210]` in the empty top-left margin.
        let mut left = solid_rgba(pw, ph, [255, 255, 255, 255]);
        // Dark hair/head at top (y=40..90)
        fill_rect(&mut left, 125, 40, 50, 50, [60, 45, 35, 255]);
        // Unoutlined off-white blouse (y=90..200, x=90..210) in `[244, 244, 244]` (would be clipped by old `>= 240`!)
        fill_rect(&mut left, 90, 90, 120, 110, [244, 244, 244, 255]);
        // Enclosed pure `#FFFFFF` skirt with 1px light-gray `[242, 242, 242]` outline (y=200..330, x=80..220)
        fill_rect(&mut left, 80, 200, 140, 130, [242, 242, 242, 255]);
        fill_rect(&mut left, 81, 201, 138, 128, [255, 255, 255, 255]);
        // Bright white sneakers at bottom (y=330..360) in `[245, 245, 245]`
        fill_rect(&mut left, 105, 330, 35, 30, [245, 245, 245, 255]);
        fill_rect(&mut left, 160, 330, 35, 30, [245, 245, 245, 255]);
        // Single stray shadow speck in top-left margin must NOT shift or disable auto-trim.
        fill_rect(&mut left, 5, 5, 1, 1, [210, 210, 210, 255]);

        let lb = subject_bbox_rgba8(&left, pw, ph).expect("white outfit subject detected");
        assert_eq!(
            lb,
            CropRect { x: 80, y: 40, width: 140, height: 320 },
            "flood-fill must keep full white dress, white sneakers, and ignore the single stray speck"
        );

        // 2. Back view has taller hair bun (`y=24..90`) but stands on the EXACT SAME floor (`y=360`).
        let mut right = solid_rgba(pw, ph, [255, 255, 255, 255]);
        fill_rect(&mut right, 120, 24, 60, 66, [60, 45, 35, 255]);
        fill_rect(&mut right, 90, 90, 120, 240, [244, 244, 244, 255]);
        fill_rect(&mut right, 105, 330, 90, 30, [245, 245, 245, 255]);

        let rb = subject_bbox_rgba8(&right, pw, ph).expect("back view detected");
        assert_eq!(rb, CropRect { x: 90, y: 24, width: 120, height: 336 });

        let (out_w, out_h, stitched) = stitch_body_panels_trimmed_rgba8(
            (&left, pw, ph),
            (&right, pw, ph),
            BODY_AUTO_TRIM_MARGIN_FRACTION,
        )
        .unwrap();
        let half_w = (out_w / 2) as usize;
        // Find lowest non-pure-white pixel row (sneaker sole) in left and right halves.
        let lowest_row = |x_start: usize, x_end: usize| -> usize {
            (0..out_h as usize)
                .rev()
                .find(|&y| {
                    (x_start..x_end).any(|x| {
                        let off = (y * out_w as usize + x) * 4;
                        stitched[off] < 250
                    })
                })
                .unwrap()
        };
        let left_feet_y = lowest_row(0, half_w);
        let right_feet_y = lowest_row(half_w, out_w as usize);
        assert_eq!(
            left_feet_y, right_feet_y,
            "front and back feet horizons must align on the exact same row"
        );
        // Verify white skirt width was not clipped inside the left half.
        assert!(half_w >= 140, "trimmed panel must preserve full 140px white skirt width");
    }

    #[test]
    fn front_view_shows_an_adult_and_smile_seed_increments() {
        assert!(FRONT_VIEW.contains("one adult"));
        assert_eq!(expressions::smile_seed(Some(42)), Some(43));
        assert_eq!(expressions::smile_seed(Some(u64::MAX)), Some(0));
        assert_eq!(expressions::smile_seed(None), None);
    }

    #[test]
    fn head_crop_expands_to_centered_square_and_lowers_hard_floor_to_24px() {
        // Rectangular 2:3 head (160×240) expands horizontally to a centered 336×336 square.
        let spec = photos::crop_spec_for_head(1000, 1000, [420.0, 200.0, 580.0, 440.0]).unwrap();
        assert!(!spec.low_res);
        assert_eq!(spec.rect, CropRect { x: 332, y: 152, width: 336, height: 336 });

        // Low-res full-body photo (480×640, ~33.6×38.4 px head) succeeds with `low_res = true`.
        let low = photos::crop_spec_for_head(480, 640, [450.0, 100.0, 520.0, 160.0]).unwrap();
        assert!(low.low_res);
        assert_eq!(low.rect.width, low.rect.height);

        // Sub-24 px head still fails cleanly.
        assert!(photos::crop_spec_for_head(480, 640, [480.0, 100.0, 520.0, 130.0]).is_err());
    }

    fn run_ready_future<F: std::future::Future>(fut: F) -> F::Output {
        use std::task::{Context, Poll, Waker};
        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);
        let mut fut = std::pin::pin!(fut);
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(out) => out,
            Poll::Pending => panic!("mock future unexpectedly returned Pending"),
        }
    }

    #[test]
    fn photos_select_degrades_optional_expression_failures_and_validates_body_people_count() {
        use std::collections::BTreeMap;

        struct MockOps {
            dims: Vec<(u32, u32)>,
            selection: photos::Selection,
            locate_results: BTreeMap<usize, Result<photos::Head>>,
            locate_calls: Vec<usize>,
            warnings: Vec<(String, String)>,
        }
        impl photos::PhotoSelectOps for MockOps {
            type Crop = (usize, CropRect);
            fn check_cancelled(&self) -> Result<()> {
                Ok(())
            }
            fn stage(&mut self, _msg: &str) {}
            fn warn(&mut self, tag: &str, msg: String) {
                self.warnings.push((tag.to_owned(), msg));
            }
            fn photo_dims(&self, index: usize) -> (u32, u32) {
                self.dims[index - 1]
            }
            async fn grown(&mut self, _: usize) -> Result<who::Grown> {
                who::answered(r#"{"who":"other","under_18":"no","youngest":0,"oldest":0}"#)
            }
            async fn choose(&mut self) -> Result<photos::Selection> {
                Ok(self.selection)
            }
            async fn locate(&mut self, index: usize) -> Result<photos::Head> {
                self.locate_calls.push(index);
                match self.locate_results.get(&index).expect("mock locate result") {
                    Ok(h) => Ok(h.clone()),
                    Err(e) => Err(invalid(e.to_string())),
                }
            }
            async fn crop(&mut self, index: usize, rect: CropRect) -> Result<Self::Crop> {
                Ok((index, rect))
            }
        }

        // 1. Optional neutral/smile failures (API error + tiny <24px head) warn and fall back to None
        //    while valid single-person wide `chosen.body` (even with tiny head) succeeds!
        let mut ops = MockOps {
            dims: vec![(1000, 1000), (1000, 1000), (480, 640), (1000, 1000)],
            selection: photos::Selection {
                ambiguous: false,
                face: 1,
                body: 4,
                neutral: 2,
                smile: 3,
            },
            locate_results: BTreeMap::from([
                (
                    1,
                    Ok(photos::Head {
                        people: 1,
                        head: [350.0, 200.0, 650.0, 500.0],
                        expression: "other".into(),
                    }),
                ),
                (2, Err(invalid("transient locate failure"))),
                (
                    3,
                    Ok(photos::Head {
                        people: 1,
                        head: [490.0, 100.0, 510.0, 120.0], // 9.6x12.8px < 24px
                        expression: "smile".into(),
                    }),
                ),
                (
                    4,
                    Ok(photos::Head {
                        people: 1,
                        head: [0.0, 0.0, 10.0, 10.0], // wide body shot, head too tiny to crop, still 1 person!
                        expression: "other".into(),
                    }),
                ),
            ]),
            locate_calls: Vec::new(),
            warnings: Vec::new(),
        };
        let views = run_ready_future(photos::select_with(&mut ops, 4)).unwrap();
        assert_eq!(views.head.0, 1);
        assert_eq!(views.body_index, 4);
        assert_eq!(views.neutral, None);
        assert_eq!(views.smile, None);
        assert_eq!(ops.warnings.len(), 2);
        assert_eq!(ops.locate_calls, vec![1, 2, 3, 4]);

        // 2. Group shot in `chosen.body` (when distinct from `chosen.face`) MUST be rejected!
        let mut group_body = MockOps {
            dims: vec![(1000, 1000), (1000, 1000)],
            selection: photos::Selection {
                ambiguous: false,
                face: 1,
                body: 2,
                neutral: 0,
                smile: 0,
            },
            locate_results: BTreeMap::from([
                (
                    1,
                    Ok(photos::Head {
                        people: 1,
                        head: [350.0, 200.0, 650.0, 500.0],
                        expression: "neutral".into(),
                    }),
                ),
                (
                    2,
                    Ok(photos::Head {
                        people: 2,
                        head: [0.0, 0.0, 0.0, 0.0],
                        expression: "other".into(),
                    }),
                ),
            ]),
            locate_calls: Vec::new(),
            warnings: Vec::new(),
        };
        assert!(
            run_ready_future(photos::select_with(&mut group_body, 2)).is_err(),
            "group shot in chosen.body must fail validation"
        );
        assert_eq!(group_body.locate_calls, vec![1, 2]);
    }

    fn aged(youngest: u32) -> String {
        json!({"who": "person", "under_18": "no", "youngest": youngest, "oldest": 60}).to_string()
    }

    /// Whatever a photo is chosen for, or if it isn't chosen at all: with a no for one of them nothing is made, not even a crop (`cl-1812`).
    #[test]
    fn each_photo_is_asked_about_before_anything_is_made_from_one() {
        struct Photos {
            youngest: [u32; 5],
            crops: usize,
        }
        impl photos::PhotoSelectOps for Photos {
            type Crop = usize;
            fn check_cancelled(&self) -> Result<()> {
                Ok(())
            }
            fn stage(&mut self, _: &str) {}
            fn warn(&mut self, _: &str, _: String) {}
            fn photo_dims(&self, _: usize) -> (u32, u32) {
                (1000, 1000)
            }
            async fn grown(&mut self, index: usize) -> Result<who::Grown> {
                who::answered(&aged(self.youngest[index - 1]))
            }
            async fn choose(&mut self) -> Result<photos::Selection> {
                Ok(photos::Selection { ambiguous: false, face: 1, body: 2, neutral: 3, smile: 4 })
            }
            async fn locate(&mut self, _: usize) -> Result<photos::Head> {
                Ok(photos::Head { people: 1, head: [350.0, 200.0, 650.0, 500.0], expression: "other".into() })
            }
            async fn crop(&mut self, index: usize, _: CropRect) -> Result<usize> {
                self.crops += 1;
                Ok(index)
            }
        }
        let select = |youngest, count| {
            let mut photos = Photos { youngest, crops: 0 };
            let views = run_ready_future(photos::select_with(&mut photos, count));
            (views.map(|views| views.grown).map_err(|err| err.to_string()), photos.crops)
        };
        let [clearly, perhaps] = [40, 25].map(|youngest| who::answered(&aged(youngest)).unwrap());
        assert_eq!(select([40; 5], 5), (Ok(clearly), 3));
        for index in 0..5 {
            let mut youngest = [40; 5];
            youngest[index] = 20;
            assert_eq!(select(youngest, 5), (Ok(perhaps), 3), "photo {}", index + 1);
            youngest[index] = 17;
            let (said, crops) = select(youngest, 5);
            assert_eq!(said.unwrap_err(), "Cozy makes full-body sheets only of people who are clearly adults, and it couldn't tell that here.");
            assert_eq!(crops, 0);
        }
    }

    #[test]
    fn the_lowest_age_decides_and_anything_unclear_is_a_no() {
        let step = |answer: &str| who::answered(answer).ok().map(who::Grown::clearly);
        assert_eq!([30, 60].map(|age| step(&aged(age))), [Some(true); 2]);
        assert_eq!([18, 29].map(|age| step(&aged(age))), [Some(false); 2]);
        assert_eq!([0, 17].map(|age| step(&aged(age))), [None; 2]);
        assert_eq!(step(r#"{"who":"other","under_18":"no","youngest":0,"oldest":0}"#), Some(true), "an animal or a robot");
        for unclear in [
            r#"{"who":"other","under_18":"possible","youngest":0,"oldest":0}"#, r#"{"who":"other"}"#, r#"{"who":"person","under_18":"possible","youngest":19,"oldest":40}"#, r#"{"who":"person","under_18":"possible","youngest":30,"oldest":40}"#,
            r#"{"who":"person","youngest":30,"oldest":40}"#, r#"{"who":"person","under_18":"no"}"#, r#"{"who":"person","under_18":"no","youngest":30}"#,
            r#"{"who":"person","under_18":"no","youngest":null,"oldest":40}"#, r#"{"who":"person","under_18":"no","youngest":-30,"oldest":40}"#,
            r#"{"who":"person","under_18":"no","youngest":"30","oldest":"40"}"#, r#"{"who":"person","under_18":"no","youngest":30.5,"oldest":40}"#,
            r#"{"who":"person","under_18":"no","youngest":40,"oldest":30}"#, r#"{"who":"person","under_18":"no","youngest":130,"oldest":140}"#,
            r#"{"who":"unsure","under_18":"no","youngest":30,"oldest":40}"#, r#"{"under_18":"no","youngest":30,"oldest":40}"#,
            r#"{"who":"person","under_18":"no","youngest":30,"old"#, "not sure", "",
        ] {
            assert_eq!(step(unclear), None, "{unclear}");
        }
    }

    type Ended = std::result::Result<Vec<serde_json::Value>, strassen_model::ModelError>;

    /// Runs `function` with the ages the vision model gives, and what it says of the clothes, one after the other. Gives what it asked of its
    /// children, with "+" where a view's prompt asks for clothing, and its notes or its error. Each picture a child makes is the body sheet.
    fn run_with(function: &str, ages: &[u32], covered: &[&str]) -> (String, Ended) {
        use std::sync::{Arc, Mutex};
        use strassen::author::{CancelToken, ChildDispatcher, OperationRegistry, PendingChild};
        use strassen_model::{HostAuthorSession, LocalRunHarness, PrepareMeta};

        struct Children {
            ages: Mutex<std::vec::IntoIter<u32>>,
            covered: Mutex<std::vec::IntoIter<String>>,
            calls: Mutex<Vec<String>>,
            picture: serde_json::Value,
        }
        impl ChildDispatcher for Children {
            fn submit(&self, index: u64, _: &str, export: &str, payload: String, cancel: CancelToken) -> Result<PendingChild> {
                let payload: serde_json::Value = serde_json::from_str(&payload).unwrap();
                let asked = payload.get("payload").unwrap_or(&payload);
                let says = |text: String| json!({"texts": [text], "finish_reason": "stop"});
                let fields = &asked["schema"]["properties"];
                let (call, reply) = match export {
                    "ask" if fields["youngest"].is_object() => {
                        (format!("age of {}", asked["images"].as_array().unwrap().len()), says(aged(self.ages.lock().unwrap().next().expect("one question too many"))))
                    }
                    "ask" if fields["covered"].is_object() => (format!("clothes in {}", asked["images"].as_array().unwrap().len()), says(json!({"covered": self.covered.lock().unwrap().next().expect("one question too many")}).to_string())),
                    "ask" if fields["head"].is_object() => ("head".into(), says(json!({"people": 1, "head": [300, 300, 700, 700], "expression": "other"}).to_string())),
                    "ask" => ("description".into(), says("A person.".into())),
                    "image" if payload.to_string().contains(who::CLOTHING) => ("view+".into(), self.picture.clone()),
                    "image" if payload.to_string().contains("headshot") => ("face".into(), self.picture.clone()),
                    "image" => ("view".into(), self.picture.clone()),
                    _ => (export.to_owned(), self.picture.clone()),
                };
                self.calls.lock().unwrap().push(call);
                Ok(PendingChild::ready(index, cancel, Ok(reply.to_string())))
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let mut staged = cozy_plugin_spec::StagedInputs::new();
        let [(body, picture), (face, _)] = [("body", 300), ("face", 600)].map(|(name, width)| {
            let png = strassen_media::encode_png_rgba(&vec![200; width * 300 * 4], width as u32, 300).unwrap();
            let id = format!("sha256:{}", cozytensors::sha256::hex_digest(&png));
            let picture = Image::from_handle("source-0", "image/png", width as u32, 300, cozytensors::sha256::digest(&png), png.len() as u64, None).unwrap();
            let path = dir.path().join(name);
            std::fs::write(&path, png).unwrap();
            staged.insert(cozy_plugin_spec::ResolvedStagedMedia::from_path(id.clone(), cozy_plugin_spec::MediaKind::Image, path));
            (id, serde_json::to_value(picture).unwrap())
        });
        let input = match function {
            "look" => json!({"body": body, "face": face, "instruction": "Running shorts and a vest."}),
            _ => json!({"images": [body]}),
        };
        let package = package();
        let mut operations = OperationRegistry::new();
        package.entrypoints.iter().for_each(|&entry| operations.register(entry).unwrap());
        let hints = package.prepare_invocation(function, input, &PrepareMeta::default(), Some(&staged)).unwrap();
        let covered: Vec<_> = covered.iter().map(ToString::to_string).collect();
        let children = Arc::new(Children { ages: Mutex::new(ages.to_vec().into_iter()), covered: Mutex::new(covered.into_iter()), calls: Mutex::default(), picture });
        let mut harness = LocalRunHarness::new().with_child_dispatcher(Arc::clone(&children) as Arc<dyn ChildDispatcher>);
        let mut host = HostAuthorSession::open_cpu(Arc::clone(&harness.engine), Arc::new(strassen::author::CheckpointWeightStore::new())).unwrap();
        let ended = host.run_entrypoint(&mut harness.env(), &operations, "_/character", function, None, &hints, Default::default());
        let calls = children.calls.lock().unwrap().join(", ");
        (calls, ended.map(|out| out.meta.warnings.into_iter().filter(|said| said["field"] == "clothing").collect()))
    }

    const NOT_ADULT: &str = "Cozy makes full-body sheets only of people who are clearly adults, and it couldn't tell that here.";
    const BARE: &str = "Cozy couldn't make this sheet with clothing that covers the body. Try a photo or a description with other clothes.";

    fn assert_refused(ended: Ended, words: &str) {
        let said = ended.unwrap_err().to_string();
        assert!(said.ends_with(&format!("request_refused: {words}")), "{said}");
    }

    /// The clothes are looked at only where somebody isn't clearly an adult, and asked for only if they don't cover the body (`cl-1812`).
    #[test]
    fn a_character_is_drawn_as_in_the_photo_unless_the_clothes_leave_the_body_bare() {
        const DRAWN: &str = "age of 1, head, crop, face, face, view, view";
        let (calls, ended) = run_with("prepare", &[17], &[]);
        assert_eq!(calls, "age of 1");
        assert_refused(ended, NOT_ADULT);
        let (calls, ended) = run_with("prepare", &[40], &[]);
        assert_eq!((calls, ended.unwrap().len()), (format!("{DRAWN}, description"), 0));
        let (calls, ended) = run_with("prepare", &[22], &["yes"]);
        assert_eq!((calls, ended.unwrap().len()), (format!("{DRAWN}, clothes in 2, description"), 0));
        let (calls, ended) = run_with("prepare", &[22], &["no", "yes"]);
        assert_eq!((calls, ended.unwrap().len()), (format!("{DRAWN}, clothes in 2, view+, view+, clothes in 2, description"), 1));
        for unclear in ["no", "perhaps", ""] {
            let (calls, ended) = run_with("prepare", &[22], &[unclear, unclear]);
            assert_eq!(calls, format!("{DRAWN}, clothes in 2, view+, view+, clothes in 2"));
            assert_refused(ended, BARE);
        }
    }

    /// A Look never sees the photos and takes free words (`cl-1812`).
    #[test]
    fn a_look_asks_of_both_source_sheets_and_of_what_the_words_drew() {
        const DRAWN: &str = "age of 2, crop, crop, crop, view, view, age of 1";
        let (calls, ended) = run_with("look", &[17], &[]);
        assert_eq!(calls, "age of 2", "nothing is drawn");
        assert_refused(ended, NOT_ADULT);
        let (calls, ended) = run_with("look", &[40, 17], &[]);
        assert_eq!(calls, DRAWN);
        assert_refused(ended, NOT_ADULT);
        let (calls, ended) = run_with("look", &[40, 40], &[]);
        assert_eq!((calls.as_str(), ended.unwrap().len()), (DRAWN, 0));
        for ages in [[22, 40], [40, 22]] {
            let (calls, ended) = run_with("look", &ages, &["yes"]);
            assert_eq!((calls, ended.unwrap().len()), (format!("{DRAWN}, clothes in 2"), 0));
        }
        let (calls, ended) = run_with("look", &[40, 22, 40], &["no", "yes"]);
        assert_eq!((calls, ended.unwrap().len()), (format!("{DRAWN}, clothes in 2, view+, view+, age of 1, clothes in 2"), 1));
        let (calls, ended) = run_with("look", &[40, 22, 17], &["no"]);
        assert_eq!(calls, format!("{DRAWN}, clothes in 2, view+, view+, age of 1"));
        assert_refused(ended, NOT_ADULT);
        assert_refused(run_with("look", &[22, 22, 22], &["no", "no"]).1, BARE);
    }
}

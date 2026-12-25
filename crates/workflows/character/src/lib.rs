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
struct CropRect {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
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

async fn draw(
    req: &mut Request<'_>,
    images: &[String],
    text: &str,
    aspect_ratio: &str,
    seed: Option<u64>,
    megapixels: f64,
    edit: bool,
) -> Result<Image> {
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
    let input = ImageInput::from_wire_value(json!({
        "prompt": { "text": text, "references": references },
        "aspect_ratio": aspect_ratio, "megapixels": megapixels, "seed": seed
    }))
    .map_err(invalid)?;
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
    let body = stitch_side_by_side(req, &front, &back, None).await?;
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

    stitch_side_by_side(req, &new_front, &new_back, None).await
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
}

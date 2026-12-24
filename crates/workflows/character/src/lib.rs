//! Character preparation is a weightless Strassen package. Children own the
//! model calls. The parent only selects photographic evidence and describes poses.
#![forbid(unsafe_code)]

use cozy_model_catalog::models::{
    birefnet::RemoveBackgroundInput,
    character::{CropInput, LookInput, PrepareInput, SPEC},
    qwen_image_2::ImageInput,
    qwen4::AskInput,
    upscale_models::UpscaleImageInput,
};
use cozy_plugin_spec::{ModelInputs as _, StagedMedia};
use serde::{Deserialize, Serialize};
use serde_json::json;
use strassen::prelude::*;
use strassen_model::{EntrypointPrepareHints, TypedEntrypointPackage, TypedPrepareCtx};

mod photos;

#[derive(Debug, Clone, Serialize, Deserialize, WireSchema)]
pub struct Sheets {
    pub body: Image,
    pub face: Image,
    /// Original photographic crop, independent of generated expression panels.
    pub identity: Image,
    pub description: String,
}

fn invalid(reason: impl ToString) -> AuthorError {
    AuthorError::InvalidOp {
        op: "character".into(),
        detail: reason.to_string(),
    }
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

async fn ask(req: &mut Request<'_>, images: &[String], prompt: &str) -> Result<String> {
    let input = AskInput::from_wire_value(json!({
        "images": images, "prompt": prompt, "temperature": 0.0, "thinking": false, "max_tokens": 384,
    })).map_err(invalid)?;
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
    seed: Option<u64>,
    ratio: &str,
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
        "aspect_ratio":ratio, "megapixels":4.0, "seed":seed
    }))
    .map_err(invalid)?;
    req.spawn(qwen_image_2::IMAGE, input).await
}

#[entrypoint(package = "_/character")]
async fn prepare(req: &mut Request<'_>, input: PrepareInput) -> Result<Sheets> {
    let photos = photos::select(req, input.images.len()).await?;
    let mut head = photos.head.staged_ref();
    if photos.head.width().max(photos.head.height()) < 512 {
        req.stage("Enhancing a small head crop");
        let input = UpscaleImageInput {
            image: StagedMedia::new(head.clone()).map_err(invalid)?,
            resolution: "1080p".into(),
        };
        match req.spawn(upscale_dat2::UPSCALE_IMAGE, input).await {
            Ok(image) => head = image.staged_ref(),
            Err(err) => {
                req.check_cancelled()?;
                req.warn(json!({"message":format!("Kept the original crop because upscaling failed: {err}")}));
            }
        }
    }
    req.stage("Generating front and back");
    let body = draw(
        req,
        &[photos.wide.clone(), head.clone()],
        TURNAROUND,
        input.seed,
        "1:1",
        false,
    )
    .await?;
    req.stage("Generating expressions");
    let mut views = vec![head];
    let mut label = |evidence: &Option<Image>| {
        evidence.as_ref().map(|photo| {
            if photo.content_digest() == photos.head.content_digest() {
                return 1;
            }
            views.push(photo.staged_ref());
            views.len()
        })
    };
    let smile = label(&photos.smile);
    let neutral = label(&photos.neutral);
    let poses = match (smile, neutral) {
        (Some(a), Some(b)) if a != b => {
            format!("The real smile is in <image{a}>. The relaxed expression is in <image{b}>. ")
        }
        _ => String::new(),
    };
    views.push(body.staged_ref());
    let face = draw(
        req,
        &views,
        &format!("{PORTRAITS} {poses}"),
        input.seed,
        "3:2",
        false,
    )
    .await?;
    req.stage("Describing the appearance");
    let description = match ask(req, &[body.staged_ref(), face.staged_ref()], DESCRIBE).await {
        Ok(text) => text.split_whitespace().collect::<Vec<_>>().join(" "),
        Err(err) => {
            req.check_cancelled()?;
            req.warn(json!({"message":format!("Both sheets were saved. Enter a description manually: {err}")}));
            String::new()
        }
    };
    // Never use generated expressions or a super-resolved face as identity evidence.
    req.stage("Isolating the original portrait");
    let cutout = RemoveBackgroundInput {
        image: StagedMedia::new(photos.head.staged_ref()).map_err(invalid)?,
        output_mode: "white".into(),
        output_format: "png".into(),
    };
    let identity = match req.spawn(birefnet::REMOVE_BACKGROUND, cutout).await {
        Ok(image) => image,
        Err(err) => {
            req.check_cancelled()?;
            req.warn(json!({"message":format!("Kept the original crop because background removal failed: {err}")}));
            photos.head
        }
    };
    Ok(Sheets {
        identity,
        body,
        face,
        description,
    })
}

/// The existing face stays with the Look. Editing the turnaround requires one
/// image child, no new identity selection, captioner or facial regeneration.
#[entrypoint(package = "_/character")]
async fn look(req: &mut Request<'_>, input: LookInput) -> Result<Image> {
    let change = input.instruction.trim();
    if change.is_empty() {
        return Err(invalid("Describe the new Look."));
    }
    let body = req.staged_image("source-0")?;
    let face = req.staged_image("source-1")?;
    let text = format!(
        "Edit the front and back of the same character in <image1>. {change} Keep the identity from <image2>. Preserve everything else, both poses, framing and studio background. No text or extra figures."
    );
    draw(
        req,
        &[body.staged_ref(), face.staged_ref()],
        &text,
        input.seed,
        "1:1",
        true,
    )
    .await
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
    req.register_image_rgba8(input.width, input.height, pixels)
}

const TURNAROUND: &str = "Studio catalog photograph. Two head-to-toe views of exactly one adult in a single seamless picture, facing the lens at left and directly away at right. The person at left stands square to camera, head upright and level, eyes straight at lens, relaxed cheeks, closed lips at rest. Both hands open, arms a little clear of the sides, feet shoulder width, both soles on the same ground. Both bodies the same height. The head detail in <image2> shows this person's identity. Copy their actual facial proportions, skin texture, hairline, color and age. Take their clothing and build from <image1>. Pose them afresh, remove props and scenery, create a light gray photo studio with soft even light. Full shoes and top of head visible. No extra figures, details, lettering or borders.";

const PORTRAITS: &str = "Two equal studio portraits of one person side by side in a single horizontal image. Both portraits face the camera directly with a level head, the same scale, even lighting and a plain light gray background. Use <image1> for precise identity and the last picture for appearance. Keep the entire hair, chin, neck and clothed shoulders visible on both sides. Match the person's age, skin texture, natural asymmetry and visible tooth spacing. Left portrait has a relaxed neutral face with lips together. Right portrait has the person's natural broad smile with teeth visible and cheeks raised. Exactly two views. No extra faces, borders, words, props or profile views.";

const DESCRIBE: &str = "These two reference sheets show one character. In under 65 words describe distinguishing facial features, hair, build and clothing for use in other scenes. Omit uncertain details, background, expression, poses, props and page layout. Plain prose only.";

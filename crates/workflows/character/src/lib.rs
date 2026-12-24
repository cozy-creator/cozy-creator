//! Character preparation is a weightless Strassen package. Children own the
//! model calls. The parent only selects photographic evidence and describes poses.
#![forbid(unsafe_code)]

use cozy_model_catalog::models::{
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
        "aspect_ratio":"1:1", "megapixels":4.0, "seed":seed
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
        &format!("{PORTRAITS} {poses}{QUADRANTS}"),
        input.seed,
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
    Ok(Sheets {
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

const PORTRAITS: &str = "One person, four separate studio head-and-shoulders photographs. Silent contact print of exactly two rows and two columns. Use <image1> for precise facial likeness, the last reference for appearance. Match the identity, ears, nose, visible tooth spacing, age, natural skin texture and hairstyle in all four views. Show the full hair, neck and clothed shoulders in each photo. Even light, plain neutral gray background, no text, props or borders.";

const QUADRANTS: &str = "Top left: relaxed face directly toward camera, lips together. Top right: strict 90-degree side profile facing right, one eye visible, the nose in silhouette, lips still closed. Bottom left: directly facing camera showing the person's characteristic broad toothy smile. Bottom right: the exact same smile with teeth still visible at a three-quarter angle.";

const DESCRIBE: &str = "These two reference sheets show one character. In under 65 words describe distinguishing facial features, hair, build and clothing for use in other scenes. Omit uncertain details, background, expression, poses, props and page layout. Plain prose only.";

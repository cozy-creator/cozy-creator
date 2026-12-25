//! Both panels are inferred portraits. A matching expression in the sources
//! guides the edit, but no raw pixels are copied into the published sheet.

use super::{draw, invalid, photos::Views};
use strassen::prelude::*;
use strassen_media::{RoundingMode, resize_lanczos_rgba8_premultiplied};

const SIDE: usize = 1024;

pub(super) async fn sheet(
    req: &mut Request<'_>,
    views: &Views,
    seed: Option<u64>,
) -> Result<(Image, Image)> {
    req.stage("Generating the neutral portrait");
    let neutral = portrait(req, views, false, seed).await?;
    req.stage("Generating the smiling portrait");
    let smile = portrait(req, views, true, seed).await?;
    let mut pixels = vec![0; 2 * SIDE * SIDE * 4];
    for (index, panel) in [&neutral, &smile].into_iter().enumerate() {
        req.check_cancelled()?;
        let image = req.open_image(panel).await?;
        let (w, h) = (image.width() as usize, image.height() as usize);
        if w == 0 || w != h {
            return Err(invalid("Expected a square generated portrait."));
        }
        let rgba = image.to_rgba8()?;
        let rgba = if w == SIDE {
            rgba
        } else {
            resize_lanczos_rgba8_premultiplied(&rgba, w, h, SIDE, SIDE, RoundingMode::TiesToEven)
                .map_err(invalid)?
        };
        for (row, data) in rgba.chunks_exact(SIDE * 4).enumerate() {
            let start = (2 * row + index) * SIDE * 4;
            pixels[start..start + data.len()].copy_from_slice(data);
        }
    }
    let sheet = req
        .image_from_host(
            HostImage::from_rgba8((2 * SIDE) as u32, SIDE as u32, pixels)?,
            &ImageEncode::rgba_png(),
        )
        .await?;
    Ok((sheet, neutral))
}

async fn portrait(
    req: &mut Request<'_>,
    views: &Views,
    smiling: bool,
    seed: Option<u64>,
) -> Result<Image> {
    req.check_cancelled()?;
    let photo = if smiling {
        &views.smile
    } else {
        &views.neutral
    };
    let expression = match (smiling, photo.is_some()) {
        (true, true) => "Keep this person's own smile, tooth visibility, cheek lift and eye shape.",
        (false, true) => "Keep this person's neutral resting expression.",
        (true, false) => {
            "Give the person a broad, genuine smile with their upper teeth visible. The mouth corners lift, cheeks rise and the eyes narrow naturally."
        }
        (false, false) => {
            "Relax the mouth corners and cheeks for a neutral resting expression. Let the eyes open naturally and the lips rest together."
        }
    };
    let prompt = format!(
        "Edit <image1>. Make a single clear studio headshot of this same person. {expression} Preserve the distinctive facial proportions, natural asymmetries, age, skin tone, hair and hairline. Front-facing, eyes toward camera, full head including hair and chin, neck and clothed shoulders. Even light on a plain light gray background. Remove any props and scenery. No other people, panels or text."
    );
    let source = photo.as_ref().unwrap_or(&views.head);
    draw(req, &[source.staged_ref()], &prompt, seed, 1.0, true).await
}

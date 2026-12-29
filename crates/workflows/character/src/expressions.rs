//! Both panels are inferred portraits. A matching expression in the sources
//! guides the edit, but no raw pixels are copied into the published sheet.

use super::{draw, invalid, photos::Views, stitch_side_by_side};
use strassen::prelude::*;

/// Target resolution per square facial-expression panel (`2 MP` for sharper facial likeness, `cr-677`).
pub(super) const EXPRESSION_MEGAPIXELS: f64 = 2.0;

#[inline]
pub(super) fn smile_seed(seed: Option<u64>) -> Option<u64> {
    seed.map(|s| s.wrapping_add(1))
}

pub(super) async fn sheet(
    req: &mut Request<'_>,
    views: &Views,
    seed: Option<u64>,
) -> Result<(Image, Image)> {
    req.stage("Generating the neutral portrait");
    let neutral = portrait(req, views, false, seed).await?;
    req.stage("Generating the smiling portrait");
    let smile = portrait(req, views, true, smile_seed(seed)).await?;
    for panel in [&neutral, &smile] {
        if panel.width() == 0 || panel.width() != panel.height() {
            return Err(invalid("Expected a square generated portrait."));
        }
    }
    let sheet = stitch_side_by_side(req, &neutral, &smile, None).await?;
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
        "Edit <image1>. Make a single clear studio headshot of this same person. {expression} Preserve the distinctive facial proportions, natural asymmetries, age, skin tone, hair and hairline. Remove all head and face accessories completely: no hats, caps, beanies, hoods, helmets, glasses, eyeglasses, sunglasses, headbands, headphones, earpieces, or face coverings or masks — show them bare-headed with unobstructed eyes, eyebrows, hairline, and ears. Front-facing, eyes toward camera, full head including hair and chin, neck and clothed shoulders. Soft even light on a plain solid pure white seamless studio background. Remove any props and scenery. No other people, panels, lettering, or borders."
    );
    let source = photo.as_ref().unwrap_or(&views.head);
    draw(
        req,
        &[source.staged_ref()],
        &prompt,
        "1:1",
        seed,
        EXPRESSION_MEGAPIXELS,
        true,
    )
    .await
}

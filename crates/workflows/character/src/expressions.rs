//! A photograph always takes precedence over a generated expression.
//! One edit can only fill one panel, never replace both halves of a sheet.

use super::{draw, invalid, photos::Views};
use strassen::prelude::*;
use strassen_media::{RoundingMode, resize_lanczos_rgba8_premultiplied};

const SIDE: usize = 1024;
const REST: &str = "Edit <image1>. Give the person a neutral resting expression. Relax the mouth corners, lower the cheeks and let the eyes open naturally. The lips rest together. Preserve the individual’s distinctive face, facial proportions, skin texture, hair, gaze, camera angle and surroundings. Keep every unrelated detail unchanged. Make this a clear photograph without retouching.";
const SMILE: &str = "Edit <image1>. Give the person a broad, genuine smile with their upper teeth visible. The mouth corners lift, cheeks rise, and the eyes narrow naturally. Preserve the individual’s distinctive face, facial proportions, skin texture, hair, gaze, camera angle and surroundings. Keep every unrelated detail unchanged. Make this a clear photograph without retouching.";

pub(super) async fn sheet(
    req: &mut Request<'_>,
    views: &Views,
    seed: Option<u64>,
) -> Result<Image> {
    let mut sheet = vec![255u8; 2 * SIDE * SIDE * 4];
    let panels = [
        (
            views.neutral.as_ref(),
            REST,
            "Inferring a neutral expression",
        ),
        (views.smile.as_ref(), SMILE, "Inferring a smile"),
    ];
    for (index, (observed, prompt, stage)) in panels.into_iter().enumerate() {
        req.check_cancelled()?;
        let edit;
        let image = if let Some(original) = observed {
            original
        } else {
            req.stage(stage);
            // Even when both expressions are missing, start each from the original head.
            edit = draw(req, &[views.head.staged_ref()], prompt, seed, 1.0, true).await?;
            &edit
        };
        let photo = req.open_image(image).await?;
        let (w, h) = (photo.width() as usize, photo.height() as usize);
        if w == 0 || h == 0 {
            return Err(invalid("Empty expression panel."));
        }
        // Fit by the longer edge. Never stretch the face or crop away hair or chin.
        let scale = SIDE as f64 / w.max(h) as f64;
        let width = ((w as f64 * scale).round() as usize).clamp(1, SIDE);
        let height = ((h as f64 * scale).round() as usize).clamp(1, SIDE);
        let pixels = photo.to_rgba8()?;
        let fitted = if (w, h) == (width, height) {
            pixels
        } else {
            resize_lanczos_rgba8_premultiplied(
                &pixels,
                w,
                h,
                width,
                height,
                RoundingMode::TiesToEven,
            )
            .map_err(invalid)?
        };
        let left = index * SIDE + (SIDE - width) / 2;
        let top = (SIDE - height) / 2;
        for (row, data) in fitted.chunks_exact(width * 4).enumerate() {
            let offset = ((top + row) * 2 * SIDE + left) * 4;
            sheet[offset..offset + data.len()].copy_from_slice(data);
        }
    }
    req.register_image_rgba8((2 * SIDE) as u32, SIDE as u32, sheet)
}

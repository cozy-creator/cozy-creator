//! Prepare ordered references for a straight-alpha VAE and a white-backed vision encoder.

use cozy_plugin_spec::StagedMedia;
use strassen_media::edit_frame::{
    EditFrame, aspect_ratio_mismatches, outpaint_paste_allowed, prepare_edit_frame,
    prepare_edit_frame_rgba8,
};
use strassen_media::edit_preserve::{
    KeepUnchangedConfig, SourceImage, preserve_unchanged_rgba8_masked,
};
use strassen_media::image::{composite_rgba8_over_white, composite_rgba8_over_white_in_place};
use strassen_media::resize::{RoundingMode, resize_cover_crop_rgb8, resize_cover_crop_rgba8};

use crate::media::decode_staged_image_rgba;
use crate::{BoundReferenceRecord, ModelError, Result, TextEncodeRefMedia, TextEncodeRgbImage};

type Size = (u32, u32);

/// The first image can set the canvas. Decode the rest on demand, never holding
/// the entire set of originals in addition to both sets of fitted images.
pub fn rgba_references(
    media: &[StagedMedia],
    edit: bool,
    frame: Option<EditFrame>,
    canvas: impl FnOnce(Option<Size>) -> Result<Size>,
    fit: impl Fn(usize, Size, Size) -> Result<Size>,
) -> Result<(Size, RgbaReferences)> {
    let mut images = media.iter().map(decode_staged_image_rgba);
    let first = images.next().transpose()?;
    let size = canvas(first.as_ref().map(|(w, h, _, _)| (*w, *h)))?;
    let mut refs = RgbaReferences::default();
    for (i, decoded) in first.into_iter().map(Ok).chain(images).enumerate() {
        let (w, h, rgba, digest) = decoded?;
        let target = fit(i, (w, h), size)?;
        refs.push(
            rgba,
            (w, h),
            target,
            size,
            if i == 0 { frame } else { None },
            edit && i == 0,
            digest,
        )?;
    }
    Ok((size, refs))
}

#[derive(Default)]
pub struct RgbaReferences {
    records: Vec<BoundReferenceRecord>,
    vision: Vec<TextEncodeRefMedia>,
    sources: Vec<SourceImage>,
    // When the first VAE input is already canvas-sized, reuse it after the last retry.
    paste: Option<(Vec<u8>, Option<SourceImage>)>,
}

impl RgbaReferences {
    pub fn take_vision(&mut self) -> Vec<TextEncodeRefMedia> {
        std::mem::take(&mut self.vision)
    }

    pub fn sources(&self) -> &[SourceImage] {
        &self.sources
    }

    /// Scratch for sequential encodes is bounded by the most expensive actual input.
    pub fn peak_encode_bytes(&self, estimate: impl Fn(u32, u32) -> u64) -> u64 {
        self.sources
            .iter()
            .map(|s| estimate(s.width as u32, s.height as u32))
            .max()
            .unwrap_or_default()
    }

    pub fn finish(self) -> (Vec<BoundReferenceRecord>, Option<Outpaint>) {
        let keep = self.paste.and_then(|(mask, full)| {
            let source = full.or_else(|| self.sources.into_iter().next())?;
            Some(Outpaint { mask, source })
        });
        (self.records, keep)
    }

    #[allow(clippy::too_many_arguments)]
    fn push(
        &mut self,
        rgba: Vec<u8>,
        (w, h): Size,
        (tw, th): Size,
        (cw, ch): Size,
        frame: Option<EditFrame>,
        edit: bool,
        digest: String,
    ) -> Result<()> {
        let invalid = |e: strassen_media::MediaError| ModelError::InvalidInput(e.to_string());
        let src = SourceImage::rgba8(w as usize, h as usize, rgba).map_err(invalid)?;
        let (sw, sh, dw, dh) = (src.width, src.height, tw as usize, th as usize);
        let (rgba, rgb) = if let Some(frame) =
            frame.filter(|f| !f.is_identity() || aspect_ratio_mismatches(w, h, cw, ch))
        {
            let render = |x, y| {
                prepare_edit_frame_rgba8(&src.pixels, w, h, &frame, x, y)
                    .map_err(ModelError::InvalidInput)
            };
            let white = composite_rgba8_over_white(&src.pixels);
            let vision = |x, y| {
                prepare_edit_frame(&white, w, h, &frame, x, y).map_err(ModelError::InvalidInput)
            };
            let prepared = vision(tw, th)?;
            if edit {
                let same = (tw, th) == (cw, ch);
                let mask = if same {
                    prepared.mask_gray
                } else {
                    vision(cw, ch)?.mask_gray
                };
                if let Some(mask) = mask
                    && outpaint_paste_allowed(Some(&mask), &frame, w, h, cw, ch)
                {
                    let full = if same {
                        None
                    } else {
                        Some(
                            SourceImage::rgba8(cw as usize, ch as usize, render(cw, ch)?)
                                .map_err(invalid)?,
                        )
                    };
                    self.paste = Some((mask, full));
                }
            }
            (render(tw, th)?, prepared.rgb)
        } else if (w, h) == (tw, th) {
            let white = composite_rgba8_over_white(&src.pixels);
            (src.pixels, white)
        } else {
            // Premultiplied filtering for the VAE and compositing BEFORE filtering for vision.
            let even = RoundingMode::TiesToEven;
            let resized =
                resize_cover_crop_rgba8(&src.pixels, sw, sh, dw, dh, even).map_err(invalid)?;
            let white = composite_rgba8_over_white_in_place(src.pixels);
            (
                resized,
                resize_cover_crop_rgb8(&white, sw, sh, dw, dh, even).map_err(invalid)?,
            )
        };
        let image = TextEncodeRgbImage::validated(tw, th, rgb)?;
        self.sources
            .push(SourceImage::rgba8(dw, dh, rgba).map_err(invalid)?);
        self.vision.push(TextEncodeRefMedia::Image(image));
        self.records.push(BoundReferenceRecord {
            digest,
            role: if edit { "edit" } else { "reference" }.into(),
        });
        Ok(())
    }
}

pub struct Outpaint {
    mask: Vec<u8>,
    source: SourceImage,
}

impl Outpaint {
    pub fn preserve(&self, rgba: Vec<u8>, width: u32, height: u32) -> Result<Vec<u8>> {
        preserve_unchanged_rgba8_masked(
            &self.source,
            Some(&self.mask),
            rgba,
            width as usize,
            height as usize,
            &KeepUnchangedConfig::default(),
        )
        .map(|(kept, _)| kept)
        .map_err(|e| ModelError::Execution(format!("edit pixel preservation failed: {e}")))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use cozy_plugin_spec::{MediaKind, ResolvedStagedMedia, StagedInputs};
    use strassen_media::image::encode_png_rgba;

    fn rgba_fixture() -> Vec<u8> {
        (0..256)
            .flat_map(|k| [k as u8, (255 - k) as u8, (41 * k) as u8, (k * 17) as u8])
            .collect()
    }

    #[test]
    fn peak_uses_real_inputs_even_for_opposite_orientations() {
        let mut refs = RgbaReferences::default();
        let estimate = |w: u32, h: u32| u64::from(w) * u64::from(h);
        assert_eq!(refs.peak_encode_bytes(estimate), 0);
        for size in [(8, 32), (32, 8)] {
            refs.push(rgba_fixture(), size, size, size, None, false, "ref".into())
                .unwrap();
        }
        assert_eq!(refs.peak_encode_bytes(estimate), 256);
    }

    #[test]
    fn no_copy_when_already_fitted_and_no_partial_invalid_record() {
        let mut refs = RgbaReferences::default();
        let rgba = rgba_fixture();
        let ptr = rgba.as_ptr();
        let size = (16, 16);
        refs.push(rgba, size, size, size, None, false, "one".into())
            .unwrap();
        assert_eq!(refs.sources()[0].pixels.as_ptr(), ptr);
        assert!(
            refs.push(vec![0], size, size, size, None, false, "bad".into())
                .is_err()
        );
        assert_eq!(refs.sources().len(), 1);
        assert_eq!(refs.take_vision().len(), 1);
        let (records, keep) = refs.finish();
        assert_eq!(records.len(), 1);
        assert!(keep.is_none());
    }

    #[test]
    fn ordered_staged_pixels_keep_distinct_vision_and_vae_transforms() {
        let dir = tempfile::tempdir().unwrap();
        let original = rgba_fixture();
        let mut files = vec![];
        let mut hashes = vec![];
        for (id, w, h) in [("edit", 16, 16), ("detail", 32, 8)] {
            let path = dir.path().join(format!("{id}.png"));
            let png = encode_png_rgba(&original, w, h).unwrap();
            std::fs::write(&path, &png).unwrap();
            hashes.push(format!("sha256:{}", tensorfs::sha256::hex_digest(&png)));
            let mut staged = StagedInputs::new();
            staged.insert(ResolvedStagedMedia::from_path(id, MediaKind::Image, path));
            let mut m = StagedMedia::new(id).unwrap();
            m.resolve(id, MediaKind::Image, &staged).unwrap();
            files.push(m);
        }
        let frame = EditFrame {
            x: -0.5,
            y: -0.5,
            w: 2.,
            h: 2.,
        };
        for size in [(32, 32), (16, 16)] {
            let (_, mut refs) = rgba_references(
                &files,
                true,
                Some(frame),
                |first| {
                    assert_eq!(first, Some((16, 16)));
                    Ok((32, 32))
                },
                |i, _, _| Ok(if i == 0 { size } else { (13, 5) }),
            )
            .unwrap();
            let vision = refs.take_vision();
            let white = composite_rgba8_over_white(&original);
            let expected = prepare_edit_frame(&white, 16, 16, &frame, size.0, size.1).unwrap();
            let compare_rgb = |w, h, pixels| {
                TextEncodeRefMedia::Image(TextEncodeRgbImage::validated(w, h, pixels).unwrap())
            };
            assert_eq!(vision[0], compare_rgb(size.0, size.1, expected.rgb));
            assert_eq!(
                refs.sources()[0].pixels,
                prepare_edit_frame_rgba8(&original, 16, 16, &frame, size.0, size.1).unwrap()
            );
            let even = RoundingMode::TiesToEven;
            let expected = resize_cover_crop_rgb8(&white, 32, 8, 13, 5, even).unwrap();
            assert_ne!(
                expected,
                composite_rgba8_over_white(&refs.sources()[1].pixels)
            );
            assert_eq!(vision[1], compare_rgb(13, 5, expected));
            assert_eq!(
                refs.sources()[1].pixels,
                resize_cover_crop_rgba8(&original, 32, 8, 13, 5, even).unwrap()
            );
            let address = refs.sources()[0].pixels.as_ptr();
            let (records, keep) = refs.finish();
            assert_eq!(
                records.iter().map(|r| &r.digest).collect::<Vec<_>>(),
                hashes.iter().collect::<Vec<_>>()
            );
            assert_eq!(
                (&*records[0].role, &*records[1].role),
                ("edit", "reference")
            );
            let keep = keep.unwrap();
            assert_eq!(
                keep.mask,
                prepare_edit_frame(&white, 16, 16, &frame, 32, 32)
                    .unwrap()
                    .mask_gray
                    .unwrap()
            );
            assert_eq!(
                keep.source.pixels,
                prepare_edit_frame_rgba8(&original, 16, 16, &frame, 32, 32).unwrap()
            );
            if size == (32, 32) {
                assert_eq!(keep.source.pixels.as_ptr(), address);
            }
        }
    }
}

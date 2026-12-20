//! Ordered RGB collections with per-image metadata.
use crate::{ModelError, Result, RunCtx};
use cozy_plugin_spec::{ImageFormat, ModelOutput};
use strassen_media::image;

impl RunCtx<'_> {
    /// Emit an ordered set of RGB crops with one metadata record per artifact.
    /// Empty collections are valid. The plugin records its collection-level taps.
    pub fn emit_rgb8_collection<'a>(
        &mut self,
        images: impl IntoIterator<
            Item = (
                &'a image::RgbImage,
                std::collections::BTreeMap<String, serde_json::Value>,
            ),
        >,
        format: ImageFormat,
    ) -> Result<ModelOutput> {
        let codec = match format {
            ImageFormat::Png => image::ImageOutputFormat::Png,
            ImageFormat::Webp => image::ImageOutputFormat::Webp,
            ImageFormat::Jpeg => {
                return Err(ModelError::InvalidInput(
                    "expected PNG or lossless WebP".into(),
                ));
            }
        };
        let mut artifacts = Vec::new();
        let mut tags = Vec::new();
        for (frame, tag) in images {
            if self.is_cancelled() {
                return Err(ModelError::Cancelled);
            }
            let size_error = |_| ModelError::InvalidInput("image dimensions overflow".into());
            let w = u32::try_from(frame.width).map_err(size_error)?;
            let h = u32::try_from(frame.height).map_err(size_error)?;
            let bytes = image::encode_image_rgb(&frame.data, w, h, codec)?;
            let image = self.emit_image(bytes, format, w, h, None, None)?;
            artifacts.push(cozy_plugin_spec::OutputArtifact::Image(image));
            tags.push(tag);
        }
        let meta = self.run_meta_mut();
        meta.format = format;
        meta.image_collection_result = true;
        meta.per_image_meta = tags;
        Ok(ModelOutput::Multi { artifacts })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn catalog_wire_collection_preserves_order_and_empty_result() {
        use std::collections::BTreeMap;
        let mut harness = crate::LocalRunHarness::new().with_taps_enabled();
        let mut ctx = harness.ctx().unwrap();
        let empty = ctx.emit_rgb8_collection([], ImageFormat::Png).unwrap();
        assert!(matches!(empty, ModelOutput::Multi { artifacts } if artifacts.is_empty()));
        let img = image::RgbImage::new(1, 1, vec![10, 20, 30]).unwrap();
        let images = [42, 7].map(|id| (&img, BTreeMap::from([("source".into(), id.into())])));
        let batch = ctx.emit_rgb8_collection(images, ImageFormat::Png).unwrap();
        assert!(matches!(batch, ModelOutput::Multi { artifacts } if artifacts.len()==2));
        assert!(ctx.run_meta().image_collection_result);
        assert_eq!(ctx.run_meta().per_image_meta[0]["source"], 42);
        assert_eq!(ctx.run_meta().per_image_meta[1]["source"], 7);
        assert_eq!(ctx.emitted_images().len(), 2);
        assert!(ctx.tap_recorder().samples().is_empty());
    }
}

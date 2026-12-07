//! Flagship model family identification & dispatch across `crates/models/*`
//! (`flux-2`, `minimax-h3`, `ltx-2-5`, `qwen-image-2`, `sdxl`).

use std::path::Path;

use strassen::kernels::SmArch;
use strassen::models::{DenoiseGeometry, DitArchitecture, ModelFamily};
use strassen::{Error, InspectPlanReport, Result, inspect_header_with_architecture};
use tensorfs::format::Header;

/// Identify the flagship model architecture described by a `cozytensors/1` [`Header`].
///
/// Dispatches cleanly across all five flagship Rust models in `crates/models/*`:
/// - `flux-2` (`Flux2Transformer2DModel`)
/// - `minimax-h3` (`MiniMaxH3Transformer3DModel`)
/// - `ltx-2-5` (`LTX2VideoTransformer3DModel`)
/// - `qwen-image-2` (`QwenImage21Transformer2DModel`)
/// - `sdxl` (`UNet2DConditionModel`)
pub fn resolve_architecture(header: &Header) -> Result<Box<dyn DitArchitecture>> {
    if let Some(comp) = header.component("transformer") {
        if flux_2::looks_like_flux2_component(comp) {
            let model = flux_2::Flux2Model::from_component(comp)
                .map_err(|e| Error::Config(e.to_string()))?;
            return Ok(Box::new(model));
        }
        if minimax_h3::looks_like_minimax_h3_component(comp) {
            let model = minimax_h3::MinimaxH3Model::from_component(comp)
                .map_err(|e| Error::Config(e.to_string()))?;
            return Ok(Box::new(model));
        }
        if ltx_2_5::looks_like_ltx25_component(comp) {
            let model = ltx_2_5::Ltx25Model::from_component(comp)
                .map_err(|e| Error::Config(e.to_string()))?;
            return Ok(Box::new(model));
        }
        if qwen_image_2::looks_like_qwen_image_2_component(comp) {
            let model = qwen_image_2::QwenImage2Model::from_component(comp)
                .map_err(|e| Error::Config(e.to_string()))?;
            return Ok(Box::new(model));
        }
    }

    if let Some(comp) = header.component("unet")
        && sdxl::looks_like_sdxl_unet(comp)
    {
        let model =
            sdxl::SdxlModel::from_component(comp).map_err(|e| Error::Config(e.to_string()))?;
        return Ok(Box::new(model));
    }

    // Fallback scan across all components in case a checkpoint uses a non-standard component key.
    for comp in header.components() {
        if flux_2::looks_like_flux2_component(comp) {
            let model = flux_2::Flux2Model::from_component(comp)
                .map_err(|e| Error::Config(e.to_string()))?;
            return Ok(Box::new(model));
        }
        if minimax_h3::looks_like_minimax_h3_component(comp) {
            let model = minimax_h3::MinimaxH3Model::from_component(comp)
                .map_err(|e| Error::Config(e.to_string()))?;
            return Ok(Box::new(model));
        }
        if ltx_2_5::looks_like_ltx25_component(comp) {
            let model = ltx_2_5::Ltx25Model::from_component(comp)
                .map_err(|e| Error::Config(e.to_string()))?;
            return Ok(Box::new(model));
        }
        if qwen_image_2::looks_like_qwen_image_2_component(comp) {
            let model = qwen_image_2::QwenImage2Model::from_component(comp)
                .map_err(|e| Error::Config(e.to_string()))?;
            return Ok(Box::new(model));
        }
        if sdxl::looks_like_sdxl_unet(comp) {
            let model =
                sdxl::SdxlModel::from_component(comp).map_err(|e| Error::Config(e.to_string()))?;
            return Ok(Box::new(model));
        }
    }

    let names: Vec<String> = header
        .components()
        .iter()
        .map(|c| format!("{}:{}", c.name, c.class.name))
        .collect();
    Err(Error::UnsupportedArchitecture(format!(
        "no supported flagship model component found in checkpoint (components: {})",
        names.join(", ")
    )))
}

/// All flagship model families wired into `cozy-runtime`.
pub const SUPPORTED_MODEL_FAMILIES: &[ModelFamily] = &[
    ModelFamily::Flux2,
    ModelFamily::MinimaxH3,
    ModelFamily::Ltx25,
    ModelFamily::QwenImage2,
    ModelFamily::Sdxl,
];

/// Load a `.cozytensors` header file or folder on disk and build a verified offline VMM
/// streaming + per-block `CUgraphExec` plan across any supported flagship model family.
pub fn inspect_checkpoint(
    path: &Path,
    vram_budget_bytes: u64,
    geom: DenoiseGeometry,
    steps: usize,
    turbo: bool,
    target_arch: SmArch,
) -> Result<InspectPlanReport> {
    let checkpoint = tensorfs::store::Checkpoint::folder(path, None)?;
    let header = checkpoint.header();
    let arch = resolve_architecture(header)?;
    inspect_header_with_architecture(
        header,
        arch.as_ref(),
        vram_budget_bytes,
        geom,
        steps,
        turbo,
        target_arch,
    )
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Location, Metadata, ObjectRef, Tensor};

    use super::*;

    fn header_for_arch(arch: &dyn DitArchitecture) -> Header {
        let mut cursor = 0u64;
        let align = tensorfs::format::layout::ALIGN;
        let mut tensors = Vec::new();
        for exp in arch.expected_tensors() {
            cursor = (cursor + align - 1) & !(align - 1);
            let len = Dtype::BF16.byte_len(&exp.shape).unwrap();
            tensors.push(Tensor {
                key: exp.key,
                dtype: Dtype::BF16,
                shape: exp.shape,
                body: Body::Data(Location {
                    chunk: 0,
                    offset: cursor,
                    length: len,
                }),
            });
            cursor += len;
        }
        cursor = (cursor + align - 1) & !(align - 1);
        let chunk = ObjectRef {
            sha256: "b".repeat(64),
            length: cursor,
        };
        let comp = Component {
            name: arch.component_name().into(),
            class: ClassRef::new("diffusers", "0.36.0", arch.class_names()[0]),
            config: Config::new(),
            tensors,
            assets: BTreeMap::new(),
            config_file: None,
        };
        Header::new(vec![chunk], None, vec![comp], Metadata::new()).unwrap()
    }

    #[test]
    fn dispatches_all_five_flagship_model_families() {
        let cases: Vec<(ModelFamily, Box<dyn DitArchitecture>)> = vec![
            (ModelFamily::Flux2, Box::new(flux_2::Flux2Model::klein_4b())),
            (ModelFamily::MinimaxH3, Box::new(minimax_h3::MinimaxH3Model::fl2va())),
            (ModelFamily::Ltx25, Box::new(ltx_2_5::Ltx25Model::ltx25_22b())),
            (
                ModelFamily::QwenImage2,
                Box::new(qwen_image_2::QwenImage2Model::base_21()),
            ),
            (ModelFamily::Sdxl, Box::new(sdxl::SdxlModel::base_1_0())),
        ];

        for (expected_family, model) in cases {
            let header = header_for_arch(model.as_ref());
            let resolved = resolve_architecture(&header).unwrap();
            assert_eq!(resolved.family(), expected_family);
            assert_eq!(resolved.component_name(), model.component_name());
        }
    }
}

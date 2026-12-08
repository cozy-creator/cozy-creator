//! Tier-1 model family identification & dispatch across `crates/models/*`
//! (`flux-2`, `minimax-h3`, `minimax-h3-image`, `orbit`, `ltx-2-5`, `qwen-image-2`,
//! `sdxl`, `upscale-dat2`, `birefnet`).

use std::collections::BTreeMap;
use std::path::Path;

use strassen::kernels::SmArch;
use strassen::models::{DenoiseGeometry, DitArchitecture, ModelFamily};
use strassen::{Error, InspectPlanReport, Result, inspect_header_with_architecture};
use tensorfs::format::{Component, Header};

/// Resolved Tier-1 model from a `cozytensors/1` [`Header`]: either a DiT/UNet architecture
/// implementing [`DitArchitecture`], or a standalone non-DiT vision model (`upscale-dat2`,
/// `birefnet`) wired cleanly without shoehorning into [`DitArchitecture`].
pub enum ResolvedModel {
    Dit(Box<dyn DitArchitecture>),
    UpscaleDat2 {
        component_name: String,
        config: upscale_dat2::Dat2Config,
        variant: String,
        /// Optional leading tensor key prefix (`"model."` or `""`).
        key_prefix: String,
    },
    BiRefNet {
        component_name: String,
        config: birefnet::BiRefNetConfig,
        variant: String,
        /// Optional leading tensor key prefix (`"model."` or `""`).
        key_prefix: String,
    },
}

impl ResolvedModel {
    pub fn family(&self) -> ModelFamily {
        match self {
            Self::Dit(arch) => arch.family(),
            Self::UpscaleDat2 { .. } => ModelFamily::UpscaleDat2,
            Self::BiRefNet { .. } => ModelFamily::BiRefNet,
        }
    }

    pub fn variant_name(&self) -> String {
        match self {
            Self::Dit(arch) => arch.variant_name(),
            Self::UpscaleDat2 { variant, .. } => variant.clone(),
            Self::BiRefNet { variant, .. } => variant.clone(),
        }
    }

    pub fn component_name(&self) -> &str {
        match self {
            Self::Dit(arch) => arch.component_name(),
            Self::UpscaleDat2 { component_name, .. } => component_name.as_str(),
            Self::BiRefNet { component_name, .. } => component_name.as_str(),
        }
    }

    pub fn as_dit(&self) -> Option<&dyn DitArchitecture> {
        match self {
            Self::Dit(arch) => Some(arch.as_ref()),
            Self::UpscaleDat2 { .. } | Self::BiRefNet { .. } => None,
        }
    }
}

fn try_resolve_dit_component(comp: &Component) -> Result<Option<Box<dyn DitArchitecture>>> {
    if flux_2::looks_like_flux2_component(comp) {
        let model =
            flux_2::Flux2Model::from_component(comp).map_err(|e| Error::Config(e.to_string()))?;
        return Ok(Some(Box::new(model)));
    }
    if minimax_h3::looks_like_minimax_h3_component(comp) {
        let model = minimax_h3::MinimaxH3Model::from_component(comp)
            .map_err(|e| Error::Config(e.to_string()))?;
        return Ok(Some(Box::new(model)));
    }
    if minimax_h3::looks_like_minimax_h3_image_component(comp) {
        let model = minimax_h3::MinimaxH3ImageModel::from_component(comp)
            .map_err(|e| Error::Config(e.to_string()))?;
        return Ok(Some(Box::new(model)));
    }
    if ltx_2_5::looks_like_ltx25_component(comp) {
        let model =
            ltx_2_5::Ltx25Model::from_component(comp).map_err(|e| Error::Config(e.to_string()))?;
        return Ok(Some(Box::new(model)));
    }
    if qwen_image_2::looks_like_qwen_image_2_component(comp) {
        let model = qwen_image_2::QwenImage2Model::from_component(comp)
            .map_err(|e| Error::Config(e.to_string()))?;
        return Ok(Some(Box::new(model)));
    }
    if sdxl::looks_like_sdxl_unet(comp) {
        let model =
            sdxl::SdxlModel::from_component(comp).map_err(|e| Error::Config(e.to_string()))?;
        return Ok(Some(Box::new(model)));
    }
    Ok(None)
}

/// Structural heuristic identifying a Dual Aggregation Transformer v2 (`upscale-dat2`) component.
pub fn looks_like_upscale_dat2_component(component: &Component) -> bool {
    let has = |bare: &str| {
        let prefixed = format!("{}.{bare}", upscale_dat2::COMPONENT_NAME);
        component
            .tensors
            .iter()
            .any(|t| t.key == bare || t.key == prefixed)
    };
    has("conv_first.weight")
        && has("before_RG.1.weight")
        && has("layers.0.blocks.0.norm1.weight")
}

/// Infer [`upscale_dat2::Dat2Config`] and tensor key prefix (`""` or `"model."`) from a
/// `cozytensors/1` component.
pub fn infer_dat2_config_from_component(
    component: &Component,
) -> Result<(upscale_dat2::Dat2Config, String)> {
    let mut shapes = BTreeMap::new();
    for t in &component.tensors {
        shapes.insert(
            t.key.clone(),
            t.shape.iter().map(|&d| d as usize).collect::<Vec<_>>(),
        );
    }
    let key_prefix = if shapes.contains_key("conv_first.weight") {
        String::new()
    } else if shapes.contains_key("model.conv_first.weight") {
        "model.".to_owned()
    } else {
        return Err(Error::Config(
            "upscale-dat2 component is missing conv_first.weight".into(),
        ));
    };
    let config = upscale_dat2::Dat2Config::from_shapes(&shapes)?;
    Ok((config, key_prefix))
}

/// Structural heuristic identifying a `BiRefNet` (`Swin-L + ASPPDeformable + BiRefNetDecoder`)
/// component.
pub fn looks_like_birefnet_component(component: &Component) -> bool {
    let has = |bare: &str| {
        let prefixed = format!("{}.{bare}", birefnet::COMPONENT_NAME);
        component
            .tensors
            .iter()
            .any(|t| t.key == bare || t.key == prefixed)
    };
    has("bb.patch_embed.proj.weight")
        && has("decoder.conv_out1.0.weight")
        && has("decoder.decoder_block4.conv_in.weight")
}

/// Infer [`birefnet::BiRefNetConfig`] and tensor key prefix (`""` or `"model."`) from a
/// `cozytensors/1` component, auditing checkpoint keys against the canonical eval manifest.
pub fn infer_birefnet_config_from_component(
    component: &Component,
) -> Result<(birefnet::BiRefNetConfig, String)> {
    let mut shapes = BTreeMap::new();
    for t in &component.tensors {
        shapes.insert(
            t.key.clone(),
            t.shape.iter().map(|&d| d as usize).collect::<Vec<_>>(),
        );
    }
    let key_prefix = if shapes.contains_key("bb.patch_embed.proj.weight") {
        String::new()
    } else if shapes.contains_key("model.bb.patch_embed.proj.weight") {
        "model.".to_owned()
    } else {
        return Err(Error::Config(
            "birefnet component is missing bb.patch_embed.proj.weight".into(),
        ));
    };
    let get = |bare: &str| -> Option<&[usize]> {
        if key_prefix.is_empty() {
            shapes.get(bare).map(Vec::as_slice)
        } else {
            shapes
                .get(&format!("{key_prefix}{bare}"))
                .map(Vec::as_slice)
        }
    };

    let mut cfg = birefnet::BiRefNetConfig::canonical_swin_l();
    if let Some(pe) = get("bb.patch_embed.proj.weight")
        && pe.len() == 4
    {
        cfg.embed_dim = pe[0];
        cfg.in_channels = pe[1];
        cfg.patch_size = pe[2];
    }
    if let Some(fc1) = get("bb.layers.0.blocks.0.mlp.fc1.weight")
        && fc1.len() == 2
        && cfg.embed_dim > 0
    {
        cfg.mlp_ratio = (fc1[0] as f64) / (cfg.embed_dim as f64);
    }
    for stage in 0..4 {
        let mut depth = 0usize;
        while get(&format!("bb.layers.{stage}.blocks.{depth}.norm1.weight")).is_some() {
            depth += 1;
        }
        if depth > 0 {
            cfg.depths[stage] = depth;
        }
        if let Some(rpb) =
            get(&format!("bb.layers.{stage}.blocks.0.attn.relative_position_bias_table"))
            && rpb.len() == 2
        {
            cfg.num_heads[stage] = rpb[1];
            if stage == 0 {
                let side = rpb[0].isqrt();
                if side * side == rpb[0] && side >= 1 && (side + 1).is_multiple_of(2) {
                    cfg.window_size = side.div_ceil(2);
                }
            }
        }
    }
    if let Some(dec4) = get("decoder.decoder_block4.conv_in.weight")
        && dec4.len() == 4
    {
        cfg.dec_inter_channels = dec4[0];
    }
    if let Some(aspp) =
        get("decoder.decoder_block4.dec_att.aspp1.atrous_conv.regular_conv.weight")
        && aspp.len() == 4
    {
        cfg.aspp_mid_channels = aspp[0];
    }
    if let Some(ipt) = get("decoder.ipt_blk1.conv1.weight")
        && ipt.len() == 4
    {
        cfg.ipt_inter_channels = ipt[0];
    }
    if let Some(gdt) = get("decoder.gdt_convs_4.0.weight")
        && gdt.len() == 4
    {
        cfg.gdt_channels = gdt[0];
    }
    // Scale input_size for non-canonical tiny test checkpoints when embed_dim < 64.
    if cfg.embed_dim < 64 {
        cfg.input_size = 32;
    }

    cfg.validate()?;
    let audit = cfg.audit_checkpoint_keys(component.tensors.iter().map(|t| t.key.as_str()))?;
    if !audit.missing_required.is_empty() {
        return Err(Error::Config(format!(
            "birefnet checkpoint is missing {} required eval tensors (first: {:?})",
            audit.missing_required.len(),
            audit.missing_required.first()
        )));
    }
    Ok((cfg, key_prefix))
}

fn try_resolve_non_dit_component(comp: &Component) -> Result<Option<ResolvedModel>> {
    if looks_like_upscale_dat2_component(comp) {
        let (config, key_prefix) = infer_dat2_config_from_component(comp)?;
        let variant = format!("upscale-dat2-{}x", config.scale);
        return Ok(Some(ResolvedModel::UpscaleDat2 {
            component_name: comp.name.clone(),
            config,
            variant,
            key_prefix,
        }));
    }
    if looks_like_birefnet_component(comp) {
        let (config, key_prefix) = infer_birefnet_config_from_component(comp)?;
        let variant = if config.embed_dim == 192 {
            "birefnet-swin-l".to_owned()
        } else {
            format!("birefnet-d{}", config.embed_dim)
        };
        return Ok(Some(ResolvedModel::BiRefNet {
            component_name: comp.name.clone(),
            config,
            variant,
            key_prefix,
        }));
    }
    Ok(None)
}

/// Identify the DiT/UNet architecture described by a `cozytensors/1` [`Header`].
///
/// Dispatches cleanly across all Tier-1 DiT/UNet Rust models in `crates/models/*`:
/// - `flux-2` (`Flux2Transformer2DModel`)
/// - `minimax-h3` (`MiniMaxH3Transformer3DModel`, also backing `orbit`)
/// - `minimax-h3-image` (`MiniMaxH3ImageTransformer2DModel`)
/// - `ltx-2-5` (`LTX2VideoTransformer3DModel`)
/// - `qwen-image-2` (`QwenImage21Transformer2DModel`)
/// - `sdxl` (`UNet2DConditionModel`)
pub fn resolve_architecture(header: &Header) -> Result<Box<dyn DitArchitecture>> {
    if let Some(comp) = header.component("transformer")
        && let Some(arch) = try_resolve_dit_component(comp)?
    {
        return Ok(arch);
    }

    if let Some(comp) = header.component("unet")
        && let Some(arch) = try_resolve_dit_component(comp)?
    {
        return Ok(arch);
    }

    // Fallback scan across all components in case a checkpoint uses a non-standard component key.
    for comp in header.components() {
        if let Some(arch) = try_resolve_dit_component(comp)? {
            return Ok(arch);
        }
    }

    let names: Vec<String> = header
        .components()
        .iter()
        .map(|c| format!("{}:{}", c.name, c.class.name))
        .collect();
    Err(Error::UnsupportedArchitecture(format!(
        "no supported Tier-1 DiT/UNet model component found in checkpoint (components: {})",
        names.join(", ")
    )))
}

/// Resolve any supported Tier-1 model (DiT/UNet OR standalone non-DiT vision models
/// `upscale-dat2` and `birefnet`) from a `cozytensors/1` [`Header`].
pub fn resolve_model(header: &Header) -> Result<ResolvedModel> {
    if let Some(comp) = header.component("transformer")
        && let Some(arch) = try_resolve_dit_component(comp)?
    {
        return Ok(ResolvedModel::Dit(arch));
    }

    if let Some(comp) = header.component("unet")
        && let Some(arch) = try_resolve_dit_component(comp)?
    {
        return Ok(ResolvedModel::Dit(arch));
    }

    if let Some(comp) = header.component("model")
        && let Some(model) = try_resolve_non_dit_component(comp)?
    {
        return Ok(model);
    }

    for comp in header.components() {
        if let Some(arch) = try_resolve_dit_component(comp)? {
            return Ok(ResolvedModel::Dit(arch));
        }
        if let Some(model) = try_resolve_non_dit_component(comp)? {
            return Ok(model);
        }
    }

    let names: Vec<String> = header
        .components()
        .iter()
        .map(|c| format!("{}:{}", c.name, c.class.name))
        .collect();
    Err(Error::UnsupportedArchitecture(format!(
        "no supported Tier-1 model component found in checkpoint (components: {})",
        names.join(", ")
    )))
}

/// Identify the [`ModelFamily`] described by a `cozytensors/1` [`Header`] across all Tier-1
/// models (DiT/UNet and standalone vision models).
pub fn resolve_model_family(header: &Header) -> Result<ModelFamily> {
    Ok(resolve_model(header)?.family())
}

/// All Tier-1 model families wired into `cozy-runtime` (`orbit` orchestrates over `MinimaxH3`).
pub const SUPPORTED_MODEL_FAMILIES: &[ModelFamily] = &[
    ModelFamily::Flux2,
    ModelFamily::MinimaxH3,
    ModelFamily::MinimaxH3Image,
    ModelFamily::Ltx25,
    ModelFamily::QwenImage2,
    ModelFamily::Sdxl,
    ModelFamily::UpscaleDat2,
    ModelFamily::BiRefNet,
];

/// Load a `.cozytensors` header file or folder on disk and build a verified offline VMM
/// streaming + per-block `CUgraphExec` plan across any supported DiT/UNet model family.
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

    use strassen::v1::weights::{WeightLoader, WeightManifest};
    use tensorfs::format::{
        Body, ClassRef, Component, Config, Dtype, Location, Metadata, ObjectRef, Tensor,
    };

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

    fn header_from_manifest(
        comp_name: &str,
        class_name: &str,
        manifest: &WeightManifest,
    ) -> Header {
        let mut cursor = 0u64;
        let align = tensorfs::format::layout::ALIGN;
        let mut tensors = Vec::new();
        for w in &manifest.weights {
            cursor = (cursor + align - 1) & !(align - 1);
            let shape: Vec<u64> = w.shape.as_slice().iter().map(|&d| d as u64).collect();
            let len = Dtype::F32.byte_len(&shape).unwrap();
            tensors.push(Tensor {
                key: w.key.clone(),
                dtype: Dtype::F32,
                shape,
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
            sha256: "c".repeat(64),
            length: cursor,
        };
        let comp = Component {
            name: comp_name.into(),
            class: ClassRef::new("cozy", "0.29.0", class_name),
            config: Config::new(),
            tensors,
            assets: BTreeMap::new(),
            config_file: None,
        };
        Header::new(vec![chunk], None, vec![comp], Metadata::new()).unwrap()
    }

    #[test]
    fn dispatches_all_tier1_dit_and_non_dit_model_families() {
        let cases: Vec<(ModelFamily, Box<dyn DitArchitecture>)> = vec![
            (ModelFamily::Flux2, Box::new(flux_2::Flux2Model::klein_4b())),
            (
                ModelFamily::MinimaxH3,
                Box::new(minimax_h3::MinimaxH3Model::fl2va()),
            ),
            (
                ModelFamily::MinimaxH3Image,
                Box::new(minimax_h3::MinimaxH3ImageModel::canonical()),
            ),
            (
                ModelFamily::Ltx25,
                Box::new(ltx_2_5::Ltx25Model::ltx25_22b()),
            ),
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
            assert_eq!(resolve_model_family(&header).unwrap(), expected_family);
        }

        // Non-DiT Tier-1: `upscale-dat2`
        let dat2_wl = WeightLoader::manifest();
        let dat2_cfg = upscale_dat2::Dat2Config::tiny_test();
        let _ = upscale_dat2::Dat2Model::from_loader(&dat2_wl, dat2_cfg.clone()).unwrap();
        let dat2_header = header_from_manifest("model", "DAT", &dat2_wl.finish_manifest());
        let dat2_resolved = resolve_model(&dat2_header).unwrap();
        assert_eq!(dat2_resolved.family(), ModelFamily::UpscaleDat2);
        assert!(dat2_resolved.as_dit().is_none());
        assert_eq!(
            resolve_model_family(&dat2_header).unwrap(),
            ModelFamily::UpscaleDat2
        );

        // Non-DiT Tier-1: `birefnet`
        let biref_cfg = birefnet::BiRefNetConfig::tiny_test();
        let biref_manifest = biref_cfg.canonical_manifest().unwrap();
        let biref_header = header_from_manifest("model", "BiRefNet", &biref_manifest);
        let biref_resolved = resolve_model(&biref_header).unwrap();
        assert_eq!(biref_resolved.family(), ModelFamily::BiRefNet);
        assert!(biref_resolved.as_dit().is_none());
        assert_eq!(
            resolve_model_family(&biref_header).unwrap(),
            ModelFamily::BiRefNet
        );
    }
}

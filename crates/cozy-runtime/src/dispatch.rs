//! Tier-1 & Tier-2 model family identification & dispatch across `crates/models/*`
//! (`flux-2`, `flux-3-klein`, `minimax-h3`, `minimax-h3-image`, `p-h3-image`, `orbit`,
//! `ltx-2-5`, `qwen-image-2`, `krea-2`, `moss-image`, `relayvsr`, `sdxl`,
//! `upscale-dat2`, `birefnet`).

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};
use strassen::{
    DenoiseGeometry, DitArchitecture, Error, InspectPlanReport, Result, SmArch,
    inspect_header_with_architecture,
};
use tensorfs::format::{Component, Header};

/// Flagship model families supported across `crates/models/*` and `cozy-runtime`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ModelFamily {
    Flux2,
    Flux3Klein,
    MinimaxH3,
    MinimaxH3Image,
    #[serde(rename = "p-h3-image")]
    PH3Image,
    #[serde(rename = "qwen-image-2", alias = "qwen-image2")]
    QwenImage2,
    Ltx25,
    Sdxl,
    Krea2,
    MossImage,
    #[serde(rename = "fibo-2")]
    Fibo2,
    RelayVsr,
    BiRefNet,
    UpscaleDat2,
    #[serde(rename = "anima")]
    Anima,
    #[serde(rename = "ideogram-4-6")]
    Ideogram46,
    #[serde(rename = "hidream-o1")]
    HiDreamO1,
    #[serde(rename = "kandinsky-6")]
    Kandinsky6,
    #[serde(rename = "hunyuan-image-3")]
    HunyuanImage3,
    #[serde(rename = "hy-nomas")]
    HyNomas,
    #[serde(rename = "face-identity")]
    FaceIdentity,
}

impl ModelFamily {
    /// Canonical kebab-case family slug matching `DitArchitecture::family` / `serde` wire format.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Flux2 => "flux2",
            Self::Flux3Klein => "flux3-klein",
            Self::MinimaxH3 => "minimax-h3",
            Self::MinimaxH3Image => "minimax-h3-image",
            Self::PH3Image => "p-h3-image",
            Self::QwenImage2 => "qwen-image-2",
            Self::Ltx25 => "ltx25",
            Self::Sdxl => "sdxl",
            Self::Krea2 => "krea2",
            Self::MossImage => "moss-image",
            Self::Fibo2 => "fibo-2",
            Self::RelayVsr => "relay-vsr",
            Self::BiRefNet => "bi-ref-net",
            Self::UpscaleDat2 => "upscale-dat2",
            Self::Anima => "anima",
            Self::Ideogram46 => "ideogram-4-6",
            Self::HiDreamO1 => "hidream-o1",
            Self::Kandinsky6 => "kandinsky-6",
            Self::HunyuanImage3 => "hunyuan-image-3",
            Self::HyNomas => "hy-nomas",
            Self::FaceIdentity => "face-identity",
        }
    }

    /// Parse a canonical kebab-case family slug returned by [`DitArchitecture::family`].
    pub fn from_slug(slug: &str) -> Option<Self> {
        match slug {
            "flux2" => Some(Self::Flux2),
            "flux3-klein" => Some(Self::Flux3Klein),
            "minimax-h3" => Some(Self::MinimaxH3),
            "minimax-h3-image" => Some(Self::MinimaxH3Image),
            "p-h3-image" => Some(Self::PH3Image),
            "qwen-image-2" => Some(Self::QwenImage2),
            "ltx25" => Some(Self::Ltx25),
            "sdxl" => Some(Self::Sdxl),
            "krea2" => Some(Self::Krea2),
            "moss-image" => Some(Self::MossImage),
            "fibo-2" => Some(Self::Fibo2),
            "relay-vsr" => Some(Self::RelayVsr),
            "bi-ref-net" => Some(Self::BiRefNet),
            "upscale-dat2" => Some(Self::UpscaleDat2),
            "anima" => Some(Self::Anima),
            "ideogram-4-6" => Some(Self::Ideogram46),
            "hidream-o1" => Some(Self::HiDreamO1),
            "kandinsky-6" => Some(Self::Kandinsky6),
            "hunyuan-image-3" => Some(Self::HunyuanImage3),
            "hy-nomas" => Some(Self::HyNomas),
            "face-identity" => Some(Self::FaceIdentity),
            _ => None,
        }
    }
}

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
    FaceIdentity {
        component_name: String,
        yunet: Option<(face_detailer::YuNetConfig, String)>,
        arcface: Option<(face_swap::ArcFaceConfig, String)>,
        swapper: Option<(face_swap::AdaInSwapperConfig, String)>,
        variant: String,
    },
}

impl ResolvedModel {
    pub fn family(&self) -> ModelFamily {
        match self {
            Self::Dit(arch) => ModelFamily::from_slug(arch.family()).unwrap_or_else(|| {
                panic!(
                    "unregistered DitArchitecture family slug {:?}",
                    arch.family()
                )
            }),
            Self::UpscaleDat2 { .. } => ModelFamily::UpscaleDat2,
            Self::BiRefNet { .. } => ModelFamily::BiRefNet,
            Self::FaceIdentity { .. } => ModelFamily::FaceIdentity,
        }
    }

    pub fn variant_name(&self) -> String {
        match self {
            Self::Dit(arch) => arch.variant_name(),
            Self::UpscaleDat2 { variant, .. } => variant.clone(),
            Self::BiRefNet { variant, .. } => variant.clone(),
            Self::FaceIdentity { variant, .. } => variant.clone(),
        }
    }

    pub fn component_name(&self) -> &str {
        match self {
            Self::Dit(arch) => arch.component_name(),
            Self::UpscaleDat2 { component_name, .. } => component_name.as_str(),
            Self::BiRefNet { component_name, .. } => component_name.as_str(),
            Self::FaceIdentity { component_name, .. } => component_name.as_str(),
        }
    }

    pub fn as_dit(&self) -> Option<&dyn DitArchitecture> {
        match self {
            Self::Dit(arch) => Some(arch.as_ref()),
            Self::UpscaleDat2 { .. } | Self::BiRefNet { .. } | Self::FaceIdentity { .. } => None,
        }
    }
}

fn try_resolve_dit_component(
    comp: &Component,
    header: &Header,
) -> Result<Option<Box<dyn DitArchitecture>>> {
    if flux_2::looks_like_flux2_component(comp) {
        let model =
            flux_2::Flux2Model::from_component(comp).map_err(|e| Error::Config(e.to_string()))?;
        return Ok(Some(Box::new(model)));
    }
    if flux_3_klein::looks_like_flux3_klein_component(comp) {
        let model = flux_3_klein::Flux3KleinModel::from_component(comp)
            .map_err(|e| Error::Config(e.to_string()))?;
        return Ok(Some(Box::new(model)));
    }
    if hunyuan_image_3::looks_like_hunyuan_image_3_component(comp) {
        let model = hunyuan_image_3::HunyuanImage3Model::from_component(comp)
            .map_err(|e| Error::Config(e.to_string()))?;
        return Ok(Some(Box::new(model)));
    }
    if krea_2::looks_like_krea2_component(comp) {
        let model =
            krea_2::Krea2Model::from_component(comp).map_err(|e| Error::Config(e.to_string()))?;
        return Ok(Some(Box::new(model)));
    }
    if anima::looks_like_anima_component(comp) {
        let model =
            anima::AnimaModel::from_component(comp).map_err(|e| Error::Config(e.to_string()))?;
        return Ok(Some(Box::new(model)));
    }
    if moss_image::looks_like_moss_image_component(comp) {
        let model = moss_image::MossImageModel::from_component(comp)
            .map_err(|e| Error::Config(e.to_string()))?;
        return Ok(Some(Box::new(model)));
    }
    if fibo_2::looks_like_fibo2_component(comp) {
        let model =
            fibo_2::Fibo2Model::from_component(comp).map_err(|e| Error::Config(e.to_string()))?;
        return Ok(Some(Box::new(model)));
    }
    if ideogram_4_6::looks_like_ideogram46_component(comp) {
        let model = ideogram_4_6::Ideogram46Model::from_component(comp)
            .map_err(|e| Error::Config(e.to_string()))?;
        return Ok(Some(Box::new(model)));
    }
    if hidream_o1::looks_like_hidream_o1_component(comp) {
        let model = hidream_o1::HiDreamO1Model::from_component(comp)
            .map_err(|e| Error::Config(e.to_string()))?;
        return Ok(Some(Box::new(model)));
    }
    if hy_nomas::looks_like_hy_nomas_component(comp) {
        let model = hy_nomas::HyNomasModel::from_component(comp)
            .map_err(|e| Error::Config(e.to_string()))?;
        return Ok(Some(Box::new(model)));
    }
    if minimax_h3::looks_like_minimax_h3_component(comp) {
        // `p-h3-image` shares the 638-tensor `MiniMaxH3Transformer3DModel` (including
        // `audio_proj_in.weight` for 4 dummy audio rows). Disambiguate when the checkpoint carries
        // a `p-h3-image` FP32 `text_connector` component and no `audio_vae`.
        let has_ph3_connector = header
            .components()
            .iter()
            .any(minimax_h3::looks_like_ph3_text_connector_component);
        let has_audio_vae = header.component("audio_vae").is_some();
        if has_ph3_connector && !has_audio_vae {
            let model = minimax_h3::PH3ImageModel::from_component(comp)
                .map_err(|e| Error::Config(e.to_string()))?;
            return Ok(Some(Box::new(model)));
        }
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
    if kandinsky_6::looks_like_kandinsky6_sr_component(comp) {
        let model = kandinsky_6::Kandinsky6SRModel::from_component(comp)
            .map_err(|e| Error::Config(e.to_string()))?;
        return Ok(Some(Box::new(model)));
    }
    if kandinsky_6::looks_like_kandinsky6_component(comp) {
        let model = kandinsky_6::Kandinsky6Model::from_component(comp)
            .map_err(|e| Error::Config(e.to_string()))?;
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
    if relayvsr::looks_like_wan_vsr_component(comp) {
        let wan = relayvsr::WanVsrConfig::from_component(comp)
            .map_err(|e| Error::Config(e.to_string()))?;
        let flash_comp = header
            .component(relayvsr::FLASH_COMPONENT_NAME)
            .filter(|c| relayvsr::looks_like_flash_vsr_component(c))
            .or_else(|| {
                header
                    .components()
                    .iter()
                    .find(|c| relayvsr::looks_like_flash_vsr_component(c))
            });
        let flash = match flash_comp {
            Some(fc) => relayvsr::FlashVsrConfig::from_component(fc)
                .map_err(|e| Error::Config(e.to_string()))?,
            None => relayvsr::FlashVsrConfig::canonical(),
        };
        let model = relayvsr::RelayVsrModel::new(relayvsr::RelayVsrConfig { wan, flash })
            .map_err(|e| Error::Config(e.to_string()))?;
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

/// Structural heuristic identifying a native Strassen **YuNet** (`face-detailer`) component.
pub fn looks_like_yunet_component(component: &Component) -> bool {
    let has = |bare: &str| {
        let det_prefixed = format!("{}.{bare}", face_detailer::YUNET_COMPONENT_NAME);
        let model_prefixed = format!("model.{bare}");
        component
            .tensors
            .iter()
            .any(|t| t.key == bare || t.key == det_prefixed || t.key == model_prefixed)
    };
    has("backbone.model0.conv1.weight")
        && has("neck.lateral_convs.0.conv1.weight")
        && has("bbox_head.multi_level_kps.0.conv1.weight")
}

/// Infer [`face_detailer::YuNetConfig`] and tensor key prefix (`""`, `"face_detector."`, or
/// `"model."`) from a `cozytensors/1` component.
pub fn infer_yunet_config_from_component(
    component: &Component,
) -> Result<(face_detailer::YuNetConfig, String)> {
    let mut shapes = BTreeMap::new();
    for t in &component.tensors {
        shapes.insert(
            t.key.clone(),
            t.shape.iter().map(|&d| d as usize).collect::<Vec<_>>(),
        );
    }
    let det_key = format!(
        "{}.backbone.model0.conv1.weight",
        face_detailer::YUNET_COMPONENT_NAME
    );
    let key_prefix = if shapes.contains_key("backbone.model0.conv1.weight") {
        String::new()
    } else if shapes.contains_key(&det_key) {
        format!("{}.", face_detailer::YUNET_COMPONENT_NAME)
    } else if shapes.contains_key("model.backbone.model0.conv1.weight") {
        "model.".to_owned()
    } else {
        return Err(Error::Config(
            "face_detector component is missing backbone.model0.conv1.weight".into(),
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

    let mut cfg = if get("backbone.model1.conv2.conv1.weight")
        .and_then(|s| s.first().copied())
        == Some(32)
    {
        face_detailer::YuNetConfig::yunet_s()
    } else {
        face_detailer::YuNetConfig::yunet_n()
    };
    let mut shared = 0usize;
    while get(&format!(
        "bbox_head.multi_level_share_convs.0.{shared}.conv1.weight"
    ))
    .is_some()
    {
        shared += 1;
    }
    cfg.shared_stacked_convs = shared;
    cfg.validate().map_err(|e| Error::Config(e.to_string()))?;
    Ok((cfg, key_prefix))
}

/// Structural heuristic identifying a native Strassen **ArcFace** (`face-swap`) component.
pub fn looks_like_arcface_component(component: &Component) -> bool {
    let has = |bare: &str| {
        let emb_prefixed = format!("{}.{bare}", face_swap::ARCFACE_COMPONENT_NAME);
        let model_prefixed = format!("model.{bare}");
        component
            .tensors
            .iter()
            .any(|t| t.key == bare || t.key == emb_prefixed || t.key == model_prefixed)
    };
    has("conv1.weight")
        && has("layer1.0.conv1.weight")
        && has("fc.weight")
        && has("features.running_mean")
}

/// Infer [`face_swap::ArcFaceConfig`] and tensor key prefix (`""`, `"face_embedder."`, or
/// `"model."`) from a `cozytensors/1` component.
pub fn infer_arcface_config_from_component(
    component: &Component,
) -> Result<(face_swap::ArcFaceConfig, String)> {
    let mut shapes = BTreeMap::new();
    for t in &component.tensors {
        shapes.insert(
            t.key.clone(),
            t.shape.iter().map(|&d| d as usize).collect::<Vec<_>>(),
        );
    }
    let emb_key = format!("{}.conv1.weight", face_swap::ARCFACE_COMPONENT_NAME);
    let key_prefix = if shapes.contains_key("conv1.weight") {
        String::new()
    } else if shapes.contains_key(&emb_key) {
        format!("{}.", face_swap::ARCFACE_COMPONENT_NAME)
    } else if shapes.contains_key("model.conv1.weight") {
        "model.".to_owned()
    } else {
        return Err(Error::Config(
            "face_embedder component is missing conv1.weight".into(),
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

    let mut cfg = face_swap::ArcFaceConfig::ir_se50();
    if let Some(stem) = get("conv1.weight")
        && stem.len() == 4
    {
        cfg.stem_channels = stem[0];
    }
    for stage in 0..4 {
        let mut blocks = 0usize;
        while get(&format!("layer{}.{blocks}.conv1.weight", stage + 1)).is_some() {
            blocks += 1;
        }
        if blocks > 0 {
            cfg.stage_blocks[stage] = blocks;
        }
        if let Some(s0) = get(&format!("layer{}.0.conv1.weight", stage + 1))
            && s0.len() == 4
        {
            cfg.stage_channels[stage] = s0[0];
        }
    }
    if let Some(se1) = get("layer1.0.se.fc1.weight")
        && se1.len() == 4
        && se1[0] > 0
    {
        cfg.use_se = true;
        cfg.se_reduction = (cfg.stage_channels[0] / se1[0]).max(1);
    } else {
        cfg.use_se = false;
    }
    if let Some(fc) = get("fc.weight")
        && fc.len() == 2
        && cfg.stage_channels[3] > 0
    {
        cfg.embedding_dim = fc[0];
        let area = fc[1] / cfg.stage_channels[3];
        let side = area.isqrt();
        if side > 0 && side * side == area {
            cfg.input_size = side * 16;
        }
    }
    cfg.model_name = match (cfg.stage_blocks, cfg.use_se) {
        ([3, 13, 30, 3], false) => "arcface-ir100".to_owned(),
        ([3, 13, 30, 3], true) => "arcface-ir-se100".to_owned(),
        ([3, 4, 14, 3], false) => "arcface-ir50".to_owned(),
        ([3, 4, 14, 3], true) => "arcface-ir-se50".to_owned(),
        ([2, 2, 2, 2], false) => "arcface-r18".to_owned(),
        ([1, 1, 1, 1], true) if cfg.stem_channels == 8 => "arcface-ir-se-tiny".to_owned(),
        _ => cfg.model_name,
    };
    if let Some(name) = component
        .config
        .get("model_name")
        .and_then(serde_json::Value::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        cfg.model_name = name.to_owned();
    }
    cfg.validate().map_err(|e| Error::Config(e.to_string()))?;
    Ok((cfg, key_prefix))
}

/// Structural heuristic identifying a native Strassen **AdaIN Latent Swapper** (`face-swap`)
/// component.
pub fn looks_like_adain_swapper_component(component: &Component) -> bool {
    let has = |bare: &str| {
        let swp_prefixed = format!("face_swapper.{bare}");
        let model_prefixed = format!("model.{bare}");
        component
            .tensors
            .iter()
            .any(|t| t.key == bare || t.key == swp_prefixed || t.key == model_prefixed)
    };
    has("encoder.stem.weight")
        && has("bottleneck.0.style1.weight")
        && has("decoder.out_conv.weight")
}

/// Infer [`face_swap::AdaInSwapperConfig`] and tensor key prefix (`""`, `"face_swapper."`, or
/// `"model."`) from a `cozytensors/1` component.
pub fn infer_adain_swapper_config_from_component(
    component: &Component,
) -> Result<(face_swap::AdaInSwapperConfig, String)> {
    let mut shapes = BTreeMap::new();
    for t in &component.tensors {
        shapes.insert(
            t.key.clone(),
            t.shape.iter().map(|&d| d as usize).collect::<Vec<_>>(),
        );
    }
    let key_prefix = if shapes.contains_key("encoder.stem.weight") {
        String::new()
    } else if shapes.contains_key("face_swapper.encoder.stem.weight") {
        "face_swapper.".to_owned()
    } else if shapes.contains_key("model.encoder.stem.weight") {
        "model.".to_owned()
    } else {
        return Err(Error::Config(
            "face_swapper component is missing encoder.stem.weight".into(),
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

    let base_channels = get("encoder.stem.weight")
        .filter(|s| s.len() == 4)
        .map_or(64, |s| s[0]);
    let mut num_downsamples = 0usize;
    let mut max_channels = base_channels;
    while let Some(d) = get(&format!("encoder.down.{num_downsamples}.weight")) {
        if d.len() == 4 {
            max_channels = max_channels.max(d[0]);
        }
        num_downsamples += 1;
    }
    let mut num_adain_blocks = 0usize;
    while get(&format!("bottleneck.{num_adain_blocks}.style1.weight")).is_some() {
        num_adain_blocks += 1;
    }
    let embedding_dim = get("bottleneck.0.style1.weight")
        .filter(|s| s.len() == 2)
        .map_or(512, |s| s[1]);

    let model_name = component
        .config
        .get("model_name")
        .and_then(serde_json::Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| {
            if !component.class.name.trim().is_empty() {
                component.class.name.clone()
            } else {
                "adain-swapper".to_owned()
            }
        });
    let input_size = component
        .config
        .get("input_size")
        .and_then(serde_json::Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .unwrap_or_else(|| {
            if base_channels < 32 {
                64
            } else if model_name.to_ascii_lowercase().contains("128") {
                128
            } else {
                256
            }
        });
    let align_template = if input_size == 128 {
        face_swap::AlignTemplate::InSwapper128
    } else {
        face_swap::AlignTemplate::HyperSwap256
    };

    let cfg = face_swap::AdaInSwapperConfig {
        model_name,
        input_size,
        align_template,
        embedding_dim,
        base_channels,
        max_channels,
        num_downsamples: num_downsamples.max(1),
        num_adain_blocks: num_adain_blocks.max(1),
        adain_eps: 1e-5,
    };
    cfg.validate().map_err(|e| Error::Config(e.to_string()))?;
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
    if looks_like_yunet_component(comp) {
        let (config, key_prefix) = infer_yunet_config_from_component(comp)?;
        let variant = match config.variant {
            face_detailer::YuNetVariant::Nano => "face-identity-yunet-n".to_owned(),
            face_detailer::YuNetVariant::Small => "face-identity-yunet-s".to_owned(),
        };
        return Ok(Some(ResolvedModel::FaceIdentity {
            component_name: comp.name.clone(),
            yunet: Some((config, key_prefix)),
            arcface: None,
            swapper: None,
            variant,
        }));
    }
    if looks_like_arcface_component(comp) {
        let (config, key_prefix) = infer_arcface_config_from_component(comp)?;
        let variant = format!("face-identity-{}", config.model_name);
        return Ok(Some(ResolvedModel::FaceIdentity {
            component_name: comp.name.clone(),
            yunet: None,
            arcface: Some((config, key_prefix)),
            swapper: None,
            variant,
        }));
    }
    if looks_like_adain_swapper_component(comp) {
        let (config, key_prefix) = infer_adain_swapper_config_from_component(comp)?;
        let variant = format!("face-identity-{}", config.model_name);
        return Ok(Some(ResolvedModel::FaceIdentity {
            component_name: comp.name.clone(),
            yunet: None,
            arcface: None,
            swapper: Some((config, key_prefix)),
            variant,
        }));
    }
    Ok(None)
}

/// Identify the DiT/UNet architecture described by a `cozytensors/1` [`Header`].
///
/// Dispatches cleanly across all Tier-1 + Tier-2 DiT/UNet Rust models in `crates/models/*`:
/// - `flux-2` (`Flux2Transformer2DModel`)
/// - `flux-3-klein` (`Flux3Transformer2DModel`)
/// - `minimax-h3` (`MiniMaxH3Transformer3DModel`, also backing `orbit`)
/// - `minimax-h3-image` (`MiniMaxH3ImageTransformer2DModel`)
/// - `p-h3-image` (`PH3ImageTransformer2DModel` + FP32 `text_connector`)
/// - `ltx-2-5` (`LTX2VideoTransformer3DModel`)
/// - `qwen-image-2` (`QwenImage21Transformer2DModel`)
/// - `krea-2` (`Krea2Transformer2DModel`)
/// - `moss-image` (`MOSSImageTransformer`)
/// - `relayvsr` (`WanVSR` component `"wan"` + companion `FlashVSR` `"flash"`)
/// - `sdxl` (`UNet2DConditionModel`)
pub fn resolve_architecture(header: &Header) -> Result<Box<dyn DitArchitecture>> {
    if let Some(comp) = header.component("transformer")
        && let Some(arch) = try_resolve_dit_component(comp, header)?
    {
        return Ok(arch);
    }

    if let Some(comp) = header.component("unet")
        && let Some(arch) = try_resolve_dit_component(comp, header)?
    {
        return Ok(arch);
    }

    if let Some(comp) = header.component(relayvsr::WAN_COMPONENT_NAME)
        && let Some(arch) = try_resolve_dit_component(comp, header)?
    {
        return Ok(arch);
    }

    // Fallback scan across all components in case a checkpoint uses a non-standard component key.
    for comp in header.components() {
        if let Some(arch) = try_resolve_dit_component(comp, header)? {
            return Ok(arch);
        }
    }

    let names: Vec<String> = header
        .components()
        .iter()
        .map(|c| format!("{}:{}", c.name, c.class.name))
        .collect();
    Err(Error::UnsupportedArchitecture(format!(
        "No supported diffusion model architecture found in this checkpoint (components: {})",
        names.join(", ")
    )))
}

/// Resolve any supported Tier-1/Tier-2 model (DiT/UNet OR standalone non-DiT vision models
/// `upscale-dat2` and `birefnet`) from a `cozytensors/1` [`Header`].
pub fn resolve_model(header: &Header) -> Result<ResolvedModel> {
    if let Some(comp) = header.component("transformer")
        && let Some(arch) = try_resolve_dit_component(comp, header)?
    {
        return Ok(ResolvedModel::Dit(arch));
    }

    if let Some(comp) = header.component("unet")
        && let Some(arch) = try_resolve_dit_component(comp, header)?
    {
        return Ok(ResolvedModel::Dit(arch));
    }

    if let Some(comp) = header.component(relayvsr::WAN_COMPONENT_NAME)
        && let Some(arch) = try_resolve_dit_component(comp, header)?
    {
        return Ok(ResolvedModel::Dit(arch));
    }

    if let Some(comp) = header.component("model") {
        if let Some(arch) = try_resolve_dit_component(comp, header)? {
            return Ok(ResolvedModel::Dit(arch));
        }
        if let Some(model) = try_resolve_non_dit_component(comp)? {
            return Ok(model);
        }
    }

    for comp in header.components() {
        if let Some(arch) = try_resolve_dit_component(comp, header)? {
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
        "No supported model architecture found in this checkpoint (components: {})",
        names.join(", ")
    )))
}

/// Identify the [`ModelFamily`] described by a `cozytensors/1` [`Header`] across all Tier-1
/// and Tier-2 models (DiT/UNet and standalone vision models).
pub fn resolve_model_family(header: &Header) -> Result<ModelFamily> {
    Ok(resolve_model(header)?.family())
}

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

    use strassen::weights::{WeightLoader, WeightManifest};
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
    fn dispatches_all_tier1_and_tier2_dit_and_non_dit_model_families() {
        let cases: Vec<(ModelFamily, Box<dyn DitArchitecture>)> = vec![
            (ModelFamily::Flux2, Box::new(flux_2::Flux2Model::klein_4b())),
            (
                ModelFamily::Flux3Klein,
                Box::new(flux_3_klein::Flux3KleinModel::distilled()),
            ),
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
            (
                ModelFamily::Krea2,
                Box::new(krea_2::Krea2Model::turbo()),
            ),
            (
                ModelFamily::MossImage,
                Box::new(moss_image::MossImageModel::production()),
            ),
            (ModelFamily::Fibo2, Box::new(fibo_2::Fibo2Model::dev())),
            (
                ModelFamily::Ideogram46,
                Box::new(ideogram_4_6::Ideogram46Model::dev()),
            ),
            (
                ModelFamily::Ideogram46,
                Box::new(ideogram_4_6::Ideogram46Model::dev_fused()),
            ),
            (
                ModelFamily::RelayVsr,
                Box::new(relayvsr::RelayVsrModel::canonical()),
            ),
            (ModelFamily::Sdxl, Box::new(sdxl::SdxlModel::base_1_0())),
            (ModelFamily::Anima, Box::new(anima::AnimaModel::canonical())),
            (
                ModelFamily::HunyuanImage3,
                Box::new(hunyuan_image_3::HunyuanImage3Model::distil()),
            ),
        ];

        for (expected_family, model) in cases {
            let header = header_for_arch(model.as_ref());
            let resolved = resolve_architecture(&header).unwrap();
            assert_eq!(resolved.family(), expected_family.as_str());
            assert_eq!(resolved.component_name(), model.component_name());
            assert_eq!(resolve_model_family(&header).unwrap(), expected_family);
        }

        // `p-h3-image` vs `minimax-h3` disambiguation:
        // Shared 638-tensor H3 DiT + FP32 `text_connector` (without `audio_vae`) -> `PH3Image`.
        let ph3_arch = minimax_h3::PH3ImageModel::canonical();
        let ph3_base = header_for_arch(&ph3_arch);
        let conn_manifest =
            minimax_h3::TextConnector::manifest(&minimax_h3::TextConnectorConfig::canonical())
                .unwrap();
        let conn_hdr = header_from_manifest(
            "text_connector",
            "PH3ImageTextConnector",
            &conn_manifest,
        );
        let ph3_comps = vec![
            ph3_base.components()[0].clone(),
            conn_hdr.components()[0].clone(),
        ];
        let ph3_chunks = vec![
            ph3_base.chunks[0].clone(),
            conn_hdr.chunks[0].clone(),
        ];
        let mut ph3_comps_reindexed = ph3_comps;
        for t in &mut ph3_comps_reindexed[1].tensors {
            if let Body::Data(ref mut loc) = t.body {
                loc.chunk = 1;
            }
        }
        let ph3_header =
            Header::new(ph3_chunks, None, ph3_comps_reindexed, Metadata::new()).unwrap();
        assert_eq!(resolve_model_family(&ph3_header).unwrap(), ModelFamily::PH3Image);
        assert_eq!(
            resolve_architecture(&ph3_header).unwrap().family(),
            ModelFamily::PH3Image.as_str()
        );

        // Same transformer WITHOUT `text_connector` stays `ModelFamily::MinimaxH3`.
        assert_eq!(resolve_model_family(&ph3_base).unwrap(), ModelFamily::MinimaxH3);

        // RelayVSR paired with companion `flash` component in same Header.
        let rvsr_canon = relayvsr::RelayVsrModel::canonical();
        let wan_hdr = header_for_arch(&rvsr_canon);
        let flash_hdr = header_from_manifest(
            relayvsr::FLASH_COMPONENT_NAME,
            "FlashVSR",
            &rvsr_canon.flash_manifest().unwrap(),
        );
        let mut rvsr_comps = vec![
            wan_hdr.components()[0].clone(),
            flash_hdr.components()[0].clone(),
        ];
        for t in &mut rvsr_comps[1].tensors {
            if let Body::Data(ref mut loc) = t.body {
                loc.chunk = 1;
            }
        }
        let rvsr_paired = Header::new(
            vec![wan_hdr.chunks[0].clone(), flash_hdr.chunks[0].clone()],
            None,
            rvsr_comps,
            Metadata::new(),
        )
        .unwrap();
        let rvsr_resolved = resolve_architecture(&rvsr_paired).unwrap();
        assert_eq!(rvsr_resolved.family(), ModelFamily::RelayVsr.as_str());
        assert_eq!(rvsr_resolved.component_name(), relayvsr::WAN_COMPONENT_NAME);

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
        // HiDream-O1 pixel-space UiT (`component = "model"`, 758 loaded keys)
        let hidream = hidream_o1::HiDreamO1Model::full();
        let hidream_header = header_for_arch(&hidream);
        let hidream_resolved = resolve_model(&hidream_header).unwrap();
        assert_eq!(hidream_resolved.family(), ModelFamily::HiDreamO1);
        assert!(hidream_resolved.as_dit().is_some());
        assert_eq!(
            resolve_architecture(&hidream_header).unwrap().family(),
            ModelFamily::HiDreamO1.as_str()
        );

        // Hunyuan-Image-3 (Distil & Instruct)
        let hy3_distil = hunyuan_image_3::HunyuanImage3Model::distil();
        let hy3_header = header_from_manifest(
            hunyuan_image_3::COMPONENT_NAME,
            "HunyuanImage3ForCausalMM",
            &hy3_distil.full_manifest(),
        );
        let hy3_resolved = resolve_architecture(&hy3_header).unwrap();
        assert_eq!(hy3_resolved.family(), ModelFamily::HunyuanImage3.as_str());
        assert_eq!(hy3_resolved.component_name(), hunyuan_image_3::COMPONENT_NAME);
        assert_eq!(
            resolve_model_family(&hy3_header).unwrap(),
            ModelFamily::HunyuanImage3
        );

        // Non-DiT Tier-1: `face-identity` (YuNet detector, ArcFace embedder, AdaIN swapper)
        let yunet_manifest = face_detailer::YuNetConfig::yunet_n()
            .canonical_manifest()
            .unwrap();
        let yunet_header = header_from_manifest(
            face_detailer::YUNET_COMPONENT_NAME,
            "YuNet",
            &yunet_manifest,
        );
        let yunet_resolved = resolve_model(&yunet_header).unwrap();
        assert_eq!(yunet_resolved.family(), ModelFamily::FaceIdentity);
        assert!(yunet_resolved.as_dit().is_none());

        let arc_manifest = face_swap::ArcFaceConfig::tiny()
            .canonical_manifest()
            .unwrap();
        let arc_header = header_from_manifest(
            face_swap::ARCFACE_COMPONENT_NAME,
            "ArcFaceResNet",
            &arc_manifest,
        );
        let arc_resolved = resolve_model(&arc_header).unwrap();
        assert_eq!(arc_resolved.family(), ModelFamily::FaceIdentity);

        let swap_manifest = face_swap::AdaInSwapperConfig::tiny("cozy-adain-tiny")
            .canonical_manifest()
            .unwrap();
        let swap_header = header_from_manifest("face_swapper", "AdaInSwapperNet", &swap_manifest);
        let swap_resolved = resolve_model(&swap_header).unwrap();
        assert_eq!(swap_resolved.family(), ModelFamily::FaceIdentity);
    }

    #[test]
    fn infers_yunet_s_and_arcface_iresnet100_cleanly() {
        for expected_yunet in [
            face_detailer::YuNetConfig::yunet_s(),
            face_detailer::YuNetConfig::yunet_n(),
        ] {
            let manifest = expected_yunet.canonical_manifest().unwrap();
            let header = header_from_manifest(
                face_detailer::YUNET_COMPONENT_NAME,
                "YuNet",
                &manifest,
            );
            let (inferred, prefix) =
                infer_yunet_config_from_component(&header.components()[0]).unwrap();
            assert_eq!(inferred, expected_yunet);
            assert!(prefix.is_empty());
        }

        for (expected_arc, expected_variant) in [
            (
                face_swap::ArcFaceConfig::iresnet100(),
                "face-identity-arcface-ir100",
            ),
            (
                face_swap::ArcFaceConfig::ir_se100(),
                "face-identity-arcface-ir-se100",
            ),
            (
                face_swap::ArcFaceConfig::ir_50(),
                "face-identity-arcface-ir50",
            ),
            (
                face_swap::ArcFaceConfig::ir_se50(),
                "face-identity-arcface-ir-se50",
            ),
        ] {
            let manifest = expected_arc.canonical_manifest().unwrap();
            let header = header_from_manifest(
                face_swap::ARCFACE_COMPONENT_NAME,
                "ArcFaceResNet",
                &manifest,
            );
            let resolved = resolve_model(&header).unwrap();
            match resolved {
                ResolvedModel::FaceIdentity {
                    arcface: Some((inferred, prefix)),
                    variant,
                    ..
                } => {
                    assert_eq!(inferred, expected_arc);
                    assert!(prefix.is_empty());
                    assert_eq!(variant, expected_variant);
                }
                other => panic!(
                    "expected FaceIdentity arcface resolution, got family={:?} variant={}",
                    other.family(),
                    other.variant_name()
                ),
            }
        }
    }

    #[test]
    fn model_family_serde_and_slug_roundtrip() {
        for (variant, expected_slug) in [
            (ModelFamily::Flux2, "flux2"),
            (ModelFamily::Flux3Klein, "flux3-klein"),
            (ModelFamily::MinimaxH3, "minimax-h3"),
            (ModelFamily::MinimaxH3Image, "minimax-h3-image"),
            (ModelFamily::PH3Image, "p-h3-image"),
            (ModelFamily::QwenImage2, "qwen-image-2"),
            (ModelFamily::Ltx25, "ltx25"),
            (ModelFamily::Sdxl, "sdxl"),
            (ModelFamily::Krea2, "krea2"),
            (ModelFamily::MossImage, "moss-image"),
            (ModelFamily::Fibo2, "fibo-2"),
            (ModelFamily::RelayVsr, "relay-vsr"),
            (ModelFamily::BiRefNet, "bi-ref-net"),
            (ModelFamily::UpscaleDat2, "upscale-dat2"),
            (ModelFamily::Anima, "anima"),
            (ModelFamily::Ideogram46, "ideogram-4-6"),
            (ModelFamily::HiDreamO1, "hidream-o1"),
            (ModelFamily::Kandinsky6, "kandinsky-6"),
            (ModelFamily::HunyuanImage3, "hunyuan-image-3"),
            (ModelFamily::HyNomas, "hy-nomas"),
            (ModelFamily::FaceIdentity, "face-identity"),
        ] {
            assert_eq!(variant.as_str(), expected_slug);
            assert_eq!(ModelFamily::from_slug(expected_slug), Some(variant));
            let encoded = serde_json::to_string(&variant).unwrap();
            assert_eq!(encoded, format!("\"{expected_slug}\""));
            let decoded: ModelFamily = serde_json::from_str(&encoded).unwrap();
            assert_eq!(decoded, variant);
        }
        assert_eq!(ModelFamily::from_slug("unknown-model"), None);
    }

    #[test]
    fn dispatches_and_resolves_weights_for_composed_lora_views() {
        use strassen::internal::weights::{
            COMPOSED_ADAPTER_GRAPH_ASSET, CheckpointResolver, base_layer_alias_key,
        };

        let cases: Vec<(ModelFamily, Box<dyn DitArchitecture>)> = vec![
            (
                ModelFamily::QwenImage2,
                Box::new(qwen_image_2::QwenImage2Model::base_21()),
            ),
            (ModelFamily::Flux2, Box::new(flux_2::Flux2Model::klein_4b())),
            (
                ModelFamily::Flux3Klein,
                Box::new(flux_3_klein::Flux3KleinModel::distilled()),
            ),
        ];

        for (expected_family, arch) in cases {
            let mut cursor = 0u64;
            let align = tensorfs::format::layout::ALIGN;
            let mut tensors = Vec::new();
            for exp in arch.expected_tensors() {
                cursor = (cursor + align - 1) & !(align - 1);
                let len = Dtype::BF16.byte_len(&exp.shape).unwrap();
                // Simulate `engine::adapter::compose` renaming every adapted 2D linear weight
                // `<path>.weight` -> `<path>.base_layer.weight` (e.g. `cr-398`).
                let key = if exp.shape.len() == 2 {
                    base_layer_alias_key(&exp.key).unwrap_or(exp.key)
                } else {
                    exp.key
                };
                tensors.push(Tensor {
                    key,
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
                sha256: "d".repeat(64),
                length: cursor,
            };
            let mut assets = BTreeMap::new();
            assets.insert(
                COMPOSED_ADAPTER_GRAPH_ASSET.to_owned(),
                ObjectRef {
                    sha256: "e".repeat(64),
                    length: 2,
                },
            );
            let comp = Component {
                name: arch.component_name().into(),
                class: ClassRef::new("diffusers", "0.41.0", arch.class_names()[0]),
                config: Config::new(),
                tensors,
                assets,
                config_file: None,
            };
            let header = Header::new(vec![chunk], None, vec![comp], Metadata::new()).unwrap();

            let resolved = resolve_model(&header).unwrap_or_else(|e| {
                panic!(
                    "composed LoRA view dispatch failed for {expected_family:?}: {e}"
                )
            });
            assert_eq!(resolved.family(), expected_family);

            let dit = resolved.as_dit().expect("resolved model must be DiT");
            let weights = CheckpointResolver::resolve(&header, dit).unwrap_or_else(|e| {
                panic!(
                    "CheckpointResolver::resolve failed on composed LoRA view for {expected_family:?}: {e}"
                )
            });
            assert_eq!(weights.total_tensors, arch.expected_tensors().len());
            assert!(
                weights
                    .pinned
                    .tensors
                    .iter()
                    .chain(weights.blocks.iter().flat_map(|b| b.tensors.iter()))
                    .all(|t| !t.key.contains(".base_layer.")),
                "BoundTensor keys must remain canonical for region lookups"
            );
        }
    }
}

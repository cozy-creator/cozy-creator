//! Built-in model specification for `_/face-identity`.

use cozy_plugin_spec::{EntrypointSpec, ModelInputs, ModelSpec, OutputKind, PromptingSpec, RuntimeKind, SlotKind, SlotSpec, StagedMedia, entrypoint_spec};

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "extract_faces", summary = "Detect faces in reference images and return cropped, upscaled face portraits (or an empty list if no small faces are detected).")]
pub struct ExtractFacesInput {
    #[cozy(staged_media(image), default, alias = "reference_images", alias = "sources", alias = "images")]
    pub references: Vec<StagedMedia>,
    #[cozy(default = 2, range(1..=8), advanced)]
    pub max_crops_per_reference: i64,
    #[cozy(default = 4, range(1..=16), advanced)]
    pub max_total_crops: i64,
    #[cozy(default = 512, range(128..=2048), advanced)]
    pub target_size: i64,
    #[cozy(default = 0.2, gt = 0.0, le = 1.0, advanced)]
    pub max_face_area_fraction: f64,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "refine_faces", summary = "Detect, match, and refine faces in an image against supplied reference portraits.")]
pub struct RefineFacesInput {
    #[cozy(staged_media(image), alias = "target", alias = "picture", alias = "input")]
    pub image: StagedMedia,
    #[cozy(staged_media(image), default, alias = "reference_images", alias = "sources", alias = "images")]
    pub references: Vec<StagedMedia>,
    #[cozy(default = 0.45, gt = 0.0, le = 1.0)]
    pub strength: f64,
    #[cozy(default = 8, range(1..=16), advanced)]
    pub max_faces: i64,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "swap_face", summary = "Swap and lock matched reference identities onto detected faces with occlusion-aware blending.")]
pub struct SwapFaceInput {
    #[cozy(staged_media(image), alias = "target", alias = "picture", alias = "input")]
    pub image: StagedMedia,
    #[cozy(staged_media(image), alias = "reference_images", alias = "sources", alias = "images")]
    pub references: Vec<StagedMedia>,
    #[cozy(default = 1.0, gt = 0.0, le = 1.0)]
    pub strength: f64,
    #[cozy(default = 8, range(1..=16), advanced)]
    pub max_faces: i64,
}

const EXTRACT_FACES_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "face_detector",
        kind: SlotKind::VisionEncoder,
        required: true,
        default_ref: Some("opencv/yunet-2023mar@0.1.0"),
        class: Some("FaceDetector"),
        components: &["face_detector"],
        component_use: &[
            ("detect", &["face_detector"]),
        ],
        loras: Some(&[]),
        min_bits: Some(16),
        encoded_leaves: Some("refuse"),
        ..SlotSpec::EMPTY
    },
];

const REFINE_FACES_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "face_detector",
        kind: SlotKind::VisionEncoder,
        required: true,
        default_ref: Some("opencv/yunet-2023mar@0.1.0"),
        class: Some("FaceDetector"),
        components: &["face_detector"],
        component_use: &[
            ("detect", &["face_detector"]),
        ],
        loras: Some(&[]),
        min_bits: Some(16),
        encoded_leaves: Some("refuse"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "face_embedder",
        kind: SlotKind::VisionEncoder,
        required: false,
        default_ref: Some("fal/auraface@0.1.0"),
        class: Some("FaceEmbedder"),
        components: &["face_embedder"],
        component_use: &[
            ("embed", &["face_embedder"]),
        ],
        loras: Some(&[]),
        needs: Some("size(request.references) > 0"),
        min_bits: Some(16),
        encoded_leaves: Some("refuse"),
        ..SlotSpec::EMPTY
    },
];

const SWAP_FACE_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "face_detector",
        kind: SlotKind::VisionEncoder,
        required: true,
        default_ref: Some("opencv/yunet-2023mar@0.1.0"),
        class: Some("FaceDetector"),
        components: &["face_detector"],
        component_use: &[
            ("detect", &["face_detector"]),
        ],
        loras: Some(&[]),
        min_bits: Some(16),
        encoded_leaves: Some("refuse"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "face_embedder",
        kind: SlotKind::VisionEncoder,
        required: true,
        default_ref: Some("fal/auraface@0.1.0"),
        class: Some("FaceEmbedder"),
        components: &["face_embedder"],
        component_use: &[
            ("embed", &["face_embedder"]),
        ],
        loras: Some(&[]),
        min_bits: Some(16),
        encoded_leaves: Some("refuse"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "face_swapper",
        kind: SlotKind::Upsampler,
        required: false,
        class: Some("FaceSwapper"),
        components: &["face_swapper"],
        component_use: &[
            ("swap", &["face_swapper"]),
        ],
        loras: Some(&[]),
        min_bits: Some(16),
        encoded_leaves: Some("refuse"),
        ..SlotSpec::EMPTY
    },
];

const ENTRYPOINTS: &[EntrypointSpec] = &[
    entrypoint_spec::<ExtractFacesInput>(OutputKind::Multi)
        .with_slots(EXTRACT_FACES_SLOTS)
        .with_module("face_identity")
        .with_memoize(true, &[])
        .with_tool("Extract faces", "images")
        .with_result_json("{\"fields\":[{\"asset_bound\":{\"max_bytes\":1099511627776,\"max_decoded_bytes\":268435456,\"media_types\":[\"image/png\",\"image/webp\"]},\"name\":\"images\",\"type\":{\"list\":{\"asset\":\"image\"}}},{\"name\":\"faces_detected\",\"type\":\"int\"},{\"name\":\"crops_extracted\",\"type\":\"int\"},{\"name\":\"source_ref_indices\",\"type\":{\"list\":\"int\"}}]}"),
    entrypoint_spec::<RefineFacesInput>(OutputKind::Image)
        .with_slots(REFINE_FACES_SLOTS)
        .with_module("face_identity")
        .with_memoize(true, &[])
        .with_tool("Refine faces", "image")
        .with_result_json("{\"fields\":[{\"asset_bound\":{\"max_bytes\":1099511627776,\"max_decoded_bytes\":268435456,\"media_types\":[\"image/png\",\"image/webp\"]},\"name\":\"image\",\"type\":{\"asset\":\"image\"}},{\"name\":\"width\",\"type\":\"int\"},{\"name\":\"height\",\"type\":\"int\"},{\"name\":\"faces_detected\",\"type\":\"int\"},{\"name\":\"faces_refined\",\"type\":\"int\"}]}"),
    entrypoint_spec::<SwapFaceInput>(OutputKind::Image)
        .with_slots(SWAP_FACE_SLOTS)
        .with_module("face_identity")
        .with_memoize(true, &[])
        .with_tool("Swap face", "image")
        .with_result_json("{\"fields\":[{\"asset_bound\":{\"max_bytes\":1099511627776,\"max_decoded_bytes\":268435456,\"media_types\":[\"image/png\",\"image/webp\"]},\"name\":\"image\",\"type\":{\"asset\":\"image\"}},{\"name\":\"width\",\"type\":\"int\"},{\"name\":\"height\",\"type\":\"int\"},{\"name\":\"faces_detected\",\"type\":\"int\"},{\"name\":\"faces_swapped\",\"type\":\"int\"}]}"),
];

/// Canonical specification for `_/face-identity`.
pub const SPEC: ModelSpec = ModelSpec {
    id: "_/face-identity",
    aliases: &["_/face-detailer", "_/face-swap", "_/refine-faces", "_/swap-face"],
    release: "0.1.0",
    revision: 1,
    updated_at: "2026-12-17T00:00:00Z",
    title: "Face Identity",
    summary: "Multi-face detailer refinement and identity lock for images",
    runtime: RuntimeKind::Strassen,
    family: "face-identity",
    application: "face_identity:app",
    entrypoints: ENTRYPOINTS,
    slots: EXTRACT_FACES_SLOTS,
    parallel_degrees: &[1],
    canvas: None,
    prompting: PromptingSpec::NONE,
    prompting_profiles: &[],
    recipes: &[],
    retired_fields: &[],
};

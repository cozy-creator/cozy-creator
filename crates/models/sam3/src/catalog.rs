// Metadata only. Compiled by cozy-model-catalog, independent of the execution crate.

use cozy_plugin_spec::{EntrypointSpec, ModelInputs, ModelSpec, OutputKind, PromptingSpec, RuntimeKind, SlotKind, SlotSpec, StagedMedia, entrypoint_spec};

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "segment", summary = "Finds everything in pictures that a short name fits, such as \"bottle\" or \"man in a striped apron\": where it is, how sure that is, and its outline as a mask.")]
pub struct SegmentInput {
    #[cozy(staged_media(image), min_length = 1, max_items = 64)]
    pub images: Vec<StagedMedia>,
    /// A thing with one or two of its features. Not where it is, what it does or how it stands to something else.
    #[cozy(min_length = 1, max_length = 8)]
    pub what: Vec<String>,
    /// How sure it has to be.
    #[cozy(default = 0.5, range(0.0..=1.0))]
    pub threshold: f64,
    /// The most things of each name in each picture, the surest first.
    #[cozy(default = 20, range(1..=200))]
    pub most: u32,
    /// Without them it only says where things are, and is faster.
    #[cozy(default = true)]
    pub outlines: bool,
}

const SLOTS: &[SlotSpec] = &[SlotSpec {
    name: "model",
    kind: SlotKind::Checkpoint,
    required: true,
    default_ref: Some("hf://Comfy-Org/sam3.1@7bb8374780a725b4353ed31f3a9395c9742b5621/checkpoints/sam3.1_multiplex_fp16.safetensors"),
    class: Some("SAM3.1"),
    components: &["model"],
    component_use: &[("segment", &["model"])],
    loras: Some(&[]),
    encoded_leaves: Some("refuse"),
    ..SlotSpec::EMPTY
}];

const FOUND: &str = r#"{"fields":[{"name":"masks","type":{"list":{"asset":"image"}}},{"name":"image","type":{"list":"int"}},{"name":"what","type":{"list":"int"}},{"name":"scores","type":{"list":"float"}},{"name":"boxes","type":{"list":{"list":"float"}}}]}"#;

const ENTRYPOINTS: &[EntrypointSpec] = &[entrypoint_spec::<SegmentInput>(OutputKind::Multi).with_slots(SLOTS).with_module("sam3").with_memoize(true, &[]).with_result_json(FOUND)];

pub(super) const MODEL: ModelSpec = ModelSpec {
    id: "_/sam3",
    aliases: &[],
    title: "SAM 3.1",
    summary: "SAM 3.1 by Meta: finds things in pictures by a short name, with their outlines",
    runtime: RuntimeKind::Strassen,
    family: "sam3",
    application: "sam3:app",
    entrypoints: ENTRYPOINTS,
    slots: SLOTS,
    parallel_degrees: &[1],
    canvas: None,
    prompting: PromptingSpec::NONE,
    prompt_guide: None,
    recipes: &[],
    retired_fields: &[],
    capabilities: cozy_plugin_spec::EntrypointCapabilities::UTILITY.with_min_activation_vram_mib(1536),
};

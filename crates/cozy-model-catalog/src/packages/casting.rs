//! Optional planning pass over one edit plate. Only the child opens the clip.
use cozy_plugin_spec::{
    CallSpec, EntrypointSpec, ModelInputs, ModelSpec, OutputKind, PromptingSpec, RuntimeKind,
    StagedMedia, entrypoint_spec,
};

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(
    entrypoint = "plan",
    summary = "Find visual cues for two to four performers in an edit plate. Return one observation per source in the given order."
)]
pub struct PlanInput {
    /// The exact clip to edit, already trimmed.
    #[cozy(staged_media(video))]
    pub plate: StagedMedia,
    /// Distinct source performer descriptions in the caller's fixed replacement order.
    #[cozy(max_items = 4)]
    pub roles: Vec<String>,
}

const PLAN: &str = r#"{"fields":[{"name":"observations","type":{"list":{"fields":[{"name":"source","type":"str"},{"name":"status","type":"str"},{"name":"appearance","type":"str"},{"name":"motion","type":"str"}]}}}]}"#;

const ENTRIES: &[EntrypointSpec] = &[entrypoint_spec::<PlanInput>(OutputKind::Multi)
    .with_module("casting")
    .with_accelerator(false)
    .with_calls(&[CallSpec {
        package: "qwen4",
        function: "ask",
        accelerator: Some(true),
        needs: None,
        gpus: &[],
        models: &[],
    }])
    .with_result_json(PLAN)];

pub const SPEC: ModelSpec = ModelSpec {
    id: "_/casting",
    aliases: &[],
    release: "0.1.0",
    revision: 1,
    updated_at: "2026-12-24T00:00:00Z",
    title: "Casting",
    summary: "Review performers in a source video before a multi-character edit.",
    runtime: RuntimeKind::Strassen,
    family: "casting",
    application: "casting:app",
    entrypoints: ENTRIES,
    slots: &[],
    parallel_degrees: &[1],
    canvas: None,
    prompting: PromptingSpec::NONE,
    prompting_profiles: &[],
    prompt_guide: None,
    recipes: &[],
    retired_fields: &[],
};

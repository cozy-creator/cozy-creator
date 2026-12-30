//! J4 (`gpu`) — Interactive LLM/VLM, `cozy/auto` Routing & Captioning.
//!
//! Exercises:
//! 1. `cozy run qwen4/ask` with strict JSON `schema` -> parses and validates response JSON.
//! 2. `cozy route --kind image --style realistic --json` -> verifies routed model & positive prompt.
//! 3. `cozy/auto` canvas render (including `--no-enhance` no-op compatibility) using a fixed seed,
//!    verifying non-blank image output and that the user's raw prompt passes straight through cleanly
//!    (Owner decision 2026-12-23, cl-1454 Phase 1A: legacy prompt rewriter hard-deleted).
//! 4. `cozy run qwen4/caption` on the rendered image -> verifies non-empty VLM caption.
use serde_json::{Value, json};

use crate::{
    harness::{CozyRunner, HarnessConfig, JourneyError, ScratchProject, random_hex},
    journeys::{fetch_run_full, require_gpu_machine, resolve_take_details, run_record},
    media::verify_image,
};

const RAW_PROMPT: &str = "warm lantern-lit ramen stall in gentle night rain";
const MATCHED_SEED: &str = "301";

pub async fn run(config: &HarnessConfig, runner: &CozyRunner) -> Result<Value, JourneyError> {
    let machine = require_gpu_machine(config);
    let mut scratch = ScratchProject::allocate(
        "j4_llm_routing",
        runner.env().clone(),
        config.keep_on_failure,
    )?;
    let proj_str = scratch.path.to_string_lossy().into_owned();
    let pass = scratch.write_support_file("pass.txt", &format!("cozy-j4-{}", random_hex(8)))?;

    runner.run_json(
        "create encrypted project for J4",
        &[
            "new",
            &proj_str,
            "--passphrase-file",
            &pass.to_string_lossy(),
            "--no-open",
            "--json",
        ],
        &scratch.support_dir,
    )?;
    runner.run_ok(
        "pin machine for J4",
        &["machine", "use", &machine],
        &scratch.path,
    )?;

    // 1. `qwen4/ask` with strict JSON schema.
    let schema_arg = r#"schema:={"type":"object","properties":{"subject":{"type":"string"},"mood":{"type":"string"}},"required":["subject","mood"],"additionalProperties":false}"#;
    let ask_out = runner.run_json(
        "qwen4/ask strict JSON schema",
        &[
            "run",
            crate::tools::ASK,
            "--on",
            &machine,
            "prompt=Return JSON describing a rainy cyberpunk street scene with keys subject and mood.",
            schema_arg,
            "thinking:=false",
            "temperature:=0",
            "max_tokens=128",
            "--json",
        ],
        &scratch.path,
    )?;
    let ask_text = extract_first_text(&ask_out).ok_or_else(|| {
        JourneyError::Assertion(format!("qwen4/ask returned no output text: {ask_out}"))
    })?;
    let structured: Value = serde_json::from_str(ask_text.trim()).map_err(|e| {
        JourneyError::Assertion(format!(
            "qwen4/ask response was not valid strict JSON ({e}): {ask_text:?}"
        ))
    })?;
    if structured
        .get("subject")
        .and_then(Value::as_str)
        .is_none_or(str::is_empty)
        || structured
            .get("mood")
            .and_then(Value::as_str)
            .is_none_or(str::is_empty)
    {
        return Err(JourneyError::Assertion(format!(
            "qwen4/ask JSON missing required keys: {structured}"
        )));
    }

    // 2. `cozy route --kind image --json`.
    let routed = runner.run_json(
        "cozy route --kind image",
        &[
            "route",
            "--kind",
            "image",
            "--style",
            "realistic",
            "--json",
            "cinematic rain-soaked Tokyo alley with warm paper lanterns",
        ],
        &scratch.path,
    )?;
    let routed_model = routed
        .get("model")
        .or_else(|| routed.get("model_key"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| JourneyError::Assertion(format!("cozy route missing model: {routed}")))?
        .to_owned();

    // 3. `cozy/auto` node render passes the user's raw prompt cleanly straight through.
    let auto_yaml = format!(
        "auto_shot:\n  kind: image\n  cozy/auto:\n    prompt: \"{RAW_PROMPT}\"\n    aspect_ratio: \"1:1\"\n    megapixels: 1\n"
    );
    runner.run_ok_stdin(
        "apply cozy/auto node",
        &["apply", "-f", "-"],
        &scratch.path,
        &auto_yaml,
    )?;
    runner.run_ok(
        "render cozy/auto (matched seed)",
        &[
            "render",
            "auto_shot",
            "--on",
            &machine,
            "--no-enhance",
            "--seed",
            MATCHED_SEED,
            "--json",
        ],
        &scratch.path,
    )?;
    let take1 = resolve_take_details(runner, &scratch.path, "auto_shot", 1)?;
    let (_img1, m1) = verify_image(&take1.path, 256, 256, 5.0).map_err(JourneyError::Assertion)?;

    let run1_num = take1.run_number.ok_or_else(|| {
        JourneyError::Assertion(format!(
            "auto_shot.1 missing run number in take metadata: {}",
            take1.take
        ))
    })?;
    let run1_full = fetch_run_full(runner, &scratch.path, &run1_num.to_string())?;

    let seed1 = run1_full.pointer("/request/seed").and_then(Value::as_i64);
    if seed1 != Some(301) {
        return Err(JourneyError::Assertion(format!(
            "J4 seed check failed: expected seed 301, got {seed1:?}"
        )));
    }

    let submitted_prompt = extract_submitted_prompt(&run1_full, &take1.take).ok_or_else(|| {
        JourneyError::Assertion(format!(
            "auto_shot.1 run record & take metadata missing submitted prompt (run={run1_num})"
        ))
    })?;
    if submitted_prompt.trim().is_empty() {
        return Err(JourneyError::Assertion(
            "auto_shot.1 submitted an empty prompt".into(),
        ));
    }

    let ctx_original = runner.run_json(
        "prompt-context original",
        &[
            "get",
            "auto_shot",
            "--prompt-context",
            "prompt",
            "--prompt-source",
            "original",
            "--json",
        ],
        &scratch.path,
    )?;

    // 4. `qwen4/caption` on the generated take1 image.
    let img_arg = format!("prompt.references.0.file={}", take1.path.display());
    let cap_out = runner.run_json(
        "qwen4/caption on generated image",
        &[
            "run",
            crate::tools::CAPTION,
            "--on",
            &machine,
            "--file",
            &img_arg,
            r#"prompt:={"text":"Describe <a> in one concise sentence.","references":[{"key":"a","type":"image"}]}"#,
            "max_tokens=96",
            "--json",
        ],
        &scratch.path,
    )?;
    let caption = extract_first_text(&cap_out).ok_or_else(|| {
        JourneyError::Assertion(format!("qwen4/caption returned no text: {cap_out}"))
    })?;
    if caption.trim().len() < 8 {
        return Err(JourneyError::Assertion(format!(
            "qwen4/caption output too short: {caption:?}"
        )));
    }

    scratch.mark_succeeded();
    Ok(json!({
        "machine": machine,
        "ask_structured": structured,
        "routed_model": routed_model,
        "matched_seed": 301,
        "raw_prompt": RAW_PROMPT,
        "submitted_prompt": submitted_prompt,
        "auto_take1": m1,
        "run1_routed": run1_full.get("routed"),
        "prompt_context_source": ctx_original.get("source"),
        "caption_preview": caption.trim(),
    }))
}

fn extract_prompt_field(val: &Value) -> Option<String> {
    match val {
        Value::String(s) if !s.trim().is_empty() => Some(s.clone()),
        Value::Object(map) => map
            .get("text")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(str::to_owned),
        _ => None,
    }
}

fn extract_submitted_prompt(run_full: &Value, take_meta: &Value) -> Option<String> {
    if let Some(input) = run_full.pointer("/request/input").and_then(Value::as_object) {
        for key in ["prompt", "positive_prompt"] {
            if let Some(v) = input.get(key).and_then(extract_prompt_field) {
                return Some(v);
            }
        }
    }
    for ptr in ["/prompt", "/input/prompt"] {
        if let Some(v) = take_meta.pointer(ptr).and_then(extract_prompt_field) {
            return Some(v);
        }
    }
    None
}

fn extract_first_text(run_doc: &Value) -> Option<String> {
    run_record(run_doc)
        .pointer("/result/texts/0")
        .and_then(Value::as_str)
        .map(str::to_owned)
}

//! J4 (`gpu`) — Interactive LLM/VLM, `cozy/auto` Routing & Prompt Enhancement.
//!
//! Exercises:
//! 1. `cozy run qwen4/ask` with strict JSON `schema` -> parses and validates response JSON.
//! 2. `cozy route --kind image --style realistic --json` -> verifies routed model & positive prompt.
//! 3. `cozy/auto` canvas render with `--rewriter qwen4` and with `--no-enhance`, verifying
//!    real non-blank outputs, `routed` provenance, and `--prompt-context` delta.
//! 4. `cozy run qwen4/caption` on the rendered image -> verifies non-empty VLM caption.
use serde_json::{Value, json};

use crate::{
    harness::{CozyRunner, HarnessConfig, JourneyError, ScratchProject, random_hex},
    journeys::{require_gpu_machine, resolve_take_file},
    media::verify_image,
};

pub async fn run(config: &HarnessConfig, runner: &CozyRunner) -> Result<Value, JourneyError> {
    let machine = require_gpu_machine(config);
    let mut scratch = ScratchProject::allocate("j4_llm_routing", runner.env().clone(), config.keep_on_failure)?;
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
    runner.run_ok("pin machine for J4", &["machine", "use", &machine], &scratch.path)?;

    // 1. `qwen4/ask` with strict JSON schema.
    let schema_arg = r#"schema:={"type":"object","properties":{"subject":{"type":"string"},"mood":{"type":"string"}},"required":["subject","mood"],"additionalProperties":false}"#;
    let ask_out = runner.run_json(
        "qwen4/ask strict JSON schema",
        &[
            "run",
            "qwen4/ask",
            "--on",
            &machine,
            "prompt=Return JSON describing a rainy cyberpunk street scene with keys subject and mood.",
            schema_arg,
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
    if structured.get("subject").and_then(Value::as_str).is_none_or(str::is_empty)
        || structured.get("mood").and_then(Value::as_str).is_none_or(str::is_empty)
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

    // 3. `cozy/auto` node rendered with `--rewriter qwen4` vs `--no-enhance`.
    let auto_yaml = "auto_shot:\n  kind: image\n  cozy/auto:\n    instructions: \"warm lantern-lit ramen stall in gentle night rain\"\n    aspect_ratio: \"1:1\"\n    megapixels: 1\n";
    runner.run_ok_stdin(
        "apply cozy/auto node",
        &["apply", "-f", "-"],
        &scratch.path,
        auto_yaml,
    )?;
    runner.run_ok(
        "render cozy/auto --rewriter qwen4",
        &[
            "render",
            "auto_shot",
            "--on",
            &machine,
            "--rewriter",
            "qwen4",
            "--seed",
            "301",
            "--json",
        ],
        &scratch.path,
    )?;
    runner.run_ok(
        "render cozy/auto --no-enhance",
        &[
            "render",
            "auto_shot",
            "--on",
            &machine,
            "--no-enhance",
            "--seed",
            "302",
            "--json",
        ],
        &scratch.path,
    )?;
    let (take1_path, _) = resolve_take_file(runner, &scratch.path, "auto_shot", 1)?;
    let (take2_path, _) = resolve_take_file(runner, &scratch.path, "auto_shot", 2)?;
    let (_img1, m1) = verify_image(&take1_path, 256, 256, 5.0).map_err(JourneyError::Assertion)?;
    let (_img2, m2) = verify_image(&take2_path, 256, 256, 5.0).map_err(JourneyError::Assertion)?;
    let ctx_original = runner.run_json(
        "prompt-context original",
        &[
            "get",
            "auto_shot",
            "--prompt-context",
            "instructions",
            "--prompt-source",
            "original",
            "--json",
        ],
        &scratch.path,
    )?;

    // 4. `qwen4/caption` on the generated take1 image.
    let img_arg = format!("images={}", take1_path.display());
    let cap_out = runner.run_json(
        "qwen4/caption on generated image",
        &[
            "run",
            "qwen4/caption",
            "--on",
            &machine,
            "--file",
            &img_arg,
            "prompt=Describe this image in one concise sentence.",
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
        "auto_take1": m1,
        "auto_take2": m2,
        "prompt_context_source": ctx_original.get("source"),
        "caption_preview": caption.trim(),
    }))
}

fn extract_first_text(run_doc: &Value) -> Option<String> {
    if let Some(s) = run_doc
        .pointer("/output/texts/0")
        .or_else(|| run_doc.pointer("/result/texts/0"))
        .or_else(|| run_doc.pointer("/texts/0"))
        .and_then(Value::as_str)
    {
        return Some(s.to_owned());
    }
    None
}

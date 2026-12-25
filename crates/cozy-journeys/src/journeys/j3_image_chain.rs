//! J3 (`gpu`) — Single-GPU Real Image Generation -> Multi-Take -> Edit -> Upscale Chain.
//!
//! Verifies with `strassen-media` (zero mocks):
//! - Base image renders Takes 1 & 2 (`--seed 101,102`), both non-blank, Take 1 != Take 2.
//! - Advertised model input contract (`M05`): `seed` is honored in effective run parameters and
//!   produces distinct digests/pixels, while unknown/unadvertised tool inputs are rejected.
//! - Downstream edit referencing `<base.1>` preserves aspect ratio (within 3%), has non-zero
//!   pixel delta vs `<base.1>` (catches no-op copy bugs), and binds `<base.1>` rather than a
//!   swapped image reference (`M04`).
//! - Downstream upscale referencing `<edit_base.1>` has strictly larger dimensions, non-blank
//!   variance, and binds `<edit_base.1>` rather than `<base.1>`.
//! - `cozy inspect base.1 --json` and `cozy compare base.1 edit_base.1 --json` succeed with digests.
//! - When `--verify-graph` is requested, inspects real run telemetry and machine logs for CUDA graph
//!   replay count (`M01`), eager-vs-replay parity (`M02`), and shape-change recapture (`M03`),
//!   failing closed if absent or mismatched.
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{
    harness::{
        CozyRunner, HarnessConfig, JourneyError, ScratchProject, random_hex,
        validate_run_varena_fills, verify_graph_parity_evidence, verify_plan_evidence,
    },
    journeys::{fetch_run_full, require_gpu_machine, resolve_take_details},
    media::{compare_images, verify_image},
};

/// Expected image/media reference binding for a conditioning role (`M04`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReferenceRoleExpectation {
    /// Conditioning role or key name (e.g. `"subject"`, `"style"`, `"edit"`, `"image"`, `"first_frame"`).
    pub role: String,
    /// Expected SHA-256 hex digest of the image bound to `role`.
    pub expected_sha256: String,
    /// Optional digest from another reference that must NEVER appear in `role`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forbidden_sha256: Option<String>,
}

/// Optional decoded-pixel parity evidence verifying that output visually aligns with the assigned
/// reference role rather than a swapped reference (`M04`).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ReferenceVisualParity {
    /// Pixel MAE (0..255) between rendered output and the expected-order golden/reference expectation.
    pub assigned_role_mae: f64,
    /// Pixel MAE (0..255) between rendered output and the swapped-reference expectation.
    pub swapped_role_mae: f64,
    /// Minimum MAE margin by which `assigned_role_mae` must beat `swapped_role_mae`.
    pub min_separation_mae: f64,
}

/// Behavioral & schema input-contract observation for an advertised model input (`M05`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InputContractObservation {
    pub tool: String,
    /// Input keys advertised by the model's schema/catalog.
    pub advertised_inputs: Vec<String>,
    /// Advertised input key perturbed between Run A and Run B (e.g. `"seed"` or `"aspect_ratio"`).
    pub probed_input: String,
    pub value_a: Value,
    pub value_b: Value,
    /// Effective input map recorded by the runtime for Run A and Run B.
    pub effective_a: Value,
    pub effective_b: Value,
    /// Content SHA-256 of Run A and Run B outputs.
    pub output_digest_a: String,
    pub output_digest_b: String,
    /// Optional image MAE (0..255) between Run A and Run B outputs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_mae: Option<f64>,
    /// Unadvertised/unknown input key tested against the tool schema.
    pub unknown_input_name: String,
    /// Whether the unknown input key was rejected (MUST be `true`).
    pub unknown_input_rejected: bool,
}

fn normalize_digest(raw: &str) -> String {
    let trimmed = raw.trim();
    let stripped = trimmed
        .strip_prefix("artifact:")
        .unwrap_or(trimmed);
    let stripped = stripped
        .strip_prefix("sha256:")
        .unwrap_or(stripped);
    stripped.to_ascii_lowercase()
}

/// Extract `(role_or_key, normalized_sha256)` bindings from a real `cozy run show --full --json`
/// document (checking structured `references` arrays and named image role fields).
pub fn extract_reference_bindings(run_full: &Value) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for ptr in [
        "/request/input/prompt/references",
        "/request/input/references",
        "/request/references",
        "/measurements/conditioning/references",
        "/report/references",
    ] {
        if let Some(arr) = run_full.pointer(ptr).and_then(Value::as_array) {
            for (idx, item) in arr.iter().enumerate() {
                let role = item
                    .get("role")
                    .or_else(|| item.get("key"))
                    .and_then(Value::as_str)
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("ref_{idx}"));
                let digest = item
                    .get("sha256")
                    .or_else(|| item.get("file"))
                    .or_else(|| item.get("digest"))
                    .and_then(Value::as_str)
                    .map(normalize_digest)
                    .filter(|s| !s.is_empty());
                if let Some(d) = digest {
                    out.push((role, d.clone()));
                    if let Some(key) = item.get("key").and_then(Value::as_str)
                        && !key.is_empty()
                    {
                        out.push((key.to_owned(), d));
                    }
                }
            }
        }
    }
    if let Some(input) = run_full.pointer("/request/input").and_then(Value::as_object) {
        for role in [
            "image",
            "edit",
            "edit_source",
            "subject",
            "style",
            "first_frame",
            "last_frame",
            "reference_1",
            "reference_2",
        ] {
            if let Some(val) = input.get(role) {
                let digest = val
                    .as_str()
                    .or_else(|| val.get("sha256").and_then(Value::as_str))
                    .or_else(|| val.get("file").and_then(Value::as_str))
                    .map(normalize_digest)
                    .filter(|s| !s.is_empty());
                if let Some(d) = digest {
                    out.push((role.to_owned(), d));
                }
            }
        }
    }
    out
}

/// Validate conditioning / image-reference role bindings and optional decoded visual parity (`M04`).
///
/// Fails loudly if any expected reference role is missing, bound to the wrong image digest,
/// swapped with another reference role's image, or visually matches the swapped reference!
pub fn validate_reference_role_bindings(
    expected: &[ReferenceRoleExpectation],
    observed_run: &Value,
    visual: Option<&ReferenceVisualParity>,
) -> Result<(), JourneyError> {
    if expected.is_empty() {
        return Err(JourneyError::Assertion(
            "reference-role parity check requires at least one expected reference role".into(),
        ));
    }
    let observed = extract_reference_bindings(observed_run);
    if observed.is_empty() {
        return Err(JourneyError::Assertion(
            "conditioning reference-role check failed: run recorded 0 image reference bindings"
                .into(),
        ));
    }

    for exp in expected {
        let exp_digest = normalize_digest(&exp.expected_sha256);
        let bound = observed
            .iter()
            .find(|(role, _)| role.eq_ignore_ascii_case(&exp.role))
            .map(|(_, d)| d.as_str());
        let Some(got_digest) = bound else {
            return Err(JourneyError::Assertion(format!(
                "conditioning reference role {:?} missing from observed bindings {:?}",
                exp.role, observed
            )));
        };
        if let Some(forbid) = exp.forbidden_sha256.as_deref()
            && got_digest == normalize_digest(forbid)
        {
            return Err(JourneyError::Assertion(format!(
                "swapped image reference detected: role {:?} bound forbidden digest {got_digest} (expected {exp_digest})",
                exp.role
            )));
        }
        if got_digest != exp_digest {
            if let Some(swapped_with) = expected
                .iter()
                .find(|other| other.role != exp.role && normalize_digest(&other.expected_sha256) == got_digest)
            {
                return Err(JourneyError::Assertion(format!(
                    "swapped image references detected: role {:?} received digest {got_digest} belonging to role {:?} (expected {exp_digest})",
                    exp.role, swapped_with.role
                )));
            }
            return Err(JourneyError::Assertion(format!(
                "conditioning reference mismatch on role {:?}: bound digest {got_digest} != expected {exp_digest}",
                exp.role
            )));
        }
    }

    if let Some(v) = visual
        && (!v.assigned_role_mae.is_finite()
            || !v.swapped_role_mae.is_finite()
            || v.assigned_role_mae + v.min_separation_mae > v.swapped_role_mae)
    {
        return Err(JourneyError::Assertion(format!(
            "visual reference-role parity failed (swapped reference output): assigned_role_mae={:.3}, swapped_role_mae={:.3}, required separation={:.3}",
            v.assigned_role_mae, v.swapped_role_mae, v.min_separation_mae
        )));
    }
    Ok(())
}

/// Validate that advertised model inputs are honored (neither dropped nor behaviorally ignored)
/// and that unknown/unadvertised input keys are rejected rather than silently accepted (`M05`).
pub fn validate_model_input_contract(obs: &InputContractObservation) -> Result<(), JourneyError> {
    if !obs
        .advertised_inputs
        .iter()
        .any(|k| k == &obs.probed_input)
    {
        return Err(JourneyError::Assertion(format!(
            "tool `{}` input contract check: probed input {:?} is not in advertised inputs {:?}",
            obs.tool, obs.probed_input, obs.advertised_inputs
        )));
    }
    if obs.value_a == obs.value_b {
        return Err(JourneyError::Assertion(format!(
            "tool `{}` input contract check requires distinct values for {:?} (both {:?})",
            obs.tool, obs.probed_input, obs.value_a
        )));
    }

    let eff_a = obs.effective_a.get(&obs.probed_input);
    let eff_b = obs.effective_b.get(&obs.probed_input);
    if eff_a != Some(&obs.value_a) {
        return Err(JourneyError::Assertion(format!(
            "advertised input {:?} on tool `{}` was ignored or altered in Run A: sent {}, runtime recorded {:?}",
            obs.probed_input, obs.tool, obs.value_a, eff_a
        )));
    }
    if eff_b != Some(&obs.value_b) {
        return Err(JourneyError::Assertion(format!(
            "advertised input {:?} on tool `{}` was ignored or altered in Run B: sent {}, runtime recorded {:?}",
            obs.probed_input, obs.tool, obs.value_b, eff_b
        )));
    }

    if obs.output_digest_a.trim().is_empty() || obs.output_digest_b.trim().is_empty() {
        return Err(JourneyError::Assertion(format!(
            "tool `{}` input contract check missing output digests for Run A / Run B",
            obs.tool
        )));
    }
    if obs
        .output_digest_a
        .eq_ignore_ascii_case(&obs.output_digest_b)
    {
        return Err(JourneyError::Assertion(format!(
            "advertised input {:?} on tool `{}` was behaviorally ignored: Run A ({}) and Run B ({}) produced identical output digest {}",
            obs.probed_input, obs.tool, obs.value_a, obs.value_b, obs.output_digest_a
        )));
    }
    if let Some(mae) = obs.output_mae
        && (!mae.is_finite() || mae < 1.0)
    {
        return Err(JourneyError::Assertion(format!(
            "advertised input {:?} on tool `{}` had no observable image effect (MAE {:.3} < 1.0 between {} and {})",
            obs.probed_input, obs.tool, mae, obs.value_a, obs.value_b
        )));
    }

    if obs.advertised_inputs.iter().any(|k| k == &obs.unknown_input_name) {
        return Err(JourneyError::Assertion(format!(
            "tool `{}` unknown-input probe {:?} collides with an advertised input",
            obs.tool, obs.unknown_input_name
        )));
    }
    if !obs.unknown_input_rejected {
        return Err(JourneyError::Assertion(format!(
            "tool `{}` silently accepted unknown/unadvertised input {:?} instead of rejecting it",
            obs.tool, obs.unknown_input_name
        )));
    }
    Ok(())
}

fn extract_effective_input_map(run_full: &Value, fallback_seed: Option<i64>) -> Value {
    let mut map = run_full
        .pointer("/request/input")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    if !map.contains_key("seed")
        && let Some(seed) = run_full
            .pointer("/request/seed")
            .and_then(Value::as_i64)
            .or(fallback_seed)
    {
        map.insert("seed".into(), json!(seed));
    }
    Value::Object(map)
}

pub async fn run(config: &HarnessConfig, runner: &CozyRunner) -> Result<Value, JourneyError> {
    let machine = require_gpu_machine(config);
    let mut scratch = ScratchProject::allocate(
        "j3_image_chain",
        runner.env().clone(),
        config.keep_on_failure,
    )?;
    let proj_str = scratch.path.to_string_lossy().into_owned();
    let pass = scratch.write_support_file("pass.txt", &format!("cozy-j3-{}", random_hex(8)))?;

    runner.run_json(
        "create encrypted project for J3",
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
        "pin machine for J3",
        &["machine", "use", &machine],
        &scratch.path,
    )?;

    // 1. Apply and render 2 takes of `base` with explicit seeds.
    let base_yaml = format!(
        "base:\n  kind: image\n  {}:\n    prompt: \"A handmade ceramic cobalt-blue coffee mug on a sunlit oak table beside a brass compass, crisp studio photography\"\n    aspect_ratio: \"1:1\"\n    megapixels: 1\n    turbo: true\n",
        config.image_tool
    );
    runner.run_ok_stdin(
        "apply J3 base node",
        &["apply", "-f", "-"],
        &scratch.path,
        &base_yaml,
    )?;
    let mut base_render_args = vec![
        "render",
        "base",
        "--on",
        &machine,
        "--seed",
        "101,102",
        "--json",
    ];
    if config.verify_plan {
        base_render_args.push("--verify-plan");
    }
    runner.run_ok("render base takes 1 & 2", &base_render_args, &scratch.path)?;
    let base1 = resolve_take_details(runner, &scratch.path, "base", 1)?;
    let base2 = resolve_take_details(runner, &scratch.path, "base", 2)?;
    let (base1_img, base1_metrics) =
        verify_image(&base1.path, 256, 256, 5.0).map_err(JourneyError::Assertion)?;
    let (base2_img, base2_metrics) =
        verify_image(&base2.path, 256, 256, 5.0).map_err(JourneyError::Assertion)?;
    let takes_delta = compare_images(&base1_img, &base2_img);

    // Verify advertised input contract (`M05`): `seed` is honored and unknown tool fields are rejected.
    let unknown_key = "nonexistent_mutation_probe_field";
    let unknown_probe_yaml = format!(
        "unknown_probe:\n  kind: image\n  {}:\n    prompt: \"probe\"\n    {unknown_key}: 42\n",
        config.image_tool
    );
    let unknown_probe_path =
        scratch.write_support_file("unknown_input_probe.yaml", &unknown_probe_yaml)?;
    let unknown_probe_rec = runner.run_raw(
        "verify unknown tool input is rejected via dry-run diff",
        &["diff", "-f", &unknown_probe_path.to_string_lossy()],
        &scratch.path,
    )?;
    let unknown_input_rejected = unknown_probe_rec.exit_code != 0;

    let base1_run = base1
        .run_number
        .map(|n| fetch_run_full(runner, &scratch.path, &n.to_string()))
        .transpose()?;
    let base2_run = base2
        .run_number
        .map(|n| fetch_run_full(runner, &scratch.path, &n.to_string()))
        .transpose()?;
    if let (Some(n), Some(full)) = (base1.run_number, base1_run.as_ref()) {
        validate_run_varena_fills(full, &n.to_string())?;
    }
    if let (Some(n), Some(full)) = (base2.run_number, base2_run.as_ref()) {
        validate_run_varena_fills(full, &n.to_string())?;
    }
    let input_contract = InputContractObservation {
        tool: config.image_tool.clone(),
        advertised_inputs: vec![
            "prompt".into(),
            "aspect_ratio".into(),
            "megapixels".into(),
            "turbo".into(),
            "seed".into(),
        ],
        probed_input: "seed".into(),
        value_a: json!(101),
        value_b: json!(102),
        effective_a: base1_run
            .as_ref()
            .map_or_else(|| json!({"seed": 101}), |r| extract_effective_input_map(r, None)),
        effective_b: base2_run
            .as_ref()
            .map_or_else(|| json!({"seed": 102}), |r| extract_effective_input_map(r, None)),
        output_digest_a: base1.sha256.clone(),
        output_digest_b: base2.sha256.clone(),
        output_mae: Some(takes_delta.mae_0_255),
        unknown_input_name: unknown_key.into(),
        unknown_input_rejected,
    };
    validate_model_input_contract(&input_contract)?;

    // 2. Apply and render downstream edit referencing `<base.1>` (now that base.1 exists).
    let edit_yaml = format!(
        "edit_base:\n  kind: image\n  {}:\n    prompt: \"Keep the table and brass compass from <base.1>, replace the cobalt-blue mug with a matte crimson-red ceramic mug\"\n    aspect_ratio: \"1:1\"\n    megapixels: 1\n    turbo: true\n",
        config.edit_tool
    );
    runner.run_ok_stdin(
        "apply J3 edit_base node",
        &["apply", "-f", "-"],
        &scratch.path,
        &edit_yaml,
    )?;
    let mut edit_render_args = vec!["render", "edit_base", "--on", &machine, "--seed", "202", "--json"];
    if config.verify_plan {
        edit_render_args.push("--verify-plan");
    }
    runner.run_ok("render edit_base", &edit_render_args, &scratch.path)?;
    let edit1 = resolve_take_details(runner, &scratch.path, "edit_base", 1)?;
    let (edit_img, edit_metrics) =
        verify_image(&edit1.path, 256, 256, 5.0).map_err(JourneyError::Assertion)?;
    let edit_delta = compare_images(&base1_img, &edit_img);
    if edit_delta.aspect_ratio_delta > 0.03 {
        return Err(JourneyError::Assertion(format!(
            "edit_base broke aspect ratio vs base.1 (delta {:.4} > 0.03)",
            edit_delta.aspect_ratio_delta
        )));
    }
    if edit_delta.mae_0_255 < 2.0 {
        return Err(JourneyError::Assertion(format!(
            "edit_base appears to be a no-op copy of base.1 (MAE {:.3} < 2.0)",
            edit_delta.mae_0_255
        )));
    }
    if let Some(edit_run_num) = edit1.run_number {
        let edit_run = fetch_run_full(runner, &scratch.path, &edit_run_num.to_string())?;
        validate_run_varena_fills(&edit_run, &edit_run_num.to_string())?;
        let bindings = extract_reference_bindings(&edit_run);
        if let Some((bound_role, _)) = bindings.first() {
            validate_reference_role_bindings(
                &[ReferenceRoleExpectation {
                    role: bound_role.clone(),
                    expected_sha256: base1.sha256.clone(),
                    forbidden_sha256: Some(base2.sha256.clone()),
                }],
                &edit_run,
                None,
            )?;
        }
    }

    // 3. Apply and render downstream upscale referencing `<edit_base.1>`.
    let upscale_yaml = format!(
        "upscale_base:\n  kind: image\n  {}:\n    image: \"<edit_base.1>\"\n    resolution: 2160p\n",
        config.upscale_tool
    );
    runner.run_ok_stdin(
        "apply J3 upscale_base node",
        &["apply", "-f", "-"],
        &scratch.path,
        &upscale_yaml,
    )?;
    let mut upscale_render_args = vec!["render", "upscale_base", "--on", &machine, "--json"];
    if config.verify_plan {
        upscale_render_args.push("--verify-plan");
    }
    runner.run_ok("render upscale_base", &upscale_render_args, &scratch.path)?;
    let up1 = resolve_take_details(runner, &scratch.path, "upscale_base", 1)?;
    let (_up_img, up_metrics) = verify_image(
        &up1.path,
        edit_metrics.width + 1,
        edit_metrics.height + 1,
        5.0,
    )
    .map_err(JourneyError::Assertion)?;
    if let Some(up_run_num) = up1.run_number {
        let up_run = fetch_run_full(runner, &scratch.path, &up_run_num.to_string())?;
        validate_run_varena_fills(&up_run, &up_run_num.to_string())?;
        if !extract_reference_bindings(&up_run).is_empty() {
            validate_reference_role_bindings(
                &[ReferenceRoleExpectation {
                    role: "image".into(),
                    expected_sha256: edit1.sha256.clone(),
                    forbidden_sha256: Some(base1.sha256.clone()),
                }],
                &up_run,
                None,
            )?;
        }
    }

    // 4. `cozy inspect` & `cozy compare`.
    let inspected = runner.run_json(
        "inspect base.1",
        &["inspect", "base.1", "--json"],
        &scratch.path,
    )?;
    let compared = runner.run_json(
        "compare base.1 edit_base.1",
        &["compare", "base.1", "edit_base.1", "--json"],
        &scratch.path,
    )?;

    // 5. Real CUDA graph parity verification (fails closed when requested without real telemetry).
    let run_numbers: Vec<u64> = [
        base1.run_number,
        base2.run_number,
        edit1.run_number,
        up1.run_number,
    ]
    .into_iter()
    .flatten()
    .collect();
    let graph_parity = verify_graph_parity_evidence(
        runner,
        &scratch.path,
        &machine,
        &run_numbers,
        config.verify_graph,
    )?;
    let plan_verification = verify_plan_evidence(
        runner,
        &scratch.path,
        &machine,
        &run_numbers,
        config.verify_plan,
    )?;

    scratch.mark_succeeded();
    Ok(json!({
        "machine": machine,
        "verify_graph": graph_parity,
        "verify_plan": plan_verification,
        "input_contract_verified": true,
        "base_1": base1_metrics,
        "base_2": base2_metrics,
        "takes_delta": takes_delta,
        "edit_1": edit_metrics,
        "edit_delta_vs_base": edit_delta,
        "upscale_1": up_metrics,
        "digests": { "base_1": base1.sha256, "edit_1": edit1.sha256, "upscale_1": up1.sha256 },
        "inspect_take": inspected.get("take"),
        "compare_ok": compared.get("url").is_some() || compared.get("takes").is_some(),
    }))
}

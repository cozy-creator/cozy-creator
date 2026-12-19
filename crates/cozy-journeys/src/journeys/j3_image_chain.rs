//! J3 (`gpu`) — Single-GPU Real Image Generation -> Multi-Take -> Edit -> Upscale Chain.
//!
//! Verifies with `strassen-media` (zero mocks):
//! - Base image renders Takes 1 & 2 (`--seed 101,102`), both non-blank, Take 1 != Take 2.
//! - Downstream edit referencing `<base.1>` preserves aspect ratio (within 3%) and has
//!   non-zero pixel delta vs `<base.1>` (catches no-op copy bugs).
//! - Downstream upscale referencing `<edit_base.1>` has strictly larger dimensions and non-blank variance.
//! - `cozy inspect base.1 --json` and `cozy compare base.1 edit_base.1 --json` succeed with digests.
//! - When `--verify-graph` is requested, inspects real run telemetry and machine logs for CUDA graph
//!   parity verification evidence and fails closed if absent or mismatched.
use serde_json::{Value, json};

use crate::{
    harness::{
        CozyRunner, HarnessConfig, JourneyError, ScratchProject, random_hex,
        verify_graph_parity_evidence,
    },
    journeys::{require_gpu_machine, resolve_take_details},
    media::{compare_images, verify_image},
};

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
        "base:\n  kind: image\n  {}:\n    instructions: \"A handmade ceramic cobalt-blue coffee mug on a sunlit oak table beside a brass compass, crisp studio photography\"\n    aspect_ratio: \"1:1\"\n    megapixels: 1\n    turbo: true\n",
        config.image_tool
    );
    runner.run_ok_stdin(
        "apply J3 base node",
        &["apply", "-f", "-"],
        &scratch.path,
        &base_yaml,
    )?;
    runner.run_ok(
        "render base takes 1 & 2",
        &[
            "render",
            "base",
            "--on",
            &machine,
            "--seed",
            "101,102",
            "--json",
        ],
        &scratch.path,
    )?;
    let base1 = resolve_take_details(runner, &scratch.path, "base", 1)?;
    let base2 = resolve_take_details(runner, &scratch.path, "base", 2)?;
    let (base1_img, base1_metrics) =
        verify_image(&base1.path, 256, 256, 5.0).map_err(JourneyError::Assertion)?;
    let (base2_img, base2_metrics) =
        verify_image(&base2.path, 256, 256, 5.0).map_err(JourneyError::Assertion)?;
    let takes_delta = compare_images(&base1_img, &base2_img);
    if takes_delta.mae_0_255 < 1.0 {
        return Err(JourneyError::Assertion(format!(
            "base.1 and base.2 with distinct seeds appear identical (MAE {:.3} < 1.0)",
            takes_delta.mae_0_255
        )));
    }

    // 2. Apply and render downstream edit referencing `<base.1>` (now that base.1 exists).
    let edit_yaml = format!(
        "edit_base:\n  kind: image\n  {}:\n    instructions: \"Keep the table and brass compass from <base.1>, replace the cobalt-blue mug with a matte crimson-red ceramic mug\"\n    aspect_ratio: \"1:1\"\n    megapixels: 1\n    turbo: true\n",
        config.edit_tool
    );
    runner.run_ok_stdin(
        "apply J3 edit_base node",
        &["apply", "-f", "-"],
        &scratch.path,
        &edit_yaml,
    )?;
    runner.run_ok(
        "render edit_base",
        &["render", "edit_base", "--on", &machine, "--seed", "202", "--json"],
        &scratch.path,
    )?;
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
    runner.run_ok(
        "render upscale_base",
        &["render", "upscale_base", "--on", &machine, "--json"],
        &scratch.path,
    )?;
    let up1 = resolve_take_details(runner, &scratch.path, "upscale_base", 1)?;
    let (_up_img, up_metrics) = verify_image(
        &up1.path,
        edit_metrics.width + 1,
        edit_metrics.height + 1,
        5.0,
    )
    .map_err(JourneyError::Assertion)?;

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

    scratch.mark_succeeded();
    Ok(json!({
        "machine": machine,
        "verify_graph": graph_parity,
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

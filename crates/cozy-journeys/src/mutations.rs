//! Executable 17-row mutation gate (`xs-278`, Owner Decision 2026-12-18 / D5).
//!
//! Proves deterministically that the REAL validators executed by `cozy-journeys` (`J3`, `J5`,
//! `J6a`, `J6b`, `J7b`, `media.rs`, `harness.rs`, `report.rs` / `cozy-promote.yaml`) catch EVERY
//! ONE of the 17 concrete regression mutations (`M01`–`M17`) before legacy `e2e/` and
//! `release-gate/` suites may be deleted:
//!
//! - Every row runs the EXACT production validator on a valid baseline -> MUST **PASS**.
//! - Then injects the exact regression mutation -> MUST **FAIL** with a specific non-empty
//!   diagnostic explaining the caught regression (`KILLED`).
//! - Zero mocks, zero Python (`xs-273`), pure Rust (`#![forbid(unsafe_code)]`), completes in <2s.
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    process::ExitCode,
    time::Instant,
};

use clap::Args;
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use strassen_media::{Mp4AudioConfig, Mp4StreamWriter, Mp4StreamWriterConfig};

use crate::{
    harness::{
        AsyncDedupFillObservation, CancelPublicationObservation, DurableRenderObservation,
        ExpectedCandidateIdentity, GraphParityPolicy, JourneyError, ObservedPodIdentity,
        validate_async_dedup_fill, validate_cancel_publication_race,
        validate_durable_render_idempotency, validate_graph_parity_evidence,
    },
    journeys::{
        j3_image_chain::{
            InputContractObservation, ReferenceRoleExpectation, ReferenceVisualParity,
            validate_model_input_contract, validate_reference_role_bindings,
        },
        j5_video_edit::{validate_cut_duration_parity, validate_otio_companion},
        j6_gpu_stress::{
            InteractiveRequestTrace, J6bPreemptionObservation, MultiGpuFaultIsolationObservation,
            validate_j6a_vram_suite, validate_j6b_preemption, validate_multigpu_fault_isolation,
            validate_run_vram_telemetry,
        },
        j7_machine_vault_peer::{
            AtomicCoInstallRollbackObservation, HotSwapVerificationInput,
            validate_atomic_coinstall_rollback, validate_hotswap_transition,
        },
    },
    media::{VideoVerifyOptions, verify_mp4},
    report::{PromotionCandidateSpec, Receipt, validate_promotion_receipts},
};

/// Schema identifier for the machine-readable `mutation_gate.json` verdict.
pub const MUTATION_GATE_SCHEMA: &str = "cozy.mutation-gate/1";

/// Expected total rows in the `xs-278` mutation gate.
pub const MUTATION_ROW_COUNT: usize = 17;

/// CLI arguments for `cozy-journeys verify-mutations`.
#[derive(Args, Debug, Clone)]
pub struct VerifyMutationsArgs {
    /// Emit machine-readable JSON verdict (`cozy.mutation-gate/1`) to stdout.
    #[arg(long)]
    pub json: bool,

    /// Optional file path to write the structured `mutation_gate.json` verdict.
    #[arg(long, value_name = "FILE")]
    pub out: Option<PathBuf>,
}

/// Outcome of one mutation row (`M01`–`M17`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MutationCaseResult {
    pub id: String,
    pub name: String,
    pub journey: String,
    pub validator: String,
    pub baseline_passed: bool,
    pub mutation_killed: bool,
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diagnostic: Option<String>,
    pub duration_ms: u64,
}

/// Aggregate verdict across all 17 mutation rows (`mutation_gate.json`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MutationGateReport {
    pub schema: String,
    pub verdict: String,
    pub passed: bool,
    pub total: usize,
    pub baseline_passed: usize,
    pub killed: usize,
    pub survived: usize,
    pub duration_ms: u64,
    pub rows: Vec<MutationCaseResult>,
}

/// Execute `cozy-journeys verify-mutations [--json] [--out <FILE>]`.
pub fn run_verify_mutations(args: &VerifyMutationsArgs) -> ExitCode {
    let report = run_mutation_gate();

    if let Some(out_path) = &args.out {
        if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty())
            && let Err(err) = std::fs::create_dir_all(parent)
        {
            eprintln!(
                "cozy-journeys verify-mutations: failed to create parent dir for {}: {err}",
                out_path.display()
            );
            return ExitCode::FAILURE;
        }
        match serde_json::to_vec_pretty(&report) {
            Ok(bytes) => {
                if let Err(err) = std::fs::write(out_path, bytes) {
                    eprintln!(
                        "cozy-journeys verify-mutations: failed to write {}: {err}",
                        out_path.display()
                    );
                    return ExitCode::FAILURE;
                }
            }
            Err(err) => {
                eprintln!("cozy-journeys verify-mutations: serialization error: {err}");
                return ExitCode::FAILURE;
            }
        }
    }

    if args.json {
        match serde_json::to_string_pretty(&report) {
            Ok(text) => println!("{text}"),
            Err(err) => {
                eprintln!("cozy-journeys verify-mutations: serialization error: {err}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        println!(
            "Cozy xs-278 17-Row Mutation Gate ({}, {:.2}s):",
            report.verdict,
            report.duration_ms as f64 / 1000.0
        );
        for row in &report.rows {
            let base = if row.baseline_passed { "PASS" } else { "FAIL" };
            let detail = row
                .diagnostic
                .as_deref()
                .or(row.baseline_error.as_deref())
                .unwrap_or("<no diagnostic>");
            println!(
                "  {:<3} | base={:<4} | {:<15} | {:>4}ms | {:<48} | {}",
                row.id,
                base,
                row.status,
                row.duration_ms,
                row.name,
                compact_line(detail, 96)
            );
        }
        println!(
            "\nVerdict: {} ({}/{} killed, {} survived, {}/{} baselines passed, {}ms)",
            report.verdict,
            report.killed,
            report.total,
            report.survived,
            report.baseline_passed,
            report.total,
            report.duration_ms
        );
    }

    if report.passed {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

/// Run all 17 mutation checks (`M01`–`M17`) and produce a deterministic [`MutationGateReport`].
pub fn run_mutation_gate() -> MutationGateReport {
    let started = Instant::now();
    let rows = vec![
        eval_m01(),
        eval_m02(),
        eval_m03(),
        eval_m04(),
        eval_m05(),
        eval_m06(),
        eval_m07(),
        eval_m08(),
        eval_m09(),
        eval_m10(),
        eval_m11(),
        eval_m12(),
        eval_m13(),
        eval_m14(),
        eval_m15(),
        eval_m16(),
        eval_m17(),
    ];

    let total = rows.len();
    let baseline_passed = rows.iter().filter(|r| r.baseline_passed).count();
    let killed = rows
        .iter()
        .filter(|r| r.baseline_passed && r.mutation_killed)
        .count();
    let survived = total.saturating_sub(killed);
    let passed = total == MUTATION_ROW_COUNT && killed == MUTATION_ROW_COUNT && survived == 0;

    MutationGateReport {
        schema: MUTATION_GATE_SCHEMA.to_owned(),
        verdict: if passed { "PASS" } else { "FAIL" }.to_owned(),
        passed,
        total,
        baseline_passed,
        killed,
        survived,
        duration_ms: started.elapsed().as_millis() as u64,
        rows,
    }
}

fn eval_case<F>(
    id: &str,
    name: &str,
    journey: &str,
    validator: &str,
    run_fn: F,
) -> MutationCaseResult
where
    F: FnOnce() -> (Result<(), JourneyError>, Vec<(&'static str, Result<(), JourneyError>)>),
{
    let started = Instant::now();
    let (baseline_res, mutated_results) = run_fn();
    let duration_ms = started.elapsed().as_millis() as u64;

    match baseline_res {
        Err(err) => MutationCaseResult {
            id: id.to_owned(),
            name: name.to_owned(),
            journey: journey.to_owned(),
            validator: validator.to_owned(),
            baseline_passed: false,
            mutation_killed: false,
            status: "BASELINE_FAILED".to_owned(),
            baseline_error: Some(err.to_string()),
            diagnostic: None,
            duration_ms,
        },
        Ok(()) => {
            if mutated_results.is_empty() {
                return MutationCaseResult {
                    id: id.to_owned(),
                    name: name.to_owned(),
                    journey: journey.to_owned(),
                    validator: validator.to_owned(),
                    baseline_passed: true,
                    mutation_killed: false,
                    status: "SURVIVED".to_owned(),
                    baseline_error: None,
                    diagnostic: Some("no mutation variants were evaluated".into()),
                    duration_ms,
                };
            }
            let mut survivors = Vec::new();
            let mut diagnostics = Vec::new();
            for (variant, res) in mutated_results {
                match res {
                    Ok(()) => survivors.push(variant),
                    Err(err) => {
                        let msg = err.to_string();
                        if msg.trim().is_empty() {
                            survivors.push(variant);
                        } else {
                            diagnostics.push(format!("[{variant}] {msg}"));
                        }
                    }
                }
            }
            let killed = survivors.is_empty() && !diagnostics.is_empty();
            MutationCaseResult {
                id: id.to_owned(),
                name: name.to_owned(),
                journey: journey.to_owned(),
                validator: validator.to_owned(),
                baseline_passed: true,
                mutation_killed: killed,
                status: if killed { "KILLED" } else { "SURVIVED" }.to_owned(),
                baseline_error: None,
                diagnostic: if killed {
                    Some(diagnostics.join(" | "))
                } else {
                    Some(format!("mutation survived for variant(s): {survivors:?}"))
                },
                duration_ms,
            }
        }
    }
}

fn compact_line(s: &str, max_chars: usize) -> String {
    let flat = s.replace(['\n', '\r'], " ");
    if flat.chars().count() <= max_chars {
        flat
    } else {
        let prefix: String = flat.chars().take(max_chars).collect();
        format!("{prefix}…")
    }
}

// ============================================================================
// M01..M17 Real-Validator Mutation Checks
// ============================================================================

/// M01 — Remove graph replay entirely (`graph_replays == 0` MUST fail J3/J5 validator).
pub fn eval_m01() -> MutationCaseResult {
    eval_case(
        "M01",
        "Remove graph replay entirely",
        "J3/J5",
        "cozy_journeys::harness::validate_graph_parity_evidence",
        || {
            let baseline_run = json!({
                "status": "completed",
                "request": { "tool": "flux.3-klein/image", "input": { "width": 1024, "height": 1024 } },
                "measurements": {
                    "residency": {
                        "graphs": {
                            "dit": { "warmups": 1, "captures": 1, "replays": 7, "eager_runs": 0 }
                        }
                    },
                    "observations": [{
                        "name": "kernel.step_graph",
                        "fields": { "component": "dit", "warmups": 1, "captures": 1, "replays": 7, "eager": 0 }
                    }],
                    "cuda_graph_audit": {
                        "passed": true,
                        "replays_audited": 7,
                        "mismatches": 0,
                        "max_abs_diff": 0.0001,
                        "tolerance": 0.001,
                        "geometry": "1024x1024",
                        "graph_key": "dit:1024x1024"
                    }
                }
            });
            let logs = "INFO invoke dispatch telemetry graph_captures=1 graph_replays=7\nINFO cuda_graph_replay_audit verified audited=7\n";
            let baseline = validate_graph_parity_evidence(
                "pod-blackwell-1",
                &[(1, baseline_run.clone())],
                logs,
                GraphParityPolicy::strict(),
            )
            .map(|_| ());

            // Mutation M01: remove graph replay entirely (`replays == 0`, eager fallback only).
            let mut mutated_run = baseline_run;
            mutated_run["measurements"]["residency"]["graphs"]["dit"]["replays"] = json!(0);
            mutated_run["measurements"]["residency"]["graphs"]["dit"]["eager_runs"] = json!(8);
            mutated_run["measurements"]["observations"][0]["fields"]["replays"] = json!(0);
            mutated_run["measurements"]["observations"][0]["fields"]["eager"] = json!(8);
            mutated_run["measurements"]["cuda_graph_audit"]["replays_audited"] = json!(0);
            let mutated_logs = "INFO invoke dispatch telemetry graph_captures=0 graph_replays=0\nINFO cuda_graph_replay_audit verified audited=0\n";
            let mutated = validate_graph_parity_evidence(
                "pod-blackwell-1",
                &[(1, mutated_run)],
                mutated_logs,
                GraphParityPolicy::strict(),
            )
            .map(|_| ());

            (baseline, vec![("graph_replays=0", mutated)])
        },
    )
}

/// M02 — Change one replay output element (eager-vs-replay parity MUST fail on single-element diff).
pub fn eval_m02() -> MutationCaseResult {
    eval_case(
        "M02",
        "Change one replay output element",
        "J3/J5",
        "cozy_journeys::harness::validate_graph_parity_evidence",
        || {
            let eager: Vec<f32> = (0..64).map(|i| (i as f32 * 0.125).sin()).collect();
            let replay_ok: Vec<f32> = eager.iter().map(|&v| v + 1e-6).collect();
            let mut replay_mut = replay_ok.clone();
            replay_mut[37] += 0.025; // Single element drift far exceeding atol=1e-4!

            let make_run = |replay: &[f32]| {
                json!({
                    "status": "completed",
                    "request": { "tool": "flux.3-klein/image", "input": { "width": 1024, "height": 1024 } },
                    "measurements": {
                        "residency": {
                            "graphs": { "dit": { "captures": 1, "replays": 7 } }
                        },
                        "cuda_graph_audit": {
                            "passed": true,
                            "replays_audited": 7,
                            "mismatches": 0,
                            "atol": 1e-4,
                            "rtol": 1e-4,
                            "eager_output": eager,
                            "replay_output": replay,
                            "geometry": "1024x1024",
                            "graph_key": "dit:1024x1024"
                        }
                    }
                })
            };

            let baseline = validate_graph_parity_evidence(
                "pod-blackwell-1",
                &[(1, make_run(&replay_ok))],
                "",
                GraphParityPolicy::strict(),
            )
            .map(|_| ());

            let mutated = validate_graph_parity_evidence(
                "pod-blackwell-1",
                &[(1, make_run(&replay_mut))],
                "",
                GraphParityPolicy::strict(),
            )
            .map(|_| ());

            (baseline, vec![("single_element_perturbation[37]", mutated)])
        },
    )
}

/// M03 — Replay previous geometry after shape change (`GraphKey` / recapture assertion MUST fail).
pub fn eval_m03() -> MutationCaseResult {
    eval_case(
        "M03",
        "Replay previous geometry after shape change",
        "J3/J5",
        "cozy_journeys::harness::validate_graph_parity_evidence",
        || {
            let run1 = json!({
                "status": "completed",
                "request": { "tool": "flux.3-klein/image", "input": { "width": 1024, "height": 1024 } },
                "measurements": {
                    "residency": { "graphs": { "dit": { "captures": 1, "replays": 7 } } },
                    "cuda_graph_audit": {
                        "passed": true,
                        "replays_audited": 7,
                        "mismatches": 0,
                        "component": "dit",
                        "geometry": "1024x1024",
                        "replayed_geometry": "1024x1024",
                        "graph_key": "dit:1024x1024",
                        "cumulative_captures": 1
                    }
                }
            });
            let run2_ok = json!({
                "status": "completed",
                "request": { "tool": "flux.3-klein/image", "input": { "width": 1280, "height": 768 } },
                "measurements": {
                    "residency": { "graphs": { "dit": { "captures": 1, "replays": 7 } } },
                    "cuda_graph_audit": {
                        "passed": true,
                        "replays_audited": 7,
                        "mismatches": 0,
                        "component": "dit",
                        "geometry": "1280x768",
                        "replayed_geometry": "1280x768",
                        "graph_key": "dit:1280x768",
                        "cumulative_captures": 2
                    }
                }
            });
            let baseline = validate_graph_parity_evidence(
                "pod-blackwell-1",
                &[(1, run1.clone()), (2, run2_ok)],
                "",
                GraphParityPolicy::strict(),
            )
            .map(|_| ());

            // Mutation M03a: shape changed 1024x1024 -> 1280x768, NO recapture (`captures=0`,
            // `cumulative_captures` stuck at 1, replayed previous geometry 1024x1024).
            let run2_stale_geom = json!({
                "status": "completed",
                "request": { "tool": "flux.3-klein/image", "input": { "width": 1280, "height": 768 } },
                "measurements": {
                    "residency": { "graphs": { "dit": { "captures": 0, "replays": 8 } } },
                    "cuda_graph_audit": {
                        "passed": true,
                        "replays_audited": 8,
                        "mismatches": 0,
                        "component": "dit",
                        "geometry": "1280x768",
                        "replayed_geometry": "1024x1024",
                        "graph_key": "dit:1024x1024",
                        "cumulative_captures": 1
                    }
                }
            });
            // Mutation M03b: shape changed without incrementing `graph_captures` even if
            // `replayed_geometry` is omitted.
            let run2_no_recapture = json!({
                "status": "completed",
                "request": { "tool": "flux.3-klein/image", "input": { "width": 1280, "height": 768 } },
                "measurements": {
                    "residency": { "graphs": { "dit": { "captures": 0, "replays": 8 } } },
                    "cuda_graph_audit": {
                        "passed": true,
                        "replays_audited": 8,
                        "mismatches": 0,
                        "component": "dit",
                        "geometry": "1280x768",
                        "graph_key": "dit:1280x768",
                        "cumulative_captures": 1
                    }
                }
            });

            let mut_a = validate_graph_parity_evidence(
                "pod-blackwell-1",
                &[(1, run1.clone()), (2, run2_stale_geom)],
                "",
                GraphParityPolicy::strict(),
            )
            .map(|_| ());
            let mut_b = validate_graph_parity_evidence(
                "pod-blackwell-1",
                &[(1, run1), (2, run2_no_recapture)],
                "",
                GraphParityPolicy::strict(),
            )
            .map(|_| ());

            (
                baseline,
                vec![
                    ("replayed_previous_geometry", mut_a),
                    ("missing_graph_captures_increment", mut_b),
                ],
            )
        },
    )
}

/// M04 — Swap two image references (conditioning / reference-role parity MUST fail).
pub fn eval_m04() -> MutationCaseResult {
    eval_case(
        "M04",
        "Swap two image references",
        "J3",
        "cozy_journeys::journeys::j3_image_chain::validate_reference_role_bindings",
        || {
            let sha_subject = "11".repeat(32);
            let sha_style = "22".repeat(32);
            let expected = vec![
                ReferenceRoleExpectation {
                    role: "edit".into(),
                    expected_sha256: sha_subject.clone(),
                    forbidden_sha256: Some(sha_style.clone()),
                },
                ReferenceRoleExpectation {
                    role: "reference".into(),
                    expected_sha256: sha_style.clone(),
                    forbidden_sha256: Some(sha_subject.clone()),
                },
            ];
            let baseline_run = json!({
                "request": {
                    "input": {
                        "prompt": {
                            "text": "Apply style from <style.1> onto subject <base.1>",
                            "references": [
                                { "key": "base.1", "type": "image", "role": "edit", "file": format!("sha256:{sha_subject}") },
                                { "key": "style.1", "type": "image", "role": "reference", "file": format!("sha256:{sha_style}") }
                            ]
                        }
                    }
                }
            });
            let visual_ok = ReferenceVisualParity {
                assigned_role_mae: 4.5,
                swapped_role_mae: 39.2,
                min_separation_mae: 8.0,
            };
            let baseline =
                validate_reference_role_bindings(&expected, &baseline_run, Some(&visual_ok));

            // Mutation M04a: swap the two reference image bindings (`edit` <-> `reference`).
            let swapped_run = json!({
                "request": {
                    "input": {
                        "prompt": {
                            "text": "Apply style from <style.1> onto subject <base.1>",
                            "references": [
                                { "key": "base.1", "type": "image", "role": "edit", "file": format!("sha256:{sha_style}") },
                                { "key": "style.1", "type": "image", "role": "reference", "file": format!("sha256:{sha_subject}") }
                            ]
                        }
                    }
                }
            });
            // Mutation M04b: bindings look intact in metadata, but output image visually matches
            // the swapped reference order!
            let visual_swapped = ReferenceVisualParity {
                assigned_role_mae: 41.0,
                swapped_role_mae: 5.1,
                min_separation_mae: 8.0,
            };

            let mut_a = validate_reference_role_bindings(&expected, &swapped_run, Some(&visual_ok));
            let mut_b =
                validate_reference_role_bindings(&expected, &baseline_run, Some(&visual_swapped));

            (
                baseline,
                vec![
                    ("swapped_reference_bindings", mut_a),
                    ("swapped_visual_output_parity", mut_b),
                ],
            )
        },
    )
}

/// M05 — Ignore an advertised model input (behavioral / schema validator MUST fail).
pub fn eval_m05() -> MutationCaseResult {
    eval_case(
        "M05",
        "Ignore an advertised model input",
        "J3",
        "cozy_journeys::journeys::j3_image_chain::validate_model_input_contract",
        || {
            let baseline_obs = InputContractObservation {
                tool: "flux.3-klein/image".into(),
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
                effective_a: json!({ "seed": 101, "aspect_ratio": "1:1", "turbo": true }),
                effective_b: json!({ "seed": 102, "aspect_ratio": "1:1", "turbo": true }),
                output_digest_a: "aa".repeat(32),
                output_digest_b: "bb".repeat(32),
                output_mae: Some(26.4),
                unknown_input_name: "nonexistent_mutation_probe_field".into(),
                unknown_input_rejected: true,
            };
            let baseline = validate_model_input_contract(&baseline_obs);

            // Mutation M05a: advertised input dropped / ignored in runtime effective params.
            let mut ignored_param = baseline_obs.clone();
            ignored_param.effective_b = json!({ "aspect_ratio": "1:1", "turbo": true });
            let mut_a = validate_model_input_contract(&ignored_param);

            // Mutation M05b: advertised input accepted into metadata, but ignored behaviorally
            // (identical output digest & 0 pixel delta).
            let mut ignored_behavior = baseline_obs.clone();
            ignored_behavior.output_digest_b = ignored_behavior.output_digest_a.clone();
            ignored_behavior.output_mae = Some(0.0);
            let mut_b = validate_model_input_contract(&ignored_behavior);

            // Mutation M05c: unknown/unadvertised input silently accepted instead of rejected.
            let mut silent_unknown = baseline_obs;
            silent_unknown.unknown_input_rejected = false;
            let mut_c = validate_model_input_contract(&silent_unknown);

            (
                baseline,
                vec![
                    ("dropped_advertised_input", mut_a),
                    ("behaviorally_ignored_input", mut_b),
                    ("silently_accepted_unknown_input", mut_c),
                ],
            )
        },
    )
}

/// M06 — Exceed VRAM limit briefly (peak/transient VRAM monitor MUST fail even on brief spike).
pub fn eval_m06() -> MutationCaseResult {
    eval_case(
        "M06",
        "Exceed VRAM limit briefly",
        "J6a",
        "cozy_journeys::journeys::j6_gpu_stress::validate_run_vram_telemetry",
        || {
            const CAP_6_GIB: u64 = 6 * 1024 * 1024 * 1024;
            let steady_bytes: u64 = 5 * 1024 * 1024 * 1024 + 256 * 1024 * 1024;
            let live_after_bytes: u64 = 3 * 1024 * 1024 * 1024;

            let baseline_run = json!({
                "status": "completed",
                "execution_ms": 1820,
                "memo": { "memoized": false },
                "measurements": {
                    "memory": {
                        "driver": [{ "gpu": 0, "peak_bytes": steady_bytes }],
                        "samples": [
                            { "t_ms": 200, "used_bytes": 4_200_000_000u64 },
                            { "t_ms": 900, "used_bytes": steady_bytes },
                            { "t_ms": 1700, "used_bytes": live_after_bytes }
                        ],
                        "stats": { "working_allocator": { "ooms": 0 }, "swallowed_ooms": 0 }
                    }
                }
            });

            let base_tel = validate_run_vram_telemetry(&baseline_run, "1", "capped_dit.1", CAP_6_GIB);
            let baseline = base_tel.and_then(|t| {
                validate_j6a_vram_suite(&[t], Some(live_after_bytes), "INFO clean run\n", CAP_6_GIB, "6GiB")
                    .map(|_| ())
            });

            // Mutation M06: brief transient mid-step VRAM spike of 6 GiB + 128 MiB while steady
            // post-run NVML settles back to 3 GiB (well below 6 GiB).
            let mut spiked_run = baseline_run;
            spiked_run["measurements"]["memory"]["samples"][1]["used_bytes"] =
                json!(CAP_6_GIB + 128 * 1024 * 1024);
            let mut_a = validate_run_vram_telemetry(&spiked_run, "1", "capped_dit.1", CAP_6_GIB)
                .and_then(|t| {
                    validate_j6a_vram_suite(&[t], Some(live_after_bytes), "", CAP_6_GIB, "6GiB")
                        .map(|_| ())
                });

            (baseline, vec![("transient_vram_spike_above_cap", mut_a)])
        },
    )
}

/// M07 — Disable interactive priority (J6b validator MUST fail if priority not elevated or long job not paused).
pub fn eval_m07() -> MutationCaseResult {
    eval_case(
        "M07",
        "Disable interactive priority",
        "J6b",
        "cozy_journeys::journeys::j6_gpu_stress::validate_j6b_preemption",
        || {
            let baseline_obs = sample_j6b_baseline();
            let baseline = validate_j6b_preemption(&baseline_obs);

            // Mutation M07a: interactive priority downgraded to background.
            let mut disabled_prio = baseline_obs.clone();
            for req in &mut disabled_prio.interactive_requests {
                req.effective_priority = "background".into();
            }
            let mut_a = validate_j6b_preemption(&disabled_prio);

            // Mutation M07b: interactive label set, but single-GPU background job was NEVER paused.
            let mut no_pause = baseline_obs.clone();
            no_pause.bg_job_paused_or_preempted = false;
            no_pause.bg_job_released = false;
            no_pause.bg_job_resumed = false;
            no_pause.preemption_events = 0;
            let mut_b = validate_j6b_preemption(&no_pause);

            // Mutation M07c (`cr-497`): saturated 2-GPU gang failed to yield/pause for interactive LLM.
            let mut gang_not_yielded = baseline_obs;
            gang_not_yielded.gpu_count = 2;
            gang_not_yielded.bg_gpu_width = 2;
            gang_not_yielded.bg_job_paused_or_preempted = false;
            gang_not_yielded.bg_job_released = false;
            gang_not_yielded.bg_job_resumed = false;
            gang_not_yielded.preemption_events = 0;
            let mut_c = validate_j6b_preemption(&gang_not_yielded);

            (
                baseline,
                vec![
                    ("effective_priority_downgraded", mut_a),
                    ("background_job_not_paused", mut_b),
                    ("saturated_multi_gpu_gang_not_preempted", mut_c),
                ],
            )
        },
    )
}

/// M08 — Schedule interactive request on another idle machine (J6b placement assertion MUST fail).
pub fn eval_m08() -> MutationCaseResult {
    eval_case(
        "M08",
        "Schedule interactive request on another idle machine",
        "J6b",
        "cozy_journeys::journeys::j6_gpu_stress::validate_j6b_preemption",
        || {
            let baseline_obs = sample_j6b_baseline();
            let baseline = validate_j6b_preemption(&baseline_obs);

            // Mutation M08: interactive request #2 silently spilled onto another idle machine.
            let mut wrong_machine = baseline_obs;
            wrong_machine.interactive_requests[1].executed_machine = "idle-machine-2".into();
            let mutated = validate_j6b_preemption(&wrong_machine);

            (baseline, vec![("routed_to_idle_machine", mutated)])
        },
    )
}

fn sample_j6b_baseline() -> J6bPreemptionObservation {
    J6bPreemptionObservation {
        target_machine: "pod-blackwell-contended".into(),
        gpu_count: 1,
        bg_gpu_width: 1,
        bg_job_id: "run-j6b-bg-1".into(),
        interactive_burst_started_utc: Some("2026-12-19T12:00:00Z".into()),
        bg_denoise_step_before_burst: 3,
        bg_job_paused_or_preempted: true,
        bg_job_released: true,
        bg_job_resumed: true,
        preemption_events: 3,
        interactive_sla_ms: 30_000,
        interactive_burst_ms: 1_850,
        interactive_requests: vec![
            InteractiveRequestTrace {
                label: "route #1".into(),
                executed_machine: "pod-blackwell-contended".into(),
                requested_priority: "interactive".into(),
                effective_priority: "interactive".into(),
                latency_ms: 610,
                routed_model: Some("flux.3-klein/image".into()),
            },
            InteractiveRequestTrace {
                label: "route #2".into(),
                executed_machine: "pod-blackwell-contended".into(),
                requested_priority: "interactive".into(),
                effective_priority: "interactive".into(),
                latency_ms: 640,
                routed_model: Some("qwen-image-2/image".into()),
            },
            InteractiveRequestTrace {
                label: "route #3".into(),
                executed_machine: "pod-blackwell-contended".into(),
                requested_priority: "interactive".into(),
                effective_priority: "interactive".into(),
                latency_ms: 600,
                routed_model: Some("flux.3-klein/image".into()),
            },
        ],
    }
}

/// M09 — Terminate a nonzero NCCL rank (affected gang aborts cleanly while disjoint healthy job survives).
pub fn eval_m09() -> MutationCaseResult {
    eval_case(
        "M09",
        "Terminate a nonzero NCCL rank",
        "J6b",
        "cozy_journeys::journeys::j6_gpu_stress::validate_multigpu_fault_isolation",
        || {
            let baseline_obs = MultiGpuFaultIsolationObservation {
                affected_gang_id: "gang-video-a".into(),
                affected_gpus: vec![0, 1],
                terminated_rank: 1,
                affected_gang_aborted: true,
                affected_gang_status: "aborted".into(),
                abort_nccl_sent_to_affected_survivors: true,
                zombie_ranks_remaining: 0,
                affected_gang_resumed_after_fault: false,
                failed_generation: 1,
                recovered_generation: Some(2),
                disjoint_job_id: "job-image-b".into(),
                disjoint_gpus: vec![2],
                disjoint_job_survived: true,
                disjoint_job_status: "completed".into(),
                abort_nccl_sent_to_disjoint: false,
            };
            let baseline = validate_multigpu_fault_isolation(&baseline_obs);

            // Mutation M09a: affected gang fails to abort / leaks zombie rank 0.
            let mut hung_gang = baseline_obs.clone();
            hung_gang.affected_gang_aborted = false;
            hung_gang.affected_gang_status = "hung".into();
            hung_gang.abort_nccl_sent_to_affected_survivors = false;
            hung_gang.zombie_ranks_remaining = 1;
            let mut_a = validate_multigpu_fault_isolation(&hung_gang);

            // Mutation M09b: fault blasts disjoint healthy worker/job on GPU 2.
            let mut collateral_kill = baseline_obs;
            collateral_kill.abort_nccl_sent_to_disjoint = true;
            collateral_kill.disjoint_job_survived = false;
            collateral_kill.disjoint_job_status = "aborted".into();
            let mut_b = validate_multigpu_fault_isolation(&collateral_kill);

            (
                baseline,
                vec![
                    ("affected_gang_hung_zombie_rank", mut_a),
                    ("disjoint_healthy_job_killed", mut_b),
                ],
            )
        },
    )
}

/// M10 — Corrupt an asynchronous deduplicated fill (fence / tensor parity MUST fail before generation).
pub fn eval_m10() -> MutationCaseResult {
    eval_case(
        "M10",
        "Corrupt an asynchronous deduplicated fill",
        "J3/J6a",
        "cozy_journeys::harness::validate_async_dedup_fill",
        || {
            let payload: Vec<u8> = (0..4096usize)
                .map(|i| ((i.wrapping_mul(31) ^ (i >> 3)) & 0xFF) as u8)
                .collect();
            let expected_sha = hex::encode(Sha256::digest(&payload));

            let baseline_obs = AsyncDedupFillObservation {
                chunk_id: "dit.block0.qkv.fp8".into(),
                expected_content_sha256: expected_sha.clone(),
                observed_content_sha256: None,
                filled_bytes: Some(payload.clone()),
                fence_completed_before_launch: true,
                fill_error: None,
                dedup_consumers: 2,
                downstream_launched_before_fence: false,
            };
            let baseline = validate_async_dedup_fill(&baseline_obs);

            // Mutation M10a: flip a single byte in the deduplicated async fill buffer.
            let mut corrupted_payload = payload;
            corrupted_payload[1337] ^= 0xFF;
            let mut corrupted = baseline_obs.clone();
            corrupted.filled_bytes = Some(corrupted_payload);
            let mut_a = validate_async_dedup_fill(&corrupted);

            // Mutation M10b: bypass async fill fence before downstream launch.
            let mut unfenced = baseline_obs;
            unfenced.fence_completed_before_launch = false;
            unfenced.downstream_launched_before_fence = true;
            let mut_b = validate_async_dedup_fill(&unfenced);

            (
                baseline,
                vec![
                    ("corrupted_dedup_chunk_byte", mut_a),
                    ("bypassed_async_fill_fence", mut_b),
                ],
            )
        },
    )
}

/// M11 — Remove final video frames or audio (REAL `media::verify_mp4` MUST fail on truncated/black
/// final frames or missing/silent audio).
pub fn eval_m11() -> MutationCaseResult {
    eval_case(
        "M11",
        "Remove final video frames or audio",
        "J5",
        "cozy_journeys::media::verify_mp4",
        || {
            let tmp = match tempfile::Builder::new().prefix("_mut_m11_").tempdir() {
                Ok(d) => d,
                Err(e) => return (Err(JourneyError::Io(e)), vec![]),
            };
            let opts = VideoVerifyOptions {
                min_frames: 24,
                expected_frames: Some((24, 1)),
                require_motion: true,
                require_non_silent_audio: true,
            };

            let good_mp4 = tmp.path().join("good.mp4");
            let truncated_mp4 = tmp.path().join("truncated.mp4");
            let black_tail_mp4 = tmp.path().join("black_tail.mp4");
            let no_audio_mp4 = tmp.path().join("no_audio.mp4");
            let silent_audio_mp4 = tmp.path().join("silent_audio.mp4");

            // Encode and verify baseline + all 4 real MP4 mutations concurrently so the entire
            // 17-row gate finishes well under the <2s budget while running real `verify_mp4`.
            std::thread::scope(|s| {
                let h_base = s.spawn(|| {
                    write_test_mp4(&good_mp4, 24, 0, Some(true))?;
                    let m = verify_mp4(&good_mp4, opts).map_err(JourneyError::Assertion)?;
                    validate_cut_duration_parity(&m, 24, 24.0, 0.15)
                });
                let h_trunc = s.spawn(|| {
                    write_test_mp4(&truncated_mp4, 16, 0, Some(true))?;
                    let m = verify_mp4(&truncated_mp4, opts).map_err(JourneyError::Assertion)?;
                    validate_cut_duration_parity(&m, 24, 24.0, 0.15)
                });
                let h_black = s.spawn(|| {
                    write_test_mp4(&black_tail_mp4, 24, 4, Some(true))?;
                    verify_mp4(&black_tail_mp4, opts)
                        .map_err(JourneyError::Assertion)
                        .map(|_| ())
                });
                let h_no_audio = s.spawn(|| {
                    write_test_mp4(&no_audio_mp4, 24, 0, None)?;
                    verify_mp4(&no_audio_mp4, opts)
                        .map_err(JourneyError::Assertion)
                        .map(|_| ())
                });
                let h_silent = s.spawn(|| {
                    write_test_mp4(&silent_audio_mp4, 24, 0, Some(false))?;
                    verify_mp4(&silent_audio_mp4, opts)
                        .map_err(JourneyError::Assertion)
                        .map(|_| ())
                });

                let join_res = |h: std::thread::ScopedJoinHandle<'_, Result<(), JourneyError>>| {
                    h.join()
                        .unwrap_or_else(|_| Err(JourneyError::Assertion("m11 worker panicked".into())))
                };

                (
                    join_res(h_base),
                    vec![
                        ("truncated_final_frames", join_res(h_trunc)),
                        ("black_final_frames", join_res(h_black)),
                        ("missing_audio_stream", join_res(h_no_audio)),
                        ("silent_audio_stream", join_res(h_silent)),
                    ],
                )
            })
        },
    )
}

/// Write a tiny real BT.709 H.264/AAC MP4 (`32x32 @ 24fps`, `preset=ultrafast`) using
/// `strassen_media::Mp4StreamWriter`.
/// - `black_tail_frames`: last N frames filled with solid black (`0u8`).
/// - `audio_mode`: `None` = no audio track; `Some(true)` = 440Hz stereo tone; `Some(false)` = silent PCM.
fn write_test_mp4(
    path: &Path,
    frame_count: usize,
    black_tail_frames: usize,
    audio_mode: Option<bool>,
) -> Result<(), JourneyError> {
    let width = 32u32;
    let height = 32u32;
    let fps = 24u32;
    let mut cfg = Mp4StreamWriterConfig::new(path, width, height);
    cfg.fps = fps;
    cfg.preset = "ultrafast".into();
    cfg.crf = 23;
    cfg.audio = audio_mode.map(|_| Mp4AudioConfig::default());

    let mut writer = Mp4StreamWriter::start(cfg)
        .map_err(|e| JourneyError::Assertion(format!("Mp4StreamWriter::start failed: {e}")))?;

    let frame_bytes = (width as usize) * (height as usize) * 3;
    let mut chunk = Vec::with_capacity(frame_bytes * frame_count);
    let black_start = frame_count.saturating_sub(black_tail_frames);
    for f in 0..frame_count {
        if f >= black_start {
            chunk.extend(std::iter::repeat_n(0u8, frame_bytes));
            continue;
        }
        let shift = (f * 5) as u32;
        for y in 0..height {
            for x in 0..width {
                let checker = (((x + shift) / 4) ^ ((y + shift / 2) / 4)) & 1;
                let base = if checker == 0 { 220u8 } else { 32u8 };
                let r = base.wrapping_add(((x + shift) * 5) as u8);
                let g = base.wrapping_sub(((y + shift) * 3) as u8);
                let b = (((x ^ y) + shift) * 7) as u8;
                chunk.push(r);
                chunk.push(g);
                chunk.push(b);
            }
        }
    }
    writer
        .push_rgb8_chunk(&chunk, frame_count)
        .map_err(|e| JourneyError::Assertion(format!("push_rgb8_chunk failed: {e}")))?;

    if let Some(audible) = audio_mode {
        let sample_rate = Mp4AudioConfig::default().sample_rate as usize;
        let samples = (sample_rate * frame_count) / (fps as usize);
        let mut left = vec![0.0_f32; samples];
        let mut right = vec![0.0_f32; samples];
        if audible {
            for i in 0..samples {
                let t = i as f32 / sample_rate as f32;
                left[i] = 0.25 * (2.0 * std::f32::consts::PI * 440.0 * t).sin();
                right[i] = 0.25 * (2.0 * std::f32::consts::PI * 554.37 * t).sin();
            }
        }
        writer
            .push_audio_stereo_f32(&left, &right)
            .map_err(|e| JourneyError::Assertion(format!("push_audio_stereo_f32 failed: {e}")))?;
    }

    writer
        .finish()
        .map_err(|e| JourneyError::Assertion(format!("Mp4StreamWriter::finish failed: {e}")))?;
    Ok(())
}

/// M12 — Remove OTIO companion (`validate_otio_companion` MUST fail when `.otio` is absent or unparseable).
pub fn eval_m12() -> MutationCaseResult {
    eval_case(
        "M12",
        "Remove OTIO companion",
        "J5",
        "cozy_journeys::journeys::j5_video_edit::validate_otio_companion",
        || {
            let tmp = match tempfile::Builder::new().prefix("_mut_m12_").tempdir() {
                Ok(d) => d,
                Err(e) => return (Err(JourneyError::Io(e)), vec![]),
            };
            let otio_path = tmp.path().join("cut.otio");
            let valid_otio = json!({
                "OTIO_SCHEMA": "Timeline.1",
                "name": "cut",
                "metadata": { "cozy": { "cut": "cut.mp4", "fps": 24.0 } },
                "global_start_time": { "OTIO_SCHEMA": "RationalTime.1", "rate": 24.0, "value": 0.0 },
                "tracks": {
                    "OTIO_SCHEMA": "Stack.1",
                    "name": "tracks",
                    "children": [
                        { "OTIO_SCHEMA": "Track.1", "name": "Video", "kind": "Video", "children": [] },
                        { "OTIO_SCHEMA": "Track.1", "name": "Audio", "kind": "Audio", "children": [] }
                    ]
                }
            });
            if let Err(e) = std::fs::write(
                &otio_path,
                serde_json::to_vec_pretty(&valid_otio).unwrap_or_default(),
            ) {
                return (Err(JourneyError::Io(e)), vec![]);
            }
            let candidates = [otio_path.clone()];
            let baseline = validate_otio_companion(&candidates).map(|_| ());

            // Mutation M12a: remove companion `.otio` file completely.
            let _ = std::fs::remove_file(&otio_path);
            let mut_a = validate_otio_companion(&candidates).map(|_| ());

            // Mutation M12b: write unparseable corrupt `.otio`.
            let _ = std::fs::write(&otio_path, "{corrupted-otio-json");
            let mut_b = validate_otio_companion(&candidates).map(|_| ());

            (
                baseline,
                vec![("absent_otio_file", mut_a), ("unparseable_otio_json", mut_b)],
            )
        },
    )
}

/// M13 — Omit hot-swap operation (J7b validator MUST fail if pod did not transition to candidate).
pub fn eval_m13() -> MutationCaseResult {
    eval_case(
        "M13",
        "Omit hot-swap operation",
        "J7b",
        "cozy_journeys::journeys::j7_machine_vault_peer::validate_hotswap_transition",
        || {
            let before = ObservedPodIdentity {
                pod_name: "pod-blackwell-1".into(),
                state: "ready".into(),
                engine_version: Some("0.28.0".into()),
                git_sha: Some("1111111111111111111111111111111111111111".into()),
                engine_sha256: Some("1".repeat(64)),
                executor_sha256: Some("1".repeat(64)),
                strassen_sha256: Some("2".repeat(64)),
                sidecar_sha256: Some("2".repeat(64)),
                sidecar_schema_hash: Some("oldschema0000001".into()),
                sidecar_abi_version: Some(2),
                ..ObservedPodIdentity::default()
            };
            let expected = ExpectedCandidateIdentity {
                engine_version: Some("0.29.0-rc1".into()),
                git_sha: Some("a4ef781846000000000000000000000000000000".into()),
                engine_binary_sha256: Some("a".repeat(64)),
                sidecar_sha256: Some("b".repeat(64)),
                sidecar_schema_hash: Some("newschema9999999".into()),
                sidecar_abi_version: Some(2),
                ..ExpectedCandidateIdentity::default()
            };
            let after_ok = ObservedPodIdentity {
                pod_name: "pod-blackwell-1".into(),
                state: "ready".into(),
                engine_version: expected.engine_version.clone(),
                git_sha: expected.git_sha.clone(),
                engine_sha256: expected.engine_binary_sha256.clone(),
                executor_sha256: expected.engine_binary_sha256.clone(),
                strassen_sha256: expected.sidecar_sha256.clone(),
                sidecar_sha256: expected.sidecar_sha256.clone(),
                sidecar_schema_hash: expected.sidecar_schema_hash.clone(),
                sidecar_abi_version: Some(2),
                ..ObservedPodIdentity::default()
            };

            let baseline = validate_hotswap_transition(&HotSwapVerificationInput {
                before: before.clone(),
                after: after_ok,
                expected: expected.clone(),
                swap_executed: true,
                require_digest_match: true,
            })
            .map(|_| ());

            // Mutation M13a: hot-swap operation omitted (`swap_executed=false`, pod stays at old version).
            let mut_a = validate_hotswap_transition(&HotSwapVerificationInput {
                before: before.clone(),
                after: before.clone(),
                expected: expected.clone(),
                swap_executed: false,
                require_digest_match: true,
            })
            .map(|_| ());

            // Mutation M13b: update command returned 0, but pod stayed on old digest/version/schema!
            let mut_b = validate_hotswap_transition(&HotSwapVerificationInput {
                before: before.clone(),
                after: before,
                expected,
                swap_executed: true,
                require_digest_match: true,
            })
            .map(|_| ());

            (
                baseline,
                vec![
                    ("swap_operation_omitted", mut_a),
                    ("noop_swap_stale_pod_identity", mut_b),
                ],
            )
        },
    )
}

/// M14 — Restart after accepting a render (durable render-action validator MUST assert exactly 1 take).
pub fn eval_m14() -> MutationCaseResult {
    eval_case(
        "M14",
        "Restart after accepting a render",
        "J3/J6b",
        "cozy_journeys::harness::validate_durable_render_idempotency",
        || {
            let baseline_obs = DurableRenderObservation {
                action_id: "render_act_m14".into(),
                node_name: "shot".into(),
                resolved_run_ids: vec!["run-001".into(), "run-001".into()],
                final_run_status: "completed".into(),
                board_nodes_doc: json!({
                    "nodes": {
                        "shot": {
                            "takes": [
                                { "number": 1, "run": 1, "run_id": "run-001", "state": "ready", "sha256": "c".repeat(64) }
                            ]
                        }
                    }
                }),
                baseline_take_numbers: vec![],
            };
            let baseline = validate_durable_render_idempotency(&baseline_obs);

            // Mutation M14a: restart after acceptance spawns a duplicate run and 2 takes!
            let mut dup_run_and_take = baseline_obs.clone();
            dup_run_and_take.resolved_run_ids = vec!["run-001".into(), "run-002".into()];
            dup_run_and_take.board_nodes_doc = json!({
                "nodes": {
                    "shot": {
                        "takes": [
                            { "number": 1, "run": 1, "run_id": "run-001", "state": "ready", "sha256": "c".repeat(64) },
                            { "number": 2, "run": 2, "run_id": "run-002", "state": "ready", "sha256": "d".repeat(64) }
                        ]
                    }
                }
            });
            let mut_a = validate_durable_render_idempotency(&dup_run_and_take);

            // Mutation M14b: single run ID reported, but duplicate take materialized after restart!
            let mut dup_take_only = baseline_obs;
            dup_take_only.board_nodes_doc = json!({
                "nodes": {
                    "shot": {
                        "takes": [
                            { "number": 1, "run": 1, "run_id": "run-001", "state": "ready", "sha256": "c".repeat(64) },
                            { "number": 2, "run": 1, "run_id": "run-001", "state": "ready", "sha256": "c".repeat(64) }
                        ]
                    }
                }
            });
            let mut_b = validate_durable_render_idempotency(&dup_take_only);

            (
                baseline,
                vec![
                    ("duplicate_run_and_take_after_restart", mut_a),
                    ("duplicate_take_published_after_restart", mut_b),
                ],
            )
        },
    )
}

/// M15 — Cancel during output publication (zero cancelled takes may appear on project/board).
pub fn eval_m15() -> MutationCaseResult {
    eval_case(
        "M15",
        "Cancel during output publication",
        "J3/J6b",
        "cozy_journeys::harness::validate_cancel_publication_race",
        || {
            let baseline_obs = CancelPublicationObservation {
                node_name: "hero".into(),
                canceled_run_id: "run-cancel-4".into(),
                canceled_run_number: Some(4),
                final_run_status: "canceled".into(),
                board_nodes_doc: json!({
                    "nodes": {
                        "hero": {
                            "takes": [
                                { "number": 1, "run": 1, "run_id": "run-prior-1", "state": "ready", "sha256": "e".repeat(64) }
                            ]
                        }
                    }
                }),
                baseline_take_numbers: vec![1],
            };
            let baseline = validate_cancel_publication_race(&baseline_obs);

            // Mutation M15a: cancel raced with publication and leaked take #2 from the cancelled run!
            let mut leaked_take = baseline_obs.clone();
            leaked_take.board_nodes_doc = json!({
                "nodes": {
                    "hero": {
                        "takes": [
                            { "number": 1, "run": 1, "run_id": "run-prior-1", "state": "ready", "sha256": "e".repeat(64) },
                            { "number": 2, "run": 4, "run_id": "run-cancel-4", "state": "ready", "sha256": "f".repeat(64) }
                        ]
                    }
                }
            });
            let mut_a = validate_cancel_publication_race(&leaked_take);

            // Mutation M15b: cancel race committed terminal status `completed` instead of `canceled`.
            let mut committed_success = baseline_obs;
            committed_success.final_run_status = "completed".into();
            let mut_b = validate_cancel_publication_race(&committed_success);

            (
                baseline,
                vec![
                    ("leaked_cancelled_take_on_board", mut_a),
                    ("cancel_committed_completed", mut_b),
                ],
            )
        },
    )
}

/// M16 — Lose second kernel during installation (atomic co-install / rollback preserves intact
/// previous installation on disk and keeps it operational).
pub fn eval_m16() -> MutationCaseResult {
    eval_case(
        "M16",
        "Lose second kernel during installation",
        "J7b",
        "cozy_journeys::journeys::j7_machine_vault_peer::validate_atomic_coinstall_rollback",
        || {
            let tmp = match tempfile::Builder::new().prefix("_mut_m16_").tempdir() {
                Ok(d) => d,
                Err(e) => return (Err(JourneyError::Io(e)), vec![]),
            };
            let k1_prev = b"strassen_kernel_1_v028_intact_payload";
            let k2_prev = b"strassen_kernel_2_v028_intact_payload";
            let k1_sha = hex::encode(Sha256::digest(k1_prev));
            let k2_sha = hex::encode(Sha256::digest(k2_prev));

            let active_dir = tmp.path().join("active");
            if let Err(e) = std::fs::create_dir_all(&active_dir)
                .and_then(|()| std::fs::write(active_dir.join("libstrassen_core.so"), k1_prev))
                .and_then(|()| std::fs::write(active_dir.join("libstrassen_attn.so"), k2_prev))
            {
                return (Err(JourneyError::Io(e)), vec![]);
            }

            let mut prev_kernels = BTreeMap::new();
            prev_kernels.insert("libstrassen_core.so".into(), k1_sha.clone());
            prev_kernels.insert("libstrassen_attn.so".into(), k2_sha.clone());

            let baseline_obs = AtomicCoInstallRollbackObservation {
                machine: "pod-blackwell-1".into(),
                previous_version: "0.28.0".into(),
                previous_schema_hash: "schema_v028_abcd".into(),
                previous_kernels: prev_kernels.clone(),
                candidate_version: "0.29.0-rc1".into(),
                failed_kernel_index: 2,
                failed_kernel_error: Some("sha256 mismatch downloading libstrassen_attn.so".into()),
                update_reported_success: false,
                rolled_back: true,
                active_state: "ready".into(),
                active_version: "0.28.0".into(),
                active_schema_hash: "schema_v028_abcd".into(),
                active_kernels: prev_kernels,
                active_install_dir: Some(active_dir.clone()),
                post_rollback_smoke_passed: true,
            };
            let baseline = validate_atomic_coinstall_rollback(&baseline_obs);

            // Mutation M16a: non-atomic install overwrote kernel #1 on disk and lost kernel #2
            // when the 2nd kernel failed!
            let partial_dir = tmp.path().join("partial");
            let k1_cand = b"strassen_kernel_1_v029_half_installed";
            let k1_cand_sha = hex::encode(Sha256::digest(k1_cand));
            let _ = std::fs::create_dir_all(&partial_dir)
                .and_then(|()| std::fs::write(partial_dir.join("libstrassen_core.so"), k1_cand));
            let mut partial_active = BTreeMap::new();
            partial_active.insert("libstrassen_core.so".into(), k1_cand_sha);

            let mut non_atomic = baseline_obs.clone();
            non_atomic.rolled_back = false;
            non_atomic.active_kernels = partial_active;
            non_atomic.active_install_dir = Some(partial_dir);
            non_atomic.post_rollback_smoke_passed = false;
            let mut_a = validate_atomic_coinstall_rollback(&non_atomic);

            // Mutation M16b: rollback claimed `rolled_back=true`, but kernel #1 file on disk was
            // still partially overwritten!
            let _ = std::fs::write(active_dir.join("libstrassen_core.so"), k1_cand);
            let mut_b = validate_atomic_coinstall_rollback(&baseline_obs);

            (
                baseline,
                vec![
                    ("non_atomic_lost_second_kernel", mut_a),
                    ("on_disk_first_kernel_corrupted", mut_b),
                ],
            )
        },
    )
}

/// M17 — Supply results from a different release candidate (`cozy-promote.yaml` receipt rules).
pub fn eval_m17() -> MutationCaseResult {
    eval_case(
        "M17",
        "Supply results from a different release candidate",
        "cozy-promote",
        "cozy_journeys::report::validate_promotion_receipts",
        || {
            let source_sha = "a4ef781846deadbeef0000000000000000000002";
            let cand_bin_sha = "9".repeat(64);
            let kernel_pin = "pins_rc2_fedcba98";
            let spec = PromotionCandidateSpec::canonical(
                "v0.29.0-rc2",
                source_sha,
                cand_bin_sha.clone(),
                Some(kernel_pin.into()),
            );

            let cpu_cli = Receipt {
                schema: "cozy.journey-receipt/1".into(),
                verdict: "PASS".into(),
                version: "0.29.0-rc2".into(),
                started_utc: "20261219T050000Z".into(),
                git_sha: source_sha.into(),
                tested_binary_sha256: cand_bin_sha.clone(),
                sidecar_schema_hash: Some(kernel_pin.into()),
                kernel_schema_hash: Some(kernel_pin.into()),
                kernel_input_hash: None,
                pod_name: None,
                pod_engine_version: None,
                pod_git_sha: None,
                pod_engine_sha256: None,
                pod_executor_sha256: None,
                pod_sidecar_sha256: None,
                pod_sidecar_schema_hash: None,
                pod_sidecar_abi_version: None,
                pod_candidate_verified: None,
                scope: "cpu".into(),
                filtered: false,
                completed_cells: vec!["J1".into(), "J2".into(), "J7a".into()],
            };
            let cpu_ui = Receipt {
                completed_cells: vec!["UI-1".into(), "UI-2".into(), "UI-5".into()],
                ..cpu_cli.clone()
            };
            let gpu_cli = Receipt {
                pod_name: Some("pod-blackwell-1".into()),
                pod_engine_version: Some("0.29.0-rc2".into()),
                pod_git_sha: Some(source_sha.into()),
                pod_engine_sha256: Some(cand_bin_sha.clone()),
                pod_executor_sha256: Some(cand_bin_sha),
                pod_sidecar_schema_hash: Some(kernel_pin.into()),
                pod_sidecar_abi_version: Some(2),
                pod_candidate_verified: Some(true),
                scope: "gpu".into(),
                completed_cells: vec![
                    "J3".into(),
                    "J4".into(),
                    "J5".into(),
                    "J6a".into(),
                    "J6b".into(),
                    "J7b".into(),
                ],
                ..cpu_cli.clone()
            };
            let gpu_ui = Receipt {
                completed_cells: vec!["UI-3".into(), "UI-4".into()],
                ..gpu_cli.clone()
            };

            let good_receipts = vec![cpu_cli, cpu_ui, gpu_cli, gpu_ui];
            let baseline = validate_promotion_receipts(&spec, &good_receipts).map(|_| ());

            // M17a: different RC binary SHA-256 (results from RC-1 supplied for RC-2!).
            let mut wrong_bin = good_receipts.clone();
            wrong_bin[2].tested_binary_sha256 = "1".repeat(64);
            let mut_a = validate_promotion_receipts(&spec, &wrong_bin).map(|_| ());

            // M17b: mismatched kernel_pins_digest.
            let mut wrong_pins = good_receipts.clone();
            wrong_pins[2].pod_sidecar_schema_hash = Some("pins_rc1_00000000".into());
            let mut_b = validate_promotion_receipts(&spec, &wrong_pins).map(|_| ());

            // M17c: mismatched source_sha (`git_sha`).
            let mut wrong_sha = good_receipts.clone();
            wrong_sha[0].git_sha = "0000000000000000000000000000000000000001".into();
            let mut_c = validate_promotion_receipts(&spec, &wrong_sha).map(|_| ());

            // M17d: filtered run (`filtered == true`).
            let mut filtered_run = good_receipts.clone();
            filtered_run[2].filtered = true;
            let mut_d = validate_promotion_receipts(&spec, &filtered_run).map(|_| ());

            // M17e: missing required cell (`J6b` dropped).
            let mut missing_cell = good_receipts;
            missing_cell[2].completed_cells.retain(|c| c != "J6b");
            let mut_e = validate_promotion_receipts(&spec, &missing_cell).map(|_| ());

            (
                baseline,
                vec![
                    ("candidate_binary_sha256_mismatch", mut_a),
                    ("kernel_pins_digest_mismatch", mut_b),
                    ("source_sha_mismatch", mut_c),
                    ("filtered_run_true", mut_d),
                    ("missing_required_cell_J6b", mut_e),
                ],
            )
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_killed(res: MutationCaseResult) {
        assert!(
            res.baseline_passed,
            "{} baseline MUST pass, got error: {:?}",
            res.id, res.baseline_error
        );
        assert!(
            res.mutation_killed,
            "{} mutation MUST be killed, got status={} diagnostic={:?}",
            res.id, res.status, res.diagnostic
        );
        assert_eq!(res.status, "KILLED", "{} status", res.id);
        assert!(
            res.diagnostic.as_deref().is_some_and(|d| !d.trim().is_empty()),
            "{} must emit non-empty diagnostic",
            res.id
        );
    }

    #[test]
    fn m01_remove_graph_replay_entirely() {
        assert_killed(eval_m01());
    }

    #[test]
    fn m02_change_one_replay_output_element() {
        assert_killed(eval_m02());
    }

    #[test]
    fn m03_replay_previous_geometry_after_shape_change() {
        assert_killed(eval_m03());
    }

    #[test]
    fn m04_swap_two_image_references() {
        assert_killed(eval_m04());
    }

    #[test]
    fn m05_ignore_advertised_model_input() {
        assert_killed(eval_m05());
    }

    #[test]
    fn m06_exceed_vram_limit_briefly() {
        assert_killed(eval_m06());
    }

    #[test]
    fn m07_disable_interactive_priority() {
        assert_killed(eval_m07());
    }

    #[test]
    fn m08_schedule_interactive_on_another_idle_machine() {
        assert_killed(eval_m08());
    }

    #[test]
    fn m09_terminate_nonzero_nccl_rank() {
        assert_killed(eval_m09());
    }

    #[test]
    fn m10_corrupt_async_deduplicated_fill() {
        assert_killed(eval_m10());
    }

    #[test]
    fn m11_remove_final_video_frames_or_audio() {
        assert_killed(eval_m11());
    }

    #[test]
    fn m12_remove_otio_companion() {
        assert_killed(eval_m12());
    }

    #[test]
    fn m13_omit_hotswap_operation() {
        assert_killed(eval_m13());
    }

    #[test]
    fn m14_restart_after_accepting_render() {
        assert_killed(eval_m14());
    }

    #[test]
    fn m15_cancel_during_output_publication() {
        assert_killed(eval_m15());
    }

    #[test]
    fn m16_lose_second_kernel_during_installation() {
        assert_killed(eval_m16());
    }

    #[test]
    fn m17_supply_results_from_different_release_candidate() {
        assert_killed(eval_m17());
    }

    #[test]
    fn full_17_row_mutation_gate_kills_all_17() {
        let report = run_mutation_gate();
        assert_eq!(report.schema, MUTATION_GATE_SCHEMA);
        assert_eq!(report.total, 17);
        assert_eq!(report.baseline_passed, 17);
        assert_eq!(report.killed, 17);
        assert_eq!(report.survived, 0);
        assert!(report.passed, "expected 17/17 killed, got: {report:#?}");
        assert_eq!(report.verdict, "PASS");
        let ids: Vec<&str> = report.rows.iter().map(|r| r.id.as_str()).collect();
        assert_eq!(
            ids,
            vec![
                "M01", "M02", "M03", "M04", "M05", "M06", "M07", "M08", "M09", "M10", "M11",
                "M12", "M13", "M14", "M15", "M16", "M17",
            ]
        );
    }
}

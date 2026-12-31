//! Registry and dispatcher for all real end-to-end Cozy CLI journeys (J1–J11).
pub mod j1_vault;
pub mod j2_authoring;
pub mod j3_image_chain;
pub mod j4_llm_routing;
pub mod j5_video_edit;
pub mod j6_gpu_stress;
pub mod j7_machine_vault_peer;
pub mod j8_rental_disk;
pub mod j9_rental_restarts;
pub mod j10_kept_projects;
pub mod j11_as_before;

use std::{
    path::{Path, PathBuf},
    time::Instant,
};

use serde_json::{Value, json};

use crate::{
    Scope,
    harness::{
        CozyEnv, CozyRunner, HarnessConfig, IsolatedHome, JourneyError,
        install_and_verify_candidate_on_pod, utc_stamp,
    },
    report::{JourneyReport, SuiteSummary},
};

/// Identifiers for all CLI journeys in `xs-275`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum JourneyId {
    J1,
    J2,
    J3,
    J4,
    J5,
    J6a,
    J6b,
    J7a,
    J7b,
    J8,
    J9,
    J10,
    J11,
}

impl JourneyId {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::J1 => "J1",
            Self::J2 => "J2",
            Self::J3 => "J3",
            Self::J4 => "J4",
            Self::J5 => "J5",
            Self::J6a => "J6a",
            Self::J6b => "J6b",
            Self::J7a => "J7a",
            Self::J7b => "J7b",
            Self::J8 => "J8",
            Self::J9 => "J9",
            Self::J10 => "J10",
            Self::J11 => "J11",
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Self::J1 => "Encrypted Project Lifecycle & Vault Recovery",
            Self::J2 => "AI-Agent & Human Canvas Authoring, DAG & Offline Plan",
            Self::J3 => "Single-GPU Generation -> Edit -> Upscale Chain",
            Self::J4 => "Interactive LLM/VLM, cozy/auto Routing & Prompt Enhancement",
            Self::J5 => "Real Video Generation, Inspection & cozy/edit Timeline Cut",
            Self::J6a => "Hard 6 GiB VRAM Cap Never-OOM Streaming Through VAE Decode",
            Self::J6b => "Background Video Render Preempted by Concurrent Interactive LLM",
            Self::J7a => "Machine Lifecycle & Two-Calcifer Zero-Knowledge VaultPeer Sync",
            Self::J7b => "Machine Hot-Swap & Post-Swap Real GPU Verification",
            Self::J8 => "A Rental's Disk Holds Nothing of an Encrypted Project",
            Self::J9 => "A Run Waits for Its Rental",
            Self::J10 => "A Rental Keeps Projects That Only They Open",
            Self::J11 => "An Ordinary Project on One's Own Computer Is as Before",
        }
    }

    pub fn tier(self) -> &'static str {
        match self {
            Self::J1 | Self::J2 | Self::J7a | Self::J8 | Self::J9 | Self::J10 | Self::J11 => "cpu",
            Self::J3 | Self::J4 | Self::J5 | Self::J6a | Self::J6b | Self::J7b => "gpu",
        }
    }

    pub fn for_scope(scope: Scope) -> Vec<Self> {
        match scope {
            Scope::Cpu => vec![Self::J1, Self::J2, Self::J7a, Self::J8, Self::J9],
            Scope::Gpu => vec![Self::J3, Self::J4, Self::J5, Self::J6a, Self::J6b, Self::J7b],
            Scope::All => vec![
                Self::J1,
                Self::J2,
                Self::J3,
                Self::J4,
                Self::J5,
                Self::J6a,
                Self::J6b,
                Self::J7a,
                Self::J7b,
                Self::J8,
                Self::J9,
            ],
        }
    }
}

/// Parse user-specified `--journey` tokens (`J1`, `J6`, `J6a`, `J7`, `J7a`, etc.).
pub fn parse_journey_list(tokens: &[String]) -> Result<Vec<JourneyId>, String> {
    let mut out = Vec::new();
    for raw in tokens {
        let norm = raw.trim().to_ascii_uppercase();
        if norm.is_empty() {
            continue;
        }
        let expanded: &[JourneyId] = match norm.as_str() {
            "J1" => &[JourneyId::J1],
            "J2" => &[JourneyId::J2],
            "J3" => &[JourneyId::J3],
            "J4" => &[JourneyId::J4],
            "J5" => &[JourneyId::J5],
            "J6" => &[JourneyId::J6a, JourneyId::J6b],
            "J6A" => &[JourneyId::J6a],
            "J6B" => &[JourneyId::J6b],
            "J7" => &[JourneyId::J7a, JourneyId::J7b],
            "J7A" => &[JourneyId::J7a],
            "J7B" => &[JourneyId::J7b],
            "J8" => &[JourneyId::J8],
            "J9" => &[JourneyId::J9],
            "J10" => &[JourneyId::J10],
            "J11" => &[JourneyId::J11],
            _ => {
                return Err(format!(
                    "unknown journey {raw:?}; expected one of J1, J2, J3, J4, J5, J6, J6a, J6b, J7, J7a, J7b, J8, J9, J10, J11"
                ));
            }
        };
        for &id in expanded {
            if !out.contains(&id) {
                out.push(id);
            }
        }
    }
    if out.is_empty() {
        return Err("no journeys selected".into());
    }
    Ok(out)
}

/// Run all selected journeys sequentially, returning an aggregate `SuiteSummary`.
pub async fn run_suite(config: &HarnessConfig, selected: &[JourneyId]) -> SuiteSummary {
    let suite_started = Instant::now();
    let started_utc = utc_stamp();

    // If `--isolated-home` is requested (e.g. GitHub Actions CPU runner), start one shared
    // ephemeral Calcifer instance for the suite and stop it on Drop.
    let isolated_home = if config.isolated_home {
        match IsolatedHome::start(&config.cozy_bin) {
            Ok(home) => Some(home),
            Err(err) => {
                return SuiteSummary {
                    verdict: "FAIL".into(),
                    version: ::api::version().to_owned(),
                    started_utc,
                    duration_ms: suite_started.elapsed().as_millis() as u64,
                    total: selected.len(),
                    passed: 0,
                    failed: selected.len(),
                    pod_verification: None,
                    journeys: selected
                        .iter()
                        .map(|id| JourneyReport {
                            id: id.as_str().into(),
                            title: id.title().into(),
                            tier: id.tier().into(),
                            passed: false,
                            duration_ms: 0,
                            error: Some(format!("isolated Calcifer failed to start: {err}")),
                            metrics: json!({}),
                            steps: vec![],
                        })
                        .collect(),
                };
            }
        }
    } else {
        None
    };

    let base_env = match &isolated_home {
        Some(home) => home.env(),
        None => CozyEnv::from_config(config, None),
    };

    // Before running any journeys on a rented/remote pod, install the built candidate via
    // `cozy machine update <pod> --engine ... [--strassen ...]` and verify exact engine_version,
    // git SHA, binary digest, and SIDECAR_SCHEMA_HASH (xs-277).
    let pod_verification = if config.candidate_engine.is_some() || config.candidate_sidecar.is_some()
    {
        let preflight_runner = CozyRunner::new(base_env.clone());
        match install_and_verify_candidate_on_pod(config, &preflight_runner) {
            Ok(verified) => {
                if let Some(ref v) = verified {
                    println!(
                        "==> Verified candidate on pod `{}`: version={}, commit={}, schema_hash={}",
                        v.pod_name,
                        v.engine_version.as_deref().unwrap_or("unknown"),
                        v.git_sha.as_deref().unwrap_or("unknown"),
                        v.sidecar_schema_hash.as_deref().unwrap_or("unreported"),
                    );
                }
                verified
            }
            Err(err) => {
                let steps = preflight_runner.take_steps();
                drop(isolated_home);
                return SuiteSummary {
                    verdict: "FAIL".into(),
                    version: ::api::version().to_owned(),
                    started_utc,
                    duration_ms: suite_started.elapsed().as_millis() as u64,
                    total: selected.len(),
                    passed: 0,
                    failed: selected.len(),
                    pod_verification: None,
                    journeys: selected
                        .iter()
                        .enumerate()
                        .map(|(idx, id)| JourneyReport {
                            id: id.as_str().into(),
                            title: id.title().into(),
                            tier: id.tier().into(),
                            passed: false,
                            duration_ms: 0,
                            error: Some(format!("candidate install/verification failed: {err}")),
                            metrics: json!({}),
                            steps: if idx == 0 { steps.clone() } else { vec![] },
                        })
                        .collect(),
                };
            }
        }
    } else {
        None
    };

    let mut reports = Vec::with_capacity(selected.len());
    for &id in selected {
        println!("==> Running {} [{}]: {}", id.as_str(), id.tier(), id.title());
        let started = Instant::now();
        let runner = CozyRunner::new(base_env.clone());
        let outcome = dispatch_journey(id, config, &runner).await;
        let duration_ms = started.elapsed().as_millis() as u64;
        let steps = runner.take_steps();
        let (passed, error, metrics) = match outcome {
            Ok(metrics) => (true, None, metrics),
            Err(err) => (false, Some(err.to_string()), json!({})),
        };
        let status = if passed { "PASS" } else { "FAIL" };
        println!(
            "<== {} {}: {} ({:.2}s, {} steps)",
            id.as_str(),
            status,
            error.as_deref().unwrap_or("ok"),
            duration_ms as f64 / 1000.0,
            steps.len()
        );
        reports.push(JourneyReport {
            id: id.as_str().into(),
            title: id.title().into(),
            tier: id.tier().into(),
            passed,
            duration_ms,
            error,
            metrics,
            steps,
        });
    }

    drop(isolated_home);

    let passed = reports.iter().filter(|r| r.passed).count();
    let failed = reports.len() - passed;
    SuiteSummary {
        verdict: if failed == 0 { "PASS" } else { "FAIL" }.into(),
        version: ::api::version().to_owned(),
        started_utc,
        duration_ms: suite_started.elapsed().as_millis() as u64,
        total: reports.len(),
        passed,
        failed,
        pod_verification,
        journeys: reports,
    }
}

async fn dispatch_journey(
    id: JourneyId,
    config: &HarnessConfig,
    runner: &CozyRunner,
) -> Result<Value, JourneyError> {
    match id {
        JourneyId::J1 => j1_vault::run(config, runner).await,
        JourneyId::J2 => j2_authoring::run(config, runner).await,
        JourneyId::J3 => j3_image_chain::run(config, runner).await,
        JourneyId::J4 => j4_llm_routing::run(config, runner).await,
        JourneyId::J5 => j5_video_edit::run(config, runner).await,
        JourneyId::J6a => j6_gpu_stress::run_j6a(config, runner).await,
        JourneyId::J6b => j6_gpu_stress::run_j6b(config, runner).await,
        JourneyId::J7a => j7_machine_vault_peer::run_j7a(config, runner).await,
        JourneyId::J7b => j7_machine_vault_peer::run_j7b(config, runner).await,
        JourneyId::J8 => j8_rental_disk::run(config, runner).await,
        JourneyId::J9 => j9_rental_restarts::run(config, runner).await,
        JourneyId::J10 => j10_kept_projects::run(config, runner).await,
        JourneyId::J11 => j11_as_before::run(config, runner).await,
    }
}

/// Helper shared across GPU journeys to resolve the target machine (`--on` or `"local"`).
pub(crate) fn require_gpu_machine(config: &HarnessConfig) -> String {
    config
        .machine
        .clone()
        .unwrap_or_else(|| "local".to_owned())
}

/// Resolved local file path plus structured take metadata for a rendered or imported take.
#[derive(Clone, Debug)]
pub(crate) struct ResolvedTake {
    pub path: PathBuf,
    pub sha256: String,
    pub run_number: Option<u64>,
    pub view_root: PathBuf,
    pub take: Value,
}

/// Extract a take's local file path, digest, run number, vault view root, and full metadata
/// from `cozy get <node>.<take> --full --json`.
pub(crate) fn resolve_take_details(
    runner: &CozyRunner,
    project_dir: &Path,
    node_name: &str,
    take_number: u32,
) -> Result<ResolvedTake, JourneyError> {
    let take_ref = format!("{node_name}.{take_number}");
    let doc = runner.run_json(
        &format!("get {take_ref} full"),
        &["get", &take_ref, "--full", "--json"],
        project_dir,
    )?;
    let node = doc
        .get("nodes")
        .and_then(|n| n.get(node_name))
        .ok_or_else(|| JourneyError::Assertion(format!("missing node {node_name} in get output")))?;
    let takes = node
        .get("takes")
        .and_then(Value::as_array)
        .ok_or_else(|| JourneyError::Assertion(format!("missing takes array for {node_name}")))?;
    let take = takes
        .iter()
        .find(|t| t.get("number").and_then(Value::as_u64) == Some(u64::from(take_number)))
        .ok_or_else(|| JourneyError::Assertion(format!("take {take_ref} not found")))?
        .clone();
    let sha256 = take
        .get("sha256")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let run_number = take.get("run").and_then(Value::as_u64);
    let rel_file = take
        .get("file")
        .and_then(Value::as_str)
        .ok_or_else(|| JourneyError::Assertion(format!("take {take_ref} has no `file` field")))?;

    // Check mounted view first (encrypted projects), then project directory directly.
    let vault = runner.run_json(
        "vault status for take file",
        &["vault", "status", "--json"],
        project_dir,
    )?;
    let view_root = vault
        .get("view")
        .and_then(Value::as_str)
        .map(PathBuf::from)
        .unwrap_or_else(|| project_dir.to_path_buf());
    let candidate = view_root.join(rel_file);
    if candidate.is_file() {
        return Ok(ResolvedTake {
            path: candidate,
            sha256,
            run_number,
            view_root,
            take,
        });
    }
    let direct = project_dir.join(rel_file);
    if direct.is_file() {
        return Ok(ResolvedTake {
            path: direct,
            sha256,
            run_number,
            view_root,
            take,
        });
    }
    // Fallback: export the take's run outputs into a temporary directory via `cozy run show -o`.
    if let Some(run_num) = run_number {
        let export_dir = project_dir
            .parent()
            .unwrap_or(project_dir)
            .join(format!(
                "_export_{node_name}_{take_number}_{}",
                crate::harness::random_hex(3)
            ));
        std::fs::create_dir_all(&export_dir)?;
        let run_str = run_num.to_string();
        runner.run_ok(
            &format!("export run {run_num}"),
            &["run", "show", &run_str, "-o", &export_dir.to_string_lossy()],
            project_dir,
        )?;
        for entry in std::fs::read_dir(&export_dir)?.flatten() {
            if entry.path().is_file() {
                return Ok(ResolvedTake {
                    path: entry.path(),
                    sha256,
                    run_number,
                    view_root,
                    take,
                });
            }
        }
    }
    Err(JourneyError::Assertion(format!(
        "could not locate local media file for {take_ref} (rel={rel_file}, root={})",
        view_root.display()
    )))
}

/// The run's record in what `cozy run --json` prints last: the event that ends it holds it, and a detached run prints it alone.
pub(crate) fn run_record(printed: &Value) -> &Value {
    printed
        .get("run")
        .filter(|run| run.is_object())
        .unwrap_or(printed)
}

/// Fetch a full settled run record (`cozy run show <id> --full --json`) including `request`,
/// `measurements`, and `report`.
pub(crate) fn fetch_run_full(
    runner: &CozyRunner,
    project_dir: &Path,
    run_ref: &str,
) -> Result<Value, JourneyError> {
    runner.run_json(
        &format!("run show {run_ref} --full"),
        &["run", "show", run_ref, "--full", "--json"],
        project_dir,
    )
}

//! J7 (`cpu` + `gpu`) — Machine Lifecycle, Hot-Swap & Zero-Knowledge `VaultPeer` Sync.
//!
//! - **J7a (`cpu`):**
//!   1. `cozy machine ls --json` (+ `show local` / `logs local` when available).
//!   2. Two-Calcifer isolated `VaultPeer` zero-knowledge sync:
//!      - Starts two isolated Calcifer homes (`peer_a` & `peer_b`, ephemeral loopback ports,
//!        never setting `COZY_HOME`).
//!      - `peer_b`: `cozy machine share --tier vault --json` -> single-use pairing token.
//!      - `peer_a`: `cozy machine join --token-file <tok> --name peer_b --json`.
//!      - `peer_a`: creates encrypted `_journey_zk_src` with unique canary text node and runs
//!        `cozy vault sync peer_b --json`.
//!      - Scans `peer_b`'s entire home directory on disk and asserts **ZERO plaintext occurrences**
//!        of the canary anywhere on `peer_b`!
//!      - `peer_a`: runs `cozy vault clone peer_b <vault_id> <dest> --passphrase-file <pass> --json`
//!        and verifies identical node content & SHA-256 digest!
//! - **J7b (`gpu`):**
//!   - Runs `cozy machine show` + `logs`, hot-swaps via `cozy machine update <machine>` when
//!     `--swap-engine` or `--swap-strassen` is provided, verifies `ready`, and executes an
//!     immediate post-swap real GPU render verified via `strassen-media`.
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::{
    harness::{
        CozyRunner, HarnessConfig, IsolatedHome, JourneyError, ScratchProject, random_hex,
        scan_dir_for_plaintext,
    },
    journeys::{require_gpu_machine, resolve_take_file},
    media::verify_image,
};

pub async fn run_j7a(config: &HarnessConfig, runner: &CozyRunner) -> Result<Value, JourneyError> {
    let cwd = std::env::temp_dir();

    // 1. Machine lifecycle commands on the primary Calcifer.
    let listed = runner.run_json("machine ls", &["machine", "ls", "--json"], &cwd)?;
    let machines = listed
        .get("machines")
        .and_then(Value::as_array)
        .ok_or_else(|| JourneyError::Assertion(format!("machine ls missing machines array: {listed}")))?;
    let has_local = machines
        .iter()
        .any(|m| m.get("name").and_then(Value::as_str) == Some("local"));
    if has_local {
        let _ = runner.run_raw("machine show local", &["machine", "show", "local", "--json"], &cwd)?;
        let _ = runner.run_raw("machine logs local", &["machine", "logs", "local", "--lines", "20"], &cwd)?;
    }

    // 2. Two-Calcifer zero-knowledge VaultPeer sync & clone.
    let peer_a = IsolatedHome::start(&config.cozy_bin, false)?;
    let peer_b = IsolatedHome::start_with_config(
        &config.cozy_bin,
        false,
        Some("[machine]\nvault_enabled = true\n"),
    )?;
    let runner_a = CozyRunner::new(peer_a.env());
    let runner_b = CozyRunner::new(peer_b.env());

    let shared = runner_b.run_json(
        "peer_b: machine share --tier vault",
        &["machine", "share", "--tier", "vault", "--ttl", "300", "--json"],
        peer_b.path(),
    )?;
    let token = shared
        .get("token")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| JourneyError::Assertion(format!("machine share missing token: {shared}")))?;
    let token_file = peer_a.path().join("peer_b_token.txt");
    std::fs::write(&token_file, token)?;

    let joined = runner_a.run_json(
        "peer_a: machine join peer-b",
        &[
            "machine",
            "join",
            "--token-file",
            &token_file.to_string_lossy(),
            "--name",
            "peer-b",
            "--json",
        ],
        peer_a.path(),
    )?;
    if joined.get("name").and_then(Value::as_str) != Some("peer-b") {
        return Err(JourneyError::Assertion(format!(
            "unexpected join response: {joined}"
        )));
    }

    let mut src_proj = ScratchProject::allocate("j7a_zk_src", peer_a.env(), config.keep_on_failure)?;
    let mut clone_proj = ScratchProject::allocate("j7a_zk_clone", peer_a.env(), config.keep_on_failure)?;
    let pass_text = format!("cozy-j7a-zk-{}", random_hex(8));
    let pass_file = src_proj.write_support_file("pass.txt", &pass_text)?;
    let clone_pass_file = clone_proj.write_support_file("pass.txt", &pass_text)?;
    let canary = format!("COZY_VAULT_PEER_ZERO_KNOWLEDGE_CANARY_{}", random_hex(10));

    runner_a.run_json(
        "peer_a: create encrypted source project",
        &[
            "new",
            &src_proj.path.to_string_lossy(),
            "--passphrase-file",
            &pass_file.to_string_lossy(),
            "--no-open",
            "--json",
        ],
        &src_proj.support_dir,
    )?;

    let node_yaml = format!(
        "zk_note:\n  kind: text\n  text: \"{canary}\"\n"
    );
    runner_a.run_ok_stdin(
        "peer_a: apply canary node",
        &["apply", "-f", "-"],
        &src_proj.path,
        &node_yaml,
    )?;
    let src_nodes = runner_a.run_json(
        "peer_a: get source nodes",
        &["get", "--all", "--json"],
        &src_proj.path,
    )?;

    // Sync encrypted CRDT deltas + blobs to peer-b.
    let synced = runner_a.run_json(
        "peer_a: vault sync peer-b",
        &["vault", "sync", "peer-b", "--json"],
        &src_proj.path,
    )?;
    let vault_id = synced
        .get("vault_id")
        .and_then(Value::as_str)
        .filter(|s| s.len() == 64)
        .ok_or_else(|| JourneyError::Assertion(format!("vault sync missing 64-hex vault_id: {synced}")))?
        .to_owned();

    // Verify ZERO plaintext canary bytes anywhere on peer-b's storage!
    let leaked = scan_dir_for_plaintext(peer_b.path(), canary.as_bytes())?;
    if !leaked.is_empty() {
        return Err(JourneyError::Assertion(format!(
            "ZERO-KNOWLEDGE VIOLATION: peer-b holds plaintext canary in {leaked:?}"
        )));
    }

    // Remove the original local project (lock + delete via RAII Drop) before restoring from peer-b,
    // exercising true disaster-recovery clone without triggering `vault_project_copy`.
    src_proj.mark_succeeded();
    drop(src_proj);

    // Clone back from peer-b into a fresh scratch directory and verify exact content + digest parity.
    runner_a.run_json(
        "peer_a: vault clone from peer-b",
        &[
            "vault",
            "clone",
            "peer-b",
            &vault_id,
            &clone_proj.path.to_string_lossy(),
            "--passphrase-file",
            &clone_pass_file.to_string_lossy(),
            "--json",
        ],
        &clone_proj.support_dir,
    )?;
    let cloned_nodes = runner_a.run_json(
        "peer_a: get cloned nodes",
        &["get", "--all", "--json"],
        &clone_proj.path,
    )?;

    let src_text = src_nodes
        .pointer("/nodes/zk_note/text")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let cloned_text = cloned_nodes
        .pointer("/nodes/zk_note/text")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if src_text != canary || cloned_text != canary {
        return Err(JourneyError::Assertion(format!(
            "vault clone content mismatch: src={src_text:?}, cloned={cloned_text:?}"
        )));
    }
    let src_digest = hex::encode(Sha256::digest(src_text.as_bytes()));
    let cloned_digest = hex::encode(Sha256::digest(cloned_text.as_bytes()));
    if src_digest != cloned_digest {
        return Err(JourneyError::Assertion("SHA-256 digest mismatch after vault clone".into()));
    }

    clone_proj.mark_succeeded();
    drop(clone_proj);
    drop(peer_a);
    drop(peer_b);

    Ok(json!({
        "machines_listed": machines.len(),
        "vault_id": vault_id,
        "peer_b_plaintext_leaks": 0,
        "cloned_sha256": cloned_digest,
    }))
}

pub async fn run_j7b(config: &HarnessConfig, runner: &CozyRunner) -> Result<Value, JourneyError> {
    let machine = require_gpu_machine(config);
    let mut scratch = ScratchProject::allocate("j7b_hotswap", runner.env().clone(), config.keep_on_failure)?;
    let proj_str = scratch.path.to_string_lossy().into_owned();
    let pass = scratch.write_support_file("pass.txt", &format!("cozy-j7b-{}", random_hex(8)))?;

    runner.run_json(
        "create encrypted project for J7b",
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

    let before = runner.run_json(
        "machine show before swap",
        &["machine", "show", &machine, "--json"],
        &scratch.path,
    )?;
    let _ = runner.run_raw(
        "machine logs before swap",
        &["machine", "logs", &machine, "--lines", "30"],
        &scratch.path,
    )?;

    let mut swapped = false;
    if config.swap_engine.is_some() || config.swap_strassen.is_some() {
        let mut args: Vec<String> = vec!["machine".into(), "update".into(), machine.clone()];
        if let Some(eng) = &config.swap_engine {
            args.push("--engine".into());
            args.push(eng.clone());
        }
        if let Some(strassen) = &config.swap_strassen {
            args.push("--strassen".into());
            args.push(strassen.clone());
        }
        let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
        runner.run_ok("hot-swap machine update", &arg_refs, &scratch.path)?;
        swapped = true;
    }

    let after = runner.run_json(
        "machine show after swap",
        &["machine", "show", &machine, "--json"],
        &scratch.path,
    )?;
    if after.get("state").and_then(Value::as_str) != Some("ready") {
        return Err(JourneyError::Assertion(format!(
            "machine {machine} is not ready after swap: {after}"
        )));
    }

    // Immediate post-swap real GPU render smoke check.
    let smoke_yaml = format!(
        "post_swap:\n  kind: image\n  {}:\n    instructions: \"A brushed titanium pocket watch resting on dark slate, clean macro studio lighting\"\n    aspect_ratio: \"1:1\"\n    megapixels: 1\n    turbo: true\n    seed: 707\n",
        config.image_tool
    );
    runner.run_ok_stdin(
        "apply J7b post-swap node",
        &["apply", "-f", "-"],
        &scratch.path,
        &smoke_yaml,
    )?;
    runner.run_ok(
        "render post_swap take",
        &["render", "post_swap", "--on", &machine, "--json"],
        &scratch.path,
    )?;
    let (img_path, img_sha) = resolve_take_file(runner, &scratch.path, "post_swap", 1)?;
    let (_, metrics) = verify_image(&img_path, 256, 256, 5.0).map_err(JourneyError::Assertion)?;

    scratch.mark_succeeded();
    Ok(json!({
        "machine": machine,
        "swapped": swapped,
        "state_before": before.get("state"),
        "state_after": after.get("state"),
        "post_swap_sha256": img_sha,
        "post_swap_image": metrics,
    }))
}

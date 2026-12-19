//! J7 (`cpu` + `gpu`) — Machine Lifecycle, Hot-Swap & Zero-Knowledge `VaultPeer` Sync.
//!
//! - **J7a (`cpu`):**
//!   1. `cozy machine ls --json` (+ `show local` / `logs local` when available).
//!   2. Two-Calcifer isolated `VaultPeer` zero-knowledge sync:
//!      - Starts two isolated Calcifer homes (`peer_a` & `peer_b`, ephemeral loopback ports,
//!        never setting `COZY_HOME`).
//!      - `peer_b`: `cozy machine share --tier vault --json` -> single-use pairing token.
//!      - `peer_a`: `cozy machine join --token-file <tok> --name peer-b --json`.
//!      - `peer_a`: creates encrypted `_journey_zk_src` with BOTH a unique canary text node AND
//!        a real imported binary PNG media take (`zk_media.1`), then runs `cozy vault sync peer-b --json`.
//!      - Scans `peer_b`'s entire home directory on disk and asserts **ZERO plaintext canary OR
//!        raw binary media leaks** anywhere on `peer_b`!
//!      - Removes the original local project, runs `cozy vault clone peer-b <vault_id> <dest> --passphrase-file <pass> --json`,
//!        and verifies exact **SHA-256 parity of the YAML, take metadata, AND binary media blob**!
//! - **J7b (`gpu`):**
//!   - Requires `--swap-engine` and/or `--swap-strassen` (NEVER passes with `swapped=false`),
//!     records worker versions/digests before & after `cozy machine update`, verifies `ready`,
//!     and executes an immediate post-swap real GPU render verified via `strassen-media`.
use std::path::Path;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::{
    harness::{
        CozyRunner, HarnessConfig, IsolatedHome, JourneyError, ScratchProject, random_hex,
        scan_dir_for_plaintext,
    },
    journeys::{require_gpu_machine, resolve_take_details},
    media::verify_image,
};

pub async fn run_j7a(config: &HarnessConfig, runner: &CozyRunner) -> Result<Value, JourneyError> {
    let cwd = std::env::temp_dir();

    // 1. Machine lifecycle commands on the primary Calcifer.
    let listed = runner.run_json("machine ls", &["machine", "ls", "--json"], &cwd)?;
    let machines = listed
        .get("machines")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            JourneyError::Assertion(format!("machine ls missing machines array: {listed}"))
        })?;
    let has_local = machines
        .iter()
        .any(|m| m.get("name").and_then(Value::as_str) == Some("local"));
    if has_local {
        let _ = runner.run_raw("machine show local", &["machine", "show", "local", "--json"], &cwd)?;
        let _ = runner.run_raw(
            "machine logs local",
            &["machine", "logs", "local", "--lines", "20"],
            &cwd,
        )?;
    }

    // 2. Two-Calcifer zero-knowledge VaultPeer sync & clone (YAML + take metadata + binary media blob).
    let peer_a = IsolatedHome::start(&config.cozy_bin)?;
    let peer_b = IsolatedHome::start_with_config(
        &config.cozy_bin,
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
        .ok_or_else(|| {
            JourneyError::Assertion(format!("machine share missing token: {shared}"))
        })?;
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
    let mut clone_proj =
        ScratchProject::allocate("j7a_zk_clone", peer_a.env(), config.keep_on_failure)?;
    let pass_text = format!("cozy-j7a-zk-{}", random_hex(8));
    let pass_file = src_proj.write_support_file("pass.txt", &pass_text)?;
    let clone_pass_file = clone_proj.write_support_file("pass.txt", &pass_text)?;
    let canary = format!("COZY_VAULT_PEER_ZERO_KNOWLEDGE_CANARY_{}", random_hex(10));

    // Create a unique non-blank 64x64 binary PNG media asset outside the project directory.
    let (png_bytes, media_canary_slice) = build_unique_test_png()?;
    let original_png_sha256 = hex::encode(Sha256::digest(&png_bytes));
    let src_png_path = src_proj.support_dir.join("zk_media.png");
    std::fs::write(&src_png_path, &png_bytes)?;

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

    let nodes_yaml = format!(
        "zk_note:\n  kind: text\n  text: \"{canary}\"\nzk_media:\n  kind: image\n  takes:\n    - file: \"{}\"\n",
        src_png_path.display()
    );
    runner_a.run_ok_stdin(
        "peer_a: apply canary text node and binary media take",
        &["apply", "-f", "-"],
        &src_proj.path,
        &nodes_yaml,
    )?;

    // Capture source YAML, take metadata, and raw binary media blob SHA-256 before sync.
    let src_yaml_rec = runner_a.run_ok(
        "peer_a: read source YAML",
        &["get", "zk_note", "zk_media"],
        &src_proj.path,
    )?;
    let src_yaml_canonical = canonicalize_vault_yaml(&src_yaml_rec.stdout);
    let src_yaml_sha256 = hex::encode(Sha256::digest(src_yaml_canonical.as_bytes()));
    let src_nodes = runner_a.run_json(
        "peer_a: get source nodes full",
        &["get", "--all", "--full", "--json"],
        &src_proj.path,
    )?;
    let src_take = resolve_take_details(&runner_a, &src_proj.path, "zk_media", 1)?;
    let (_, src_img_metrics) =
        verify_image(&src_take.path, 64, 64, 5.0).map_err(JourneyError::Assertion)?;
    let src_blob_bytes = std::fs::read(&src_take.path)?;
    let src_blob_sha256 = hex::encode(Sha256::digest(&src_blob_bytes));
    if src_blob_sha256 != original_png_sha256 {
        return Err(JourneyError::Assertion(format!(
            "imported zk_media.1 blob SHA-256 mismatch: imported={src_blob_sha256} != original={original_png_sha256}"
        )));
    }
    let src_take_meta_sha256 = canonical_take_meta_sha256(&src_take.take)?;

    // Sync encrypted CRDT deltas + encrypted media blobs to peer-b.
    let synced = runner_a.run_json(
        "peer_a: vault sync peer-b",
        &["vault", "sync", "peer-b", "--json"],
        &src_proj.path,
    )?;
    let vault_id = synced
        .get("vault_id")
        .and_then(Value::as_str)
        .filter(|s| s.len() == 64)
        .ok_or_else(|| {
            JourneyError::Assertion(format!("vault sync missing 64-hex vault_id: {synced}"))
        })?
        .to_owned();

    // Verify ZERO plaintext canary OR raw binary media bytes anywhere on peer-b's storage!
    let leaked_text = scan_dir_for_plaintext(peer_b.path(), canary.as_bytes())?;
    if !leaked_text.is_empty() {
        return Err(JourneyError::Assertion(format!(
            "ZERO-KNOWLEDGE VIOLATION: peer-b holds plaintext text canary in {leaked_text:?}"
        )));
    }
    let leaked_media = scan_dir_for_plaintext(peer_b.path(), &media_canary_slice)?;
    if !leaked_media.is_empty() {
        return Err(JourneyError::Assertion(format!(
            "ZERO-KNOWLEDGE VIOLATION: peer-b holds unencrypted media bytes in {leaked_media:?}"
        )));
    }

    // Remove the original local project (lock + delete via RAII Drop) before restoring from peer-b,
    // exercising true disaster-recovery clone without triggering `vault_project_copy`.
    src_proj.mark_succeeded();
    drop(src_proj);

    // Clone back from peer-b into a fresh scratch directory and verify exact parity of YAML,
    // take metadata, AND binary media blob!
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

    let cloned_yaml_rec = runner_a.run_ok(
        "peer_a: read cloned YAML",
        &["get", "zk_note", "zk_media"],
        &clone_proj.path,
    )?;
    let cloned_yaml_canonical = canonicalize_vault_yaml(&cloned_yaml_rec.stdout);
    let cloned_yaml_sha256 = hex::encode(Sha256::digest(cloned_yaml_canonical.as_bytes()));
    let cloned_nodes = runner_a.run_json(
        "peer_a: get cloned nodes full",
        &["get", "--all", "--full", "--json"],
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
            "vault clone text content mismatch: src={src_text:?}, cloned={cloned_text:?}"
        )));
    }
    if src_yaml_sha256 != cloned_yaml_sha256 {
        return Err(JourneyError::Assertion(format!(
            "vault clone canonical YAML SHA-256 mismatch: src={src_yaml_sha256} != cloned={cloned_yaml_sha256}\nsrc_canonical:\n{src_yaml_canonical}\ncloned_canonical:\n{cloned_yaml_canonical}"
        )));
    }

    let cloned_take = resolve_take_details(&runner_a, &clone_proj.path, "zk_media", 1)?;
    let (_, cloned_img_metrics) =
        verify_image(&cloned_take.path, 64, 64, 5.0).map_err(JourneyError::Assertion)?;
    let cloned_take_meta_sha256 = canonical_take_meta_sha256(&cloned_take.take)?;
    if src_take_meta_sha256 != cloned_take_meta_sha256 {
        return Err(JourneyError::Assertion(format!(
            "vault clone take metadata SHA-256 mismatch: src={src_take_meta_sha256} != cloned={cloned_take_meta_sha256} (src={}, cloned={})",
            src_take.take, cloned_take.take
        )));
    }
    let cloned_blob_bytes = std::fs::read(&cloned_take.path)?;
    let cloned_blob_sha256 = hex::encode(Sha256::digest(&cloned_blob_bytes));
    if cloned_blob_sha256 != src_blob_sha256 || cloned_blob_sha256 != original_png_sha256 {
        return Err(JourneyError::Assertion(format!(
            "vault clone binary media blob SHA-256 mismatch: cloned={cloned_blob_sha256}, src={src_blob_sha256}, original={original_png_sha256}"
        )));
    }

    clone_proj.mark_succeeded();
    drop(clone_proj);
    drop(peer_a);
    drop(peer_b);

    Ok(json!({
        "machines_listed": machines.len(),
        "vault_id": vault_id,
        "peer_b_plaintext_text_leaks": 0,
        "peer_b_plaintext_media_leaks": 0,
        "yaml_sha256": cloned_yaml_sha256,
        "take_meta_sha256": cloned_take_meta_sha256,
        "media_blob_sha256": cloned_blob_sha256,
        "media_blob_bytes": cloned_blob_bytes.len(),
        "src_image": src_img_metrics,
        "cloned_image": cloned_img_metrics,
    }))
}

pub async fn run_j7b(config: &HarnessConfig, runner: &CozyRunner) -> Result<Value, JourneyError> {
    if config.swap_engine.is_none() && config.swap_strassen.is_none() {
        return Err(JourneyError::Assertion(
            "J7b requires --swap-engine <VERSION|PATH> and/or --swap-strassen <TAG|PATH>; refusing to pass J7b without executing a real hot-swap".into(),
        ));
    }

    let machine = require_gpu_machine(config);
    let mut scratch = ScratchProject::allocate(
        "j7b_hotswap",
        runner.env().clone(),
        config.keep_on_failure,
    )?;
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

    let candidate_engine_sha256 = config
        .swap_engine
        .as_deref()
        .and_then(|p| hash_if_local_file(Path::new(p)));
    let candidate_strassen_sha256 = config
        .swap_strassen
        .as_deref()
        .and_then(|p| hash_if_local_file(Path::new(p)));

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
    let post = resolve_take_details(runner, &scratch.path, "post_swap", 1)?;
    let (_, metrics) = verify_image(&post.path, 256, 256, 5.0).map_err(JourneyError::Assertion)?;

    scratch.mark_succeeded();
    Ok(json!({
        "machine": machine,
        "swapped": true,
        "swap_engine": config.swap_engine,
        "swap_strassen": config.swap_strassen,
        "candidate_engine_sha256": candidate_engine_sha256,
        "candidate_strassen_sha256": candidate_strassen_sha256,
        "state_before": before.get("state"),
        "version_before": before.pointer("/status/version"),
        "commit_before": before.pointer("/status/commit"),
        "engine_before": before.pointer("/status/engine_sha256").or_else(|| before.pointer("/status/node/engine_sha256")),
        "executor_before": before.pointer("/status/executor_sha256").or_else(|| before.pointer("/status/node/executor_sha256")),
        "sidecar_schema_before": before.pointer("/status/sidecar_schema_hash").or_else(|| before.pointer("/status/kernel_schema_hash")),
        "state_after": after.get("state"),
        "version_after": after.pointer("/status/version"),
        "commit_after": after.pointer("/status/commit"),
        "engine_after": after.pointer("/status/engine_sha256").or_else(|| after.pointer("/status/node/engine_sha256")),
        "executor_after": after.pointer("/status/executor_sha256").or_else(|| after.pointer("/status/node/executor_sha256")),
        "sidecar_schema_after": after.pointer("/status/sidecar_schema_hash").or_else(|| after.pointer("/status/kernel_schema_hash")),
        "post_swap_sha256": post.sha256,
        "post_swap_image": metrics,
    }))
}

/// Build a unique non-blank 64x64 RGB PNG image plus a 32-byte raw slice from its payload
/// to verify zero plaintext media leaks on `peer_b`.
fn build_unique_test_png() -> Result<(Vec<u8>, Vec<u8>), JourneyError> {
    let width = 64u32;
    let height = 64u32;
    let mut salt = [0u8; 32];
    if getrandom::fill(&mut salt).is_err() {
        for (idx, b) in salt.iter_mut().enumerate() {
            *b = (idx as u8).wrapping_mul(37).wrapping_add(13);
        }
    }
    let mut rgb = Vec::with_capacity((width * height * 3) as usize);
    for y in 0..height {
        for x in 0..width {
            let s = salt[((y * width + x) as usize) % salt.len()];
            let r = ((x * 4) as u8).wrapping_add(s);
            let g = ((y * 4) as u8).wrapping_add(s.rotate_left(3));
            let b = (((x ^ y) * 3) as u8).wrapping_add(s.rotate_right(2));
            rgb.push(r);
            rgb.push(g);
            rgb.push(b);
        }
    }
    let png = strassen_media::encode_png_rgb(&rgb, width, height)
        .map_err(|e| JourneyError::Assertion(format!("failed to encode J7a test PNG: {e}")))?;
    if png.len() < 96 {
        return Err(JourneyError::Assertion(format!(
            "encoded J7a test PNG unexpectedly tiny ({} bytes)",
            png.len()
        )));
    }
    let mid = png.len() / 2;
    let slice = png[mid.saturating_sub(16)..mid.saturating_sub(16) + 32].to_vec();
    Ok((png, slice))
}

/// Canonicalize `cozy get` YAML across distinct local vault checkouts:
/// - Replace machine-local absolute `file:` paths with their content-addressed basename
///   (the full binary file SHA-256 is verified separately from disk).
/// - Drop local board `rev:` revision hashes and lazy local-probe `width`/`height` fields
///   (actual decoded image dimensions are verified directly via `verify_image` on both checkouts).
fn canonicalize_vault_yaml(yaml: &str) -> String {
    let mut out = String::with_capacity(yaml.len());
    for line in yaml.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("rev:")
            || trimmed.starts_with("width:")
            || trimmed.starts_with("height:")
        {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("file:") {
            let indent_len = line.len() - trimmed.len();
            let raw_path = rest.trim().trim_matches('"').trim_matches('\'');
            let basename = Path::new(raw_path)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(raw_path);
            out.push_str(&line[..indent_len]);
            out.push_str("file: ");
            out.push_str(basename);
            out.push('\n');
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

/// Canonical SHA-256 of immutable take metadata fields (`number`, `id`, `origin`, `state`, `media`,
/// `sha256`, and content-addressed `file` basename). Actual decoded pixel dimensions are verified
/// independently via `strassen_media::verify_image`.
fn canonical_take_meta_sha256(take: &Value) -> Result<String, JourneyError> {
    let file_basename = take
        .get("file")
        .and_then(Value::as_str)
        .and_then(|p| Path::new(p).file_name())
        .and_then(|s| s.to_str())
        .map(str::to_owned);
    let canonical = json!({
        "number": take.get("number"),
        "id": take.get("id"),
        "origin": take.get("origin"),
        "state": take.get("state"),
        "media": take.get("media"),
        "sha256": take.get("sha256"),
        "file_basename": file_basename,
    });
    let bytes = serde_json::to_vec(&canonical)?;
    Ok(hex::encode(Sha256::digest(&bytes)))
}

fn hash_if_local_file(path: &Path) -> Option<String> {
    if !path.is_file() {
        return None;
    }
    let bytes = std::fs::read(path).ok()?;
    Some(hex::encode(Sha256::digest(&bytes)))
}

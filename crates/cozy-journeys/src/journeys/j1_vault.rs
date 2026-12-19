//! J1 (`cpu`) — Encrypted Project Lifecycle & Vault Recovery.
//!
//! Exercises 100% real encrypted `project.db` + FUSE/view mount + Calcifer vault endpoints:
//! 1. Non-interactive `cozy new` without credential refuses with `vault_credential`.
//! 2. `--recovery-out` inside the project directory is refused.
//! 3. `cozy new` encrypted creates project + `cozy1...` recovery secret file outside project.
//! 4. `cozy status --json` and `cozy vault status --json` confirm unlocked encrypted vault.
//! 5. Applies a plaintext canary text node into the encrypted project.
//! 6. `cozy lock` unmounts view, enforces `project_locked` on reads, and leaves zero canary plaintext on disk.
//! 7. Wrong passphrase fails with `vault_unlock_failed`.
//! 8. Unlock via passphrase restores readable access.
//! 9. Lock + unlock via `cozy1...` recovery secret restores readable access.
//! 10. Passphrase rotation (`cozy vault passphrase`) invalidates old passphrase and unlocks with new one.
//! 11. `cozy open --json` returns a live HTTP 200 `/p/<code>` URL.
use serde_json::{Value, json};

use crate::harness::{
    CozyRunner, HarnessConfig, JourneyError, ScratchProject, http_client, random_hex,
    refusal_code, scan_dir_for_plaintext,
};

pub async fn run(config: &HarnessConfig, runner: &CozyRunner) -> Result<Value, JourneyError> {
    let mut scratch = ScratchProject::allocate("j1_vault", runner.env().clone(), config.keep_on_failure)?;
    let proj_str = scratch.path.to_string_lossy().into_owned();
    let pass1_text = format!("cozy-j1-pass1-{}", random_hex(8));
    let pass2_text = format!("cozy-j1-pass2-{}", random_hex(8));
    let wrong_text = format!("cozy-j1-wrong-{}", random_hex(8));
    let canary = format!("COZY_J1_VAULT_PLAINTEXT_CANARY_{}", random_hex(8));

    let pass1 = scratch.write_support_file("pass1.txt", &pass1_text)?;
    let pass2 = scratch.write_support_file("pass2.txt", &pass2_text)?;
    let wrong = scratch.write_support_file("wrong.txt", &wrong_text)?;
    let recovery_out = scratch.fresh_support_path("recovery.txt");

    // 1. Non-interactive `cozy new` without credential must refuse with `vault_credential`.
    let no_cred = runner.run_expect_fail(
        "new without credential refused",
        &["new", &proj_str, "--no-open", "--json"],
        &scratch.support_dir,
    )?;
    if let Some(code) = refusal_code(&no_cred)
        && code != "vault_credential"
    {
        return Err(JourneyError::Assertion(format!(
            "expected vault_credential refusal, got {code}"
        )));
    }

    // 2. `--recovery-out` inside the project directory must be refused.
    let bad_recovery = scratch.path.join("recovery-inside.txt");
    let bad_rec = runner.run_expect_fail(
        "recovery-out inside project refused",
        &[
            "new",
            &proj_str,
            "--passphrase-file",
            &pass1.to_string_lossy(),
            "--recovery-out",
            &bad_recovery.to_string_lossy(),
            "--no-open",
            "--json",
        ],
        &scratch.support_dir,
    )?;
    if scratch.path.exists() {
        return Err(JourneyError::Assertion(format!(
            "refused --recovery-out still created project directory (stderr: {})",
            bad_rec.stderr
        )));
    }

    // 3. Create encrypted project with recovery secret saved outside.
    let created = runner.run_json(
        "create encrypted project",
        &[
            "new",
            &proj_str,
            "--passphrase-file",
            &pass1.to_string_lossy(),
            "--recovery-out",
            &recovery_out.to_string_lossy(),
            "--no-open",
            "--json",
        ],
        &scratch.support_dir,
    )?;
    if created.get("created").and_then(Value::as_bool) != Some(true) {
        return Err(JourneyError::Assertion(format!(
            "expected created=true, got {created}"
        )));
    }
    let code = created
        .get("code")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| JourneyError::Assertion(format!("missing project code in {created}")))?
        .to_owned();
    let recovery_secret = std::fs::read_to_string(&recovery_out)?;
    let recovery_trimmed = recovery_secret.trim();
    if !recovery_trimmed.starts_with("cozy1") {
        return Err(JourneyError::Assertion(format!(
            "recovery secret did not start with cozy1: {:?}",
            &recovery_trimmed[..recovery_trimmed.len().min(12)]
        )));
    }

    // 4. Verify status + vault status while unlocked.
    let status = runner.run_json("project status unlocked", &["status", "--json"], &scratch.path)?;
    if status.get("health").and_then(Value::as_str) != Some("ready") {
        return Err(JourneyError::Assertion(format!(
            "expected health=ready on fresh project, got {status}"
        )));
    }
    let vault_unlocked = runner.run_json(
        "vault status unlocked",
        &["vault", "status", "--json"],
        &scratch.path,
    )?;
    if vault_unlocked.get("encrypted").and_then(Value::as_bool) != Some(true)
        || vault_unlocked.get("state").and_then(Value::as_str) != Some("unlocked")
    {
        return Err(JourneyError::Assertion(format!(
            "expected encrypted+unlocked vault status, got {vault_unlocked}"
        )));
    }

    // 5. Write a real plaintext canary text node into the encrypted project.
    let canary_yaml = format!("secret_note:\n  kind: text\n  text: \"{canary}\"\n");
    runner.run_ok_stdin(
        "apply canary text node",
        &["apply", "-f", "-", "--json"],
        &scratch.path,
        &canary_yaml,
    )?;

    // 6. Lock the project, confirm `project_locked` refusal, unmounted view, and ZERO plaintext on disk.
    runner.run_json("lock project", &["lock", "--json"], &scratch.path)?;
    let vault_locked = runner.run_json(
        "vault status locked",
        &["vault", "status", "--json"],
        &scratch.path,
    )?;
    if vault_locked.get("state").and_then(Value::as_str) != Some("locked") {
        return Err(JourneyError::Assertion(format!(
            "expected vault state=locked, got {vault_locked}"
        )));
    }
    if vault_locked.get("view").and_then(Value::as_str).is_some() {
        return Err(JourneyError::Assertion(format!(
            "locked vault still reported mounted view: {vault_locked}"
        )));
    }
    let locked_get = runner.run_expect_fail(
        "get refused while locked",
        &["get", "--json"],
        &scratch.path,
    )?;
    let locked_code = refusal_code(&locked_get).unwrap_or_default();
    if locked_code != "project_locked" {
        return Err(JourneyError::Assertion(format!(
            "expected project_locked refusal on locked `cozy get`, got code={locked_code:?} stdout={:?} stderr={:?}",
            locked_get.stdout, locked_get.stderr
        )));
    }
    let leaked_files = scan_dir_for_plaintext(&scratch.path, canary.as_bytes())?;
    if !leaked_files.is_empty() {
        return Err(JourneyError::Assertion(format!(
            "plaintext canary leaked on disk inside locked encrypted project: {leaked_files:?}"
        )));
    }

    // 7. Wrong passphrase must fail with `vault_unlock_failed`.
    let bad_unlock = runner.run_expect_fail(
        "wrong passphrase refused",
        &[
            "unlock",
            "--passphrase-file",
            &wrong.to_string_lossy(),
            "--json",
        ],
        &scratch.path,
    )?;
    let bad_code = refusal_code(&bad_unlock).unwrap_or_default();
    if bad_code != "vault_unlock_failed" {
        return Err(JourneyError::Assertion(format!(
            "expected vault_unlock_failed for wrong passphrase, got code={bad_code:?}"
        )));
    }

    // 8. Unlock with passphrase and verify canary node is readable again.
    runner.run_json(
        "unlock with passphrase",
        &[
            "unlock",
            "--passphrase-file",
            &pass1.to_string_lossy(),
            "--json",
        ],
        &scratch.path,
    )?;
    let nodes = runner.run_json("get nodes after passphrase unlock", &["get", "--all", "--json"], &scratch.path)?;
    let roundtrip = nodes
        .get("nodes")
        .and_then(|n| n.get("secret_note"))
        .and_then(|n| n.get("text"))
        .and_then(Value::as_str)
        .unwrap_or_default();
    if roundtrip != canary {
        return Err(JourneyError::Assertion(format!(
            "canary text mismatch after passphrase unlock: got {roundtrip:?}"
        )));
    }

    // 9. Lock again and unlock via `cozy1...` recovery key.
    runner.run_json("lock before recovery unlock", &["lock", "--json"], &scratch.path)?;
    runner.run_json(
        "unlock with recovery secret",
        &[
            "unlock",
            "--recovery-file",
            &recovery_out.to_string_lossy(),
            "--json",
        ],
        &scratch.path,
    )?;

    // 10. Rotate passphrase, lock, verify old passphrase fails and new passphrase succeeds.
    runner.run_json(
        "rotate passphrase",
        &[
            "vault",
            "passphrase",
            "--passphrase-file",
            &pass2.to_string_lossy(),
            "--json",
        ],
        &scratch.path,
    )?;
    runner.run_json("lock after passphrase rotation", &["lock", "--json"], &scratch.path)?;
    runner.run_expect_fail(
        "old passphrase rejected after rotation",
        &[
            "unlock",
            "--passphrase-file",
            &pass1.to_string_lossy(),
            "--json",
        ],
        &scratch.path,
    )?;
    runner.run_json(
        "new passphrase unlocks after rotation",
        &[
            "unlock",
            "--passphrase-file",
            &pass2.to_string_lossy(),
            "--json",
        ],
        &scratch.path,
    )?;

    // 11. `cozy open --json` returns a live HTTP 200 `/p/<code>` URL.
    let opened = runner.run_json("cozy open --json", &["open", "--json"], &scratch.path)?;
    let url = opened
        .get("url")
        .and_then(Value::as_str)
        .ok_or_else(|| JourneyError::Assertion(format!("missing url in cozy open: {opened}")))?;
    if !url.contains(&format!("/p/{code}")) {
        return Err(JourneyError::Assertion(format!(
            "expected open URL to contain /p/{code}, got {url}"
        )));
    }
    let resp = http_client()?
        .get(url)
        .send()
        .await
        .map_err(|e| JourneyError::Assertion(format!("HTTP GET {url} failed: {e}")))?;
    if !resp.status().is_success() {
        return Err(JourneyError::Assertion(format!(
            "HTTP GET {url} returned status {}",
            resp.status()
        )));
    }

    scratch.mark_succeeded();
    Ok(json!({
        "project_code": code,
        "open_url": url,
        "open_http_status": resp.status().as_u16(),
        "plaintext_leaks_on_disk": 0,
    }))
}

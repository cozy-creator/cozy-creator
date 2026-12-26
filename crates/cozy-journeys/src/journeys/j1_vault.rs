//! J1 (`cpu`) — Encrypted Project Lifecycle & Vault Recovery.
//!
//! Exercises 100% real encrypted `project.db` + FUSE/view mount + Calcifer vault endpoints:
//! 1. Non-interactive `cozy new` without credential refuses with `vault_credential`.
//! 2. `--recovery-out` inside the project directory is refused.
//! 3. `cozy new` encrypted creates project + `cozy1...` recovery secret file outside project, its vault's configuration on the disk.
//! 4. `cozy status --json` and `cozy vault status --json` confirm unlocked encrypted vault.
//! 5. Applies a plaintext canary text node into the encrypted project.
//! 6. `cozy lock` unmounts view, enforces `project_locked` on reads, and leaves zero canary plaintext: neither in the project's folder, open or
//!    locked, nor where the view was. Open or locked, this computer's index has only its folder.
//! 7. Wrong passphrase fails with `vault_unlock_failed`.
//! 8. Unlock via passphrase restores readable access.
//! 9. Lock + unlock via `cozy1...` recovery secret restores readable access.
//! 10. Passphrase rotation (`cozy vault passphrase`) invalidates old passphrase and unlocks with new one.
//! 11. `cozy open --json` returns a live HTTP 200 `/p/<code>` URL.
//! 12. A run that needs no GPU (`echo.wat`): locked right after it, nothing it said is on disk, and it reads the same once unlocked.
//! 13. Locked with a run still going: the lock ends the run, and the project runs again.
use serde_json::{Value, json};

use crate::harness::{
    CozyRunner, HarnessConfig, JourneyError, ScratchProject, http_client, parse_last_json, random_hex,
    refusal_code, scan_dir_for_plaintext, scan_ended_view,
};

const ECHO_TOML: &str = r#"[package]
name = "journeys/echo"
version = "0.1.0"
summary = "Answers its request"

[[functions]]
name = "echo"
accelerator = false
[functions.request]
fields = [{ name = "input", type = "str", wire = "required" }]
[functions.result]
fields = [{ name = "input", type = "str" }]
"#;

/// The index of projects on this computer has the folder of the encrypted one `named` so, and nothing else of it. Looked at in a home of
/// the journey's own only.
fn only_its_folder_in_the_index(runner: &CozyRunner, project: &std::path::Path, named: &[&str], when: &str) -> Result<(), JourneyError> {
    let Some(home) = &runner.env().isolated_root else {
        return Ok(());
    };
    let index = home.join(".cozy/calcifer");
    let folder = project.to_string_lossy();
    if scan_dir_for_plaintext(&index, folder.as_bytes())?.is_empty() {
        return Err(JourneyError::Assertion(format!("the index doesn't know the {when} project's folder")));
    }
    for name in named {
        let found: Vec<_> = scan_dir_for_plaintext(&index, name.as_bytes())?
            .into_iter()
            .filter(|file| file.file_name().is_some_and(|file| file.to_string_lossy().starts_with("state.db")))
            .collect();
        if !found.is_empty() {
            return Err(JourneyError::Assertion(format!("the index names the {when} project: {found:?}")));
        }
    }
    Ok(())
}

/// Without securefs's configuration nothing opens a project, and securefs never flushes it (cl-1531). The kernel says whether it has
/// given a file its place on the disk yet; None where nothing can ask it.
fn config_on_disk(project: &std::path::Path) -> Result<Option<bool>, JourneyError> {
    if !cfg!(target_os = "linux") {
        return Ok(None);
    }
    let config = project.join("project.vault.data/.config.pb");
    std::fs::metadata(&config)?;
    let Ok(asked) = std::process::Command::new("filefrag")
        .arg("-v")
        .arg(&config)
        .output()
    else {
        return Ok(None);
    };
    let said = String::from_utf8_lossy(&asked.stdout);
    if said.contains("delalloc") {
        return Err(JourneyError::Assertion(format!(
            "`cozy new` was done before the vault's configuration was on the disk: {said}"
        )));
    }
    Ok(asked.status.success().then_some(true))
}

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
    let on_disk = config_on_disk(&scratch.path)?;
    let code = created
        .get("code")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| JourneyError::Assertion(format!("missing project code in {created}")))?
        .to_owned();
    let id = created.get("id").and_then(Value::as_str).ok_or_else(|| JourneyError::Assertion(format!("missing project id in {created}")))?;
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

    let view_of = |status: &Value| status["view"].as_str().map(std::path::PathBuf::from).ok_or_else(|| JourneyError::Assertion(format!("no view: {status}")));
    let view = view_of(&vault_unlocked)?;

    // 5. Write a real plaintext canary text node into the encrypted project.
    let canary_yaml = format!("secret_note:\n  kind: text\n  text: \"{canary}\"\n");
    runner.run_ok_stdin(
        "apply canary text node",
        &["apply", "-f", "-", "--json"],
        &scratch.path,
        &canary_yaml,
    )?;

    only_its_folder_in_the_index(runner, &scratch.path, &[id, &code], "open")?;
    if scan_dir_for_plaintext(&view, canary.as_bytes())?.is_empty() {
        return Err(JourneyError::Assertion("the canary isn't found in the open view: the search proves nothing".into()));
    }
    let readable = scan_dir_for_plaintext(&scratch.path, canary.as_bytes())?;
    if !readable.is_empty() {
        return Err(JourneyError::Assertion(format!("an open project can be read in its own folder: {readable:?}")));
    }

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
    let mut leaked_files = scan_dir_for_plaintext(&scratch.path, canary.as_bytes())?;
    leaked_files.extend(scan_ended_view(&view, canary.as_bytes())?);
    if !leaked_files.is_empty() {
        return Err(JourneyError::Assertion(format!(
            "plaintext canary leaked by the locked encrypted project: {leaked_files:?}"
        )));
    }
    only_its_folder_in_the_index(runner, &scratch.path, &[id, &code], "locked")?;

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

    // 12. Its records live in the project's own database, which must be let go before the view can unmount.
    // `echo` is called through a built package's folder, and `spin` through a module with nothing beside it.
    let wasm = wat::parse_str(include_str!("echo.wat")).map_err(|e| JourneyError::Assertion(e.to_string()))?;
    let (package, bare) = (scratch.support_dir.join("echo"), scratch.support_dir.join("bare.wasm"));
    std::fs::create_dir(&package)?;
    std::fs::write(package.join("module.wasm"), &wasm)?;
    std::fs::write(&bare, &wasm)?;
    std::fs::write(package.join("cozy.toml"), ECHO_TOML)?;
    let package = package.to_string_lossy();
    runner.run_json("build a package", &["package", "build", &package, "--json"], &scratch.support_dir)?;
    let (echo, spin) = (format!("{package}/echo"), format!("{}/spin", bare.display()));
    let said = format!("COZY_J1_RUN_CANARY_{}", random_hex(8));
    let input = format!("input={said}");
    let unlock = |label: &str| runner.run_json(label, &["unlock", "--passphrase-file", &pass2.to_string_lossy(), "--json"], &scratch.path);
    let record = |label: &str, run: &str| runner.run_ok(label, &["run", "watch", run, "--once", "--json"], &scratch.path).map(|rec| rec.stdout);
    runner.run_json("run without a GPU", &["run", &echo, &input, "--json"], &scratch.path)?;
    let view = view_of(&runner.run_json("the view of a run", &["vault", "status", "--json"], &scratch.path)?)?;
    runner.run_json("lock right after a run", &["lock", "--json"], &scratch.path)?;
    let mut leaked = scan_dir_for_plaintext(&scratch.path, said.as_bytes())?;
    leaked.extend(scan_ended_view(&view, said.as_bytes())?);
    if !leaked.is_empty() {
        return Err(JourneyError::Assertion(format!("a run's text can be read of the locked project: {leaked:?}")));
    }
    unlock("unlock after a run")?;
    let first = record("the run, unlocked", "1")?;
    if !first.contains(&said) {
        return Err(JourneyError::Assertion(format!("the run's record lost its text: {first}")));
    }

    // 13.
    runner.run_json("start a run that goes on", &["run", &spin, &input, "--detach", "--json"], &scratch.path)?;
    loop {
        let going = runner.run_json("wait until it runs", &["run", "show", "2", "--json"], &scratch.path)?;
        match (going["status"].as_str(), going["machine_state"].as_str()) {
            (Some("in_progress"), Some("running")) => break,
            (Some("queued" | "in_progress"), _) => tokio::time::sleep(std::time::Duration::from_millis(100)).await,
            _ => return Err(JourneyError::Assertion(format!("expected a run still going, got {going}"))),
        }
    }
    runner.run_json("lock with a run still going", &["lock", "--json"], &scratch.path)?;
    unlock("unlock after ending a run")?;
    let ended = runner.run_raw("the run the lock ended", &["run", "show", "2", "--json"], &scratch.path)?;
    if parse_last_json(&ended.stdout).ok().is_none_or(|run| run["status"] != "canceled") {
        return Err(JourneyError::Assertion(format!("expected the lock to cancel the run, got {}", ended.stdout)));
    }
    runner.run_json("run again", &["run", &echo, &input, "--json"], &scratch.path)?;
    if record("the first run, after both locks", "1")? != first {
        return Err(JourneyError::Assertion("the first run's record changed across a lock".into()));
    }

    scratch.mark_succeeded();
    Ok(json!({
        "project_code": code,
        "open_url": url,
        "open_http_status": resp.status().as_u16(),
        "plaintext_leaks_on_disk": 0,
        "vault_config_on_disk": on_disk,
    }))
}

//! J2 (`cpu`) — AI-Agent & Human Canvas Authoring, DAG, Placement, Offline Plan, Config & Doctor.
//!
//! Exercises:
//! 1. Offline `cozy explain --guide --json`, `--guide video-editing`, `--schema`, `--catalog`.
//! 2. `cozy doctor --json` and `cozy config list --json`.
//! 3. `cozy diff -f` exact exit code semantics (`1` changes pending, `0` unchanged, `2` refused conflict).
//! 4. `cozy apply -f` multi-node DAG (`hero` -> `edit_hero` `<hero.1>` -> `cut` `cozy/edit`).
//! 5. Stale `rev` conflict refusal (exit 1 on apply, exit 2 on diff, nothing overwritten).
//! 6. `cozy get --all --json` and `cozy get hero --prompt-context prompt --json`, plus retired-field refusal.
//! 7. `cozy place --grid` and `cozy place --json` coordinate verification.
//! 8. `cozy plan cut --offline --json` blocker detection (exit 1 because upstream has no takes).
//! 9. `cozy delete cut` + verify removal + re-apply clean restoration.
//! 10. A box with a built-in's old number plans on the built-in there is now, without the Hub (cl-1546).
use serde_json::{Value, json};

use crate::harness::{CozyRunner, HarnessConfig, JourneyError, ScratchProject, parse_last_json, random_hex};

pub async fn run(config: &HarnessConfig, runner: &CozyRunner) -> Result<Value, JourneyError> {
    let mut scratch = ScratchProject::allocate("j2_authoring", runner.env().clone(), config.keep_on_failure)?;
    let proj_str = scratch.path.to_string_lossy().into_owned();
    let pass = scratch.write_support_file("pass.txt", &format!("cozy-j2-{}", random_hex(8)))?;

    // 1. Offline guides, schema, and catalog.
    let guides = runner.run_json(
        "explain --guide --json",
        &["explain", "--guide", "--json"],
        &scratch.support_dir,
    )?;
    let guide_count = guides
        .get("guides")
        .and_then(Value::as_array)
        .map(Vec::len)
        .unwrap_or(0);
    if guide_count == 0 {
        return Err(JourneyError::Assertion(format!(
            "expected non-empty official lineage guides, got {guides}"
        )));
    }
    let video_guide = runner.run_json(
        "explain --guide video-editing --json",
        &["explain", "--guide", "video-editing", "--json"],
        &scratch.support_dir,
    )?;
    if video_guide
        .get("markdown")
        .and_then(Value::as_str)
        .is_none_or(|m| !m.contains("cozy/edit"))
    {
        return Err(JourneyError::Assertion(
            "video-editing guide missing cozy/edit content".into(),
        ));
    }
    let schema = runner.run_json(
        "explain --schema",
        &["explain", "--schema"],
        &scratch.support_dir,
    )?;
    if schema.get("$schema").is_none() {
        return Err(JourneyError::Assertion(
            "cozy explain --schema did not emit a JSON Schema document".into(),
        ));
    }
    let catalog = runner.run_json(
        "explain --catalog --json",
        &["explain", "--catalog", "--json"],
        &scratch.support_dir,
    )?;
    let catalog_tools = catalog
        .get("tools")
        .and_then(Value::as_array)
        .map(Vec::len)
        .unwrap_or(0);
    if catalog_tools == 0 {
        return Err(JourneyError::Assertion(format!(
            "expected non-empty tool catalog, got {catalog}"
        )));
    }

    // 2. Create encrypted scratch project + check `cozy config list --json` and `cozy doctor --json`.
    runner.run_json(
        "create encrypted project for J2",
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
    let cfg = runner.run_json("cozy config list --json", &["config", "list", "--json"], &scratch.path)?;
    if cfg
        .get("entries")
        .and_then(Value::as_array)
        .is_none_or(Vec::is_empty)
    {
        return Err(JourneyError::Assertion(format!(
            "cozy config list returned no entries: {cfg}"
        )));
    }
    // `cozy doctor --json` may exit 1 on a headless runner without a GPU, so verify valid structured JSON output.
    let doc_rec = runner.run_raw("cozy doctor --json", &["doctor", "--json"], &scratch.path)?;
    let doc_json = crate::harness::parse_last_json(&doc_rec.stdout).map_err(|e| {
        JourneyError::Assertion(format!(
            "cozy doctor --json did not emit valid JSON ({e}): stdout={:?} stderr={:?}",
            doc_rec.stdout, doc_rec.stderr
        ))
    })?;
    if doc_json.get("checks").is_none() {
        return Err(JourneyError::Assertion(format!(
            "cozy doctor --json missing checks array: {doc_json}"
        )));
    }

    // 3. Author multi-node DAG YAML and test `diff` (exit 1 -> apply -> exit 0).
    let dag_yaml = format!(
        "hero:\n  kind: image\n  {}:\n    prompt: \"A red fox standing on sunlit snow, editorial telephoto lens\"\n    aspect_ratio: \"1:1\"\n    megapixels: 1\nedit_hero:\n  kind: image\n  {}:\n    prompt: \"Keep the fox from <hero> unchanged, shift the sky to warm golden sunset\"\n    aspect_ratio: \"1:1\"\n    megapixels: 1\ncut:\n  kind: edit\n  cozy/edit:\n    fps: 24\n    timeline:\n      tracks:\n        - clips:\n            - clip: \"<hero>\"\n              frames: 48\n            - clip: \"<edit_hero>\"\n              frames: 48\n",
        config.image_tool, config.edit_tool
    );
    let dag_file = scratch.write_support_file("dag.yaml", &dag_yaml)?;
    let dag_str = dag_file.to_string_lossy().into_owned();

    let diff_before = runner.run_raw("diff before apply", &["diff", "-f", &dag_str], &scratch.path)?;
    if diff_before.exit_code != 1 {
        return Err(JourneyError::Assertion(format!(
            "expected cozy diff exit 1 (pending changes), got {} (stdout={:?}, stderr={:?})",
            diff_before.exit_code, diff_before.stdout, diff_before.stderr
        )));
    }
    let before_nodes = runner.run_json("get before apply", &["get", "--all", "--json"], &scratch.path)?;
    if before_nodes
        .get("nodes")
        .and_then(Value::as_object)
        .is_some_and(|m| !m.is_empty())
    {
        return Err(JourneyError::Assertion(
            "cozy diff modified project state (nodes non-empty before apply)".into(),
        ));
    }

    // 4. Apply DAG and verify subsequent diff exits 0 (unchanged).
    runner.run_ok("apply multi-node DAG", &["apply", "-f", &dag_str], &scratch.path)?;
    let diff_after = runner.run_raw("diff after apply", &["diff", "-f", &dag_str], &scratch.path)?;
    if diff_after.exit_code != 0 {
        return Err(JourneyError::Assertion(format!(
            "expected cozy diff exit 0 immediately after apply, got {} (stdout={:?}, stderr={:?})",
            diff_after.exit_code, diff_after.stdout, diff_after.stderr
        )));
    }

    // 5. Stale `rev` conflict refusal: snapshot current `dag.yaml`, mutate `hero` in a live copy,
    //    then attempt to apply a conflicting edit against the stale rev!
    let base_rev_doc = std::fs::read_to_string(&dag_file)?;
    let live_edit = base_rev_doc.replace(
        "sunlit snow, editorial telephoto lens",
        "fresh autumn leaves, crisp morning light",
    );
    let live_file = scratch.write_support_file("live_edit.yaml", &live_edit)?;
    runner.run_ok(
        "apply live edit advancing rev",
        &["apply", "-f", &live_file.to_string_lossy()],
        &scratch.path,
    )?;

    let stale_conflict = base_rev_doc.replace(
        "sunlit snow, editorial telephoto lens",
        "neon rain alley at midnight",
    );
    let stale_file = scratch.write_support_file("stale_conflict.yaml", &stale_conflict)?;
    let stale_str = stale_file.to_string_lossy().into_owned();

    let conflict_diff = runner.run_raw(
        "diff stale rev conflict",
        &["diff", "-f", &stale_str],
        &scratch.path,
    )?;
    if conflict_diff.exit_code != 2 {
        return Err(JourneyError::Assertion(format!(
            "expected cozy diff exit 2 on stale rev conflict, got {} (stdout={:?}, stderr={:?})",
            conflict_diff.exit_code, conflict_diff.stdout, conflict_diff.stderr
        )));
    }
    let conflict_apply = runner.run_raw(
        "apply stale rev conflict refused",
        &["apply", "-f", &stale_str],
        &scratch.path,
    )?;
    if conflict_apply.exit_code != 1 {
        return Err(JourneyError::Assertion(format!(
            "expected cozy apply exit 1 on stale rev conflict, got {}",
            conflict_apply.exit_code
        )));
    }

    // 6. Verify `cozy get --all --json` preserves live edit (never clobbered by conflict) and `--prompt-context` works.
    let all_nodes = runner.run_json("get all nodes", &["get", "--all", "--json"], &scratch.path)?;
    let nodes_obj = all_nodes
        .get("nodes")
        .and_then(Value::as_object)
        .ok_or_else(|| JourneyError::Assertion(format!("missing nodes object in {all_nodes}")))?;
    if nodes_obj.len() != 3 {
        return Err(JourneyError::Assertion(format!(
            "expected 3 nodes (hero, edit_hero, cut), found {}",
            nodes_obj.len()
        )));
    }
    let hero_prompt = nodes_obj
        .get("hero")
        .and_then(|n| n.get(&config.image_tool))
        .and_then(|t| t.get("prompt"))
        .and_then(Value::as_str)
        .unwrap_or_default();
    if !hero_prompt.contains("fresh autumn leaves") {
        return Err(JourneyError::Assertion(format!(
            "conflicting stale apply overwrote hero prompt: {hero_prompt:?}"
        )));
    }
    let prompt_ctx = runner.run_json(
        "get hero --prompt-context",
        &["get", "hero", "--prompt-context", "prompt", "--json"],
        &scratch.path,
    )?;
    if prompt_ctx.get("name").and_then(Value::as_str) != Some("hero") {
        return Err(JourneyError::Assertion(format!(
            "unexpected prompt-context output: {prompt_ctx}"
        )));
    }

    // 6b. Verify retired schema fields (`instructions`, MiniMax-H3 `summary`/`beats`) are refused loudly.
    let retired_image_yaml = format!(
        "retired_img:\n  kind: image\n  {}:\n    instructions: \"retired field probe\"\n",
        config.image_tool
    );
    let retired_image_file =
        scratch.write_support_file("retired_image.yaml", &retired_image_yaml)?;
    let retired_image_diff = runner.run_raw(
        "diff retired instructions field refused",
        &["diff", "-f", &retired_image_file.to_string_lossy()],
        &scratch.path,
    )?;
    if retired_image_diff.exit_code != 2 {
        return Err(JourneyError::Assertion(format!(
            "expected cozy diff exit 2 for retired `instructions` field, got {} (stdout={:?}, stderr={:?})",
            retired_image_diff.exit_code, retired_image_diff.stdout, retired_image_diff.stderr
        )));
    }
    let retired_h3_yaml = "retired_h3:\n  kind: video\n  minimax-h3/generate:\n    summary: \"retired summary\"\n    beats:\n      - duration: 5\n        description: \"retired beat\"\n";
    let retired_h3_file = scratch.write_support_file("retired_h3.yaml", retired_h3_yaml)?;
    let retired_h3_diff = runner.run_raw(
        "diff retired minimax-h3 summary/beats fields refused",
        &["diff", "-f", &retired_h3_file.to_string_lossy()],
        &scratch.path,
    )?;
    if retired_h3_diff.exit_code != 2 {
        return Err(JourneyError::Assertion(format!(
            "expected cozy diff exit 2 for retired MiniMax-H3 `summary`/`beats` fields, got {} (stdout={:?}, stderr={:?})",
            retired_h3_diff.exit_code, retired_h3_diff.stdout, retired_h3_diff.stderr
        )));
    }

    // 7. `cozy place --grid` and read back coordinates.
    let placed = runner.run_json(
        "place --grid",
        &[
            "place", "--grid", "--cols", "3", "hero", "edit_hero", "cut", "--json",
        ],
        &scratch.path,
    )?;
    if placed.get("cards").and_then(Value::as_object).map(serde_json::Map::len) != Some(3) {
        return Err(JourneyError::Assertion(format!(
            "expected 3 placed cards from cozy place --grid, got {placed}"
        )));
    }
    let read_back = runner.run_json("place readback", &["place", "--json"], &scratch.path)?;
    let read_cards = read_back
        .get("cards")
        .and_then(Value::as_object)
        .or_else(|| read_back.as_object())
        .ok_or_else(|| JourneyError::Assertion(format!("unexpected place output: {read_back}")))?;
    if read_cards.is_empty() {
        return Err(JourneyError::Assertion("place readback returned empty cards".into()));
    }

    // 8. `cozy plan cut --offline --json` must detect upstream blocker (exit 1) without network.
    let plan_rec = runner.run_raw(
        "plan cut --offline",
        &["plan", "cut", "--offline", "--json"],
        &scratch.path,
    )?;
    if plan_rec.exit_code != 1 {
        return Err(JourneyError::Assertion(format!(
            "expected cozy plan cut --offline to exit 1 (upstream takes missing), got {} (stdout={:?})",
            plan_rec.exit_code, plan_rec.stdout
        )));
    }
    let plan_json = crate::harness::parse_last_json(&plan_rec.stdout)?;
    let plan_kind = plan_json
        .get("type")
        .or_else(|| plan_json.get("kind"))
        .and_then(Value::as_str);
    if plan_kind != Some("render_plan") {
        return Err(JourneyError::Assertion(format!(
            "unexpected render_plan document: {plan_json}"
        )));
    }
    let blockers = plan_json
        .get("targets")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(|t| t.get("blockers"))
        .and_then(Value::as_array)
        .map(Vec::len)
        .unwrap_or(0);
    if blockers == 0 {
        return Err(JourneyError::Assertion(format!(
            "expected non-empty blockers for unrendered upstream nodes: {plan_json}"
        )));
    }

    // 9. `cozy delete cut` + verify removed + re-apply clean restoration.
    runner.run_ok("delete cut node", &["delete", "cut", "--json"], &scratch.path)?;
    let after_del = runner.run_json("get after delete", &["get", "--all", "--json"], &scratch.path)?;
    if after_del
        .get("nodes")
        .and_then(|n| n.get("cut"))
        .is_some()
    {
        return Err(JourneyError::Assertion("cut node still present after cozy delete".into()));
    }
    let restore_yaml = "cut:\n  kind: edit\n  cozy/edit:\n    fps: 24\n    timeline:\n      tracks:\n        - clips:\n            - clip: \"<hero>\"\n              frames: 48\n";
    runner.run_ok_stdin(
        "re-apply cut node",
        &["apply", "-f", "-"],
        &scratch.path,
        restore_yaml,
    )?;
    let after_restore = runner.run_json(
        "get after restore",
        &["get", "--all", "--json"],
        &scratch.path,
    )?;
    if after_restore
        .get("nodes")
        .and_then(|n| n.get("cut"))
        .is_none()
    {
        return Err(JourneyError::Assertion("cut node missing after re-apply".into()));
    }

    // 10. A built-in is Cozy's own: a number saved in a box looks nothing up.
    let tool = config.image_tool.split('@').next().unwrap_or_default();
    runner.run_ok_stdin(
        "apply a box with an old number",
        &["apply", "-f", "-"],
        &scratch.path,
        &format!("aged:\n  kind: image\n  {tool}@0.0.1:\n    prompt: \"a red fox\"\n"),
    )?;
    let plan = runner.run_raw("plan a box with an old number", &["plan", "aged", "--offline", "--json"], &scratch.path)?;
    let plan = parse_last_json(&plan.stdout)?;
    if plan.pointer("/targets/0/package/source").and_then(Value::as_str) != Some("bundled") {
        return Err(JourneyError::Assertion(format!("{tool}@0.0.1 isn't Cozy's own: {plan}")));
    }

    scratch.mark_succeeded();
    Ok(json!({
        "lineage_guides": guide_count,
        "catalog_tools": catalog_tools,
        "plan_blockers_detected": blockers,
        "stale_conflict_refused": true,
        "retired_fields_refused": true,
    }))
}

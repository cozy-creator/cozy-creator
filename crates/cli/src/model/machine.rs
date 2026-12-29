//! `cozy model ls --on`, `install`, `uninstall` and `upload`: models on machines, through Calcifer
//! (CALCIFER-API.md "Models"). Download and upload are warm runs on the machine `--on` names. The
//! machine fetches, makes and publishes the bytes itself, so no weight passes through this
//! computer; a local file goes to the machine as the run's input. A Hub checkpoint is recorded at the
//! Hub: nothing moves.
use std::process::ExitCode;

use api::calcifer::{Kind as RunKind, MachineModels, Run, Status};
use api::error::Error;
use api::calcifer::hub::{Displayed, ModelDownload, ModelUpload, QuantizeLane, RecordedCheckpoint, job};

use super::{Download, Upload};
use crate::Context;
use crate::output::{self, Record, Table};

/// What the machine made (Engine's `result.models[0]`), after `follow`'s record; `--json`
/// carries it in the run's result.
fn made(ctx: &Context, run: &Run, show_next: bool) {
    let Some(model) = run.result.as_ref().map(|r| &r["models"][0]).filter(|m| m.is_object()) else {
        return;
    };
    if ctx.json || run.status != Status::Completed {
        return;
    }
    let text = |key: &str| model[key].as_str().filter(|s| !s.is_empty());
    let mut record = Record::new();
    for key in ["repository", "release", "lane", "precision", "checkpoint", "resolved", "format"] {
        if let Some(value) = text(key) {
            record = record.field(if key == "repository" { "model" } else { key }, value);
        }
    }
    // A composition: its base's checkpoint, the components the source took, and what was sent.
    if let Some(checkpoint) = model["base"]["tree"].as_str() {
        record = record.field("base", format!("{}@{checkpoint}", model["base"]["repository"].as_str().unwrap_or_default()));
    }
    for (name, from) in model["components"].as_object().into_iter().flatten() {
        record = record.field(name, from.as_str().unwrap_or_default());
    }
    if let Some(added) = model["added"].as_array().filter(|a| !a.is_empty()) {
        record = record.field("added", added.iter().filter_map(|v| v.as_str()).collect::<Vec<_>>().join(", "));
    }
    if let Some(adapters) = model["adapter"].as_object().filter(|a| !a.is_empty()) {
        let shown: Vec<String> = adapters.iter().map(|(c, a)| format!("{c}: {}", a.as_str().unwrap_or_default())).collect();
        record = record.field("adapter", shown.join(", "));
    }
    // A Hub checkpoint made complete: what it took from its base.
    let took: Vec<&str> = (["components", "files"].iter())
        .flat_map(|key| model["took"][key].as_array().into_iter().flatten())
        .filter_map(|value| value.as_str())
        .collect();
    if !took.is_empty() {
        record = record.field("took", took.join(", "));
    }
    if let Some(bytes) = model["published"]["sent"]["bytes"].as_u64() {
        record = record.field("sent", output::bytes(bytes));
    }
    let published = &model["published"];
    let (destination, checkpoint) = (published["destination"].as_str(), published["commit"].as_str());
    if let (Some(destination), Some(checkpoint)) = (destination, checkpoint) {
        record = record.field("checkpoint", format!("{destination}@{checkpoint}"));
    }
    record.print(ctx);
    if show_next && let (Some(destination), Some(checkpoint)) = (destination, checkpoint) {
        output::next(ctx, &[&format!("cozy model publish {destination} <version> {checkpoint}")]);
    }
}

pub(crate) async fn download(ctx: &Context, args: Download) -> Result<ExitCode, Error> {
    let on = args.placement.on()?;
    let ask = ModelDownload { model: args.model.clone(), name: None, alias: args.alias, lane: args.lane, source_format: args.format, archs: args.archs.into_iter().collect() };
    download_to(ctx, ask, on).await
}

pub(super) async fn download_to(ctx: &Context, mut ask: ModelDownload, on: Option<api::calcifer::On>) -> Result<ExitCode, Error> {
    crate::send::held(ctx, &mut ask.model, &mut ask.name, false).await?;
    let run = crate::run::job(ctx, job::MODEL_DOWNLOAD, &ask, on, None, None).await?;
    if run.machine.as_deref() == Some("local") {
        crate::settings::unbudgeted(ctx).await?;
    }
    let run = crate::run::carry_out(ctx, run).await?;
    made(ctx, &run, true);
    Ok(crate::run::exit_code(&run))
}

pub(super) async fn remove(ctx: &Context, model: &str, on: &str) -> Result<ExitCode, Error> {
    let removed = remove_from(ctx, model, on).await?;
    print_removed(ctx, &removed, on);
    Ok(ExitCode::SUCCESS)
}

/// `model`'s downloaded copies off machine `on` (`POST /v1/machines/{name}/models/remove`), as `model ls --on` reads it.
pub(super) async fn remove_from(ctx: &Context, model: &str, on: &str) -> Result<api::calcifer::RemovedModel, Error> {
    let model_id = api::model_ref::ModelId::parse(model)?;
    let route = format!("{}/models/remove", crate::machine::route(&on.to_ascii_lowercase())?);
    let key = crate::run::mint_key();
    ctx.calcifer().await?.post(&route, &api::calcifer::RemoveModel { model: model_id.to_string() }, Some(&key)).await
}

fn print_removed(ctx: &Context, removed: &api::calcifer::RemovedModel, on: &str) {
    let model = &removed.model;
    if ctx.json {
        output::json(&removed);
    } else if removed.removed {
        anstream::println!("Removed {model} from {on}: {} freed.", output::bytes(removed.cache_bytes_removed));
        if removed.retained_bytes > 0 {
            anstream::println!("{} kept: other models share it, or a reader holds it.", output::bytes(removed.retained_bytes));
        }
    } else {
        anstream::println!("{on} holds no copy of {model}.");
    }
}

fn recorded_event(made: &RecordedCheckpoint) -> output::TypedEvent<&RecordedCheckpoint> {
    output::TypedEvent { kind: "model.recorded", payload: made }
}

fn published_event(view: &api::calcifer::hub::ModelReleased) -> output::TypedEvent<&api::calcifer::hub::ModelReleased> {
    output::TypedEvent { kind: "model.published", payload: view }
}

fn edited_event(view: &api::calcifer::hub::ModelEdited) -> output::TypedEvent<&api::calcifer::hub::ModelEdited> {
    output::TypedEvent { kind: "model.edited", payload: view }
}

fn recovery_publish_cmd(noun: &str, model: &str, version: Option<&str>, checkpoints: &[String]) -> String {
    format!("cozy {noun} publish {model} {} {}", version.unwrap_or("<version>"), checkpoints.join(" "))
}

fn validate_upload_followups(args: &Upload) -> Result<bool, Error> {
    let has_followups = !args.quantize.is_empty() || args.publish.is_some() || args.family.is_some() || !args.tag.is_empty();
    if !has_followups {
        return Ok(false);
    }
    api::model_ref::ModelId::hub(&args.destination)?;
    if let Some(version) = &args.publish {
        api::model_ref::label("--publish", version)?;
    }
    if !args.quantize.is_empty() {
        if args.package.is_none() {
            return Err(Error::new(
                api::error::Kind::Usage,
                "model_quantize_package_required",
                "--quantize requires --package <PACKAGE>",
            ));
        }
        let mut seen = std::collections::BTreeSet::new();
        for lane in &args.quantize {
            if lane == &args.lane {
                return Err(Error::new(
                    api::error::Kind::Usage,
                    "model_quantize_lane_conflict",
                    format!("--quantize {lane} matches upload --lane {}", args.lane),
                ));
            }
            if !seen.insert(lane.as_str()) {
                return Err(Error::new(
                    api::error::Kind::Usage,
                    "model_quantize_lane_duplicate",
                    format!("--quantize {lane} was specified more than once"),
                ));
            }
        }
    }
    Ok(true)
}

fn published_checkpoint(run: &Run) -> Option<(String, String)> {
    let published = &run.result.as_ref()?["models"][0]["published"];
    Some((published["destination"].as_str()?.to_owned(), published["commit"].as_str()?.to_owned()))
}

pub(crate) async fn upload(ctx: &Context, args: Upload, noun: &str) -> Result<ExitCode, Error> {
    let has_followups = validate_upload_followups(&args)?;
    let on = args.placement.on()?;
    // Validate and prepare --package before uploading weights so typos or missing paths fail immediately.
    let prepared_package = match (&args.quantize.is_empty(), args.package.as_deref()) {
        (false, Some(package)) => Some(super::quantize::PreparedPackage::prepare(ctx, package).await?),
        _ => None,
    };
    let from_run = args.source.starts_with("run:");
    // A file here named with a `:` is that file.
    let (source, components) = match std::path::Path::new(&args.source).exists() {
        true => (args.source.as_str(), vec![]),
        false => api::model_ref::components(&args.source),
    };
    let mut ask = ModelUpload {
        source: source.to_owned(),
        components,
        name: None,
        destination: args.destination,
        lane: args.lane,
        source_format: args.format,
        archs: args.archs.into_iter().collect(),
        mirror: args.mirror,
        trained_on: args.trained_on,
        triggers: args.triggers,
        strength: args.strength,
        base: args.base,
        add: Default::default(),
    };
    for added in &args.add {
        let Some((at, file)) = added.split_once('=').filter(|(at, file)| at.contains('/') && !file.is_empty()) else {
            return Err(Error::new(api::error::Kind::Usage, "model_add_invalid", format!("--add {added}: write COMPONENT/PATH=FILE")));
        };
        let (mut held, mut name) = (file.to_owned(), None);
        crate::send::held(ctx, &mut held, &mut name, false).await?;
        if !held.starts_with("sha256:") {
            return Err(Error::new(api::error::Kind::Usage, "model_add_invalid", format!("--add {added}: {file} is no file here")));
        }
        ask.add.insert(at.to_owned(), held);
    }
    crate::send::held(ctx, &mut ask.source, &mut ask.name, true).await?;
    // `run:N` names run N of the project here, as `cozy run watch N` does: sent as its `KEY-N`, which names it from any scope
    // (cl-987), as the upload is no project's (cl-992: `run:6` read Calcifer's own run 6).
    if let Some(reference) = ask.source.strip_prefix("run:") {
        let (named, output) = reference.split_once('#').map_or((reference, None), |(run, output)| (run, Some(output)));
        let address = crate::calcifer_client::RunAddress::current(ctx, named).await?;
        if address.project.is_some() {
            let found = ctx.calcifer().await?.run(&address).await?;
            ask.source = format!("run:{}{}", crate::run::handle(&found), output.map(|o| format!("#{o}")).unwrap_or_default());
        }
    }
    let show_next = args.publish.is_none();
    let run = crate::run::job(ctx, job::MODEL_UPLOAD, &ask, on.clone(), None, None).await?;
    // A Hub checkpoint is recorded there by Calcifer: no machine ran.
    let (uploaded_model, uploaded_checkpoint, mut quant_on) = if run.kind == RunKind::Here {
        let done = crate::run::done::<RecordedCheckpoint>(ctx, run).await?;
        recorded(ctx, &done, show_next, has_followups);
        if !has_followups {
            return Ok(ExitCode::SUCCESS);
        }
        (done.model, done.checkpoint, on)
    } else {
        let run = crate::run::carry_out(ctx, run).await?;
        if !from_run {
            made(ctx, &run, show_next);
        }
        if run.status == Status::Completed
            && let Some(shown) = after(&run).display
        {
            display(ctx, &shown);
        }
        if !has_followups || run.status != Status::Completed {
            return Ok(crate::run::exit_code(&run));
        }
        let Some((destination, checkpoint)) = published_checkpoint(&run) else {
            return Err(Error::new(
                api::error::Kind::Internal,
                "model_upload_checkpoint_absent",
                "Upload completed without recording a Hub checkpoint",
            ));
        };
        // Reuse the concrete machine that wrote the blobs to local TensorFS so quantize reads off disk with zero re-download.
        let quant_on = run
            .machine
            .as_deref()
            .filter(|m| !m.is_empty())
            .map(|m| api::calcifer::On::from(m.to_owned()))
            .or(on);
        (destination, checkpoint, quant_on)
    };

    let mut checkpoints = vec![uploaded_checkpoint.clone()];
    if let Some(prepared) = prepared_package.as_ref() {
        let source_ref = format!("{uploaded_model}@{uploaded_checkpoint}");
        for lane in &args.quantize {
            let recovery = || recovery_publish_cmd(noun, &uploaded_model, args.publish.as_deref(), &checkpoints);
            let (code, written, ran_on) =
                super::quantize::run_prepared(ctx, &source_ref, QuantizeLane::Auto(lane.clone()), prepared, quant_on.clone(), show_next)
                    .await
                    .map_err(|err| err.next(recovery()))?;
            if let Some(machine) = ran_on {
                // Pin subsequent quantize lanes to the same concrete machine so they reuse its cached blobs instead of renting again.
                quant_on = Some(api::calcifer::On::from(machine));
            }
            if code != ExitCode::SUCCESS {
                if !ctx.json {
                    output::next(ctx, &[&recovery()]);
                }
                return Ok(code);
            }
            let Some(written) = written else {
                return Err(Error::new(
                    api::error::Kind::Internal,
                    "model_quantize_checkpoint_absent",
                    format!("Quantize for lane {lane} completed without recording a checkpoint"),
                )
                .next(recovery()));
            };
            checkpoints.push(written.revision);
        }
    }

    if let Some(version) = args.publish {
        let recovery = recovery_publish_cmd(noun, &uploaded_model, Some(&version), &checkpoints);
        let view = super::releases::publish_release(
            ctx,
            super::Publish { model: uploaded_model.clone(), version, checkpoints },
        )
        .await
        .map_err(|err| err.next(recovery))?;
        view.warnings.iter().for_each(|warning| output::warn(warning));
        if ctx.json {
            output::ndjson(&published_event(&view));
        } else {
            super::releases::print_published(ctx, &view, noun);
        }
    }

    if args.family.is_some() || !args.tag.is_empty() {
        let edit_recovery = format!("cozy {noun} edit {uploaded_model}");
        let (model_id, edited) = super::catalog::apply_edit(
            ctx,
            super::Edit {
                model: uploaded_model,
                family: args.family,
                tag: args.tag,
                untag: vec![],
                expert: None,
                triggers: None,
                strength: None,
            },
        )
        .await
        .map_err(|err| err.next(edit_recovery))?;
        if ctx.json {
            output::ndjson(&edited_event(&edited));
        } else {
            super::catalog::print_edited(&model_id, &edited);
        }
    }

    Ok(ExitCode::SUCCESS)
}

/// What Calcifer did once the run completed.
fn after(run: &Run) -> api::calcifer::hub::AfterRun {
    (run.result.as_ref()).and_then(|r| serde_json::from_value(r["after"].clone()).ok()).unwrap_or_default()
}

/// Says the triggers and strength the Hub took, or warns that it did not: the upload stands.
fn display(ctx: &Context, shown: &Displayed) {
    if let Some(error) = &shown.error {
        output::warn(&format!("{}: the Hub did not take the triggers and strength: {error}", shown.model));
        return;
    }
    let mut said = vec![];
    if !shown.triggers.is_empty() {
        said.push(format!("triggers {:?}", shown.triggers));
    }
    if let Some(strength) = shown.strength {
        said.push(format!("recommended strength {strength}"));
    }
    if !said.is_empty() {
        output::say(ctx, &format!("{}: {}", shown.model, said.join(", ")));
    }
    for defaulted in &shown.defaulted {
        output::say(ctx, &format!("{}: {defaulted}", shown.model));
    }
}

/// A Hub checkpoint recorded as a checkpoint of another model: no machine pulled it and no weight uploaded.
fn recorded(ctx: &Context, made: &RecordedCheckpoint, show_next: bool, stream_typed: bool) {
    made.warnings.iter().for_each(|warning| output::warn(warning));
    if ctx.json {
        if stream_typed {
            output::ndjson(&recorded_event(made));
        } else {
            output::json(made);
        }
        return;
    }
    Record::new().field("checkpoint", format!("{}@{}", made.model, made.checkpoint)).field("lane", &made.lane)
        .field("from", &made.from).note("recorded at the Hub: no weights uploaded").print(ctx);
    if show_next {
        output::nexts(ctx, &made.next);
    }
    if let Some(shown) = &made.display {
        display(ctx, shown);
    }
}

/// The models machines hold: `on` one, read from it now (`GET /v1/machines/{name}/models`), else every machine as Calcifer last saw it.
pub(crate) async fn list(ctx: &Context, on: Option<String>, words: &[String], role: &str, limit: u32, offset: u32) -> Result<ExitCode, Error> {
    let calcifer = ctx.calcifer().await?;
    let machines: Vec<MachineModels> = match &on {
        Some(on) => vec![calcifer.get(&format!("{}/models", crate::machine::route(&on.to_ascii_lowercase())?)).await?],
        None => calcifer.machines().await?.machines.iter().map(|machine| machine.models()).collect(),
    };
    let matching: Vec<_> = machines.iter().flat_map(|machine| &machine.models).filter(|row| output::names(&row.model, words)).collect();
    let unclassified: Vec<_> = matching.iter().copied().filter(|row| !matches!(row.role.as_str(), "model" | "lora")).collect();
    let classified: Vec<_> = matching.into_iter().filter(|row| row.role == role).collect();
    let total = classified.len();
    let rows: Vec<_> = classified.into_iter().skip(offset as usize).take(output::at_most("--limit", limit, 100) as usize).collect();
    let older = total.saturating_sub(offset as usize).saturating_sub(rows.len());
    if ctx.json {
        output::json(&serde_json::json!({ "models": rows, "total": total, "older": older, "unclassified": unclassified }));
        return Ok(ExitCode::SUCCESS);
    }
    let mut table = Table::new(ctx, ["machine", "model", "release", "lane", "size", "shared"]);
    for row in rows {
        let lane = match row.precision.is_empty() {
            true => row.lane.clone(),
            false => format!("{} ({})", row.lane, row.precision),
        };
        let (size, shared) = (output::bytes(row.bytes), output::bytes(row.shared_bytes));
        table = table.row([row.machine.as_str(), &row.model, &row.release, &lane, &size, &shared]);
    }
    if !unclassified.is_empty() { table = table.note(format!("{} local entries could not be classified; --json includes their records", unclassified.len())); }
    // A store's total counts shared content once.
    for machine in machines.iter().filter(|machine| !machine.silent) {
        // What its store holds besides them, once it is a hundredth of the store or more.
        let other = machine.stored_bytes.saturating_sub(machine.bytes);
        let other = match other > 0 && other >= machine.stored_bytes / 100 {
            true => format!(", and {} no model names (cut downloads, evicted objects still open), freed when the disk needs it", output::bytes(other)),
            false => String::new(),
        };
        table = table.note(format!("{}: {} in {} models{other}", machine.machine, output::bytes(machine.bytes), machine.repositories));
    }
    let silent: Vec<&str> = machines.iter().filter(|machine| machine.silent).map(|machine| machine.machine.as_str()).collect();
    if !silent.is_empty() {
        table = table.note(format!("no Status yet from {}", silent.join(", ")));
    }
    table.print();
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn upload_args(destination: &str, lane: &str) -> Upload {
        Upload {
            source: "hf://org/model".into(),
            destination: destination.into(),
            lane: lane.into(),
            format: None,
            archs: vec![],
            mirror: None,
            trained_on: None,
            triggers: None,
            strength: None,
            base: None,
            add: vec![],
            publish: None,
            family: None,
            tag: vec![],
            quantize: vec![],
            package: None,
            placement: crate::run::Placement::default(),
        }
    }

    #[test]
    fn validate_upload_followups_catches_invalid_combinations() {
        // Plain 1-step upload has no followups (even for local/ destinations).
        assert!(!validate_upload_followups(&upload_args("local/test", "bf16")).unwrap());

        // Followups require a Hub model destination.
        let mut local_pub = upload_args("local/test", "bf16");
        local_pub.publish = Some("0.1.0".into());
        assert!(validate_upload_followups(&local_pub).is_err());

        // Duplicate or colliding --quantize lanes are rejected upfront.
        let mut same_lane = upload_args("org/model", "bf16");
        same_lane.quantize = vec!["bf16".into()];
        same_lane.package = Some("_/flux-2".into());
        assert_eq!(validate_upload_followups(&same_lane).unwrap_err().code, "model_quantize_lane_conflict");

        let mut dup_lane = upload_args("org/model", "bf16");
        dup_lane.quantize = vec!["int8".into(), "int8".into()];
        dup_lane.package = Some("_/flux-2".into());
        assert_eq!(validate_upload_followups(&dup_lane).unwrap_err().code, "model_quantize_lane_duplicate");

        // Invalid --publish version fails upfront before any upload starts.
        let mut bad_pub = upload_args("org/model", "bf16");
        bad_pub.publish = Some("bad version!".into());
        assert_eq!(validate_upload_followups(&bad_pub).unwrap_err().code, "model_label_invalid");

        // Valid multi-lane + publish + family + tags passes upfront validation.
        let mut ok = upload_args("org/model", "bf16");
        ok.quantize = vec!["int8".into(), "fp8".into()];
        ok.package = Some("_/flux-2".into());
        ok.publish = Some("0.1.0".into());
        ok.family = Some("flux-2".into());
        ok.tag = vec!["fast".into()];
        assert!(validate_upload_followups(&ok).unwrap());
    }

    #[test]
    fn validate_package_rejects_missing_local_dir_and_bad_ref_before_upload() {
        let root = tempfile::tempdir().unwrap();
        let ctx = Context::new(
            false,
            false,
            false,
            api::config::Loaded {
                config: Default::default(),
                home: platform::paths::Home::under(root.path()),
                user_home: root.path().into(),
                warnings: vec![],
            },
            output::Term::detect(),
        );
        let missing = super::super::quantize::validate_package(&ctx, "./does-not-exist", root.path()).unwrap_err();
        assert_eq!(missing.code, "target_not_found");

        let bad_ref = super::super::quantize::validate_package(&ctx, "org/pkg/fn/extra", root.path()).unwrap_err();
        assert_eq!(bad_ref.code, "package_ref_invalid");

        assert!(super::super::quantize::validate_package(&ctx, "_/flux-2", root.path()).unwrap().is_none());
        assert!(super::super::quantize::validate_package(&ctx, "_/flux-2@0.13.2", root.path()).unwrap().is_none());
    }

    #[test]
    fn followup_json_events_are_compact_typed_ndjson_with_type_discriminator() {
        let rec = RecordedCheckpoint {
            checkpoint: "sha256:aaa".into(),
            from: "other/model".into(),
            lane: "bf16".into(),
            model: "org/model".into(),
            display: None,
            next: vec![],
            warnings: vec![],
        };
        let pub_view = api::calcifer::hub::ModelReleased {
            model: "org/model".into(),
            version: "0.1.0".into(),
            created_at: "2026-12-10T00:00:00Z".into(),
            lanes: vec![("bf16".into(), "sha256:aaa".into()), ("int8".into(), "sha256:bbb".into())],
            warnings: vec![],
        };
        let edit_view = api::calcifer::hub::ModelEdited::default();

        let lines = [
            (output::format_ndjson(&recorded_event(&rec)), "model.recorded"),
            (output::format_ndjson(&published_event(&pub_view)), "model.published"),
            (output::format_ndjson(&edited_event(&edit_view)), "model.edited"),
        ];
        for (line, expected_type) in lines {
            assert!(!line.contains('\n'), "NDJSON line must be single-line: {line}");
            let parsed: serde_json::Value = serde_json::from_str(&line).expect("valid JSON");
            assert_eq!(parsed["type"].as_str(), Some(expected_type));
        }
    }

    #[test]
    fn recovery_publish_command_lists_all_uploaded_checkpoints() {
        let cmd = recovery_publish_cmd(
            "model",
            "black-forest-labs/flux-2-klein-9b",
            Some("0.1.0"),
            &["sha256:aaa".into(), "sha256:bbb".into()],
        );
        assert_eq!(cmd, "cozy model publish black-forest-labs/flux-2-klein-9b 0.1.0 sha256:aaa sha256:bbb");
    }
}

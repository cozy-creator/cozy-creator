//! `cozy model quantize`: a new checkpoint in a lane, written from a checkpoint (or a release's original
//! weights) by the recipe a named package declares for that lane, through Calcifer
//! (CALCIFER-API.md "Models"). The package is always named, a release or a local directory:
//! packages that serve the same model can each declare a recipe for it. Its `quantize` (the
//! Runtime's) runs on the machine, which uploads the output as a checkpoint of the model in that lane.
use std::process::ExitCode;

use api::calcifer::{Run, Status};
use api::error::{Error, Kind};
use api::calcifer::hub::{ModelQuantize, QuantizeLane, job};

use super::Quantize;
use crate::Context;
use crate::output::{self, Record};
use crate::run::{carry_out, exit_code, settled};

pub(crate) struct PreparedPackage {
    package: String,
    code: Option<api::code::LocalCode>,
    project: Option<String>,
}

/// Validates `--package` synchronously: a local path must exist as a package dir/script; a
/// published ref must parse as `[org/]name[@release]`.
pub(crate) fn validate_package(ctx: &Context, package: &str, cwd: &std::path::Path) -> Result<Option<std::path::PathBuf>, Error> {
    if let Some((path, function)) = crate::run::local(ctx, package, cwd)? {
        if function.is_some() {
            return Err(Error::not_found("target_not_found", format!("Package directory or script not found: {package}")));
        }
        return Ok(Some(path));
    }
    if api::target::written_as_path(package) {
        return Err(Error::not_found("target_not_found", format!("Package directory or script not found: {package}")));
    }
    let invalid = || Error::new(Kind::Usage, "package_ref_invalid", format!("{package:?} is not [org/]name[@release]"));
    match api::target::Published::parse(package.trim()).map_err(|_| invalid())? {
        api::target::Published { function: None, .. } | api::target::Published { owned: Some(_), .. } => Ok(None),
        _ => Err(invalid()),
    }
}

impl PreparedPackage {
    pub(crate) async fn prepare(ctx: &Context, package: &str) -> Result<Self, Error> {
        let cwd = std::env::current_dir()
            .map_err(|e| Error::new(Kind::Internal, "cwd", format!("the working directory: {e}")))?;
        // Local code goes by content: its recipe runs in the current project, or outside any as the machine's.
        let (package, code, project) = match validate_package(ctx, package, &cwd)? {
            Some(path) => {
                let (code, project) = crate::send::Sender::local_code(ctx, &path).await?;
                (String::new(), Some(code), project)
            }
            None => (package.to_owned(), None, None),
        };
        Ok(Self { package, code, project })
    }
}

pub(crate) async fn quantize(ctx: &Context, args: Quantize) -> Result<ExitCode, Error> {
    let on = args.placement.on()?;
    let prepared = PreparedPackage::prepare(ctx, &args.package).await?;
    let lane = match args.recipe {
        Some(recipe) => QuantizeLane::Pinned { name: args.lane, recipe },
        None => QuantizeLane::Auto(args.lane),
    };
    let (code, _, _) = run_prepared(ctx, &args.model, lane, &prepared, on, true).await?;
    Ok(code)
}

pub(crate) async fn run_prepared(
    ctx: &Context,
    model: &str,
    lane: QuantizeLane,
    prepared: &PreparedPackage,
    on: Option<api::calcifer::On>,
    show_next: bool,
) -> Result<(ExitCode, Option<api::machine::CheckpointRef>, Option<String>), Error> {
    let ask = ModelQuantize { model: model.to_owned(), lane, package: prepared.package.clone() };
    let lane = ask.lane.name();
    let run = crate::run::job(ctx, job::MODEL_QUANTIZE, &ask, on, prepared.code.clone(), prepared.project.clone()).await?;
    // Its install, no longer followed: nothing was called.
    let run = if settled(&run) { run } else { carry_out(ctx, run).await? };
    let machine = run.machine.clone().filter(|m| !m.is_empty());
    let checkpoint = (run.status == Status::Completed).then(|| written(&run, lane).cloned()).flatten();
    if !ctx.json && let Some(written) = &checkpoint {
        Record::new().field("checkpoint", format!("{}@{}", written.model_id, written.revision)).field("lane", &written.lane).print(ctx);
        if show_next {
            output::next(ctx, &[&format!("cozy model publish {} <version> {}", written.model_id, written.revision)]);
        }
    }
    Ok((exit_code(&run), checkpoint, machine))
}

/// The checkpoint the run's `lane` output became.
fn written<'a>(run: &'a Run, lane: &str) -> Option<&'a api::machine::CheckpointRef> {
    run.output.iter().filter(|item| item.name == lane).find_map(|item| item.checkpoint.as_ref())
}

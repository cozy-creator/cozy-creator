//! `cozy run`: run a function on a machine, and the verbs over runs. Calcifer resolves, binds and
//! submits a run (`POST /v1/runs`); this module turns arguments into its request and prints.
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    process::ExitCode,
};

use clap::ValueHint;
use clap_complete::ArgValueCompleter;
use api::{
    calcifer::{FileTerm, On, ReleaseArtifactRequest, ReleaseFrom, ReleasedArtifact, Run, RunRequest, Status, Target},
    code::LocalCode,
    error::{Error, Kind},
};
use serde_json::{Map, Value};

use crate::{
    Context, output,
    send::{Paths, Sender},
};
pub(crate) use follow::{carry_out, done, exit_code, follow, handle, job, mint_key, settled};

pub(crate) mod fetch;
mod follow;
pub(crate) mod list;
mod previews;
mod watch;

/// `cozy run --help`'s examples: a YAML request file first, inline inputs as overrides.
const EXAMPLES: &str = "Examples
  cozy run sdxl/generate --input request.yaml
  cozy run sdxl/generate --input request.yaml --model model=stabilityai/sdxl@1.0.0
  cozy run sdxl/generate prompt='a fox in fresh snow' --on local
  cozy run birefnet/remove_background --file image=./character.png

Repeat --model for multiple slots. For the same slot, the last flag overrides earlier flags,
model.<slot>= inputs and the request file.

A run is kept in its project: run these inside one (`cozy new <folder>` makes one).";

#[derive(clap::Args, Debug)]
#[command(args_conflicts_with_subcommands = true, subcommand_negates_reqs = true, arg_required_else_help = true, subcommand_value_name = "ls|show|watch|wait|cancel|retry|release", after_help = EXAMPLES)]
pub(crate) struct Args {
    #[command(subcommand)]
    verb: Option<Verb>,
    #[command(flatten)]
    run: Box<RunArgs>,
}

#[derive(clap::Args, Debug)]
struct RunArgs {
    /// `[org/]pkg[/fn][@release]`, `./pkg.wasm[/fn]`, or `./dir[/fn]`.
    #[arg(required = true, value_name = "TARGET", add = ArgValueCompleter::new(crate::completion::local))]
    target: Option<String>,
    /// Inputs as `key=value`, `key:=json`, `model.<slot>=<ref>`, or files.
    #[arg(value_name = "INPUT", value_hint = ValueHint::FilePath)]
    inputs: Vec<String>,
    /// Run on `local`, a machine, several (`a,b`: whichever finishes first), `any`, or `new:<card>`, a rental at a
    /// price you agree to first (`cozy machine rent` lists the cards). Default: the project's machines (`cozy machine use`), else any.
    #[arg(long = "on", value_name = "MACHINE[,MACHINE]")]
    on: Option<String>,
    /// With --on new:<card>, rent this many GPUs. Refused for existing machines (multi-GPU scheduling is automatic).
    #[arg(long, value_name = "N", value_parser = api::calcifer::gpu_count)]
    gpus: Option<u32>,
    /// Main model precision lane (bf16, fp8 or int8). Auto-selected when omitted.
    #[arg(long, value_parser = api::model_ref::lane)]
    lane: Option<String>,
    /// Select an attention kernel for all models or one `[slot/]component`.
    #[arg(long, value_name = "[[SLOT/]COMPONENT=]KERNEL", value_parser = api::calcifer::attention_pin)]
    attention_kernel: Option<String>,
    // Dev-only (xs-171). The Runtime writes what attention kernels receive on the machine.
    /// Capture attention Q/K/V and every call's shape: a JSON spec or `@FILE`.
    #[arg(long, value_name = "SPEC")]
    attention_capture: Option<String>,
    /// Read inputs from a JSON or YAML file. Inline inputs override it.
    #[arg(long = "input", value_name = "FILE")]
    input_file: Option<PathBuf>,
    /// Attach files with `[NAME=]FILE` or `field.path=FILE`.
    #[arg(long = "file", value_name = "[NAME=]FILE", value_hint = ValueHint::FilePath)]
    assets: Vec<String>,
    /// Set reference-image detail: `label-or-index=auto|low|medium|high`.
    #[arg(long = "file-fidelity", value_name = "FILE=FIDELITY", value_parser = api::calcifer::fidelity)]
    fidelities: Vec<String>,
    /// Override a model slot. Use --describe to list slots.
    #[arg(long = "model", value_name = "SLOT=REF", value_parser = model_override)]
    models: Vec<String>,
    /// Apply a LoRA using `[SLOT=]REF[,STRENGTH]`. Without a strength, its recommended one, else 1.
    #[arg(long = "lora", value_name = "[SLOT=]REF[,STRENGTH]")]
    loras: Vec<String>,
    /// Show the function's inputs and outputs. Runs nothing: inputs given with it are ignored.
    #[arg(long)]
    describe: bool,
    /// Export output copies to this directory. Project locks do not protect exported copies.
    #[arg(short = 'o', long = "output", value_name = "DIR", value_hint = ValueHint::DirPath)]
    output: Option<PathBuf>,
    /// Save previews of what it's making to this directory while it runs.
    #[arg(long, value_name = "DIR", value_hint = ValueHint::DirPath)]
    previews: Option<PathBuf>,
    /// Submit the run and return its ID immediately without waiting for it to finish.
    #[arg(short = 'd', long, conflicts_with_all = ["output", "previews"])]
    detach: bool,
    /// Keep all outputs on the executing machine without downloading them locally.
    #[arg(long, conflicts_with = "output")]
    stays: bool,
    /// Prompt enhancer (`qwen4`, `official`, `native`, `off`, or `<org>/<pkg>/<fn>`).
    #[arg(long = "rewriter", value_name = "ENHANCER")]
    rewriter: Option<String>,
    /// Skip automatic prompt enhancement and send the prompt verbatim.
    ///
    /// MiniMax-H3-Image and P-H3-Image want a full description that also names what is to stay. Without one, a person can vanish from an edit.
    #[arg(long = "no-enhance", visible_alias = "raw")]
    no_enhance: bool,
    /// Acknowledge that your encrypted portable volume key lives only on this computer (`--on new:<card>`).
    #[arg(long)]
    acknowledge_volume_key_loss: bool,
}

impl RunArgs {
    fn terms(&self) -> Vec<String> {
        self.inputs.iter().chain(&self.models).cloned().collect()
    }
}

fn model_override(raw: &str) -> Result<String, String> {
    let (slot, reference) = raw.split_once('=').ok_or("use SLOT=REF")?;
    if slot.trim().is_empty() || reference.trim().is_empty() {
        return Err("SLOT and REF must both be nonempty; use SLOT=REF".to_owned());
    }
    Ok(format!("model.{}={}", slot.trim(), reference.trim()))
}

/// Where one of Calcifer's jobs goes (an install, a download, a quantization): one place, shared by those verbs.
#[derive(clap::Args, Debug, Clone, Default)]
pub(crate) struct Placement {
    /// Run on `local`, a machine name, `any`, or `new:<card>`, a rental (`cozy machine rent` lists the cards and prices).
    #[arg(long = "on", value_name = "MACHINE")]
    on: Option<String>,
}

impl Placement {
    /// Where the run goes when the command says; `local` refused where this OS runs no models itself.
    pub(crate) fn on(&self) -> Result<Option<On>, Error> {
        let Some(on) = &self.on else { return Ok(None) };
        api::calcifer::local_usable(on)?;
        let on = On::from(on.clone());
        api::calcifer::machine_set(std::slice::from_ref(&on))?;
        Ok(Some(on))
    }
}

#[derive(clap::Subcommand, Debug)]
enum Verb {
    /// List this project's runs, newest first.
    #[command(alias = "list")]
    Ls {
        /// Filter by queued, in_progress (running), completed, failed or canceled.
        #[arg(long, value_name = "STATE", value_parser = run_state)]
        state: Option<String>,
        /// Only this package's runs.
        #[arg(long)]
        package: Option<String>,
        /// Filter by machine name, alias, or `local`.
        #[arg(long = "on", value_name = "MACHINE")]
        on: Option<String>,
        /// Show at most N runs (default 20, 0 for all).
        #[arg(long, value_name = "N")]
        limit: Option<u64>,
        /// List every project's runs.
        #[arg(long)]
        all: bool,
    },
    /// Show a run's current state, result, outputs and diagnostics without following.
    Show {
        /// The run's name (`SE-5`, from any folder), its number in this project, or its id.
        run: String,
        /// Export output copies to this directory. Project locks do not protect exported copies.
        #[arg(short = 'o', long = "output", value_name = "DIR", value_hint = ValueHint::DirPath)]
        output: Option<PathBuf>,
    },
    /// Watch a run's progress, result, outputs and logs.
    Watch {
        /// The run's name (`SE-5`, from any folder), its number in this project, or its id.
        run: String,
        /// Show the current state and exit.
        #[arg(long)]
        once: bool,
        /// Export output copies to this directory. Project locks do not protect exported copies.
        #[arg(short = 'o', long = "output", value_name = "DIR", value_hint = ValueHint::DirPath)]
        output: Option<PathBuf>,
        /// Save previews of what it's making to this directory while it runs.
        #[arg(long, value_name = "DIR", value_hint = ValueHint::DirPath)]
        previews: Option<PathBuf>,
    },
    /// Follow a run or render:ID receipt. A timeout leaves the job running and exits 3.
    Wait {
        /// Run name, number, or the render:ID handle from a project receipt.
        handle: String,
        /// Wait at most this long, for example 30s or 2m.
        #[arg(long, value_parser = crate::render::action::timeout)]
        timeout: Option<std::time::Duration>,
    },
    /// Cancel a queued or running run.
    Cancel {
        /// The run's name (`SE-5`, from any folder), its number in this project, or its id.
        run: String,
    },
    /// Run one that failed again, where it finishes soonest now: a box's take on its inputs and seed.
    Retry {
        /// The run's name (`SE-5`, from any folder), its number in this project, or its id.
        run: String,
    },
    /// Release a retained remote artifact lease early (`artifact:sha256:...`, `run:<id>/<output>`, or lease ID).
    Release {
        /// Artifact handle (`artifact:sha256:<hex>`), run output (`run:<id>/<output>`), or lease ID.
        #[arg(value_name = "REF")]
        reference: String,
        /// Machine holding the lease (optional when Calcifer tracks it).
        #[arg(long = "on", value_name = "MACHINE")]
        on: Option<String>,
    },
}

/// A state `run ls` filters on, in any case, with its plain synonyms.
fn run_state(text: &str) -> Result<String, String> {
    match text.to_ascii_lowercase().as_str() {
        state @ ("queued" | "in_progress" | "completed" | "failed" | "canceled") => Ok(state.to_owned()),
        "running" => Ok("in_progress".to_owned()),
        "cancelled" => Ok("canceled".to_owned()),
        _ => Err("use queued, in_progress, completed, failed or canceled".to_owned()),
    }
}

pub(crate) async fn wait_for_run(ctx: &Context, run: &str) -> Result<ExitCode, Error> {
    watch::exec(ctx, run, false, None, None).await
}

pub(crate) async fn exec(ctx: &Context, args: Args) -> Result<ExitCode, Error> {
    match args.verb {
        Some(Verb::Ls {
            state,
            package,
            on,
            limit,
            all,
        }) => {
            let project = if all {
                None
            } else {
                Some(crate::project::identity(ctx).await?.id)
            };
            let query = list::Query { status: state, package, machine: on, project, before: None, limit };
            list::exec(ctx, query).await
        }
        Some(Verb::Show { run, output }) => watch::exec(ctx, &run, true, output.as_deref(), None).await,
        Some(Verb::Watch { run, once, output, previews }) => watch::exec(ctx, &run, once, output.as_deref(), previews.as_deref()).await,
        Some(Verb::Wait { handle, timeout }) => crate::render::action::wait(ctx, &handle, timeout).await,
        Some(Verb::Cancel { run }) => {
            let calcifer = ctx.calcifer().await?;
            let address = crate::calcifer_client::RunAddress::current(ctx, &run).await?;
            let mut run = calcifer.run(&address).await?;
            if !follow::settled(&run) {
                run = calcifer.cancel(&crate::calcifer_client::RunAddress::of(&run)).await?;
            }
            follow::record(ctx, &run)?;
            Ok(ExitCode::SUCCESS)
        }
        Some(Verb::Retry { run }) => retry(ctx, &run).await,
        Some(Verb::Release { reference, on }) => release(ctx, &reference, on.as_deref()).await,
        None => run(ctx, *args.run).await,
    }
}

/// `cozy run retry` (cl-1085): a run that failed asked again, placed as a run naming no machine is, so never on one that ended. A box's
/// take is followed as `cozy render` follows it; another run as `cozy run` follows it.
async fn retry(ctx: &Context, run: &str) -> Result<ExitCode, Error> {
    let calcifer = ctx.calcifer().await?;
    let held = calcifer.run(&crate::calcifer_client::RunAddress::current(ctx, run).await?).await?;
    let Some(project) = held.project_id.clone() else {
        return Err(Error::new(Kind::Usage, "retry_no_project", format!("{} is Calcifer's own work, not a run to retry", held.name)));
    };
    if held.short() {
        anstream::eprintln!("note: {} is made again from its first segment on", held.name);
    }
    let id = held.id.to_string();
    let at = crate::calcifer_client::path(&["v1", "projects", &project, "runs", &id, "retry"]);
    // The project's stream, from before the ask: a take it renders is followed with nothing missed.
    let watching = crate::render::Watching::begin(ctx, &project).await?;
    loop {
        let retried: api::calcifer::project::Retried = calcifer.post(&at, &serde_json::json!({}), Some(&mint_key())).await?;
        match retried {
            api::calcifer::project::Retried::Render(asked) => return watching.follow(*asked).await,
            // Its package made ready first, then asked again under a key of its own.
            api::calcifer::project::Retried::Run(submitted) if submitted.preparing => {
                let install = follow::settle(ctx, submitted.run).await?;
                if !settled(&install) {
                    return Ok(exit_code(&install));
                }
            }
            api::calcifer::project::Retried::Run(submitted) => {
                let run = follow(ctx, submitted.run).await?;
                say_saved(ctx, &run);
                return Ok(exit_code(&run));
            }
        }
    }
}


/// `cozy run release <ref>`: explicitly release a remote artifact lease early (`DELETE /v1/artifacts/lease/{id}`).
async fn release(ctx: &Context, reference: &str, on: Option<&str>) -> Result<ExitCode, Error> {
    let calcifer = ctx.calcifer().await?;
    let project = crate::project::identity(ctx).await.ok().map(|p| p.id);
    let req = ReleaseArtifactRequest {
        reference: reference.to_owned(),
        machine: on.map(str::to_owned),
        project,
    };
    let released: ReleasedArtifact = calcifer.post("/v1/artifacts/release", &req, None).await?;
    if ctx.json {
        output::json(&released);
    } else {
        for lease in &released.released {
            match &lease.artifact {
                Some(artifact) => output::say(
                    ctx,
                    &format!("Released {artifact} (lease {}) on {}", lease.lease_id, lease.machine),
                ),
                None => output::say(
                    ctx,
                    &format!("Released lease {} on {}", lease.lease_id, lease.machine),
                ),
            }
        }
    }
    Ok(ExitCode::SUCCESS)
}

/// If `raw` matches a node in `project_id` (case/hyphen-insensitively, matching Calcifer's `name_key`),
/// return its canonical node name. Only checks bare identifiers without `/` or `@`.
async fn project_node(ctx: &Context, project_id: &str, raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.contains('/') || trimmed.contains('@') {
        return None;
    }
    let calcifer = ctx.calcifer().await.ok()?;
    let state: api::calcifer::project::State = calcifer
        .get(&crate::calcifer_client::path(&["v1", "projects", project_id]))
        .await
        .ok()?;
    let wanted = trimmed.replace('-', "_").to_ascii_lowercase();
    state
        .assets
        .into_iter()
        .find(|asset| asset.name.replace('-', "_").to_ascii_lowercase() == wanted)
        .map(|asset| asset.name)
}

fn node_instead_of_package_error(node: &str, next: String) -> Error {
    Error::new(
        Kind::Usage,
        "target_is_project_node",
        format!("{node} is a node in this project, not a Hub package."),
    )
    .next(next)
}

async fn run(ctx: &Context, args: RunArgs) -> Result<ExitCode, Error> {
    let cwd = std::env::current_dir()
        .map_err(|e| Error::new(Kind::Internal, "cwd", format!("the working directory: {e}")))?;
    let written = args.target.clone().unwrap_or_default();
    let inputs = !args.inputs.is_empty() || !args.models.is_empty() || args.input_file.is_some();
    if args.describe {
        // A describe reads the function and runs nothing: what only a run reads is left out, said once (cl-1317).
        let for_a_run = inputs
            || !args.assets.is_empty()
            || !args.loras.is_empty()
            || !args.fidelities.is_empty()
            || args.gpus.is_some()
            || args.lane.is_some()
            || args.attention_kernel.is_some()
            || args.attention_capture.is_some()
            || args.output.is_some()
            || args.previews.is_some()
            || args.detach
            || args.stays;
        if for_a_run {
            output::warn(&format!("--describe runs nothing, so Cozy ignored what was given to run it with. Leave out --describe to run {written}."));
        }
        return match local(ctx, &written, &cwd)? {
            None => match describe(ctx, &written, None, args.on.as_deref(), None).await {
                Err(e) if e.code == "package_not_found" => {
                    if let Ok(addr) = crate::project::address(ctx).await
                        && let Some(node) = project_node(ctx, &addr.id, &written).await
                    {
                        return Err(node_instead_of_package_error(&node, format!("cozy get {node}")));
                    }
                    Err(e)
                }
                other => other,
            },
            Some((package, function)) => {
                let (code, project) = Sender::local_code(ctx, &package).await?;
                describe(ctx, &function.unwrap_or_default(), Some(&code), args.on.as_deref(), project.as_deref()).await
            }
        };
    }
    let within = crate::project::for_run(ctx).await?;
    let sender = Sender::for_project(ctx, &within).await?;
    // Local code goes by content: the target is then the function it names.
    let (target, code, package) = match local(ctx, &written, &cwd)? {
        Some((package, function)) => (function.unwrap_or_default(), Some(sender.code(&package).await?), Some(package)),
        None => (written, None, None),
    };
    // Inside a project, `cozy run <node>` recognizes project nodes first (unless `<node>` is a known built-in package).
    if code.is_none()
        && api::builtins::find(&target).is_none()
        && let Some(node) = project_node(ctx, &within, &target).await
    {
        let render_only = !inputs
            && args.assets.is_empty()
            && args.loras.is_empty()
            && args.fidelities.is_empty()
            && args.lane.is_none()
            && args.attention_kernel.is_none()
            && args.attention_capture.is_none()
            && args.output.is_none()
            && args.previews.is_none()
            && !args.stays;
        if render_only {
            if !ctx.json {
                anstream::eprintln!("note: {node} is a project node; rendering it (same as `cozy render {node}`)");
            }
            return crate::render::render_node(
                ctx,
                node,
                args.on,
                args.gpus,
                args.detach,
                args.rewriter,
                args.no_enhance,
                args.acknowledge_volume_key_loss,
            )
            .await;
        }
        return Err(node_instead_of_package_error(&node, format!("cozy render {node}")));
    }
    // A named function with default inputs still runs; an unnamed package lists its functions.
    if !inputs && args.assets.is_empty() {
        let described = match self::target(ctx, &target, code.as_ref(), args.on.as_deref(), Some(&within)).await {
            Ok(described) => described,
            Err(e) if e.code == "package_not_found" => {
                if let Some(node) = project_node(ctx, &within, &target).await {
                    return Err(node_instead_of_package_error(&node, format!("cozy render {node}")));
                }
                return Err(e);
            }
            Err(e) => return Err(e),
        };
        if described.contract.is_none() {
            print_functions(ctx, &described);
            return Ok(ExitCode::SUCCESS);
        }
    }
    let ask = request(ctx, &args, target.clone(), code.clone(), &cwd, within.clone()).await?;
    match send(ctx, ask, package.as_deref(), args.previews.as_deref(), args.detach).await {
        // A package's functions, when the run names none and gives it nothing.
        Err(e) if e.code == "function_unnamed" && !inputs => functions(ctx, &target, code.as_ref(), args.on.as_deref(), Some(&within)).await,
        Err(e) if e.code == "package_not_found" => {
            if let Some(node) = project_node(ctx, &within, &target).await {
                return Err(node_instead_of_package_error(&node, format!("cozy render {node}")));
            }
            Err(e)
        }
        Err(e) => Err(e),
        Ok(SubmittedRun::Detached(run)) => {
            follow::record(ctx, &run)?;
            Ok(match run.status {
                Status::Failed | Status::Canceled => ExitCode::FAILURE,
                _ => ExitCode::SUCCESS,
            })
        }
        Ok(SubmittedRun::Followed(run)) => {
            if let Some(dir) = &args.output {
                downloaded(ctx, &run, dir).await?;
            }
            say_saved(ctx, &run);
            Ok(exit_code(&run))
        }
    }
}

/// `--output`: its outputs downloaded into `dir`, each said where it went.
pub(crate) async fn downloaded(ctx: &Context, run: &Run, dir: &Path) -> Result<(), Error> {
    for (name, path) in fetch::outputs(ctx, run, dir).await? {
        if !ctx.json {
            output::say(ctx, &format!("{name}: {}", output::link(ctx, &std::path::absolute(&path).unwrap_or(path.clone()))));
        }
    }
    Ok(())
}

/// One line per file a run left in its project: where it is from here, `Saved: files/65b436….webp`.
pub(crate) fn say_saved(ctx: &Context, run: &Run) {
    let Some(project) = run.project.as_ref().filter(|_| !ctx.json) else { return };
    let landed: Vec<_> = follow::for_people(run).into_iter().filter(|output| output.url.is_some() && output.sha256.is_some()).collect();
    let here = std::env::current_dir().unwrap_or_default();
    for file in landed.iter().filter_map(|output| output.file.as_ref()) {
        match from_here(&here, file) {
            Some(path) => println!("Saved: {}", path.display()),
            None => println!("Saved in project {project}: {file}"),
        }
    }
    if landed.iter().any(|output| output.file.is_none()) {
        println!("Saved in this project: see it with `cozy open`");
    }
}

/// `file`, a path in a project's folder, from `here`, that folder or one below it. None: it isn't there.
fn from_here(here: &Path, file: &str) -> Option<PathBuf> {
    let file: PathBuf = file.split('/').collect();
    let up = here.ancestors().position(|folder| folder.join(&file).is_file())?;
    Some(std::iter::repeat_n(PathBuf::from(".."), up).collect::<PathBuf>().join(file))
}

/// The package (a `cozy.package/1` folder or `.wasm` module) and function `raw` names when it is local code here (`./dir[/fn]`, `./pkg.wasm[/fn]`): it goes
/// by content, as Calcifer reads no client's folder. A path that names neither is refused.
pub(crate) fn local(ctx: &Context, raw: &str, cwd: &Path) -> Result<Option<(PathBuf, Option<String>)>, Error> {
    let Some(path) = api::target::local(raw, cwd, &ctx.user_home) else { return Ok(None) };
    let found = api::code::split(&path).ok_or_else(|| {
        Error::new(Kind::NotFound, "target_not_found", format!("Package directory or `.wasm` module not found: {raw}"))
            .remedy("Run `cozy package build` to build a `cozy.package/1` package directory.")
    })?;
    Ok(Some(found))
}

/// The request `args` make of `target` (of `code`, when it's local), with every file and folder it names here sent first.
async fn request(ctx: &Context, args: &RunArgs, target: String, code: Option<LocalCode>, cwd: &Path, project: String) -> Result<RunRequest, Error> {
    let sender = Sender::for_project(ctx, &project).await?;
    let mut paths = Paths::new(&sender);
    for term in &args.inputs {
        term_paths(&mut paths, term, cwd).await?;
    }
    let mut files: Vec<FileTerm> = args.assets.iter().map(|raw| FileTerm::parse(raw)).collect();
    let mut terms = args.terms();
    validate_cli_terms(&terms, &files)?;
    for file in &files {
        paths.add(&file.file, cwd, false, "--file").await?;
    }
    let mut input = match &args.input_file {
        Some(file) => {
            let (input, dir) = read_input(ctx, file, cwd)?;
            sender.independent(&api::target::spelled(&file.to_string_lossy(), cwd, &ctx.user_home), false).await?;
            paths.add_all(&Value::Object(input.clone()), &dir, &format!("--input {}", file.display())).await?;
            Some(input)
        }
        None => None,
    };
    apply_inline_file_bindings(&mut terms, &mut input, &mut files, |written| {
        paths.file_digest(written).map(|d| d.to_string())
    })?;
    let on = args.on.as_deref().map(api::calcifer::on_set).transpose()?.unwrap_or_default();
    validate_run_gpus(&on, args.gpus)?;
    Ok(RunRequest {
        target,
        code,
        // None: Calcifer's to say, the project's machines, else by what this OS runs and the machines there are.
        on,
        hub: ctx.hub().to_string(),
        input,
        input_text: None,
        terms,
        files,
        fidelities: args.fidelities.clone(),
        loras: args.loras.clone(),
        paths: paths.sent(),
        gpus: args.gpus,
        lane: args.lane.clone(),
        attention_kernel: args.attention_kernel.clone(),
        attention_capture: args.attention_capture.as_deref().map(|spec| capture(ctx, spec, cwd)).transpose()?,
        warm: None,
        project: Some(project),
        recipes: false,
        agreed: None,
        acknowledge_volume_key_loss: args.acknowledge_volume_key_loss,
        stays: args.stays,
        rewriter: args.rewriter.clone(),
        no_enhance: args.no_enhance,
        ..RunRequest::default()
    })
}

/// Binds `--file NAME=PATH` and `--file field.path=PATH` attachments into inline structured JSON
/// (`key:=<json>` terms and `--input` objects) before submit (`cl-1421`):
/// - A reference item whose `file`/`image` names an attached `--file NAME=PATH` key is rewritten
///   to that attached file's `sha256:<hex>` digest.
/// - A dotted `--file field.path=PATH` (including numeric array indices such as
///   `prompt.references.0.file`) merges its digest into the matching inline JSON object
///   instead of being wiped out by `key:=<json>`.
fn apply_inline_file_bindings(
    terms: &mut [String],
    input: &mut Option<Map<String, Value>>,
    files: &mut Vec<FileTerm>,
    resolve_digest: impl Fn(&str) -> Option<String>,
) -> Result<(), Error> {
    if files.is_empty() {
        return Ok(());
    }
    let resolved_value = |file: &str| -> Option<String> {
        resolve_digest(file).or_else(|| {
            let trimmed = file.trim();
            (trimmed.starts_with("sha256:") || api::ids::ArtifactRef::parse(trimmed).is_some())
                .then(|| trimmed.to_owned())
        })
    };

    let mut named: BTreeMap<String, (usize, String)> = BTreeMap::new();
    let mut dotted: Vec<(usize, Vec<String>, String)> = Vec::new();
    for (idx, ft) in files.iter().enumerate() {
        let Some(name) = ft.name.as_deref().map(str::trim).filter(|s| !s.is_empty()) else {
            continue;
        };
        let Some(val) = resolved_value(&ft.file) else {
            continue;
        };
        if name.contains('.') {
            let parts: Vec<String> = name.split('.').map(str::to_owned).collect();
            if parts.iter().all(|p| !p.is_empty()) {
                dotted.push((idx, parts, val));
            }
        } else {
            named.insert(name.to_owned(), (idx, val));
        }
    }

    let mut consumed: BTreeSet<usize> = BTreeSet::new();

    // 1. Rewrite inline reference `file`/`image` keys that name a `--file NAME=PATH` attachment.
    if !named.is_empty() {
        for term in terms.iter_mut() {
            let Some((key, raw)) = split_structured_term(term) else {
                continue;
            };
            let Ok(mut value) = serde_json::from_str::<Value>(raw) else {
                continue;
            };
            if rewrite_named_refs_in_value(&mut value, &named, &mut consumed) {
                *term = format!("{key}:={value}");
            }
        }
        if let Some(map) = input.as_mut() {
            for value in map.values_mut() {
                rewrite_named_refs_in_value(value, &named, &mut consumed);
            }
        }
    }

    // 2. Merge `--file field.path=PATH` into a matching inline `key:=<json>` term or `--input` field.
    for (file_idx, parts, value_str) in dotted {
        let root = &parts[0];
        let rest = &parts[1..];
        let matched_term = terms.iter_mut().rev().find(|term| {
            split_structured_term(term)
                .is_some_and(|(k, _)| k.eq_ignore_ascii_case(root))
        });
        if let Some(term) = matched_term {
            let (key, raw) = split_structured_term(term).expect("matched structured term");
            let key = key.to_owned();
            if let Ok(mut parsed) = serde_json::from_str::<Value>(raw) {
                set_inline_json_path(&mut parsed, rest, Value::String(value_str.clone()), &parts.join("."))?;
                *term = format!("{key}:={parsed}");
                consumed.insert(file_idx);
                continue;
            }
        }
        if let Some(map) = input.as_mut()
            && let Some((_, existing)) = map
                .iter_mut()
                .find(|(k, _)| k.eq_ignore_ascii_case(root))
            && (existing.is_object() || existing.is_array())
        {
            set_inline_json_path(existing, rest, Value::String(value_str), &parts.join("."))?;
            consumed.insert(file_idx);
        }
    }

    if !consumed.is_empty() {
        let mut idx = 0;
        files.retain(|_| {
            let keep = !consumed.contains(&idx);
            idx += 1;
            keep
        });
    }
    Ok(())
}

fn split_structured_term(term: &str) -> Option<(&str, &str)> {
    let colon = term.find(":=")?;
    let equals = term.find('=')?;
    (equals == colon + 1).then_some((&term[..colon], &term[colon + 2..]))
}

/// Rejects JSON-looking `prompt=` scalars (missing `:=`) and empty `--file =path` names early.
fn validate_cli_terms(terms: &[String], files: &[FileTerm]) -> Result<(), Error> {
    for term in terms {
        if split_structured_term(term).is_some() { continue; }
        let Some((key, raw)) = term.split_once('=') else { continue };
        let trimmed = raw.trim();
        if key.trim().eq_ignore_ascii_case("prompt")
            && trimmed.starts_with('{') && trimmed.ends_with('}')
            && serde_json::from_str::<Value>(trimmed).is_ok_and(|v| {
                v.as_object().is_some_and(|o| o.contains_key("text") || o.contains_key("references"))
            })
        {
            return Err(Error::new(
                Kind::Usage, "prompt_needs_structured_operator",
                format!("`{key}=…` received a JSON prompt object as a plain string; use `{key}:=<json>`."),
            ).remedy(format!("Rewrite `{key}=…` as `{key}:=…`.")));
        }
    }
    for ft in files {
        if ft.name.as_deref().is_some_and(|n| n.trim().is_empty()) {
            return Err(Error::new(
                Kind::Usage, "file_field_empty",
                format!("Empty parameter name in `--file ={}`; use `--file <field>=<path>` or `--file <path>`.", ft.file),
            ));
        }
    }
    Ok(())
}

fn rewrite_named_refs_in_value(
    value: &mut Value,
    named: &BTreeMap<String, (usize, String)>,
    consumed: &mut BTreeSet<usize>,
) -> bool {
    let mut changed = false;
    match value {
        Value::Object(obj) => {
            if let Some(refs) = obj.get_mut("references") {
                changed |= rewrite_refs_collection(refs, named, consumed);
            } else if obj.contains_key("file") || obj.contains_key("image") {
                changed |= rewrite_ref_item(obj, named, consumed);
            }
        }
        Value::Array(_) => {
            changed |= rewrite_refs_collection(value, named, consumed);
        }
        _ => {}
    }
    changed
}

fn rewrite_refs_collection(
    refs: &mut Value,
    named: &BTreeMap<String, (usize, String)>,
    consumed: &mut BTreeSet<usize>,
) -> bool {
    let mut changed = false;
    match refs {
        Value::Array(items) => {
            for item in items {
                if let Value::Object(obj) = item {
                    changed |= rewrite_ref_item(obj, named, consumed);
                }
            }
        }
        Value::Object(map) => {
            for item in map.values_mut() {
                if let Value::Object(obj) = item {
                    changed |= rewrite_ref_item(obj, named, consumed);
                }
            }
        }
        _ => {}
    }
    changed
}

fn rewrite_ref_item(
    obj: &mut Map<String, Value>,
    named: &BTreeMap<String, (usize, String)>,
    consumed: &mut BTreeSet<usize>,
) -> bool {
    let is_text = obj
        .get("type")
        .and_then(Value::as_str)
        .is_some_and(|t| t.eq_ignore_ascii_case("text"));
    if is_text {
        return false;
    }
    let mut changed = false;
    for key in ["file", "image"] {
        if let Some(Value::String(current)) = obj.get_mut(key)
            && let Some((file_idx, digest)) = named.get(current.trim())
        {
            *current = digest.clone();
            consumed.insert(*file_idx);
            changed = true;
        }
    }
    changed
}

fn set_inline_json_path(
    root: &mut Value,
    parts: &[String],
    value: Value,
    full_path: &str,
) -> Result<(), Error> {
    let mut node = root;
    for part in parts {
        if node.is_null() {
            *node = match part.parse::<usize>() {
                Ok(_) => Value::Array(Vec::new()),
                Err(_) => Value::Object(Map::new()),
            };
        }
        node = match node {
            Value::Array(list) => {
                let index: usize = part.parse().map_err(|_| {
                    Error::new(
                        Kind::Validation,
                        "asset_path_malformed",
                        format!("{part:?} is not a list position in {full_path}"),
                    )
                })?;
                if list.len() <= index {
                    list.resize(index + 1, Value::Null);
                }
                &mut list[index]
            }
            Value::Object(object) => object.entry(part.clone()).or_insert(Value::Null),
            _ => {
                return Err(Error::new(
                    Kind::Validation,
                    "asset_path_malformed",
                    format!("{full_path} crosses a value that is not an object or list"),
                ));
            }
        };
    }
    *node = value;
    Ok(())
}

/// `--gpus` is strictly for provisioning a new rental (`--on new:<card>`); runtime
/// multi-GPU parallelism on existing machines is selected automatically.
pub(crate) fn validate_run_gpus(on: &[On], gpus: Option<u32>) -> Result<(), Error> {
    if gpus.is_some() && !matches!(on, [On::New(_)]) {
        return Err(Error::new(
            Kind::Usage,
            "gpus_requires_new",
            "--gpus only sets the GPU count when renting a new machine with --on new:<card>; multi-GPU execution on existing machines is automatic.",
        )
        .next("cozy machine rent"));
    }
    Ok(())
}

/// What a term may name here: itself (a positional file), its value (`key=value`, a folder too), or the strings of its JSON (`key:=<json>`).
async fn term_paths(paths: &mut Paths<'_, '_>, term: &str, cwd: &Path) -> Result<(), Error> {
    paths.add(term, cwd, false, "the command line").await?;
    match (term.find(":="), term.find('=')) {
        (Some(colon), Some(equals)) if equals == colon + 1 => {
            if let Ok(value) = serde_json::from_str::<Value>(&term[colon + 2..]) {
                paths.add_all(&value, cwd, "the command line").await?;
            }
        }
        (_, Some(equals)) if !term[..equals].starts_with("model.") => paths.add(&term[equals + 1..], cwd, true, "the command line").await?,
        _ => {}
    }
    Ok(())
}

/// `--input FILE`: JSON, or YAML by its name or when it is not JSON, holding one object; and its folder, where the files it names start.
fn read_input(ctx: &Context, file: &Path, cwd: &Path) -> Result<(Map<String, Value>, PathBuf), Error> {
    let path = api::target::spelled(&file.to_string_lossy(), cwd, &ctx.user_home);
    let what = format!("--input {}", file.display());
    let text = std::fs::File::open(&path).and_then(|mut file| crate::util::read_text(&mut file)).map_err(|e| {
        Error::new(Kind::NotFound, "input_unreadable", format!("Cannot read {what}: {e}"))
    })?;
    let yaml = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("yaml") || e.eq_ignore_ascii_case("yml"));
    let loaded = match serde_json::from_str(&text) {
        Ok(value) if !yaml => value,
        _ => api::yaml::to_json(&text).map_err(|e| Error::new(Kind::Validation, "input_invalid", format!("{what}: {e}")))?,
    };
    let Value::Object(loaded) = loaded else {
        return Err(Error::new(Kind::Validation, "input_invalid", format!("{what} must contain a JSON or YAML object"))
            .next("cozy run --help"));
    };
    Ok((loaded, path.parent().map_or_else(|| cwd.to_owned(), Path::to_owned)))
}

/// `--attention-capture`'s spec (dev-only): JSON, inline or `@FILE`, sent compact; the Runtime judges its fields.
fn capture(ctx: &Context, spec: &str, cwd: &Path) -> Result<String, Error> {
    let text = match spec.strip_prefix('@') {
        Some(file) => std::fs::read_to_string(api::target::spelled(file, cwd, &ctx.user_home)).map_err(|e| {
            Error::new(Kind::NotFound, "attention_capture_unreadable", format!("Cannot read --attention-capture {spec}: {e}"))
        })?,
        None => spec.to_owned(),
    };
    match serde_json::from_str::<Value>(&text) {
        Ok(value @ Value::Object(_)) => Ok(value.to_string()),
        _ => Err(Error::new(Kind::Validation, "attention_capture_invalid", "--attention-capture takes a JSON object or @FILE")),
    }
}

enum SubmittedRun {
    /// Submitted with `-d`/`--detach`: caller explicitly asked not to block following.
    Detached(Run),
    /// Followed to completion (or interrupted mid-follow / mid-prepare).
    Followed(Run),
}

/// Submits `ask` under a key minted for it (its seed derives from it) and follows the run unless
/// `detach` is set. Local code not yet ready on its machine is installed first: that run is
/// followed, then the same request goes again under the same key.
async fn send(
    ctx: &Context,
    mut ask: RunRequest,
    _package: Option<&Path>,
    previews: Option<&Path>,
    detach: bool,
) -> Result<SubmittedRun, Error> {
    let key = follow::mint_key();
    loop {
        let submitted = follow::submit_request(ctx, &mut ask, &key).await?;
        if !submitted.preparing {
            if detach {
                return Ok(SubmittedRun::Detached(submitted.run));
            }
            return previewed(ctx, submitted.run, previews).await.map(SubmittedRun::Followed);
        }
        let install = follow::settle(ctx, submitted.run).await?;
        if !settled(&install) {
            // Following stopped: the install goes on, and nothing is called.
            return Ok(SubmittedRun::Followed(install));
        }
        // cozy updated itself for it (cl-978): the run goes on as the new cozy.
        crate::update::after_update(ctx, &install)?;
    }
}

/// Follows `run`, saving its previews into `previews` meanwhile when asked (`--previews`).
pub(crate) async fn previewed(ctx: &Context, run: Run, previews: Option<&Path>) -> Result<Run, Error> {
    let saving = match previews {
        Some(dir) => Some(previews::Saving::start(ctx.calcifer().await?, &run, dir)?),
        None => None,
    };
    let ended = follow(ctx, run).await;
    if let Some(saving) = saving {
        saving.end(ctx);
    }
    ended
}

/// `GET /v1/targets`: the target's function's contract, or its package's functions.
async fn describe(ctx: &Context, raw: &str, code: Option<&LocalCode>, on: Option<&str>, project: Option<&str>) -> Result<ExitCode, Error> {
    let target = target(ctx, raw, code, on, project).await?;
    match (&target.contract, &target.request) {
        // With --full, its package's interface document too, as a package's functions carry it (`print_functions`).
        (Some(_), Some(request)) if ctx.json && ctx.full => {
            let mut request = request.clone();
            if let Some(fields) = request.as_object_mut() {
                fields.insert("interface".into(), target.interface.clone());
            }
            output::json(&request)
        }
        (Some(_), Some(request)) if ctx.json => output::json(request),
        (Some(contract), _) => anstream::print!("{contract}"),
        _ => print_functions(ctx, &target),
    }
    Ok(ExitCode::SUCCESS)
}

/// `cozy run [org/]pkg`: the package's public functions.
async fn functions(ctx: &Context, raw: &str, code: Option<&LocalCode>, on: Option<&str>, project: Option<&str>) -> Result<ExitCode, Error> {
    print_functions(ctx, &target(ctx, raw, code, on, project).await?);
    Ok(ExitCode::SUCCESS)
}

async fn target(ctx: &Context, raw: &str, code: Option<&LocalCode>, on: Option<&str>, project: Option<&str>) -> Result<Target, Error> {
    let tree = code.map(|code| code.tree.to_string());
    let mut query = vec![("target", raw), ("hub", ctx.hub().as_str())];
    query.extend(on.map(|on| ("on", on)));
    query.extend(tree.as_deref().map(|tree| ("tree", tree)));
    query.extend(code.map(|code| ("at", code.at.as_str())).filter(|(_, at)| !at.is_empty()));
    query.extend(project.map(|project| ("project", project)));
    let path = if project.is_some() { "/v1/project-targets" } else { "/v1/targets" };
    ctx.calcifer().await?.get_query(path, &query).await
}

/// A package's functions, and what each does. Its recipes are not functions: `cozy model
/// quantize` runs them.
fn print_functions(ctx: &Context, target: &Target) {
    let (package, release) = (&target.package, &target.release);
    let from = (target.release_from != ReleaseFrom::Local).then(|| target.release_from.to_string());
    if ctx.json {
        let mut document = serde_json::json!({
            "package": package, "release": release, "release_from": from, "summary": target.summary,
            "functions": target.functions,
        });
        // With --full, its interface document: each function's model slots and the release each names by default.
        if ctx.full {
            document["interface"] = target.interface.clone();
        }
        output::json(&document);
        return;
    }
    let shown_package = api::target::display_package(package);
    let mut table = output::Table::new(ctx, ["FUNCTION", "DESCRIPTION"]);
    for row in &target.functions {
        table = table.row([row.function.as_str(), row.description.as_str()]);
    }
    if target.functions.is_empty() {
        table = table.note(format!("{shown_package} has no functions: its recipes run through cozy model quantize"));
    }
    let from = from.map(|from| format!(" ({from})")).unwrap_or_default();
    let summary = match target.summary.is_empty() {
        true => String::new(),
        false => format!(": {}", target.summary),
    };
    table.note(format!("{shown_package} {release}{from}{summary}")).print();
    output::next(ctx, &target.next.iter().map(String::as_str).collect::<Vec<_>>());
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn a_saved_file_is_named_from_where_the_person_stands() {
        let dir = tempfile::tempdir().unwrap();
        let below = dir.path().join("notes").join("old");
        std::fs::create_dir_all(&below).unwrap();
        std::fs::create_dir_all(dir.path().join("files")).unwrap();
        assert_eq!(from_here(dir.path(), "files/a.webp"), None);
        std::fs::write(dir.path().join("files").join("a.webp"), "a picture").unwrap();
        assert_eq!(from_here(dir.path(), "files/a.webp"), Some(Path::new("files").join("a.webp")));
        assert_eq!(from_here(&below, "files/a.webp"), Some(Path::new("..").join("..").join("files").join("a.webp")));
    }

    /// cl-1585: a file of an encrypted project goes into no plain project's run, whichever way it's named; into one of its own it does.
    #[tokio::test]
    async fn a_run_takes_an_encrypted_projects_file_only_where_it_stays_encrypted() {
        let dir = tempfile::tempdir().unwrap();
        let dir = std::fs::canonicalize(dir.path()).unwrap();
        for name in ["film", "plain"] {
            std::fs::create_dir(dir.join(name)).unwrap();
            std::fs::write(dir.join(name).join("request.yaml"), "prompt: some words\n").unwrap();
        }
        std::fs::write(dir.join("film/a.png"), "png").unwrap();
        let (ctx, _) = crate::send::tests::two_encrypted_and_a_plain_project(&dir);
        let ask = async |project: &str, given: &[&str]| {
            let parsed = Command::try_parse_from(["run", "sdxl/generate"].iter().chain(given)).unwrap();
            request(&ctx, &parsed.args.run, "sdxl/generate".into(), None, &dir.join(project), project.into()).await
        };
        for given in [["--file", "../film/a.png"].as_slice(), &["image=../film/a.png"], &["refs:=[\"../film/a.png\"]"], &["--input", "../film/request.yaml"]] {
            assert_eq!(ask("plain", given).await.unwrap_err().code, "project_source_scope", "{given:?}");
            ask("film", given).await.unwrap();
        }
        ask("plain", &["--input", "request.yaml"]).await.unwrap();
    }

    #[derive(Parser, Debug)]
    struct Command {
        #[command(flatten)]
        args: Args,
    }

    #[test]
    fn model_flags_follow_legacy_terms_and_keep_order() {
        let parsed = Command::try_parse_from([
            "run", "sdxl/generate", "--input", "request.yaml", "model.model=legacy",
            "--model", "model=first", "--model", "decoder=other", "--model", "model=last",
        ]).unwrap();
        assert_eq!(parsed.args.run.input_file.as_deref(), Some(Path::new("request.yaml")));
        assert_eq!(parsed.args.run.terms(), [
            "model.model=legacy", "model.model=first", "model.decoder=other", "model.model=last",
        ]);
    }

    #[test]
    fn model_flags_require_a_slot_and_reference() {
        for invalid in ["model", "=ref", "model=", " =ref", "model= "] {
            let error = Command::try_parse_from(["run", "sdxl/generate", "--model", invalid]).unwrap_err();
            assert_eq!(error.kind(), clap::error::ErrorKind::ValueValidation);
        }
        assert_eq!(model_override(" called.model = owner/model@1.0 ").unwrap(), "model.called.model=owner/model@1.0");
    }

    #[test]
    fn retired_run_flags_are_rejected() {
        for flag in ["--estimate", "--warm"] {
            let error = Command::try_parse_from(["run", "sdxl/generate", flag]).unwrap_err();
            assert_eq!(error.kind(), clap::error::ErrorKind::UnknownArgument);
        }
    }

    #[test]
    fn detach_flag_parses_short_and_long_and_conflicts_with_output_and_previews() {
        for flag in ["-d", "--detach"] {
            let parsed = Command::try_parse_from(["run", "sdxl/generate", flag]).unwrap();
            assert!(parsed.args.run.detach);
        }
        let err = Command::try_parse_from(["run", "sdxl/generate", "-d", "-o", "./out"]).unwrap_err();
        assert_eq!(err.kind(), clap::error::ErrorKind::ArgumentConflict);
        let err = Command::try_parse_from(["run", "sdxl/generate", "--detach", "--previews", "./prev"]).unwrap_err();
        assert_eq!(err.kind(), clap::error::ErrorKind::ArgumentConflict);
    }

    #[test]
    fn run_show_subcommand_parses() {
        let parsed = Command::try_parse_from(["run", "show", "SE-5", "-o", "./out"]).unwrap();
        assert!(matches!(
            parsed.args.verb,
            Some(Verb::Show { ref run, output: Some(ref dir) }) if run == "SE-5" && dir == Path::new("./out")
        ));
    }

    #[test]
    fn stays_flag_parses_and_conflicts_with_output() {
        let parsed = Command::try_parse_from(["run", "sdxl/generate", "--stays", "prompt=a fox"]).unwrap();
        assert!(parsed.args.run.stays);
        let err = Command::try_parse_from(["run", "sdxl/generate", "--stays", "-o", "./out"]).unwrap_err();
        assert_eq!(err.kind(), clap::error::ErrorKind::ArgumentConflict);
    }

    #[test]
    fn run_release_subcommand_parses() {
        let parsed = Command::try_parse_from(["run", "release", "lease-abc123", "--on", "pod-a"]).unwrap();
        assert!(matches!(
            parsed.args.verb,
            Some(Verb::Release { ref reference, on: Some(ref machine) })
                if reference == "lease-abc123" && machine == "pod-a"
        ));
    }

    #[test]
    fn inline_file_bindings_rewrite_named_refs_and_merge_dotted_paths() {
        let digest = format!("sha256:{}", "a".repeat(64));
        let resolve = |p: &str| (p == "inputs/a1.webp").then(|| digest.clone());

        // 1. `--file a1=inputs/a1.webp` rewrites `"file":"a1"` inside inline `prompt:=...`.
        let mut terms = vec![
            r#"prompt:={"text":"edit <a1>","references":[{"key":"a1","type":"image","file":"a1","role":"edit"}]}"#.to_owned(),
        ];
        let mut input = None;
        let mut files = vec![FileTerm::parse("a1=inputs/a1.webp")];
        apply_inline_file_bindings(&mut terms, &mut input, &mut files, resolve).unwrap();
        let (_, json_str) = split_structured_term(&terms[0]).unwrap();
        let parsed: Value = serde_json::from_str(json_str).unwrap();
        assert_eq!(parsed["references"][0]["file"], digest);
        assert_eq!(parsed["references"][0]["role"], "edit");
        assert!(files.is_empty(), "consumed named file should not produce duplicate FileTerm");

        // 2. `--file prompt.references.0.file=inputs/a1.webp` merges into inline JSON without wiping sibling fields.
        let mut terms = vec![
            r#"prompt:={"text":"edit <a1>","references":[{"key":"a1","type":"image","role":"edit"}]}"#.to_owned(),
        ];
        let mut files = vec![FileTerm::parse("prompt.references.0.file=inputs/a1.webp")];
        apply_inline_file_bindings(&mut terms, &mut input, &mut files, resolve).unwrap();
        let (_, json_str) = split_structured_term(&terms[0]).unwrap();
        let parsed: Value = serde_json::from_str(json_str).unwrap();
        assert_eq!(parsed["text"], "edit <a1>");
        assert_eq!(parsed["references"][0]["key"], "a1");
        assert_eq!(parsed["references"][0]["role"], "edit");
        assert_eq!(parsed["references"][0]["file"], digest);
        assert!(files.is_empty());

        // 3. Unrelated `--file` (missing local file) stays unconsumed so Calcifer refuses cleanly.
        let mut terms = vec![
            r#"prompt:={"text":"edit <a1>","references":[{"key":"a1","type":"image","file":"wrong","role":"edit"}]}"#.to_owned(),
        ];
        let mut files = vec![FileTerm::parse("a1=inputs/missing.webp")];
        apply_inline_file_bindings(&mut terms, &mut input, &mut files, resolve).unwrap();
        assert_eq!(files.len(), 1);
    }

    #[test]
    fn run_gpus_requires_on_new_provisioning() {
        assert!(validate_run_gpus(&[], None).is_ok());
        assert!(validate_run_gpus(&[On::Machine("pod-a".into())], None).is_ok());
        assert!(validate_run_gpus(&[On::New("h100".into())], Some(4)).is_ok());

        for target in [
            vec![],
            vec![On::Any],
            vec![On::Machine("local".into())],
            vec![On::Machine("pod-a".into())],
        ] {
            let err = validate_run_gpus(&target, Some(2)).unwrap_err();
            assert_eq!(err.code, "gpus_requires_new");
        }
    }

    #[test]
    fn cli_terms_reject_json_prompt_scalar_and_empty_file_field() {
        let bad_prompt = vec![r#"prompt={"text":"edit <a1>","references":[{"key":"a1","type":"image","file":"a1"}]}"#.to_owned()];
        assert_eq!(validate_cli_terms(&bad_prompt, &[]).unwrap_err().code, "prompt_needs_structured_operator");
        let ok_structured = vec![r#"prompt:={"text":"edit <a1>","references":[]}"#.to_owned()];
        assert!(validate_cli_terms(&ok_structured, &[]).is_ok());
        let ok_prose = vec!["prompt=a fox in {fresh} snow".to_owned()];
        assert!(validate_cli_terms(&ok_prose, &[]).is_ok());
        let empty_name = vec![FileTerm::parse("=portrait.webp")];
        assert_eq!(validate_cli_terms(&[], &empty_name).unwrap_err().code, "file_field_empty");
    }
}

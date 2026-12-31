//! The `cozy` command line. One module per verb group; each owns its clap arguments and handler.
#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
use std::process::ExitCode;

use clap::{CommandFactory, FromArgMatches as _, Parser, Subcommand};
use api::{
    config,
    error::{Error, Kind},
};

mod account;
mod calcifer_client;
mod compare;
mod completion;
mod context;
mod daemon;
mod dataset;
mod dev;
mod discover;
mod doctor;
mod inspect;
mod machine;
mod model;
mod node;
mod open;
mod output;
mod package;
mod place;
mod plan;
mod prefetch;
mod progress;
mod project;
mod render;
mod route;
mod run;
mod schema;
mod send;
mod settings;
mod tools;
mod top;
mod update;
mod util;

use context::Context;

const NEXT: &str = "next: cozy new \"<directory>\"
next: cozy open
next: cozy run --help
next: cozy explain --guide video-editing";

#[derive(Parser, Debug)]
#[command(
    name = "cozy",
    version = ::api::version(),
    disable_help_subcommand = true,
    about = "Run models on your machines and rented GPUs",
    after_help = NEXT
)]
struct Cli {
    /// Print JSON (NDJSON when following).
    #[arg(long, global = true)]
    json: bool,
    /// Include complete records and untruncated text.
    #[arg(long, global = true)]
    full: bool,
    /// Confirm actions without prompting.
    #[arg(long, short = 'y', global = true)]
    yes: bool,
    /// None: show the available commands.
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Create a project, encrypted by default.
    New(project::New),
    /// Open the current project in your browser.
    Open(open::Args),
    /// Unlock the current encrypted project with a passphrase or recovery secret.
    Unlock(project::vault::UnlockArgs),
    /// Lock the current encrypted project and unmount its readable view.
    Lock(project::vault::LockArgs),
    /// Lock the current encrypted project and unmount its readable view (synonym for `lock`).
    Close(project::vault::LockArgs),
    /// Compare two or three pinned local image or video takes at the same source time.
    Compare(compare::Args),
    /// Run a function or `.wasm` package in the current project.
    Run(run::Args),
    /// List the current project's nodes, or print named ones whole as a file.
    Get(node::Get),
    /// Merge a file of nodes into the current project.
    Apply(node::Apply),
    /// What `cozy apply -f` would change, written nowhere.
    Diff(node::Diff),
    /// Remove nodes; `cozy restore` brings them back.
    Delete(node::Delete),
    /// List what was deleted and is still there, or bring it back.
    Restore(node::Restore),
    /// Read or arrange node positions on the canvas.
    Place(place::Args),
    /// What a file of nodes can hold: kinds, tools and their fields.
    Explain(node::Explain),
    /// Inspect an existing take locally: exact frames, audio and motion, without a render.
    Inspect(inspect::Args),
    /// Render only the named nodes, using current takes for their inputs.
    Render(render::Args),
    /// Show the current project's health and warnings.
    Status(daemon::Status),
    /// Preview named render targets, inputs, blockers and estimates without submitting.
    Plan(plan::Args),
    /// Prefetch upcoming models or functions on a machine.
    Prefetch(prefetch::Args),
    /// Show or change the current project's key: its runs are KEY-N.
    Key(project::KeyArgs),
    /// Encrypt, lock or recover the current project.
    Vault(project::vault::Args),
    /// Local, rented and added machines.
    Machine(machine::Args),
    /// Browse and install models.
    Model(model::Args),
    /// Browse and install LoRAs.
    Lora(model::LoraArgs),
    /// Browse and install packages.
    Package(package::Args),
    /// Browse, push, clone, pull, and publish TensorHub datasets.
    Dataset(dataset::Args),
    /// Search models, LoRAs, and benchmark routing rankings by keyword, capability, style, or lineage.
    Discover(discover::Args),
    /// Route a prompt via Qwen4-35B using TensorHub routing scores, LoRAs, and lineage guides.
    Route(route::Args),
    /// Live interactive dashboard of machines, GPUs, and runs.
    Top(top::Args),
    /// Print the CLI command, flag, and exit-code manifest as JSON.
    Schema(schema::Args),
    /// Replace this binary with the newest release.
    Update(update::Args),
    /// Diagnose this computer's Cozy installation and machines.
    Doctor(doctor::Args),
    /// Show or change this computer's settings.
    Config(settings::Args),
    /// Restart Calcifer on the installed cozy.
    Restart(daemon::Restart),
    /// Sign in to your TensorHub account.
    Login(account::Login),
    /// Sign out of your TensorHub account.
    Logout(account::Logout),
    /// Show your account and available credit.
    Whoami(account::Whoami),
    /// Set up Tab completion for your shell.
    Completion(completion::Args),
    /// Show the licenses and notices of everything Cozy ships.
    Licenses,
}

/// Parses the command line, loads the config once, runs the verb and renders its refusal. Exit
/// codes follow the operation's outcome.
/// `notices` is the text `cozy licenses` prints, which the embedded page holds.
///
/// On a thread with room, as Calcifer's: a verb's futures nest deeper than the 1 MB that Windows gives a program's first one, in a debug
/// build at least (cl-1709). Pages are committed only as touched.
pub fn main(notices: Option<&'static str>) -> ExitCode {
    let thread = std::thread::Builder::new().name("cozy".into()).stack_size(32 << 20).spawn(move || run_verb(notices));
    match thread.map(std::thread::JoinHandle::join) {
        Ok(Ok(code)) => code,
        Ok(Err(panic)) => std::panic::resume_unwind(panic),
        Err(error) => output::refuse(false, &Error::new(Kind::Internal, "runtime", error.to_string())),
    }
}

fn run_verb(notices: Option<&'static str>) -> ExitCode {
    completion::answer(|| dev::hide(Cli::command()));
    let matches = match dev::hide(Cli::command()).try_get_matches() {
        Ok(matches) => matches,
        Err(error) => return usage(error),
    };
    let cli = match Cli::from_arg_matches(&matches) {
        Ok(cli) => cli,
        Err(error) => return usage(error),
    };
    output::set_json_mode(cli.json);
    let Some(command) = cli.command else {
        return match dev::hide(Cli::command()).print_help() {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => output::refuse(cli.json, &Error::new(Kind::Internal, "help", error.to_string())),
        };
    };
    // This is a local reference like --help. It must work with no home,
    // login, project, daemon, network, or usable configuration.
    if let Command::Explain(args) = &command
        && let Some(guide) = &args.guide
        && !args.live
    {
        return write_guide_request(cli.json, guide, &mut anstream::stdout().lock());
    }
    if let Command::Licenses = &command {
        return write_notices(cli.json, notices, &mut std::io::stdout().lock());
    }
    let loaded = match config::load() {
        Ok(loaded) => loaded,
        Err(error) => return output::refuse(cli.json, &error),
    };
    if let Err(error) = dev::admit(&matches, loaded.config.dev).and_then(|()| loaded.config.declare_local()) {
        return output::refuse(cli.json, &error);
    }
    let warnings = loaded.warnings.clone();
    let ctx = Context::new(cli.json, cli.full, cli.yes, loaded, output::Term::detect());
    for warning in &warnings {
        output::warn(warning);
    }
    let runtime = match tokio::runtime::Runtime::new() {
        Ok(runtime) => runtime,
        Err(error) => {
            return output::refusal(
                &ctx,
                &Error::new(Kind::Internal, "runtime", error.to_string()),
            );
        }
    };
    let offered = !matches!(
        command,
        Command::Update(_) | Command::Completion(_) | Command::Schema(_) | Command::Top(_) | Command::Plan(_)
    );
    let run = async {
        if offered {
            update::offer(&ctx).await;
        }
        dispatch(&ctx, command).await
    };
    match runtime.block_on(run) {
        Ok(code) => code,
        Err(error) => output::refusal(&ctx, &error),
    }
}

fn write_notices(json: bool, notices: Option<&str>, out: &mut impl std::io::Write) -> ExitCode {
    let Some(notices) = notices else {
        let error = Error::new(Kind::Unavailable, "notices_not_built", "This cozy was built without its notices.");
        return output::refuse(json, &error.remedy("web/build.sh && scripts/notices.sh, then build cozy again"));
    };
    let written = match json {
        true => writeln!(out, "{}", output::format_json(&serde_json::json!({ "notices": notices }))),
        false => write!(out, "{notices}"),
    };
    finish_guide_write(written, out)
}

fn write_guide_request(json: bool, guide: &str, out: &mut impl std::io::Write) -> ExitCode {
    let asked = guide.trim();
    if asked.is_empty() {
        let registry = api::guides::registry();
        let written = if json {
            let document = output::format_json(&serde_json::json!({
                "schema": registry.schema,
                "version": registry.version,
                "guides": registry.guides,
                "other_guides": ["video-editing"],
            }));
            writeln!(out, "{document}")
        } else {
            let markdown = node::render_lineage_guide_list_markdown(&registry.guides);
            write!(out, "{markdown}")
        };
        return finish_guide_write(written, out);
    }
    if asked.eq_ignore_ascii_case("video-editing") {
        return write_guide(json, "video-editing", node::EDITING_GUIDE, out);
    }
    if let Some(found) = api::guides::for_writing(asked) {
        let written = if json {
            let document = output::format_json(&found);
            writeln!(out, "{document}")
        } else {
            let markdown = node::render_lineage_guide_markdown(&found);
            write!(out, "{markdown}")
        };
        return finish_guide_write(written, out);
    }
    let known = api::guides::all()
        .iter()
        .map(|g| g.lineage.as_str())
        .chain(std::iter::once("video-editing"));
    let message = match api::calcifer::node::near(asked, known) {
        Some(near) => format!("no guide {asked}: did you mean {near}?"),
        None => format!("no guide {asked}"),
    };
    output::refuse(
        json,
        &Error::new(Kind::NotFound, "guide_unknown", message).next("cozy explain --guide"),
    )
}

fn finish_guide_write(written: std::io::Result<()>, out: &mut impl std::io::Write) -> ExitCode {
    match written.and_then(|()| out.flush()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) if error.kind() == std::io::ErrorKind::BrokenPipe => ExitCode::SUCCESS,
        Err(error) => {
            let refusal = Error::internal("stdout_write", format!("Could not write to standard output: {error}"));
            output::refuse(false, &refusal)
        }
    }
}

fn write_guide(json: bool, guide: &str, markdown: &str, out: &mut impl std::io::Write) -> ExitCode {
    let written = if json {
        let document = output::format_json(&serde_json::json!({"guide": guide, "markdown": markdown}));
        writeln!(out, "{document}")
    } else {
        write!(out, "{markdown}")
    };
    finish_guide_write(written, out)
}

/// Help and version keep clap's rendering; usage errors carry a self-correcting reference.
fn usage(error: clap::Error) -> ExitCode {
    use clap::error::ErrorKind;
    let arguments: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
    let json = arguments.iter().any(|arg| arg == "--json");
    if matches!(error.kind(), ErrorKind::DisplayHelp | ErrorKind::DisplayVersion | ErrorKind::DisplayHelpOnMissingArgumentOrSubcommand) {
        error.exit();
    }
    output::refuse(json, &usage_error(&error, &arguments))
}

fn usage_error(error: &clap::Error, arguments: &[std::ffi::OsString]) -> Error {
    let rendered = error.render().to_string();
    let message = rendered.lines().take_while(|line| !line.trim().is_empty()).collect::<Vec<_>>().join("\n");
    let message = message.trim_start_matches("error: ");
    let mut command = dev::hide(Cli::command());
    command.build();
    let mut invocation = String::from("cozy");
    for argument in arguments {
        if matches!(argument.to_str(), Some("--json" | "--full" | "--yes" | "-y")) {
            continue;
        }
        let Some(child) = argument.to_str().and_then(|word| command.find_subcommand(word)) else { break };
        invocation.push(' ');
        invocation.push_str(&argument.to_string_lossy());
        command = child.clone().bin_name(invocation.clone());
    }
    Error::new(Kind::Usage, "usage", message).remedy(format!("{invocation} --help"))
}

async fn dispatch(ctx: &Context, command: Command) -> Result<ExitCode, Error> {
    match command {
        Command::Run(args) => run::exec(ctx, args).await,
        Command::Get(args) => node::get(ctx, args).await,
        Command::Explain(args) => node::explain(ctx, args).await,
        Command::Inspect(args) => inspect::exec(ctx, args).await,
        Command::Render(args) => render::exec(ctx, args).await,
        Command::Apply(args) => node::apply(ctx, args).await,
        Command::Diff(args) => node::diff(ctx, args).await,
        Command::Delete(args) => node::delete(ctx, args).await,
        Command::Restore(args) => node::restore(ctx, args).await,
        Command::Place(args) => place::exec(ctx, args).await,
        Command::Machine(args) => machine::exec(ctx, args).await,
        Command::Package(args) => package::exec(ctx, args).await,
        Command::Dataset(args) => dataset::exec(ctx, args).await,
        Command::Discover(args) => discover::exec(ctx, args).await,
        Command::Route(args) => route::exec(ctx, args).await,
        Command::Top(args) => top::exec(ctx, args).await,
        Command::Schema(args) => schema::exec(ctx, args).await,
        Command::Licenses => unreachable!("answered in `main`"),
        Command::Model(args) => model::exec(ctx, args).await,
        Command::Lora(args) => model::lora_exec(ctx, args).await,
        Command::New(args) => project::create(ctx, args).await,
        Command::Status(args) => daemon::status(ctx, args).await,
        Command::Plan(args) => plan::exec(ctx, args).await,
        Command::Prefetch(args) => prefetch::exec(ctx, args).await,
        Command::Key(args) => project::key(ctx, args).await,
        Command::Vault(args) => project::vault::exec(ctx, args).await,
        Command::Unlock(args) => project::vault::unlock_cmd(ctx, args).await,
        Command::Lock(args) => project::vault::lock_cmd(ctx, args).await,
        Command::Close(args) => project::vault::lock_cmd(ctx, args).await,
        Command::Open(args) => open::exec(ctx, args).await,
        Command::Compare(args) => compare::exec(ctx, args).await,
        Command::Login(args) => account::login(ctx, args).await,
        Command::Logout(args) => account::logout(ctx, args).await,
        Command::Whoami(args) => account::whoami(ctx, args).await,
        Command::Update(args) => update::exec(ctx, args).await,
        Command::Completion(args) => completion::exec(ctx, args).await,
        Command::Doctor(args) => doctor::exec(ctx, args).await,
        Command::Config(args) => settings::exec(ctx, args).await,
        Command::Restart(args) => daemon::restart_calcifer(ctx, args).await,
    }
}

#[cfg(test)]
mod error_tests {
    use super::*;

    #[test]
    fn usage_errors_name_the_nearest_help_command() {
        for (words, expected) in [
            (vec!["ls"], "cozy --help"),
            (vec!["machine", "unknown-command"], "cozy machine --help"),
            (vec!["--unknown-option"], "cozy --help"),
            (vec!["machine", "ls", "--unknown-option"], "cozy machine ls --help"),
            (vec!["run", "watch", "1", "--unknown-option"], "cozy run watch --help"),
            (vec!["--json", "--full", "machine", "rent", "--unknown-option"], "cozy machine rent --help"),
        ] {
            let arguments: Vec<std::ffi::OsString> = words.iter().map(|word| std::ffi::OsString::from(*word)).collect();
            let error = dev::hide(Cli::command()).try_get_matches_from(std::iter::once("cozy").chain(words)).unwrap_err();
            let body = usage_error(&error, &arguments);
            assert_eq!(body.remedy.as_deref(), Some(expected));
            assert_eq!(body.kind, Kind::Usage);
            assert_eq!(body.exit_code(), 2);
            assert!(!body.message.contains("Usage:"));
        }
    }

    #[test]
    fn usage_errors_retain_missing_argument_names() {
        let arguments = ["machine".into(), "show".into()];
        let error = dev::hide(Cli::command()).try_get_matches_from(["cozy", "machine", "show"]).unwrap_err();
        let body = usage_error(&error, &arguments);
        assert!(body.message.contains("<NAME>"));
        assert_eq!(body.remedy.as_deref(), Some("cozy machine show --help"));
    }
}

#[cfg(test)]
mod guide_tests {
    use super::*;

    #[test]
    fn editorial_guide_examples_parse_with_this_cli() {
        // Inline commands and standalone shell examples. Package names in
        // YAML are checked by the live tool schema, never by clap.
        let guide = node::EDITING_GUIDE;
        let commands = guide.lines().flat_map(|line| {
            line.split('`').enumerate().filter_map(move |(index, text)| {
                ((index % 2 == 1 || text == line) && text.starts_with("cozy ")).then_some(text)
            })
        });
        let mut checked = 0;
        for command in commands {
            if let Err(e) = Cli::try_parse_from(command.split_whitespace()) {
                assert_eq!(e.kind(), clap::error::ErrorKind::DisplayHelp, "{command}: {e}");
            }
            checked += 1;
        }
        assert!(checked > 0);
    }

    #[test]
    fn editorial_guide_handles_closed_pipe_and_other_write_errors() {
        let mut markdown_bytes = Vec::new();
        assert_eq!(write_guide(false, "video-editing", node::EDITING_GUIDE, &mut markdown_bytes), ExitCode::SUCCESS);
        assert_eq!(String::from_utf8(markdown_bytes).unwrap(), node::EDITING_GUIDE);

        let mut json_bytes = Vec::new();
        assert_eq!(write_guide(true, "video-editing", node::EDITING_GUIDE, &mut json_bytes), ExitCode::SUCCESS);
        let parsed: serde_json::Value = serde_json::from_slice(&json_bytes).unwrap();
        assert_eq!(parsed["guide"], "video-editing");
        assert_eq!(parsed["markdown"], node::EDITING_GUIDE);

        for json in [false, true] {
            let (reader, mut writer) = std::io::pipe().unwrap();
            drop(reader);
            assert_eq!(write_guide(json, "video-editing", node::EDITING_GUIDE, &mut writer), ExitCode::SUCCESS);

            let mut buffered = std::io::BufWriter::with_capacity(65536, writer);
            assert_eq!(write_guide(json, "video-editing", node::EDITING_GUIDE, &mut buffered), ExitCode::SUCCESS);

            let mut full_device = &mut [][..];
            assert_eq!(write_guide(json, "video-editing", node::EDITING_GUIDE, &mut full_device), ExitCode::FAILURE);
        }
    }

    #[test]
    fn lineage_guides_list_inspect_parse_and_handle_closed_pipe() {
        // Omitted value lists all 21 official lineages offline.
        let list_cli = Cli::try_parse_from(["cozy", "explain", "--guide"]).unwrap();
        let Some(Command::Explain(list_args)) = list_cli.command else {
            panic!("expected explain command");
        };
        assert_eq!(list_args.guide.as_deref(), Some(""));

        let pony_cli = Cli::try_parse_from(["cozy", "explain", "--guide", "sdxl:pony-v6"]).unwrap();
        let Some(Command::Explain(pony_args)) = pony_cli.command else {
            panic!("expected explain command");
        };
        assert_eq!(pony_args.guide.as_deref(), Some("sdxl:pony-v6"));

        let json_list_cli = Cli::try_parse_from(["cozy", "explain", "--guide", "--json"]).unwrap();
        assert!(json_list_cli.json);
        let Some(Command::Explain(json_list_args)) = json_list_cli.command else {
            panic!("expected explain command");
        };
        assert_eq!(json_list_args.guide.as_deref(), Some(""));

        // Conflicts stay enforced.
        assert!(Cli::try_parse_from(["cozy", "explain", "--guide", "--schema"]).is_err());
        assert!(Cli::try_parse_from(["cozy", "explain", "--guide", "video-editing", "video"]).is_err());
        assert!(Cli::try_parse_from(["cozy", "explain", "--catalog", "--guide", "qwen-image-2"]).is_err());

        // List output in Markdown and JSON.
        let mut list_md = Vec::new();
        assert_eq!(write_guide_request(false, "", &mut list_md), ExitCode::SUCCESS);
        let list_md_str = String::from_utf8(list_md).unwrap();
        assert!(list_md_str.contains("flux-3-klein"));
        assert!(list_md_str.contains("ideogram-4-6"));
        assert!(list_md_str.contains("qwen-image-2"));
        assert!(list_md_str.contains("minimax-h3"));
        assert!(list_md_str.contains("minimax-h3-image"));
        assert!(list_md_str.contains("p-h3-image"));
        assert!(list_md_str.contains("video-editing"));

        let mut list_json = Vec::new();
        assert_eq!(write_guide_request(true, "", &mut list_json), ExitCode::SUCCESS);
        let parsed_list: serde_json::Value = serde_json::from_slice(&list_json).unwrap();
        assert_eq!(parsed_list["schema"], api::guides::PACKAGE_GUIDES_SCHEMA);
        let guides = parsed_list["guides"].as_array().unwrap();
        assert_eq!(guides.len(), api::guides::all().len());

        // Single lineage output (Markdown and JSON) and BrokenPipe safety.
        let mut qwen_md = Vec::new();
        assert_eq!(write_guide_request(false, "qwen-image-2", &mut qwen_md), ExitCode::SUCCESS);
        let qwen_md_str = String::from_utf8(qwen_md).unwrap();
        assert!(qwen_md_str.contains("qwen-image-2"));
        assert!(qwen_md_str.contains(include_str!("../../models/qwen-image-2/PROMPT_GUIDE.md").trim()));

        let mut klein_md = Vec::new();
        assert_eq!(write_guide_request(false, "flux.3-klein", &mut klein_md), ExitCode::SUCCESS);
        let klein_md_str = String::from_utf8(klein_md).unwrap();
        assert!(klein_md_str.contains("flux-3-klein"));
        assert!(klein_md_str.contains(include_str!("../../models/flux-3-klein/PROMPT_GUIDE.md").trim()));

        let mut qwen_json = Vec::new();
        assert_eq!(write_guide_request(true, "qwen-image-2", &mut qwen_json), ExitCode::SUCCESS);
        let parsed_qwen: serde_json::Value = serde_json::from_slice(&qwen_json).unwrap();
        assert_eq!(parsed_qwen["lineage"], "qwen-image-2");
        assert_eq!(parsed_qwen["family"], "qwen-image-2");
        assert_eq!(parsed_qwen["prompting"]["dialect"], "natural");

        // A tool's guide is its model's, and says what the rewriter is told.
        for asked in ["minimax-h3", "minimax-h3/generate"] {
            let mut h3_md = Vec::new();
            assert_eq!(write_guide_request(false, asked, &mut h3_md), ExitCode::SUCCESS);
            let h3_md = String::from_utf8(h3_md).unwrap();
            assert!(h3_md.contains("Write exactly these six sections") && h3_md.contains("`retention_analysis`") && !h3_md.contains("JSON object"), "{h3_md}");
            assert!(h3_md.contains("prompt is plain text and no JSON"), "the rewriter's answer is an object, a person's prompt isn't");
        }

        // Unknown guide returns NOT_FOUND (exit 4).
        let mut unknown_out = Vec::new();
        assert_eq!(
            write_guide_request(false, "unknown", &mut unknown_out),
            ExitCode::from(api::error::exit_code::NOT_FOUND as u8)
        );

        // Closed pipe stops cleanly for list and single lineage in both Markdown and JSON.
        for asked in ["", "qwen-image-2"] {
            for json in [false, true] {
                let (reader, mut writer) = std::io::pipe().unwrap();
                drop(reader);
                assert_eq!(write_guide_request(json, asked, &mut writer), ExitCode::SUCCESS);
            }
        }

        // Live sync flag parses on `explain --guide --live`, and `discover` / `route` parse cleanly.
        let live_cli = Cli::try_parse_from(["cozy", "explain", "--guide", "qwen-image-2", "--live"]).unwrap();
        let Some(Command::Explain(live_args)) = live_cli.command else {
            panic!("expected explain command");
        };
        assert!(live_args.live);
        assert_eq!(live_args.guide.as_deref(), Some("qwen-image-2"));
        assert!(Cli::try_parse_from(["cozy", "explain", "--live"]).is_err());

        assert!(Cli::try_parse_from([
            "cozy", "discover", "--capability", "t2i", "--style", "editorial", "--query", "wushu action", "--kind", "lora", "--lineage", "qwen-image-2", "--json"
        ]).is_ok());
        assert!(Cli::try_parse_from([
            "cozy", "route", "--kind", "image", "--style", "realistic", "cinematic neon samurai"
        ]).is_ok());
    }

    #[test]
    fn gpu_sidecar_cli_flags_parse_cleanly() {
        let doctor = Cli::try_parse_from(["cozy", "doctor", "--install-gpu"]).unwrap();
        assert!(matches!(doctor.command, Some(Command::Doctor(_))));

        let update = Cli::try_parse_from(["cozy", "update", "--sidecars"]).unwrap();
        assert!(matches!(update.command, Some(Command::Update(_))));

        // Sidecars follow the compiled-in kernel pins; a version is refused.
        assert!(Cli::try_parse_from(["cozy", "update", "--sidecars", "strassen-v0.1.0"]).is_err());
    }
}

//! Qualifies chat as people use it, on a real machine: `cozy-journeys chat` (`docs/DESIGN.md` 8.2, `cr-445`).
//!
//! It asks only through what is public (`cozy run`, the Responses API and a canvas's own chat box), and writes every answer out to be read.
mod checks;
mod content;
mod drive;
mod judge;
mod llama;
mod pictures;
mod report;
mod schemas;

use std::{
    path::{Path, PathBuf},
    process::ExitCode,
};

use clap::ValueEnum;
use serde_json::Value;

use self::{
    checks::{ALL, SHORT, Suite, served},
    content::Message,
    drive::{How, Target},
    report::Report,
};
use crate::harness::{CozyEnv, CozyRunner, JourneyError, guard_environment, utc_stamp};

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Size {
    /// Checks 1 and 2, and 3 with ten turns: before anything that touches the LLM path merges.
    Short,
    /// All thirteen checks, with the conversation of 50 turns.
    Full,
}

/// Qualify chat with a shipped LLM on a real machine, and write every answer out to be read.
#[derive(clap::Args, Debug)]
pub struct ChatArgs {
    #[arg(long, value_enum, default_value_t = Size::Short)]
    size: Size,

    /// Only these checks, 1 to 13, at `--size`'s length of conversation.
    #[arg(long = "check", value_name = "N[,N...]", value_delimiter = ',', value_parser = clap::value_parser!(u8).range(1..=13))]
    checks: Vec<u8>,

    /// The machine that answers.
    #[arg(long, value_name = "MACHINE", default_value = "local")]
    on: String,

    /// The function that answers.
    #[arg(long, value_name = "FUNCTION", default_value = crate::tools::CHAT)]
    function: String,

    /// The checkpoint, as `cozy model ls` names it. Default: the function's own.
    #[arg(long, value_name = "REF")]
    model: Option<String>,

    /// The checkpoint's lane, such as `q8_0`. The Responses API takes none, so what checks 6, 7, 8 and 10 ask through it may be answered by another.
    #[arg(long, value_name = "LANE")]
    lane: Option<String>,

    /// What check 9 renders its picture with.
    #[arg(long, value_name = "FUNCTION", default_value = crate::tools::IMAGE)]
    image_tool: String,

    /// A stock `llama-server` on the same GGUF, which scores the answers after the last check.
    #[arg(long, value_name = "URL")]
    llama_url: Option<String>,

    /// Ask nothing: have `--llama-url` score the answers in this `chat.json`, and write its report again.
    #[arg(long, value_name = "FILE", requires = "llama_url")]
    score: Option<PathBuf>,

    /// Where `chat.md`, `chat.json` and the pictures go. Default: a new folder in the temporary one.
    #[arg(long, value_name = "DIR")]
    artifacts: Option<PathBuf>,

    #[arg(long, value_name = "PATH", default_value = "cozy")]
    cozy_bin: PathBuf,
}

/// `0` when every check passes, `1` when one doesn't, `2` when it couldn't begin.
pub async fn run_chat(args: &ChatArgs) -> ExitCode {
    match qualify(args).await {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("cozy-journeys chat: {error}");
            ExitCode::from(2)
        }
    }
}

async fn qualify(args: &ChatArgs) -> Result<bool, JourneyError> {
    if let (Some(saved), Some(url)) = (&args.score, &args.llama_url) {
        let mut report: Report = serde_json::from_slice(&std::fs::read(saved)?)?;
        let beside = saved.parent().map_or_else(PathBuf::new, Path::to_path_buf);
        llama::score(&mut report, url).await?;
        return finish(&report, args.artifacts.as_ref().unwrap_or(&beside));
    }
    guard_environment(false)?;
    let dir = args
        .artifacts
        .clone()
        .unwrap_or_else(|| std::env::temp_dir().join(format!("cozy-chat-{}", utc_stamp())));
    // `cozy` runs in other folders, and is told of the pictures by path.
    let dir = std::path::absolute(dir)?;
    let target = Target {
        runner: CozyRunner::new(CozyEnv {
            cozy_bin: args.cozy_bin.clone(),
            isolated_root: None,
        }),
        machine: args.on.clone(),
        function: args.function.clone(),
        model: args.model.clone(),
        lane: args.lane.clone(),
        image_tool: args.image_tool.clone(),
        pictures: dir.join("pictures"),
    };
    let full = args.size == Size::Full;
    let mut report = identify(&target)?;
    report.size = if full { "full" } else { "short" }.into();
    let checks: Vec<u8> = match (&args.checks[..], full) {
        ([], true) => ALL.collect(),
        ([], false) => SHORT.collect(),
        (some, _) => some.to_vec(),
    };
    let mut suite = Suite::new(target, full, report.checkpoint.clone());
    for number in checks {
        report.checks.push(suite.run(number).await);
        // After each, so that what was answered survives whatever comes next.
        report.write(&dir)?;
    }
    if let Some(url) = &args.llama_url {
        llama::score(&mut report, url).await?;
    }
    finish(&report, &dir)
}

/// What is being qualified. Its one question also loads the model, so that no check's first answer waits for it.
fn identify(target: &Target) -> Result<Report, JourneyError> {
    let project = target.project("identity")?;
    let cozy = target
        .runner
        .run_ok("cozy version", &["--version"], &project.path)?
        .stdout
        .trim()
        .to_owned();
    let machine = target.runner.run_json(
        "show the machine",
        &["machine", "show", &target.machine, "--json"],
        &project.path,
    )?;
    let said = |at: &str| {
        machine
            .pointer(at)
            .and_then(Value::as_str)
            .unwrap_or_default()
    };
    let gpus = machine
        .pointer("/status/gpus")
        .and_then(Value::as_array)
        .into_iter()
        .flatten();
    let reply = target.ask(&project, &[Message::user("Say hello.")], How::greedy(16))?;
    if let Some(failure) = reply.failure {
        return Err(JourneyError::Assertion(format!(
            "{} doesn't answer on {}: {failure}",
            target.function, target.machine
        )));
    }
    Ok(Report {
        schema: "cozy.chat-qualification.v1".into(),
        started: utc_stamp(),
        cozy,
        machine: target.machine.clone(),
        engine: format!("{} {}", said("/status/version"), said("/status/commit"))
            .trim()
            .to_owned(),
        gpus: gpus
            .filter_map(|gpu| gpu["name"].as_str().map(str::to_owned))
            .collect(),
        function: target.function.clone(),
        checkpoint: served(&target.show(&project, &reply.run)?),
        ..Report::default()
    })
}

fn finish(report: &Report, dir: &Path) -> Result<bool, JourneyError> {
    report.write(dir)?;
    for check in &report.checks {
        println!(
            "{:>2}. {:<38} {:?}",
            check.number, check.title, check.verdict
        );
    }
    let compared = if report.llama.is_some() {
        ""
    } else {
        " Nothing was compared with stock llama.cpp."
    };
    println!(
        "Read every answer in {}: a pass here never replaces that.{compared}",
        dir.join("chat.md").display()
    );
    Ok(report.passed())
}

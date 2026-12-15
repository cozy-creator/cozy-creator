//! Inspect one frozen project, without opening a canvas or joining a render.
use std::{
    io::{self, Write as _},
    process::ExitCode,
};

use api::{
    calcifer::{On, on_set, render_plan::RenderPlan},
    error::{Error, Kind},
};

use crate::{
    Context,
    calcifer_client::{Client, path},
    output,
};

const HELP: &str = "Examples
  cozy plan shot_1 --on local --json
  cozy plan shot_1 shot_2 --offline --full

Only the named targets are planned. Other nodes contribute their existing takes.
Uses a running Calcifer and local metadata. No Hub requests or worker calls.
The preview estimates what a later render might run. It does not reserve a
machine, lock the plan, verify executor compatibility or charge your account.
Exit 1 means a known blocker. Missing information is shown as unknown (null).";

#[derive(clap::Args, Debug)]
#[command(after_help = HELP)]
pub(crate) struct Args {
    /// Explicit nodes in this project, one name per argument.
    #[arg(value_name = "NAME", required = true, value_parser = name)]
    names: Vec<String>,
    /// Inspect a single machine's last report without waking it.
    #[arg(long, value_name = "MACHINE", value_parser = machine)]
    on: Option<String>,
    /// Use only bundled package interfaces, ignoring cached Hub release cards.
    #[arg(long)]
    offline: bool,
}

fn name(text: &str) -> Result<String, String> {
    if text.trim().is_empty() || text.contains(',') {
        return Err("pass each node as a separate, nonempty name".into());
    }
    Ok(text.to_owned())
}

fn machine(text: &str) -> Result<String, String> {
    match on_set(text)
        .map_err(api::error::Error::into_message)?
        .as_slice()
    {
        [On::Machine(name)] if !text.contains(',') => Ok(name.clone()),
        _ => Err("name one existing machine, for example --on local".to_owned()),
    }
}

pub(crate) async fn exec(ctx: &Context, args: Args) -> Result<ExitCode, Error> {
    let endpoint = path(&[
        "v1",
        "projects",
        &crate::project::directory()?,
        "render-plan",
    ]);
    let query = [
        ("names", args.names.join(",")),
        ("on", args.on.unwrap_or_default()),
        ("full", ctx.full.to_string()),
        ("offline", args.offline.to_string()),
    ];
    let plan: RenderPlan = Client::observe(ctx, &endpoint, &query).await?;
    if plan.kind != "render_plan" || plan.targets.len() != args.names.len() {
        return Err(Error::new(
            Kind::Unavailable,
            "plan_incomplete",
            "Calcifer did not return a plan for every target.",
        )
        .next("cozy restart"));
    }
    match print(ctx.json, &plan, &mut anstream::stdout().lock()) {
        // The usual JSON refusal uses stdout, which has just failed.
        Err(error) if ctx.json && error.code == "stdout_write" => Ok(output::refuse(false, &error)),
        other => other,
    }
}

fn print(json: bool, plan: &RenderPlan, out: &mut impl io::Write) -> Result<ExitCode, Error> {
    let rendered = if json {
        output::format_json(plan)
    } else {
        toon_format::encode_default(plan).map_err(|_| {
            Error::new(
                Kind::Internal,
                "output_encoding",
                "could not format the command's response",
            )
            .next("cozy --help")
        })?
    };
    output::stdout_result(writeln!(out, "{rendered}").and_then(|()| out.flush())).map_err(
        |error| {
            Error::internal(
                "stdout_write",
                format!("Could not write the render plan: {error}"),
            )
        },
    )?;
    // A closed reader does not erase known blockers.
    Ok(
        if plan
            .targets
            .iter()
            .any(|target| !target.blockers.is_empty())
        {
            ExitCode::FAILURE
        } else {
            ExitCode::SUCCESS
        },
    )
}

#[cfg(test)]
mod tests {
    use crate::{Cli, Command};
    use clap::Parser as _;

    #[test]
    fn plan_requires_named_targets_and_never_implicitly_expands_one() {
        for bad in [
            &["cozy", "plan"][..],
            &["cozy", "plan", ""],
            &["cozy", "plan", "x,y"],
            &["cozy", "plan", "x", "--on", "new"],
            &["cozy", "plan", "x", "--on", "a,b"],
        ] {
            assert!(Cli::try_parse_from(bad.iter().copied()).is_err(), "{bad:?}");
        }
        let cli = Cli::try_parse_from([
            "cozy",
            "plan",
            "second",
            "first",
            "--on",
            "desk",
            "--offline",
            "--full",
            "--json",
        ])
        .unwrap();
        let Some(Command::Plan(args)) = cli.command else {
            panic!("expected plan")
        };
        assert!(cli.json && cli.full && args.offline);
        assert_eq!(args.names, ["second", "first"]);
        assert_eq!(args.on.as_deref(), Some("desk"));
    }

    #[test]
    fn plan_handles_closed_pipe_and_reports_other_stdout_errors() {
        use std::collections::BTreeMap;

        use api::calcifer::render_plan::Target;

        use super::*;

        let plan = RenderPlan {
            kind: "render_plan".into(),
            rev: "rev-1".into(),
            snapshot: "snap-1".into(),
            machine: None,
            reported: None,
            targets: vec![Target {
                name: "shot".into(),
                tool: "cozy/auto".into(),
                ..Default::default()
            }],
            downloads: BTreeMap::new(),
            unique_missing_bytes: None,
            warnings: vec![],
        };
        for json in [false, true] {
            let (reader, mut writer) = io::pipe().unwrap();
            drop(reader);
            assert_eq!(print(json, &plan, &mut writer).unwrap(), ExitCode::SUCCESS);
            // A buffered writer sees the closed reader only on flush.
            let mut buffered = io::BufWriter::with_capacity(65536, writer);
            assert_eq!(
                print(json, &plan, &mut buffered).unwrap(),
                ExitCode::SUCCESS
            );
            let mut full_device = &mut [][..];
            assert_eq!(
                print(json, &plan, &mut full_device).unwrap_err().code,
                "stdout_write"
            );
        }
    }
}

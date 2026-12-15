//! Inspect one frozen project, without opening a canvas or joining a render.
use std::process::ExitCode;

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
    match on_set(text).map_err(api::error::Error::into_message)?.as_slice() {
        [On::Machine(name)] if !text.contains(',') => Ok(name.clone()),
        _ => Err("name one existing machine, for example --on local".to_owned()),
    }
}

pub(crate) async fn exec(ctx: &Context, args: Args) -> Result<ExitCode, Error> {
    let endpoint = path(&["v1", "projects", &crate::project::directory()?, "render-plan"]);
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
    output::document(ctx, &plan)?;
    Ok(if plan.targets.iter().any(|target| !target.blockers.is_empty()) {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    })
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
}

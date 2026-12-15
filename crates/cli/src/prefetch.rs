//! `cozy prefetch <model...>`: hints a machine to prefetch upcoming models or functions via `PUT /v1/upcoming`.
use std::process::ExitCode;

use api::{
    calcifer::{PrefetchRequest, Prefetched},
    error::Error,
};

use crate::{Context, output};

#[derive(clap::Args, Debug)]
pub(crate) struct Args {
    /// Targets (`org/pkg/fn[@release]`) or model references (`org/model[@release]`) to prefetch.
    #[arg(required = true, value_name = "MODEL")]
    models: Vec<String>,
    /// Machine to prefetch on (`local` or a machine name). Defaults to an active rental or `local`.
    #[arg(long = "on", value_name = "MACHINE")]
    on: Option<String>,
    /// Optional precision lane (bf16, fp8 or int8).
    #[arg(long, value_parser = api::model_ref::lane)]
    lane: Option<String>,
}

pub(crate) async fn exec(ctx: &Context, args: Args) -> Result<ExitCode, Error> {
    let calcifer = ctx.calcifer().await?;
    let req = PrefetchRequest {
        models: args.models,
        on: args.on,
        hub: ctx.hub().to_string(),
        lane: args.lane,
    };
    let prefetched: Prefetched = calcifer.put("/v1/upcoming", &req).await?;
    if ctx.json {
        output::json(&prefetched);
    } else {
        output::say(
            ctx,
            &format!(
                "Prefetching {} on {}",
                prefetched.queued.join(", "),
                prefetched.machine
            ),
        );
    }
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser, Debug)]
    struct Command {
        #[command(flatten)]
        args: Args,
    }

    #[test]
    fn prefetch_parses_multiple_models_with_machine_and_lane() {
        let parsed = Command::try_parse_from([
            "prefetch",
            "flux-2/image",
            "birefnet/remove_background",
            "--on",
            "pod-a",
            "--lane",
            "fp8",
        ])
        .unwrap();
        assert_eq!(
            parsed.args.models,
            vec!["flux-2/image", "birefnet/remove_background"]
        );
        assert_eq!(parsed.args.on.as_deref(), Some("pod-a"));
        assert_eq!(parsed.args.lane.as_deref(), Some("fp8"));

        let missing = Command::try_parse_from(["prefetch"]).unwrap_err();
        assert_eq!(
            missing.kind(),
            clap::error::ErrorKind::MissingRequiredArgument
        );
    }
}

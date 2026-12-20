//! `cozy route`: ask Calcifer's Qwen4-35B auto-router (`POST /v1/prompts/route`) to select the
//! best model, checkpoint, compatible LoRAs, key parameters, and rewritten model-native prompts.
use std::process::ExitCode;

use api::error::{Error, Kind};
use serde_json::{Value, json};

use crate::{
    Context,
    output::{self, Table},
};

const EXAMPLES: &str = "Examples
  cozy route \"cinematic neon samurai in rain\"
  cozy route --kind video --style realistic \"slow dolly through misty bamboo forest\"
  cozy route --capability t2i --style anime --max-vram-gb 24 --json \"magical girl rooftop\"";

/// Route a prompt via Qwen4-35B using TensorHub routing scores, compatible LoRAs, and lineage guides.
#[derive(clap::Args, Debug)]
#[command(after_help = EXAMPLES)]
pub(crate) struct Args {
    /// Prompt text to route.
    #[arg(value_name = "PROMPT", required = true)]
    prompt: Vec<String>,
    /// Media kind (`image`, `video`, or `audio`).
    #[arg(long, value_name = "KIND", value_parser = ["image", "video", "audio"])]
    kind: Option<String>,
    /// Optional capability hint (for example: t2i, edit, ref, t2v, i2v, upscale).
    #[arg(long, value_name = "CAPABILITY")]
    capability: Option<String>,
    /// Optional style hint (for example: realistic, anime, illustration, typography).
    #[arg(long, value_name = "STYLE")]
    style: Option<String>,
    /// Optional VRAM ceiling in GiB for benchmark routing scores.
    #[arg(long, value_name = "GB")]
    max_vram_gb: Option<u32>,
    /// Optional project name, id, or path (defaults to current project if inside one).
    #[arg(long, value_name = "PROJECT")]
    project: Option<String>,
    /// Force a fresh TensorHub expert catalog refresh before routing.
    #[arg(long)]
    refresh_catalog: bool,
}

pub(crate) async fn exec(ctx: &Context, args: Args) -> Result<ExitCode, Error> {
    let prompt = args.prompt.join(" ");
    let prompt = prompt.trim();
    if prompt.is_empty() {
        return Err(Error::new(
            Kind::Usage,
            "route_prompt_empty",
            "Provide a prompt to route.",
        ));
    }

    let project = match args.project {
        Some(project) => Some(project),
        None => crate::project::address(ctx).await.ok().map(|addr| addr.id),
    };

    let body = json!({
        "prompt": prompt,
        "kind": args.kind,
        "capability": args.capability,
        "style": args.style,
        "model": "auto",
        "project": project,
        "hub": ctx.hub().as_str(),
        "max_vram_gb": args.max_vram_gb,
        "refresh_catalog": args.refresh_catalog,
    });

    let calcifer = ctx.calcifer().await?;
    let routed: Value = calcifer.post("/v1/prompts/route", &body, None).await?;

    if ctx.json {
        output::json(&routed);
        return Ok(ExitCode::SUCCESS);
    }

    let mut table = Table::new(ctx, ["FIELD", "VALUE"]);
    for (label, key) in [
        ("model", "model"),
        ("model_key", "model_key"),
        ("checkpoint", "checkpoint"),
        ("router_model", "router_model"),
        ("executed_machine", "executed_machine"),
        ("effective_priority", "effective_priority"),
        ("positive_prompt", "positive_prompt"),
        ("negative_prompt", "negative_prompt"),
        ("rationale", "rationale"),
    ] {
        if let Some(val) = routed
            .get(key)
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            table = table.row([label.to_owned(), val.to_owned()]);
        }
    }
    if let Some(loras) = routed
        .get("loras")
        .and_then(Value::as_array)
        .filter(|v| !v.is_empty())
    {
        let rendered: Vec<String> = loras
            .iter()
            .filter_map(|l| {
                let model = l.get("model")?.as_str()?;
                let strength = l.get("strength").and_then(Value::as_f64).unwrap_or(1.0);
                Some(format!("{model} ({strength:.2})"))
            })
            .collect();
        if !rendered.is_empty() {
            table = table.row(["loras".to_owned(), rendered.join(", ")]);
        }
    }
    if let Some(params) = routed
        .get("params")
        .and_then(Value::as_object)
        .filter(|m| !m.is_empty())
    {
        table = table.row(["params".to_owned(), output::format_json(params)]);
    }
    table.print();
    if let Some(warnings) = routed
        .get("warnings")
        .and_then(Value::as_array)
        .filter(|v| !v.is_empty())
    {
        for w in warnings {
            if let Some(msg) = w.as_str().filter(|s| !s.is_empty()) {
                output::warn(msg);
            }
        }
    }
    Ok(ExitCode::SUCCESS)
}

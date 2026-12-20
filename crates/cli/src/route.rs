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
    for (label, value) in route_fields(&routed) {
        table = table.row([label.to_owned(), value.to_owned()]);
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

fn route_fields(routed: &Value) -> impl Iterator<Item = (&'static str, &str)> {
    [
        "model",
        "model_key",
        "checkpoint",
        "router_model",
        "executed_machine",
        "effective_priority",
        "positive_prompt",
        "negative_prompt",
        "rationale",
    ]
    .into_iter()
    .filter_map(|key| {
        let value = routed.get(key)?.as_str().filter(|s| !s.trim().is_empty())?;
        Some((key, value))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_table_keeps_actual_placement_and_priority_without_inventing_defaults() {
        let reply = json!({
            "model": "sdxl/image",
            "executed_machine": "gpu-b",
            "effective_priority": "background",
        });
        assert_eq!(
            route_fields(&reply).collect::<Vec<_>>(),
            [("model", "sdxl/image"), ("executed_machine", "gpu-b"), ("effective_priority", "background")]
        );
        let missing = json!({"model": "sdxl/image", "executed_machine": " ", "requested_priority": "interactive"});
        assert_eq!(route_fields(&missing).collect::<Vec<_>>(), [("model", "sdxl/image")]);
    }
}

//! `cozy discover`: lightweight keyword search over models and LoRAs through Calcifer
//! (`GET /v1/discover`, `th-447`, `cl-1369`). Calcifer ranks locally from its synced TensorHub
//! catalog without sending prompt text to the Hub, falling back to embedded official lineage
//! guides when offline.
use std::process::ExitCode;

use api::{
    error::Error,
    guides::{self, LineageGuide},
    hub::DiscoverResponse,
};
use serde::Serialize;
use serde_json::{Value, json};

use crate::{
    Context,
    output::{self, Table},
};

const EXAMPLES: &str = "Examples
  cozy discover --capability t2i --style anime
  cozy discover --query \"wushu action\" --kind lora
  cozy discover --lineage sdxl:pony-v6 --kind lora --json
  cozy discover --capability t2v";

/// Search models and LoRAs by keyword, capability, style, or lineage through Calcifer.
#[derive(clap::Args, Debug)]
#[command(after_help = EXAMPLES)]
pub(crate) struct Args {
    /// Optional keyword query (alternative to --query).
    #[arg(value_name = "KEYWORDS")]
    words: Vec<String>,
    /// Keyword search over model name, tags, trigger words, family, and description.
    #[arg(long, short = 'q', value_name = "TEXT")]
    query: Option<String>,
    /// Filter by capability (for example: t2i, edit, ref, t2v, i2v, upscale).
    #[arg(long, value_name = "CAPABILITY")]
    capability: Option<String>,
    /// Filter by style (for example: realistic, anime, nsfw-realistic, nsfw-anime, illustration, typography, general).
    #[arg(long, value_name = "STYLE")]
    style: Option<String>,
    /// Filter by model kind (`lora` or `checkpoint`).
    #[arg(long, value_name = "KIND", value_parser = ["lora", "checkpoint"])]
    kind: Option<String>,
    /// Filter by lineage or family (for example: sdxl:pony-v6, flux-2, qwen-image-2).
    #[arg(long, value_name = "LINEAGE")]
    lineage: Option<String>,
    /// NSFW filter (`true`, `false`, or `only`).
    #[arg(long, value_name = "MODE", value_parser = ["true", "false", "only"])]
    nsfw: Option<String>,
    /// Maximum number of results (1–100).
    #[arg(long, default_value_t = 20)]
    limit: u32,
}

#[derive(Serialize)]
struct DiscoverParams<'a> {
    hub: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    q: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    capability: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    style: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    kind: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    lineage: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    nsfw: Option<&'a str>,
    limit: u32,
}

fn effective_query(args: &Args) -> Option<String> {
    if let Some(q) = args
        .query
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Some(q.to_owned());
    }
    let joined = args.words.join(" ");
    let trimmed = joined.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

fn offline_matching_guides(
    query: Option<&str>,
    capability: Option<&str>,
    style: Option<&str>,
    lineage: Option<&str>,
    limit: usize,
) -> Vec<&'static LineageGuide> {
    let cap_norm = capability.map(|s| s.trim().to_ascii_lowercase());
    let style_norm = style.map(|s| s.trim().to_ascii_lowercase());
    let lineage_norm = lineage.map(|raw| {
        guides::find(raw)
            .map(|g| g.lineage.as_str())
            .unwrap_or(raw.trim())
            .to_ascii_lowercase()
    });
    let tokens: Vec<String> = query
        .unwrap_or_default()
        .split_whitespace()
        .map(str::to_ascii_lowercase)
        .collect();

    guides::all()
        .iter()
        .filter(|g| {
            if let Some(cap) = cap_norm.as_deref()
                && !g.capabilities.iter().any(|c| c.eq_ignore_ascii_case(cap))
            {
                return false;
            }
            if let Some(st) = style_norm.as_deref()
                && !g.styles.iter().any(|s| s.eq_ignore_ascii_case(st))
            {
                return false;
            }
            if let Some(lin) = lineage_norm.as_deref()
                && !g.lineage.eq_ignore_ascii_case(lin)
                && !g.family.eq_ignore_ascii_case(lin)
            {
                return false;
            }
            if !tokens.is_empty() {
                let hay = format!(
                    "{} {} {} {} {}",
                    g.lineage,
                    g.family,
                    g.summary,
                    g.capabilities.join(" "),
                    g.styles.join(" ")
                )
                .to_ascii_lowercase();
                if !tokens.iter().all(|tok| hay.contains(tok)) {
                    return false;
                }
            }
            true
        })
        .take(limit)
        .collect()
}

pub(crate) async fn exec(ctx: &Context, args: Args) -> Result<ExitCode, Error> {
    let limit = output::at_most("--limit", args.limit, 100);
    let query = effective_query(&args);
    let calcifer = ctx.calcifer().await?;
    let params = DiscoverParams {
        hub: ctx.hub().as_str(),
        q: query.as_deref(),
        capability: args.capability.as_deref(),
        style: args.style.as_deref(),
        kind: args.kind.as_deref(),
        lineage: args.lineage.as_deref(),
        nsfw: args.nsfw.as_deref(),
        limit,
    };
    let response: DiscoverResponse = calcifer.get_query("/v1/discover", &params).await?;

    if response.source == "offline-guides" {
        let fallback_guides = if !response.guides.is_empty() {
            response.guides
        } else {
            offline_matching_guides(
                query.as_deref(),
                args.capability.as_deref(),
                args.style.as_deref(),
                args.lineage.as_deref(),
                limit as usize,
            )
            .into_iter()
            .cloned()
            .collect()
        };
        if ctx.json {
            output::json(&json!({
                "source": "offline-guides",
                "hub": ctx.hub().as_str(),
                "query": query.unwrap_or_default(),
                "models": Vec::<Value>::new(),
                "guides": fallback_guides,
            }));
            return Ok(ExitCode::SUCCESS);
        }
        output::warn(
            "TensorHub catalog is unreachable; showing matching offline official lineage guides.",
        );
        if fallback_guides.is_empty() {
            output::nothing(ctx, "0 matching offline guides");
            return Ok(ExitCode::SUCCESS);
        }
        let mut table = Table::new(
            ctx,
            ["LINEAGE", "FAMILY", "CAPABILITIES", "STYLES", "SUMMARY"],
        );
        for g in &fallback_guides {
            table = table.row([
                g.lineage.clone(),
                g.family.clone(),
                g.capabilities.join(","),
                g.styles.join(","),
                g.summary.clone(),
            ]);
        }
        table.print();
        output::next(ctx, &["cozy explain --guide <lineage>"]);
        return Ok(ExitCode::SUCCESS);
    }

    if ctx.json {
        let doc: Value = json!({
            "source": if response.source.is_empty() { "tensorhub" } else { response.source.as_str() },
            "hub": if response.hub.is_empty() { ctx.hub().as_str() } else { response.hub.as_str() },
            "query": query.unwrap_or_default(),
            "total": response.total,
            "limit": limit,
            "models": response.models,
        });
        output::json(&doc);
        return Ok(ExitCode::SUCCESS);
    }

    if response.models.is_empty() {
        output::nothing(ctx, "0 matching models");
        output::next(
            ctx,
            &["cozy explain --guide", "cozy discover --capability t2i"],
        );
        return Ok(ExitCode::SUCCESS);
    }

    let mut table = Table::new(
        ctx,
        [
            "MODEL",
            "KIND",
            "LINEAGE",
            "TRIGGERS / TAGS",
            "SCORE",
            "SUMMARY",
        ],
    );
    for m in &response.models {
        let markers = if !m.triggers.is_empty() {
            m.triggers.join(", ")
        } else {
            m.tags
                .iter()
                .take(5)
                .cloned()
                .collect::<Vec<_>>()
                .join(", ")
        };
        let score = m
            .score
            .map(|v| format!("{v:.1}"))
            .unwrap_or_else(|| "-".to_owned());
        let lineage = if !m.lineage.is_empty() {
            m.lineage.clone()
        } else if !m.family.is_empty() {
            m.family.clone()
        } else {
            "-".to_owned()
        };
        table = table.row([
            m.model.clone(),
            m.kind.clone(),
            lineage,
            markers,
            score,
            m.summary.clone(),
        ]);
    }
    table.note(format!("{} matching model(s)", response.total)).print();
    output::next(ctx, &["cozy explain --guide <lineage>"]);
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offline_guides_filter_by_capability_style_lineage_and_keywords() {
        let editorial = offline_matching_guides(None, Some("t2i"), Some("editorial"), None, 20);
        assert!(!editorial.is_empty());
        assert!(editorial.iter().any(|g| g.lineage == "qwen-image-2"));

        let klein = offline_matching_guides(None, None, None, Some("flux-3-klein"), 20);
        assert_eq!(klein.len(), 1);
        assert_eq!(klein[0].lineage, "flux-3-klein");

        let typo = offline_matching_guides(Some("typography"), Some("t2i"), None, None, 20);
        assert!(!typo.is_empty());
    }
}

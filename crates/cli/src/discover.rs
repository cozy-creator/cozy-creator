//! `cozy discover`: lightweight keyword search over TensorHub models and LoRAs (`GET /v1/discover`)
//! plus benchmark-driven `(capability, style) -> score` rankings (`GET /v1/routing`), with graceful
//! offline fallback to the baked-in official lineage guides (`crates/api/guides/lineages.json`).
use std::process::ExitCode;

use api::{
    error::{Error, Kind},
    guides::{self, LineageGuide},
    hub::{self, Client, Credential, DiscoverModel, DiscoverQuery, RoutingQuery, RoutingScore},
};
use serde_json::{Value, json};

use crate::{
    Context,
    output::{self, Table},
};

const EXAMPLES: &str = "Examples
  cozy discover --capability t2i --style anime
  cozy discover --query \"wushu action\" --kind lora
  cozy discover --lineage sdxl:pony-v6 --kind lora --json
  cozy discover --capability t2v --max-vram-gb 24";

/// Search TensorHub models, LoRAs, and benchmark routing rankings by keyword, capability, style, or lineage.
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
    /// Optional VRAM ceiling in GiB when querying benchmark routing rankings.
    #[arg(long, value_name = "GB")]
    max_vram_gb: Option<u32>,
    /// Maximum number of results (1–100).
    #[arg(long, default_value_t = 20)]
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

fn hub_client(ctx: &Context) -> Result<Client, Error> {
    let http = hub::http(None).map_err(|msg| Error::new(Kind::Internal, "hub_http", msg))?;
    Ok(
        Client::signed_in(ctx.hub(), &ctx.home, http.clone(), String::new)
            .unwrap_or_else(|_| Client::connect(ctx.hub(), http, Credential::Anonymous)),
    )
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

fn is_offline_fallback_error(err: &hub::Error) -> bool {
    match err {
        hub::Error::Call(_) => true,
        hub::Error::Hub { status, .. } => *status == 404 || *status >= 500,
        hub::Error::Credential(_) | hub::Error::Answer(_) => false,
    }
}

pub(crate) async fn exec(ctx: &Context, args: Args) -> Result<ExitCode, Error> {
    let limit = output::at_most("--limit", args.limit, 100);
    let query = effective_query(&args);
    let client = hub_client(ctx)?;

    let discover_query = DiscoverQuery {
        q: query.as_deref(),
        capability: args.capability.as_deref(),
        style: args.style.as_deref(),
        kind: args.kind.as_deref(),
        lineage: args.lineage.as_deref(),
        nsfw: args.nsfw.as_deref(),
        limit: Some(limit),
    };

    let want_routing = args.kind.as_deref() != Some("lora")
        && (args.capability.is_some() || args.style.is_some() || args.max_vram_gb.is_some());

    let discover_res = client.discover_models(&discover_query).await;
    let routing_res = if want_routing {
        let rq = RoutingQuery {
            capability: args.capability.as_deref(),
            style: args.style.as_deref(),
            max_vram_gb: args.max_vram_gb,
            limit: Some(limit),
        };
        Some(client.routing_scores(&rq).await)
    } else {
        None
    };

    let (models, total, scores, offline_fallback) = match (discover_res, routing_res) {
        (Ok(disc), Some(Ok(rout))) => (disc.models, disc.total, rout.scores, false),
        (Ok(disc), Some(Err(err))) if !is_offline_fallback_error(&err) => {
            return Err(err.refusal(|| "cozy login".to_owned()));
        }
        (Ok(disc), _) => (disc.models, disc.total, Vec::new(), false),
        (Err(err), _) if !is_offline_fallback_error(&err) => {
            return Err(err.refusal(|| "cozy login".to_owned()));
        }
        (Err(_), Some(Ok(rout))) => (Vec::new(), 0, rout.scores, false),
        (Err(_), Some(Err(err))) if !is_offline_fallback_error(&err) => {
            return Err(err.refusal(|| "cozy login".to_owned()));
        }
        (Err(_), _) => (Vec::new(), 0, Vec::new(), true),
    };

    if offline_fallback {
        let fallback_guides = offline_matching_guides(
            query.as_deref(),
            args.capability.as_deref(),
            args.style.as_deref(),
            args.lineage.as_deref(),
            limit as usize,
        );
        if ctx.json {
            output::json(&json!({
                "source": "offline-guides",
                "hub": ctx.hub().as_str(),
                "query": query.unwrap_or_default(),
                "models": Vec::<DiscoverModel>::new(),
                "routing_scores": Vec::<RoutingScore>::new(),
                "guides": fallback_guides,
            }));
            return Ok(ExitCode::SUCCESS);
        }
        output::warn(
            "TensorHub discovery endpoint is unreachable; showing matching offline official lineage guides.",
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
            "source": "tensorhub",
            "hub": ctx.hub().as_str(),
            "query": query.unwrap_or_default(),
            "total": total,
            "limit": limit,
            "models": models,
            "routing_scores": scores,
        });
        output::json(&doc);
        return Ok(ExitCode::SUCCESS);
    }

    if !scores.is_empty() {
        let mut table = Table::new(
            ctx,
            ["CAPABILITY", "STYLE", "MODEL", "TOOL", "SCORE", "VRAM"],
        );
        for s in &scores {
            let vram = if s.min_vram_gb > 0 {
                format!("{}G", s.min_vram_gb)
            } else {
                "-".to_owned()
            };
            let model_label = if s.checkpoint.is_empty() {
                s.model_ref.clone()
            } else {
                format!("{}@{}", s.model_ref, s.checkpoint)
            };
            table = table.row([
                s.capability.clone(),
                s.style.clone(),
                model_label,
                if s.tool.is_empty() {
                    "-".to_owned()
                } else {
                    s.tool.clone()
                },
                format!("{:.1}", s.score),
                vram,
            ]);
        }
        table.note("Benchmark routing rankings").print();
    }

    if models.is_empty() && scores.is_empty() {
        output::nothing(ctx, "0 matching models");
        output::next(
            ctx,
            &["cozy explain --guide", "cozy discover --capability t2i"],
        );
        return Ok(ExitCode::SUCCESS);
    }

    if !models.is_empty() {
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
        for m in &models {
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
        table.note(format!("{total} matching model(s)")).print();
    }

    output::next(ctx, &["cozy explain --guide <lineage>"]);
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offline_guides_filter_by_capability_style_lineage_and_keywords() {
        let anime = offline_matching_guides(None, Some("t2i"), Some("anime"), None, 20);
        assert!(!anime.is_empty());
        assert!(anime.iter().any(|g| g.lineage == "sdxl:pony-v6"));

        let pony = offline_matching_guides(None, None, None, Some("pony-v6"), 20);
        assert_eq!(pony.len(), 1);
        assert_eq!(pony[0].lineage, "sdxl:pony-v6");

        let typo = offline_matching_guides(Some("typography"), Some("t2i"), None, None, 20);
        assert!(!typo.is_empty());
    }

    #[test]
    fn offline_fallback_excludes_auth_and_validation_errors() {
        assert!(is_offline_fallback_error(&hub::Error::Call(
            "connection refused".into()
        )));
        assert!(is_offline_fallback_error(&hub::Error::Hub {
            status: 404,
            code: "route.not_found".into(),
            message: "not found".into(),
            remedy: String::new(),
            retry_after_s: None,
            metadata: None,
        }));
        assert!(is_offline_fallback_error(&hub::Error::Hub {
            status: 503,
            code: "service.unavailable".into(),
            message: "down".into(),
            remedy: String::new(),
            retry_after_s: None,
            metadata: None,
        }));
        assert!(!is_offline_fallback_error(&hub::Error::Hub {
            status: 401,
            code: "auth.invalid_credentials".into(),
            message: "bad token".into(),
            remedy: String::new(),
            retry_after_s: None,
            metadata: None,
        }));
        assert!(!is_offline_fallback_error(&hub::Error::Hub {
            status: 400,
            code: "discover.query_too_long".into(),
            message: "too long".into(),
            remedy: String::new(),
            retry_after_s: None,
            metadata: None,
        }));
    }
}

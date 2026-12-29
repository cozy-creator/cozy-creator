//! `cozy model ls|edit`: the Hub's model catalog, through Calcifer (CALCIFER-API.md
//! "Models"). Signed in, `ls` also lists the user's own unreleased (private) models.
use std::process::ExitCode;

use api::error::{Error, Kind};
use api::calcifer::hub::{ModelEdit, ModelEdited, ModelExpert, ModelSearch};
use serde::Serialize;
use serde_json::Value;

use api::model_ref::ModelId;
use super::{Edit, Ls};
use crate::Context;
use crate::calcifer_client::path;
use crate::output::{self, Table};

#[derive(Clone, Serialize)]
pub(super) struct Searching {
    pub(super) hub: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub(super) q: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) family: Option<String>,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub(super) tag: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub(super) no_tag: String,
    pub(super) limit: u32,
    pub(super) offset: u32,
    pub(super) role: String,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub(super) include_expert: bool,
}

pub(crate) async fn search(ctx: &Context, args: Ls, role: &str) -> Result<ExitCode, Error> {
    let query = args.query.join(" ");
    let ask = Searching {
        hub: ctx.hub().to_string(),
        q: query,
        family: args.family,
        tag: args.tags.join(","),
        no_tag: args.no_tags.join(","),
        limit: output::at_most("--limit", args.limit, 100),
        offset: args.offset,
        role: role.to_owned(),
        include_expert: args.expert,
    };
    let view = read(ctx, &ask).await?;
    if view.kept {
        output::warn("the Hub isn't answering: these are the models this computer has seen. There may be newer versions, and others.");
    }

    let browser = super::live::Catalog::new(ask.clone(), view, super::live::local_inventory(ctx).await);
    if ctx.json {
        output::json(&browser.document());
        return Ok(ExitCode::SUCCESS);
    }
    for (title, rows) in browser.tables() {
        let mut table = if ask.include_expert {
            Table::new(ctx, ["model", "family", "size", "local", "expert"])
        } else {
            Table::new(ctx, ["model", "family", "size", "local"])
        };
        for row in rows { table = table.row(row); }
        table.note(title).print();
    }
    output::say(ctx, &browser.title());
    if ask.family.is_some() || !ask.tag.is_empty() || !ask.no_tag.is_empty() {
        output::say(ctx, "Family and tag filters apply to the Hub page; local copies use the name query.");
    }
    Ok(ExitCode::SUCCESS)
}

pub(super) async fn read(ctx: &Context, ask: &Searching) -> Result<ModelSearch, Error> {
    ctx.calcifer().await?.get_query("/v1/models", ask).await
}

/// Maximum serialized byte size for TensorHub `expert` JSON (matches `tensorhub#1704`).
const MAX_EXPERT_JSON_BYTES: usize = 8192;

/// Parses and validates `--expert <json|@file|none>` locally before sending `PATCH /v1/models/{org}/{name}`.
/// Returns `Ok(None)` for `"none"` (clear), or `Ok(Some(ModelExpert))` for a validated JSON object.
pub(super) fn parse_expert_arg(raw: &str) -> Result<Option<ModelExpert>, Error> {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("none") {
        return Ok(None);
    }
    let json_text = if let Some(path_str) = trimmed.strip_prefix('@') {
        let path_str = path_str.trim();
        if path_str.is_empty() {
            return Err(Error::new(
                Kind::Usage,
                "expert_file_missing",
                "--expert @FILE requires a file path.",
            ));
        }
        std::fs::read_to_string(path_str).map_err(|why| {
            Error::new(
                Kind::NotFound,
                "expert_file_unreadable",
                format!("Could not read expert metadata file {path_str}: {why}"),
            )
        })?
    } else {
        trimmed.to_owned()
    };

    let value: Value = serde_json::from_str(&json_text).map_err(|why| {
        Error::new(
            Kind::Validation,
            "expert_json_invalid",
            format!("Invalid --expert JSON: {why}"),
        )
    })?;
    let Some(obj) = value.as_object() else {
        return Err(Error::new(
            Kind::Validation,
            "expert_json_invalid",
            "--expert must be a JSON object (or `none` to clear).",
        ));
    };
    validate_expert_object(obj)?;

    let serialized_len = serde_json::to_vec(&value).map_or(0, |v| v.len());
    if serialized_len > MAX_EXPERT_JSON_BYTES {
        return Err(Error::new(
            Kind::Validation,
            "expert_too_large",
            format!("--expert JSON exceeds the {MAX_EXPERT_JSON_BYTES}-byte limit."),
        ));
    }

    let parsed: ModelExpert = serde_json::from_value(value).map_err(|why| {
        Error::new(
            Kind::Validation,
            "expert_json_invalid",
            format!("Invalid --expert schema: {why}"),
        )
    })?;
    if let Some(rec) = &parsed.recommended {
        if let Some(cfg) = rec.cfg
            && (!cfg.is_finite() || cfg < 0.0)
        {
            return Err(Error::new(
                Kind::Validation,
                "expert_json_invalid",
                "expert.recommended.cfg must be a finite number >= 0.",
            ));
        }
        if let Some(steps) = rec.steps
            && !(1..=200).contains(&steps)
        {
            return Err(Error::new(
                Kind::Validation,
                "expert_json_invalid",
                "expert.recommended.steps must be between 1 and 200.",
            ));
        }
        if let Some(mp) = rec.megapixels
            && (!mp.is_finite() || mp <= 0.0 || mp > 32.0)
        {
            return Err(Error::new(
                Kind::Validation,
                "expert_json_invalid",
                "expert.recommended.megapixels must be > 0 and <= 32.",
            ));
        }
    }
    Ok(Some(parsed))
}

fn validate_expert_object(obj: &serde_json::Map<String, Value>) -> Result<(), Error> {
    const TOP_KEYS: &[&str] = &["summary", "capabilities", "styles", "prompting", "recommended"];
    const PROMPTING_KEYS: &[&str] = &[
        "dialect",
        "rules",
        "supports_negative_prompt",
        "default_negative_prompt",
        "avoid",
    ];
    const RECOMMENDED_KEYS: &[&str] = &["cfg", "steps", "megapixels", "aspect_ratios"];

    for key in obj.keys() {
        if !TOP_KEYS.contains(&key.as_str()) {
            return Err(Error::new(
                Kind::Validation,
                "expert_unknown_field",
                format!("Unknown field in --expert: `{key}`."),
            ));
        }
    }
    if let Some(prompting) = obj.get("prompting").filter(|v| !v.is_null()) {
        let Some(map) = prompting.as_object() else {
            return Err(Error::new(
                Kind::Validation,
                "expert_json_invalid",
                "expert.prompting must be a JSON object.",
            ));
        };
        for key in map.keys() {
            if !PROMPTING_KEYS.contains(&key.as_str()) {
                return Err(Error::new(
                    Kind::Validation,
                    "expert_unknown_field",
                    format!("Unknown field in --expert.prompting: `{key}`."),
                ));
            }
        }
    }
    if let Some(recommended) = obj.get("recommended").filter(|v| !v.is_null()) {
        let Some(map) = recommended.as_object() else {
            return Err(Error::new(
                Kind::Validation,
                "expert_json_invalid",
                "expert.recommended must be a JSON object.",
            ));
        };
        for key in map.keys() {
            if !RECOMMENDED_KEYS.contains(&key.as_str()) {
                return Err(Error::new(
                    Kind::Validation,
                    "expert_unknown_field",
                    format!("Unknown field in --expert.recommended: `{key}`."),
                ));
            }
        }
    }
    Ok(())
}

pub(super) async fn apply_edit(ctx: &Context, args: Edit) -> Result<(ModelId, ModelEdited), Error> {
    let model_id = ModelId::hub(&args.model)?;
    let expert = match args.expert.as_deref() {
        Some(raw) => Some(parse_expert_arg(raw)?),
        None => None,
    };
    let ask = ModelEdit {
        hub: Some(ctx.hub().to_string()),
        family: args.family,
        triggers: args.triggers,
        strength: args.strength.map(|s| s.0),
        add_tags: args.tag,
        remove_tags: args.untag,
        expert,
    };
    if ask.family.is_none()
        && ask.triggers.is_none()
        && ask.strength.is_none()
        && !ask.tags_change()
        && ask.expert.is_none()
    {
        return Err(Error::new(Kind::Usage, "model_edit_empty", "No model changes specified")
            .next("cozy model edit --help"));
    }
    let edited: ModelEdited = ctx.calcifer().await?.patch(&path(&["v1", "models", &model_id.org, &model_id.name]), &ask).await?;
    Ok((model_id, edited))
}

pub(super) fn print_edited(model_id: &ModelId, edited: &ModelEdited) {
    for warning in &edited.warnings {
        output::warn(warning);
    }
    anstream::println!("Updated {}.", api::names::shown(&model_id.to_string()));
}

pub(crate) async fn edit(ctx: &Context, args: Edit) -> Result<ExitCode, Error> {
    let (model_id, edited) = apply_edit(ctx, args).await?;
    if ctx.json {
        output::json(&edited);
        return Ok(ExitCode::SUCCESS);
    }
    print_edited(&model_id, &edited);
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_expert_arg_handles_inline_json_file_none_and_validation() {
        // Explicit `none` clears expert metadata.
        assert_eq!(parse_expert_arg("none").unwrap(), None);
        assert_eq!(parse_expert_arg(" NONE ").unwrap(), None);

        // Inline JSON parses cleanly.
        let parsed = parse_expert_arg(
            r#"{"summary":"Photoreal SDXL","capabilities":["t2i"],"styles":["photoreal"],"prompting":{"dialect":"natural","supports_negative_prompt":true},"recommended":{"cfg":6.5,"steps":28,"megapixels":1.0}}"#,
        )
        .unwrap()
        .expect("expert object");
        assert_eq!(parsed.summary.as_deref(), Some("Photoreal SDXL"));
        assert_eq!(parsed.capabilities, vec!["t2i"]);
        assert_eq!(parsed.recommended.as_ref().and_then(|r| r.steps), Some(28));

        // `@file` loads and validates from disk.
        let dir = tempfile::tempdir().unwrap();
        let file_path = dir.path().join("expert.json");
        std::fs::write(
            &file_path,
            r#"{"summary":"From file","prompting":{"dialect":"pony","avoid":["prose"]}}"#,
        )
        .unwrap();
        let from_file = parse_expert_arg(&format!("@{}", file_path.display()))
            .unwrap()
            .expect("from file");
        assert_eq!(from_file.summary.as_deref(), Some("From file"));
        assert_eq!(
            from_file.prompting.as_ref().and_then(|p| p.dialect.as_deref()),
            Some("pony")
        );

        // Non-object JSON, unknown keys, and out-of-range steps fail locally.
        assert!(parse_expert_arg("[]").is_err());
        assert!(parse_expert_arg("null").is_err());
        assert!(parse_expert_arg(r#"{"unknown":1}"#).is_err());
        assert!(parse_expert_arg(r#"{"prompting":{"bogus":true}}"#).is_err());
        assert!(parse_expert_arg(r#"{"recommended":{"steps":0}}"#).is_err());
        assert!(parse_expert_arg(r#"{"recommended":{"steps":500}}"#).is_err());
        assert!(parse_expert_arg(r#"{"recommended":{"cfg":-1.0}}"#).is_err());
        assert!(parse_expert_arg(r#"{"recommended":{"megapixels":64.0}}"#).is_err());
    }
}

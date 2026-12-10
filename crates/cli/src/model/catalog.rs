//! `cozy model ls|edit`: the Hub's model catalog, through Calcifer (CALCIFER-API.md
//! "Models"). Signed in, `ls` also lists the user's own unreleased (private) models.
use std::process::ExitCode;

use api::error::{Error, Kind};
use api::calcifer::hub::{ModelEdit, ModelEdited, ModelSearch};
use serde::Serialize;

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
    };
    let view = read(ctx, &ask).await?;

    let browser = super::live::Catalog::new(ask.clone(), view, super::live::local_inventory(ctx).await);
    if ctx.json {
        output::json(&browser.document());
        return Ok(ExitCode::SUCCESS);
    }
    for (title, rows) in browser.tables() {
        let mut table = Table::new(ctx, ["model", "family", "size", "local"]);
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

pub(super) async fn apply_edit(ctx: &Context, args: Edit) -> Result<(ModelId, ModelEdited), Error> {
    let model_id = ModelId::hub(&args.model)?;
    let ask = ModelEdit {
        hub: Some(ctx.hub().to_string()),
        family: args.family,
        triggers: args.triggers,
        strength: args.strength.map(|s| s.0),
        add_tags: args.tag,
        remove_tags: args.untag,
    };
    if ask.family.is_none() && ask.triggers.is_none() && ask.strength.is_none() && !ask.tags_change() {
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

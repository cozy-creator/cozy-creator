//! One take of a box made with another tool than its own (cl-1912): upscaled, a part made anew, its background gone. The box keeps its words,
//! model and settings, as all of it stands only in the render's own copy of the project.
use std::sync::Arc;

use api::{calcifer::{AskedWith, project::{Runs, With}}, error::{Error, Kind}};
use serde_json::json;

use super::{Doc, assets, find, folder::{Folder, Take}, format::{self, EnhancedPrompt}, written::{TOOL, Written}};
use crate::api::Api;

/// What stays of the box in that copy: what it is, and whether its words are rewritten.
const STAYS: [&str; 4] = [format::NODE_KIND, format::ASSET_TYPE, "description", format::REWRITER];

/// `with` in the place of all that box `names` is made with, in `written`, a render's or an estimate's own copy of the project.
pub(super) async fn put(api: &Arc<Api>, folder: &Folder, names: &[String], with: &With, written: &mut Written) -> Result<(), Error> {
    let [name] = names else {
        return Err(Error::new(Kind::Usage, "take_with", "A take with another tool is of one box, so name one."));
    };
    let doc = Doc::asked(folder, written)?;
    let asset = &doc.assets[find(&doc, name)?];
    let (name, kind) = (asset.name.clone(), asset.kind.clone());
    if let Some(of) = &with.of {
        folder.reading_lock(|lock| super::upscales::upscalable(lock, &name, of))??;
    }
    if asset.character().is_some() || kind == format::TEXT {
        return Err(Error::new(Kind::Usage, "take_with", format!("{name} takes no other tool for one take: only a picture, video or audio box does.")));
    }
    if let Some(makes) = assets::made_by(api, folder, &with.tool).await.filter(|makes| *makes != kind) {
        return Err(Error::new(Kind::Validation, "asset_tool_kind", format!("{name} is a box of {kind}, and {} makes {makes}.", with.tool))
            .remedy(format!("Put it on a new box that mentions <{name}>.")));
    }
    let held = written.get_mut(&name)?;
    held.fields.retain(|(field, _)| STAYS.contains(&field.as_str()));
    let mut fields = with.fields.clone();
    // Each is another run of it, so never the seed of one before.
    if with.of.is_some() { fields.remove("seed"); }
    written.set(&name, &fields)?;
    written.get_mut(&name)?.set(TOOL, json!(with.tool));
    Ok(())
}

/// Refuses what goes on from a take or asks for something else of the box: such a take is made by `with` alone.
pub(super) fn alone(asked: &Runs) -> Result<(), Error> {
    let more = asked.pickup.is_some() || asked.question.is_some() || !asked.returned.is_empty() || asked.character_look.is_some()
        || asked.target_video_shot().is_some() || asked.video_makes.is_some();
    match more {
        true => Err(Error::new(Kind::Usage, "take_with", "A take with another tool goes on from none, and is no shot, chat or Look.")),
        false => Ok(()),
    }
}

/// `take` as its run keeps it, to be asked again from there with the same rewrite: a canceled one leaves nothing else.
pub(super) fn kept(doc: &Doc, i: usize, take: Option<&Take>, model: &str, rewrite: Option<&EnhancedPrompt>) -> Option<AskedWith> {
    let mut with = take?.with.clone()?;
    if let Some(rewrite) = rewrite {
        with.fields.insert(format::ENHANCED.into(), json!({ model: rewrite.to_value() }));
    }
    Some(AskedWith { box_id: doc.assets[i].id.clone(), with })
}

//! `/v1/projects/{id}/assets`: what a project holds, in the page's words. A tool dropped on the canvas, its inputs set one by one, gone;
//! undo brings it back. Each is one call, one transaction, that the CLI sees at once.
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use axum::{
    Json,
    body::Bytes,
    extract::{Path, Query, State, rejection::BytesRejection},
    http::StatusCode,
};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use api::{
    error::{Error, Kind},
    calcifer::project::{NewAsset, AssetDeleted, AssetMade, AssetsRead, Copied, Copies, AssetPatch, AssetPatched, AssetVersions, NewVersion, ReadAssets, Version as VersionRow, VersionMoved, VersionPatch, VersionPatched},
    calcifer::tool::{self, FieldType},
};

use super::{
    Doc, Host, Project, Tool, Walk, binder, canvas, cancelled, deleted_why, stop_at_machines, find, folder, format, graph::{mention, name_key}, history::{self, Took}, keep_file, listed,
    measure_soon, model, noun, values,
    written::{Boxed, Start, Words, Written},
};
use crate::api::{Api, Refusal, parse};

#[cfg(test)]
#[path = "assets_tests.rs"]
mod tests;

/// What to call an asset with no name asked when its tool can't be read: its package's word, numbered, with no release.
fn tool_name(tool: &str) -> Option<String> {
    let (package, _) = tool.rsplit_once('/')?;
    format::plain_name(&tool::first_of(tool::package_word(package.split('@').next()?)))
}

/// No box by that name: another writer may have renamed or deleted it, which a client hears of on its stream.
fn own_lines(name: &str) -> Error {
    Error::new(Kind::NotFound, "asset_unknown", format!("There's no box called {name} in this project.")).next("cozy status")
}

/// What `tool` makes, as the project last read it, else as reading it now says: none when it can't be read, which refuses nothing.
pub(super) async fn made_by(api: &Arc<Api>, folder: &folder::Folder, tool: &str) -> Option<String> {
    let plain = format::plain_tool(tool, folder);
    if tool::is_auto(&plain) {
        return None;
    }
    if let Some(kind) = format::kind_made_here(&plain) {
        return Some(kind.to_owned());
    }
    if let Ok(Some(kind)) = folder.reading_lock(|lock| lock.makes.get(&plain).cloned()) {
        return Some(kind);
    }
    crate::toolbox::read(api, tool, &folder.dir).await.ok().map(|(kind, _)| kind)
}

/// `POST /v1/projects/{id}/assets`: an asset from a tool, its row, and what its drop pushed aside, in one transaction. What the tool makes
/// comes with the ask or is held already, so a page waits on no read. A client that says nothing has the tool read, which refuses what can't
/// be one; a Hub that's away refuses nothing, and a render says.
pub(super) async fn create(
    State(api): State<Arc<Api>>,
    Path(id): Path<String>,
    body: Result<Bytes, BytesRejection>,
) -> Result<(StatusCode, Json<AssetMade>), Refusal> {
    Box::pin(async move {
        let mut asked: NewAsset = parse(&body?)?;
        let project = api.projects.get(&api, &id)?;
        let ready = ready_new(&api, &project.folder, &mut asked).await.map_err(Refusal)?;
        // Its answer is kept with it, in its transaction (cl-885).
        let folder = &project.folder;
        let made = folder.act(|| {
            let made = made(folder, &project.id, &asked, &ready)?;
            super::keyed::answering(StatusCode::CREATED, &made);
            Ok(made)
        }).map_err(Refusal)?;
        Ok((StatusCode::CREATED, Json(made)))
    }).await
}

/// What a new box needs read before its transaction: what its tool makes and calls a box of it, its models checked.
pub(super) struct NewReady {
    text_asset: bool,
    plain: Option<String>,
    said: Option<String>,
    wanted: String,
}

/// `asked` read as `create` reads it, its kind put in its fields.
pub(super) async fn ready_new(api: &Arc<Api>, folder: &folder::Folder, asked: &mut NewAsset) -> Result<NewReady, Error> {
    let hint = format::node_kind(asked.fields.get(format::NODE_KIND))?.map(str::to_owned);
    format::asset_type(asked.fields.get(format::ASSET_TYPE))?;
    format::enhanced_map(asked.fields.get(format::ENHANCED))?;
    format::rewriter_choice(asked.fields.get(format::REWRITER))?;
    if asked.kind.as_deref().is_some_and(|kind| !format::KINDS.contains(&kind) && kind != format::TEXT) {
        return Err(Error::new(Kind::Validation, "asset_kind", "A box's kind must be text, image, video or audio."));
    }
    if let Some(name) = asked.name.as_deref().filter(|_| asked.exact) {
        format::new_name(name)?;
    }
    let no_tool = asked.tool.is_empty();
    let declared = asked.kind.clone().or(hint);
    let text_asset = no_tool && declared.as_deref().is_none_or(|kind| kind == format::TEXT);
    if text_asset && !asked.fields.contains_key(format::TEXT) {
        return Err(Error::new(Kind::Validation, "asset_says_nothing", "A box needs a tool, some text, or a kind of media.").remedy("Pick a tool, write some text, or make it an image, video or audio box."));
    }
    if let Some(from) = asked.reads.clone().filter(|_| !no_tool) {
        read_from(api, folder, asked, &from).await?;
    }
    let plain = (!no_tool).then(|| format::plain_tool(&asked.tool, folder));
    let intrinsic_edit = plain.as_deref() == Some(tool::EDIT);
    let intrinsic_auto = plain.as_deref().is_some_and(tool::is_auto);
    if intrinsic_auto && declared.as_deref() == Some(format::TEXT) {
        return Err(Error::new(
            Kind::Validation,
            "asset_tool_kind",
            "This text box can't use cozy/auto.",
        )
        .remedy("Use cozy/auto on an image, video, or audio box."));
    }
    let said = if intrinsic_edit {
        Some(tool::edit().makes)
    } else if intrinsic_auto {
        Some(declared.unwrap_or_else(|| "image".to_owned()))
    } else {
        declared
    };
    let unsaid = said.is_none() && !plain.as_ref().is_some_and(|plain| folder.reading_lock(|lock| lock.makes.contains_key(plain)).unwrap_or(false));
    let read = if plain.is_some() && !intrinsic_auto && (unsaid || asked.name.is_none()) {
        match crate::toolbox::read(api, &asked.tool, &folder.dir).await {
            Ok(read) => Some(read),
            Err(why) if unsaid && matches!(why.kind, Kind::NotFound | Kind::Usage | Kind::Validation) => return Err(why),
            Err(_) => None,
        }
    } else {
        None
    };
    let (read_kind, read_name) = if intrinsic_auto {
        let auto = tool::auto_tool(said.as_deref().unwrap_or("image"));
        (Some(auto.makes), Some(auto.name))
    } else {
        read.unzip()
    };
    let said = said.or(read_kind).or_else(|| plain.as_ref().and_then(|plain| folder.reading_lock(|lock| lock.makes.get(plain).cloned()).ok().flatten()));
    let kind = if intrinsic_edit { Some("video") } else if text_asset { Some(format::TEXT) } else { said.as_deref() };
    if let Some(kind) = kind { asked.fields.insert(format::NODE_KIND.to_owned(), Value::String(kind.to_owned())); }
    if !no_tool && ["models", "lora"].iter().any(|field| asked.fields.get(*field).is_some_and(|value| !value.is_null())) {
        crate::toolbox::validate_models(api, &asked.tool, &folder.dir, &asked.fields).await?;
    }
    let wanted = asked.name.as_deref().and_then(format::plain_name).or_else(|| read_name.as_deref().and_then(format::plain_name)).or_else(|| tool_name(&asked.tool)).unwrap_or_else(|| if text_asset { format::TEXT } else { said.as_deref().unwrap_or("asset") }.to_owned());
    Ok(NewReady { text_asset, plain, said, wanted })
}

/// The box `asked` makes, its row and what its drop pushed aside, in one transaction (or the act it's in).
/// `fields` as `tool` declares them, checked as `cozy apply` checks them (`values::checked`), each kept as it's fixed, and what was said of
/// them. Only a tool Calcifer declares itself, read with no package described: a package's is its release's, which `cozy apply` reads
/// (#4042's review: one rule for the Edit's rate, shape and size on every write).
fn declared_checked(tool: Option<&str>, kind_hint: Option<&str>, fields: &mut Map<String, Value>) -> Result<Vec<String>, Error> {
    let kind = fields.get(format::NODE_KIND).and_then(Value::as_str).or(kind_hint);
    let Some(declared) = tool.and_then(|t| crate::toolbox::declared_here_for_kind(t, kind)) else { return Ok(vec![]) };
    let reads = values::reads_of(&declared.id);
    let mut said = vec![];
    for field in &declared.fields {
        let Some(value) = fields.get(&field.field) else { continue };
        let (kept, lines) = values::checked(field, value, reads).map_err(|why| Error::new(Kind::Validation, "field_invalid", why))?;
        said.extend(lines);
        fields.insert(field.field.clone(), kept);
    }
    Ok(said)
}

pub(super) fn made(folder: &folder::Folder, id: &str, asked: &NewAsset, ready: &NewReady) -> Result<AssetMade, Error> {
    let NewReady { text_asset, plain, said, wanted } = ready;
    folder.act(|| {
        // Chosen in the transaction that writes it: no other write comes between.
        let names = folder.reading_boxes(Written::names)?;
        let free = folder.reading_lock(|lock| {
            if *text_asset {
                format::refuse_tag(lock, wanted)?;
            }
            Ok::<_, Error>(format::free_of(|name| names.contains(&name_key(name)), lock, wanted))
        })??;
        if asked.exact && free != *wanted {
            return Err(format::name_taken(&Doc::load(folder)?, wanted));
        }
        let name = free;
        let key = name_key(&name);
        let stale_claim = folder.reading_lock(|lock| lock.has_stale_claim(&name))?
            || folder.walk_now().map(|walk| walk.walk.renames.iter().any(|(was, _)| name_key(was) == key))?;
        if stale_claim {
            folder.update_lock(|lock| lock.claim(&name))?;
        }
        // What it outputs: what `defaults` fill of it before it has a version. Never pin multi-kind `cozy/auto` to a single kind.
        if let Some((plain, kind)) = plain
            .as_ref()
            .filter(|plain| !tool::is_auto(plain))
            .zip(said.as_ref())
            .filter(|(plain, kind)| folder.reading_lock(|lock| lock.makes.get(*plain) != Some(*kind)).unwrap_or(true))
        {
            folder.update_lock(|lock| drop(lock.makes.insert(plain.clone(), kind.clone())))?;
        }
        // Its row with it: a page that reads the name has somewhere to put it, and places nothing of its own.
        if let Some(card) = asked.at.clone() {
            canvas::set(folder, id, BTreeMap::from([(name.clone(), Some(card))]))?;
        }
        let kept = canvas::pushed(folder, id, asked.moves.clone(), &asked.placed)?;
        let mut fields = asked.fields.clone();
        declared_checked(Some(asked.tool.as_str()), said.as_deref(), &mut fields)?;
        if let Some(value) = fields.get(format::VIDEO_TIMELINE) {
            super::video_timeline::check(folder, said.as_deref(), value, None)?;
        }
        folder.edit(|written| written.added(&name, &asked.tool, &fields).map(drop))?;
        let (box_id, etag) = folder
            .reading_boxes(|written| written.get(&name).map(|held| (held.id.clone(), held.etag())))?
            .ok_or_else(|| own_lines(&name))?;
        Ok(AssetMade { name, id: box_id, etag, kept })
    })
}

/// `POST /v1/projects/{id}/copies`: boxes copied, as a person copies them on the canvas, in one transaction: one entry of the history, which
/// undo takes back whole. Each is its box called its name counted up, its fields with a mention of a box copied with it naming that box's copy,
/// and its versions as the lock holds them: the same files by hash, no bytes copied, and its approval naming the same version.
pub(super) async fn copy(
    State(api): State<Arc<Api>>,
    Path(id): Path<String>,
    body: Result<Bytes, BytesRejection>,
) -> Result<(StatusCode, Json<Copied>), Refusal> {
    let asked: Copies = parse(&body?)?;
    if asked.boxes.is_empty() {
        return Err(Refusal(Error::new(Kind::Validation, "copies_none", "Name a box to copy.")));
    }
    let project = api.projects.get(&api, &id)?;
    let id = project.id.clone();
    let folder = &project.folder;
    let buried = std::cell::Cell::new(false);
    let copied = folder.act(|| {
        let written = folder.written()?;
        let mut taken = written.names();
        let mut pairs = Vec::with_capacity(asked.boxes.len());
        for copy in &asked.boxes {
            let from = written.get(&copy.from).ok_or_else(|| own_lines(&copy.from))?.name.clone();
            // Chosen in the transaction that writes it, past the others it makes.
            let name = folder.reading_lock(|lock| format::free_of(|name| taken.contains(&name_key(name)), lock, &from))?;
            taken.insert(name_key(&name));
            pairs.push((from, name, copy.at.clone()));
        }
        let copies: BTreeMap<String, String> = pairs.iter().map(|(from, name, _)| (name_key(from), name.clone())).collect();
        let renamed = |inner: &str| {
            mention(inner).and_then(|read| {
                Some(format!("{}{}{}", read.written_prefix(), copies.get(&name_key(read.name))?, read.suffix(inner)))
            })
        };
        let rows: BTreeMap<String, Option<api::calcifer::project::Card>> = pairs
            .iter()
            .filter_map(|(_, name, at)| {
                let mut card = at.clone()?;
                if let Some(target) = card.attached_to.as_deref() {
                    card.attached_to = copies.get(&name_key(target)).cloned();
                }
                Some((name.clone(), Some(card)))
            })
            .collect();
        if !rows.is_empty() {
            canvas::set(folder, &id, rows)?;
        }
        let kept = canvas::pushed(folder, &id, asked.moves.clone(), &asked.placed)?;
        // A Character can precede its copied photo in the user's selection.
        let mut take_ids = BTreeMap::new();
        folder.update_lock(|lock| {
            for (from, name, _) in &pairs {
                let held = lock.asset(from).cloned();
                lock.claim(name);
                let Some(held) = held else { continue };
                let key = name_key(name);
                // What waits under its name for a rename or `reclaim` stays an orphan's, its files purged when its window ends.
                if lock.bury(&key) {
                    buried.set(true);
                }
                // Versions of its own, a chat's still going on from each other.
                let mut versions = held.versions;
                let mut ids = BTreeMap::new();
                // An upscale of a take that isn't copied, a deleted one, isn't either.
                let mut films = held.films;
                films.retain(|film| film.upscale_of.as_ref().is_none_or(|of| versions.iter().any(|take| take.id == of.take)));
                for version in versions.iter_mut().chain(&mut films) {
                    let id = super::new_key();
                    let old = std::mem::replace(&mut version.id, id.clone());
                    if !old.is_empty() {
                        ids.insert(old, id);
                    }
                }
                for version in versions.iter_mut().chain(&mut films) { version.beside_as(&ids); }
                for turn in versions.iter_mut().filter_map(|version| version.turn.as_mut()) {
                    for named in turn.after.iter_mut().chain(turn.summed.iter_mut().chain(&mut turn.ahead).filter_map(|summed| summed.from.as_mut())) {
                        if let Some(id) = ids.get(named) {
                            named.clone_from(id);
                        }
                    }
                }
                take_ids.insert(key.clone(), ids);
                lock.assets.insert(key, folder::Asset { id: String::new(), name: name.clone(), versions, films, discarded: vec![], unread: vec![], tried: None, failed: None, upscales_failed: Default::default(), ..held });
            }
        })?;
        // Remap timeline source pins to a copied source only when that old take ID maps uniquely in this batch.
        let mut copied_takes: BTreeMap<&str, Option<&str>> = BTreeMap::new();
        for name in copies.values() {
            let Some(ids) = take_ids.get(&name_key(name)) else { continue };
            for (old, new) in ids {
                copied_takes
                    .entry(old.as_str())
                    .and_modify(|slot| *slot = None)
                    .or_insert(Some(new.as_str()));
            }
        }
        folder.edit(|written| pairs.iter().try_for_each(|(from, name, _)| {
            written.copied(from, name, &renamed)?;
            remap_copied_pins(written.get_mut(name)?, &take_ids, &copied_takes);
            Ok(())
        }))?;
        let made = pairs.iter().map(|(_, name, _)| -> Result<AssetMade, Error> {
            let (box_id, etag) = folder
                .reading_boxes(|written| written.get(name).map(|held| (held.id.clone(), held.etag())))?
                .ok_or_else(|| own_lines(name))?;
            Ok(AssetMade { name: name.clone(), id: box_id, etag, kept: BTreeMap::new() })
        });
        let copied = Copied { made: made.collect::<Result<_, _>>()?, kept };
        // Its answer is kept with it, in its transaction (cl-885).
        super::keyed::answering(StatusCode::CREATED, &copied);
        Ok(copied)
    });
    let copied = copied.map_err(Refusal)?;
    if buried.get() {
        super::purge::deleted(&id, super::now_ms() + super::purge::window_ms());
    }
    for reading in project.walker.lock().expect("walker lock").readings.values_mut() {
        copied.made.iter().for_each(|made| reading.moved(&made.name));
    }
    Ok((StatusCode::CREATED, Json(copied)))
}

/// Remap stable version links only. Sheet digests, Look IDs and external
/// source pins retain their original identity.
fn remap_copied_pins(
    held: &mut Boxed,
    take_ids: &BTreeMap<String, BTreeMap<String, String>>,
    copied_takes: &BTreeMap<&str, Option<&str>>,
) {
    let remap = |name: &str, pin: &mut Value| {
        if let Some(old) = pin.as_str().filter(|s| !s.is_empty())
            && let Some(id) = take_ids.get(&name_key(name)).and_then(|ids| ids.get(old))
        {
            *pin = Value::String(id.clone());
        }
    };
    for (field, value) in &mut held.fields {
        if field == format::SELECTED_VERSION_ID {
            remap(&held.name, value);
            continue;
        }
        if field == format::VIDEO_TIMELINE {
            let remap_take_id = |pin: &mut Value| {
                if let Some(old) = pin.as_str().filter(|s| !s.is_empty())
                    && let Some(id) = take_ids
                        .get(&name_key(&held.name))
                        .and_then(|ids| ids.get(old))
                        .map(String::as_str)
                        .or_else(|| copied_takes.get(old).copied().flatten())
                {
                    *pin = Value::String(id.to_owned());
                }
            };
            // Legacy v1 single source
            if let Some(pin) = value.get_mut("source").and_then(|source| source.get_mut("take_id")) {
                remap_take_id(pin);
            }
            // Canonical v2 edit_sources & audio_tracks
            for key in ["edit_sources", "audio_tracks"] {
                for clip in value.get_mut(key).and_then(Value::as_array_mut).into_iter().flatten() {
                    if let Some(pin) = clip.get_mut("take_id") {
                        remap_take_id(pin);
                    }
                }
            }
            // Files its shots read
            for shot in value.get_mut("shots").and_then(Value::as_array_mut).into_iter().flatten() {
                for r in shot.get_mut("refs").and_then(Value::as_array_mut).into_iter().flatten() {
                    if r.get("kind").and_then(Value::as_str) == Some("digest")
                        && let Some(pin) = r.get_mut("take_id")
                    {
                        remap_take_id(pin);
                    }
                }
            }
            continue;
        }
        if field != "character" || !value.get("looks").is_some_and(Value::is_array) {
            continue;
        }
        for look in value.get_mut("looks").and_then(Value::as_array_mut).into_iter().flatten() {
            for key in ["approved", "fromTakeId"] {
                if let Some(pin) = look.get_mut(key) {
                    remap(&held.name, pin);
                }
            }
            for take in look.get_mut("takes").and_then(Value::as_array_mut).into_iter().flatten() {
                if let Some(pin) = take.get_mut("id") {
                    remap(&held.name, pin);
                }
            }
        }
        let raw_count = value["rawPins"].as_array().map_or(0, Vec::len);
        for i in 0..raw_count {
            // The mention now names the new photo if its source was copied.
            let Some(name) = value["raws"][i].as_str()
                .and_then(|s| s.strip_prefix('<')?.strip_suffix('>'))
                .and_then(mention).map(|m| m.name.to_owned()) else { continue };
            if let Some(pin) = value["rawPins"][i].get_mut("takeId") {
                remap(&name, pin);
            }
        }
    }
}

/// `GET /v1/projects/{id}/assets/{name}`: the asset and each of its versions.
pub(super) async fn read(State(api): State<Arc<Api>>, Path((id, name)): Path<(String, String)>, Query(asked): Query<Asked>) -> Result<Json<AssetVersions>, Refusal> {
    Box::pin(async move {
        let project = api.projects.get(&api, &id)?;
        let model = model::of(&api, &project).await.map_err(Refusal)?;
        let (doc, lock) = (&model.doc, &model.lock);
        let i = find(doc, &name).map_err(Refusal)?;
        let asset = model.row(&project, i);
        let pinned = asset.approved;
        let recovered = authored_versions(&project, doc, lock, &model.stand, i);
        let versions = (lock.asset(&asset.name).into_iter().flat_map(|held| &held.versions))
            .map(|version| VersionRow {
                number: version.number,
                created_at_ms: version.created_at_ms,
                files: listed(lock, &version.files).into_iter().map(|(output, mut file)| {
                    file.metadata = version.metadata.get(&output).cloned().unwrap_or_default();
                    (output, file)
                }).collect(),
                made_by: version.tool.clone().or_else(|| asset.tool.clone()),
                seed: version.seed,
                runs: version.run.into_iter().collect(),
                approved: Some(version.number) == pinned,
                warnings: version.warnings.clone(),
                pickup: version.pickup.clone(),
                text: lock.asset(&asset.name).and_then(|held| held.text_of(version.number)).map(str::to_owned),
                fields: version.fields.clone().or_else(|| recovered.get(&version.inputs).cloned()).map(|mut fields| {
                    super::video_timeline::upgrade_fields_map(&mut fields);
                    fields
                }),
                execution_ms: (version.execution_ms > 0).then_some(version.execution_ms),
                routed: version.routed.clone(),
                inferred_params: version.inferred_params.clone(),
                selected_references: version.selected_references.clone(),
                omitted_references: version.omitted_references.clone(),
                failure: version.failure.clone(),
            })
            .collect();
        let discarded = lock.asset(&asset.name).into_iter().flat_map(|held| &held.discarded).map(|version| version.number).collect();
        // What can't make the call, a package the Hub doesn't have among them, is said with no call: the asset and its versions still answer.
        let (call, call_warnings) = match asked.call && doc.makes(i) && doc.tool(i).is_none() {
            true if tool::is_auto(&doc.target(i)) => (
                None,
                vec!["cozy/auto selects its concrete tool, checkpoint, and LoRAs at render time; your prompt is sent verbatim.".to_owned()],
            ),
            true => {
                let bound = async {
                    let hub = api.machines.hubs.default_origin();
                    let on = [crate::runs::default_on(&api)];
                    // Read as a quote reads it: nothing installed, started or moved on any machine to show a call (cl-1115).
                    let package = Host::new(&api).foreseen(&hub, &doc.target(i), &project.folder.dir, &on).await?;
                    let function = package.maker()?.map(|maker| maker.function).unwrap_or_default();
                    let callable = package.callable(&function).ok_or_else(|| Error::new(Kind::NotFound, "callable_unknown", format!("{} has no function called {function}.", package.name)))?;
                    let (mut fields, reserved, stand, title) = (doc.inputs_for(i, &callable), package.reserved(), &model.stand, package.title());
                    let enhanced = doc.enhanced_in_force(i, stand);
                    if enhanced.is_none() {
                        fields = doc.told_fields(i, fields);
                    }
                    let call = binder::Call { name: &asset.name, tool: &doc.target(i), package: &package.name, title: &title, callable: &callable, fields: &fields, reserved: &reserved, doc, own: Some(i), lock, stand, gone: &Default::default(), pickup: None, inline: &[], enhanced };
                    let bound = binder::bind(&call)?;
                    let unused = bound.unused.iter().map(|unused| unused.line(&asset.name));
                    Ok::<_, Error>((bound.payload, bound.warnings.into_iter().chain(unused).collect::<Vec<String>>()))
                };
                match bound.await {
                    Ok((payload, said)) => (Some(serde_json::Value::Object(payload)), said),
                    Err(why) => (None, vec![why.into_message()]),
                }
            }
            false => (None, vec![]),
        };
        Ok(Json(AssetVersions { asset, versions, heads: model.heads(), discarded, call, call_warnings }))
    }).await
}

/// How many boxes one read may name: a page reads more than this whole.
const READ_MOST: usize = 256;

/// `POST /v1/projects/{id}/read` `{names}`: each box named as it stands, or that it's gone, at once and as an answer: a box deleted as it was
/// asked for is said gone, never a 404, which a browser logs as an error.
pub(super) async fn read_many(State(api): State<Arc<Api>>, Path(id): Path<String>, body: Result<Bytes, BytesRejection>) -> Result<Json<AssetsRead>, Refusal> {
    let asked: ReadAssets = parse(&body?)?;
    if asked.names.len() > READ_MOST {
        return Err(Refusal(Error::new(Kind::Validation, "read_too_many", format!("You named {} boxes, more than the {READ_MOST} Cozy reads at once.", asked.names.len())).remedy("Read the whole project instead.")));
    }
    let project = api.projects.get(&api, &id)?;
    let covered = crate::events::snapshot_cursor_for(&project.id);
    let model = model::of(&api, &project).await.map_err(Refusal)?;
    let (found, gone): (Vec<_>, Vec<_>) = asked.names.into_iter().map(|name| (model.doc.find(&name), name)).partition(|(i, _)| i.is_some());
    let is: Vec<usize> = found.iter().filter_map(|(i, _)| *i).collect();
    Ok(Json(AssetsRead { found: model.rows_of(&project, &is), gone: gone.into_iter().map(|(_, name)| name).collect(), heads: model.heads(), seq: model.seq(), covered }))
}

#[derive(Deserialize)]
pub(super) struct Asked {
    /// The call its binder would send now.
    #[serde(default)]
    call: bool,
}

/// `PATCH /v1/projects/{id}/assets/{name}`: the fields it names set over what it holds this moment, in one transaction, whoever wrote
/// them last; the rest stay (cl-904, Paul 11-12: a page's writes merge field by field, never refused). A render going keeps the text it was
/// asked with.
pub(super) async fn patch(
    State(api): State<Arc<Api>>,
    Path((id, name)): Path<(String, String)>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Json<AssetPatched>, Refusal> {
    Box::pin(async move {
        let asked: AssetPatch = parse(&body?)?;
        let project = api.projects.get(&api, &id)?;
        let folder = &project.folder;
        let ready = ready_patch(&api, folder, &name, &asked).await.map_err(Refusal)?;
        // What each field written came to, whole, and the heads it's at: what the page types on next.
        let typed = asked.typed.iter().flat_map(|typed| typed.fields.keys().map(|path| path.split('.').next().unwrap_or(path)));
        let fields: BTreeSet<&str> = asked.fields.keys().map(String::as_str).chain(typed).collect();
        let came = |written: &Written| -> BTreeMap<String, Value> {
            let held = written.get(&name).map(Boxed::map).unwrap_or_default();
            fields.iter().map(|field| ((*field).to_owned(), super::tools::on_the_wire(&held, field))).collect()
        };
        // Its answer is kept with it, in its transaction, at the heads it commits (cl-885).
        let mut patched = folder.act(|| {
            let mut patched = patched(folder, &name, &asked, &ready)?;
            match fields.is_empty() {
                true => super::keyed::answering(StatusCode::OK, &patched),
                false => {
                    patched.fields = folder.reading_boxes(came)?;
                    let said = patched.clone();
                    super::keyed::answering_at(StatusCode::OK, move |_, heads| AssetPatched { heads: heads.to_vec(), ..said.clone() });
                }
            }
            Ok(patched)
        }).map_err(Refusal)?;
        if !fields.is_empty() {
            (patched.fields, patched.heads) = folder.reading_document(|written, heads| (came(written), heads)).map_err(Refusal)?;
        }
        let words = asked.tool.is_some() || fields.contains(format::PROMPT);
        let settings = fields.iter().any(|field| !matches!(*field, format::ENHANCED | "starred"));
        if (words || settings)
            && let Ok(Some(box_id)) = folder.reading_boxes(|written| written.get(&name).map(super::unseen::id_of))
        {
            // New words are asked for as their person pauses or leaves them; nobody asks again for a setting.
            match words {
                true => drop(api.enhancer.cancel_box(&project.id, &box_id)),
                false => super::vlm_routes::follow(&api, &project, &name, &box_id),
            }
        }
        Ok(Json(patched))
    }).await
}

/// What a write of `asked` to box `name` needs read before its transaction: its models checked, what a new tool makes, and where it starts.
pub(super) struct PatchReady {
    validated_tool: Option<String>,
    incoming: Option<String>,
    start: Option<Start>,
    words: Words,
}

/// `asked` of box `name` read as `patch` reads it.
pub(super) async fn ready_patch(api: &Arc<Api>, folder: &folder::Folder, name: &str, asked: &AssetPatch) -> Result<PatchReady, Error> {
    format::node_kind(asked.fields.get(format::NODE_KIND))?;
    format::asset_type(asked.fields.get(format::ASSET_TYPE))?;
    format::enhanced_map(asked.fields.get(format::ENHANCED))?;
    format::rewriter_choice(asked.fields.get(format::REWRITER))?;
    let validated_tool = if ["models", "lora"].iter().any(|field| asked.fields.get(*field).is_some_and(|value| !value.is_null())) {
        let written = folder.written()?;
        let held = written.get(name).ok_or_else(|| own_lines(name))?;
        let current = held.get("tool").and_then(Value::as_str).unwrap_or_default();
        let target = asked.tool.as_deref().unwrap_or(current);
        if target.is_empty() {
            None
        } else {
            let mut fields = held.map();
            for (field, value) in &asked.fields {
                if value.is_null() { fields.remove(field); }
                else { fields.insert(field.clone(), value.clone()); }
            }
            crate::toolbox::validate_models(api, target, &folder.dir, &fields).await?;
            Some(target.to_owned())
        }
    } else { None };
    let holds = match &asked.tool {
        Some(tool) => Some(pictures(folder, name, tool, false)?),
        None => None,
    };
    // A tool goes on a box of the kind it makes (owner 11-11), whether or not this project has read it yet.
    let incoming = match asked.tool.as_deref().filter(|tool| !tool.is_empty()) {
        Some(tool) => made_by(api, folder, tool).await,
        None => None,
    };
    // A tool going on a picture or a video starts from it: in its first required slot of that kind, else at the start of its first prompt.
    let start = match (&asked.tool, &holds) {
        (Some(tool), Some(Some((_, kind)))) if !tool.is_empty() => crate::toolbox::fields_of(api, tool, &folder.dir).await.and_then(|fields| start_of(&fields, kind, false)),
        _ => None,
    };
    // Where its words are now and where they go: each tool's main text (`tool::main_text`), as the page carries them.
    let words = match asked.tool.as_deref() {
        Some(tool) => {
            let held = folder.reading_boxes(|written| written.get(name).cloned())?;
            let from = match held.as_ref().and_then(|b| b.get("tool")).and_then(Value::as_str).filter(|id| !id.is_empty()) {
                Some(id) => prompt_field(crate::toolbox::fields_of(api, id, &folder.dir).await, held.as_ref()),
                None => None,
            };
            let to = if tool.is_empty() { None } else {
                prompt_field(crate::toolbox::fields_of(api, tool, &folder.dir).await, None)
            };
            Words { from, to }
        }
        None => Words::default(),
    };
    Ok(PatchReady { validated_tool, incoming, start, words })
}

/// A readable declaration is authoritative, even for a tool with no text input.
/// Only a missing declaration needs a fallback. Recover the existing positive
/// prompt by its stored field, or use the page's default for a newly assigned tool.
fn prompt_field(fields: Option<Vec<tool::ToolField>>, existing: Option<&Boxed>) -> Option<String> {
    if let Some(fields) = fields {
        return tool::main_text(&fields).map(|field| field.field.clone());
    }
    let Some(held) = existing else { return Some(format::PROMPT.to_owned()) };
    held.get(format::PROMPT)
        .and_then(Value::as_str)
        .is_some_and(|value| !value.trim().is_empty())
        .then(|| format::PROMPT.to_owned())
}

/// Where a box of a tool with `fields` starts from a box of `kind` (`tool::reads_kind`).
fn start_of(fields: &[tool::ToolField], kind: &str, able: bool) -> Option<Start> {
    let field = tool::reads_kind(fields, kind, able)?;
    Some(match field.ty {
        FieldType::Slot => Start::Slot(field.field.clone()),
        _ => Start::Prompt(field.field.clone()),
    })
}

/// A new box made from box `from` of another kind, a tool let go on it (xs-204): its mention where the tool reads that kind, as a tool
/// put on a box of its own kind starts from it (`ready_patch`), and nothing written where it can't read it at all. A box of words with a
/// tool of its own isn't words a mention reads yet.
async fn read_from(api: &Arc<Api>, folder: &folder::Folder, asked: &mut NewAsset, from: &str) -> Result<(), Error> {
    let doc = Doc::load(folder)?;
    let asset = &doc.assets[doc.find(from).ok_or_else(|| own_lines(from))?];
    let tool = crate::toolbox::tool_of(api, &asked.tool, &folder.dir).await?;
    let readable = asset.kind != format::TEXT || asset.tool.is_none();
    let start = readable.then(|| start_of(&tool.fields, &asset.kind, true)).flatten();
    let own = format!("<{}>", asset.name);
    match start {
        Some(Start::Slot(field)) => drop(asked.fields.entry(field).or_insert_with(|| json!(own))),
        Some(Start::Prompt(field)) => {
            let words = asked.fields.get(&field).and_then(Value::as_str).unwrap_or_default();
            if !super::graph::mentions(words).iter().any(|mention| name_key(super::graph::strip_role(mention).1) == name_key(&asset.name)) {
                let words = if words.is_empty() { own } else { format!("{own} {words}") };
                asked.fields.insert(field, json!(words));
            }
        }
        None => {
            let named = if tool.package_title.is_empty() { tool.label.clone() } else { tool.package_title.clone() };
            let what = match asset.kind.as_str() { "image" => "images", "video" => "videos", "audio" => "audio", _ => "this box's words" };
            let said = format!("{named} can't use {what}, so it can't make anything from {}.", asset.name);
            return Err(Error::new(Kind::Validation, "tool_cant_read", said).remedy(format!("Choose a tool that reads {what}.")));
        }
    }
    Ok(())
}

/// `asked` written to box `name` in one transaction (or the act it's in).
pub(super) fn patched(folder: &folder::Folder, name: &str, asked: &AssetPatch, ready: &PatchReady) -> Result<AssetPatched, Error> {
    let PatchReady { validated_tool, incoming, start, words } = ready;
    let name = name.to_owned();
    folder.act(|| {
        // What a window wrote in a draft that another window has left since goes there.
        let parted = match folder.reading_boxes(|written| written.get(&name).cloned())? {
            Some(held) => super::draft_takes::made_elsewhere(folder, &held, asked)?,
            None => None,
        };
        let asked = match &parted {
            Some((draft, own, rest)) => {
                super::draft_takes::write_away(folder, &name, draft, own)?;
                rest
            }
            None => asked,
        };
        let holds = match &asked.tool {
            Some(tool) => Some(pictures(folder, &name, tool, true)?.map(|(number, _)| number)),
            None => None,
        };
        let written = folder.written()?;
        if asked.tool.is_none() && validated_tool.as_ref().is_some_and(|target| written.get(&name).and_then(|held| held.get("tool")).and_then(Value::as_str) != Some(target.as_str())) {
            return Err(Error::new(Kind::Conflict, "asset_changed", format!("{name}'s tool changed while Cozy was checking its models.")).remedy("Reload the box, then choose its models again."));
        }
        let was = written.get(&name).ok_or_else(|| own_lines(&name))?.etag();
        let mut fields = asked.fields.clone();
        // A field saved whole merges with what's been written since the heads it was made on (cl-1684).
        if !asked.made_on.is_empty() && let Some(document) = folder.document()? {
            let held = written.get(&name).ok_or_else(|| own_lines(&name))?;
            let prose = folder.prose(held.get("tool"));
            let mut then: BTreeMap<&[String], Option<Value>> = BTreeMap::new();
            let done = match &asked.after {
                Some(after) if folder.keyed(&after.key)?.is_some() => Some(&after.fields),
                _ => None,
            };
            for (field, heads) in &asked.made_on {
                let Some(wanted) = fields.get(field) else { continue };
                let found = match done.and_then(|done| done.get(field)) {
                    Some(said) => said.clone(),
                    None => {
                        if !then.contains_key(heads.as_slice()) {
                            then.insert(heads, document.fields_at(&held.id, heads)?);
                        }
                        let Some(Some(Value::Object(then))) = then.get(heads.as_slice()) else { continue };
                        super::tools::on_the_wire(then, field)
                    }
                };
                let now = super::tools::on_the_wire(&held.map(), field);
                if found != now {
                    let merged = super::crdt::saved_over(&prose, field, &found, wanted, &now);
                    fields.insert(field.clone(), merged);
                }
            }
        }
        // Words typed on an older project merge with what's been written since, by character (cl-904): each in its field as it is now.
        if let Some(typed) = &asked.typed {
            let document = folder.document()?.ok_or_else(|| Error::new(Kind::Validation, "project_crdt", "This project's document is missing."))?;
            let held = written.get(&name).ok_or_else(|| own_lines(&name))?;
            for (path, splices) in &typed.fields {
                // An old plan is typed on as it's shown, and saved as that.
                if let Some(plan) = super::video_timeline::typed_on_old(held.get(format::VIDEO_TIMELINE), fields.get(format::VIDEO_TIMELINE), path, splices, typed.to.get(path).map(String::as_str)) {
                    fields.insert(format::VIDEO_TIMELINE.to_owned(), plan);
                    continue;
                }
                let Some(super::crdt::Typed { place, words, lost, .. }) = document.typed(&held.id, path, &typed.heads, splices, typed.to.get(path).map(String::as_str))? else { continue };
                lost.into_iter().try_for_each(|lost| folder.keep_beside(lost))?;
                let (field, rest) = place.split_first().expect("a field");
                let words = Value::String(words);
                if rest.is_empty() {
                    fields.insert(field.clone(), words);
                } else {
                    let mut value = fields.get(field).cloned().or_else(|| held.get(field).cloned()).unwrap_or(Value::Null);
                    let leaf = if field == format::ENHANCED
                        && rest.len() == 2
                        && matches!(rest[1].as_str(), "prompt" | "negative_prompt")
                    {
                        if value.is_null() {
                            value = Value::Object(Map::new());
                        }
                        value.as_object_mut().and_then(|root| {
                            let entry = root.entry(rest[0].to_owned()).or_insert_with(|| Value::Object(Map::new()));
                            entry.as_object_mut().map(|m| m.entry(rest[1].to_owned()).or_insert(Value::Null))
                        })
                    } else {
                        rest.iter().try_fold(&mut value, |at, step| match at {
                            Value::Array(items) => items.get_mut(step.parse::<usize>().ok()?),
                            Value::Object(map) => map.get_mut(step),
                            _ => None,
                        })
                    };
                    let Some(leaf) = leaf else {
                        return Err(Error::new(Kind::Conflict, "words_moved", format!("{name} no longer has {path}.")).remedy("Reload the box and try again."));
                    };
                    *leaf = words;
                    fields.insert(field.clone(), value);
                }
            }
        }
        if let (Some(tool), Some(holds)) = (&asked.tool, &holds) {
            let held = written.get(&name).ok_or_else(|| own_lines(&name))?;
            let intrinsic = held.get("tool").and_then(Value::as_str).is_some_and(|target| format::plain_tool(target, folder) == tool::EDIT);
            let current = if intrinsic { "video".to_owned() }
                else if let Some(kind) = format::node_kind(held.get(format::NODE_KIND)).ok().flatten() { kind.to_owned() }
                else {
                    let doc = Doc::load(folder)?;
                    let i = doc.find(&name).ok_or_else(|| own_lines(&name))?;
                    doc.assets[i].kind.clone()
                };
            // A different explicit hint is an intentional conversion. Merely assigning/removing
            // a model preserves the current container, including when its output is not cached yet.
            let next = format::node_kind(asked.fields.get(format::NODE_KIND))?.unwrap_or(&current);
            let plain = format::plain_tool(tool, folder);
            if tool::is_auto(&plain) && next == format::TEXT {
                return Err(Error::new(
                    Kind::Validation,
                    "asset_tool_kind",
                    "This text box can't use cozy/auto.",
                )
                .remedy("Use cozy/auto on an image, video, or audio box."));
            }
            if let Some(makes) = incoming.as_deref().filter(|kind| *kind != next) {
                let mut refused = Error::new(Kind::Validation, "asset_tool_kind", format!("This {next} box can't use a model that makes {makes}."))
                    .remedy(format!("Choose a model that makes {next}, or put {tool} on a new {makes} box that mentions <{name}>."));
                refused.metadata = Some(serde_json::json!({ "makes": makes, "node": next }));
                return Err(refused);
            }
            fields.insert(format::NODE_KIND.to_owned(), Value::String(next.to_owned()));
            if plain == tool::EDIT && !intrinsic && !fields.contains_key("timeline") && !fields.contains_key("tracks") {
                let clips: Vec<Value> = holds.filter(|number| *number > 0).map(|number| json!(format!("<self.{number}>"))).into_iter().collect();
                fields.insert("tracks".to_owned(), json!([{"clips": clips}]));
            }
            written.with_tool(&name, tool, *holds, start.clone(), words, &mut fields)?;
        } else if written.get(&name).and_then(|held| held.get("tool")).and_then(Value::as_str).is_some_and(|target| format::plain_tool(target, folder) == tool::EDIT) {
            fields.insert(format::NODE_KIND.to_owned(), Value::String("video".to_owned()));
        }
        let tool_now = match &asked.tool {
            Some(tool) => Some(tool.clone()),
            None => written.get(&name).and_then(|held| held.get("tool")).and_then(Value::as_str).map(str::to_owned),
        };
        let existing_kind = written
            .get(&name)
            .and_then(|held| held.get(format::NODE_KIND))
            .and_then(Value::as_str);
        let said = declared_checked(tool_now.as_deref(), existing_kind, &mut fields)?;
        let mut edited = written.clone();
        let mut warnings = edited.set(&name, &fields)?;
        if let Some(held) = edited.get(&name)
            && let Some(value) = held.get(format::VIDEO_TIMELINE)
            && (fields.contains_key(format::VIDEO_TIMELINE) || fields.contains_key(format::NODE_KIND) || asked.tool.is_some())
        {
            let view = super::nodes::view(held, &folder.lock()?, folder);
            super::video_timeline::check(folder, Some(&view.kind), value, written.get(&name).and_then(|b| b.get(format::VIDEO_TIMELINE)))?;
        }
        warnings.extend(said);
        folder.edit(|now| {
            *now = edited;
            Ok(())
        })?;
        let etag = folder.reading_boxes(|written| written.get(&name).map(Boxed::etag))?.ok_or_else(|| own_lines(&name))?;
        Ok(AssetPatched { name: name.clone(), etag, was, warnings, fields: Default::default(), heads: vec![] })
    })
}

/// Old rows are recoverable only from authored documents with the same complete
/// input key. A bound request cannot reverse text expansion or removed mentions.
fn authored_versions(project: &Project, doc: &Doc, lock: &folder::Lock, stand: &[format::Standing], i: usize) -> BTreeMap<String, Map<String, Value>> {
    let wanted: BTreeSet<&str> = lock.asset(&doc.assets[i].name).into_iter().flat_map(|held| &held.versions)
        .filter(|version| version.fields.is_none() && !version.inputs.is_empty()).map(|version| version.inputs.as_str()).collect();
    let mut found = BTreeMap::new();
    if wanted.is_empty() {
        return found;
    }
    if let Some(key) = stand[i].inputs.as_ref().filter(|key| wanted.contains(key.as_str())) {
        found.insert(key.clone(), doc.authoring_fields(i));
    }
    let mut walker = project.walker.lock().expect("walker lock");
    for reading in walker.readings.values_mut() {
        if found.len() == wanted.len() { break }
        let Some(at) = reading.doc.find(&doc.assets[i].name) else { continue };
        reading.ensure(at, lock);
        if let Some(key) = reading.done[at].inputs.as_ref().filter(|key| wanted.contains(key.as_str())) {
            found.entry(key.clone()).or_insert_with(|| {
                let mut fields = reading.doc.authoring_fields(at);
                for (from, to) in &lock.walk.renames {
                    if doc.find(from).is_none() && doc.find(to).is_some() {
                        fields.iter_mut().for_each(|(key, value)| super::written::rename_field_mentions(key, value, &|name| super::graph::mention_moved(name, from, to)));
                    }
                }
                fields
            });
        }
    }
    found
}

/// What a change of `tool` needs of the pictures asset `name` holds: `None` with none. A tool going on a picture nothing numbers makes it a version, as if that
/// tool had made it, and answers the one a new prompt starts from: what's approved, else its newest. Going off, or swapped, nothing moves, and any number will do.
/// With `write` unset, nothing is numbered, and what would be is 0. Each number comes with the asset's kind.
fn pictures(folder: &folder::Folder, name: &str, tool: &str, write: bool) -> Result<Option<(u32, String)>, Error> {
    let (doc, lock) = (Doc::load(folder)?, folder.lock()?);
    let Some(i) = doc.find(name) else { return Ok(None) };
    let asset = &doc.assets[i];
    let kinded = |number: Option<u32>| Ok(number.map(|number| (number, asset.kind.clone())));
    let newest = lock.asset(&asset.name).and_then(folder::Asset::latest_succeeded).map(|version| version.number);
    let Some(pin) = &asset.pin else { return kinded(newest) };
    let number = |lock: &folder::Lock| lock.asset(&asset.name).and_then(|held|
        asset.selected_version_id.as_deref().and_then(|id| held.versions.iter().find(|version| version.id == id && version.main() == Some(pin)))
            .or_else(|| asset.selected_version.and_then(|number| held.versions.iter().find(|version| version.number == number && version.main() == Some(pin))))
            .or_else(|| held.versions.iter().rev().find(|version| version.main() == Some(pin))))
        .map(|version| version.number);
    if let Some(number) = number(&lock) {
        return kinded(Some(number));
    }
    if tool.is_empty() || asset.tool.is_some() {
        return kinded(newest.or(Some(0)));
    }
    if !write {
        return kinded(Some(0));
    }
    kinded(Some(constant_numbered(folder, asset, pin)?))
}

/// The file asset holds with no version saying so, made its next version.
fn constant_numbered(folder: &folder::Folder, asset: &format::Asset, pin: &str) -> Result<u32, Error> {
    let number = std::cell::Cell::new((0, true));
    folder.update_lock(|lock| {
        let field = lock.files.get(pin).map_or_else(|| asset.kind.clone(), |file| file.field().to_owned());
        number.set(lock.joined(&asset.name, &asset.kind, folder::Files::from([(field, pin.to_owned())])));
    })?;
    let (number, already) = number.get();
    // Its own picture numbered for the edit: a step back sets it aside again.
    if !already {
        history::take(folder, &asset.name, number, if asset.kind == "video" { "take" } else { "version" }, Took::Absent, Took::Listed);
    }
    Ok(number)
}

/// `DELETE /v1/projects/{id}/assets/{name}`: it and its row gone, at once, and what it made stands. Its name is free, and nothing resolves it.
/// Its files wait, set aside, for Undo until the window ends, then leave the project (`purge`). A render going still makes what it was asked.
pub(super) async fn delete(State(api): State<Arc<Api>>, Path((id, name)): Path<(String, String)>) -> Result<Json<AssetDeleted>, Refusal> {
    let project = api.projects.get(&api, &id)?;
    let id = project.id.clone();
    deleted(&api, &project, &id, &name).map(Json)
}

/// Asset `name` and its row gone, as `DELETE` has it, in one transaction.
pub(super) fn deleted(api: &Arc<Api>, project: &Arc<Project>, id: &str, name: &str) -> Result<AssetDeleted, Refusal> {
    let folder = &project.folder;
    let unknown = || Error::new(Kind::NotFound, "asset_unknown", format!("There's no box called {name} in this project.")).next("cozy status");
    if let Ok(lock) = folder.lock() { stop_at_machines(api, project, &lock, &|asset, _| name_key(asset) == name_key(name)); }
    let gone = folder.act(|| {
        // Its name and what it holds approved, from its box alone: a Doc of the whole project took a delete of one of 5,000 boxes 287 ms.
        let held = folder.reading_boxes(|written| written.get(name).map(|held| (held.name.clone(), held.id.clone(), held.get("approved").cloned(), super::media_refs::of_box(held))))?;
        let (name, box_id, approved, mut media) = held.ok_or_else(unknown)?;
        // A photo taken out of it earlier goes with it too, or one that a take of it was made with.
        media.extend(super::history::past_files(folder, &box_id, &name));
        media.extend(folder.reading_lock(|lock| lock.asset(&name).into_iter().flat_map(folder::Asset::on_record).flat_map(super::media_refs::of_take).collect::<Vec<_>>())?);
        let pin = folder.reading_lock(|lock| format::approved_file(approved.as_ref(), lock))?;
        let at = canvas::row(folder, &name)?;
        folder.edit(|written| written.removed(&name).map(drop))?;
        // Gone from the project, it's made no further. What it has made by then is the deleted box's (`list_deleted`).
        cancelled(api, project, std::slice::from_ref(&name), &[], &deleted_why).map_err(|Refusal(why)| why)?;
        // What it holds, set aside for Undo: a box that never made anything holds nothing.
        if pin.is_some() || !media.is_empty() || folder.reading_lock(|lock| lock.asset(&name).is_some() || lock.deleted_box(&name, &box_id).is_some())? {
            folder.update_lock(|lock| lock.set_aside(&name, &box_id, pin, media))?;
        }
        canvas::removed(folder, id, &name)?;
        let gone = AssetDeleted { name, at };
        // Its answer is kept with it, in its transaction (cl-885): an undo that puts a box back this way says its own after.
        super::keyed::answering(StatusCode::OK, &gone);
        let cancel_id = if box_id.is_empty() {
            format!("name:{}", name_key(&gone.name))
        } else {
            box_id
        };
        Ok((gone, cancel_id))
    });
    let (gone, cancel_id) = gone.map_err(Refusal)?;
    api.enhancer.cancel_box(&project.id, &cancel_id);
    project.walker.lock().expect("walker lock").readings.values_mut().for_each(|reading| reading.moved(&gone.name));
    project.asked.notify_one();
    super::purge::deleted(&project.id, super::now_ms() + super::purge::window_ms());
    Ok(gone)
}

/// `DELETE /v1/projects/{id}/assets/{name}/versions/{number}`: that version off the asset, at once. Its number stays given and its files on record
/// until `reclaim`, and what's approved goes with it. What reads it reads what the box stands on now.
pub(super) async fn discard(State(api): State<Arc<Api>>, Path((id, name, number)): Path<(String, String, String)>) -> Result<Json<VersionMoved>, Refusal> {
    let project = api.projects.get(&api, &id)?;
    let folder = &project.folder;
    let number = number.parse().unwrap_or(0);
    let (doc, lock) = (Doc::load(folder).map_err(Refusal)?, folder.lock().map_err(Refusal)?);
    let i = find(&doc, &name).map_err(Refusal)?;
    let name = doc.assets[i].name.clone();
    let noun = noun(&doc, &lock, i);
    let Some(held) = lock.asset(&name).filter(|held| held.version(number).is_some()) else { return Err(Refusal(no_version(&lock, &name, noun, number))) };
    let main = held.version(number).and_then(folder::Version::main);
    let discarded_failed = held.version(number).is_some_and(folder::Version::is_failed);
    let discarded_run = held.version(number).and_then(|version| version.run);
    let discarded_id = held.version(number).map(|version| version.id.as_str()).filter(|id| !id.is_empty());
    let is_character = doc.assets[i].character().is_some();
    let selected_id = doc.assets[i].selected_version_id.as_deref().filter(|selected| {
        held.versions.iter().any(|version| version.id == *selected && doc.assets[i].pin.as_ref().is_none_or(|pin| version.main() == Some(pin)))
    });
    let approved = selected_id
        .zip(discarded_id)
        .map(|(selected, id)| selected == id)
        .unwrap_or_else(|| doc.assets[i].selected_version.map_or_else(
            || doc.assets[i].pin.as_ref().is_some_and(|pin| main == Some(pin) && !held.versions.iter().any(|other| other.number != number && other.main() == Some(pin))),
            |selected| selected == number,
        ));
    let read_by = doc.read_by(i, number);
    let was_approved = std::cell::Cell::new(approved);
    folder
        .act(|| {
            if is_character && let Some(take_id) = discarded_id {
                let cleared_look = folder.edit(|written| super::character::discard(written, &name, take_id))?;
                if cleared_look {
                    was_approved.set(true);
                }
            }
            if approved {
                folder.edit(|written| written.unapproved(&name))?;
            }
            folder.update_lock(|lock| {
                let held = lock.asset_mut(&name, "");
                held.discard(number);
                if discarded_failed && held.failed.as_ref().is_some_and(|failed| failed.run == discarded_run || discarded_run.is_none() || failed.run.is_none()) {
                    held.failed = None;
                }
            })?;
            history::take(folder, &name, number, noun, Took::Listed, Took::Discarded);
            // Its answer is kept with it, in its transaction (cl-885), as `moving` says it.
            super::keyed::answering(StatusCode::OK, &VersionMoved { read_by: read_by.clone(), ..moving(folder, &name, number, noun, was_approved.get())? });
            Ok(())
        })
        .map_err(Refusal)?;
    moved(&api, &project, name, number, noun, was_approved.get()).await.map(|Json(answer)| Json(VersionMoved { read_by, ..answer }))
}

/// `POST /v1/projects/{id}/assets/{name}/versions`: a picture joins it as its next version, so versions of one thing live on one box. The file it held before that
/// is a version first, and what's approved stays. The same file again is the version it is.
pub(super) async fn join(State(api): State<Arc<Api>>, Path((id, name)): Path<(String, String)>, body: Result<Bytes, BytesRejection>) -> Result<Json<VersionMoved>, Refusal> {
    Box::pin(async move {
        let asked: NewVersion = parse(&body?)?;
        let project = api.projects.get(&api, &id)?;
        let folder = &project.folder;
        let doc = Doc::load(folder).map_err(Refusal)?;
        let i = find(&doc, &name).map_err(Refusal)?;
        let asset = &doc.assets[i];
        let name = asset.name.clone();
        let kept = super::keep_for(&api, &project, &asked.source).await?;
        // Its answer is kept with it, in its transaction (cl-885), as `moving` says it.
        let (number, already) = folder.act(|| {
            let (number, already) = joined(folder, &doc, i, &kept)?;
            folder.keep_shapes([&kept])?;
            let noun = noun(&doc, &folder.lock()?, i);
            super::keyed::answering(StatusCode::OK, &VersionMoved { already, ..moving(folder, &name, number, noun, false)? });
            Ok((number, already))
        }).map_err(Refusal)?;
        measure_soon(&api, &project);
        let noun = noun(&doc, &folder.lock().map_err(Refusal)?, i);
        moved(&api, &project, name, number, noun, false).await.map(|Json(answer)| Json(VersionMoved { already, ..answer }))
    }).await
}

/// `kept` the next version of asset `i` of `doc`, in one transaction (or the act it's in): its number, and whether a version held it already.
pub(super) fn joined(folder: &folder::Folder, doc: &Doc, i: usize, kept: &folder::Kept) -> Result<(u32, bool), Error> {
    let asset = &doc.assets[i];
    let name = asset.name.clone();
    folder.act(|| {
        let initialize = format::can_initialize_approval(folder, &name)?;
        if let Some(pin) = &asset.pin {
            constant_numbered(folder, asset, pin)?;
        }
        let joined = std::cell::Cell::new((0, false));
        folder.update_lock(|lock| joined.set(lock.joined_import(&name, kept.field, folder::Files::from([(kept.field.to_owned(), kept.file.sha256.clone())]))))?;
        let (number, already) = joined.get();
        if !already {
            history::take(folder, &name, number, noun(doc, &folder.lock()?, i), Took::Absent, Took::Listed);
        }
        if initialize {
            let version_id = folder.lock()?.asset(&name).and_then(|held| held.version(number)).filter(|v| !v.id.is_empty()).map(|v| v.id.clone());
            folder.edit(|written| written.selected_version(&name, number, version_id.as_deref(), &kept.file.sha256))?;
        }
        Ok((number, already))
    })
}

/// `PATCH /v1/projects/{id}/assets/{name}/versions/{number}`: what its main file says of itself, whole, as a person sets it on its box (orbit
/// viewing on for any video). Number 0 is the file a box with no version shows (a dropped video): numbered first, as a join numbers it.
/// It's how the file shows, not what made it. Undo puts the old map back.
pub(super) async fn patch_version(State(api): State<Arc<Api>>, Path((id, name, number)): Path<(String, String, String)>, body: Result<Bytes, BytesRejection>) -> Result<Json<VersionPatched>, Refusal> {
    let asked: VersionPatch = parse(&body?)?;
    let length = serde_json::to_vec(&asked.metadata).map_or(usize::MAX, |bytes| bytes.len());
    if length > super::METADATA_MAX {
        let said = format!("The metadata is {length} bytes, more than the {} allowed.", super::METADATA_MAX);
        return Err(Refusal(Error::new(Kind::Validation, "metadata_too_large", said).remedy("Keep it to a few small keys.")));
    }
    let project = api.projects.get(&api, &id)?;
    let folder = &project.folder;
    let asked_number: u32 = number.parse().unwrap_or(0);
    let doc = Doc::load(folder).map_err(Refusal)?;
    let i = find(&doc, &name).map_err(Refusal)?;
    let asset = &doc.assets[i];
    let name = asset.name.clone();
    let after = asked.metadata;
    let number = folder
        .act(|| {
            let number = match (asked_number, &asset.pin) {
                (0, Some(pin)) => constant_numbered(folder, asset, pin)?,
                (number, _) => number,
            };
            let lock = folder.lock()?;
            let noun = noun(&doc, &lock, i);
            let version = lock.asset(&name).and_then(|held| held.version(number)).ok_or_else(|| no_version(&lock, &name, noun, number))?;
            let output = version.main_output().cloned().ok_or_else(|| Error::new(Kind::NotFound, "version_unknown", format!("{name}'s {noun} {number} has no file.")).next("cozy status --full"))?;
            let before = version.metadata.get(&output).cloned().unwrap_or_default();
            if before != after {
                folder.update_lock(|lock| set_metadata(lock, &name, number, &output, after.clone()))?;
                history::metadata(folder, &name, number, noun, &output, before, after.clone());
            }
            // Its answer is kept with it, in its transaction (cl-885).
            super::keyed::answering(StatusCode::OK, &VersionPatched { name: name.clone(), number, metadata: after.clone() });
            Ok(number)
        })
        .map_err(Refusal)?;
    Ok(Json(VersionPatched { name, number, metadata: after }))
}

/// Version `number` of `name`: its file `output` says `metadata` of itself, or nothing when it's empty.
pub(super) fn set_metadata(lock: &mut folder::Lock, name: &str, number: u32, output: &str, metadata: Map<String, Value>) {
    let Some(version) = lock.asset_mut(name, "").versions.iter_mut().find(|version| version.number == number) else { return };
    if metadata.is_empty() {
        version.metadata.remove(output);
    } else {
        version.metadata.insert(output.to_owned(), metadata);
    }
}

/// Why `name` has no version `number` to discard.
fn no_version(lock: &folder::Lock, name: &str, noun: &str, number: u32) -> Error {
    let key = name_key(name);
    if lock.pending.values().any(|pending| name_key(&pending.asset) == key && pending.version.number == number) {
        let said = format!("{name}'s {noun} {number} is still being made. Cancel it to stop it costing anything more.");
        return Error::new(Kind::Conflict, "version_running", said).next("cozy open");
    }
    let held = lock.asset(name);
    if held.is_some_and(|held| held.discarded.iter().any(|version| version.number == number)) {
        let said = format!("{name}'s {noun} {number} was already discarded.");
        return Error::new(Kind::NotFound, "version_unknown", said).next("cozy open");
    }
    let numbers: Vec<String> = held.into_iter().flat_map(|held| &held.versions).map(|version| version.number.to_string()).collect();
    let said = match numbers.as_slice() {
        [] => format!("{name} has no {noun} yet."),
        numbers => format!("{name} has no {noun} {number}. It has {}.", numbers.join(", ")),
    };
    Error::new(Kind::NotFound, "version_unknown", said).next("cozy status --full")
}

/// A version's move as its transaction knows it, for its answer kept with it: what it stands on is what's approved, else its newest.
fn moving(folder: &folder::Folder, name: &str, number: u32, noun: &str, approved: bool) -> Result<VersionMoved, Error> {
    let lock = folder.lock()?;
    let held = lock.asset(name);
    let pinned = folder.reading_boxes(|written| written.get(name).and_then(|held| held.get("approved").cloned()))?;
    let pin = format::approved_file(pinned.as_ref(), &lock);
    let on = held.and_then(|held| held.succeeded_versions().rev().find(|version| pin.is_some() && version.main() == pin.as_ref()));
    let stands = on.or_else(|| held.and_then(folder::Asset::latest_succeeded)).map(|version| version.number);
    Ok(VersionMoved { name: name.to_owned(), number, noun: noun.to_owned(), approved, stands, read_by: vec![], already: false })
}

/// What a version going or coming back left: what's reading `name` looks again, a cut's film follows, and the answer.
async fn moved(api: &Arc<Api>, project: &Arc<Project>, name: String, number: u32, noun: &str, approved: bool) -> Result<Json<VersionMoved>, Refusal> {
    project.walker.lock().expect("walker lock").readings.values_mut().for_each(|reading| reading.moved(&name));
    project.asked.notify_one();
    let (doc, lock) = (Doc::load(&project.folder).map_err(Refusal)?, project.folder.lock().map_err(Refusal)?);
    let stand = doc.stand(&lock);
    let i = find(&doc, &name).map_err(Refusal)?;
    if doc.tool(i) == Some(Tool::Cut) {
        Walk::new(api, project).film_follows(&doc, &stand, &lock, i).await;
    }
    let stands = stand[i].version().or(lock.asset(&name).and_then(folder::Asset::latest_succeeded).map(|version| version.number));
    Ok(Json(VersionMoved { name, number, noun: noun.to_owned(), approved, stands, read_by: vec![], already: false }))
}

fn taken(name: &str) -> Error {
    Error::new(Kind::Conflict, "asset_exists", format!("There's a new {name} in the project now, so this one stays deleted.")).remedy("Rename the new one, then undo again.").next("cozy open")
}

/// A box back as `removed` took it, its versions with it, and with `at` its row, in one transaction: its new ETag.
pub(super) fn put_back_box(project: &Project, id: &str, back: Boxed, at: Option<api::calcifer::project::Card>) -> Result<String, Refusal> {
    let folder = &project.folder;
    let name = back.name.clone();
    let etag = folder.act(|| {
        if folder.reading_boxes(|written| written.find(&name).is_some())? {
            return Err(taken(&name));
        }
        if let Some(card) = at {
            canvas::set(folder, id, BTreeMap::from([(name.clone(), Some(card))]))?;
        }
        folder.update_lock(|lock| {
            lock.claim(&name);
            lock.restore(&name, &back.id);
        })?;
        folder.edit(|written| written.restored(back))?;
        folder.reading_boxes(|written| written.get(&name).map(Boxed::etag))?.ok_or_else(|| own_lines(&name))
    });
    let etag = etag.map_err(Refusal)?;
    project.walker.lock().expect("walker lock").readings.values_mut().for_each(|reading| reading.moved(&name));
    Ok(etag)
}

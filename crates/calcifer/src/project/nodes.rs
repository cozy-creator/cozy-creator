//! A project's boxes as the agent API's file holds them (tracker design/agent-api.md): each box a node, its tool's fields grouped under
//! the tool's id with every default filled from its package's declarations, `approved` a take number, its takes, and the rev it was
//! read at. Calcifer stores the box as the page writes it; this only regroups it. `GET /v1/projects/{id}/nodes` reads nodes.
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    path::Path as FsPath,
    sync::Arc,
};

use api::{
    calcifer::{
        node::{self, Nodes},
        project::TakeNow,
        tool::{FieldType, Tool, ToolField},
    },
    error::{Error, Kind},
};
use axum::{
    Json,
    extract::{Path, Query, State},
};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::{
    folder::{self, Folder, Lock},
    format::{self, Doc, ASSET_TYPE, VIDEO_TIMELINE, ENHANCED, EnhancedPrompt, NODE_KIND, REWRITER, SCENE, SELECTED_VERSION, SELECTED_VERSION_ID, STARRED, TEXT},
    graph::name_key,
    written::{Boxed, Written},
};
use crate::{api::{Api, Refusal}, store::RunJournal as _};

/// What a box holds that is no field of its tool: the node's own keys say these.
const OWN: [&str; 14] = ["tool", "approved", "description", "text", NODE_KIND, ASSET_TYPE, VIDEO_TIMELINE, SCENE, SELECTED_VERSION, SELECTED_VERSION_ID, STARRED, ENHANCED, REWRITER, format::DRAFTS];

/// A box as its node says it.
#[derive(Clone, Debug)]
pub(super) struct View {
    pub name: String,
    /// The box's own id: its words are text at a path of it.
    pub id: String,
    /// The node's kind: an Edit's `edit`, else its file's.
    pub kind: String,
    /// Semantic asset category (`character`, `prop`, `environment`), when tagged.
    pub asset_type: Option<String>,
    pub video_timeline: Option<Value>,
    pub scene: Option<Value>,
    /// Its tool as its box writes it.
    pub tool: Option<String>,
    pub description: String,
    pub text: Option<String>,
    /// Per-model enhanced prompts (`enhanced[model_key] -> { prompt, negative_prompt }`).
    pub enhanced: BTreeMap<String, EnhancedPrompt>,
    /// What rewrites its prompt, when the box says: `off` for nothing.
    pub rewriter: Option<String>,
    /// Its tool's fields, `models` and `lora` as the box holds them, an Edit's `tracks` as the wire's `timeline`.
    pub fields: Map<String, Value>,
    pub approved: Option<u32>,
}

/// Box `boxed` as its node says it, of the files and versions `lock` holds.
pub(super) fn view(boxed: &Boxed, lock: &Lock, folder: &Folder) -> View {
    let held = boxed.map();
    let text = |field: &str| held.get(field).and_then(Value::as_str).map(str::to_owned);
    let tool = text("tool").map(|tool| tool.trim().to_owned()).filter(|tool| !tool.is_empty());
    let plain = tool.as_deref().map(|tool| format::plain_tool(tool, folder));
    let pin = format::approved_file(held.get("approved"), lock);
    let versions = lock.asset(&boxed.name).map(|asset| asset.versions.as_slice()).unwrap_or_default();
    let selected = format::selected_version(held.get(SELECTED_VERSION)).ok().flatten();
    let selected_id = format::selected_version_id(held.get(SELECTED_VERSION_ID)).ok().flatten();
    let approved = pin.as_ref().and_then(|pin| {
        let chosen = selected_id.as_deref()
            .and_then(|id| versions.iter().find(|version| version.id == id && version.main() == Some(pin)))
            .or_else(|| selected.and_then(|number| versions.iter().find(|version| version.number == number && version.main() == Some(pin))));
        chosen.or_else(|| versions.iter().rev().find(|version| version.main() == Some(pin))).map(|version| version.number)
    });
    // As the reader says it (`Doc::declare`): what its tool makes here, its kind, its approved file, its newest take, what its tool made.
    let newest = lock.asset(&boxed.name).and_then(folder::Asset::latest_succeeded).and_then(|version| format::KINDS.iter().copied().find(|kind| version.files.contains_key(*kind)));
    let of_file = pin.as_ref().and_then(|sha256| lock.files.get(sha256)).and_then(folder::File::media);
    let kinded = format::node_kind(held.get(NODE_KIND)).ok().flatten();
    let makes = plain.as_ref().and_then(|plain| format::tool_kind(lock, plain, kinded));
    let words = tool.is_none() && pin.is_none() && !lock.asset(&boxed.name).is_some_and(folder::Asset::has_succeeded) && kinded.is_none_or(|kind| kind == TEXT);
    let media = plain.as_deref().and_then(format::kind_made_here).or(kinded).or(of_file).or(newest).or(makes)
        .or(words.then_some(TEXT)).unwrap_or("image");
    let mut fields: Map<String, Value> = held.iter().filter(|(field, _)| !OWN.contains(&field.as_str())).map(|(field, value)| (field.clone(), value.clone())).collect();
    if fields.contains_key("tracks") {
        let timeline = super::tools::on_the_wire(&fields, "timeline");
        fields.remove("tracks");
        fields.insert("timeline".to_owned(), timeline);
    }
    View {
        name: boxed.name.clone(),
        id: boxed.id.clone(),
        kind: node::kind_of(media, plain.as_deref()).to_owned(),
        video_timeline: held.get(VIDEO_TIMELINE).cloned(),
        scene: held.get(SCENE).cloned(),
        asset_type: format::asset_type(held.get(ASSET_TYPE)).ok().flatten().map(str::to_owned),
        text: (media == TEXT && tool.is_none()).then(|| text(TEXT).unwrap_or_default()),
        tool,
        description: text("description").map(|words| words.trim().to_owned()).unwrap_or_default(),
        enhanced: format::enhanced_held(held.get(ENHANCED)).0,
        rewriter: format::rewriter_choice(held.get(REWRITER)).ok().flatten(),
        fields,
        approved,
    }
}

/// One take as a node lists it: a version that landed, or one asked and not landed.
#[derive(Clone, Debug)]
pub(super) struct Take<'a> {
    pub number: Option<u32>,
    pub state: &'static str,
    pub file: Option<String>,
    id: &'a str,
    run: Option<u64>,
    why: Option<&'a str>,
    // Borrow the record so an ordinary read of just the latest take doesn't
    // clone the entire history's prompts, cuts and measurement details.
    landed: Option<(&'a folder::Version, &'a Lock)>,
    /// Each with its size, which of that size it is, what made it, its file and whether it's picked.
    upscales: Vec<Value>,
    /// The prompt as its model read it (`prompt_read`).
    prompt_read: Option<String>,
}

/// A remote location is a record of custody, not a fresh liveness check.
fn availability(file: Option<&folder::File>) -> &'static str {
    match file {
        Some(file) if file.here => "local",
        Some(file) if file.stays() => "remote",
        Some(_) => "missing",
        None => "unknown",
    }
}

impl Take<'_> {
    fn value(&self, full: bool) -> Value {
        let mut take = Map::new();
        if let Some(number) = self.number { take.insert("number".to_owned(), json!(number)); }
        take.insert("state".to_owned(), json!(self.state));
        if let Some(why) = self.why { take.insert("why".to_owned(), json!(why)); }
        if let Some(file) = &self.file { take.insert("file".to_owned(), json!(file)); }
        if let Some(run) = self.run { take.insert("run".to_owned(), json!(run)); }
        if !self.id.is_empty() { take.insert("id".to_owned(), json!(self.id)); }
        let Some((version, lock)) = self.landed else { return Value::Object(take) };

        // Only facts retained with this version. The node's current tool,
        // defaults and selected take may differ from the ones that made it.
        let origin = if version.imported { "imported" }
            else if version.run_id.is_some() || version.run.is_some() { "generated" }
            else if !version.clips.is_empty() { "composed" }
            else { "unknown" };
        take.insert("origin".to_owned(), json!(origin));
        if let Some(id) = &version.run_id { take.insert("run_id".to_owned(), json!(id)); }
        if let Some(tool) = &version.tool { take.insert("tool".to_owned(), json!(tool)); }
        if let Some(routed) = &version.routed { take.insert("routed".to_owned(), json!(routed)); }
        if !version.inferred_params.is_empty() { take.insert("inferred_params".to_owned(), json!(version.inferred_params)); }
        if !version.selected_references.is_empty() { take.insert("selected_references".to_owned(), json!(version.selected_references)); }
        if !version.omitted_references.is_empty() { take.insert("omitted_references".to_owned(), json!(version.omitted_references)); }
        if let Some(seed) = version.seed { take.insert("seed".to_owned(), json!(seed)); }
        if let Some(seams) = version.seams.as_deref().filter(|seams| !seams.is_empty()) { take.insert("seams".to_owned(), json!(seams)); }
        if let Some(shot) = version.shot.as_ref().filter(|_| full) { take.insert("shot".to_owned(), json!(shot)); }
        if !version.warnings.is_empty() { take.insert("warnings".to_owned(), json!(version.warnings)); }

        if let Some(failure) = &version.failure {
            take.insert("error".to_owned(), json!(failure));
            if full {
                let fields = version.fields.clone().map(|mut f| {
                    super::video_timeline::upgrade_fields_map(&mut f);
                    f
                });
                take.insert("fields".to_owned(), json!(fields));
                if let Some(request) = &version.request { take.insert("request".to_owned(), json!(request)); }
                if version.execution_ms > 0 { take.insert("execution_ms".to_owned(), json!(version.execution_ms)); }
                if let Some(pickup) = &version.pickup { take.insert("pickup".to_owned(), json!(pickup)); }
            }
            return Value::Object(take);
        }

        let file = version.main().and_then(|sha| lock.files.get(sha));
        take.insert("availability".to_owned(), json!(availability(file)));
        if let Some(hash) = version.main() { take.insert("sha256".to_owned(), json!(hash)); }
        if let Some(file) = file {
            if let Some(media) = file.media() { take.insert("media".to_owned(), json!(media)); }
            for (key, value) in [("width", file.width), ("height", file.height), ("frames", file.frames), ("duration_ms", file.lasts_ms())] {
                if value > 0 { take.insert(key.to_owned(), json!(value)); }
            }
            if file.fps.is_finite() && file.fps > 0.0 { take.insert("fps".to_owned(), json!(file.fps)); }
            if let Some(hz) = file.sample_rate { take.insert("sample_rate".to_owned(), json!(hz)); }
        }
        if let Some(hash) = version.files.get("latents") {
            let location = availability(lock.files.get(hash));
            take.insert("latents".to_owned(), json!({"sha256": hash, "availability": location}));
        }
        if !self.upscales.is_empty() { take.insert("upscales".to_owned(), json!(self.upscales)); }
        if full {
            // A stored authoring snapshot is different from a resolved executor request.
            let fields = version.fields.clone().map(|mut f| {
                super::video_timeline::upgrade_fields_map(&mut f);
                f
            });
            take.insert("fields".to_owned(), json!(fields));
            if let Some(request) = &version.request { take.insert("request".to_owned(), json!(request)); }
            if let Some(read) = &self.prompt_read { take.insert("prompt_read".to_owned(), json!(read)); }
            take.insert("outputs".to_owned(), json!(version.files));
            if version.execution_ms > 0 { take.insert("execution_ms".to_owned(), json!(version.execution_ms)); }
            if let Some(pickup) = &version.pickup { take.insert("pickup".to_owned(), json!(pickup)); }
            if !version.clips.is_empty() { take.insert("clips".to_owned(), json!(version.clips)); }
        }
        Value::Object(take)
    }
}

/// The file of `version` that people mean by it, if it's on this computer.
fn file_of(version: &folder::Version, lock: &Lock, dir: &FsPath) -> Option<String> {
    let file = lock.files.get(version.main()?).filter(|file| file.here)?;
    Some(folder::safe_file_path(dir, &file.path)?.to_string_lossy().into_owned())
}

/// A shot's film as a take read in full.
pub(super) async fn film(api: &Arc<Api>, project: &Arc<super::Project>, film: &folder::Version, lock: &Lock) -> Result<Value, Error> {
    let mut take = Take {
        number: Some(folder::shown(film.number)), state: "done", file: file_of(film, lock, &project.folder.dir), id: &film.id,
        run: film.run, why: None, landed: Some((film, lock)), upscales: vec![], prompt_read: None,
    };
    take.prompt_read = prompt_read(api, project, &take).await?;
    Ok(take.value(true))
}

/// Asset `name`'s takes: each version that landed, then what runs and what waits.
pub(super) fn takes<'a>(name: &str, lock: &'a Lock, dir: &FsPath, going: &'a [TakeNow]) -> Vec<Take<'a>> {
    let held = lock.asset(name);
    let mut takes: Vec<Take<'_>> = held.into_iter().flat_map(|held| &held.versions)
        .map(|version| {
            let file = file_of(version, lock, dir);
            let picked = held.and_then(|held| held.picked(version)).map(|upscale| &upscale.id);
            let upscales = held.map(|held| held.upscales(version, &lock.files)).unwrap_or_default().into_iter().map(|(upscale, of)| json!({
                "id": upscale.id, "size": of.size, "nth": of.nth, "tool": upscale.tool, "seed": upscale.seed, "file": file_of(upscale, lock, dir), "picked": picked == Some(&upscale.id),
            })).collect();
            Take {
                number: Some(version.number), state: if version.is_failed() { "failed" } else { "done" }, file, id: &version.id,
                run: version.run, why: None, landed: Some((version, lock)), upscales, prompt_read: None,
            }
        })
        .collect();
    // A just-landed job can still be present in the live walker. State and
    // provenance come from the landed row once the project has recorded it.
    let pending = going.iter().filter(|take| take.upscale_of.is_none()).filter(|take| take.id.is_empty() || !held.is_some_and(|asset| {
        asset.versions.iter().any(|version| version.id == take.id)
    }));
    let (running, queued): (Vec<&TakeNow>, Vec<&TakeNow>) = pending.partition(|take| !take.queued);
    takes.extend(running.into_iter().chain(queued).map(|take| Take {
        number: take.number, state: if take.queued { "queued" } else { "running" }, file: None,
        id: &take.id, run: take.run, why: take.why.as_deref(), landed: None, upscales: vec![], prompt_read: None,
    }));
    takes
}

/// Which of a node's takes it shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Shown {
    /// The approved, the newest, and any queued or running.
    Some,
    All,
    One(u32),
}

/// What `takes` the file shows, and how many of the rest it counts in its comment.
fn shown<'a>(takes: &'a [Take<'a>], approved: Option<u32>, which: Shown) -> (Vec<&'a Take<'a>>, usize) {
    let landed = || takes.iter().filter(|take| take.landed.is_some());
    let newest = landed().filter_map(|take| take.number).max();
    let newest_done = landed().filter(|take| take.state == "done").filter_map(|take| take.number).max();
    let kept = |take: &&Take| match which {
        Shown::All => true,
        Shown::One(number) => take.number == Some(number),
        Shown::Some => matches!(take.state, "running" | "queued") || take.number.is_some_and(|number| Some(number) == approved || Some(number) == newest || Some(number) == newest_done),
    };
    let shown: Vec<&Take> = takes.iter().filter(kept).collect();
    let older = match which {
        Shown::Some => landed().count() - shown.iter().filter(|take| take.landed.is_some()).count(),
        _ => 0,
    };
    (shown, older)
}

/// Its node: `kind`, `description` (and a text node's `text`, `collapsed`), its tool block, `approved`, its takes, and `rev`.
fn node(view: &View, card: Option<&api::calcifer::project::Card>, tool: Option<&Tool>, takes: &[Take<'_>], which: Shown, rev: &str, full: bool) -> (Value, usize) {
    let mut node = Map::new();
    node.insert("kind".to_owned(), json!(view.kind));
    if let Some(plan) = &view.video_timeline {
        node.insert(VIDEO_TIMELINE.to_owned(), super::video_timeline::served(plan));
    }
    if let Some(scene) = &view.scene {
        node.insert(SCENE.to_owned(), scene.clone());
    }
    if let Some(asset_type) = &view.asset_type {
        node.insert(ASSET_TYPE.to_owned(), json!(asset_type));
    }
    node.insert("description".to_owned(), json!(view.description));
    if let Some(text) = &view.text {
        node.insert(TEXT.to_owned(), json!(text));
    }
    if view.kind == TEXT {
        if card.is_some_and(|card| card.collapsed) {
            node.insert("collapsed".to_owned(), json!(true));
        }
    }
    if let Some(id) = &view.tool {
        node.insert(id.clone(), Value::Object(block(&view.fields, tool)));
    } else if view.kind == "image" && let Some(value) = view.fields.get("character") {
        node.insert("character".to_owned(), value.clone());
    }
    if let Some(rewriter) = &view.rewriter {
        node.insert(REWRITER.to_owned(), json!(rewriter));
    }
    if !view.enhanced.is_empty() {
        let mut enhanced = format::enhanced_to_value(&view.enhanced);
        for (model, held) in enhanced.as_object_mut().into_iter().flatten() {
            let Some(held) = held.as_object_mut() else { continue };
            held.entry("active").or_insert(json!(false));
            held.insert(format::BY.to_owned(), json!(view.enhanced[model].by()));
        }
        node.insert(ENHANCED.to_owned(), enhanced);
    }
    let mut older = 0;
    if view.kind != TEXT {
        node.insert("approved".to_owned(), json!(view.approved));
        let (listed, counted) = shown(takes, view.approved, which);
        older = counted;
        node.insert("takes".to_owned(), Value::Array(listed.into_iter().map(|take| take.value(full)).collect()));
    }
    node.insert("rev".to_owned(), json!(rev));
    (Value::Object(node), older)
}

/// A tool block: each field of `tool` as the box holds it, else its default; each model slot; `loras`; then whatever else the box holds.
pub(super) fn block(fields: &Map<String, Value>, tool: Option<&Tool>) -> Map<String, Value> {
    let mut block = Map::new();
    let models = fields.get("models").and_then(Value::as_object);
    let declared: Vec<&ToolField> = tool.map(|tool| tool.fields.iter().collect()).unwrap_or_default();
    for field in &declared {
        block.insert(field.field.clone(), filled(field, fields.get(&field.field)));
    }
    let slot = |entry: &Value| match entry.get("lora").filter(|lora| lora.as_array().is_some_and(|lora| !lora.is_empty())) {
        Some(lora) => json!({"ref": entry.get("ref").cloned().unwrap_or(Value::Null), node::LORAS: lora}),
        None => entry.get("ref").cloned().unwrap_or(Value::Null),
    };
    // A slot by its parameter, as the box names it, else by a child call's path to it.
    let named = |key: &str| models.and_then(|models| models.get(key).or_else(|| models.iter().find(|(path, _)| path.ends_with(&format!(".models.{key}"))).map(|(_, entry)| entry)));
    let slots = tool.map(node::model_slots).unwrap_or_default();
    for (key, default) in &slots {
        let held = named(key).map(slot).filter(|held| !held.is_null());
        block.insert(key.clone(), held.unwrap_or_else(|| default.clone().map_or(Value::Null, Value::String)));
    }
    let covered = |path: &str| slots.iter().any(|(key, _)| path == key || path.ends_with(&format!(".models.{key}")));
    let undeclared: Vec<(String, Value)> = models.into_iter().flatten().filter(|(name, _)| !covered(name) && !block.contains_key(*name)).map(|(name, entry)| (name.clone(), slot(entry))).collect();
    block.extend(undeclared);
    block.insert(node::LORAS.to_owned(), fields.get("lora").filter(|lora| !lora.is_null()).cloned().unwrap_or_else(|| json!([])));
    let held: Vec<(String, Value)> = fields.iter().filter(|(field, _)| !matches!(field.as_str(), "models" | "lora") && !block.contains_key(*field)).map(|(field, value)| (field.clone(), value.clone())).collect();
    block.extend(held);
    block
}

/// `field` as a box holding `held` has it, its defaults filled in, as deep as its groups go.
pub(super) fn filled(field: &ToolField, held: Option<&Value>) -> Value {
    let held = held.filter(|held| !held.is_null());
    match (field.ty, held) {
        (FieldType::Group, held) => {
            let value = held.cloned().unwrap_or_else(|| node::unset(field));
            let row = |row: &Value| match row {
                Value::Object(members) => {
                    let mut out: Map<String, Value> = field.members.iter().map(|member| (member.field.clone(), filled(member, members.get(&member.field)))).collect();
                    let held: Vec<(String, Value)> = members.iter().filter(|(key, _)| !out.contains_key(*key)).map(|(key, value)| (key.clone(), value.clone())).collect();
                    out.extend(held);
                    Value::Object(out)
                }
                other => other.clone(),
            };
            match (field.list, &value) {
                (true, Value::Array(rows)) => Value::Array(rows.iter().map(row).collect()),
                (false, value) => row(value),
                (true, other) => other.clone(),
            }
        }
        (_, Some(held)) => held.clone(),
        (_, None) => node::unset(field),
    }
}

/// Each of `ids` read as `GET /v1/tools` reads it, statically: what can't be read is said by why.
pub(super) async fn tools(api: &Arc<Api>, ids: impl IntoIterator<Item = String>, dir: &FsPath) -> HashMap<String, Result<Tool, Error>> {
    let ids: BTreeSet<String> = ids.into_iter().collect();
    let reads = ids.into_iter().map(|id| async move {
        let read = crate::toolbox::tool_of(api, &id, dir).await;
        (id, read)
    });
    futures_util::future::join_all(reads).await.into_iter().collect()
}

/// Which nodes a read names: `shot_2`, or `shot_2.12` for one take of it.
pub(super) fn named(written: &Written, asked: &str) -> Result<(String, Option<u32>), Error> {
    let found = |name: &str| written.get(name).map(|held| held.name.clone());
    if let Some(name) = found(asked) {
        return Ok((name, None));
    }
    if let Some((name, number)) = asked.rsplit_once('.').and_then(|(name, number)| Some((found(name)?, number.parse::<u32>().ok()?))) {
        return Ok((name, Some(number)));
    }
    // `Post office`, as it's said.
    if let Some(name) = found(&asked.trim().chars().map(|c| if c.is_alphanumeric() || c == '-' { c } else { '_' }).collect::<String>()) {
        return Ok((name, None));
    }
    let base = asked.rsplit_once('.').filter(|(_, number)| number.parse::<u32>().is_ok()).map_or(asked, |(name, _)| name);
    let near = node::near(base, written.boxes.iter().map(|held| held.name.as_str()));
    let said = match near {
        Some(near) => format!("There's no box called {base} in this project. Did you mean {near}?"),
        None => format!("There's no box called {base} in this project."),
    };
    Err(Error::new(Kind::NotFound, "node_unknown", said).next("cozy get"))
}

#[derive(Deserialize)]
pub(super) struct Asked {
    /// Comma-separated: each a node, or `name.N` for one take of it. None: every node.
    #[serde(default)]
    names: Option<String>,
    /// Every take of each, not only the approved, the newest and what's going.
    #[serde(default)]
    takes: bool,
    /// Include the stored fields and output digest map for the selected takes.
    #[serde(default)]
    full: bool,
}

/// `GET /v1/projects/{id}/nodes?names=&takes=`: the nodes named, or every node, each as the file holds it with every field, defaults
/// too, and the rev it was read at. Its tools are read as a run of them here would read them, from their packages' declarations.
pub(super) async fn read(State(api): State<Arc<Api>>, Path(id): Path<String>, Query(asked): Query<Asked>) -> Result<Json<Nodes>, Refusal> {
    let project = api.projects.get(&api, &id)?;
    let names: Vec<String> = asked.names.as_deref().unwrap_or_default().split(',').map(str::trim).filter(|name| !name.is_empty()).map(str::to_owned).collect();
    let which = if asked.takes { Shown::All } else { Shown::Some };
    let answer = project_nodes(&api, &project, &names, which, asked.full).await.map_err(Refusal)?;
    project.require_view().map_err(Refusal)?;
    Ok(Json(answer))
}

/// `names` (each a node, or `name.N` for one take of it; none, every node) as the file holds them, each showing `which` takes.
pub(super) async fn nodes_of(api: &Arc<Api>, project: &Arc<super::Project>, names: &[String], which: Shown) -> Result<Nodes, Error> {
    project_nodes(api, project, names, which, false).await
}

/// The prompt as `take`'s model read it, without the frame that its text encoder puts around every prompt. Some write it into their own form first, as MiniMax H3
/// does with its sections, and each says in its run's result what it read, so there's no second copy of its rules here. None is "not known": the run isn't in this
/// copy of the project, as after a sync, it ended without a result, its model doesn't say, or the shot was made in several goes, each with its own words.
async fn prompt_read(api: &Arc<Api>, project: &Arc<super::Project>, take: &Take<'_>) -> Result<Option<String>, Error> {
    let Some(id) = take.landed.and_then(|(version, _)| version.run_id.as_ref()) else { return Ok(None) };
    let store = api.projects.store(api, &project.id).await?;
    let Some(run) = store.run(id.as_str()).map_err(|error| Refusal::from(error).0)? else { return Ok(None) };
    let result = api.calcifer.record(&run).map_err(|error| Refusal::from(error).0)?.result.filter(|result| result.get("shot").is_none());
    Ok(result.as_ref().and_then(|result| result.get("prompt")?.as_str()).filter(|read| !read.trim().is_empty()).map(str::to_owned))
}

async fn project_nodes(api: &Arc<Api>, project: &Arc<super::Project>, names: &[String], which: Shown, full: bool) -> Result<Nodes, Error> {
    let folder = &project.folder;
    let folder::NodeSnapshot { written, heads, lock, walk, canvas, .. } = {
        let _access = super::vault::admit_root(project.folder_root()).await?;
        project.require_view()?;
        folder.node_snapshot()?
    };
    let going = super::takes_now(project, &walk);
    drop(walk);
    let wanted: Vec<(String, Option<u32>)> = match names {
        [] => written.boxes.iter().map(|held| (held.name.clone(), None)).collect(),
        names => names.iter().map(|name| named(&written, name)).collect::<Result<_, _>>()?,
    };
    let mut views: Vec<(View, Option<u32>)> = wanted.iter().filter_map(|(name, one)| Some((view(written.get(name)?, &lock, folder), *one))).collect();
    // A rewrite that a render wouldn't send as things stand isn't active (`vlm_routes::sent`).
    if views.iter().any(|(view, _)| !view.enhanced.is_empty())
        && let Ok(doc) = Doc::of(folder, &written, &lock)
    {
        let stand = doc.stand(&lock);
        for (view, _) in &mut views {
            let sent = doc.find(&view.name).filter(|&i| super::vlm_routes::sent(api, &doc, i, &stand).is_some()).and_then(|i| doc.assets[i].active_model_key());
            view.enhanced.iter_mut().for_each(|(key, held)| held.active = sent.as_ref() == Some(key));
        }
    }
    let tools = tools(api, views.iter().filter_map(|(view, _)| view.tool.clone()), &folder.dir).await;
    let rev = node::rev_of(&heads);
    let mut answer = Nodes { rev: rev.clone(), ..Nodes::default() };
    for (id, read) in &tools {
        if let Err(why) = read {
            answer.warnings.push(format!("{id} can't be read, so its blocks show only what they set: {}", why.message));
        }
    }
    for (view, one) in &views {
        let auto_desc = view
            .tool
            .as_deref()
            .filter(|id| api::calcifer::tool::is_auto(id))
            .map(|_| api::calcifer::tool::auto_tool(&view.kind));
        let tool = auto_desc
            .as_ref()
            .or_else(|| view.tool.as_ref().and_then(|id| tools.get(id)).and_then(|read| read.as_ref().ok()));
        let which = one.map_or(which, Shown::One);
        let going = going.get(&name_key(&view.name)).map(Vec::as_slice).unwrap_or_default();
        let card = canvas.get(&name_key(&view.name)).map(|row| &row.card);
        let mut listed = takes(&view.name, &lock, &folder.dir, going);
        if full && let Some(take) = listed.iter_mut().find(|take| one.is_some() && take.number == *one) {
            take.prompt_read = prompt_read(api, project, take).await?;
        }
        let (value, older) = node(view, card, tool, &listed, which, &rev, full);
        if older > 0 {
            answer.older.insert(view.name.clone(), older);
        }
        answer.nodes.insert(view.name.clone(), value);
    }
    Ok(answer)
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::folder::Version;

    #[test]
    fn landed_take_keeps_its_recorded_run_across_reload() {
        let mut lock = Lock::default();
        lock.asset_mut("shot", "video").list(Version {
            number: 3, run: Some(41), run_id: Some(api::ids::RunId::mint([5; 12])),
            files: folder::Files::from([("video".into(), api::ids::Digest::of(b"clip").to_string())]),
            ..Default::default()
        });
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(super::super::db::DB);
        let mut stored = super::super::db::Stored::default();
        stored.lock = Arc::new(lock.clone());
        super::super::db::create(&path, &stored, &[], &[]).unwrap();
        let reopened = super::super::db::open(&path).unwrap();
        let loaded = super::super::db::load(&reopened, &path).unwrap();
        let going = [TakeNow { id: lock.asset("shot").unwrap().version(3).unwrap().id.clone(), number: None, created_at_ms: None, run: Some(41), queued: false, asked: None, after: None, character_look: None, with: None, draft: None, why: None, summing: None, summary: None, upscale_of: None }];
        let rows = takes("shot", &loaded.lock, dir.path(), &going);
        assert_eq!(rows.len(), 1);
        let (selected, _) = shown(&rows, None, Shown::One(3));
        let take = selected[0].value(false);
        assert_eq!(take["number"], 3);
        assert_eq!(take["run"], 41);
        assert_eq!(take["run_id"], api::ids::RunId::mint([5; 12]).as_str());
        assert_eq!(take["id"], lock.asset("shot").unwrap().version(3).unwrap().id);
        assert_eq!(take["state"], "done");
        assert_eq!(take["origin"], "generated");
        assert_eq!(take["availability"], "unknown");
        assert!(take.get("file").is_none());
        assert!(shown(&rows, None, Shown::One(1)).0.is_empty());
    }

    #[test]
    fn imported_media_and_legacy_versions_never_inherit_another_takes_run() {
        let mut lock = Lock::default();
        let hash = api::ids::Digest::of(b"file").to_string();
        let clip = folder::Files::from([("video".to_owned(), hash.clone())]);
        let asset = lock.asset_mut("shot", "video");
        asset.list(Version { number: 3, run: Some(14), files: clip.clone(), ..Default::default() });
        asset.list(Version { number: 4, files: clip.clone(), ..Default::default() });
        lock.joined_import("import", "video", clip);
        let path = format!("files/{}.mp4", folder::hex_of(&hash));
        lock.files.insert(hash.clone(), folder::File {
            here: true, path, width: 1344, height: 768, frames: 362, fps: 24.0, sample_rate: Some(32_000), ..Default::default()
        });
        let dir = FsPath::new("project");
        let take = takes("import", &lock, dir, &[])[0].value(false);
        assert_eq!(take["origin"], "imported");
        assert_eq!(take["availability"], "local");
        assert_eq!(take["sha256"], hash);
        assert_eq!(take["media"], "video");
        assert_eq!(take["frames"], 362);
        assert_eq!(take["fps"], 24.0);
        assert_eq!(take["duration_ms"], 15_083);
        assert_eq!(take["sample_rate"], 32_000);
        assert!(take["file"].as_str().unwrap().ends_with(".mp4"));
        assert!(take.get("run").is_none() && take.get("run_id").is_none());
        let rows = takes("shot", &lock, dir, &[]);
        let first = rows[0].value(false);
        let legacy = rows[1].value(true);
        assert_eq!(first["run"], 14);
        assert_eq!(legacy["origin"], "unknown");
        assert!(legacy.get("run").is_none() && legacy.get("run_id").is_none());
        assert!(legacy["fields"].is_null());
        assert_ne!(first["id"], legacy["id"]);
        assert_ne!(first["id"], take["id"]);
    }

    #[test]
    fn take_details_come_from_the_selected_version_and_avoid_unavailable_paths() {
        let mut lock = Lock::default();
        let main = api::ids::Digest::of(b"movie").to_string();
        let latents = api::ids::Digest::of(b"latents").to_string();
        lock.files.insert(main.clone(), folder::File { path: "files/movie.mp4".into(), ..Default::default() });
        lock.files.insert(latents.clone(), folder::File { machine: "rental".into(), ..Default::default() });
        lock.asset_mut("shot", "video").list(Version {
            number: 3, run: Some(41), execution_ms: 127,
            tool: Some("studio/movie@1.2.3".to_owned()), seed: Some(0),
            fields: Some(Map::from_iter([("prompt".into(), json!("original brief"))])),
            files: folder::Files::from([("video".into(), main.clone()), ("latents".into(), latents.clone())]),
            seams: Some(vec![6]), warnings: vec!["seam moved".to_owned()], ..Default::default()
        });
        let loaded: Lock = serde_json::from_slice(&serde_json::to_vec(&lock).unwrap()).unwrap();
        let pending = [TakeNow { id: "later".to_owned(), number: Some(4), created_at_ms: None, run: Some(99), queued: false, asked: None, after: None, character_look: None, with: None, draft: None, why: None, summing: None, summary: None, upscale_of: None }];
        let rows = takes("shot", &loaded, FsPath::new("project"), &pending);
        let summary = rows[0].value(false);
        assert_eq!(summary["availability"], "missing");
        assert!(summary.get("file").is_none() && summary.get("frames").is_none());
        assert!(summary.get("fields").is_none() && summary.get("outputs").is_none());
        assert_eq!(summary["latents"], json!({"availability":"remote","sha256":latents}));
        let details = rows[0].value(true);
        assert_eq!(details["fields"]["prompt"], "original brief");
        assert_eq!(details["outputs"]["video"], main);
        assert_eq!(details["seed"], 0);
        assert_eq!(details["tool"], "studio/movie@1.2.3");
        assert_eq!(details["execution_ms"], 127);
        assert_eq!(details["warnings"], json!(["seam moved"]));
        assert_eq!(details["seams"], json!([6]));
        assert_eq!(rows[1].value(true), json!({"id":"later","number":4,"run":99,"state":"running"}));

        let schema = node::schema(&[]);
        for name in details.as_object().unwrap().keys() {
            assert_eq!(schema["$defs"]["take"]["properties"][name]["readOnly"], true, "{name}");
        }
    }

    #[test]
    fn origin_distinguishes_explicit_import_from_legacy_pin_and_crop() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join(super::super::db::DB);
        super::super::db::create(&db_path, &super::super::db::Stored::default(), &[], &[]).unwrap();
        super::super::db::set_identity(&mut super::super::db::open(&db_path).unwrap(), &db_path, "test-origin", "Test Origin", None).unwrap();
        let folder = Folder::at(dir.path());

        let pin_hash = api::ids::Digest::of(b"legacy-pin").to_string();
        let import_hash = api::ids::Digest::of(b"explicit-import").to_string();
        let crop_hash = api::ids::Digest::of(b"cropped-take").to_string();
        let pin_path = format!("files/{}.png", folder::hex_of(&pin_hash));
        let import_path = format!("files/{}.png", folder::hex_of(&import_hash));
        let crop_path = format!("files/{}.webp", folder::hex_of(&crop_hash));

        folder.act(|| {
            folder.edit(|written| written.constant("hero", &pin_hash))?;
            folder.update_lock(|lock| {
                for (sha256, path) in [(&pin_hash, &pin_path), (&import_hash, &import_path), (&crop_hash, &crop_path)] {
                    lock.files.insert(sha256.clone(), folder::File {
                        sha256: sha256.clone(), path: path.clone(), here: true, ..Default::default()
                    });
                }
            })?;
            Ok(())
        }).unwrap();

        let doc = super::super::format::Doc::load(&folder).unwrap();
        let idx = doc.find("hero").unwrap();
        let kept = folder::Kept {
            file: folder::File { sha256: import_hash.clone(), path: import_path, here: true, ..Default::default() },
            field: "image",
            already: false,
        };
        // Explicit import promotes the legacy unnumbered pin as v1 (`unknown`) and records the new import as v2 (`imported`).
        let (number, already) = super::super::assets::joined(&folder, &doc, idx, &kept).unwrap();
        assert_eq!((number, already), (2, false));

        // Non-import local edits (such as lossless crops via `Lock::joined`) must not be labeled `imported`.
        folder.update_lock(|lock| {
            let (cropped_num, cropped_already) = lock.joined("hero", "image", folder::Files::from([("image".to_owned(), crop_hash.clone())]));
            assert_eq!((cropped_num, cropped_already), (3, false));
            // Empty seams stored on a version should never be emitted as `seams: []`.
            lock.asset_mut("hero", "image").versions[2].seams = Some(Vec::new());
        }).unwrap();

        let lock = folder.lock().unwrap();
        let rows = takes("hero", &lock, &folder.dir, &[]);
        assert_eq!(rows.len(), 3);
        let promoted = rows[0].value(false);
        let imported = rows[1].value(false);
        let cropped = rows[2].value(false);
        assert_eq!(promoted["number"], 1);
        assert_eq!(promoted["origin"], "unknown");
        assert_eq!(imported["number"], 2);
        assert_eq!(imported["origin"], "imported");
        assert_eq!(cropped["number"], 3);
        assert_ne!(cropped["origin"], "imported");
        assert_eq!(cropped["origin"], "unknown");
        assert!(cropped.get("seams").is_none());
    }

    #[test]
    fn node_emits_enhanced_at_top_level_when_non_empty_and_omits_when_empty() {
        let dir = tempfile::tempdir().unwrap();
        let folder = Folder::at(dir.path());
        let lock = Lock::default();

        let with_enh = Boxed {
            id: "s1".into(),
            name: "shot".into(),
            fields: vec![
                ("node_kind".into(), json!("image")),
                ("tool".into(), json!("sdxl/image")),
                ("prompt".into(), json!("a fox in snow")),
                (
                    "enhanced".into(),
                    json!({
                        "sdxl/image@purplesmartai/pony-diffusion-v6-xl": {
                            "prompt": "score_9, fox, winter forest",
                            "negative_prompt": "score_4, blurry"
                        }
                    }),
                ),
            ],
            at: None,
        };
        let v_enh = view(&with_enh, &lock, &folder);
        assert!(!v_enh.fields.contains_key(ENHANCED));
        let (rendered, _) = node(&v_enh, None, None, &[], Shown::Some, "deadbeef", false);
        assert_eq!(
            rendered["enhanced"]["sdxl/image@purplesmartai/pony-diffusion-v6-xl"]["prompt"],
            json!("score_9, fox, winter forest")
        );
        assert_eq!(
            rendered["enhanced"]["sdxl/image@purplesmartai/pony-diffusion-v6-xl"]["negative_prompt"],
            json!("score_4, blurry")
        );
        assert!(rendered["sdxl/image"].get("enhanced").is_none());

        let without_enh = Boxed {
            id: "s2".into(),
            name: "plain".into(),
            fields: vec![
                ("node_kind".into(), json!("image")),
                ("tool".into(), json!("sdxl/image")),
                ("prompt".into(), json!("a fox in snow")),
                ("enhanced".into(), json!({ "sdxl/image": { "prompt": "   " } })),
            ],
            at: None,
        };
        let v_plain = view(&without_enh, &lock, &folder);
        let (rendered_plain, _) = node(&v_plain, None, None, &[], Shown::Some, "deadbeef", false);
        assert!(rendered_plain.get("enhanced").is_none());
    }

    #[test]
    fn take_emits_routed_provenance_when_present_and_omits_when_none() {
        let mut lock = Lock::default();
        let hash = api::ids::Digest::of(b"auto-img").to_string();
        let files = folder::Files::from([("image".to_owned(), hash)]);
        let routed = api::calcifer::project::AutoRouteProvenance {
            router_model: Some("openuncensored/qwen4-35b-a3b-uncensored@0.4.0-rc.1".into()),
            tool: "sdxl/image".into(),
            checkpoint: Some("crody/nova-anime-xl".into()),
            loras: vec![api::calcifer::project::AutoRouteLora {
                model: "studio/ink-lora".into(),
                strength: Some(0.85),
            }],
            params: BTreeMap::from([("aspect_ratio".into(), json!("3:4"))]),
            prompt: "masterpiece, best quality, hero portrait".into(),
            negative_prompt: Some("worst quality, blurry".into()),
            rationale: Some("Anime checkpoint matches stylized illustration request.".into()),
            better: None,
            warnings: vec![],
        };
        let asset = lock.asset_mut("hero", "image");
        asset.list(Version {
            number: 1,
            run: Some(10),
            tool: Some("flux-2/image@0.1.0".into()),
            files: files.clone(),
            ..Default::default()
        });
        asset.list(Version {
            number: 2,
            run: Some(11),
            tool: Some("_/sdxl/image@0.5.0".into()),
            files,
            routed: Some(routed),
            ..Default::default()
        });

        let rows = takes("hero", &lock, FsPath::new("project"), &[]);
        assert_eq!(rows.len(), 2);

        let plain = rows[0].value(false);
        assert!(plain.get("routed").is_none());

        let auto_take = rows[1].value(false);
        assert_eq!(auto_take["tool"], "_/sdxl/image@0.5.0");
        assert_eq!(auto_take["routed"]["tool"], "sdxl/image");
        assert_eq!(auto_take["routed"]["checkpoint"], "crody/nova-anime-xl");
        assert_eq!(auto_take["routed"]["loras"][0]["model"], "studio/ink-lora");
        assert_eq!(auto_take["routed"]["loras"][0]["strength"], 0.85);
        assert_eq!(auto_take["routed"]["prompt"], "masterpiece, best quality, hero portrait");
        assert_eq!(auto_take["routed"]["negative_prompt"], "worst quality, blurry");

        let schema = node::schema(&[]);
        assert_eq!(schema["$defs"]["take"]["properties"]["routed"]["readOnly"], true);
    }
}

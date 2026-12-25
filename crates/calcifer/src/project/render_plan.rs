//! A preview reads one committed document without opening a walk, warming
//! drafts, keeping package wheels, or probing a machine. A report that lacks
//! evidence must stay unknown even when a newer binary is available here.
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path as FsPath,
    sync::Arc,
};

use api::{
    calcifer::{
        On, node,
        render_plan::{self as wire, Input, RenderPlan, Target},
    },
    choices::{self, Choices},
    error::{Error, Kind},
    hub::cards::{self, Card},
    machine::StatusFrame,
    target::Published,
};
use axum::{
    Json,
    extract::{Path, Query, State},
};
use serde::Deserialize;
use serde_json::{Map, Value};

use super::{
    Asking, Doc, Folder, Package, Renderer, Tool, binder, folder::NodeSnapshot, format, graph,
    vault,
};
use crate::api::{Api, Refusal};

#[derive(Deserialize)]
pub(super) struct QueryPlan {
    names: String,
    #[serde(default)]
    on: String,
    #[serde(default)]
    full: bool,
    #[serde(default)]
    offline: bool,
}

pub(super) async fn read(
    State(api): State<Arc<Api>>,
    Path(id): Path<String>,
    Query(query): Query<QueryPlan>,
) -> Result<Json<RenderPlan>, Refusal> {
    let plan = observe(&api, &id, |folder, stored| {
        inspect(&api, folder, stored, query)
    })
    .await?;
    Ok(Json(plan))
}

/// A project read that cannot attach a walk, start work, migrate storage, or
/// register a copied folder. Keep vault::privacy around the whole response.
pub(super) async fn observe<T>(
    api: &Arc<Api>,
    named: &str,
    read: impl FnOnce(&Folder, NodeSnapshot) -> Result<T, Error>,
) -> Result<T, Refusal> {
    let (root, _access) = vault::admit_project_root(api, named)
        .await
        .map_err(Refusal)?;
    let _activity = api.projects.track_request(api, &root);
    super::refuse_own_folder(&root).map_err(Refusal)?;
    let view = super::current_view(&root).map_err(Refusal)?;
    let file = super::db_file(&view);
    let mount = vault::mount_identity(&root);
    let answer = tokio::task::block_in_place(|| {
        if let Some(open) = api.projects.now_open().into_iter().find(|p| p.root == root) {
            open.require_view()?;
            let answer = read(&open.folder, open.folder.node_snapshot()?)?;
            open.require_view()?;
            return Ok(answer);
        }
        let folder = Folder::at(&view);
        let (id, snapshot) = folder.inspect_snapshot()?;
        let owner = api
            .calcifer
            .maintenance_store()
            .known_project(&id)
            .map_err(|e| Error::internal("calcifer_store", e.to_string()))?;
        if owner.is_none_or(|owner| owner.path != root)
            || (vault::encrypted(&root) && vault::project_id(&root).as_ref() != Some(&id))
        {
            return Err(Error::new(
                Kind::Conflict,
                "project_identity",
                "Open this project once to establish its identity before previewing it.",
            )
            .next("cozy open"));
        }
        read(&folder, snapshot)
    })
    .map_err(Refusal)?;
    if super::current_view(&root).map_err(Refusal)? != view
        || super::db_file(&view) != file
        || vault::mount_identity(&root) != mount
    {
        return Err(Refusal(Error::new(
            Kind::Conflict,
            "project_view_changed",
            "The project changed while reading. Retry the preview.",
        )));
    }
    Ok(answer)
}

fn inspect(
    api: &Api,
    folder: &Folder,
    stored: NodeSnapshot,
    query: QueryPlan,
) -> Result<RenderPlan, Error> {
    let machine = if query.on.is_empty() {
        None
    } else {
        let on = api::calcifer::on_set(&query.on)?;
        let [On::Machine(name)] = on.as_slice() else {
            return Err(Error::new(
                Kind::Usage,
                "plan_machine",
                "Name one existing machine.",
            ));
        };
        Some(api.calcifer.machine_name_now(name))
    };
    let lock = Arc::unwrap_or_clone(stored.lock);
    let doc = Doc::of(folder, &stored.written, &lock)?;
    let stand = doc.stand(&lock);
    let asking = Asking { doc, lock, stand };
    let names: Vec<usize> = query
        .names
        .split(',')
        .map(|name| super::find(&asking.doc, name))
        .collect::<Result<_, _>>()?;
    let selected: BTreeSet<_> = names.iter().copied().collect();
    if selected.len() != names.len() {
        return Err(Error::new(
            Kind::Usage,
            "plan_duplicate",
            "Name each target once.",
        ));
    }
    let frame = machine
        .as_ref()
        .and_then(|name| api.machines.frame(name))
        .filter(|frame| frame.booting.is_none() && frame.node.phase.is_known());
    let mut warnings: Vec<_> = asking
        .doc
        .warnings
        .iter()
        .filter(|w| w.name.is_none())
        .map(|w| w.message.clone())
        .collect();
    if machine.is_some() && frame.is_none() {
        warnings
            .push("No machine report is available. Check the name with cozy machine ls.".into());
    }
    let catalog = Catalog {
        home: api.machines.hubs.home().root(),
        hub: api.machines.hubs.default_origin(),
        offline: query.offline,
    };
    let mut targets = vec![];
    for i in names {
        let mut target = plan_target(
            &asking,
            folder,
            &catalog,
            i,
            &selected,
            frame.as_ref(),
            query.full,
        );
        if stored
            .walk
            .walk
            .asks
            .iter()
            .flat_map(|ask| &ask.takes)
            .any(|take| graph::name_key(&take.asset) == graph::name_key(&target.name))
        {
            target
                .warnings
                .push("A render already names this target. Submitting may join that work.".into());
        }
        targets.push(target);
    }
    let downloads = downloads(&targets, frame.as_ref());
    let locally_made = selected.iter().all(|&i| asking.doc.tool(i).is_some());
    if !locally_made {
        warnings.push("This prediction uses local metadata. Releases, precision, executor support and actual downloads may differ at submission.".into());
    }
    Ok(RenderPlan {
        kind: "render_plan".into(),
        rev: node::rev_of(&stored.heads),
        snapshot: stored.written.snapshot().0,
        machine,
        reported: frame.as_ref().map(report),
        targets,
        downloads,
        unique_missing_bytes: locally_made.then_some(0),
        warnings,
    })
}

fn nonempty(value: &str) -> Option<String> {
    (!value.is_empty()).then(|| value.to_owned())
}

fn report(frame: &StatusFrame) -> wire::MachineReport {
    let memory = api::estimate::card_memory(frame);
    wire::MachineReport {
        engine: frame.node.version.clone(),
        backend: nonempty(&frame.node.executor_backend),
        runtime: None,
        strassen_sha256: nonempty(&frame.node.executor_sha256),
        gpu: frame.gpus.first().map(|gpu| gpu.name.clone()),
        vram_bytes: (memory > 0).then_some(memory),
        ram_bytes: (frame.node.memory_bytes > 0).then_some(frame.node.memory_bytes),
        disk_free_bytes: frame.disk.as_ref().map(|disk| disk.free_bytes),
    }
}

/// The resolver for a live run can install an update or asynchronously cache
/// wheels. Look only at local release declarations and label their origin.
struct Catalog<'a> {
    home: &'a FsPath,
    hub: String,
    offline: bool,
}

impl Catalog<'_> {
    fn package(&self, tool: &str) -> Option<(Package, Card)> {
        let Published {
            package,
            function,
            release,
            owned,
        } = Published::parse(tool).ok()?;
        if release.is_none()
            && let Some(builtin) = api::builtins::find(&package)
        {
            let cached = (!self.offline)
                .then(|| cards::newest_kept_card(self.home, &self.hub, builtin.package))
                .flatten();
            let (card, source) =
                cards::pick_newest_builtin_card(Card::from_builtin(builtin), cached);
            if owned.is_none()
                || function
                    .as_deref()
                    .is_none_or(|f| card.interface.callables.iter().any(|c| c.name == f))
            {
                let builtin_card = match source {
                    cards::BuiltinCardSource::Embedded => Some(builtin),
                    cards::BuiltinCardSource::CachedHub => None,
                };
                return Some((
                    Package::of_card(
                        builtin.package.into(),
                        function,
                        &card,
                        None,
                        false,
                        builtin_card,
                    ),
                    card,
                ));
            }
        }
        if !self.offline {
            let kept = cards::kept_releases(self.home, &self.hub, &package);
            let version = release
                .as_deref()
                .or_else(|| api::release::newest(kept.iter().map(String::as_str)));
            if let Some(card) =
                version.and_then(|version| cards::kept(self.home, &self.hub, &package, version))
            {
                return Some((
                    Package::of_card(package, function, &card, release.as_deref(), false, None),
                    card,
                ));
            }
        }
        let builtin = api::builtins::find(&package)?;
        if release
            .as_deref()
            .is_some_and(|r| r.trim_start_matches('v') != builtin.release.trim_start_matches('v'))
        {
            return None;
        }
        let card = Card::from_builtin(builtin);
        Some((
            Package::of_card(
                builtin.package.into(),
                function,
                &card,
                release.as_deref(),
                false,
                Some(builtin),
            ),
            card,
        ))
    }
}

fn plan_target(
    asking: &Asking,
    folder: &Folder,
    catalog: &Catalog<'_>,
    i: usize,
    selected: &BTreeSet<usize>,
    frame: Option<&StatusFrame>,
    full: bool,
) -> Target {
    let mut target = describe(asking, folder, i, selected);
    if asking.doc.tool(i).is_some() {
        local(asking, folder, i, &mut target, full);
    } else if api::calcifer::tool::is_auto(&target.tool) {
        auto_target(asking, i, frame, full, &mut target);
    } else if let Some(refused) = crate::runs::removed_model(&target.tool) {
        target.blockers.push(refused.into_message());
    } else if !asking.doc.assets[i].hollow {
        match catalog.package(&target.tool) {
            Some((package, card)) => {
                if let Err(error) = preview(asking, i, &package, &card, frame, full, &mut target) {
                    target.blockers.push(error.into_message());
                }
            }
            None => target.warnings.push(
                "No matching local package interface. The executor request and dependencies are unknown.".into(),
            ),
        }
    }
    target
}

fn auto_target(
    asking: &Asking,
    i: usize,
    frame: Option<&StatusFrame>,
    full: bool,
    out: &mut Target,
) {
    let asset = &asking.doc.assets[i];
    out.tool = api::calcifer::tool::AUTO.to_owned();
    if asset.kind == "text" {
        out.blockers.push(
            "This text box can't use cozy/auto. Use cozy/auto on an image, video, or audio box."
                .into(),
        );
    }
    if let Some(why) = asking.doc.bare_self_error(i, &[]) {
        out.blockers.push(why);
    } else if let Some(why) = asking.doc.missing_inputs(i, &[], &asking.lock) {
        out.warnings.push(why);
    }
    let fields = asking.doc.inputs_of(i);
    if super::vlm_routes::original_prompt_of(&fields).is_none() {
        out.blockers.push(format!(
            "{}: write a prompt before rendering with cozy/auto.",
            asset.name
        ));
    }
    out.settings = compact(&fields);
    out.seed_policy = Some(
        if fields.contains_key("seed") {
            "fixed"
        } else {
            "automatic"
        }
        .into(),
    );
    if let Some(frame) = frame
        && let Some(broken) = &frame.broken
    {
        out.blockers.push(broken.message.clone());
    }
    out.warnings.push(
        "cozy/auto selects its concrete tool, checkpoint, LoRAs, and prompt at render time. Concrete package, models, and estimates are unknown during plan."
            .into(),
    );
    out.request = full.then_some(Value::Object(fields));
}

fn describe(asking: &Asking, folder: &Folder, i: usize, selected: &BTreeSet<usize>) -> Target {
    let Asking { doc, lock, stand } = asking;
    let asset = &doc.assets[i];
    let mut out = Target {
        name: asset.name.clone(),
        tool: doc.target(i),
        warnings: doc
            .warnings
            .iter()
            .filter(|w| w.name.as_ref() == Some(&asset.name))
            .map(|w| w.message.clone())
            .collect(),
        ..Default::default()
    };
    if asset.hollow {
        out.blockers.push(doc.nothing_to_make(i));
    }
    let mentions = doc.effective_mentions_of(i);
    let gone = doc.versions_missing(i, lock);
    for read in &asset.reads {
        let j = read.asset;
        let name = &doc.assets[j].name;
        let roles: BTreeSet<_> = mentions
            .iter()
            .filter_map(|text| graph::mention(text))
            .filter(|m| {
                m.version == read.number
                    && (doc.find(m.name) == Some(j) || (j == i && m.name == graph::SELF))
            })
            .map(|m| match m.role {
                graph::MentionRole::Reference => "reference".to_owned(),
                graph::MentionRole::Edit => "edit".to_owned(),
                graph::MentionRole::Slot(slot) => graph::slot_field_key(slot),
            })
            .collect();
        let (selection, take, files) = match read.number {
            _ if doc.assets[j].character().is_some() => {
                // A named Look can use completely different sheets from the
                // Character's default. Show the exact pair bound to this shot.
                let files = stand[i].reads.iter()
                    .find(|r| r.asset == j && r.name == read.said && r.number == read.number)
                    .filter(|r| !r.files.is_empty() && read.number.is_none())
                    .map(|r| r.files.clone());
                ("approved", None, files)
            }
            Some(take) if gone.contains(&read.said) => ("fixed", Some(take), None),
            Some(take) => ("fixed", Some(take), doc.version_files(j, take, lock)),
            None if selected.contains(&j) => ("pending_target", None, None),
            None => (
                match stand[j].state {
                    format::State::Pinned { .. } => "approved",
                    format::State::Words => "words",
                    _ => "latest",
                },
                stand[j].version(),
                stand[j].files.clone(),
            ),
        };
        if selection == "pending_target" {
            out.warnings.push(format!(
                "{name} is also named. Its new take and digest are unknown until it finishes."
            ));
        } else if files.is_none() && doc.assets[j].character().is_some() {
            let reason = doc.assets[j].select_look(graph::mention(&read.said).and_then(|m| m.part))
                .err().unwrap_or("select an approved Look by name");
            out.blockers.push(format!("<{}>: {reason}.", read.said));
        } else if read.number.is_some() && gone.contains(&read.said) {
            out.warnings.push(format!(
                "No available take for <{}>, so Cozy will continue without it. Review cozy get {name} --takes.",
                read.said
            ));
        } else if files.is_none() {
            out.blockers.push(format!(
                "No available take for <{}>. Review cozy get {name} --takes.",
                read.said
            ));
        } else if let Some(files) = &files {
            for (role, hash) in files {
                if role != format::CLEANED
                    && lock.files.get(hash).is_none_or(|file| folder.missing(file))
                {
                    out.blockers.push(format!(
                        "{name} is missing {hash}. Restore its file before rendering."
                    ));
                }
            }
        }
        out.inputs.push(Input {
            name: name.clone(),
            selection: selection.into(),
            take,
            files,
            roles: roles.into_iter().collect(),
        });
    }
    for &j in &asset.inlined {
        out.inputs.push(Input {
            name: doc.assets[j].name.clone(),
            selection: "inline".into(),
            take: None,
            files: None,
            roles: vec!["text".into()],
        });
    }
    out
}

fn local(asking: &Asking, folder: &Folder, i: usize, out: &mut Target, full: bool) {
    let Asking { doc, lock, stand } = asking;
    if let Some(why) = doc.bare_self_error(i, &[]) {
        out.blockers.push(why);
    } else if let Some(why) = doc.missing_inputs(i, &[], lock) {
        out.warnings.push(why);
    }
    let fields = doc.inputs_of(i);
    out.settings = compact(&fields);
    if doc.tool(i) == Some(Tool::Cut) {
        let canvas = super::Canvas::of(&fields, &mut out.warnings);
        out.settings.insert("fps".into(), Value::from(canvas.fps));
        if out
            .inputs
            .iter()
            .all(|input| input.selection != "pending_target")
            && out.blockers.is_empty()
        {
            let current = &stand[i];
            out.reuse_take = current
                .inputs
                .as_deref()
                .and_then(|inputs| super::shown_cut(folder, lock, &doc.assets[i], current, inputs))
                .map(|v| v.number);
            let (mut pieces, skipped) = super::tools::pieces(&fields, &current.reads, folder, lock);
            out.warnings
                .extend(super::tools::past_end(&mut pieces, canvas.fps));
            if pieces.is_empty() {
                out.blockers.push(
                    "The timeline has no usable clips. Add a clip with a take before rendering."
                        .into(),
                );
            } else if skipped.is_empty() {
                if let Some(cut) = super::tools::measure(&pieces, canvas.fps) {
                    out.settings
                        .insert("frames".into(), Value::from(cut.frames));
                }
                if let Some(file) = lock
                    .files
                    .get(&pieces[0].digest)
                    .filter(|file| file.width > 0 && file.height > 0)
                {
                    let (width, height) = canvas.edit_size((file.width, file.height));
                    out.settings.insert("width".into(), Value::from(width));
                    out.settings.insert("height".into(), Value::from(height));
                }
            }
        }
    }
    out.request = full.then_some(Value::Object(fields));
    out.estimate.cost_usd_micros = Some(0);
    out.estimate.cost_basis = Some("local_composition".into());
}

// Prompt text, file payloads and arbitrary nested settings are opt-in.
fn compact(fields: &Map<String, Value>) -> Map<String, Value> {
    [
        "seed",
        "steps",
        "turbo",
        "quality",
        "width",
        "height",
        "resolution",
        "aspect_ratio",
        "megapixels",
        "frames",
        "num_frames",
        "fps",
        "duration",
        "audio",
        "generate_audio",
        "precision",
        "guidance",
        "cfg",
    ]
    .into_iter()
    .filter_map(|key| {
        let value = fields.get(key)?;
        (value.is_number() || value.is_boolean() || value.as_str().is_some_and(|s| s.len() <= 64))
            .then(|| (key.to_owned(), value.clone()))
    })
    .collect()
}

fn preview(
    asking: &Asking,
    i: usize,
    package: &Package,
    card: &Card,
    frame: Option<&StatusFrame>,
    full: bool,
    out: &mut Target,
) -> Result<(), Error> {
    let asset = &asking.doc.assets[i];
    let missing = || {
        Error::new(
            Kind::Validation,
            "plan_function",
            super::no_function(&asset.name, &package.name),
        )
    };
    let renderer = package.maker()?.ok_or_else(missing)?;
    let executor = api::builtins::find(&package.name).map(|b| b.runtime.as_str().to_owned());
    out.package = Some(wire::Package {
        name: package.name.clone(),
        release: package.release.clone(),
        source: if package.builtin_card.is_some() {
            "bundled"
        } else {
            "cached"
        }
        .into(),
        executor,
        executor_compatible: None,
    });
    if let Some(why) = asking.doc.bare_self_error(i, &package.reserved()) {
        out.blockers.push(why);
    }
    if asking.doc.enhanced_stale(i, &asking.stand) {
        out.warnings.push(
            "Its rewritten prompt is out of date: something it was written from has changed. A render asks for a new one, or sends the prompt as written if rewriting is off."
                .into(),
        );
    }
    // A named upstream target may replace today's reference. Don't bind a
    // stale file, claim reuse, or cost the wrong conditional model branch.
    if out
        .inputs
        .iter()
        .any(|input| input.selection == "pending_target")
        || !out.blockers.is_empty()
    {
        if out.blockers.is_empty()
            && let Some(why) = asking
                .doc
                .missing_inputs(i, &package.reserved(), &asking.lock)
        {
            out.warnings.push(why);
        }
        return Ok(());
    }
    let bound = asking
        .with_call(&asset.name, package, &renderer.function, |call| {
            let bound = binder::bind(&call)?;
            out.enhanced_fields = call
                .callable
                .request
                .fields
                .iter()
                .filter(|field| {
                    call.enhanced_value(field).is_some() && bound.payload.contains_key(&field.name)
                })
                .map(|field| field.name.clone())
                .collect();
            Ok::<_, Error>(bound)
        })
        .ok_or_else(missing)??;
    out.warnings.extend(bound.warnings);
    out.warnings
        .extend(bound.unused.iter().map(|unused| unused.line(&asset.name)));
    if !bound.cuts.is_empty() {
        out.warnings
            .push("Clip digests are unknown until local cuts are made. The request uses cut placeholders.".into());
    }
    let callable = package.callable(&renderer.function).ok_or_else(missing)?;
    let mut effective = bound.payload.clone();
    for field in &callable.request.fields {
        if let Some(default) = &field.default {
            effective
                .entry(field.name.clone())
                .or_insert_with(|| default.clone());
        }
    }
    out.settings = compact(&effective);
    for (key, value) in compact(&asset.inputs) {
        if out.settings.get(&key) != Some(&value) {
            let changed = if bound.payload.contains_key(&key) {
                "adjusted"
            } else {
                "ignored"
            };
            out.changes.push(wire::Change {
                effective: out.settings.get(&key).cloned().unwrap_or(Value::Null),
                requested: value,
                field: key,
                reason: changed.into(),
            });
        }
    }
    let held = asking.lock.asset(&asset.name);
    let key = asking.stand[i].inputs.as_ref();
    let retry = held
        .and_then(|held| held.tried.as_ref())
        .filter(|tried| Some(&tried.inputs) == key);
    let draw = !bound.payload.contains_key("seed") && renderer.accepts.contains("seed");
    out.seed_policy = Some(
        if !draw {
            let own = bound.payload.get("seed").and_then(Value::as_u64);
            out.reuse_take = held
                .and_then(|held| held.made_of(key?, own, own))
                .map(|v| v.number);
            if bound.payload.contains_key("seed") {
                "fixed"
            } else {
                "none"
            }
        } else if let Some(tried) = retry {
            out.settings.insert("seed".into(), Value::from(tried.seed));
            "retry"
        } else {
            "automatic"
        }
        .into(),
    );
    let payload = Value::Object(bound.payload);
    let plan = package.admitted().plan(package.document(), &[], &renderer.function, Some(&payload));
    for (field, why) in &plan.answers.unanswered {
        out.warnings.push(format!(
            "The rule for {field} could not be evaluated. {why}"
        ));
    }
    if plan.cost.sized() {
        out.estimate.size = Some(plan.cost.size.values.clone());
    }
    for (field, why) in &plan.cost.size_unanswered {
        out.warnings
            .push(format!("The package could not estimate {field}. {why}"));
    }
    let picked = models(&renderer, &asset.made, &plan.wants, out)?;
    if let Some(frame) = frame {
        if let Some(broken) = &frame.broken {
            out.blockers.push(broken.message.clone());
        }
        if out.reuse_take.is_none() && !picked {
            estimate(out, &renderer, card, frame, &plan.cost);
        }
    }
    out.request = full.then_some(payload);
    Ok(())
}

fn models(
    renderer: &Renderer,
    made: &Map<String, Value>,
    wants: &needs::Wants,
    out: &mut Target,
) -> Result<bool, Error> {
    let target = renderer.target();
    let mut choices = Choices::new(
        &target,
        &renderer.function,
        &renderer.slots,
        renderer.call_slots(),
    );
    choices.take(&mut made.clone())?;
    out.warnings.extend(
        choices
            .dropped
            .iter()
            .map(|key| format!("Ignored model setting {key}.")),
    );
    out.warnings.extend(choices.replaced.iter().cloned());
    let mut chosen = choices.into_choices();
    if let Some(builtin) = renderer.builtin_override {
        crate::runs::apply_builtin_default_overrides(
            builtin,
            &renderer.function,
            &renderer.slots,
            &mut chosen,
        );
    }
    choices::wire(&chosen)?;
    let mut seen = BTreeSet::new();
    for slot in renderer.slots.iter().chain(renderer.call_slots()) {
        if !seen.insert(&slot.path) {
            continue;
        }
        let choice = chosen
            .iter()
            .find(|c| c.slot == slot.path || c.slot == slot.param);
        let need = if wants.needed.contains(&slot.path) {
            "required"
        } else if wants.either.iter().any(|paths| paths.contains(&slot.path)) {
            "conditional"
        } else if wants
            .extras
            .iter()
            .any(|(_, paths)| paths.contains(&slot.path))
        {
            "speculative"
        } else if choice.is_some() {
            out.warnings.push(format!(
                "{} is inactive for this request. Its selection and adapters may be ignored.",
                slot.path
            ));
            "inactive"
        } else {
            continue;
        };
        let reference = choice
            .and_then(|c| c.reference.clone())
            .or_else(|| slot.default.clone());
        let adapters = choice
            .into_iter()
            .flat_map(|c| &c.adapters)
            .map(|a| wire::Adapter {
                reference: a.reference.clone(),
                strength: nonempty(&a.strength),
            })
            .collect();
        out.models.push(wire::Model {
            slot: slot.path.clone(),
            need: need.into(),
            reference,
            lane: slot.lane.clone(),
            components: slot.fetched_components(),
            adapters,
        });
    }
    for path in &wants.needed {
        if !seen.contains(path) {
            out.warnings
                .push(format!("No local declaration for required slot {path}."));
        }
    }
    Ok(!chosen.is_empty())
}

/// Same package expressions and rows as placement. No invented time, price,
/// precision or charge when this machine has no applicable benchmark.
fn estimate(
    out: &mut Target,
    renderer: &Renderer,
    card: &Card,
    frame: &StatusFrame,
    cost: &needs::Cost,
) {
    let mut references = api::estimate::References::default();
    references.add(&renderer.package, &card.benchmarks());
    let gpu = frame
        .gpus
        .first()
        .map(|gpu| gpu.name.clone())
        .unwrap_or_default();
    let memory = if gpu.is_empty() {
        frame.node.memory_bytes
    } else {
        api::estimate::card_memory(frame)
    };
    let machine = needs::Card {
        gpu,
        gpus: frame.serving_gpus,
        memory_bytes: memory,
        ..Default::default()
    };
    let prediction = cost.on(&renderer.target(), &machine, &references);
    let result = &mut out.estimate;
    result.peak_ram_bytes = prediction.peak_host_bytes.map(|bytes| bytes.ceil() as u64);
    if prediction.basis != api::machine::Basis::None {
        result.run_ms = prediction.ms.map(|ms| ms.round() as u64);
        result.basis = prediction.basis;
    }
    if !machine.gpu.is_empty()
        && let Some(bytes) = prediction.peak_device_bytes
    {
        result.peak_vram_bytes = Some(bytes.ceil() as u64);
        result.peak_basis = Some("package_estimate_or_benchmark".into());
        if memory > 0 && bytes > memory as f64 {
            out.warnings
                .push("The estimated peak exceeds the first GPU's usable VRAM. Offloading may slow this render.".into());
        }
    }
}

fn downloads(targets: &[Target], frame: Option<&StatusFrame>) -> BTreeMap<String, wire::Download> {
    let mut downloads = BTreeMap::<String, wire::Download>::new();
    for target in targets.iter().filter(|target| target.reuse_take.is_none()) {
        for model in target
            .models
            .iter()
            .filter(|model| model.need == "required")
        {
            for reference in model
                .reference
                .iter()
                .chain(model.adapters.iter().map(|a| &a.reference))
            {
                let item = downloads.entry(reference.clone()).or_default();
                if !item.targets.contains(&target.name) {
                    item.targets.push(target.name.clone());
                }
            }
        }
    }
    if let Some(frame) = frame {
        for (reference, item) in &mut downloads {
            let (repository, version) = reference
                .split_once('@')
                .map_or((reference.as_str(), None), |(r, v)| (r, Some(v)));
            item.cached = Some(
                frame
                    .models
                    .iter()
                    .filter(|m| m.model == repository)
                    .flat_map(|m| &m.checkpoints)
                    .filter(|c| version.is_none_or(|v| v == c.release))
                    .cloned()
                    .collect(),
            );
        }
    }
    downloads
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::project::{
        folder::{File, Files, Lock, Version},
        written::{Boxed, Written},
    };
    use serde_json::json;

    #[test]
    fn reference_uses_the_same_branch_as_the_canvas_estimate_and_preserves_scope() {
        let temp = tempfile::tempdir().unwrap();
        let folder = Folder::at(temp.path());
        let sha = format!("sha256:{}", "1".repeat(64));
        let mut lock = Lock::default();
        lock.files.insert(
            sha.clone(),
            File {
                here: true,
                sha256: sha.clone(),
                path: format!("files/{}.png", &sha[7..]),
                ..Default::default()
            },
        );
        lock.asset_mut("hero", "image").list(Version {
            number: 1,
            files: Files::from([("image".into(), sha.clone())]),
            ..Default::default()
        });
        let tool = "minimax-h3/generate";
        let mut written = Written {
            head: vec![],
            boxes: vec![
                Boxed {
                    name: "hero".into(),
                    fields: vec![("node_kind".into(), json!("image"))],
                    ..Default::default()
                },
                Boxed {
                    name: "shot".into(),
                    fields: vec![
                        ("tool".into(), json!(tool)),
                        ("prompt".into(), json!("Original walk with <hero.1>")),
                        ("duration_s".into(), json!(5)),
                        ("turbo".into(), json!(true)),
                        ("seed".into(), json!(7)),
                    ],
                    ..Default::default()
                },
            ],
        };
        let base_doc = Doc::of(&folder, &written, &lock).unwrap();
        let base_stand = base_doc.stand(&lock);
        let basis = base_doc.basis(1, &base_stand[1].reads).unwrap();
        written.boxes[1].fields.push((
            "enhanced".into(),
            json!({
                "minimax-h3/generate": {
                    "prompt": "Walk with <hero.1>",
                    "active": true,
                    "basis": basis,
                }
            }),
        ));
        let doc = Doc::of(&folder, &written, &lock).unwrap();
        let asking = Asking {
            stand: doc.stand(&lock),
            doc,
            lock,
        };
        let catalog = Catalog {
            home: temp.path(),
            hub: String::new(),
            offline: true,
        };
        let (package, card) = catalog.package(tool).unwrap();
        let mut target = describe(&asking, &folder, 1, &BTreeSet::from([1]));
        preview(&asking, 1, &package, &card, None, true, &mut target).unwrap();
        assert!(target.blockers.is_empty(), "{target:?}");
        assert_eq!(target.inputs[0].take, Some(1));
        assert_eq!(target.inputs[0].roles, ["reference"]);
        assert_eq!(target.enhanced_fields, ["prompt"]);
        assert_eq!(target.inputs[0].files.as_ref().unwrap()["image"], sha);
        assert_eq!(target.request, asking.request("shot", &package, "generate"));
        assert_eq!(target.seed_policy.as_deref(), Some("fixed"));
        assert_eq!(target.estimate.size.as_ref().unwrap()["steps"], 8.0);
        let required: Vec<_> = target
            .models
            .iter()
            .filter(|m| m.need == "required")
            .flat_map(|m| &m.components)
            .map(String::as_str)
            .collect();
        assert!(required.contains(&"transformer_ref"), "{required:?}");
        assert!(!required.contains(&"transformer"));
        assert!(target.estimate.run_ms.is_none());
        assert!(target.estimate.cost_usd_micros.is_none());
    }

    #[test]
    fn cache_evidence_is_distinct_for_a_cold_partial_and_unknown_machine() {
        let name = "org/base@1.2.3";
        let target = |name_of: &str| Target {
            name: name_of.into(),
            models: vec![wire::Model {
                slot: "make.models.base".into(),
                reference: Some(name.into()),
                need: "required".into(),
                components: vec!["encoder".into()],
                adapters: vec![],
                lane: None,
            }],
            ..Default::default()
        };
        let targets = [target("a"), target("b")];
        let unknown = downloads(&targets, None);
        assert_eq!(unknown.len(), 1);
        assert_eq!(unknown[name].targets, ["a", "b"]);
        assert!(unknown[name].cached.is_none());
        let mut machine = StatusFrame::default();
        let cold = downloads(&targets, Some(&machine));
        assert!(cold[name].cached.as_ref().unwrap().is_empty());
        machine.models.push(api::machine::Model {
            model: "org/base".into(),
            checkpoints: vec![
                api::machine::Checkpoint {
                    release: "1.2.3".into(),
                    bytes: 1000,
                    held_bytes: 100,
                    complete: Some(false),
                    ..Default::default()
                },
                api::machine::Checkpoint {
                    release: "1.2.2".into(),
                    bytes: 2000,
                    held_bytes: 2000,
                    complete: Some(true),
                    ..Default::default()
                },
            ],
            ..Default::default()
        });
        let partial = downloads(&targets, Some(&machine));
        let observed = partial[name].cached.as_ref().unwrap();
        assert_eq!(observed.len(), 1);
        assert_eq!(observed[0].held_bytes, 100);
    }

    #[test]
    fn cozy_auto_plans_cleanly_alongside_explicit_and_enhanced_nodes() {
        let temp = tempfile::tempdir().unwrap();
        let folder = Folder::at(temp.path());
        let sha = format!("sha256:{}", "2".repeat(64));
        let mut lock = Lock::default();
        lock.files.insert(
            sha.clone(),
            File {
                here: true,
                sha256: sha.clone(),
                path: format!("files/{}.png", &sha[7..]),
                ..Default::default()
            },
        );
        lock.asset_mut("hero", "image").list(Version {
            number: 1,
            files: Files::from([("image".into(), sha.clone())]),
            ..Default::default()
        });
        let written = Written {
            head: vec![],
            boxes: vec![
                Boxed {
                    name: "hero".into(),
                    fields: vec![("node_kind".into(), json!("image"))],
                    ..Default::default()
                },
                Boxed {
                    name: "style".into(),
                    fields: vec![("text".into(), json!("cinematic lighting"))],
                    ..Default::default()
                },
                Boxed {
                    name: "auto_still".into(),
                    fields: vec![
                        ("node_kind".into(), json!("image")),
                        ("tool".into(), json!(api::calcifer::tool::AUTO)),
                        ("prompt".into(), json!("<style> portrait of <hero.1>")),
                        ("aspect_ratio".into(), json!("16:9")),
                        ("megapixels".into(), json!(2.0)),
                        ("seed".into(), json!(42)),
                        (
                            "enhanced".into(),
                            json!({ "sdxl/image": { "prompt": "Stale override should be ignored" } }),
                        ),
                    ],
                    ..Default::default()
                },
                Boxed {
                    name: "explicit_shot".into(),
                    fields: vec![
                        ("tool".into(), json!("minimax-h3/generate")),
                        ("prompt".into(), json!("Original prompt")),
                        (
                            "enhanced".into(),
                            json!({ "minimax-h3/generate": { "prompt": "Enhanced walk with <hero.1>", "active": true } }),
                        ),
                        ("duration_s".into(), json!(5)),
                        ("turbo".into(), json!(true)),
                        ("seed".into(), json!(9)),
                    ],
                    ..Default::default()
                },
                Boxed {
                    name: "auto_blank".into(),
                    fields: vec![
                        ("node_kind".into(), json!("image")),
                        ("tool".into(), json!(api::calcifer::tool::AUTO)),
                    ],
                    ..Default::default()
                },
                Boxed {
                    name: "auto_text".into(),
                    fields: vec![
                        ("node_kind".into(), json!("text")),
                        ("tool".into(), json!(api::calcifer::tool::AUTO)),
                        ("prompt".into(), json!("Some text prompt")),
                    ],
                    ..Default::default()
                },
                Boxed {
                    name: "removed_model".into(),
                    fields: vec![
                        ("tool".into(), json!("upscale-models/upscale_image")),
                        ("image".into(), json!("<hero.1>")),
                        ("resolution".into(), json!("1080p")),
                    ],
                    ..Default::default()
                },
            ],
        };
        let doc = Doc::of(&folder, &written, &lock).unwrap();
        let asking = Asking {
            stand: doc.stand(&lock),
            doc,
            lock,
        };
        let catalog = Catalog {
            home: temp.path(),
            hub: String::new(),
            offline: true,
        };
        let auto_i = asking.doc.find("auto_still").unwrap();
        let explicit_i = asking.doc.find("explicit_shot").unwrap();
        let blank_i = asking.doc.find("auto_blank").unwrap();
        let text_i = asking.doc.find("auto_text").unwrap();
        let selected = BTreeSet::from([auto_i, explicit_i]);

        // Compact preview hides Original prompt text while exposing framing settings and mentions.
        let compact_auto = plan_target(&asking, &folder, &catalog, auto_i, &selected, None, false);
        assert_eq!(compact_auto.tool, api::calcifer::tool::AUTO);
        assert!(compact_auto.blockers.is_empty(), "{compact_auto:?}");
        assert!(compact_auto.package.is_none());
        assert!(compact_auto.models.is_empty());
        assert!(compact_auto.enhanced_fields.is_empty());
        assert!(compact_auto.request.is_none());
        assert_eq!(compact_auto.seed_policy.as_deref(), Some("fixed"));
        assert_eq!(compact_auto.settings["aspect_ratio"], json!("16:9"));
        assert_eq!(compact_auto.settings["megapixels"], json!(2.0));
        assert_eq!(compact_auto.settings["seed"], json!(42));
        assert!(
            compact_auto
                .inputs
                .iter()
                .any(|i| i.name == "hero" && i.take == Some(1) && i.roles == ["reference"]),
            "{:?}",
            compact_auto.inputs
        );
        assert!(
            compact_auto
                .inputs
                .iter()
                .any(|i| i.name == "style" && i.selection == "inline" && i.roles == ["text"]),
            "{:?}",
            compact_auto.inputs
        );
        assert!(
            compact_auto
                .warnings
                .iter()
                .any(|w| w.contains("cozy/auto") && w.contains("render time")),
            "{:?}",
            compact_auto.warnings
        );
        assert!(
            !compact_auto
                .warnings
                .iter()
                .any(|w| w.contains("No matching local package interface")),
            "{:?}",
            compact_auto.warnings
        );

        // Full preview exposes the Original prompt (with inline text expanded) and framing fields.
        let full_auto = plan_target(&asking, &folder, &catalog, auto_i, &selected, None, true);
        let req = full_auto.request.as_ref().expect("full request");
        assert_eq!(
            req["prompt"],
            json!("cinematic lighting portrait of <hero.1>")
        );
        assert_eq!(req["aspect_ratio"], json!("16:9"));
        assert_eq!(req["megapixels"], json!(2.0));

        // Explicit-tool node showing an Enhanced draft written from nothing known (no basis): it plans cleanly, and Original goes.
        let explicit = plan_target(
            &asking, &folder, &catalog, explicit_i, &selected, None, true,
        );
        assert!(explicit.blockers.is_empty(), "{explicit:?}");
        assert_eq!(explicit.tool, "minimax-h3/generate");
        assert!(explicit.enhanced_fields.is_empty());
        assert!(explicit.warnings.iter().any(|w| w.contains("asks for a new one")), "{:?}", explicit.warnings);
        assert!(explicit.package.is_some());
        assert!(!explicit.models.is_empty());

        // Shared download aggregation works cleanly across mixed cozy/auto and explicit targets.
        let shared = downloads(&[full_auto, explicit], None);
        assert!(!shared.is_empty());
        assert!(shared.values().all(|d| d.targets == ["explicit_shot"]));

        // Empty-prompt cozy/auto node yields an explicit blocker rather than an unknown-tool error.
        let blank_auto = plan_target(
            &asking,
            &folder,
            &catalog,
            blank_i,
            &BTreeSet::from([blank_i]),
            None,
            false,
        );
        assert_eq!(blank_auto.tool, api::calcifer::tool::AUTO);
        assert!(
            blank_auto
                .blockers
                .iter()
                .any(|b| b.contains("write a prompt before rendering with cozy/auto")),
            "{:?}",
            blank_auto.blockers
        );

        // Text-kind cozy/auto node yields an explicit blocker as well.
        let text_auto = plan_target(
            &asking,
            &folder,
            &catalog,
            text_i,
            &BTreeSet::from([text_i]),
            None,
            false,
        );
        assert_eq!(text_auto.tool, api::calcifer::tool::AUTO);
        assert!(
            text_auto
                .blockers
                .iter()
                .any(|b| b.contains("This text box can't use cozy/auto")),
            "{:?}",
            text_auto.blockers
        );

        // A saved box of a removed model is told what to use instead, and isn't sent there by itself.
        let removed_i = asking.doc.find("removed_model").unwrap();
        let removed = plan_target(&asking, &folder, &catalog, removed_i, &BTreeSet::from([removed_i]), None, false);
        assert_eq!(removed.tool, "upscale-models/upscale_image");
        assert_eq!(removed.blockers, ["upscale-models/upscale_image cannot run: DAT2 isn't in this version of Cozy; use seedvr2/upscale_image instead"]);
    }

    #[test]
    fn missing_and_deleted_references_warn_without_blocking_render_plan_while_bare_self_blocks() {
        // Owner decision (2026-12-18): missing/deleted mentions and deleted fixed versions emit
        // warnings and let render planning & inference proceed; bare `<self>` remains a blocker.
        let temp = tempfile::tempdir().unwrap();
        let folder = Folder::at(temp.path());
        let sha1 = format!("sha256:{}", "a".repeat(64));
        let sha2 = format!("sha256:{}", "b".repeat(64));
        let mut lock = Lock::default();
        for digest in [&sha1, &sha2] {
            lock.files.insert(
                digest.clone(),
                File {
                    here: true,
                    sha256: digest.clone(),
                    path: format!("files/{}.png", &digest[7..]),
                    ..Default::default()
                },
            );
        }
        let hero_asset = lock.asset_mut("hero", "image");
        hero_asset.list(Version {
            number: 1,
            files: Files::from([("image".into(), sha1.clone())]),
            ..Default::default()
        });
        hero_asset.discarded.push(Version {
            number: 2,
            files: Files::from([("image".into(), sha2.clone())]),
            ..Default::default()
        });
        let written = Written {
            head: vec![],
            boxes: vec![
                Boxed {
                    name: "hero".into(),
                    fields: vec![("node_kind".into(), json!("image"))],
                    ..Default::default()
                },
                Boxed {
                    name: "explicit_missing".into(),
                    fields: vec![
                        ("node_kind".into(), json!("image")),
                        ("tool".into(), json!("qwen-image-2/image")),
                        ("prompt".into(), json!("Portrait in <style> using <hero.2>")),
                    ],
                    ..Default::default()
                },
                Boxed {
                    name: "auto_missing".into(),
                    fields: vec![
                        ("node_kind".into(), json!("image")),
                        ("tool".into(), json!(api::calcifer::tool::AUTO)),
                        ("prompt".into(), json!("Portrait in <style> lighting")),
                    ],
                    ..Default::default()
                },
                Boxed {
                    name: "self_cycle".into(),
                    fields: vec![
                        ("node_kind".into(), json!("image")),
                        ("tool".into(), json!("qwen-image-2/image")),
                        ("prompt".into(), json!("Brighten <self>")),
                    ],
                    ..Default::default()
                },
            ],
        };
        let doc = Doc::of(&folder, &written, &lock).unwrap();
        let asking = Asking {
            stand: doc.stand(&lock),
            doc,
            lock,
        };
        let catalog = Catalog {
            home: temp.path(),
            hub: String::new(),
            offline: true,
        };

        // Explicit tool with missing `<style>` and deleted `<hero.2>`: zero blockers, warnings attached, binds cleanly.
        let exp_i = asking.doc.find("explicit_missing").unwrap();
        let exp_plan = plan_target(&asking, &folder, &catalog, exp_i, &BTreeSet::from([exp_i]), None, true);
        assert!(exp_plan.blockers.is_empty(), "expected no blockers, got {:?}", exp_plan.blockers);
        assert!(
            exp_plan.warnings.iter().any(|w| w.contains("<style>")),
            "expected <style> warning, got {:?}",
            exp_plan.warnings
        );
        assert!(
            exp_plan.warnings.iter().any(|w| w.contains("<hero.2>")),
            "expected <hero.2> warning, got {:?}",
            exp_plan.warnings
        );
        assert_eq!(
            exp_plan.request.as_ref().unwrap()["prompt"]["text"],
            json!("Portrait in using")
        );

        // `cozy/auto` with missing `<style>`: zero blockers, warning attached.
        let auto_i = asking.doc.find("auto_missing").unwrap();
        let auto_plan = plan_target(&asking, &folder, &catalog, auto_i, &BTreeSet::from([auto_i]), None, false);
        assert!(auto_plan.blockers.is_empty(), "expected no blockers, got {:?}", auto_plan.blockers);
        assert!(
            auto_plan.warnings.iter().any(|w| w.contains("<style>")),
            "expected <style> warning, got {:?}",
            auto_plan.warnings
        );

        // Bare `<self>` cycle guard still blocks render plan.
        let self_i = asking.doc.find("self_cycle").unwrap();
        let self_plan = plan_target(&asking, &folder, &catalog, self_i, &BTreeSet::from([self_i]), None, false);
        assert!(
            self_plan.blockers.iter().any(|b| b.contains("<self>") && b.contains("<self.1>")),
            "expected bare <self> blocker, got {:?}",
            self_plan.blockers
        );
    }
}

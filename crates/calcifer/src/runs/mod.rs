//! Runs as people ask for them (`POST /v1/runs`): the target resolved on its Hub (the card and the
//! release its machine holds, else its Hub's newest), the request bound against the function's interface, input
//! files sniffed, hashed and staged, video segments cut, and the machine's RunSpec built. Every
//! client sends the same unbound request; none builds a spec.
use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use axum::{
    Json,
    body::Bytes,
    extract::{Query, State, rejection::BytesRejection},
    http::StatusCode,
    response::{IntoResponse as _, Response},
};
use api::{
    calcifer::{Kind as RunKind, MachineEstimate, MachineKind, MachineState, Note, NoteLevel, On, PrefetchRequest, Prefetched, ReleaseArtifactRequest, RunEstimate, RunQuote, RunRequest, StagedInput, SubmitRun, Submitted},
    code::LocalCode,
    error::{Error, Kind},
    interface::{Callable, Interface},
    machine::{self as v1, WarmLevel},
};
use serde::Deserialize;
use sha2::{Digest as _, Sha256};

use crate::{api::{Api, IdempotencyKey, Refusal, parse}, hub::jobs::Job, project::vault, store::RunJournal, update::Before};

pub(crate) mod bind;
pub(crate) mod clip;
pub(crate) mod files;
pub(crate) mod goes;
pub(crate) mod report;
pub(crate) mod spec;
pub(crate) mod target;
mod words;

use bind::Terms;
use target::Resolved;

/// `POST /v1/runs`: 202 with the run recorded, 200 when its key had recorded it.
pub(crate) async fn submit(
    State(api): State<Arc<Api>>,
    IdempotencyKey(key): IdempotencyKey,
    body: Result<Bytes, BytesRejection>,
) -> Result<Response, Refusal> {
    let body = body?;
    let ask: RunRequest = parse(&body)?;
    // Every run is kept in its project (cl-1028): here only Calcifer's jobs, which are no one's runs.
    if ask.project.is_none() && ask.warm.is_none() && !crate::hub::jobs::is(&ask.target) {
        return Err(Refusal(api::calcifer::project::unnamed()));
    }
    if ask.project.is_some() {
        return Err(Refusal(Error::new(Kind::Usage, "project_context_required", "Send this run through its project.")));
    }
    let project = ask.project.clone();
    vault::project_reply(&api, project.as_deref(), async {
        let submitted = Box::pin(request(&api, &key, ask)).await.map_err(Refusal)?;
        let status = if submitted.replay { StatusCode::OK } else { StatusCode::ACCEPTED };
        Ok((status, Json(submitted)))
    }).await
}

pub(crate) async fn submit_project(
    State(api): State<Arc<Api>>,
    axum::extract::Path(project): axum::extract::Path<String>,
    IdempotencyKey(key): IdempotencyKey,
    body: Result<Bytes, BytesRejection>,
) -> Result<Response, Refusal> {
    let bytes = body?;
    let mut ask: RunRequest = parse(&bytes)?;
    let id = { let store = api.projects.store(&api, &project).await.map_err(Refusal)?; store.project_id().to_owned() };
    if let Some(named) = ask.project.as_deref() {
        let actual = { let store = api.projects.store(&api, named).await.map_err(Refusal)?; store.project_id().to_owned() };
        if actual != id { return Err(Refusal(Error::new(Kind::Validation, "project_scope_mismatch", "The request names a different project from the one it was sent to."))); }
    }
    // However it is named, it is recorded by its id, so the same request again is the same.
    ask.project = Some(id);
    vault::project_reply(&api, Some(&project), async {
        let submitted = request(&api, &key, ask).await.map_err(Refusal)?;
        let status = if submitted.replay { StatusCode::OK } else { StatusCode::ACCEPTED };
        Ok((status, Json(submitted)))
    }).await
}

/// `POST /v1/run-quotes`: what a `new` run would rent and its price; `null` for one that rents nothing, as Calcifer's own work
/// does. Nothing is rented or recorded.
///
/// Owner decision (2026-12-16, cl-1368): `model=auto` quotes NEVER run paid VLM inference; they
/// take an optional `Idempotency-Key` and answer either for a plan already bound under that key, or
/// for the one rental its `qwen4/ask` routing run and the tool that picks both run on.
pub(crate) async fn quote(
    State(api): State<Arc<Api>>,
    headers: axum::http::HeaderMap,
    body: Result<Bytes, BytesRejection>,
) -> Result<Response, Refusal> {
    let body = body?;
    let ask: RunRequest = parse(&body)?;
    let key = headers
        .get("idempotency-key")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let project = ask.project.clone();
    vault::project_reply(&api, project.as_deref(), async {
        Ok(Json(Box::pin(priced_with_key(&api, key.as_deref(), ask)).await.map_err(Refusal)?))
    }).await
}

/// What `ask` would rent.
pub(crate) async fn priced(api: &Arc<Api>, ask: RunRequest) -> Result<Option<RunQuote>, Error> {
    priced_with_key(api, None, ask).await
}

/// What `ask` would rent, optionally reusing an auto-routing plan already bound to `key`.
pub(crate) async fn priced_with_key(api: &Arc<Api>, key: Option<&str>, ask: RunRequest) -> Result<Option<RunQuote>, Error> {
    let ask = match crate::hub::jobs::is(&ask.target) {
        true => match Box::pin(crate::hub::jobs::quote(api, ask)).await? {
            Job::Done(quote) => return Ok(quote),
            Job::Call(call) => *call,
        },
        false => ask,
    };
    drop(project_access(api, ask.project.as_deref()).await?);
    let scope = match ask.project.as_deref() {
        Some(project) => {
            let root = crate::project::named(api, project)?;
            crate::private_io::of_output(&crate::project::landing(&root))?
        },
        None => None,
    };
    crate::private_io::context(scope, priced_scoped(api, key, ask)).await
}

async fn priced_scoped(api: &Arc<Api>, key: Option<&str>, mut ask: RunRequest) -> Result<Option<RunQuote>, Error> {
    let code = ask.code.clone();
    if code.is_none() && is_auto_run_request(&ask) {
        let req_digest = digest(&ask);
        if let Some(k) = key
            && let Some(plan) = load_bound_auto_plan(api, ask.project.as_deref(), k, &req_digest).await?
        {
            let _ = apply_auto_plan_to_request(&mut ask, &plan);
        } else {
            // Owner decision (2026-12-16, cl-1368): NEVER run paid VLM inference during quote.
            return Box::pin(quote_auto(api, &ask)).await;
        }
    }
    let bound = match prepare(api, "quote", &ask, For::Quote).await? {
        Prepared::Run { submit, .. } => submit,
        Prepared::Install(_) => unreachable!("a published target installs nothing first"),
    };
    if !matches!(bound.on, On::New(_)) {
        return Ok(None);
    }
    api.machines.hubs.client(&bound.hub)?;
    Ok(Some(api.machines.run_quote(&bound).await?))
}

/// `POST /v1/run-estimates` (`Idempotency-Key`; cl-816): when each machine the run may go to would finish it, as each says now.
/// Nothing is sent, and nothing is installed, moved or updated: local code is read as a quote reads it (cl-1115).
pub(crate) async fn estimate(
    State(api): State<Arc<Api>>,
    IdempotencyKey(key): IdempotencyKey,
    query: Result<Query<Copies>, axum::extract::rejection::QueryRejection>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Response, Refusal> {
    let Query(copies) = query?;
    let body = body?;
    let ask: RunRequest = parse(&body)?;
    vault::project_reply(&api, ask.project.as_deref(), estimate_asked(&api, &key, &ask, copies)).await
}

pub(crate) async fn estimate_asked(api: &Arc<Api>, key: &str, ask: &RunRequest, copies: Copies) -> Result<Json<RunEstimate>, Refusal> {
    let count = copies.count.unwrap_or(1).clamp(1, COPIES);
    let mut ask = ask.clone();
    let mut auto_estimate_note: Option<Note> = None;
    if is_auto_run_request(&ask) {
        let req_digest = digest(&ask);
        if let Some(plan) = load_bound_auto_plan(api, ask.project.as_deref(), key, &req_digest)
            .await
            .map_err(Refusal)?
        {
            let _ = apply_auto_plan_to_request(&mut ask, &plan);
        } else {
            // Owner decision (2026-12-16, cl-1368): NEVER run paid VLM inference during estimate.
            let parsed = parse_auto_request(&ask).map_err(Refusal)?;
            ask = build_routing_ask(&ask, "", &parsed.original_prompt);
            auto_estimate_note = Some(Note {
                level: NoteLevel::Info,
                message: format!("Qwen4 picks the {} tool when it runs. This is the time of picking it.", parsed.node_kind),
            });
        }
    }
    let Prepared::Run { submit, mut notes, offers, .. } = prepare(api, key, &ask, For::Estimate(count)).await.map_err(Refusal)? else {
        unreachable!("an estimate installs and updates nothing first");
    };
    if let Some(note) = auto_estimate_note {
        notes.insert(0, note);
    }
    if copies.count.is_some_and(|asked| asked != count) {
        notes.push(Note { level: NoteLevel::Warning, message: format!("You can render 1 to {COPIES} copies, so this estimate is for {count}.") });
    }
    let now = crate::store::now_ms();
    let shown = offers.iter().enumerate().flat_map(|(job, offers)| offers.iter().map(move |offer| MachineEstimate { job: job as u32, ..offer.shown(now) }));
    let mut machines: Vec<MachineEstimate> = shown.collect();
    machines.sort_by_key(|machine| (machine.job, !machine.fits, machine.finish_ms.is_none(), machine.finish_ms));
    if machines.is_empty() {
        notes.push(Note { level: NoteLevel::Warning, message: format!("There's no estimate for {}, because only a machine that's running or starting can give one.", submit.on) });
    }
    // Where it would go, if that machine can run it at all.
    let soonest = match &submit.on {
        On::Machine(name) => machines.iter().any(|machine| machine.job == 0 && machine.fits && machine.machine == *name).then(|| name.clone()),
        _ => None,
    };
    Ok(Json(RunEstimate { machines, soonest, notes }))
}

/// The most copies one estimate quotes: a walk's window.
const COPIES: u32 = 32;

#[derive(Default, Deserialize)]
pub(crate) struct Copies {
    /// How many of the run are quoted at once, as if sent together: 1 to 32.
    #[serde(default)]
    count: Option<u32>,
}

#[derive(Deserialize)]
pub(crate) struct Asked {
    #[serde(default)]
    project: Option<String>,
    /// With `tree`, the function of that local code (empty: none named).
    #[serde(default)]
    target: String,
    #[serde(default)]
    hub: Option<String>,
    /// The machines a run would go to, as `--on` names them.
    #[serde(default)]
    on: Option<String>,
    /// Local code by content: its tree, and where its package is in it.
    #[serde(default)]
    tree: Option<api::ids::Digest>,
    #[serde(default)]
    at: Option<String>,
}

/// `GET /v1/targets?target=`: what a run of the target `on` its machine calls, as `POST /v1/runs` resolves it.
pub(crate) async fn describe(
    State(api): State<Arc<Api>>,
    query: Result<Query<Asked>, axum::extract::rejection::QueryRejection>,
) -> Result<Response, Refusal> {
    let Query(asked) = query?;
    let project = asked.project.clone();
    vault::project_reply(&api, project.as_deref(), describe_asked(&api, asked)).await
}

async fn describe_asked(api: &Arc<Api>, asked: Asked) -> Result<Json<api::calcifer::Target>, Refusal> {
    if let Some(project)=asked.project.as_deref() { drop(api.projects.store(api,project).await.map_err(Refusal)?); }
    let hub = hub(api, asked.hub.as_deref().unwrap_or_default());
    // Of several (named, else its project's), the first eligible candidate via `placement::candidates`:
    // encrypted projects never describe on a peer.
    let named_list: Vec<On> = asked
        .on
        .as_deref()
        .map(|on| {
            on.split(',')
                .map(str::trim)
                .filter(|word| !word.is_empty())
                .map(|first| On::from(first.to_owned()))
                .collect()
        })
        .unwrap_or_default();
    api::calcifer::machine_set(&named_list).map_err(Refusal)?;
    let pinned = if !named_list.is_empty() || asked.project.is_some() {
        crate::placement::candidates(
            api,
            &crate::placement::Work {
                project: asked.project.as_deref(),
                named: &named_list,
                fallback: false,
            },
        )
        .map_err(Refusal)?
        .machines
        .into_iter()
        .next()
    } else {
        None
    };
    let on = pinned.unwrap_or_else(|| default_on(api));
    let code = match (asked.tree, asked.at) {
        (Some(tree), at) => Some(LocalCode { tree, at: at.unwrap_or_default() }),
        (None, _) => None,
    };
    let scope = match asked.project.as_deref() {
        Some(project) => {
            let root = crate::project::named(api, project).map_err(Refusal)?;
            crate::private_io::of_output(&crate::project::landing(&root)).map_err(Refusal)?
        },
        None => None,
    };
    let resolved = crate::private_io::context(scope, target::describe(api, &hub, &asked.target, code.as_ref(), None, &on)).await.map_err(Refusal)?;
    Ok(Json(resolved))
}

/// Records `ask` under `key` and starts it; the same key again answers the recorded run without
/// binding anything again, and another ask under it is a conflict. Local code not yet made ready
/// answers the run that makes it ready (`preparing`): its client follows that, then asks again.
/// The files it's given join its project, so asking it again still finds them once what held them is gone.
pub(crate) async fn request(api: &Arc<Api>, key: &str, ask: RunRequest) -> Result<Submitted, Error> {
    request_inner(api, key, ask, false, None).await
}

/// A run's own request once more, whose prompt was `asked` that way.
pub(crate) async fn request_again(api: &Arc<Api>, key: &str, ask: RunRequest, asked: api::calcifer::AskedPrompt) -> Result<Submitted, Error> {
    request_inner(api, key, ask, false, Some(asked)).await
}

/// For Calcifer's own VLM calls (`vlm.rs`). `placed`: nobody named its machine (`SubmitRun::placed`).
pub(crate) async fn request_vlm(api: &Arc<Api>, key: &str, ask: RunRequest, placed: bool) -> Result<Submitted, Error> {
    request_inner(api, key, ask, placed, None).await
}

async fn request_inner(api: &Arc<Api>, key: &str, ask: RunRequest, placed: bool, asked: Option<api::calcifer::AskedPrompt>) -> Result<Submitted, Error> {
    // A job that plans a call (a quantization) goes on as that call, here: Calcifer's job of that type (cl-1028).
    let job = crate::store::Task::of_job(&ask.target);
    let ask = match crate::hub::jobs::is(&ask.target) {
        true => match Box::pin(crate::hub::jobs::request(api, key, &digest(&ask), ask)).await? {
            Job::Done(submitted) => return Ok(submitted),
            Job::Call(call) => *call,
        },
        false => ask,
    };
    let digest = digest(&ask);
    let calcifer = &api.calcifer;
    let recorded = match ask.project.as_deref() {
        Some(project) => api.projects.store(api, project).await?.recorded(key).map_err(store)?,
        None => calcifer.maintenance_store().recorded(key).map_err(store)?,
    };
    if let Some((row, recorded)) = recorded {
        if recorded != digest {
            return Err(crate::api::conflict(key));
        }
        crate::project::vault::require_path(&row.out_dir)?;
        let run = calcifer.record(&row).map_err(refused)?;
        return Ok(Submitted { run, replay: true, notes: vec![], preparing: false });
    }
    // Prepared inputs can name files in the mounted view. Keep the view
    // leased until submission takes them and their history is kept.
    drop(project_access(api, ask.project.as_deref()).await?);
    let mut ask = ask;
    // Owner decision (2026-12-16, cl-1368): route once per key via `preparing` routing run, bind
    // the resulting plan in `project.db` (project runs) or `state.db` (standalone runs), and run
    // the routed tool under the same single agreement with no second confirmation.
    let (auto_routed, mut as_new) = match Box::pin(resolve_or_prepare_auto_run(api, key, &digest, &mut ask)).await? {
        AutoStep::NotAuto => (None, None),
        AutoStep::Preparing(submitted) => return Ok(submitted),
        AutoStep::Routed(plan, note, as_new) => (Some((plan, note)), as_new),
    };
    let auto_note = auto_routed.as_ref().map(|(_, note)| note.clone());
    let auto_provenance = auto_routed.map(|(plan, _)| plan.provenance);
    let prepared = prepare(api, key, &ask, For::Run).await?;
    match prepared {
        Prepared::Install(run) => {
            let mut notes: Vec<Note> = updating(api, &run, ask.project.is_some()).await.into_iter().collect();
            if let Some(note) = auto_note {
                notes.insert(0, note);
            }
            Ok(Submitted { run, replay: false, notes, preparing: true })
        }
        Prepared::Run { mut submit, mut notes, offers, unwritten } => {
            submit.spec.priority = ask.priority;
            if let Some(asked) = asked.clone() {
                merge_asked_prompt(&mut submit, asked, &ask);
            }
            // Its caller asked for a new machine, not this one: were it lost, the run is placed again.
            submit.placed |= placed || as_new.is_some();
            if let Some(auto) = auto_note {
                notes.insert(0, auto);
            }
            let given = given(&submit);
            let project = submit.out.as_deref().and_then(crate::project::of_landing).map(Path::to_owned);
            let mut offer = offers.into_iter().next().unwrap_or_default().into_iter().find(|offer| offer.machine == submit.on);
            // A quantization's call, or a warm set asked of a machine, is one of Calcifer's jobs (cl-1028); anything else here is a
            // project's run, whose row keeps none.
            let task = match job {
                crate::store::Task::None if submit.kind == ::api::calcifer::Kind::Warm => crate::store::Task::Warm,
                job => job,
            };
            let mut submitted = match calcifer.submit_under(key, &digest, submit, task, unwritten).await.map_err(refused) {
                // The machine placement chose went as it was sent (a pod releasing itself that second, cl-920): placed again, once.
                Err(e) if (ask.on.len() != 1 || as_new.is_some()) && crate::project::GONE.contains(&e.code.as_str()) => {
                    if let Some(AsNew { on, gpus }) = as_new.take() {
                        (ask.on, ask.gpus) = (on, gpus);
                    }
                    let Prepared::Run { mut submit, unwritten, .. } = prepare(api, key, &ask, For::Run).await? else { return Err(e) };
                    submit.spec.priority = ask.priority;
                    if let Some(asked) = asked {
                        merge_asked_prompt(&mut submit, asked, &ask);
                    }
                    offer = None;
                    calcifer.submit_under(key, &digest, submit, task, unwritten).await.map_err(refused)?
                }
                submitted => submitted?,
            };
            if let Some(provenance) = auto_provenance.filter(|_| !submitted.replay) {
                calcifer.record_auto_route(&submitted.run.id, &provenance);
                submitted.run.routed = Some(provenance);
            }
            if let Some(offer) = offer.filter(|_| !submitted.replay) {
                calcifer.quoted(&submitted.run.id, offer.quoted());
            }
            if let Some(project) = project.filter(|_| !submitted.replay) {
                // What Calcifer holds is in this computer's store.
                let uploads = crate::project::private_upload_root(api,&project.to_string_lossy()).ok().map(|(_,root)|root.join(".vault-uploads"));
                if let Some(uploads) = uploads {
                    // Even if this request is canceled, the queued worker owns
                    // the lease until its retention work has finished.
                    let access=crate::project::vault::admit_root(&project).await?;
                    let (kept, _access) = tokio::task::spawn_blocking(move || {
                        // Held by this blocking task now: its own reads of the project (a tool it starts) are granted beside it.
                        let access = access.here();
                        (crate::project::keep_given(&project, &given, &uploads), access)
                    }).await.map_err(|e| Error::internal("keep_given", e.to_string()))?;
                    notes.extend(kept?.into_iter().map(|message| Note { level: NoteLevel::Warning, message }));
                } else {
                    notes.push(Note { level: NoteLevel::Warning, message: "The run started, but Cozy couldn't add its private inputs to the project's history because the project was closing.".into() });
                }
            }
            Ok(Submitted { notes, ..submitted })
        }
    }
}

/// Whether `ask` opted into Qwen4-35B auto-routing (`target == "auto"` / `"cozy/auto"`, or
/// `input.model == "auto"`). Explicit tool/model selections always bypass the router.
fn is_auto_run_request(ask: &RunRequest) -> bool {
    let target = ask.target.trim();
    if target.eq_ignore_ascii_case("auto") || ::api::calcifer::tool::is_auto(target) {
        return true;
    }
    ask.input
        .as_ref()
        .and_then(|map| map.get("model"))
        .and_then(serde_json::Value::as_str)
        .is_some_and(|val| val.trim().eq_ignore_ascii_case("auto"))
}

/// The fields of an `input` that aren't the chosen tool's.
const AUTO_FIELDS: &[&str] = &["model", "kind", "capability", "style", "max_vram_gb", "prompt", "negative_prompt"];

/// A request term that names its field: the field (the routing's own in any case, as a tool's are), its value and whether
/// that is JSON (`key:=json`). Bare text is `None`, also when it holds an `=` (`a sign saying E=mc2`).
fn named_term(term: &str) -> Option<(&str, &str, bool)> {
    let (key, raw) = term.split_once('=')?;
    let (key, json) = key.strip_suffix(':').map_or((key, false), |key| (key, true));
    let named = !key.is_empty() && key.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'));
    let key = AUTO_FIELDS.iter().copied().find(|field| field.eq_ignore_ascii_case(key)).unwrap_or(key);
    named.then_some((key, raw, json))
}

/// What the routing reads of `ask`: its `input`, as the page sends it, and its terms, as the CLI does. The chosen tool's
/// binding types the terms again, as any run's. Bare text is the prompt, over a named one; a bare file is refused.
fn auto_input(ask: &RunRequest) -> Result<serde_json::Map<String, serde_json::Value>, Error> {
    let mut input = ask.input.clone().unwrap_or_default();
    let mut words = Vec::new();
    for term in &ask.terms {
        match named_term(term) {
            Some((key, ..)) if key.starts_with("model.") => {}
            Some((key, raw, true)) => {
                let value = serde_json::from_str(raw)
                    .map_err(|_| Error::new(Kind::Usage, "json_malformed", format!("{key}:=… is not JSON: {raw}")))?;
                input.insert(key.to_owned(), value);
            }
            Some((key, raw, false)) => {
                let scalar = serde_json::from_str(raw).ok().filter(|v: &serde_json::Value| v.is_number() || v.is_boolean());
                input.insert(key.to_owned(), scalar.filter(|_| key != "prompt").unwrap_or_else(|| raw.into()));
            }
            None => {
                let path = api::target::written_as_path(term) && !term.contains(char::is_whitespace);
                let sent = matches!(ask.paths.get(api::calcifer::path_key(term)), Some(api::calcifer::Sent::File(_)));
                if path || sent || api::ids::ArtifactRef::parse(term).is_some() {
                    return Err(Error::new(
                        Kind::Validation,
                        "auto_prompt_references",
                        format!("Auto can't choose a tool for a file yet ({term}). Name the tool to run."),
                    ));
                }
                words.push(term.trim());
            }
        }
    }
    if !words.is_empty() {
        input.insert("prompt".into(), words.join(" ").into());
    }
    Ok(input)
}

/// The prompt of [`auto_input`]: text, or a prompt object's. A plan carries only text, so an object's references are refused.
fn auto_prompt(input: &serde_json::Map<String, serde_json::Value>) -> Result<String, Error> {
    let prompt = input.get("prompt");
    let references = prompt.and_then(|p| p.get("references"));
    if references.is_some_and(|r| r.as_object().is_some_and(|r| !r.is_empty()) || r.as_array().is_some_and(|r| !r.is_empty())) {
        return Err(Error::new(
            Kind::Validation,
            "auto_prompt_references",
            "Auto can't choose a tool for a prompt with references yet. Name the tool to run.",
        ));
    }
    prompt
        .map(|p| p.get("text").unwrap_or(p))
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(str::to_owned)
        .ok_or_else(|| {
            Error::new(Kind::Validation, "auto_prompt_empty", "Provide a prompt when running with model=\"auto\".")
        })
}

/// Applies a validated [`crate::router::AutoRoutePlan`] onto `ask`, setting the concrete tool,
/// checkpoint/LoRA overrides, whitelisted parameters, and verbatim user prompt, and returns an
/// audit [`Note`] describing the exact resolved routing decision.
fn apply_auto_plan_to_request(ask: &mut RunRequest, plan: &crate::router::AutoRoutePlan) -> Note {
    ask.target = plan.tool.clone();
    // Clear input_text so populating ask.input never trips bind's input_twice check.
    ask.input_text = None;

    let input = ask.input.get_or_insert_with(serde_json::Map::new);
    if input
        .get("model")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|s| s.trim().eq_ignore_ascii_case("auto"))
    {
        input.remove("model");
    }
    for field in AUTO_FIELDS.iter().filter(|field| **field != "model") {
        input.remove(*field);
    }
    for (k, v) in &plan.params {
        input.insert(k.clone(), v.clone());
    }
    let prompt_key = if plan.prompt_field.trim().is_empty() {
        "prompt"
    } else {
        plan.prompt_field.as_str()
    };
    input.insert(
        prompt_key.to_owned(),
        serde_json::Value::String(plan.prompt.clone()),
    );
    if let Some(neg) = plan
        .negative_prompt
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        input.insert(
            "negative_prompt".to_owned(),
            serde_json::Value::String(neg.to_owned()),
        );
    }

    // The plan holds what the routing read, so those terms go; the tool uses or refuses the rest (do NOT push plan.prompt into
    // ask.terms, because bind splits terms containing '=' as key=value assignments).
    ask.terms.retain(|t| named_term(t).is_some_and(|(key, raw, _)| match key {
        "model" => !raw.trim().eq_ignore_ascii_case("auto"),
        _ => !["kind", "capability", "prompt"].contains(&key),
    }));

    if let Some(models_obj) = plan
        .models_override
        .as_ref()
        .and_then(serde_json::Value::as_object)
    {
        for (slot, entry) in models_obj {
            if let Some(ckpt) = entry
                .get("ref")
                .and_then(serde_json::Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                ask.terms.push(format!("model.{slot}={ckpt}"));
            }
            if let Some(loras) = entry.get("lora").and_then(serde_json::Value::as_array) {
                for lora in loras {
                    if let Some(model) = lora
                        .get("ref")
                        .and_then(serde_json::Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    {
                        let strength = lora
                            .get("strength")
                            .and_then(serde_json::Value::as_f64)
                            .unwrap_or(1.0);
                        ask.loras.push(format!("{slot}={model},{strength}"));
                    }
                }
            }
        }
    } else if let Some(loras) = plan
        .lora_override
        .as_ref()
        .and_then(serde_json::Value::as_array)
    {
        for lora in loras {
            if let Some(model) = lora
                .get("ref")
                .and_then(serde_json::Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let strength = lora
                    .get("strength")
                    .and_then(serde_json::Value::as_f64)
                    .unwrap_or(1.0);
                ask.loras.push(format!("{model},{strength}"));
            }
        }
    }

    let mut summary = format!("Auto routed to model {}", plan.tool);
    if let Some(ckpt) = plan.provenance.checkpoint.as_deref() {
        summary.push_str(&format!(" (checkpoint {ckpt})"));
    }
    if !plan.provenance.loras.is_empty() {
        let names: Vec<String> = plan
            .provenance
            .loras
            .iter()
            .map(|l| format!("{}@{:.2}", l.model, l.strength.unwrap_or(1.0)))
            .collect();
        summary.push_str(&format!(" with LoRAs [{}]", names.join(", ")));
    }
    if let Some(rationale) = plan
        .provenance
        .rationale
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        summary.push_str(&format!(" — {rationale}"));
    }
    Note {
        level: NoteLevel::Info,
        message: summary,
    }
}

/// Parsed fields from an opt-in `model == "auto"` / `target == "auto"` / `cozy/auto` request.
struct ParsedAutoAsk {
    original_prompt: String,
    capability: Option<String>,
    style: Option<String>,
    max_vram_gb: Option<u32>,
    node_kind: String,
    user_params: serde_json::Map<String, serde_json::Value>,
}

fn parse_auto_request(ask: &RunRequest) -> Result<ParsedAutoAsk, Error> {
    let input = auto_input(ask)?;
    let original_prompt = auto_prompt(&input)?;
    let word = |field: &str| input.get(field).and_then(serde_json::Value::as_str).map(str::to_owned);
    let (capability, style) = (word("capability"), word("style"));
    let max_vram_gb = input.get("max_vram_gb").and_then(serde_json::Value::as_u64).and_then(|v| u32::try_from(v).ok());
    let node_kind = crate::prompts_route::infer_kind(word("kind").as_deref(), capability.as_deref())?;
    let user_params = input.into_iter().filter(|(k, v)| !v.is_null() && !AUTO_FIELDS.contains(&k.as_str())).collect();
    Ok(ParsedAutoAsk {
        original_prompt,
        capability,
        style,
        max_vram_gb,
        node_kind,
        user_params,
    })
}

fn auto_plan_key(key: &str) -> String {
    let candidate = format!("auto-plan:{key}");
    if candidate.len() <= 200 {
        candidate
    } else {
        format!("auto-plan:{}", &hex::encode(Sha256::digest(key.as_bytes()))[..40])
    }
}

/// What a routing run's key starts with.
const AUTO_ROUTE: &str = "auto-route:";

fn auto_route_run_key(key: &str) -> String {
    let candidate = format!("{AUTO_ROUTE}{key}");
    if candidate.len() <= 200 {
        candidate
    } else {
        format!("{AUTO_ROUTE}{}", &hex::encode(Sha256::digest(key.as_bytes()))[..40])
    }
}

/// Loads an `AutoRoutePlan` bound to `key` (`project.db` `request_keys` for project runs,
/// `state.db` `answers` for standalone runs), verifying its request digest matches.
async fn load_bound_auto_plan(
    api: &Arc<Api>,
    project: Option<&str>,
    key: &str,
    expected_digest: &str,
) -> Result<Option<crate::router::AutoRoutePlan>, Error> {
    let plan_key = auto_plan_key(key);
    let found = match project {
        Some(project) => api.projects.store(api, project).await?.answer(&plan_key).map_err(store)?,
        None => api.calcifer.maintenance_store().answer(&plan_key).map_err(store)?,
    };
    let Some(answer) = found else {
        return Ok(None);
    };
    if answer.digest != expected_digest {
        return Err(crate::api::conflict(key));
    }
    let plan: crate::router::AutoRoutePlan = serde_json::from_slice(&answer.body)
        .map_err(|e| Error::internal("auto_plan_decode", crate::project::unparsed(&e)))?;
    Ok(Some(plan))
}

/// Persists an `AutoRoutePlan` bound to `key`: into `project.db` (`request_keys`) for project runs
/// (keeping project data out of `state.db`, cl-1066) and `state.db` (`answers`) for standalone runs.
async fn save_bound_auto_plan(
    api: &Arc<Api>,
    project: Option<&str>,
    key: &str,
    req_digest: &str,
    plan: &crate::router::AutoRoutePlan,
) -> Result<(), Error> {
    let plan_key = auto_plan_key(key);
    let body = serde_json::to_vec(plan).map_err(|e| Error::internal("auto_plan_encode", e.to_string()))?;
    let answer = crate::store::Answer {
        digest: req_digest.to_owned(),
        status: 200,
        content_type: "application/json".into(),
        body,
    };
    match project {
        Some(project) => api.projects.store(api, project).await?.keep_answer(&plan_key, &answer).map_err(store)?,
        None => api.calcifer.maintenance_store().keep_answer(&plan_key, &answer).map_err(store)?,
    }
    Ok(())
}

/// Builds the `qwen4/ask` routing `RunRequest` for a `model=auto` submission (inheriting `on`,
/// `gpus`, `hub`, `project`, and the single `agreed` ceiling: what it rents is what the chosen tool runs on).
fn build_routing_ask(ask: &RunRequest, system: &str, user: &str) -> RunRequest {
    let mut input = serde_json::Map::new();
    input.insert("prompt".into(), serde_json::Value::String(user.to_owned()));
    if !system.trim().is_empty() {
        input.insert("system".into(), serde_json::Value::String(system.to_owned()));
    }
    input.insert("thinking".into(), serde_json::Value::Bool(false));
    input.insert("max_tokens".into(), serde_json::Value::from(crate::router::ROUTER_MAX_TOKENS));
    input.insert(
        "temperature".into(),
        serde_json::Value::from(f64::from(crate::router::ROUTER_TEMPERATURE)),
    );
    api::builtins::plain_sampling("qwen4/ask", &mut input);
    RunRequest {
        target: "qwen4/ask".to_owned(),
        on: ask.on.clone(),
        hub: ask.hub.clone(),
        input: Some(input),
        terms: vec![format!("model.model={}", crate::vlm::default_qwen4_checkpoint())],
        project: ask.project.clone(),
        gpus: ask.gpus,
        agreed: ask.agreed.clone(),
        plain: ask.plain,
        priority: ask.priority,
        ..Default::default()
    }
}

/// Quotes a `model=auto` run without running any paid VLM inference (Owner decision 2026-12-16,
/// cl-1368): the one rental its `qwen4/ask` routing run and the tool that picks both run on.
async fn quote_auto(api: &Arc<Api>, ask: &RunRequest) -> Result<Option<RunQuote>, Error> {
    if let Err(why) = ::api::builtins::servable("qwen4/ask") {
        return Err(Error::new(
            Kind::Validation,
            why.code(),
            format!("model=auto routing requires qwen4/ask, which is not yet servable: {why}"),
        ));
    }
    api::calcifer::machine_set(&ask.on)?;
    let _ = resolve_direct_run_enhancer_mode(ask, api.machines.prompt_enhancer())?;
    let candidates_machines = crate::placement::candidates(
        api,
        &crate::placement::Work::named(ask.project.as_deref(), &ask.on),
    )?;
    let on = candidates_machines.machines.first().cloned().unwrap_or_else(|| default_on(api));
    let On::New(sku) = &on else {
        return Ok(None);
    };
    let parsed = parse_auto_request(ask)?;
    let project_id = match ask.project.as_deref() {
        Some(project) => Some(api.projects.store(api, project).await?.project_id().to_owned()),
        None => None,
    };
    let resolved_hub = hub(api, &ask.hub);
    api.machines.hubs.client(&resolved_hub)?;
    let tools = crate::router::scoped_candidates_with_api(api, project_id.as_deref(), &resolved_hub, &parsed.node_kind, &parsed.original_prompt, &[])
        .await?
        .len();
    let quoted = api.machines.rental_quote(&resolved_hub, sku, ask.gpus).await?;
    let note = format!("Qwen4 picks one of {tools} {} tools there, and it runs on the same rental.", parsed.node_kind);
    Ok(Some(RunQuote { note: Some(note), ..quoted }))
}

enum AutoStep {
    NotAuto,
    Preparing(Submitted),
    /// Its plan and note, and what it asked for instead of the machine its routing rented, when it goes there.
    Routed(crate::router::AutoRoutePlan, Note, Option<AsNew>),
}

/// The new machine a routed request asked for, and its GPUs.
struct AsNew {
    on: Vec<On>,
    gpus: Option<u32>,
}

/// Resolves an opt-in `model == "auto"` / `target == "auto"` / `cozy/auto` submission (cl-1368,
/// Owner decision 2026-12-16):
/// - If a plan is already bound to `key` (`project.db` for project runs, `state.db` for standalone
///   runs), applies it without running routing again.
/// - Otherwise submits the `qwen4/ask` routing run under a key derived from `key` (returning
///   `preparing: true` while it runs, and renting cleanly under the single `agreed` ceiling if
///   `--on new:<card>` is requested), then validates and binds its plan on completion.
async fn resolve_or_prepare_auto_run(
    api: &Arc<Api>,
    key: &str,
    req_digest: &str,
    ask: &mut RunRequest,
) -> Result<AutoStep, Error> {
    if !is_auto_run_request(ask) {
        return Ok(AutoStep::NotAuto);
    }
    if let Err(why) = ::api::builtins::servable("qwen4/ask") {
        return Err(Error::new(
            Kind::Validation,
            why.code(),
            format!("model=auto routing requires qwen4/ask, which is not yet servable: {why}"),
        ));
    }
    ::api::config::check_retired_vlm_env()?;
    if let Some(plan) = load_bound_auto_plan(api, ask.project.as_deref(), key, req_digest).await? {
        let note = apply_auto_plan_to_request(ask, &plan);
        let as_new = onto_routing_machine(api, key, ask).await?;
        return Ok(AutoStep::Routed(plan, note, as_new));
    }

    let parsed = parse_auto_request(ask)?;
    let project_id = match ask.project.as_deref() {
        Some(project) => Some(api.projects.store(api, project).await?.project_id().to_owned()),
        None => None,
    };
    let route_input = crate::router::RouteInput {
        node_kind: parsed.node_kind.clone(),
        original_prompt: parsed.original_prompt.clone(),
        mentions: Vec::new(),
        user_params: parsed.user_params.clone(),
        images: Vec::new(),
    };
    let prepared = crate::router::prepare_route_with_api(
        api,
        project_id.as_deref(),
        &ask.hub,
        parsed.capability.as_deref(),
        parsed.style.as_deref(),
        parsed.max_vram_gb,
        route_input,
        false,
    )
    .await?;

    let route_key = auto_route_run_key(key);
    let existing = routing_run(api, ask.project.as_deref(), key).await?;

    let route_run = match existing {
        Some(ref row) => api.calcifer.record(row).map_err(refused)?,
        None => {
            let route_ask = build_routing_ask(ask, &prepared.system, &prepared.user);
            let submitted = Box::pin(request(api, &route_key, route_ask)).await?;
            if submitted.preparing {
                return Ok(AutoStep::Preparing(submitted));
            }
            submitted.run
        }
    };

    match route_run.status {
        api::calcifer::Status::Queued
        | api::calcifer::Status::InProgress
        | api::calcifer::Status::Unknown => {
            return Ok(AutoStep::Preparing(Submitted {
                run: route_run,
                replay: existing.is_some(),
                notes: vec![Note {
                    level: NoteLevel::Info,
                    message: "Routing with Qwen4 to choose the best tool…".into(),
                }],
                preparing: true,
            }));
        }
        api::calcifer::Status::Failed | api::calcifer::Status::Canceled => {
            let detail = route_run
                .reason
                .as_ref()
                .map(|r| r.message.clone())
                .unwrap_or_else(|| "Auto routing run did not complete.".to_owned());
            return Err(Error::new(Kind::Unavailable, "auto_route_failed", detail));
        }
        api::calcifer::Status::Completed => {}
    }

    let raw_text = crate::vlm::extract_qwen_result_text(route_run.result.as_ref())
        .or_else(|| route_run.text.first().map(|t| t.text.clone()))
        .unwrap_or_default();
    let cleaned = crate::vlm::strip_think_blocks(&raw_text);
    let plan = crate::router::validate_and_finalize_plan(
        &cleaned,
        Some(crate::vlm::default_qwen4_checkpoint().to_owned()),
        &prepared.input,
        &prepared.candidates,
        &prepared.catalog,
        &prepared.full_tools,
    )?;

    save_bound_auto_plan(api, ask.project.as_deref(), key, req_digest, &plan).await?;
    let note = apply_auto_plan_to_request(ask, &plan);
    let as_new = onto_routing_machine(api, key, ask).await?;
    Ok(AutoStep::Routed(plan, note, as_new))
}

/// The routing run recorded for the auto request under `key`, if it was sent.
async fn routing_run(api: &Arc<Api>, project: Option<&str>, key: &str) -> Result<Option<crate::store::RunRow>, Error> {
    let key = auto_route_run_key(key);
    let recorded = match project {
        Some(project) => api.projects.store(api, project).await?.recorded(&key).map_err(store)?,
        None => api.calcifer.maintenance_store().recorded(&key).map_err(store)?,
    };
    Ok(recorded.map(|(row, _)| row))
}

/// Sends the tool a routed request chose to the machine its routing run rented for both: one request rents once. Answers what it
/// had asked for; none when nothing was rented for it, or that machine is gone, and the tool is placed as asked.
async fn onto_routing_machine(api: &Arc<Api>, key: &str, ask: &mut RunRequest) -> Result<Option<AsNew>, Error> {
    let [On::New(_)] = ask.on.as_slice() else { return Ok(None) };
    let Some(run) = routing_run(api, ask.project.as_deref(), key).await? else { return Ok(None) };
    // One whose rental was lost went on wherever it finished soonest (`any`), on a machine nobody rented for this.
    let rented = run.wants.starts_with("new:");
    let Some(machine) = run.machine.filter(|name| rented && api.machines.gone(name).is_none()) else { return Ok(None) };
    let on = std::mem::replace(&mut ask.on, vec![On::Machine(machine)]);
    // It was rented with them, and a run on a machine takes all it can use.
    Ok(Some(AsNew { on, gpus: ask.gpus.take() }))
}

/// The files a submission's call is given, with their hashes: not a folder's manifest or its members, nor local code's own.
fn given(submit: &SubmitRun) -> Vec<(PathBuf, String)> {
    let staged = |digest: &str| submit.inputs.iter().find(|input| input.digest.to_string() == digest).map(|input| input.path.clone());
    let files = submit.spec.inputs.iter().filter(|input| input.media_type != api::tree::MEDIA);
    files.filter_map(|input| Some((staged(&input.digest)?, input.digest.clone()))).collect()
}

/// What a run was asked, from the spec it was sent: its payload, the models and LoRAs it chose as `input`'s `models` takes them,
/// and its seed. None for what no one asked with a payload.
/// One made in several goes was asked for all of them (`prompt`), not for the one it was last sent.
pub(crate) fn asked(row: &crate::store::RunRow, prompt: &Prompt) -> Option<api::calcifer::RunAsked> {
    let mut input: serde_json::Map<String, serde_json::Value> = match &prompt.goes {
        Some(goes) => goes.asked().clone(),
        None => serde_json::from_str(row.spec.payload.as_ref()?.get()).ok()?,
    };
    let seed = input.get("seed").and_then(serde_json::Value::as_i64);
    let reference = |source: &str, model: &str, manifest: &str, release: &str| match (source, manifest, release) {
        (source, ..) if !source.is_empty() => source.to_owned(),
        (_, manifest, _) if !manifest.is_empty() => format!("{model}@{manifest}"),
        (_, _, release) if !release.is_empty() => format!("{model}@{release}"),
        _ => model.to_owned(),
    };
    // A run sent before the weight was named `strength` (xs-282) kept it as `scale`: what it was asked stays what it says.
    let models = row.spec.models.iter().map(|choice| {
        let mut lora: Vec<_> = (choice.adapters.iter())
            .map(|a| serde_json::json!({"ref": reference(&a.source, &a.model, &a.manifest, &a.release), "strength": a.retired_scale.as_deref().unwrap_or(&a.strength).parse::<f64>().unwrap_or(1.0)}))
            .collect();
        let mut chosen = serde_json::json!({});
        // A LoRA slot's own model is asked for as its LoRA, or its strength would be lost.
        if let Some(strength) = &choice.strength {
            lora.push(serde_json::json!({"ref": reference(&choice.source, &choice.model, &choice.manifest, &choice.release), "strength": strength.parse::<f64>().unwrap_or(1.0)}));
        }
        if !lora.is_empty() {
            chosen["lora"] = lora.into();
        }
        if choice.strength.is_none() && (!choice.model.is_empty() || !choice.source.is_empty()) {
            chosen["ref"] = reference(&choice.source, &choice.model, &choice.manifest, &choice.release).into();
        }
        (choice.parameter.clone(), chosen)
    });
    let models: serde_json::Map<_, _> = models.collect();
    if !models.is_empty() {
        input.insert("models".into(), models.into());
    }
    Some(api::calcifer::RunAsked { target: row.target.clone(), input, seed, prompt: Default::default() })
}

/// The ask's identity: what it asks, whatever price it was quoted since.
pub(crate) fn digest(ask: &RunRequest) -> String {
    let asked = RunRequest { agreed: None, ..ask.clone() };
    format!("sha256:{}", hex::encode(Sha256::digest(serde_json::to_vec(&asked).expect("serializes"))))
}

/// What a call's record keeps of its prompt beside its input, as its job.
#[derive(Default, serde::Serialize, serde::Deserialize)]
pub(crate) struct Prompt {
    #[serde(flatten)]
    pub(crate) unwritten: Option<Unwritten>,
    #[serde(default)]
    pub(crate) asked: api::calcifer::AskedPrompt,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) goes: Option<Box<api::calcifer::goes::Goes>>,
}

impl Prompt {
    /// The job that keeps it; none when there's nothing to keep.
    pub(crate) fn job(&self) -> Option<Vec<u8>> {
        (self.unwritten.is_some() || !self.asked.is_empty() || self.goes.is_some()).then(|| serde_json::to_vec(self).expect("serializes"))
    }
}

/// A run's prompt still to be rewritten: its driver has it done before it sends the run (cl-1578).
#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct Unwritten {
    pub(crate) rewriting: crate::enhance::Rewriting,
    /// The field of the run's payload the prompt is in.
    field: String,
    /// Target package name for resolving the callable/prompt_spec on Stage 3 binding (`cl-1851`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    package: String,
    /// Target entrypoint name (`cl-1851`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    entrypoint: String,
    /// User-explicit fields captured before derived seeds/normalization/defaults so inferred
    /// parameters can never override user-set values (`xs-291`).
    #[serde(default, skip_serializing_if = "std::collections::BTreeSet::is_empty")]
    explicit_fields: std::collections::BTreeSet<String>,
    /// Normalized entrypoint manifest persisted for non-builtin (e.g. third-party `.wasm`)
    /// packages so Stage 3 binding applies identically without `api::builtins::find` (`cl-1851`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    callable_doc: Option<serde_json::Value>,
    /// The models chosen for one value of a setting that this rewrite chooses.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) chosen: Vec<::api::choices::OnlyFor>,
}

/// Output of applying an enhanced [`crate::enhance::EnhancedResult`] onto a queued run (`cl-1851`).
pub(crate) struct AppliedPlan {
    pub(crate) payload: v1::Json,
    pub(crate) inputs: Option<Vec<v1::InputFile>>,
    pub(crate) typed: std::collections::BTreeMap<String, String>,
    pub(crate) applied_params: std::collections::BTreeMap<String, serde_json::Value>,
    pub(crate) selected_references: Vec<String>,
    pub(crate) omitted_references: Vec<String>,
}

/// Said where a rewrite came that its run can't take, as it has none of the references its tool needs.
pub(crate) const UNFIT: &str = "The rewrite doesn't fit its run, so the prompt goes as you wrote it.";

impl AppliedPlan {
    /// What its run says of the rewrite `made`.
    pub(crate) fn said(&self, made: &crate::enhance::EnhancedResult) -> String {
        let mut said = format!("Prompt enhanced by {} ({}).", made.rewriter_label, made.rewriter);
        if !self.applied_params.is_empty() {
            let summary: Vec<String> = self.applied_params.iter().map(|(k, v)| format!("{k}={v}")).collect();
            said = format!("{said} Inferred params: {}.", summary.join(", "));
        }
        if !self.selected_references.is_empty() || !self.omitted_references.is_empty() {
            let used = if self.selected_references.is_empty() { "none".to_owned() } else { self.selected_references.join(", ") };
            said = format!("{said} Refs: {used}");
            if !self.omitted_references.is_empty() {
                said = format!("{said} (skipped: {})", self.omitted_references.join(", "));
            }
            said.push('.');
        }
        said
    }

    /// Kept in `asked`, the run's record of its prompt: the payload it's sent with, and its files where they changed.
    pub(crate) fn told_in(self, asked: &mut api::calcifer::AskedPrompt) -> (v1::Json, Option<Vec<v1::InputFile>>) {
        asked.typed = self.typed;
        asked.inferred_params = self.applied_params;
        asked.selected_references = self.selected_references;
        asked.omitted_references = self.omitted_references;
        (self.payload, self.inputs)
    }
}

impl Unwritten {
    /// Applies `made` onto `run` through the Stage 3 deterministic binder when a semantic
    /// `PromptBundle` is present (pruning omitted references, expanding semantic tags to native
    /// model labels, filtering `spec.inputs`, and enforcing `xs-291` user-locked params).
    pub(crate) fn apply_plan(
        &self,
        run: &crate::store::RunRow,
        made: &crate::enhance::EnhancedResult,
    ) -> Option<AppliedPlan> {
        self.apply_plan_spec(&run.spec, made)
    }

    fn apply_plan_spec(
        &self,
        spec: &v1::RunSpec,
        made: &crate::enhance::EnhancedResult,
    ) -> Option<AppliedPlan> {
        let typed: serde_json::Map<String, serde_json::Value> =
            serde_json::from_str(spec.payload.as_ref()?.get()).ok()?;
        let mut sent = typed.clone();

        if let Some(bundle) = self.rewriting.bundle.as_ref() {
            let callable: ::api::interface::Callable = ::api::builtins::find(&self.package)
                .and_then(|builtin| {
                    builtin
                        .interface()
                        .callables
                        .into_iter()
                        .find(|c| c.name == self.entrypoint)
                })
                .or_else(|| {
                    self.callable_doc
                        .as_ref()
                        .and_then(|raw| ::api::interface::normalized_function(raw).ok())
                        .and_then(|norm| serde_json::from_value(norm.into_owned()).ok())
                })
                .unwrap_or_else(|| {
                    serde_json::from_value(serde_json::json!({ "name": self.entrypoint }))
                        .expect("minimal callable deserializes")
                });
            let prompt_spec = callable
                .request
                .fields
                .iter()
                .find(|f| f.name == self.field)
                .and_then(|f| match f.ty.plain() {
                    ::api::interface::Type::Prompt(spec) => Some(spec),
                    _ => None,
                });
            let has_selection =
                !made.selected_references.is_empty() || !made.omitted_references.is_empty();
            let plan_refs = has_selection.then(|| {
                made.selected_references
                    .iter()
                    .map(|id| ::api::invocation_plan::SelectedRef::new(id.clone()))
                    .collect()
            });
            let form = match ::api::builtins::find(&self.package) {
                Some(_) => crate::project::binder::prompt_form_for_package(&self.package),
                None => match bundle.prompt_form {
                    ::api::invocation_plan::PromptFormKind::Json => {
                        ::api::invocation_plan::PromptForm::Json { keys: &[], with_media: &[] }
                    }
                    ::api::invocation_plan::PromptFormKind::H3Sections => {
                        ::api::invocation_plan::PromptForm::H3Sections
                    }
                    ::api::invocation_plan::PromptFormKind::Words => {
                        ::api::invocation_plan::PromptForm::Words
                    }
                },
            };
            let plan = ::api::invocation_plan::InvocationPlan {
                workflow: None,
                references: plan_refs,
                params: made.params.clone(),
                prompt: ::api::invocation_plan::PromptBody::from_wire_str(&made.prompt, form),
            };
            let bound = ::needs::bind_invocation_plan(
                bundle,
                plan,
                &callable,
                prompt_spec,
                &typed,
                true,
            );
            // Never apply a rewrite that dropped below the tool's required reference minimum
            // (e.g. `minimax-h3/edit` character_swap / head_swap / motion_transfer — explicit or
            // inferred by Qwen-4 — or `orbit`).
            let min_refs =
                ::api::invocation_plan::effective_min_references(bundle, &bound.applied_params)
                    .or_else(|| {
                        ::api::invocation_plan::effective_min_references(bundle, &made.params)
                    });
            let inferred_requires_ref = bundle.edit_mode.is_none()
                && bound
                    .applied_params
                    .get("edit")
                    .or_else(|| made.params.get("edit"))
                    .and_then(serde_json::Value::as_str)
                    .is_some_and(|m| ::api::invocation_plan::edit_mode_requires_reference(Some(m)));
            if let Some(min) = min_refs
                && (bundle.selectable_asset_ids().len() >= min || inferred_requires_ref)
                && bound.references.len() < min
            {
                return None;
            }
            if !crate::enhance::apply_enhanced_prompt_to_payload(
                &self.field,
                &mut sent,
                &bound.prompt_text,
            ) {
                return None;
            }
            if let Some(serde_json::Value::Object(obj)) = sent.get_mut(&self.field)
                && (obj.contains_key("references")
                    || bundle.available_assets.iter().any(|a| a.is_selectable_reference()))
            {
                obj.insert(
                    "references".into(),
                    serde_json::Value::Array(bound.references.clone()),
                );
            }
            let mut applied_params = std::collections::BTreeMap::new();
            for (k, v) in bound.applied_params {
                if !self.explicit_fields.contains(&k) {
                    sent.insert(k.clone(), v.clone());
                    applied_params.insert(k, v);
                }
            }
            let ref_prefix = format!("{}.references.", self.field);
            let existing_ref_digests: Vec<&str> = {
                let mut existing: Vec<&v1::InputFile> = spec
                    .inputs
                    .iter()
                    .filter(|i| i.field.starts_with(&ref_prefix))
                    .collect();
                existing.sort_by_key(|i| i.order);
                existing.into_iter().map(|i| i.digest.as_str()).collect()
            };
            let next_ref_digests: Vec<&str> = bound
                .references
                .iter()
                .filter_map(|r| r.get("file").and_then(serde_json::Value::as_str))
                .collect();
            let inputs = if !existing_ref_digests.is_empty()
                && (!bound.omitted_ids.is_empty() || existing_ref_digests != next_ref_digests)
            {
                let by_digest: std::collections::HashMap<&str, &v1::InputFile> = spec
                    .inputs
                    .iter()
                    .map(|i| (i.digest.as_str(), i))
                    .collect();
                let mut next_inputs: Vec<v1::InputFile> = spec
                    .inputs
                    .iter()
                    .filter(|i| !i.field.starts_with(&ref_prefix))
                    .cloned()
                    .collect();
                for (idx, r) in bound.references.iter().enumerate() {
                    let Some(digest) = r.get("file").and_then(serde_json::Value::as_str) else {
                        continue;
                    };
                    if let Some(template) = by_digest.get(digest) {
                        let mut item = (*template).clone();
                        item.field = format!("{ref_prefix}{idx}.file");
                        item.order = idx as u32;
                        next_inputs.push(item);
                    }
                }
                Some(next_inputs)
            } else {
                None
            };
            return Some(AppliedPlan {
                payload: bind::json_object(&sent),
                inputs,
                typed: crate::enhance::typed_words(&typed, &sent),
                applied_params,
                selected_references: bound.selected_ids,
                omitted_references: bound.omitted_ids,
            });
        }

        if !crate::enhance::apply_enhanced_prompt_to_payload(&self.field, &mut sent, &made.prompt) {
            return None;
        }
        let applied_params = crate::enhance::apply_inferred_params_to_payload(
            None,
            &mut sent,
            &made.params,
            &self.rewriting.inferable_params,
            &self.explicit_fields,
        );
        Some(AppliedPlan {
            payload: bind::json_object(&sent),
            inputs: None,
            typed: crate::enhance::typed_words(&typed, &sent),
            applied_params,
            selected_references: made.selected_references.clone(),
            omitted_references: made.omitted_references.clone(),
        })
    }

    /// Holds the pictures its rewriter reads where the rewrite's run finds them, from the run's own inputs in `given`: `cozy run` may have
    /// read them from their paths, or their upload be gone since (cl-1496).
    pub(crate) async fn hold_pictures(&self, api: &Arc<Api>, project: Option<&str>, given: std::path::PathBuf) {
        let pictures: Vec<::api::ids::Digest> = self.rewriting.input.get("images").and_then(serde_json::Value::as_array).into_iter().flatten()
            .filter_map(|picture| picture.as_str()?.parse().ok()).collect();
        if pictures.is_empty() {
            return;
        }
        let (api, project) = (api.clone(), project.map(str::to_owned));
        let scope_root = crate::private_io::current().map(|scope| scope.storage.view_root);
        let _ = tokio::task::spawn_blocking(move || {
            for digest in pictures {
                let already_held = match scope_root.as_deref() {
                    Some(root) => files::held_for(root, &digest).is_some(),
                    None => files::held(&digest).is_some(),
                };
                if already_held {
                    continue;
                }
                if let Ok(bytes) = std::fs::read(given.join(hex::encode(digest.bytes()))) {
                    let _ = match project.as_deref() {
                        Some(project) => files::hold_in(&api, project, &bytes),
                        None => files::hold(&bytes),
                    };
                }
            }
        })
        .await;
    }
}

/// Preserves the prior run's prompt metadata when retrying a direct run via `request_again`.
/// Always keeps `asked.rewriter` intact unless `ask.no_enhance` explicitly opts out (matching
/// pre-`cl-1844` `submit.prompt = asked` semantics even when `project/mod.rs` supplies a
/// deferred `ask.rewriter = Some("qwen4")` for a run canceled before its rewrite).
fn merge_asked_prompt(
    submit: &mut SubmitRun,
    asked: api::calcifer::AskedPrompt,
    ask: &RunRequest,
) {
    if !asked.typed.is_empty() {
        submit.prompt.typed = asked.typed;
    }
    if !ask.no_enhance {
        submit.prompt.rewriter = asked.rewriter;
    }
    submit.prompt.inferred_params = asked.inferred_params;
    submit.prompt.selected_references = asked.selected_references;
    submit.prompt.omitted_references = asked.omitted_references;
}

/// The pictures that a rewriter reads of `remote`, files that lie on a machine: they are brought here, where `Unwritten::hold_pictures` finds them.
async fn hold_remote_pictures(api: &Arc<Api>, project: Option<&str>, rewriting: &crate::enhance::Rewriting, remote: &[(String, crate::artifacts::ResolvedArtifact)]) -> Result<(), Error> {
    let read = rewriting.input.get("images").and_then(serde_json::Value::as_array).into_iter().flatten().filter_map(serde_json::Value::as_str);
    for digest in read {
        let Some((_, picture)) = remote.iter().find(|(_, picture)| picture.digest.to_string() == digest) else { continue };
        let path = api.calcifer.fetch_remote_artifact(api, picture, project).await?;
        let (api, project) = (api.clone(), project.map(str::to_owned));
        tokio::task::spawn_blocking(move || {
            let bytes = std::fs::read(&path).map_err(|e| Error::internal("remote_picture", e.to_string()))?;
            match project.as_deref() {
                Some(project) => files::hold_in(&api, project, &bytes),
                None => files::hold(&bytes),
            }
        })
        .await
        .map_err(|e| Error::internal("remote_picture", e.to_string()))??;
    }
    Ok(())
}

/// Expands `explicit_fields` so any declared alias lock also locks its canonical field name when
/// persisted into `Unwritten` without a live `Callable`.
fn canonicalize_explicit_fields(
    callable: &Callable,
    explicit_fields: &std::collections::BTreeSet<String>,
) -> std::collections::BTreeSet<String> {
    let mut locked = explicit_fields.clone();
    for field in &callable.request.fields {
        if ::api::param_inference::is_param_locked(callable, &field.name, explicit_fields) {
            locked.insert(field.name.clone());
        }
    }
    locked
}

enum Prepared {
    /// The submission, what binding it said, its machines' offers where they were asked, for each copy quoted, and its prompt to rewrite.
    Run { submit: SubmitRun, notes: Vec<Note>, offers: Vec<Vec<crate::placement::Offer>>, unwritten: Option<Unwritten> },
    /// Local code's install, still running.
    Install(api::calcifer::Run),
}

/// What a client following `run` before its ask goes again is told, when it is its machine's update to this cozy's minor or the open RC.
async fn updating(api: &Arc<Api>, run: &api::calcifer::Run, _project: bool) -> Option<Note> {
    let machine = run.machine.as_deref().filter(|_| run.kind == RunKind::Update)?;
    let key = api.calcifer.store().key(run.id.as_str()).ok().flatten();
    let message = match key.as_deref() {
        Some(key) if key.starts_with(crate::rc::BOOT_MOVE) || key.starts_with(crate::rc::MOVE) => {
            if run.target.is_empty() {
                format!("Updating {machine} to the open RC {} first.", crate::rc::open())
            } else {
                format!("Updating {machine} to {} first.", run.target)
            }
        }
        _ => format!("Updating {machine} to cozy {} first.", ::api::RELEASE),
    };
    Some(Note { level: NoteLevel::Info, message })
}

/// What a prepared ask is for.
#[derive(Clone, Copy, PartialEq)]
enum For {
    Run,
    /// A `new` run's price: nothing installs.
    Quote,
    /// Its machines' estimates, for this many copies sent at once: every machine it may go to is asked, and nothing installs.
    Estimate(u32),
}

async fn project_access(api: &Api, project: Option<&str>) -> Result<Option<crate::project::vault::Read>, Error> {
    match project {
        Some(named) => crate::project::vault::admit_project(api, named).await.map(Some),
        None => Ok(None),
    }
}

/// Resolves and binds `ask` into the submission Calcifer records, on the machine of its set that would finish it soonest (cl-816).
async fn prepare(api: &Arc<Api>, key: &str, ask: &RunRequest, purpose: For) -> Result<Prepared, Error> {
    let scope = match ask.project.as_deref() {
        Some(project) => {
            let root = crate::project::named(api, project)?;
            crate::private_io::of_output(&crate::project::landing(&root))?
        },
        None => None,
    };
    crate::private_io::context(scope, Box::pin(prepare_scoped(api, key, ask, purpose))).await
}

async fn prepare_scoped(api: &Arc<Api>, key: &str, ask: &RunRequest, purpose: For) -> Result<Prepared, Error> {
    // Resolved first on the first of its set; all placement flows through `placement::candidates`.
    let opened = match ask.project.as_deref() {
        Some(named) => {
            let store = api.projects.store(api, named).await?;
            store.admit_new_work().map_err(|error| refused(error.into()))?;
            Some(store)
        }
        None => None,
    };
    api::calcifer::machine_set(&ask.on)?;
    // Validate `--rewriter` upfront for `For::Quote`, `For::Estimate`, and `For::Run` alike so
    // an invalid rewriter flag refuses before placement, quoting, or rental provisioning (`cl-1496`).
    let direct_enhancer_mode =
        resolve_direct_run_enhancer_mode(ask, api.machines.prompt_enhancer())?;
    let candidates = crate::placement::candidates(
        api,
        &crate::placement::Work::named(ask.project.as_deref(), &ask.on),
    )?;
    // A person's run says it, not what Cozy asks a model for itself (`submit_internal_run`).
    let ended = opened.as_ref().filter(|_| purpose == For::Run && ask.on.is_empty() && !key.starts_with(crate::vlm::OWN_KEY)).and_then(|store| store.machines_ended());
    drop(opened);
    let set = candidates.machines;
    let (encrypted, placement_warnings) = (candidates.encrypted, candidates.warnings);
    let mut on = set.first().cloned().unwrap_or_else(|| default_on(api));
    validate_provisioning_gpus(&on, ask.gpus, ask.warm.is_some())?;
    // A machine on an older minor this computer may move is updated first, which the client follows, then asks again (cl-1069). Before
    // anything is resolved there, local code's install too. Of several, placement does this for each.
    if let (On::Machine(machine), For::Run, 1) = (&on, purpose, set.len()) {
        // Not known yet: its driver asks again before it sends.
        match api.machines.current(&machine).await {
            Ok(Before::Update(update)) => return Ok(Prepared::Install(update)),
            // Nothing published it may move to (cl-1254): refused here, in that line.
            Err(e) if crate::machines::Machines::unpublished(&e) => return Err(e),
            _ => {}
        }
    }
    // Local code installs as it resolves. A package answers for itself first: one named without a
    // function lists its functions on an OS that runs no models here.
    if ask.code.is_some() {
        api::calcifer::local_usable(&on.to_string())?;
        // Refused before that install, not after it.
        project_of(api, ask)?;
    }
    let hub = hub(api, &ask.hub);
    // Given something to run with, a package of one function runs it; given nothing, it is listed.
    let given = !ask.terms.is_empty() || ask.input.is_some() || ask.input_text.is_some() || !ask.files.is_empty() || ask.warm.is_some();
    // A run resolves on its machine; a quote or an estimate only reads, installing, starting, moving or updating nothing (cl-1115).
    let resolved = match purpose {
        For::Run => Box::pin(target::resolve(api, &hub, &ask.target, ask.code.as_ref(), &on, given)).await?,
        For::Quote | For::Estimate(_) => Box::pin(target::foreseen(api, &hub, &ask.target, ask.code.as_ref(), &on)).await?,
    };
    let (package, function, interface, release, summary, has_wasm, card_doc) = {
        let Resolved::Release { package, function, card, wasm, .. } = &resolved;
        (
            package.as_str(),
            function.as_deref(),
            &card.interface,
            Some(card.release.as_str()),
            card.summary(),
            wasm.is_some() || card.has_wasm_artifact(),
            card.interface_document(),
        )
    };
    // A model named alone: its words say which function.
    let worded = match function.or(target::only_function(interface)) {
        None if given => words::asked(interface, ask, direct_enhancer_mode == ::api::canonical_prompt::EnhancerMode::Off)?,
        _ => None,
    };
    let ask = worded.as_ref().map_or(ask, |(_, ask)| ask);
    // Refused or listed before anything starts or installs.
    let Some(function) = function.or(target::only_function(interface).filter(|_| given)).or(worded.as_ref().map(|(function, _)| function.as_str())) else {
        let release = match &resolved {
            Resolved::Release { release: Some(release), .. } => Some(release.as_str()),
            _ => None,
        };
        return Err(unnamed(package, release, interface, ask));
    };
    let callable = callable(package, interface, function)?;
    if !ask.recipes && interface.runs_recipes(callable) {
        return Err(recipes(package, interface));
    }
    if set.len() == 1 {
        api::calcifer::local_usable(&on.to_string())?;
    }
    let (gpu, needs_gpu) = (interface.gpu(callable), interface.needs_gpu(callable));
    let named = format!("{package}/{}", callable.name);
    // Refuse unservable non-`.wasm` packages (retired/unmigrated `_/*` Hub cards removed from
    // `cozy-model-catalog` and unimplemented native LLMs) BEFORE staging install cards, quoting,
    // placement, or provisioning a rental! Host-owned `quantize` recipes and valid
    // renamed native Strassen packages remain allowed.
    if ask.code.is_none() {
        check_native_servable(package, &named, card_doc, has_wasm, interface.runs_recipes(callable))?;
    }
    let staged_card: Option<(String, Vec<StagedInput>)> = match &resolved {
        Resolved::Release { wasm: Some(installed), .. } if purpose == For::Run => {
            Some(installed.stage_card()?)
        }
        _ => None,
    };
    let code = {
        let Resolved::Release { package, card, .. } = &resolved;
        let card_ref = staged_card.as_ref().map(|(digest, _)| digest.as_str());
        let extra_files: &[StagedInput] = staged_card
            .as_ref()
            .map_or(&[], |(_, files)| files.as_slice());
        Code {
            package,
            interface: &card.interface,
            summary: card.summary(),
            release: Some(&card.release),
            source: spec::Source::Release(
                Some(&card.release),
                card.digest().unwrap_or_default(),
                card_ref,
            ),
            files: extra_files,
            on: on.clone(),
        }
    };
    let (mut submit, mut notes, remote_inputs, explicit_fields, raw_prompt_text) = Box::pin(call(api, code, callable, ask, key, &hub)).await?;
    if let (Some(_), Some(named)) = (&ended, ask.project.as_deref()) {
        api.projects.store(api, named).await?.machines_ended_said();
    }
    // Its project's choice of machines was passed over: its record says so too.
    submit.warnings.extend(placement_warnings.iter().map(|said| ::api::calcifer::Warning { code: "machine_passed_over".into(), message: said.clone() }));
    for warning in placement_warnings.into_iter().chain(ended) {
        notes.push(Note { level: NoteLevel::Warning, message: warning });
    }
    let preferred_machines: Vec<String> = remote_inputs
        .iter()
        .filter_map(|(_, resolved)| resolved.machine.clone())
        .collect();
    // The price its renter agreed to (`POST /v1/run-quotes`), which a `new` run is admitted on: dropped here since cl-716 B, so every
    // new rental was refused `quote_unagreed` (cl-1066).
    submit.agreed = ask.agreed.clone();
    // Longer than its model makes in one go: it's placed, quoted and sent as its first, and its driver writes the others (cl-1580).
    let mut whole = submit.spec.payload.as_ref().and_then(|payload| serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(payload.get()).ok());
    if let Some(whole) = whole.as_mut().filter(|whole| goes::picks_up(callable, whole)) {
        goes::heard_on_in(&api.calcifer, submit.project.as_deref(), callable, whole);
        submit.spec.payload = Some(bind::json_object(whole));
    }
    if let Some(goes) = whole.and_then(|whole| goes::of(callable, &whole, &submit.spec.inputs, false)) {
        if ask.project.is_none() && purpose == For::Run {
            let said = format!("{named} makes this in {} segments, each kept in a project as it's done. Run it in one.", goes.count());
            return Err(Error::new(Kind::Usage, "project_needed", said).next("cozy new <directory>"));
        }
        let (payload, files, _) = goes.go(false);
        (submit.spec.payload, submit.spec.inputs) = (Some(bind::json_object(&payload)), files);
        submit.goes = Some(Box::new(goes));
    }
    let several = submit.goes.as_ref().map_or(1, |goes| goes.count() as u32);
    // `--rewriter`, `--no-enhance` and Settings (`calcifer.prompt_enhancer`) hold for a direct run too (cl-1496), never for a quote, an estimate,
    // a warm set, a quantization or a plain call that names no rewriter.
    if purpose == For::Run && ask.warm.is_none() && crate::project::binder::primary_prompt_field(callable).is_some() {
        submit.prompt.rewriter = match ask.rewriter.is_some() || ask.no_enhance {
            true => Some(direct_enhancer_mode.to_string()),
            false => ask.plain.then(|| "off".into()),
        };
    }
    let bound_for_rewrite = submit.spec.payload.as_ref().and_then(|p| serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(p.get()).ok());
    let media_kinds: std::collections::HashMap<&str, &str> = submit
        .spec
        .inputs
        .iter()
        .filter_map(|inp| {
            let kind = inp.media_type.split('/').next()?;
            matches!(kind, "image" | "video" | "audio").then_some((inp.digest.as_str(), kind))
        })
        .collect();
    let pending_rewrite = if purpose == For::Run
        && ask.warm.is_none()
        && !ask.recipes
        && (!ask.plain || ask.rewriter.is_some())
        && !interface.runs_recipes(callable)
        && (ask.rewriter.is_some() || crate::enhance::rewrites(package, interface, callable))
        && let Some(field) = crate::project::binder::primary_prompt_field(callable)
        && let Some(bound_payload) = bound_for_rewrite.as_ref()
        && let Some((bundle, canonical)) = crate::enhance::compile_bound_bundle(
            package,
            callable,
            bound_payload,
            raw_prompt_text.as_deref(),
            &explicit_fields,
            &media_kinds,
        )
    {
        let prompt = crate::enhance::PromptFor {
            package,
            entrypoint: &callable.name,
            model_target: &named,
            callable,
            interface: Some(interface),
            made: &direct_run_made_models(&submit.spec.models),
            canonical: &canonical,
            bundle: Some(&bundle),
            pinned_references: &[],
            explicit_inputs: bound_payload,
            explicit_fields: Some(&explicit_fields),
            mode: direct_enhancer_mode,
        };
        prompt.rewriting().map(|rewriting| Unwritten {
            rewriting,
            field: field.to_owned(),
            package: package.to_owned(),
            entrypoint: callable.name.clone(),
            explicit_fields: canonicalize_explicit_fields(callable, &explicit_fields),
            callable_doc: ::api::builtins::find(package)
                .is_none()
                .then(|| {
                    ::api::interface::entrypoint(card_doc, &callable.name)
                        .and_then(|entry| ::api::interface::normalized_function(entry).ok())
                        .map(|norm| norm.into_owned())
                })
                .flatten(),
            chosen: vec![],
        })
    } else {
        None
    };
    // What was chosen for one kind of request alone: said now if this is another, or by the rewrite that chooses the kind. An estimate has no
    // rewrite, and says nothing of a kind that nobody set.
    let chosen = ::api::choices::only_for(callable, submit.spec.models.iter().map(|choice| choice.parameter.as_str()));
    let (open, known): (Vec<_>, Vec<_>) = chosen.into_iter().partition(|choice| {
        pending_rewrite.as_ref().is_some_and(|pending| pending.rewriting.inferable_params.iter().any(|open| open.name == choice.setting))
            || purpose != For::Run && !::api::param_inference::is_param_locked(callable, &choice.setting, &explicit_fields)
    });
    if let Some(sent) = bound_for_rewrite.as_ref().filter(|_| ask.warm.is_none()) {
        notes.extend(known.iter().filter_map(|choice| choice.unused(sent)).map(|message| Note { level: NoteLevel::Warning, message }));
    }
    // Placed by its machines' quotes, the payload bound: a published release among several, and every machine when asked for them.
    let input: Option<serde_json::Value> = submit.spec.payload.as_ref().and_then(|payload| serde_json::from_str(payload.get()).ok());
    // What its package won't do is said before a machine is asked, a rental priced or anything downloaded (cr-760).
    if ask.code.is_none()
        && let Some(refused) = input.as_ref().and_then(|request| crate::placement::request_refused(package, &callable.name, &submit.spec.attention_kernel, request, &submit.spec.inputs))
    {
        return Err(Error::new(Kind::Validation, "invalid_request", refused.message));
    }
    // Its size and cost as its function's estimate reads the payload (cl-1286): its own variables, else the guess.
    let cost = match input.as_ref() {
        Some(inp) => {
            let req_schema = callable.request.clone();
            let estimate = callable.estimate.clone();
            let (inp, files) = (inp.clone(), submit.inputs.clone());
            tokio::task::spawn_blocking(move || {
                let shape = |digest: &str| crate::project::shape_of(&files.iter().find(|file| file.digest.to_string() == digest)?.path);
                std::sync::Arc::new(::needs::Cost::declared(&req_schema, &estimate, &inp, &::needs::pictures(&inp, &shape)))
            })
                .await
                .ok()
        }
        None => None,
    };
    // Existing machines always schedule multi-GPU width automatically (`0`); `ask.gpus` only
    // selects the rental's size (`--on new:<card> --gpus N`).
    let gpus = 0;
    let (estimates, count) = match purpose {
        For::Estimate(count) => (true, count),
        _ => (false, 1),
    };
    let mut offers = vec![];
    // Placed among machines here rather than named: one of several.
    let placed = set.len() > 1;
    // One machine is quoted too, for its disk's room (cl-1175): a run whose weights it has no room for never starts to download them.
    let one = purpose == For::Run && matches!(on, On::Machine(_));
    match &resolved {
        Resolved::Release { .. } if set.len() > 1 || estimates || one => {
            let (mut chosen, offered, said, weighed) = crate::project::run_on(api, &set, !ask.on.is_empty(), &hub, &resolved.package(), &callable.name, input.as_ref(), &submit.spec.models, cost, several, gpus, needs_gpu, encrypted.then_some(&submit.spec.inputs[..]), ask.priority, count, !estimates, &preferred_machines).await;
            // Why a machine quoted nothing is an estimate's answer; a run goes to the one that finishes soonest, and says nothing of the others.
            if estimates {
                notes.extend(said.into_iter().map(|message| Note { level: NoteLevel::Info, message }));
            }
            if ask.ahead {
                // Speculative prompt enhancements (`cl-1855`): prefer an idle ready machine that
                // already holds the model (`fetch_bytes == 0`); otherwise queue onto the busy
                // ready machine with the shortest ETA that already holds the model.
                if set.len() > 1
                    && weighed
                    && let Some(first_offers) = offered.first()
                {
                    let now = crate::store::now_ms();
                    let ready_local: Vec<crate::placement::Offer> = first_offers
                        .iter()
                        .filter(|offer| offer.fits && offer.fetch_bytes == 0)
                        .cloned()
                        .collect();
                    let idle_local: Vec<crate::placement::Offer> = ready_local
                        .iter()
                        .filter(|offer| matches!(&offer.machine, On::Machine(name) if api.machines.idle(name)))
                        .cloned()
                        .collect();
                    let preferred = if !idle_local.is_empty() {
                        crate::placement::soonest(&idle_local, now)
                    } else {
                        crate::placement::soonest(&ready_local, now)
                    };
                    if let Some(offer) = preferred {
                        chosen = Ok((offer.machine.clone(), None));
                    }
                }
                let why = match &chosen {
                    Ok((goes, _)) => crate::placement::not_ahead(goes, offered.first().and_then(|offers| offers.iter().find(|offer| weighed && offer.machine == *goes))),
                    Err(e) => Some(e.message.clone()),
                };
                if let Some(why) = why {
                    return Err(Error::new(Kind::Unavailable, crate::vlm::DEFERRED, why));
                }
            }
            // None of them can run it (no room for its weights; no GPU, and nothing measured says it runs without one;
            // or fewer GPUs in service than explicitly asked): refused before anything downloads, with the rental its asker may choose instead.
            // So is a run that names its machine: no model runs on a CPU, and it would say so only after its download (cr-760).
            if let Err(e) = &chosen
                && matches!(e.code.as_str(), "machine_disk_full" | "machine_no_gpu" | "machine_gpu_unusable" | api::estimate::INSUFFICIENT_GPUS | api::estimate::MEMORY_SMALL)
                && !estimates
            {
                // A new driver costs nothing, a rental does.
                if e.code == "machine_gpu_unusable" {
                    return Err(e.clone());
                }
                return Err(e.clone().next(format!("cozy run {} … --on new:<card>", ask.target)).next("cozy machine rent"));
            }
            if set.len() > 1 {
                on = match chosen {
                    Ok((chosen, fell_back)) => {
                        // None of those named could take it: where a run naming none goes, which isn't what was asked.
                        notes.extend(fell_back.map(|message| Note { level: NoteLevel::Warning, message }));
                        chosen
                    }
                    // An estimate shows each machine's refusal; a run nothing can take is refused, naming them.
                    Err(_) if estimates => on,
                    Err(e) => return Err(e),
                };
                // Held for a machine on its way that finishes it sooner, it says so (cl-915).
                let now = crate::store::now_ms();
                let waits = offered.first().and_then(|offers| offers.iter().find(|offer| offer.machine == on)).and_then(|offer| offer.waits_for(now));
                notes.extend(waits.map(|message| Note { level: NoteLevel::Info, message: format!("{named}: {message}") }));
                // Gone elsewhere for a disk without room for it, said in a line.
                let roomless = offered.first().and_then(|offers| crate::placement::roomless(offers)).filter(|short| short.machine != on && !estimates);
                notes.extend(roomless.map(|short| Note { level: NoteLevel::Info, message: crate::placement::elsewhere_line(short, &on, "run") }));
            }
            offers = offered;
        }
        _ => {}
    }
    submit.on = on.clone();
    api::calcifer::local_usable(&submit.on.to_string())?;
    if purpose == For::Run && !remote_inputs.is_empty() {
        // What divides a shot into segments gets words alone.
        if let Some(pending) = pending_rewrite.as_ref().filter(|_| submit.goes.is_none()) {
            hold_remote_pictures(api, submit.project.as_deref(), &pending.rewriting, &remote_inputs).await?;
        }
        resolve_remote_inputs_for_target(api, &mut submit, &mut notes, remote_inputs).await?;
    }
    let mut unwritten = None;
    if let Some(pending) = pending_rewrite {
        match submit.goes.as_mut() {
            Some(goes) => goes.divide = true,
            None => {
                notes.push(Note { level: NoteLevel::Info, message: format!("Its prompt is rewritten first ({}).", pending.rewriting.label) });
                unwritten = Some(Unwritten { chosen: open, ..pending });
            }
        }
    }
    // A person is asked here how much Cozy's models may take of their own computer, before anything is sent (cl-1762). Its machine refuses what
    // this counts too little of (`RunSpec::downloads`). Within a budget a run goes on, and says what comes; what Calcifer asks for by itself has
    // its render's word. One that goes to another machine has none, should it come here later.
    if key.starts_with(crate::vlm::OWN_KEY) {
        submit.spec.downloads.clone_from(&ask.downloads);
    } else if ask.warm.is_some() {
        submit.spec.downloads = v1::Allowed::any();
    } else if purpose == For::Run && submit.on.is_local() {
        notes.extend(told_first(api, &hub, &submit, &resolved, &callable.name, unwritten.as_ref().map(|unwritten| &unwritten.rewriting)).await?);
        submit.spec.downloads = if api.machines.models_budget().is_some() { v1::Allowed::any() } else { Default::default() };
    }
    if let Some(goes) = &submit.goes {
        let words = if goes.divide { "Qwen4 divides its description over them first." } else { "Each gets the prompt as it's written." };
        notes.push(Note { level: NoteLevel::Info, message: format!("It's made in {} segments, one after the other, each from the end of the one before. {words}", goes.count()) });
        // Its length and time are the whole shot's (`placement::Job::goes`).
        let offer = offers.first().and_then(|offers| offers.iter().find(|offer| offer.machine == submit.on));
        let ms = offer.and_then(|offer| Some(offer.finish_at_ms? - offer.start_at_ms?));
        notes.extend(ms.map(|ms| Note { level: NoteLevel::Info, message: format!("The whole shot takes {}.", crate::project::fit::takes(&submit.on, ms)) }));
    }
    // A GPU this computer would run it poorly on, said as a render's box says it, never asked (cl-897).
    if submit.on.is_local() && gpu && ask.warm.is_none() {
        let input: serde_json::Map<String, serde_json::Value> = submit.spec.payload.as_ref().and_then(|payload| serde_json::from_str(payload.get()).ok()).unwrap_or_default();
        if let Some(line) = crate::project::fit::here_now(api, &hub, package, release, &callable.name, interface, summary, &input) {
            notes.push(Note { level: NoteLevel::Warning, message: format!("{line} Rent a GPU to run it faster.") });
        }
    }
    // The machine placement chose, likewise.
    if let (On::Machine(machine), For::Run, true) = (&submit.on, purpose, placed)
        && let Ok(Before::Update(update)) = api.machines.current(machine).await
    {
        return Ok(Prepared::Install(update));
    }
    notes.extend(resolved.moved(api, &submit.on));
    Ok(Prepared::Run { submit, notes, offers, unwritten })
}

/// Resolves the effective prompt enhancer mode for a direct `cozy run` request, honoring
/// `--no-enhance` first, then explicit `--rewriter <mode|target>`, then global Settings (`cl-1496`).
pub(crate) fn resolve_direct_run_enhancer_mode(
    ask: &RunRequest,
    global: ::api::canonical_prompt::EnhancerMode,
) -> Result<::api::canonical_prompt::EnhancerMode, Error> {
    if ask.no_enhance {
        return Ok(::api::canonical_prompt::EnhancerMode::Off);
    }
    if let Some(raw) = ask
        .rewriter
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return ::api::canonical_prompt::EnhancerMode::parse_lenient(raw).ok_or_else(|| {
            Error::new(
                Kind::Usage,
                "rewriter_invalid",
                format!(
                    "`--rewriter`: expected \"qwen4\", \"official\", \"native\", \"off\", or a package target \"<org>/<pkg>/<fn>\" (got {raw:?})"
                ),
            )
        });
    }
    Ok(global)
}

/// What `submit` of `function` downloads to this computer, with what rewrites its prompt, where its person is told of it (cl-1762); an error
/// while nobody has said how much Cozy's models may take here.
async fn told_first(api: &Arc<Api>, hub: &str, submit: &SubmitRun, resolved: &Resolved, function: &str, rewriting: Option<&crate::enhance::Rewriting>) -> Result<Option<Note>, Error> {
    if !matches!(resolved, Resolved::Release { .. }) {
        return Ok(None);
    }
    let request: Option<serde_json::Value> = submit.spec.payload.as_ref().and_then(|payload| serde_json::from_str(payload.get()).ok());
    let dir = submit.out.as_deref().unwrap_or(Path::new("."));
    let said = Box::pin(crate::project::downloads_here(api, hub, dir, &resolved.package(), function, request.as_ref(), &submit.spec.models, rewriting)).await?;
    Ok(said.map(|message| Note { level: NoteLevel::Info, message }))
}

/// Converts bound `RunSpec.models` choices into the `{"models": {<slot>: <ref>}}` shape expected
/// by `EnhancerService` for official upsampler slot overrides (`model.expander=...`).
fn direct_run_made_models(
    models: &[v1::ModelChoice],
) -> serde_json::Map<String, serde_json::Value> {
    let mut slot_map = serde_json::Map::new();
    for choice in models {
        let leaf = ::api::model_ref::slot_leaf(&choice.parameter);
        if leaf.is_empty() {
            continue;
        }
        let reference = if !choice.manifest.is_empty() {
            choice.manifest.clone()
        } else if !choice.model.is_empty() {
            let base = if choice.release.is_empty() {
                choice.model.clone()
            } else {
                format!("{}@{}", choice.model, choice.release)
            };
            if choice.components.is_empty() {
                base
            } else {
                format!("{base}:{}", choice.components.join(","))
            }
        } else {
            continue;
        };
        slot_map.insert(leaf.to_owned(), serde_json::Value::String(reference));
    }
    let mut made = serde_json::Map::new();
    if !slot_map.is_empty() {
        made.insert("models".into(), serde_json::Value::Object(slot_map));
    }
    made
}

/// Where a run that names no machine is resolved and described: this computer's, on an OS that runs models itself; on another, a
/// machine this computer has when it has one, else `local`, refused with the way forward. A run itself goes where a render's job would.
pub(crate) fn default_on(api: &Api) -> On {
    let local = On::Machine("local".into());
    if platform::Os::CURRENT.local_inference() {
        return local;
    }
    let machines = api.calcifer.store().live_machines().unwrap_or_default();
    match machines.iter().any(|row| row.kind != MachineKind::Local && row.state != MachineState::Ended) {
        true => On::Any,
        false => local,
    }
}

/// The request's Hub, else Calcifer's.
pub(crate) fn hub(api: &Api, asked: &str) -> String {
    match asked.is_empty() {
        true => api.machines.hubs.default_origin(),
        false => asked.to_owned(),
    }
}

/// What a run calls: a published release, or local code its machine installed.
struct Code<'a> {
    package: &'a str,
    interface: &'a Interface,
    /// What its package does in a line (its card's, or its checkout's), which spells its name (`tool::title`).
    summary: &'a str,
    /// The release its inputs bind against; none for local code.
    release: Option<&'a str>,
    source: spec::Source<'a>,
    /// Files sent with the call (local code's).
    files: &'a [StagedInput],
    /// Where it goes.
    on: On,
}

/// The project `ask` belongs to. A person's run has one, as a commit has a repository; keeping a function warm and `cozy model quantize` are no one's run.
fn project_of(api: &Api, ask: &RunRequest) -> Result<Option<PathBuf>, Error> {
    let project = match ask.project.as_deref() {
        Some(named) => Some(crate::project::named(api, named)?),
        None => None,
    };
    if project.is_none() && ask.warm.is_none() && !ask.recipes {
        return Err(api::calcifer::project::unnamed());
    }
    Ok(project)
}

pub(crate) fn validate_provisioning_gpus(on: &On, gpus: Option<u32>, warm: bool) -> Result<(), Error> {
    if gpus.is_some() && !warm && !matches!(on, On::New(_)) {
        return Err(Error::new(
            Kind::Usage,
            "gpus_requires_new",
            "--gpus only sets the GPU count when renting a new machine with --on new:<card>; multi-GPU execution on existing machines is automatic.",
        )
        .next("cozy machine rent"));
    }
    Ok(())
}

/// Binds the ask's terms to `callable` of `code` (a warm run, its model choices only) into the
/// submission, and what binding said.
async fn call(
    api: &Arc<Api>,
    code: Code<'_>,
    callable: &Callable,
    ask: &RunRequest,
    key: &str,
    hub: &str,
) -> Result<(SubmitRun, Vec<Note>, Vec<(String, crate::artifacts::ResolvedArtifact)>, std::collections::BTreeSet<String>, Option<String>), Error> {
    if let Some(gpus) = ask.gpus {
        api::calcifer::gpu_count(&gpus.to_string()).map_err(|why| Error::new(Kind::Usage, "gpus_invalid", why))?;
        validate_provisioning_gpus(&code.on, Some(gpus), ask.warm.is_some())?;
    }
    if let Some(pin) = &ask.attention_kernel {
        api::calcifer::attention_pin(pin).map_err(|why| Error::new(Kind::Usage, "attention_kernel_invalid", why))?;
    }
    let cache = api.machines.hubs.home().cache_dir();
    let mut notes = vec![];
    let project = project_of(api, ask)?;
    let project_id = match ask.project.as_deref() {
        Some(named) => Some(api.projects.store(api, named).await?.project_id().to_owned()),
        None => None,
    };
    let scope = crate::private_io::current();
    let digests = crate::private_io::cache(scope.as_ref(), cache.join("digests"), "digests")?;
    let clips = crate::private_io::cache(scope.as_ref(), cache.join("clips"), "clips")?;
    let terms = Terms {
        input: ask.input.clone(),
        inputs: ask.terms.clone(),
        input_text: ask.input_text.clone(),
        assets: ask.files.clone(),
        fidelities: ask.fidelities.clone(),
        loras: ask.loras.clone(),
        key: key.to_owned(),
        paths: ask.paths.clone(),
        digests: Some(digests),
        clips: clip::Clips { dir: clips, home: api.machines.hubs.home().clone() },
        project: project.clone().map(|dir| crate::project::Holding::new(api.calcifer.clone(), dir).plain(ask.plain)),
        artifacts: bind::ArtifactResolver::Calcifer {
            calcifer: api.calcifer.clone(),
            project: project_id.clone(),
        },
    };
    for term in &terms.fidelities {
        api::calcifer::fidelity(term).map_err(|why| Error::new(Kind::Usage, "file_fidelity_invalid", why))?;
    }
    let call = spec::Call {
        package: code.package,
        source: code.source,
        callable,
        gpus: ask.gpus.unwrap_or(0),
        lane: ask.lane.clone().unwrap_or_default(),
        attention_kernel: ask.attention_kernel.as_deref().unwrap_or_default(),
        attention_capture: ask.attention_capture.as_deref().unwrap_or_default(),
    };
    let target = format!("{}/{}", code.package, callable.name);
    let (spec, bound, out) = match ask.warm {
        Some(level) => {
            if ask.gpus.is_some() {
                notes.push(Note { level: NoteLevel::Warning, message: "The GPU count only applies to a run, so Cozy ignored it while warming up.".into() });
            }
            let (models, payload) = bind::warm_choices(
                &target, code.release, code.interface, callable, &terms, level == WarmLevel::Gpu, &mut notes,
            )
            .await?;
            (call.warm(level, &models, payload)?, None, None)
        }
        None => {
            let mut bound = bind::bind(&target, code.release, code.summary, code.interface, callable, &terms).await?;
            notes.append(&mut bound.notes);
            notes.extend(bound.cut.iter().map(|cut| Note { level: NoteLevel::Warning, message: cut.clone() }));
            if let Some(warning) = bound.warning(&target) {
                notes.push(Note { level: NoteLevel::Warning, message: warning });
            }
            let out = project.as_deref().map(crate::project::landing);
            (call.spec(&bound)?, Some(bound), out)
        }
    };
    // Even a prepare-only private local-code call needs protected input/journal scope.
    let out = out.or_else(|| project.as_deref().filter(|project| crate::project::vault::encrypted(&crate::project::vault::logical(project))).map(crate::project::landing));
    let remote_inputs: Vec<(String, crate::artifacts::ResolvedArtifact)> = bound
        .as_ref()
        .into_iter()
        .flat_map(|b| &b.files)
        .filter_map(|f| f.remote.clone().map(|r| (f.field.clone(), r)))
        .collect();
    let mut submission = call.submission(code.on, hub, &spec, bound.as_ref(), out);
    if ask.stays {
        submission.stays = vec!["*".into()];
    }
    submission.placed = ask.on.is_empty();
    if let Some(id) = project_id {
        submission.spec.project_scope = Some(id.clone());
        submission.project = Some(id);
        submission.out = project.as_deref().map(crate::project::landing);
    }
    let explicit_fields = bound
        .as_ref()
        .map(|b| b.explicit_fields.clone())
        .unwrap_or_default();
    let raw_prompt_text = bound
        .as_ref()
        .and_then(|b| b.raw_prompt_text.clone());
    submission.inputs.extend(code.files.iter().cloned());
    Ok((submission, notes, remote_inputs, explicit_fields, raw_prompt_text))
}

/// Resolves remote artifact inputs after placement picks `submit.on`:
/// - Same machine with `node_cap::REMOTE_ARTIFACTS_V1` holding the digest -> adds to `submit.held` (zero round-trip).
/// - Different machine or older `v0.1` machine lacking `REMOTE_ARTIFACTS_V1` -> transparently downloads + re-uploads.
async fn resolve_remote_inputs_for_target(
    api: &Arc<Api>,
    submit: &mut SubmitRun,
    notes: &mut Vec<Note>,
    remote_inputs: Vec<(String, crate::artifacts::ResolvedArtifact)>,
) -> Result<(), Error> {
    let project = submit.project.clone();
    for (field, resolved) in remote_inputs {
        let source_machine = resolved.machine.as_deref().unwrap_or_default();
        let mut reused = false;
        let mut lacked_cap = false;
        if let On::Machine(target_name) = &submit.on {
            let link = api
                .calcifer
                .scoped_machine_link(target_name, project.as_deref())
                .await
                .ok();
            let mut target_frame = api.machines.frame(target_name);
            if target_frame.is_none()
                && let Some(link) = &link
            {
                target_frame = link.status().await.ok();
            }
            if crate::artifacts::can_reuse_zero_round_trip(source_machine, target_name, target_frame.as_ref()) {
                if let Some(link) = &link
                    && let Ok(held_bytes) = link.held(&resolved.digest, resolved.length).await
                    && held_bytes >= resolved.length
                {
                    if let Some(lease_id) = &resolved.lease_id {
                        let _ = link
                            .lease_artifact(&v1::ArtifactLeaseRequest {
                                lease_id: Some(lease_id.clone()),
                                ..Default::default()
                            })
                            .await;
                    }
                    if !submit.held.contains(&resolved.digest) {
                        submit.held.push(resolved.digest);
                    }
                    notes.push(Note {
                        level: NoteLevel::Info,
                        message: format!(
                            "{field}: reusing {} directly on {target_name} (zero round-trip)",
                            api::ids::artifact_handle(&resolved.digest)
                        ),
                    });
                    reused = true;
                }
            } else if source_machine.eq_ignore_ascii_case(target_name) {
                lacked_cap = true;
            }
        }
        if !reused {
            let local_path = api
                .calcifer
                .fetch_remote_artifact(api, &resolved, project.as_deref())
                .await?;
            submit.inputs.push(StagedInput {
                path: local_path,
                digest: resolved.digest,
                length: resolved.length,
            });
            let message = if lacked_cap {
                format!(
                    "{field}: {} lacks {}; falling back to download + re-upload",
                    submit.on,
                    v1::node_cap::REMOTE_ARTIFACTS_V1
                )
            } else {
                format!(
                    "{field}: transferring {} from {source_machine} to {}",
                    api::ids::artifact_handle(&resolved.digest),
                    submit.on
                )
            };
            notes.push(Note { level: NoteLevel::Info, message });
        }
    }
    Ok(())
}

/// `POST /v1/artifacts/release`: explicitly releases remote artifact lease(s) early.
pub(crate) async fn release_artifact(
    State(api): State<Arc<Api>>,
    body: Result<Bytes, BytesRejection>,
) -> Result<axum::response::Response, Refusal> {
    let body = body?;
    let ask: ReleaseArtifactRequest = parse(&body)?;
    let project_name = ask.project.clone();
    vault::project_reply(&api, project_name.as_deref(), async {
        let project_id = match ask.project.as_deref() {
            Some(named) => Some(
                api.projects
                    .store(&api, named)
                    .await
                    .map_err(Refusal)?
                    .project_id()
                    .to_owned(),
            ),
            None => None,
        };
        let released = api
            .calcifer
            .release_artifact_lease(&ask.reference, ask.machine.as_deref(), project_id.as_deref())
            .await
            .map_err(Refusal)?;
        Ok((StatusCode::OK, Json(released)))
    })
    .await
}

/// `PUT /v1/upcoming`: tells a target machine to prefetch upcoming models or functions (`PUT /v1/upcoming`).
pub(crate) async fn prefetch_upcoming(
    State(api): State<Arc<Api>>,
    body: Result<Bytes, BytesRejection>,
) -> Result<axum::response::Response, Refusal> {
    let body = body?;
    let ask: PrefetchRequest = parse(&body)?;
    if ask.models.is_empty() {
        return Err(Refusal(Error::new(
            Kind::Usage,
            "prefetch_empty",
            "Specify at least one model or target to prefetch.",
        )));
    }
    // Below, what's no target is taken for a checkpoint's name.
    if let Some(refused) = ask.models.iter().find_map(|item| removed_model(api::target::display_package(item.trim()))) {
        return Err(Refusal(refused));
    }
    let machine_name = match ask.on.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(name) => {
            api::calcifer::local_usable(name).map_err(Refusal)?;
            name.to_owned()
        }
        None => {
            let list = api.machines.list(false).await.map_err(Refusal)?;
            list.machines
                .iter()
                .find(|m| m.kind != MachineKind::Local && m.state == MachineState::Ready)
                .or_else(|| list.machines.iter().find(|m| m.state == MachineState::Ready))
                .map(|m| m.name.clone())
                .unwrap_or_else(|| "local".to_owned())
        }
    };
    if machine_name == "local" {
        api.machines.local_up().await.map_err(Refusal)?;
    }
    let (row, link) = api.machines.linked(&machine_name).map_err(Refusal)?;
    let hub = hub(&api, &ask.hub);
    let lane = ask.lane.clone().unwrap_or_default();
    let target_on = On::Machine(row.name.clone());
    let mut specs = Vec::with_capacity(ask.models.len());
    let mut jobs = Vec::with_capacity(ask.models.len());
    let mut queued = Vec::with_capacity(ask.models.len());
    for (idx, raw) in ask.models.iter().enumerate() {
        let item = raw.trim();
        if item.is_empty() {
            continue;
        }
        let spec = match Box::pin(target::foreseen(&api, &hub, item, None, &target_on)).await {
            Ok(Resolved::Release { package, function, card, .. }) => {
                let entrypoint = function
                    .or_else(|| target::only_function(&card.interface).map(str::to_owned))
                    .or_else(|| card.interface.callables.first().map(|c| c.name.clone()))
                    .unwrap_or_default();
                v1::RunSpec {
                    kind: v1::RunKind::Warm,
                    source: Some(v1::Source::Release(v1::Release::of(&package, &card.release, card.digest().unwrap_or_default()))),
                    entrypoint,
                    lane: lane.clone(),
                    downloads: v1::Allowed::any(),
                    ..Default::default()
                }
            }
            _ => {
                let (model, release) = item
                    .split_once('@')
                    .map_or((item, ""), |(m, r)| (m.trim(), r.trim()));
                if !tensorfs::format::model_name(model) {
                    return Err(Refusal(Error::new(
                        Kind::Validation,
                        "model_ref_invalid",
                        format!("Cannot prefetch {item:?}: specify a target (`org/pkg/fn`) or model (`org/model[@release]`)."),
                    )));
                }
                v1::RunSpec {
                    kind: v1::RunKind::Warm,
                    models: vec![v1::ModelChoice {
                        parameter: "model".into(),
                        model: model.to_owned(),
                        release: release.to_owned(),
                        ..Default::default()
                    }],
                    lane: lane.clone(),
                    downloads: v1::Allowed::any(),
                    ..Default::default()
                }
            }
        };
        let slug: String = item
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '-' })
            .take(48)
            .collect();
        specs.push(spec.clone());
        jobs.push(v1::Predicted {
            key: format!("prefetch-{idx}-{slug}"),
            spec,
            ..Default::default()
        });
        queued.push(item.to_owned());
    }
    if jobs.is_empty() {
        return Err(Refusal(Error::new(
            Kind::Usage,
            "prefetch_empty",
            "Specify at least one non-empty model or target to prefetch.",
        )));
    }
    let hub_access = api
        .machines
        .list_access(&hub, &row.name, &specs)
        .await
        .ok()
        .flatten();
    if let Some(hub_access) = hub_access {
        for job in &mut jobs {
            job.spec.hub = Some(hub_access.clone());
        }
    }
    api.machines.lists.unpause_prewarm(&row.name);
    link.upcoming(&v1::Upcoming { jobs })
        .await
        .map_err(|e| Refusal(Error::new(Kind::Unavailable, "prefetch_failed", format!("Could not send prefetch list to {}: {e}", row.name))))?;
    Ok((
        StatusCode::ACCEPTED,
        Json(Prefetched {
            machine: row.name,
            queued,
        }),
    )
        .into_response())
}

#[derive(serde::Deserialize, Default)]
pub(crate) struct CancelPrefetchQuery {
    #[serde(default)]
    on: Option<String>,
}

/// `DELETE /v1/upcoming[?on=<machine|all>]`: clears upcoming and speculative prepare lists on the
/// target machine(s), cancelling any in-progress prefetch downloads.
pub(crate) async fn cancel_prefetch(
    State(api): State<Arc<Api>>,
    axum::extract::Query(query): axum::extract::Query<CancelPrefetchQuery>,
) -> Result<axum::response::Response, Refusal> {
    let target = query
        .on
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let machine_names: Vec<String> = match target {
        Some(all) if all.eq_ignore_ascii_case("all") => {
            let list = api.machines.list(false).await.map_err(Refusal)?;
            list.machines
                .into_iter()
                .filter(|m| m.state == MachineState::Ready)
                .map(|m| m.name)
                .collect()
        }
        Some(name) => {
            api::calcifer::local_usable(name).map_err(Refusal)?;
            vec![name.to_owned()]
        }
        None => {
            let list = api.machines.list(false).await.map_err(Refusal)?;
            let chosen = list
                .machines
                .iter()
                .find(|m| m.kind != MachineKind::Local && m.state == MachineState::Ready)
                .or_else(|| list.machines.iter().find(|m| m.state == MachineState::Ready))
                .map(|m| m.name.clone())
                .unwrap_or_else(|| "local".to_owned());
            vec![chosen]
        }
    };
    let mut cleared = Vec::with_capacity(machine_names.len());
    for machine_name in machine_names {
        if let Ok((row, link)) = api.machines.linked(&machine_name) {
            api.machines.lists.empty_machine(&machine_name, &link).await;
            cleared.push(row.name);
            continue;
        }
        api.machines.lists.clear_machine(&machine_name);
        if target.is_some() && !target.is_some_and(|t| t.eq_ignore_ascii_case("all")) {
            return Err(Refusal(Error::new(
                Kind::Unavailable,
                "machine_unavailable",
                format!("Machine {machine_name} is not currently reachable."),
            )));
        }
    }
    Ok((
        StatusCode::OK,
        Json(api::calcifer::PrefetchCanceled { machines: cleared }),
    )
        .into_response())
}

/// The function `asked` names: exact, else the one name equal with `-` as `_`.
pub(crate) fn callable<'a>(package: &str, interface: &'a Interface, asked: &str) -> Result<&'a Callable, Error> {
    let fold = |name: &str| name.replace('-', "_").to_ascii_lowercase();
    let found = interface.callables.iter().find(|c| c.name == asked).or_else(|| {
        let mut matches = interface.callables.iter().filter(|c| fold(&c.name) == fold(asked));
        matches.next().filter(|_| matches.next().is_none())
    });
    match found {
        Some(callable) if callable.internal => Err(Error::new(
            Kind::NotFound,
            "callable_internal",
            format!("{package}/{} is an internal function.", callable.name),
        )
        .remedy("Run one of the package's public functions.")),
        Some(callable) => Ok(callable),
        None => {
            if let Some((name, why)) = interface.unavailable.iter().find(|(name, _)| fold(name) == fold(asked)) {
                return Err(Error::new(
                    Kind::Unavailable,
                    "callable_unreadable",
                    format!("This cozy can't read {package}/{name}: {why}."),
                )
                .remedy("Update cozy, or run another function of the package.")
                .next("cozy update"));
            }
            let public = interface.public();
            let mut error =
                Error::new(Kind::NotFound, "callable_unknown", format!("{package} has no function {asked:?}."))
                    .remedy(format!("Its functions are {}.", public.join(", ")));
            for name in public.iter().take(2) {
                error = error.next(format!("cozy run {package}/{name}"));
            }
            Err(error)
        }
    }
}

/// A package's recipes are data, not functions: `cozy model quantize` runs them.
pub(crate) fn recipes(package: &str, interface: &Interface) -> Error {
    let flags: Vec<String> = (interface.recipes.iter().map(|r| r.flag()))
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    let mut error = Error::new(
        Kind::Usage,
        "callable_recipe",
        format!("{package}/{} runs the package's recipes, which run through model quantize.", api::interface::RECIPES),
    )
    .remedy(format!("Its recipes are {}.", flags.join(", ")));
    for flag in flags.iter().take(2) {
        error = error.next(format!("cozy model quantize <model> {flag} --package {package}"));
    }
    error
}

/// A request that names no function: with inputs, the commands that run each of the package's
/// first two functions with them; without, its functions (`GET /v1/targets` lists them).
fn unnamed(package: &str, release: Option<&str>, interface: &Interface, ask: &RunRequest) -> Error {
    let public = interface.public();
    let mut error = Error::new(Kind::Usage, "function_unnamed", format!("Pick which function of {package} to run."))
        .remedy(format!("Its functions are {}.", public.join(", ")));
    let inputs: String = ask.terms.iter().map(|i| format!(" {}", quoted(i))).collect();
    let release = release.map(|r| format!("@{r}")).unwrap_or_default();
    for name in public.iter().take(2) {
        error = error.next(format!("cozy run {package}/{name}{release}{inputs}"));
    }
    error
}

/// `input` as a shell word: a value with spaces or quotes is single-quoted after its `key=`.
fn quoted(input: &str) -> String {
    let plain = |c: char| c.is_ascii_alphanumeric() || "_-./:=@,+%".contains(c);
    if input.chars().all(plain) {
        return input.to_owned();
    }
    let (key, value) = match input.split_once('=') {
        Some((key, value)) if key.chars().all(plain) => (format!("{key}="), value),
        _ => (String::new(), input),
    };
    format!("{key}'{}'", value.replace('\'', r"'\''"))
}

fn store(e: crate::store::StoreError) -> Error {
    refused(crate::Error::Store(e))
}

pub(crate) fn refused(e: crate::Error) -> Error {
    Refusal::from(e).0
}

/// Structured upfront refusal for a built-in package that cannot run in this build (`cr-446` /
/// `#5423` / `GEMINI-NEXT-11`): raised BEFORE quoting, renting a GPU, or downloading weights.
pub(crate) fn unservable_builtin_error(
    named: &str,
    why: ::api::builtins::BuiltinUnavailable,
) -> Error {
    let err = Error::new(Kind::Validation, why.code(), format!("{named} cannot run: {why}"));
    match why {
        ::api::builtins::BuiltinUnavailable::Unmigrated { .. } | ::api::builtins::BuiltinUnavailable::Removed(_) => {
            let enabled: Vec<String> = ::api::builtins::SERVABLE_STRASSEN_PACKAGES
                .iter()
                .chain(::api::builtins::SERVABLE_LLM_PACKAGES)
                .map(|pkg| ::api::names::shown(pkg))
                .collect();
            err.remedy(format!(
                "Use one of the models enabled in this build ({}), or install a .wasm package.",
                enabled.join(", ")
            ))
        }
        ::api::builtins::BuiltinUnavailable::Llm(_) => err,
    }
}

/// Why `named` can't run, if its model left the catalog.
pub(crate) fn removed_model(named: &str) -> Option<Error> {
    ::api::builtins::removed(named).map(|model| unservable_builtin_error(named, ::api::builtins::BuiltinUnavailable::Removed(model)))
}

/// Refuse non-`.wasm`, non-`quantize` packages that have no servable native runtime implementation
/// in this build (`cr-446` / `cl-1498`) BEFORE quoting, placement, or renting a GPU:
/// - Active embedded builtins are verified via [`api::builtins::servable`].
/// - Renamed native Strassen packages (e.g. `acme/klein-preview` with `family: "flux3-klein"`)
///   pass when [`api::interface::application`] resolves to a servable embedded builtin.
/// - Retired/unmigrated `_/*` (or other non-`.wasm`) Hub cards with no servable native runtime
///   refuse immediately with `model_unmigrated` (`BuiltinUnavailable::UNMIGRATED_CODE`).
pub(crate) fn check_native_servable(
    package: &str,
    named: &str,
    card_document: &serde_json::Value,
    has_wasm: bool,
    is_recipes: bool,
) -> Result<(), Error> {
    if has_wasm || is_recipes {
        return Ok(());
    }
    if let Err(why) = ::api::builtins::servable(named) {
        return Err(unservable_builtin_error(named, why));
    }
    if ::api::builtins::find(package).is_some() {
        return Ok(());
    }
    if ::api::interface::application(card_document)
        .and_then(::api::builtins::find_by_application)
        .is_some_and(|b| b.servable().is_ok())
    {
        return Ok(());
    }
    let enabled: Vec<String> = ::api::builtins::SERVABLE_STRASSEN_PACKAGES
        .iter()
        .chain(::api::builtins::SERVABLE_LLM_PACKAGES)
        .map(|pkg| ::api::names::shown(pkg))
        .collect();
    Err(Error::new(
        Kind::Validation,
        ::api::builtins::BuiltinUnavailable::UNMIGRATED_CODE,
        format!(
            "{named} cannot run: non-Wasm package `{package}` is not supported by this build's native runtime"
        ),
    )
    .remedy(format!(
        "Use one of the models enabled in this build ({}), or install a .wasm package.",
        enabled.join(", ")
    )))
}

/// The kind a submission's spec runs.
pub(crate) fn kind(spec: &v1::RunSpec) -> RunKind {
    match spec.kind {
        v1::RunKind::Warm => RunKind::Warm,
        _ => RunKind::Call,
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::BTreeMap;

    use api::calcifer::RunRequest;

    use super::{apply_auto_plan_to_request, is_auto_run_request, parse_auto_request};
    use crate::store::RunJournal as _;

    #[test]
    fn auto_run_detection_and_plan_application_records_resolved_model_and_loras() {
        let mut explicit = RunRequest {
            target: "flux-2/image".into(),
            ..Default::default()
        };
        assert!(!is_auto_run_request(&explicit));

        let mut model_auto = RunRequest {
            target: "flux-2/image".into(),
            input: Some(serde_json::Map::from_iter([
                ("model".into(), serde_json::json!("auto")),
                ("prompt".into(), serde_json::json!("wushu fighter in rain")),
                ("style".into(), serde_json::json!("anime")),
                ("negative_prompt".into(), serde_json::json!("stale negative")),
            ])),
            input_text: Some("stale: text".into()),
            ..Default::default()
        };
        assert!(is_auto_run_request(&model_auto));
        assert_eq!(parse_auto_request(&model_auto).unwrap().original_prompt, "wushu fighter in rain");

        explicit.target = "auto".into();
        explicit.terms = vec!["neon skyline".into()];
        assert!(is_auto_run_request(&explicit));
        assert_eq!(parse_auto_request(&explicit).unwrap().original_prompt, "neon skyline");

        let plan = crate::router::AutoRoutePlan {
            model_key: "sdxl/image@person-a/pony-mix".into(),
            tool: "sdxl/image".into(),
            prompt_field: "prompt".into(),
            models_override: Some(serde_json::json!({
                "model": {
                    "ref": "person-a/pony-mix",
                    "lora": [{"ref": "kungfu/wushu-action", "strength": 0.8}]
                }
            })),
            lora_override: None,
            params: std::collections::BTreeMap::from([("steps".into(), serde_json::json!(28))]),
            prompt: "score_9, ratio=16:9, wushu_pose, martial arts fighter in rain".into(),
            negative_prompt: None,
            provenance: ::api::calcifer::project::AutoRouteProvenance {
                tool: "sdxl/image".into(),
                checkpoint: Some("person-a/pony-mix".into()),
                loras: vec![::api::calcifer::project::AutoRouteLora {
                    model: "kungfu/wushu-action".into(),
                    strength: Some(0.8),
                }],
                params: std::collections::BTreeMap::from([("steps".into(), serde_json::json!(28))]),
                prompt: "score_9, ratio=16:9, wushu_pose, martial arts fighter in rain".into(),
                negative_prompt: None,
                rationale: Some("Highest anime routing score with wushu LoRA".into()),
                router_model: Some("qwen4-35b".into()),
                warnings: Vec::new(),
            },
        };

        // As the CLI sends them, every spelling of one prompt reads the same, and only what the routing read is kept from the tool.
        for prompt in ["prompt=a sign saying E=mc2", "Prompt=a sign saying E=mc2", "prompt:=\"a sign saying E=mc2\"", "prompt:={\"text\": \"a sign saying E=mc2\", \"references\": []}", "a sign saying E=mc2"] {
            let mut ask = RunRequest {
                target: "auto".into(),
                input: serde_json::json!({"prompt": "the file's"}).as_object().cloned(),
                terms: ["kind=image", prompt, "negative_prompt=blur", "seed=7", "aspect_ratio=16:9", "model.model=a/b"].map(str::to_owned).into(),
                ..Default::default()
            };
            let read = parse_auto_request(&ask).unwrap();
            assert_eq!((read.original_prompt.as_str(), read.node_kind.as_str()), ("a sign saying E=mc2", "image"));
            assert_eq!(serde_json::Value::Object(read.user_params), serde_json::json!({"seed": 7, "aspect_ratio": "16:9"}));
            apply_auto_plan_to_request(&mut ask, &plan);
            assert_eq!(ask.terms, ["negative_prompt=blur", "seed=7", "aspect_ratio=16:9", "model.model=a/b", "model.model=person-a/pony-mix"]);
        }
        for (terms, code) in [
            (vec![], "auto_prompt_empty"),
            (vec!["prompt= "], "auto_prompt_empty"),
            (vec!["prompt:={"], "json_malformed"),
            (vec!["prompt:={\"text\":\"<a>\",\"references\":{\"a\":\"x\"}}"], "auto_prompt_references"),
            (vec!["prompt:={\"text\":\"<a>\",\"references\":[{\"key\":\"a\",\"file\":\"x\"}]}"], "auto_prompt_references"),
            (vec!["a dog in this style", "./cat.png"], "auto_prompt_references"),
            (vec!["a dog in this style", "cat.png"], "auto_prompt_references"),
            (vec!["a dog in this style", "run:run-1/image"], "auto_prompt_references"),
        ] {
            let ask = RunRequest {
                target: "auto".into(),
                terms: terms.into_iter().map(str::to_owned).collect(),
                paths: BTreeMap::from([("cat.png".to_owned(), api::calcifer::Sent::File(api::ids::Digest::of(b"a cat")))]),
                ..Default::default()
            };
            assert_eq!(parse_auto_request(&ask).err().map(|e| e.code.to_string()).as_deref(), Some(code), "{:?}", ask.terms);
        }

        let note = apply_auto_plan_to_request(&mut model_auto, &plan);
        assert_eq!(model_auto.target, "sdxl/image");
        assert_eq!(model_auto.input_text, None);
        assert!(model_auto.terms.contains(&"model.model=person-a/pony-mix".to_owned()));
        // Prompt with '=' must live in ask.input[prompt_field], never in ask.terms.
        assert!(!model_auto.terms.iter().any(|t| t.contains("score_9")));
        assert!(model_auto.loras.contains(&"model=kungfu/wushu-action,0.8".to_owned()));
        let input = model_auto.input.as_ref().unwrap();
        assert!(input.get("model").is_none());
        assert!(input.get("style").is_none());
        assert!(input.get("instructions").is_none());
        // Stale negative_prompt is removed when plan.negative_prompt is None.
        assert!(input.get("negative_prompt").is_none());
        assert_eq!(
            input.get("prompt"),
            Some(&serde_json::json!("score_9, ratio=16:9, wushu_pose, martial arts fighter in rain"))
        );
        assert_eq!(input.get("steps"), Some(&serde_json::json!(28)));
        assert!(note.message.contains("sdxl/image"));
        assert!(note.message.contains("person-a/pony-mix"));
        assert!(note.message.contains("kungfu/wushu-action@0.80"));
    }

    #[test]
    fn provisioning_gpus_rejected_for_existing_machines_and_allowed_for_new() {
        use super::{On, validate_provisioning_gpus};

        assert!(validate_provisioning_gpus(&On::New("h100".into()), Some(4), false).is_ok());
        assert!(validate_provisioning_gpus(&On::Machine("local".into()), None, false).is_ok());
        assert!(validate_provisioning_gpus(&On::Machine("pod-a".into()), Some(2), true).is_ok());

        for on in [On::Any, On::Machine("local".into()), On::Machine("pod-a".into())] {
            let err = validate_provisioning_gpus(&on, Some(2), false).unwrap_err();
            assert_eq!(err.code, "gpus_requires_new");
        }
    }

    #[test]
    fn auto_quote_keys_and_digest_ignore_agreed_and_scope_image_ceiling_cl1368() {
        use super::{auto_plan_key, auto_route_run_key, build_routing_ask, digest, parse_auto_request};
        use api::calcifer::{Agreed, On, RunRequest};

        let mut req_unagreed = RunRequest {
            target: "auto".into(),
            on: vec![On::New("rtx-4090".into())],
            input: Some(serde_json::json!({ "prompt": "a cat sitting on a windowsill" }).as_object().unwrap().clone()),
            ..Default::default()
        };
        let d1 = digest(&req_unagreed);
        req_unagreed.agreed = Some(Agreed { usd_micros_per_hour: 500_000 });
        let d2 = digest(&req_unagreed);
        assert_eq!(d1, d2, "agreement must not change request digest");

        let parsed = parse_auto_request(&req_unagreed).unwrap();
        assert_eq!(parsed.node_kind, "image", "plain prompt defaults to image modality, never video");

        let routing_ask = build_routing_ask(&req_unagreed, "sys", "usr");
        assert_eq!(routing_ask.target, "qwen4/ask");
        assert_eq!(routing_ask.on, vec![On::New("rtx-4090".into())]);
        assert_eq!(routing_ask.agreed, req_unagreed.agreed);

        let long_key = "k".repeat(250);
        assert!(auto_plan_key(&long_key).len() <= 200);
        assert!(auto_route_run_key(&long_key).len() <= 200);
    }

    fn recorded_run(key: &str, project: Option<&str>, digest: &str, dir: &std::path::Path) -> crate::store::NewRun {
        let mut bytes = [0u8; 12];
        bytes.iter_mut().zip(key.bytes()).for_each(|(at, byte)| *at = byte);
        crate::store::NewRun {
            project: project.map(str::to_owned), id: ::api::ids::RunId::mint(bytes), kind: ::api::calcifer::Kind::Call,
            target: digest.into(), hub: None, machine: None, pinned: false, spec: Default::default(), out_dir: dir.to_owned(),
            warnings: vec![], inputs: vec![], wants: Some("new:rtx-4090".into()), agreed: None, stays: vec![], batch: String::new(),
            job: None, task: crate::store::Task::None,
        }
    }

    pub(crate) fn rented(dir: &std::path::Path, name: &str, state: ::api::calcifer::MachineState) -> crate::store::MachineRow {
        crate::store::MachineRow {
            name: name.into(), kind: ::api::calcifer::MachineKind::Rental, trust: crate::store::Trust::Own, hub: String::new(),
            rental_id: None, endpoint: None, key: dir.join("pod.key"), state, served: true, reason: None, tier: None,
        }
    }

    /// A Calcifer in `dir`, signed in to a Hub that doesn't answer, serving its projects at the address given, and the id of one
    /// it holds: `<dir>/film`.
    async fn film(dir: &std::path::Path) -> (std::sync::Arc<crate::api::Api>, String, String) {
        film_at(dir, api::config::Origin::parse("http://127.0.0.1:9").unwrap()).await
    }

    async fn film_at(dir: &std::path::Path, hub: api::config::Origin) -> (std::sync::Arc<crate::api::Api>, String, String) {
        signed_in(&platform::paths::Home::under(&dir.join("home")), &hub);
        film_of(calcifer_in(dir, hub), dir).await
    }

    async fn film_of(api: std::sync::Arc<crate::api::Api>, dir: &std::path::Path) -> (std::sync::Arc<crate::api::Api>, String, String) {
        let base = served(&api).await;
        let made: serde_json::Value = reqwest::Client::new().post(format!("{base}/v1/projects"))
            .json(&serde_json::json!({"path": dir.join("film"), "unencrypted": true}))
            .send().await.unwrap().json().await.unwrap();
        let id = made["id"].as_str().unwrap_or_else(|| panic!("no project: {made}")).to_owned();
        (api, base, id)
    }

    /// Where the routes of `api`'s projects are served.
    async fn served(api: &std::sync::Arc<crate::api::Api>) -> String {
        let routes = crate::project::routes(api).with_state(api.clone());
        let listen = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listen.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listen, routes).await.unwrap() });
        base
    }

    /// The Calcifer of the home in `dir`.
    fn calcifer_in(dir: &std::path::Path, hub: api::config::Origin) -> std::sync::Arc<crate::api::Api> {
        let home = platform::paths::Home::under(&dir.join("home"));
        home.open().unwrap();
        let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
        let cfg = api::config::Config { hub_url: hub, ..Default::default() };
        let machines = crate::machines::Machines::start_with_resume(calcifer.clone(), home, dir, &cfg, false);
        crate::api::Api::new(calcifer, machines, "film-test")
    }

    /// The rental `name` is up: it takes each run it's sent, and ends none.
    pub(crate) fn up(api: &crate::api::Api, dir: &std::path::Path, name: &str) -> std::sync::Arc<crate::compute_machine::tests::Told> {
        up_with(api, rented(dir, name, ::api::calcifer::MachineState::Ready), crate::compute_machine::tests::FakeMachine::new)
    }

    fn up_with(api: &crate::api::Api, row: crate::store::MachineRow, machine: fn(&str) -> crate::compute_machine::tests::FakeMachine) -> std::sync::Arc<crate::compute_machine::tests::Told> {
        let address = format!("in-process://{}", row.name);
        let machine = machine(&address);
        let told = machine.told.clone();
        let endpoint = crate::store::Endpoint { worker_id: row.name.clone(), address, addresses: vec![], pin: [0; 32] };
        let row = crate::store::MachineRow { endpoint: Some(endpoint), state: ::api::calcifer::MachineState::Ready, ..row };
        api.calcifer.put_machine_with_link(&row, crate::link::Link::from_machine(std::sync::Arc::new(machine))).unwrap();
        told
    }

    /// Waits until a run of project `id` is `wanted`.
    async fn run_that(api: &crate::api::Api, id: &str, what: &str, wanted: impl Fn(&crate::store::RunRow) -> bool) -> crate::store::RunRow {
        let runs = || api.calcifer.project_store(id).unwrap().runs(&crate::store::RunFilter { limit: 9, ..Default::default() }).unwrap().0;
        let found = async {
            loop {
                if let Some(run) = runs().into_iter().find(&wanted) {
                    return run;
                }
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            }
        };
        tokio::time::timeout(std::time::Duration::from_secs(60), found).await.unwrap_or_else(|_| {
            let runs: Vec<_> = runs().iter().map(|run| serde_json::to_string(&api.calcifer.record(run).unwrap()).unwrap()).collect();
            panic!("no run {what}: {runs:#?}")
        })
    }

    fn rewrites(run: &crate::store::RunRow) -> bool {
        run.target.contains("prompt-enhancer") && run.state == crate::store::State::Accepted
    }

    fn sent_prompt(run: &crate::store::RunRow) -> String {
        let payload: serde_json::Value = serde_json::from_str(run.spec.payload.as_ref().unwrap().get()).unwrap();
        payload["prompt"].as_str().or(payload["prompt"]["text"].as_str()).unwrap_or_else(|| panic!("{payload}")).to_owned()
    }

    /// Runs `test` on Calcifer's own stack size (`serve::runtime`).
    fn deep(test: impl Future<Output = ()> + Send + 'static) {
        let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(2).thread_stack_size(32 << 20).enable_all().build().unwrap();
        let ended = runtime.block_on(async { tokio::time::timeout(std::time::Duration::from_secs(200), tokio::spawn(test)).await });
        ended.expect("it never ends").unwrap();
    }

    /// Signed out, with a Hub that doesn't answer: a run goes to its machine all the same.
    fn offline(dir: &std::path::Path) -> std::sync::Arc<crate::api::Api> {
        calcifer_in(dir, api::config::Origin::parse("http://127.0.0.1:9").unwrap())
    }

    const REWRITTEN: &str = "A tabby cat on a sunlit sill.";

    /// What another machine finished is a file in its project's folder on this computer, whole, on every system (cl-1849).
    #[test]
    fn a_finished_picture_is_on_this_computers_disk() {
        deep(async {
            let dir = tempfile::tempdir().unwrap();
            let (api, base, film) = film_of(offline(dir.path()), dir.path()).await;
            up(&api, dir.path(), "rental");
            let body = serde_json::json!({"target": "flux.3-klein/image", "on": ["rental"], "input": {"prompt": "a cat"}, "no_enhance": true});
            let asked = reqwest::Client::new().post(format!("{base}/v1/projects/{film}/runs/submit")).header("idempotency-key", "cat").json(&body).send().await.unwrap();
            assert!(asked.status().is_success(), "{}", asked.text().await.unwrap());
            let run = run_that(&api, &film, "is sent", |row| row.state == crate::store::State::Accepted).await;
            let picture = b"output-bytes";
            let made = ::api::machine::Product { output: "image".into(), rev: 1, length: picture.len() as u64, digest: ::api::ids::Digest::of(picture).to_string(),
                media_type: "image/webp".into(), ..Default::default() };
            let store = || api.calcifer.run_store(run.id.as_str()).unwrap();
            store().settle(run.id.as_str(), &::api::machine::Outcome { status: "succeeded".into(), outputs: vec![made], ..Default::default() }, 1).unwrap();
            api.calcifer.export(&run.id);
            for _ in 0..500 {
                if store().outputs_to_export(run.id.as_str()).unwrap().is_empty() { break; }
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            }
            let row = store().run(run.id.as_str()).unwrap().unwrap();
            let path = api.calcifer.record(&row).unwrap().output[0].path.clone().expect("nothing landed");
            assert!(path.starts_with(platform::durable::canonical(&dir.path().join("film")).unwrap().join("files")), "{}", path.display());
            assert_eq!(std::fs::read(path).unwrap(), picture);
            api.down().await.unwrap();
        });
    }

    /// A run whose prompt is to be rewritten is answered and listed at once, and its machine gets the rewriter's words, or its own if the
    /// rewriter failed. Asked again meanwhile, it's the same run.
    #[test]
    fn a_run_is_there_while_its_prompt_is_rewritten() {
        deep(async {
            for fails in [false, true] {
                let dir = tempfile::tempdir().unwrap();
                let (api, base, id) = film_of(offline(dir.path()), dir.path()).await;
                api.calcifer.maintenance_store().put_machine(&rented(dir.path(), "rental", ::api::calcifer::MachineState::Booting)).unwrap();
                let client = reqwest::Client::new();
                let runs = format!("{base}/v1/projects/{id}/runs");
                let ask = async || {
                    let body = serde_json::json!({"target": "flux.3-klein/image", "on": ["rental"], "input": {"prompt": "a cat"}});
                    let answer = client.post(format!("{runs}/submit")).header("idempotency-key", "cat").json(&body).send().await.unwrap();
                    let (status, said) = (answer.status(), answer.json::<serde_json::Value>().await.unwrap());
                    assert!(status.is_success(), "{said}");
                    said
                };
                // Its machine says its `downloads` again and again, as a real one does: a frame of its Status without them may come between.
                let hears = async |run: &str, downloads: Option<&[::api::machine::Operation]>, what: &str| {
                    let began = std::time::Instant::now();
                    loop {
                        if let Some(downloads) = downloads {
                            api.calcifer.observe_downloads("rental", downloads);
                        }
                        let shown: serde_json::Value = client.get(format!("{runs}/{run}")).send().await.unwrap().json().await.unwrap();
                        if shown["waiting"] == what {
                            break shown;
                        }
                        assert!(began.elapsed().as_secs() < 60, "not {what:?}: {shown}");
                        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                    }
                };
                let waits = async |run: &str, what: &str| hears(run, None, what).await;
                let said = tokio::time::timeout(std::time::Duration::from_secs(60), ask()).await.expect("no answer before its rewrite");
                assert!(said["notes"].to_string().contains("Its prompt is rewritten first"), "{said}");
                let run = said["run"]["id"].as_str().unwrap().to_owned();
                let listed: serde_json::Value = client.get(&runs).send().await.unwrap().json().await.unwrap();
                assert_eq!(listed["runs"].as_array().unwrap().iter().map(|run| run["id"].as_str().unwrap()).collect::<Vec<_>>(), [&run], "{listed}");
                waits(&run, "waiting for rental to start up").await;

                up(&api, dir.path(), "rental");
                let store = crate::store::RunStore::Project(api.projects.store(&api, &id).await.unwrap());
                let rewrite = run_that(&api, &id, "rewrites its prompt", rewrites).await;
                assert_eq!((rewrite.machine.as_deref(), rewrite.pinned), (Some("rental"), true));
                assert_eq!(waits(&run, "waiting for Qwen4 to rewrite your prompt").await["status"], "queued");
                // What its rewriter downloads is said there, and no longer once it's here; another run's download isn't.
                let download = |runs: &str, done: u64| ::api::machine::Operation { id: format!("download {runs}"), kind: "download".into(), subject: "openuncensored/qwen4".into(),
                    bytes_done: done, bytes_total: 40_000_000_000, runs: vec![runs.to_owned()], ..Default::default() };
                let both = [download(rewrite.id.as_str(), 12_100_000_000), download("another", 0)];
                hears(&run, Some(&both), "downloading qwen4 to rewrite your prompt: 12GB of 40GB").await;
                hears(&run, Some(&both[1..]), "waiting for Qwen4 to rewrite your prompt").await;
                // Then where the rewriter's own run is, as it says so itself. `--json` has each as an event.
                let mut heard = api.calcifer.subscribe();
                let stages = [("loading qwen4 (23.3GB) on GPU 0", "loading Qwen4 to rewrite your prompt"), ("answering", "Qwen4 is rewriting your prompt")];
                for (stage, said) in stages {
                    api.calcifer.progress(&rewrite.id, api::calcifer::Progress { stage: stage.into(), ..Default::default() });
                    waits(&run, said).await;
                }
                let events = std::iter::from_fn(|| heard.try_recv().ok()).filter(|(id, _)| id.as_str() == run).map(|(_, event)| serde_json::to_value(event).unwrap());
                assert_eq!(events.filter(|event| event["type"] == "run.waiting").map(|event| event["reason"].as_str().unwrap().to_owned()).collect::<Vec<_>>(), stages.map(|(_, said)| said));
                let again = ask().await;
                assert_eq!((again["run"]["id"].as_str(), &again["replay"]), (Some(run.as_str()), &true.into()));

                api.calcifer.ended_here(&rewrite.id, match fails {
                    false => Ok(serde_json::json!({"prompt": REWRITTEN})),
                    true => Err(::api::error::Error::new(::api::error::Kind::Unavailable, "no_words", "It wrote nothing.")),
                });
                let sent = run_that(&api, &id, "is sent", |row| row.id.as_str() == run && row.state == crate::store::State::Accepted).await;
                assert_eq!(sent_prompt(&sent), if fails { "a cat" } else { REWRITTEN });
                // What Run again starts from: the words as typed, wherever others were sent.
                let asked = client.get(format!("{runs}/{run}?detail=full")).send().await.unwrap().json::<serde_json::Value>().await.unwrap()["request"].take();
                assert_eq!((asked["input"]["prompt"]["text"].as_str(), asked["prompt"]["typed"]["prompt"].as_str()), match fails {
                    false => (Some(REWRITTEN), Some("a cat")),
                    true => (Some("a cat"), None),
                });
                assert!(api.calcifer.prompt(&sent).unwrap().unwritten.is_none());
                let log = serde_json::to_string(&store.events_after(&run, 0).unwrap()).unwrap();
                assert!(log.contains(if fails { "It wrote nothing." } else { "Prompt enhanced by" }), "{log}");
                api.down().await.unwrap();
            }
        });
    }

    /// Two projects' renders wait on one machine for the same rewriter: each names the download of its own rewrite alone (cl-1849), and what the
    /// machine says is taken in while one of the projects is being locked.
    #[test]
    fn a_render_names_the_download_of_its_own_rewrite() {
        deep(async {
            let dir = tempfile::tempdir().unwrap();
            let (api, base, film) = film_of(offline(dir.path()), dir.path()).await;
            let client = reqwest::Client::new();
            let made = serde_json::json!({"path": dir.path().join("other"), "unencrypted": true});
            let made: serde_json::Value = client.post(format!("{base}/v1/projects")).json(&made).send().await.unwrap().json().await.unwrap();
            let projects = [film, made["id"].as_str().unwrap().to_owned()];
            api.calcifer.maintenance_store().put_machine(&rented(dir.path(), "rental", ::api::calcifer::MachineState::Booting)).unwrap();
            let mut renders = vec![];
            for project in &projects {
                let body = serde_json::json!({"target": "flux.3-klein/image", "on": ["rental"], "input": {"prompt": "a cat"}});
                let asked = client.post(format!("{base}/v1/projects/{project}/runs/submit")).header("idempotency-key", "cat").json(&body).send().await.unwrap();
                let said = asked.json::<serde_json::Value>().await.unwrap();
                renders.push(crate::RunId::try_from(said["run"]["id"].as_str().unwrap_or_else(|| panic!("{said}")).to_owned()).unwrap());
            }
            up(&api, dir.path(), "rental");
            let mut downloads = vec![];
            let mut root = None;
            for (project, (model, total)) in projects.iter().zip([("acme/one", 10_000_000_000), ("acme/two", 20_000_000_000)]) {
                let rewrite = run_that(&api, project, "rewrites its prompt", rewrites).await;
                downloads.push(::api::machine::Operation { id: format!("download {model}"), kind: "download".into(), subject: model.into(),
                    bytes_done: total / 5, bytes_total: total, runs: vec![rewrite.id.to_string()], ..Default::default() });
                root = rewrite.project_root;
            }
            let says = || renders.iter().map(|id| crate::lock(&api.calcifer.live)[id].waiting.clone().unwrap_or_default()).collect::<Vec<_>>();
            let own = [("one", "2GB of 10GB"), ("two", "4GB of 20GB")].map(|(model, bytes)| format!("downloading {model} to rewrite your prompt: {bytes}"));
            for _ in 0..500 {
                api.calcifer.observe_downloads("rental", &downloads);
                if says() == own { break; }
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            }
            assert_eq!(says(), own);

            let (root, held) = (root.unwrap(), api.clone());
            let taken_in = tokio::task::spawn_blocking(move || {
                let gate = (0..).find_map(|_| { std::thread::yield_now(); crate::project::vault::try_transition(&root) }).unwrap();
                let hears = std::thread::spawn(move || held.calcifer.observe_downloads("rental", &downloads));
                for _ in 0..300 {
                    if hears.is_finished() { break; }
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                let taken_in = hears.is_finished();
                drop(gate);
                hears.join().unwrap();
                taken_in
            });
            assert!(taken_in.await.unwrap(), "it waited for a project that's being locked");
            api.down().await.unwrap();
        });
    }

    /// Of a model that reads its prompt in a form of its own, a run whose rewriter gave no usable answer isn't sent, and says what can be done
    /// (cl-1819). One of a rewriter that failed is, with the words as typed.
    #[test]
    fn a_run_says_that_its_prompt_isnt_in_its_models_form() {
        deep(async {
            for refused in [true, false] {
                let dir = tempfile::tempdir().unwrap();
                let (api, base, id) = film_of(offline(dir.path()), dir.path()).await;
                api.calcifer.maintenance_store().put_machine(&rented(dir.path(), "rental", ::api::calcifer::MachineState::Booting)).unwrap();
                let body = serde_json::json!({"target": "ideogram-4-6/image", "on": ["rental"], "input": {"prompt": "a poster"}});
                let answer = reqwest::Client::new().post(format!("{base}/v1/projects/{id}/runs/submit")).header("idempotency-key", "poster").json(&body).send().await.unwrap();
                let said = answer.json::<serde_json::Value>().await.unwrap();
                let run = said["run"]["id"].as_str().unwrap_or_else(|| panic!("{said}")).to_owned();
                up(&api, dir.path(), "rental");
                let rewrite = run_that(&api, &id, "rewrites its prompt", rewrites).await;
                let (code, why) = if refused { ("request_refused", "Qwen-4 gave no usable answer, twice: it only repeats the request.") } else { ("invalid_input", "the graphics card had no room for the whole answer") };
                api.calcifer.ended_here(&rewrite.id, Err(::api::error::Error::new(::api::error::Kind::Unavailable, code, why)));
                let ended = run_that(&api, &id, "goes or ends", |row| row.id.as_str() == run && matches!(row.state, crate::store::State::Accepted | crate::store::State::Settled)).await;
                match refused {
                    true => {
                        let reason = api.calcifer.record(&ended).unwrap().reason.unwrap();
                        assert_eq!((&*reason.code, &*reason.message), ("prompt_unwritten", "The prompt couldn't be rewritten for Ideogram 4.6. Qwen-4 gave no usable answer, twice: it only repeats the request. Run it again, or with --no-enhance to send your prompt as you wrote it."));
                    }
                    false => assert_eq!((ended.state, sent_prompt(&ended)), (crate::store::State::Accepted, "a poster".into())),
                }
                api.down().await.unwrap();
            }
        });
    }

    /// `Target::rewrites` is what a run does that says nothing of a rewriter, for each function of Cozy's own that a prompt alone runs.
    #[test]
    fn a_target_says_whether_a_run_of_it_is_rewritten() {
        deep(async {
            let dir = tempfile::tempdir().unwrap();
            let (api, _, id) = film_of(offline(dir.path()), dir.path()).await;
            api.calcifer.maintenance_store().put_machine(&rented(dir.path(), "rental", ::api::calcifer::MachineState::Booting)).unwrap();
            let on = super::On::Machine("rental".into());
            let (mut rewritten, mut typed) = (vec![], vec![]);
            for package in ::api::builtins::all() {
                for function in package.interface().public() {
                    let target = format!("{}/{function}", package.package);
                    let ask = RunRequest {
                        target: target.clone(), on: vec![on.clone()], project: Some(id.clone()),
                        input: serde_json::json!({"prompt": "a cat"}).as_object().cloned(), ..Default::default()
                    };
                    let Ok(super::Prepared::Run { unwritten, .. }) = super::prepare(&api, &target, &ask, super::For::Run).await else { continue };
                    let said = super::target::describe(&api, "", &target, None, None, &on).await.expect(&target);
                    assert_eq!(said.rewrites, unwritten.is_some(), "{target}");
                    if said.rewrites { rewritten.push(target) } else { typed.push(target) }
                }
            }
            for (of, target) in [(&rewritten, "_/flux.3-klein/image"), (&rewritten, "_/minimax-h3-image/generate"), (&typed, "_/qwen4/ask"), (&typed, "_/prompt-enhancer/enhance")] {
                assert!(of.iter().any(|name| name == target), "{target}: {rewritten:?}, {typed:?}");
            }
            // Another's package is rewritten if it brings a prompt guide.
            let mut other = ::api::builtins::find("flux.3-klein").unwrap().interface();
            let image = other.callables.iter().find(|c| c.name == "image").unwrap().clone();
            for guide in [None, Some("Name the subject first.".to_owned())] {
                other.prompt_guide = guide;
                assert_eq!(crate::enhance::rewrites("acme/klein", &other, &image), other.prompt_guide.is_some());
            }
            api.down().await.unwrap();
        });
    }

    /// An encrypted project's run whose person named a machine that may write its memory to a disk is refused, saying which could take it:
    /// it never goes to that one by itself. If its project only prefers that machine, it goes on, and the run's record says why.
    #[test]
    fn a_run_goes_to_no_other_machine_than_the_one_named() {
        use ::api::machine::{NodePhase, NodeStatus, StatusFrame, Swap};
        deep(async {
            let dir = tempfile::tempdir().unwrap();
            let api = offline(dir.path());
            let _serial = crate::project::vault::locking_tests::VAULT_TEST_SERIAL.lock().await;
            let vault = crate::project::vault::locking_tests::open_test_vault(&api, dir.path(), "private", "one");
            for (name, state, swap) in [("swaps", ::api::calcifer::MachineState::Ready, Swap::Disk), ("keeps", ::api::calcifer::MachineState::Booting, Swap::Off)] {
                api.calcifer.maintenance_store().put_machine(&rented(dir.path(), name, state)).unwrap();
                let phase = if name == "swaps" { NodePhase::Ready } else { NodePhase::default() };
                let node = NodeStatus { phase, version: ::api::RELEASE.into(), ..Default::default() };
                api.machines.record_test_frame(name, StatusFrame { files_memory_bytes: Some(1 << 30), swap: Some(swap), node, ..Default::default() });
            }
            let ask = |on: Vec<super::On>| RunRequest {
                target: "_/qwen4/ask".into(), project: Some(vault.id.clone()), on, input: serde_json::json!({"prompt": "a cat"}).as_object().cloned(), ..Default::default()
            };
            let refused = match super::prepare(&api, "named", &ask(vec![super::On::Machine("swaps".into())]), super::For::Run).await {
                Err(refused) => refused,
                Ok(_) => panic!("it goes elsewhere"),
            };
            assert_eq!(refused.code, "machine_swaps");
            assert!(refused.message.starts_with("swaps ") && refused.remedy.as_ref().is_some_and(|remedy| remedy.contains("keeps")), "{refused:?}");

            // A render on a machine that has ended goes to no other either.
            let base = served(&api).await;
            api.calcifer.maintenance_store().put_machine(&rented(dir.path(), "over", ::api::calcifer::MachineState::Ended)).unwrap();
            let answer = reqwest::Client::new().post(format!("{base}/v1/projects/{}/runs", vault.id)).json(&serde_json::json!({"names": [], "on": ["over"]})).send().await.unwrap();
            assert!(answer.status().is_server_error());
            assert_eq!(answer.json::<serde_json::Value>().await.unwrap()["error"]["code"], "machines_unavailable");

            // Chosen for the project, it's said at once.
            let chosen: serde_json::Value = reqwest::Client::new().put(format!("{base}/v1/projects/{}/machines", vault.id))
                .json(&serde_json::json!({"machines": ["swaps"]})).send().await.unwrap().json().await.unwrap();
            assert!(chosen["said"][0].as_str().is_some_and(|said| said.starts_with("swaps ")), "{chosen}");
            let Ok(super::Prepared::Run { submit, .. }) = super::prepare(&api, "preferred", &ask(vec![]), super::For::Run).await else { panic!("a preference refuses nothing") };
            assert_ne!(submit.on, super::On::Machine("swaps".into()));
            assert!(submit.warnings.iter().any(|said| said.code == "machine_passed_over" && said.message.starts_with("swaps ")), "{:?}", submit.warnings);
            api.down().await.unwrap();
        });
    }

    /// Once the last machine a project chose has ended, a person's next run says so, and none after it. Choosing anew says nothing either.
    #[test]
    fn a_run_says_once_that_the_chosen_machines_ended() {
        use ::api::calcifer::MachineState::{Booting, Ended};
        deep(async {
            let dir = tempfile::tempdir().unwrap();
            let (api, base, id) = film_of(offline(dir.path()), dir.path()).await;
            let machine = |name: &str, state| api.calcifer.maintenance_store().put_machine(&rented(dir.path(), name, state)).unwrap();
            let choose = |key: &str, machines: &[&str]| {
                let body = serde_json::json!({ "machines": machines });
                reqwest::Client::new().put(format!("{base}/v1/projects/{id}/machines")).header("idempotency-key", key).json(&body).send()
            };
            let says = async |key: &str| {
                let ask = RunRequest {
                    target: "_/qwen4/ask".into(), project: Some(id.clone()), input: serde_json::json!({"prompt": "a cat"}).as_object().cloned(), ..Default::default()
                };
                match super::prepare(&api, key, &ask, super::For::Run).await {
                    Ok(super::Prepared::Run { notes, .. }) => notes.iter().filter(|note| note.message.contains("None of the machines chosen for this project")).count(),
                    Ok(_) => panic!("{key} installs something first"),
                    Err(e) => panic!("{key}: {}", e.message),
                }
            };
            machine("other", Booting);
            for (round, anew) in [("first", false), ("second", true)] {
                machine("chosen", Booting);
                assert!(choose(round, &["chosen"]).await.unwrap().status().is_success());
                machine("chosen", Ended);
                assert_eq!(says("vlm-its-own").await, 0);
                if anew {
                    assert!(choose("anew", &["other"]).await.unwrap().status().is_success());
                }
                assert_eq!([says("a-persons").await, says("the-next").await], [usize::from(!anew), 0]);
            }
            api.down().await.unwrap();
        });
    }

    /// An answer comes though its run's end was among the events its reader fell behind, and nothing else has the project open: for a question
    /// Cozy asks itself, one at the Responses endpoint and a summary asked for there, also if the project was moved meanwhile. If the run was
    /// deleted, it ends too.
    #[test]
    fn an_answer_comes_though_its_runs_end_was_missed() {
        use axum::{body::Bytes, extract::{Path, State}, response::IntoResponse as _};
        use base64::Engine as _;
        deep(async {
            let dir = tempfile::tempdir().unwrap();
            let (api, base, id) = film_of(offline(dir.path()), dir.path()).await;
            up_with(&api, rented(dir.path(), "rental", ::api::calcifer::MachineState::Ready), crate::compute_machine::tests::FakeMachine::serving);
            api.machines.watch(&api.calcifer.maintenance_store().machine("rental").unwrap().unwrap());
            let keep = reqwest::Client::new().put(format!("{base}/v1/projects/{id}/machines")).header("idempotency-key", "kept").json(&serde_json::json!({"machines": ["rental"]}));
            assert!(keep.send().await.unwrap().status().is_success());
            let mut film = dir.path().join("film");
            for (asker, meanwhile) in ["Cozy", "app", "summary"].into_iter().flat_map(|asker| ["", "deleted", "moved"].map(|meanwhile| (asker, meanwhile))) {
                let asks_itself = asker == "Cozy";
                let (asking, project, on) = (api.clone(), id.clone(), vec![super::On::Machine("rental".into())]);
                let mut answer = Box::pin(async move {
                    if asks_itself {
                        let backend = crate::vlm::VlmBackend::CalciferRun { api: asking, project_id: Some(project), on, hub: String::new(), agreed: None, target: "qwen4/ask".into(), checkpoint: crate::vlm::default_qwen4_checkpoint().into(), loras: vec![] };
                        let question = crate::vlm::ChatRequest {
                            system: String::new(), user: "a cat".into(), plain: true, images: vec![], max_edge: None, max_tokens: 64, temperature: 0.0, top_p: None, top_k: None, presence_penalty: None,
                            thinking: false, stop: vec![], priority: ::api::machine::Priority::Interactive, allow_rent: false, downloads: Default::default(), cancel: None,
                        };
                        return format!("{:?}", crate::vlm::complete_chat_with_execution(&backend, question).await);
                    }
                    let body = Bytes::from(serde_json::json!({"model": "qwen3/write", "input": "a cat"}).to_string());
                    let reply = match asker {
                        "summary" => crate::responses::compact(State(asking), Path(project), Ok(body)).await.into_response(),
                        _ => crate::responses::create(State(asking), Path(project), Ok(body)).await.into_response(),
                    };
                    let said = String::from_utf8(axum::body::to_bytes(reply.into_body(), 1 << 20).await.unwrap().to_vec()).unwrap();
                    let left = serde_json::from_str::<serde_json::Value>(&said).unwrap()["output"][0]["encrypted_content"].as_str().map(|item| base64::engine::general_purpose::STANDARD.decode(item).unwrap());
                    left.map_or(said, |left| String::from_utf8(left).unwrap())
                });
                let run = tokio::select! {
                    said = &mut answer => panic!("answered before its run ended: {said}"),
                    run = run_that(&api, &id, "is asked", |row| row.state == crate::store::State::Accepted) => run,
                };
                // Not asked for its next event from here on.
                if meanwhile == "moved" {
                    let next = film.with_file_name(format!("moved_{asker}"));
                    std::fs::rename(&film, &next).unwrap();
                    assert_eq!(api.projects.store(&api, next.to_str().unwrap()).await.unwrap().project_id(), id);
                    film = next;
                }
                api.calcifer.ended_here(&run.id, Ok(serde_json::json!({"text": REWRITTEN})));
                while crate::lock(&api.calcifer.run_owners).contains_key(run.id.as_str()) {
                    tokio::time::sleep(std::time::Duration::from_millis(10)).await;
                }
                let deleted = meanwhile == "deleted";
                if deleted {
                    let records = rusqlite::Connection::open(film.join("project.db")).unwrap();
                    assert_eq!(records.execute("DELETE FROM runs WHERE id = ?1", [run.id.as_str()]).unwrap(), 1);
                }
                let other = ::api::ids::RunId::mint([0; 12]);
                for _ in 0..5000 {
                    let _ = api.calcifer.events.send((other.clone(), ::api::calcifer::Event::Waiting { reason: String::new(), gpus: None }));
                }
                api.projects.close_lingering(std::time::Instant::now() + std::time::Duration::from_secs(5));
                let said = tokio::time::timeout(std::time::Duration::from_secs(20), answer).await.expect("it waits for an end that came");
                assert!(said.contains(if deleted { "run_not_found" } else { REWRITTEN }), "{asker}, {meanwhile}: {said}");
                assert!(deleted || !asks_itself || said.contains("rental"), "where it ran, {meanwhile}: {said}");
            }
            api.down().await.unwrap();
        });
    }

    /// The rewriter is given the run's picture also when what was uploaded is gone by then: the run has its own.
    #[test]
    fn a_rewrite_reads_the_picture_its_run_was_given() {
        use base64::Engine as _;
        deep(async {
            let dir = tempfile::tempdir().unwrap();
            let (api, _, id) = film_of(offline(dir.path()), dir.path()).await;
            api.calcifer.maintenance_store().put_machine(&rented(dir.path(), "rental", ::api::calcifer::MachineState::Booting)).unwrap();
            let pixel = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==";
            let picture = super::files::hold(&base64::engine::general_purpose::STANDARD.decode(pixel).unwrap()).unwrap();
            let words = serde_json::json!({"text": "Put image 1 on a beach", "references": [{"key": "it", "role": "reference", "type": "image", "file": picture}]});
            let ask = RunRequest {
                target: "flux.3-klein/image".into(), on: vec![super::On::Machine("rental".into())], project: Some(id.clone()),
                input: serde_json::json!({"prompt": words}).as_object().cloned(), ..Default::default()
            };
            super::request(&api, "beach", ask).await.unwrap();
            std::fs::remove_file(super::files::held(&picture).unwrap()).unwrap();
            assert!(super::files::held(&picture).is_none());
            up(&api, dir.path(), "rental");
            let rewrite = run_that(&api, &id, "rewrites its prompt", rewrites).await;
            assert_eq!(rewrite.inputs.iter().map(|(digest, _)| digest).collect::<Vec<_>>(), [&picture]);
            api.down().await.unwrap();
        });
    }

    /// Two pictures, Mara and a stage: their names, bytes and digests.
    fn pictures() -> [(&'static str, Vec<u8>, String); 2] {
        use base64::Engine as _;
        [
            ("Mara", "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg=="),
            ("Stage", "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="),
        ].map(|(name, picture)| {
            let bytes = base64::engine::general_purpose::STANDARD.decode(picture).unwrap();
            let digest = ::api::ids::Digest::of(&bytes).to_string();
            (name, bytes, digest)
        })
    }

    /// `text` with Mara and the stage as its references, in that order, called `keys`. `edited`: which one has the role.
    fn with_pictures(text: &str, keys: [&str; 2], edited: Option<usize>) -> serde_json::Value {
        let references: Vec<_> = pictures().iter().enumerate().map(|(n, (_, _, file))| {
            serde_json::json!({"key": keys[n], "type": "image", "file": file, "role": if edited == Some(n) { "edit" } else { "reference" }})
        }).collect();
        serde_json::json!({"text": text, "references": references})
    }

    /// The payload that goes to a machine for `prompt`: words are a box's, beside boxes with the two pictures, and an object is a run's.
    /// `as_written`: the model's own. Else its rewriter's.
    async fn sent(tool: &str, prompt: &serde_json::Value, as_written: bool) -> serde_json::Value {
        use serde_json::{Value, json};
        let dir = tempfile::tempdir().unwrap();
        let (api, base, id) = film_of(offline(dir.path()), dir.path()).await;
        up(&api, dir.path(), "rental");
        let kind = if tool.starts_with("minimax-h3/") { "video" } else { "image" };
        let mut nodes = json!({"Shot": {"kind": kind, (tool): {"prompt": prompt.as_str().unwrap_or("A fox")}}});
        for (name, bytes, file) in pictures() {
            super::files::hold_in(&api, &id, &bytes).unwrap();
            nodes[name] = json!({"kind": "image", "takes": [{"file": file}]});
        }
        let post = |route: &str, asked: Value| {
            reqwest::Client::new().post(format!("{base}/v1/projects/{id}/{route}")).header("idempotency-key", route).json(&asked).send()
        };
        let applied = post("apply", json!({"nodes": nodes})).await.unwrap().text().await.unwrap();
        assert!(applied.contains("\"applied\":true"), "{applied}");
        let asking = match (prompt, as_written) {
            (Value::String(_), true) => tokio::spawn(post("runs", json!({"names": ["Shot"], "on": ["rental"], "no_enhance": true}))),
            (Value::String(_), false) => tokio::spawn(post("assets/Shot/enhance", json!({"on": ["rental"]}))),
            _ => tokio::spawn(post("runs/submit", json!({"target": tool, "on": ["rental"], "no_enhance": as_written, "input": {"prompt": prompt}}))),
        };
        let run = run_that(&api, &id, "is sent", |row| match as_written {
            true => row.target.contains(tool) && row.state == crate::store::State::Accepted,
            false => rewrites(row),
        }).await;
        asking.abort();
        let payload = serde_json::from_str(run.spec.payload.as_ref().unwrap().get()).unwrap();
        api.down().await.unwrap();
        payload
    }

    /// One request, by a box and by a run that brings its pictures in its prompt: the rewriter is asked the same, and the model too where
    /// nothing is rewritten (cl-1804).
    #[test]
    fn a_box_and_a_run_send_the_same_request() {
        use serde_json::{Value, json};
        const WORDS: &str = "<Mara> takes the seat of the woman in <edit:Stage>. Nobody but <mara> wears a hat.";
        let read = |payload: &Value| {
            let references = payload["prompt"]["references"].as_array().unwrap().iter();
            (payload["prompt"]["text"].clone(), references.map(|one| (one["file"].clone(), one["role"].clone())).collect::<Vec<_>>())
        };
        deep(async move {
            let (by_box, by_run) = (json!(WORDS), with_pictures(WORDS, ["Mara", "Stage"], None));
            for (tool, words) in [
                ("flux.3-klein/image", "image 2 takes the seat of the woman in image 1. Nobody but image 2 wears a hat."),
                ("ideogram-4-6/image", "image 2 takes the seat of the woman in image 1. Nobody but image 2 wears a hat."),
                ("minimax-h3/generate", "<Mara> takes the seat of the woman in <Stage>. Nobody but <Mara> wears a hat."),
                ("qwen-image-2/image", "<image2> takes the seat of the woman in <image1>. Nobody but <image2> wears a hat."),
                ("minimax-h3-image/generate", "<Picture 2> takes the seat of the woman in <Picture 1>. Nobody but <Picture 2> wears a hat."),
                ("p-h3-image/generate", "<Picture 2> takes the seat of the woman in <Picture 1>. Nobody but <Picture 2> wears a hat."),
            ] {
                let rewriter = sent(tool, &by_box, false).await;
                assert_eq!(sent(tool, &by_run, false).await, rewriter, "{tool}, its rewriter");
                assert_eq!(rewriter["prompt"], WORDS);
                let model = read(&sent(tool, &by_box, true).await);
                assert_eq!(read(&sent(tool, &by_run, true).await), model, "{tool}, itself");
                assert_eq!(model.0, words);
                // As an SDK's types spell it, and as a map.
                if tool.contains("klein") {
                    let [(_, _, mara), (_, _, stage)] = pictures();
                    for references in [
                        json!([{"name": "Mara", "media": mara, "role": null}, {"name": "Stage", "media": stage}]),
                        json!({"Mara": {"media": mara}, "Stage": {"file": stage}}),
                    ] {
                        let by_sdk = json!({"text": WORDS, "references": references});
                        assert_eq!(sent(tool, &by_sdk, false).await, rewriter, "{by_sdk}, its rewriter");
                        assert_eq!(read(&sent(tool, &by_sdk, true).await).0, words, "{by_sdk}");
                    }
                }
            }
        });
    }

    /// Words that hold a label already are for the order their run gives, so that stays, and a name beside one gets its label in it. A run
    /// asked again from what it was sent goes as it is. Two edited pictures are refused before anything is sent, as a box's are.
    #[test]
    fn a_runs_labels_stand_for_the_order_it_gives() {
        deep(async {
            let klein = "flux.3-klein/image";
            // The second one's names look like labels, and the third one's are the labels.
            for (tool, prompt, words) in [
                (klein, with_pictures("<Mara> stands on <edit:Stage>.", ["Mara", "Stage"], None), "image 2 stands on image 1."),
                ("qwen-image-2/image", with_pictures("<image1> stands on <image2>.", ["image1", "image2"], Some(1)), "<image2> stands on <image1>."),
                ("minimax-h3/generate", with_pictures("<mara> stands on <edit:STAGE>.", ["Mara", "Stage"], None), "<mara> stands on <STAGE>."),
            ] {
                let first = sent(tool, &prompt, true).await["prompt"].take();
                assert_eq!((&first["text"], &first["references"][0]["role"]), (&words.into(), &"edit".into()), "{tool}");
                assert_eq!(sent(tool, &first, true).await["prompt"], first, "{tool}, asked again");
            }

            let beside = with_pictures("Put <Mara>'s coat on the person in image 2.", ["Mara", "Stage"], Some(1));
            let mut wanted = beside.clone();
            wanted["text"] = "Put image 1's coat on the person in image 2.".into();
            assert_eq!(sent(klein, &beside, true).await["prompt"], wanted);

            let dir = tempfile::tempdir().unwrap();
            let (api, _, id) = film_of(offline(dir.path()), dir.path()).await;
            up(&api, dir.path(), "rental");
            pictures().iter().for_each(|(_, bytes, _)| drop(super::files::hold_in(&api, &id, bytes).unwrap()));
            let input = serde_json::json!({"prompt": with_pictures("<edit:Mara> on <edit:Stage>.", ["Mara", "Stage"], None)}).as_object().cloned();
            let ask = RunRequest { target: klein.into(), on: vec![super::On::Machine("rental".into())], project: Some(id), input, ..Default::default() };
            assert_eq!(super::request(&api, "two", ask).await.unwrap_err().code, "multiple_edit_targets");
            api.down().await.unwrap();
        });
    }

    /// The files under `dir`, but not `but`, that hold one of `texts`.
    fn traces(dir: &std::path::Path, but: &std::path::Path, texts: &[&str]) -> Vec<(String, std::path::PathBuf)> {
        let mut found = vec![];
        for entry in std::fs::read_dir(dir).unwrap().flatten().filter(|entry| entry.path().as_path() != but) {
            let (path, Ok(kind)) = (entry.path(), entry.file_type()) else { continue };
            if kind.is_dir() { found.extend(traces(&path, but, texts)); }
            if !kind.is_file() { continue }
            let held = String::from_utf8_lossy(&std::fs::read(&path).unwrap_or_default()).into_owned();
            found.extend(texts.iter().filter(|text| held.contains(**text)).map(|text| ((*text).to_owned(), path.clone())));
        }
        found
    }

    /// A shot of a minute being made, asked on the machine "rental".
    struct Shooting {
        api: std::sync::Arc<crate::api::Api>,
        base: String,
        id: String,
        run: ::api::ids::RunId,
        told: std::collections::BTreeMap<&'static str, std::sync::Arc<crate::compute_machine::tests::Told>>,
    }

    impl Shooting {
        /// The frame each segment of it ends at.
        const ENDS: [u32; 5] = [294, 583, 872, 1161, 1450];

        fn hash(bytes: &str) -> String {
            format!("sha256:{}", hex::encode(<sha2::Sha256 as sha2::Digest>::digest(bytes)))
        }

        /// Its description is divided already. `placed`: when "rental" is lost it may go to "second".
        async fn begun(dir: &std::path::Path, placed: bool) -> Self {
            Self::begun_by(dir, placed, false, &[]).await
        }

        /// Asked by `cozy run`, or `boxed`: by Render on a box. The fox is out of the picture as the segments `away` end.
        async fn begun_by(dir: &std::path::Path, placed: bool, boxed: bool, away: &[usize]) -> Self {
            Self::begun_in(dir, film_of(offline(dir), dir).await, placed, boxed, away).await
        }

        /// In project `id` of `api`, served at `base`.
        async fn begun_in(dir: &std::path::Path, (api, base, id): (std::sync::Arc<crate::api::Api>, String, String), placed: bool, boxed: bool, away: &[usize]) -> Self {
            use crate::compute_machine::tests::FakeMachine;
            let mut told = std::collections::BTreeMap::new();
            for name in ["rental", "second"] {
                let address = format!("in-process://{name}");
                let machine = FakeMachine::serving(&address);
                told.insert(name, machine.told.clone());
                let endpoint = crate::store::Endpoint { worker_id: name.into(), address, addresses: vec![], pin: [0; 32] };
                let row = crate::store::MachineRow { endpoint: Some(endpoint), ..rented(dir, name, ::api::calcifer::MachineState::Ready) };
                api.calcifer.put_machine_with_link(&row, crate::link::Link::from_machine(std::sync::Arc::new(machine))).unwrap();
                api.machines.watch(&api.calcifer.maintenance_store().machine(name).unwrap().unwrap());
            }
            let keep = reqwest::Client::new().put(format!("{base}/v1/projects/{id}/machines")).header("idempotency-key", "kept").json(&serde_json::json!({"machines": ["rental", "second"]}));
            assert!(keep.send().await.unwrap().status().is_success());
            if boxed {
                return Self { api, base, id, run: ::api::ids::RunId::mint([0; 12]), told }.beside("Walk", away).await;
            }
            let ask = RunRequest {
                target: "minimax-h3/generate".into(), on: vec![super::On::Machine("rental".into())], project: Some(id.clone()),
                input: serde_json::json!({"prompt": "A fox runs through snow.", "duration_s": 60, "seed": 7}).as_object().cloned(), ..Default::default()
            };
            let asked = if placed { super::request_vlm(&api, "minute", ask, true).await.unwrap() } else { super::request(&api, "minute", ask).await.unwrap() };
            assert!(asked.notes.iter().any(|note| note.message.contains("in 5 segments")), "{:?}", asked.notes);
            Self { api, base, id, run: asked.run.id, told }.divided(away).await
        }

        /// The same words and seed again, of box `name`.
        async fn beside(&self, name: &str, away: &[usize]) -> Self {
            let is_one = |row: &crate::store::RunRow| row.target.contains("minimax-h3/generate");
            let store = || self.api.calcifer.project_store(&self.id).unwrap();
            let had: Vec<_> = store().runs(&crate::store::RunFilter { limit: 9, ..Default::default() }).unwrap().0.into_iter().filter(is_one).map(|row| row.id).collect();
            for (route, asked) in [
                ("assets", serde_json::json!({"name": name, "exact": true, "tool": "minimax-h3/generate", "fields": {"prompt": "A fox runs through snow.", "duration_s": 60}})),
                ("runs", serde_json::json!({"names": [name], "on": ["rental"], "seeds": [7]})),
            ] {
                let answer = reqwest::Client::new().post(format!("{}/v1/projects/{}/{route}", self.base, self.id)).header("idempotency-key", format!("{route}-{name}")).json(&asked).send().await.unwrap();
                assert!(answer.status().is_success(), "{route}: {}", answer.text().await.unwrap());
            }
            let run = run_that(&self.api, &self.id, "is the box's", |row| is_one(row) && !had.contains(&row.id)).await.id;
            Self { api: self.api.clone(), base: self.base.clone(), id: self.id.clone(), run, told: self.told.clone() }.divided(away).await
        }

        async fn divided(self, away: &[usize]) -> Self {
            let divide = run_that(&self.api, &self.id, "divides", |row| row.target.contains("prompt-enhancer/divide") && row.state == crate::store::State::Accepted).await;
            let given: serde_json::Value = serde_json::from_str(divide.spec.payload.as_ref().unwrap().get()).unwrap();
            assert_eq!(given["segments"].as_array().unwrap().len(), 5, "{given}");
            let there = |n: usize| if away.contains(&n) { vec![] } else { vec!["the red fox"] };
            let segments: Vec<_> = (1..=5)
                .map(|n| serde_json::json!({"happens": format!("Step {n}"), "ends": format!("It stops at {n}"), "in_picture": there(n), "place_in_picture": true})).collect();
            self.api.calcifer.ended_here(&divide.id, Ok(serde_json::json!({"same": {"people": ["A red fox"], "place": "Deep snow"}, "segments": segments, "warnings": ["A line is lost."]})));
            self
        }

        /// What the file of its film so far says.
        fn film(&self) -> String {
            use crate::store::RunJournal as _;
            let path = self.store().output(self.run.as_str(), "video", 0).unwrap().unwrap().path.unwrap();
            std::fs::read_to_string(crate::project::vault::resolve_path(&path).unwrap()).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        }

        /// Its project's files hold film `n`, and no other.
        async fn only_film(&self, n: usize) {
            let files = crate::project::vault::resolve_path(crate::project::of_landing(&self.row().out_dir).unwrap()).unwrap().join("files");
            let films = || std::fs::read_dir(&files).unwrap().filter_map(|file| std::fs::read_to_string(file.unwrap().path()).ok()).filter(|text| text.starts_with("film")).collect::<Vec<_>>();
            let tidy = tokio::time::timeout(std::time::Duration::from_secs(20), async {
                while films() != [format!("film {n}")] { tokio::time::sleep(std::time::Duration::from_millis(20)).await; }
            });
            assert!(tidy.await.is_ok(), "{:?}", films());
        }

        fn store(&self) -> crate::store::RunStore<'_> {
            crate::store::RunStore::Project(self.api.calcifer.project_store(&self.id).unwrap())
        }

        fn row(&self) -> crate::store::RunRow {
            use crate::store::RunJournal as _;
            self.store().run(self.run.as_str()).unwrap().unwrap()
        }

        fn settle(&self, outcome: ::api::machine::Outcome) {
            self.settle_run(&self.run, outcome);
        }

        fn settle_run(&self, run: &::api::ids::RunId, outcome: ::api::machine::Outcome) {
            use crate::store::RunJournal as _;
            let events = self.store().settle(run.as_str(), &outcome, 1).unwrap();
            self.api.calcifer.publish(run, events);
            self.api.calcifer.wake(run);
        }

        /// Its segment `n` is with a machine, as the run's `attempt`: it goes on from the segment before.
        async fn sent(&self, n: usize, attempt: u32) -> crate::store::RunRow {
            let sent = run_that(&self.api, &self.id, "is sent", |row| row.id == self.run && row.state == crate::store::State::Accepted && row.attempt == attempt).await;
            let payload: serde_json::Value = serde_json::from_str(sent.spec.payload.as_ref().unwrap().get()).unwrap();
            let words = sent_prompt(&sent);
            assert!(words.contains(&format!("Step {n}.")) && words.contains("A red fox") && words.contains(". Deep snow."), "{words}");
            assert_eq!(payload["seed"], ::api::calcifer::goes::segment_seed(7, n - 1));
            if n > 1 {
                assert_eq!(payload["pickup"]["out_frame"], Self::ENDS[n - 2], "{payload}");
                let film = Self::hash(&format!("film {}", n - 1));
                assert_eq!(payload["pickup"]["take"]["file"], film);
                assert!(sent.inputs.iter().any(|(input, _)| input.to_string() == film), "segment {n} doesn't bring the film");
            }
            sent
        }

        /// Segment `n`, `sent` to its machine, is made there. What `slow` names of it comes here only once it's told to (`arrive`).
        fn makes(&self, n: usize, sent: &crate::store::RunRow, slow: &[&str]) {
            let told = &self.told[sent.machine.as_deref().unwrap()];
            let made = ["video", "latents"].map(|output| {
                let bytes = format!("{} {n}", if output == "video" { "film" } else { output });
                let key = (sent.sent_id().as_str().to_owned(), output.to_owned());
                if slow.contains(&output) {
                    told.slow.send_modify(|slow| drop(slow.insert(key.clone())));
                }
                told.made.lock().unwrap().insert(key, bytes.clone().into());
                let media_type = if output == "video" { "video/mp4" } else { "application/x-safetensors" };
                ::api::machine::Product { output: output.into(), rev: 1, length: bytes.len() as u64, digest: Self::hash(&bytes), media_type: media_type.into(), ..Default::default() }
            });
            let result = serde_json::json!({"video": {"num_frames": Self::ENDS[n - 1]}}).to_string();
            self.settle(::api::machine::Outcome { status: "succeeded".into(), result: ::api::machine::Json::parse(result).ok(), outputs: made.into(), execution_ms: 100, ..Default::default() });
        }

        /// Output `name` is here, and it's `bytes`.
        async fn here(&self, name: &str, index: usize, bytes: &str) {
            use crate::store::RunJournal as _;
            let landed = || self.store().output(self.run.as_str(), name, index as u32).unwrap().is_some_and(|item| item.exported_rev == Some(item.rev) && item.digest == Self::hash(bytes));
            tokio::time::timeout(std::time::Duration::from_secs(60), async {
                while !landed() { tokio::time::sleep(std::time::Duration::from_millis(20)).await; }
            }).await.unwrap_or_else(|_| panic!("{name} {index} isn't here"));
        }

        /// What looks for the fox in its film so far.
        async fn finder(&self) -> crate::store::RunRow {
            run_that(&self.api, &self.id, "looks for the fox", |row| row.target.contains("character/find_in_video") && row.state == crate::store::State::Accepted).await
        }

        /// `finder` finds the place, its first picture, and the fox, its second.
        fn finds(&self, finder: &crate::store::RunRow) {
            self.finds_as(finder, "a still");
        }

        /// Both are `picture`.
        fn finds_as(&self, finder: &crate::store::RunRow, picture: &'static str) {
            self.told["rental"].made.lock().unwrap().insert((finder.sent_id().as_str().to_owned(), "pictures".into()), picture.into());
            let still = |index| ::api::machine::Product {
                output: "pictures".into(), index, rev: 1, length: picture.len() as u64, digest: Self::hash(picture), media_type: "image/webp".into(), ..Default::default()
            };
            let result = ::api::machine::Json::parse(r#"{"of": [1, 0]}"#).ok();
            self.settle_run(&finder.id, ::api::machine::Outcome { status: "succeeded".into(), result, outputs: vec![still(1), still(2)], ..Default::default() });
        }

        /// Both pictures of `finder` have landed.
        async fn landed(&self, finder: &::api::ids::RunId) {
            use crate::store::RunJournal as _;
            let landed = |index| self.store().output(finder.as_str(), "pictures", index).unwrap().is_some_and(|item| item.exported_rev == Some(item.rev));
            tokio::time::timeout(std::time::Duration::from_secs(60), async {
                while !(landed(1) && landed(2)) { tokio::time::sleep(std::time::Duration::from_millis(20)).await; }
            }).await.unwrap_or_else(|_| panic!("the pictures of {finder} haven't landed"));
        }

        fn arrive(&self) {
            self.told.values().for_each(|told| told.slow.send_modify(|slow| slow.clear()));
        }

        /// It ended with `count` segments: their film is its video, and what it says of itself is theirs.
        async fn ended(&self, count: usize, latents: &[usize]) -> ::api::calcifer::Run {
            let ended = run_that(&self.api, &self.id, "ends", |row| row.id == self.run && row.state == crate::store::State::Settled).await;
            let ended = self.api.calcifer.record(&ended).unwrap();
            assert_eq!(ended.status, ::api::calcifer::Status::Completed, "{:?}", ended.reason);
            let read = |output: &::api::calcifer::OutputItem| std::fs::read_to_string(output.path.as_ref().unwrap_or_else(|| panic!("{} isn't here", output.name))).unwrap();
            assert_eq!(ended.output.iter().filter(|output| output.name == "video").map(read).collect::<Vec<_>>(), [format!("film {count}")]);
            let kept = ended.output.iter().filter(|output| output.name == ::api::calcifer::goes::LATENTS);
            assert_eq!(kept.map(read).collect::<Vec<_>>(), latents.iter().map(|n| format!("latents {n}")).collect::<Vec<_>>());
            assert!(ended.output.iter().all(|output| output.name != ::api::calcifer::goes::FILM));
            let result = ended.result.as_ref().unwrap();
            assert_eq!(result["seams"], serde_json::json!(Self::ENDS[..count - 1]));
            assert_eq!(result["shot"]["segments"].as_array().unwrap().len(), count);
            assert_eq!(result["shot"]["segments"][count - 1]["prompt"], format!("Step {count}"));
            assert_eq!(ended.execution_ms, Some(count as u64 * 100));
            let short = ended.warnings.iter().find(|warning| warning.code == ::api::calcifer::goes::SHORT).map(|warning| warning.message.as_str());
            assert_eq!((ended.short(), short.is_some_and(|said| said.contains(&format!("of the 60 s asked for ({count} of 5 segments)")))), (count < 5, count < 5), "{short:?}");
            assert!(ended.warnings.iter().any(|warning| warning.message == "A line is lost."), "{:?}", ended.warnings);
            ended
        }

        fn lost(&self) {
            self.api.calcifer.machine_ended("rental", "rental shut down").unwrap();
        }
    }

    // TRIAL ONLY (xs-300): two takes of a long shot and another box, asked for together before an update.
    const TAKES: &str = "/tmp/xs300-takes";

    fn takes_scenes() -> Vec<(String, u32)> { (1..=8).flat_map(|round| ["starting", "dividing"].map(|scene| (format!("{scene}-{round}"), round))).collect() }

    fn takes_machine(api: &std::sync::Arc<crate::api::Api>, dir: &std::path::Path, serves: bool) -> std::sync::Arc<crate::compute_machine::tests::Told> {
        use crate::compute_machine::tests::FakeMachine;
        let address = "in-process://rental".to_owned();
        let machine = FakeMachine::serving(&address);
        let told = machine.told.clone();
        if !serves {
            api.calcifer.maintenance_store().put_machine(&rented(dir, "rental", ::api::calcifer::MachineState::Booting)).unwrap();
            return told;
        }
        let endpoint = crate::store::Endpoint { worker_id: "rental".into(), address, addresses: vec![], pin: [0; 32] };
        let row = crate::store::MachineRow { endpoint: Some(endpoint), ..rented(dir, "rental", ::api::calcifer::MachineState::Ready) };
        api.calcifer.put_machine_with_link(&row, crate::link::Link::from_machine(std::sync::Arc::new(machine))).unwrap();
        api.machines.watch(&api.calcifer.maintenance_store().machine("rental").unwrap().unwrap());
        told
    }

    fn takes_runs(api: &crate::api::Api, id: &str) -> Vec<crate::store::RunRow> {
        use crate::store::RunJournal as _;
        let mut all = api.calcifer.project_store(id).unwrap().runs(&crate::store::RunFilter { limit: 50, ..Default::default() }).unwrap().0;
        all.sort_by_key(|run| run.number);
        all
    }

    fn takes_said(api: &crate::api::Api, id: &str, when: &str) {
        for run in takes_runs(api, id) {
            let goes = api.calcifer.prompt(&run).ok().and_then(|prompt| prompt.goes).map(|goes| (goes.count(), goes.divide, goes.made.len()));
            eprintln!("SEEN {when}: {} {} {:?} attempt {} goes {goes:?} {:?}", run.number, run.target, run.state, run.attempt, run.reason.as_ref().map(|why| &why.message));
        }
    }

    /// `scene`: "starting", its rental isn't up yet and all of it is queued; "dividing", Qwen4 is at the first words.
    #[test]
    fn takes_are_asked_for() {
        deep(async {
            for scene in takes_scenes() {
                let (scene, round) = (scene.0.as_str(), scene.1);
                let dir = std::path::Path::new(TAKES).join(scene);
                std::fs::create_dir_all(&dir).unwrap();
                let (api, base, id) = film_of(offline(&dir), &dir).await;
                takes_machine(&api, &dir, { let _ = round; scene.starts_with("dividing") });
                let post = async |route: &str, key: &str, body: serde_json::Value| {
                    let answer = reqwest::Client::new().post(format!("{base}/v1/projects/{id}/{route}")).header("idempotency-key", key).json(&body).send().await.unwrap();
                    let (status, words) = (answer.status(), answer.text().await.unwrap());
                    assert!(status.is_success(), "{route}: {words}");
                };
                post("assets", "long", serde_json::json!({"name": "Long", "exact": true, "tool": "minimax-h3/generate", "fields": {"prompt": "A fox runs through snow.", "duration_s": 30}})).await;
                post("assets", "boat", serde_json::json!({"name": "Boat", "exact": true, "tool": "minimax-h3/generate", "fields": {"prompt": "A boat leaves the quay.", "duration_s": 5}})).await;
                post("runs", "asked", serde_json::json!({"names": ["Long", "Boat"], "n": 2, "on": ["rental"], "no_enhance": false})).await;
                tokio::time::sleep(std::time::Duration::from_secs(6)).await;
                takes_said(&api, &id, scene);
                std::fs::write(dir.join("id"), &id).unwrap();
                api.down().await.unwrap();
            }
        });
    }

    #[test]
    fn takes_go_on() {
        deep(async {
            let mut wrong = vec![];
            for scene in takes_scenes() {
                let (scene, round) = (scene.0.as_str(), scene.1);
                let dir = std::path::Path::new(TAKES).join(scene);
                let id = std::fs::read_to_string(dir.join("id")).unwrap();
                let api = offline(&dir);
                let base = served(&api).await;
                let told = takes_machine(&api, &dir, true);
                crate::project::resume(&api);
                let (mut done, mut divided) = (std::collections::BTreeSet::new(), 0);
                let mut words: std::collections::BTreeMap<u64, Vec<(u32, String)>> = Default::default();
                let begun = std::time::Instant::now();
                let mut quiet = std::time::Instant::now();
                let over = || api.calcifer.project_store(&id).is_ok() && { let all = takes_runs(&api, &id); all.iter().all(|run| run.state == crate::store::State::Settled) && all.iter().filter(|run| run.target.contains("minimax-h3/generate")).count() >= 4 };
                while begun.elapsed().as_secs() < 150 && quiet.elapsed().as_secs() < if over() { 4 } else { 25 } {
                    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                    if api.calcifer.project_store(&id).is_err() { continue }
                    for run in takes_runs(&api, &id) {
                        if run.state != crate::store::State::Accepted || !done.insert((run.number, run.attempt)) { continue }
                        quiet = std::time::Instant::now();
                        let payload: serde_json::Value = serde_json::from_str(run.spec.payload.as_ref().unwrap().get()).unwrap();
                        if run.target.contains("prompt-enhancer/divide") {
                            // Others that wait have time to go without theirs.
                            tokio::time::sleep(std::time::Duration::from_millis([3000, 0, 700, 1500][round as usize % 4])).await;
                            divided += 1;
                            let segments: Vec<_> = (1..=payload["segments"].as_array().unwrap().len())
                                .map(|n| serde_json::json!({"happens": format!("Words {divided} step {n}"), "ends": format!("It stops at {n}"), "in_picture": ["the red fox"], "place_in_picture": true})).collect();
                            api.calcifer.ended_here(&run.id, Ok(serde_json::json!({"same": {"people": ["A red fox"], "place": "Deep snow"}, "segments": segments, "warnings": []})));
                            continue;
                        }
                        if run.target.contains("prompt-enhancer") {
                            let of = payload["prompt"].as_str().map(str::to_owned).unwrap_or_else(|| payload["prompt"].to_string());
                            api.calcifer.ended_here(&run.id, Ok(serde_json::json!({"prompt": format!("Rewritten {}: {of}", run.number), "enhanced_prompt": format!("Rewritten {}: {of}", run.number)})));
                            continue;
                        }
                        words.entry(run.number).or_default().push((run.attempt, sent_prompt(&run)));
                        let made = ["video", "latents"].map(|output| {
                            let bytes = format!("{output} of run {} go {}", run.number, run.attempt);
                            told.made.lock().unwrap().insert((run.sent_id().as_str().to_owned(), output.to_owned()), bytes.clone().into());
                            let media_type = if output == "video" { "video/mp4" } else { "application/x-safetensors" };
                            ::api::machine::Product { output: output.into(), rev: 1, length: bytes.len() as u64, digest: Shooting::hash(&bytes), media_type: media_type.into(), ..Default::default() }
                        });
                        let goes = api.calcifer.prompt(&run).unwrap().goes;
                        let ends = goes.as_ref().map_or(120, |_| serde_json::from_value::<Vec<u32>>(serde_json::json!([294, 583, 720])).unwrap()[(words[&run.number].len() - 1).min(2)]);
                        let result = serde_json::json!({"video": {"num_frames": ends}}).to_string();
                        use crate::store::RunJournal as _;
                        let outputs = if goes.is_some() { made.to_vec() } else { made[..1].to_vec() };
                        let outcome = ::api::machine::Outcome { status: "succeeded".into(), result: ::api::machine::Json::parse(result).ok(), outputs, execution_ms: 100, ..Default::default() };
                        // Every other round its film is on its way here for a while.
                        if goes.is_some() && round % 2 == 1 {
                            let key = (run.sent_id().as_str().to_owned(), "video".to_owned());
                            told.slow.send_modify(|slow| drop(slow.insert(key.clone())));
                            let told = told.clone();
                            tokio::spawn(async move { tokio::time::sleep(std::time::Duration::from_millis(1500)).await; told.slow.send_modify(|slow| drop(slow.remove(&key))) });
                        }
                        // Nothing is on its way there as it's noted that this is made: from then on, nobody may ask for it.
                        let (.., sending) = api.calcifer.machine("rental").unwrap();
                        let _none_goes = sending.lock().await;
                        told.sent.lock().unwrap().push(format!("MADE {}", run.sent_id().as_str()));
                        let events = api.calcifer.project_store(&id).unwrap().settle(run.id.as_str(), &outcome, 1).unwrap();
                        api.calcifer.publish(&run.id, events);
                        api.calcifer.wake(&run.id);
                    }
                }
                takes_said(&api, &id, &format!("{scene}, after"));
                for (run, all) in &words { for (attempt, said) in all { eprintln!("SEEN {scene} words of {run}, go {attempt}: {}", said.replace('\n', " ").chars().take(240).collect::<String>()); } }
                let sent = told.sent.lock().unwrap().clone();
                let named: std::collections::BTreeMap<String, String> = takes_runs(&api, &id).iter().map(|run| {
                    let long = api.calcifer.prompt(run).is_ok_and(|prompt| prompt.goes.is_some());
                    (run.id.as_str().to_owned(), format!("{}{}", if long { "Long" } else if run.target.contains("generate") { "Boat" } else if run.target.contains("divide") { "divide" } else { "rewrite" }, run.number))
                }).collect();
                let (mut order, mut seen, mut over, mut films) = (vec![], std::collections::BTreeSet::new(), std::collections::BTreeSet::new(), std::collections::BTreeMap::new());
                for one in &sent {
                    let made = one.strip_prefix("MADE ");
                    let id = made.unwrap_or(one);
                    let (run, part) = id.split_once('~').unwrap_or((id, "1"));
                    let part = format!("{} part {part}", named.get(run).map_or(run, String::as_str));
                    if made.is_some() { *films.entry(part.clone()).or_insert(0) += 1; over.insert(id); order.push(format!("[made {part}]")); continue }
                    if over.contains(id) { wrong.push(format!("{scene}: {part} was asked for after it was made")); order.push(format!("{part} AFTER IT WAS MADE")); continue }
                    order.push(if seen.insert(id) { part } else { format!("{part} (again)") });
                }
                eprintln!("ORDER {scene}: {}", order.join(" > "));
                if films.values().any(|count| *count != 1) || films.keys().filter(|part| part.starts_with("Long")).count() != 6 { wrong.push(format!("{scene}: films {films:?}")); }
                let http = reqwest::Client::new();
                for (name, long) in [("Long", true), ("Boat", false)] {
                    let page: serde_json::Value = http.get(format!("{base}/v1/projects/{id}/assets/{name}")).send().await.unwrap().json().await.unwrap();
                    let takes = page["asset"]["prefixes"].as_array().cloned().unwrap_or_default();
                    let films: Vec<String> = takes.iter().filter_map(|take| std::fs::read_to_string(dir.join("film").join(take["main"]["path"].as_str()?)).ok()).collect();
                    eprintln!("SEEN {scene} {name}: {} takes, films {films:?}", takes.len());
                    let different: std::collections::BTreeSet<_> = films.iter().collect();
                    if takes.len() != 2 || different.len() != 2 { wrong.push(format!("{scene} {name}: {} takes, films {films:?}: {page}", takes.len()).chars().take(900).collect()); }
                    if long {
                        let mut whose = std::collections::BTreeSet::new();
                        let longs: Vec<_> = takes_runs(&api, &id).into_iter().filter(|run| run.target.contains("minimax-h3/generate") && api.calcifer.prompt(run).unwrap().goes.is_some()).collect();
                        if longs.len() != 2 { wrong.push(format!("{scene}: {} long runs", longs.len())); }
                        for run in longs {
                            let said = words.get(&run.number).cloned().unwrap_or_default();
                            let mine = (1..=9).find(|k| said.iter().enumerate().all(|(at, (_, words))| words.contains(&format!("Words {k} step {}.", at + 1)))).filter(|_| !said.is_empty());
                            let count = api.calcifer.prompt(&run).unwrap().goes.unwrap().count();
                            match mine { Some(k) if said.len() == count && whose.insert(k) => {} _ => wrong.push(format!("{scene}: run {} of {count} goes had {} with {mine:?}: {said:?}", run.number, said.len()).chars().take(700).collect()) }
                        }
                    }
                }
                api.down().await.unwrap();
            }
            for one in &wrong { eprintln!("WRONG {one}"); }
            assert!(wrong.is_empty(), "{} things are wrong", wrong.len());
            eprintln!("ALL OK");
        });
    }

    fn said_short(run: &::api::calcifer::Run) -> &str {
        run.warnings.iter().find(|warning| warning.code == ::api::calcifer::goes::SHORT).map_or("", |warning| warning.message.as_str())
    }

    /// A minute is one run: its description is divided once, each segment is sent from the end of the one before, and the film so far and
    /// what each segment left are here before the next goes. Stopped, or its machine lost, it ends with the segments that are done.
    #[test]
    fn a_shot_longer_than_its_model_makes_is_one_run_of_several() {
        deep(async {
            for ending in ["made", "stopped", "lost"] {
                let dir = tempfile::tempdir().unwrap();
                let shot = Shooting::begun(dir.path(), false).await;
                let goes = if ending == "made" { 5 } else { 2 };
                for n in 1..=goes {
                    let sent = shot.sent(n, n as u32).await;
                    if n > 1 {
                        let payload: serde_json::Value = serde_json::from_str(sent.spec.payload.as_ref().unwrap().get()).unwrap();
                        let latents = Shooting::hash(&format!("latents {}", n - 1));
                        assert_eq!(payload["pickup"]["take"]["latents"], latents);
                        assert!(sent.inputs.iter().any(|(input, _)| input.to_string() == latents), "segment {n} doesn't bring its latents");
                    }
                    shot.makes(n, &sent, &[]);
                }
                if ending != "made" {
                    shot.sent(3, 3).await;
                }
                match ending {
                    "stopped" => {
                        shot.api.calcifer.cancel(&shot.run).unwrap();
                        shot.settle(::api::machine::Outcome { status: "canceled".into(), execution_ms: 7, ..Default::default() });
                    }
                    "lost" => shot.lost(),
                    _ => {}
                }
                let ended = shot.ended(goes, &(1..=goes).collect::<Vec<_>>()).await;
                assert!(ended.retry.is_none());
                assert_eq!(said_short(&ended).contains("rental shut down"), ending == "lost", "{}", said_short(&ended));
                // Asked again, it's the whole shot again, in the words that were typed.
                let row = shot.row();
                assert_eq!(row.outcome.as_ref().unwrap().execution_ms, 100, "{ending}: what the next one is estimated by");
                let again = super::asked(&row, &shot.api.calcifer.prompt(&row).unwrap()).unwrap();
                assert_eq!((&again.input["duration_s"], &again.input["prompt"]["text"]), (&serde_json::json!(60), &serde_json::json!("A fox runs through snow.")));
                shot.api.down().await.unwrap();
            }
        });
    }

    /// Whoever is out of the picture as a segment ends, and in it again later, is looked for in the film so far, and that segment is shown
    /// them, no other. If they can't be found, it goes without, and the run says so.
    #[test]
    fn who_comes_back_into_a_shot_is_shown_out_of_its_film() {
        deep(async {
            for found in [true, false] {
                let dir = tempfile::tempdir().unwrap();
                let shot = Shooting::begun_by(dir.path(), false, false, &[2]).await;
                shot.makes(1, &shot.sent(1, 1).await, &[]);
                shot.makes(2, &shot.sent(2, 2).await, &[]);
                let finder = shot.finder().await;
                let waits = shot.api.calcifer.record(&shot.row()).unwrap().waiting;
                assert_eq!(waits.as_deref(), Some("looking for A red fox in the film so far, for segment 3 of 5"));
                let asked: serde_json::Value = serde_json::from_str(finder.spec.payload.as_ref().unwrap().get()).unwrap();
                let look: Vec<_> = asked["look_for"].as_array().unwrap().iter()
                    .map(|one| (one["looks"].as_str().unwrap(), one["place"].as_bool().unwrap(), one["from_s"].as_f64().unwrap(), one["until_s"].as_f64().unwrap())).collect();
                assert_eq!(look, [("A red fox", false, 0.0, 583.0 / 24.0), ("Deep snow", true, 0.0, 583.0 / 24.0)]);
                assert_eq!(asked["video"], Shooting::hash("film 2"));

                match found {
                    true => shot.finds(&finder),
                    false => shot.settle_run(&finder.id, ::api::machine::Outcome { status: "failed".into(), ..Default::default() }),
                }
                let third = shot.sent(3, 3).await;
                let payload = |row: &crate::store::RunRow| serde_json::from_str::<serde_json::Value>(row.spec.payload.as_ref().unwrap().get()).unwrap();
                let shown = payload(&third)["prompt"]["references"].as_array().cloned().unwrap_or_default();
                let brings = |row: &crate::store::RunRow| row.inputs.iter().any(|(input, _)| input.to_string() == Shooting::hash("a still"));
                let names: Vec<_> = shown.iter().map(|one| (one["key"].as_str().unwrap(), one["role"].as_str().unwrap())).collect();
                assert_eq!((names, brings(&third)), if found { (vec![("red fox", "returns"), ("setting", "returns")], true) } else { (vec![], false) });
                assert_eq!(sent_prompt(&third).contains("A red fox, <red fox>. Deep snow. The place is <setting>."), found, "{}", sent_prompt(&third));
                let said = shot.api.calcifer.record(&shot.row()).unwrap().warnings;
                assert_eq!(said.iter().any(|warning| warning.code == "shot_still" && warning.message.starts_with("No picture of A red fox was found")), !found, "{said:?}");

                shot.makes(3, &third, &[]);
                let fourth = shot.sent(4, 4).await;
                assert!(payload(&fourth)["prompt"]["references"].as_array().is_none_or(Vec::is_empty) && !brings(&fourth));
                shot.api.down().await.unwrap();
            }
        });
    }

    /// `count` files hold one of `texts` under `root`, all staged for a run.
    async fn staged_only(root: &std::path::Path, texts: &[&str], count: usize) {
        let mut found = vec![];
        for _ in 0..1000 {
            found = traces(root, root, texts);
            if found.len() == count && found.iter().all(|(_, path)| path.starts_with(root.join(".vault-inputs"))) {
                return;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        panic!("{texts:?}: {found:?}");
    }

    /// The stills are in the project only until the segment they're for has them, and staged for it only until the shot ends, as is the film
    /// it goes on from. Once its box is deleted for good, nothing of the shot is left.
    #[test]
    fn the_stills_of_a_shot_are_gone_before_its_film_is() {
        deep(async {
            for boxed in [false, true] {
                let dir = tempfile::tempdir().unwrap();
                let shot = Shooting::begun_by(dir.path(), false, boxed, &[4]).await;
                for n in 1..=4 {
                    shot.makes(n, &shot.sent(n, n as u32).await, &[]);
                }
                shot.finds(&shot.finder().await);
                let fifth = shot.sent(5, 5).await;
                let root = crate::project::vault::resolve_path(crate::project::of_landing(&shot.row().out_dir).unwrap()).unwrap();
                let here = |texts: &[&str]| traces(&root, &root, texts);
                staged_only(&root, &["a still"], 1).await;
                if !boxed {
                    // A person has the same film searched meanwhile: those pictures are theirs.
                    let look = serde_json::json!([{"looks": "a fox", "place": false, "from_s": 0, "until_s": 5}]);
                    let input = serde_json::json!({"video": Shooting::hash("film 4"), "look_for": look}).as_object().cloned();
                    let ask = RunRequest { target: "_/character/find_in_video".into(), on: vec![super::On::Machine("rental".into())], project: Some(shot.id.clone()), input, ..Default::default() };
                    let mine = super::request(&shot.api, "mine", ask).await.unwrap().run.id;
                    shot.finds_as(&run_that(&shot.api, &shot.id, "is sent", |row| row.id == mine && row.state == crate::store::State::Accepted).await, "my picture");
                    shot.landed(&mine).await;
                }
                shot.makes(5, &fifth, &[]);
                shot.ended(5, &[1, 2, 3, 4, 5]).await;
                // What a person's own run read stays with that run.
                staged_only(&root, if boxed { &["a still", "film 4"] } else { &["a still"] }, 0).await;
                assert!(!here(&["film 5"]).is_empty());
                assert_eq!(here(&["my picture"]).is_empty(), boxed);
                if boxed {
                    let deleted = reqwest::Client::new().delete(format!("{}/v1/projects/{}/assets/Walk", shot.base, shot.id)).header("idempotency-key", "gone").send().await.unwrap();
                    assert!(deleted.status().is_success(), "{}", deleted.text().await.unwrap());
                    crate::project::purge::past_undo(&root).await;
                    assert_eq!(here(&["a still", "film 4", "film 5", "latents 5"]), []);
                }
                shot.api.down().await.unwrap();
            }
        });
    }

    /// A box is deleted while its last segment is made. The film it ends with is that box's: it's back with Undo, whenever that is, and gone with
    /// the box if nobody wants it back. A new box of its name doesn't get it.
    #[test]
    fn a_film_that_ends_after_its_box_was_deleted_goes_and_comes_back_with_it() {
        deep(async {
            for (undone, another) in [(None, false), (None, true), (Some("before"), false), (Some("after"), false)] {
                let dir = tempfile::tempdir().unwrap();
                let shot = Shooting::begun_by(dir.path(), false, true, &[]).await;
                for n in 1..=4 {
                    shot.makes(n, &shot.sent(n, n as u32).await, &[]);
                }
                let fifth = shot.sent(5, 5).await;
                let root = crate::project::vault::resolve_path(crate::project::of_landing(&shot.row().out_dir).unwrap()).unwrap();
                // What a person put there themselves is no run's.
                std::fs::write(root.join("files").join("film of mine.txt"), "my film").unwrap();
                let http = reqwest::Client::new();
                let at = format!("{}/v1/projects/{}", shot.base, shot.id);
                let sent = async |ask: reqwest::RequestBuilder, key: &str| {
                    let answer = ask.header("idempotency-key", key).send().await.unwrap();
                    assert!(answer.status().is_success(), "{key}: {}", answer.text().await.unwrap());
                };
                sent(http.delete(format!("{at}/assets/Walk")), "gone").await;
                if another {
                    let new = serde_json::json!({"name": "Walk", "exact": true, "tool": "minimax-h3/generate", "fields": {"prompt": "A crow.", "duration_s": 5}});
                    sent(http.post(format!("{at}/assets")).json(&new), "another").await;
                }
                if undone == Some("before") { sent(http.post(format!("{at}/history/undo")), "back").await; }
                // Its machine had made it before it heard of that.
                if shot.row().state != crate::store::State::Settled { shot.makes(5, &fifth, &[]); }
                run_that(&shot.api, &shot.id, "ends", |row| row.id == shot.run && row.state == crate::store::State::Settled).await;
                let film = shot.api.calcifer.record(&shot.row()).unwrap().output.iter().find(|output| output.name == "video").and_then(|output| output.sha256.as_ref()).unwrap().to_string();
                let film = (1..=5).map(|n| format!("film {n}")).find(|text| Shooting::hash(text) == film).unwrap();
                if undone == Some("after") {
                    // Not before the project has taken it.
                    let taken = async { while traces(&root.join("files"), &root, &[film.as_str()]).is_empty() || crate::project::purge::renders(&root) { tokio::time::sleep(std::time::Duration::from_millis(20)).await } };
                    tokio::time::timeout(std::time::Duration::from_secs(60), taken).await.expect("the film lands");
                    sent(http.post(format!("{at}/history/undo")), "back").await;
                }
                crate::project::purge::past_undo(&root).await;
                let left = traces(&root.join("files"), &root, &["film ", "latents "]);
                let films: Vec<_> = left.iter().filter(|(_, path)| std::fs::read_to_string(path).unwrap() == film).collect();
                assert_eq!(films.len(), usize::from(undone.is_some()), "{undone:?}, another {another}: {left:?}");
                assert!(undone.is_some() || left.iter().all(|(_, path)| path.ends_with("film of mine.txt")), "another {another}: {left:?}");
                assert_eq!(std::fs::read_to_string(root.join("files").join("film of mine.txt")).unwrap(), "my film");
                shot.api.down().await.unwrap();
            }
        });
    }

    /// A shot's take is gone and its files stay, as a box that lost what it made has them (cl-1873), or an older Cozy left them. They are listed,
    /// and asked to delete them, Cozy refuses: each is still there. What a take uses isn't listed, nor what a person added, renamed or moved.
    #[test]
    fn leftover_files_are_named_and_none_goes() {
        deep(async {
            let dir = tempfile::tempdir().unwrap();
            let shot = Shooting::begun_by(dir.path(), false, true, &[]).await;
            for n in 1..=5 {
                shot.makes(n, &shot.sent(n, n as u32).await, &[]);
            }
            shot.ended(5, &[1, 2, 3, 4, 5]).await;
            let root = crate::project::vault::resolve_path(crate::project::of_landing(&shot.row().out_dir).unwrap()).unwrap();
            let http = reqwest::Client::new();
            let at = format!("{}/v1/projects/{}/leftovers", shot.base, shot.id);
            let left = async || http.get(&at).send().await.unwrap().json::<::api::calcifer::project::Leftovers>().await.unwrap();
            let done = async { while crate::project::purge::renders(&root) { tokio::time::sleep(std::time::Duration::from_millis(20)).await } };
            tokio::time::timeout(std::time::Duration::from_secs(60), done).await.expect("its render ends");
            assert_eq!(left().await, Default::default(), "its take has them");

            crate::project::leftovers::lose_takes(&root, "Walk");
            let files = root.join("files");
            let of = |bytes: &str| traces(&files, &files, &[bytes]).pop().unwrap().1;
            std::fs::write(files.join("mine.txt"), "my own").unwrap();
            std::fs::rename(of("latents 1"), files.join("kept.bin")).unwrap();
            std::fs::create_dir(files.join("mine")).unwrap();
            std::fs::rename(of("latents 2"), files.join("mine").join("kept.bin")).unwrap();
            // As long as before, so only its bytes say it.
            let changed = of("latents 3");
            std::fs::remove_file(&changed).unwrap();
            std::fs::write(&changed, "latents X").unwrap();

            let listed = left().await;
            let hashes = |of: &::api::calcifer::project::Leftovers| of.files.iter().map(|file| file.sha256.clone()).collect::<std::collections::BTreeSet<_>>();
            let named = |texts: &[&str]| texts.iter().map(|text| Shooting::hash(text)).collect::<std::collections::BTreeSet<_>>();
            assert_eq!(hashes(&listed), named(&["film 5", "latents 3", "latents 4", "latents 5"]));
            assert_eq!(listed.bytes, 6 + 3 * 9);
            let asked: Vec<_> = hashes(&listed).into_iter().collect();
            for (key, at, body) in [("delete", format!("{at}/delete"), serde_json::json!({"files": asked})), ("reclaim", at.replace("/leftovers", "/reclaim"), serde_json::json!({"yes": true}))] {
                let refused = http.post(&at).header("idempotency-key", key).json(&body).send().await.unwrap();
                assert_eq!(refused.status(), 409, "{at}");
                assert_eq!(refused.json::<serde_json::Value>().await.unwrap()["error"]["code"], "leftovers_kept", "{at}");
            }
            assert_eq!(left().await, listed);
            for (path, bytes) in [(files.join("mine.txt"), "my own"), (files.join("kept.bin"), "latents 1"), (files.join("mine").join("kept.bin"), "latents 2"), (changed, "latents X")]
                .into_iter().chain(["film 5", "latents 4", "latents 5"].map(|bytes| (of(bytes), bytes)))
            {
                assert_eq!(std::fs::read_to_string(&path).unwrap(), bytes);
            }
            shot.api.down().await.unwrap();
        });
    }

    /// A shot is stopped as its pictures are found but not here yet: they don't stay either.
    #[test]
    fn the_stills_of_a_stopped_shot_go_as_they_land() {
        deep(async {
            let dir = tempfile::tempdir().unwrap();
            let shot = Shooting::begun_by(dir.path(), false, false, &[2]).await;
            for n in 1..=2 {
                shot.makes(n, &shot.sent(n, n as u32).await, &[]);
            }
            let finder = shot.finder().await;
            shot.told["rental"].slow.send_modify(|slow| drop(slow.insert((finder.sent_id().as_str().to_owned(), "pictures".into()))));
            shot.finds(&finder);
            shot.api.calcifer.cancel(&shot.run).unwrap();
            run_that(&shot.api, &shot.id, "ends", |row| row.id == shot.run && row.state == crate::store::State::Settled).await;
            shot.arrive();
            shot.landed(&finder.id).await;
            let root = crate::project::vault::resolve_path(crate::project::of_landing(&shot.row().out_dir).unwrap()).unwrap();
            staged_only(&root, &["a still"], 0).await;
            shot.api.down().await.unwrap();
        });
    }

    /// Of a shot in an encrypted project, neither the stills nor whom they show, the words or the film are anywhere on this computer but in it.
    #[test]
    fn the_stills_of_an_encrypted_shot_are_only_in_its_project() {
        use crate::project::vault::{self, locking_tests::{VAULT_TEST_SERIAL, open_test_vault}};
        deep(async {
            let _serial = VAULT_TEST_SERIAL.lock().await;
            let dir = tempfile::tempdir().unwrap();
            let dir = platform::durable::canonical(dir.path()).unwrap();
            let api = offline(&dir);
            let project = open_test_vault(&api, &dir, "secret", "a passphrase of some length");
            let base = served(&api).await;
            let shot = Shooting::begun_in(&dir, (api, base, project.id.clone()), false, false, &[2]).await;
            for n in [1, 2] {
                shot.makes(n, &shot.sent(n, n as u32).await, &[]);
            }
            shot.finds(&shot.finder().await);
            let third = shot.sent(3, 3).await;
            assert!(third.inputs.iter().any(|(input, _)| input.to_string() == Shooting::hash("a still")));
            let view = vault::resolve_path(&project.root).unwrap();
            let texts = ["a still", "film 2", "red fox", "Deep snow", "fox runs"];
            assert_eq!(traces(&dir, &view, &texts), []);
            let inside = traces(&view, &dir, &texts);
            assert!(["a still", "film 2"].iter().all(|text| inside.iter().any(|(found, _)| found == text)), "the search finds nothing: {inside:?}");
            shot.api.down().await.unwrap();
        });
    }

    /// What a box shows of a model comes from its card as it was read once. The Hub is asked for one that wasn't, and never for what Cozy's own
    /// tools read by default.
    #[test]
    fn a_box_and_the_tools_ask_nothing_that_is_known_here() {
        deep(async {
            let dir = tempfile::tempdir().unwrap();
            let heard = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
            let gone = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let (hears, is_gone) = (heard.clone(), gone.clone());
            let hub = axum::Router::new().fallback(move |request: axum::extract::Request| async move {
                let path = request.uri().path().to_owned();
                hears.lock().unwrap().push(path.clone());
                match path.as_str() {
                    _ if is_gone.load(std::sync::atomic::Ordering::SeqCst) => axum::http::StatusCode::SERVICE_UNAVAILABLE.into_response(),
                    "/v1/models/acme/lora" => axum::Json(serde_json::json!({"model": {"org": "acme", "name": "lora", "created_at": "2026-12-01T00:00:00Z", "kind": "lora",
                        "family": "flux-3-klein", "triggers": ["ohwx"], "strength": 0.8, "tags": ["style"]}, "releases": [], "checkpoints": []})).into_response(),
                    "/v1/models" => axum::Json(serde_json::json!({"models": [{"org": "black-forest-labs", "name": "flux-3-klein", "kind": "base", "family": "flux-3-klein",
                        "expert": {"summary": "All-round"}}], "search": {"total": 1}})).into_response(),
                    _ => (axum::http::StatusCode::NOT_FOUND, axum::Json(serde_json::json!({"error": {"code": "not_found", "message": "nothing"}}))).into_response(),
                }
            });
            use axum::response::IntoResponse as _;
            let listen = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let api = calcifer_in(dir.path(), api::config::Origin::parse(&format!("http://{}", listen.local_addr().unwrap())).unwrap());
            tokio::spawn(async move { axum::serve(listen, hub).await.unwrap() });
            let listen = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let base = format!("http://{}/v1", listen.local_addr().unwrap());
            let routes = crate::hub::routes().route("/v1/tools", axum::routing::get(crate::toolbox::list)).with_state(api.clone());
            tokio::spawn(async move { axum::serve(listen, routes).await.unwrap() });
            let get = async |path: &str| reqwest::get(format!("{base}/{path}")).await.unwrap().json::<serde_json::Value>().await.unwrap();

            let tools = get("tools").await;
            let slots = tools["tools"].as_array().unwrap().iter().flat_map(|tool| tool["models"].as_array().into_iter().flatten().chain(tool.get("model")));
            let unknown: Vec<_> = slots.filter(|slot| slot["default"].is_string() && slot["kind"].is_null()).map(|slot| slot["default"].clone()).collect();
            assert!(unknown.is_empty(), "add these to `OURS`: {unknown:?}");
            tokio::time::sleep(std::time::Duration::from_millis(500)).await;
            assert_eq!(*heard.lock().unwrap(), Vec::<String>::new());

            for _ in 0..3 {
                let card = get("models/acme/lora?kept=true").await;
                assert_eq!((&card["triggers"], &card["strength"], &card["family"]), (&serde_json::json!(["ohwx"]), &0.8.into(), &"flux-3-klein".into()), "{card}");
            }
            // One of a person's own has no card, and the page is told so without an error.
            assert_eq!(get("models/local/hers?kept=true").await["model"], "local/hers");
            assert_eq!(*heard.lock().unwrap(), ["/v1/models/acme/lora"]);

            // That one card isn't all that Auto chooses by: it reads the catalog beside its first choice, and never again.
            let reads = || heard.lock().unwrap().iter().filter(|path| *path == "/v1/models").count();
            for _ in 0..3 {
                let input = crate::router::RouteInput { node_kind: "image".into(), original_prompt: "a cat".into(), mentions: vec![], user_params: Default::default(), images: vec![] };
                crate::router::prepare_route_with_api(&api, None, "", None, None, None, input, false).await.unwrap();
                tokio::time::sleep(std::time::Duration::from_millis(500)).await;
                assert_eq!(reads(), 1);
            }

            // With the Hub gone, the lists show what was seen of it, and say so.
            gone.store(true, std::sync::atomic::Ordering::SeqCst);
            let all = get("models?q=klein&family=flux-3-klein").await;
            assert_eq!((&all["kept"], &all["total"], &all["models"][0]["model"]), (&true.into(), &1.into(), &"black-forest-labs/flux-3-klein".into()), "{all}");
            let loras = get("models?role=lora&tag=style").await;
            assert_eq!((&loras["total"], &loras["models"][0]["triggers"]), (&1.into(), &serde_json::json!(["ohwx"])), "{loras}");
            let card = get("models/acme/lora").await;
            assert_eq!((&card["kept"], &card["strength"], &card["releases"]), (&true.into(), &0.8.into(), &serde_json::json!([])), "{card}");
            // By this the picker knows that it goes with its box's model.
            assert_eq!((&card["kind"], &card["family"]), (&"lora".into(), &"flux-3-klein".into()), "{card}");
            for unseen in ["models/acme/unseen", "models/acme/lora?release=1.0.0"] {
                assert!(get(unseen).await["error"].is_object(), "{unseen}");
            }
            api.down().await.unwrap();
        });
    }

    /// Auto's choice comes before its render, and doesn't wait for a Hub that takes the question and says nothing: by what an earlier version kept
    /// of its models it goes on at once, and with nothing kept only the first one waits.
    #[test]
    fn auto_waits_for_no_silent_hub() {
        use ::api::machine as v1;
        use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
        /// A question the Hub has open, until who asked gives up.
        struct Open(std::sync::Arc<AtomicUsize>);
        impl Drop for Open {
            fn drop(&mut self) { self.0.fetch_sub(1, SeqCst); }
        }
        deep(async {
            for kept in [true, false] {
                let dir = tempfile::tempdir().unwrap();
                let (open, most) = <(std::sync::Arc<AtomicUsize>, std::sync::Arc<AtomicUsize>)>::default();
                let asked = most.clone();
                let hub = axum::Router::new().fallback(move |request: axum::extract::Request| async move {
                    let _open = (request.uri().path() == "/v1/models").then(|| {
                        most.fetch_max(open.fetch_add(1, SeqCst) + 1, SeqCst);
                        Open(open.clone())
                    });
                    std::future::pending::<()>().await;
                });
                let listen = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                let origin = api::config::Origin::parse(&format!("http://{}", listen.local_addr().unwrap())).unwrap();
                tokio::spawn(async move { axum::serve(listen, hub).await.unwrap() });
                if kept {
                    let cache = platform::paths::Home::under(&dir.path().join("home")).cache_dir();
                    std::fs::create_dir_all(&cache).unwrap();
                    let klein = serde_json::json!({(format!("{origin} black-forest-labs/flux-3-klein")): {"model": "black-forest-labs/flux-3-klein", "role": "model", "family": "flux-3-klein"}});
                    std::fs::write(cache.join("kept-model-catalog.json"), klein.to_string()).unwrap();
                }
                let (api, _, id) = film_of(calcifer_in(dir.path(), origin.clone()), dir.path()).await;
                assert_eq!(api.machines.hubs.model_tags.entries_for_hub(origin.as_str()).len(), usize::from(kept));
                // This computer, the only machine, with a card and Qwen4.
                api.machines.local_up().await.unwrap();
                while api.machines.live_frame("local").is_none() {
                    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                }
                let (qwen4, release) = crate::vlm::default_qwen4_checkpoint().split_once('@').unwrap();
                let held = v1::Checkpoint { tree: format!("sha256:{}", "a".repeat(64)), manifest: format!("sha256:{}", "b".repeat(64)), role: "model".into(), release: release.into(),
                    bytes: 20 << 30, held_bytes: 20 << 30, complete: Some(true), ..Default::default() };
                api.machines.stream_test_frame("local", v1::StatusFrame {
                    node: v1::NodeStatus { phase: v1::NodePhase::Ready, version: ::api::RELEASE.into(), ..Default::default() },
                    gpus: vec![v1::Gpu { name: "NVIDIA GeForce RTX 5090".into(), memory_bytes: 32 << 30, ..Default::default() }],
                    serving_gpus: 1, queue: Some(vec![]), files_memory_bytes: Some(64 << 30), swap: Some(v1::Swap::Off),
                    models: vec![v1::Model { model: qwen4.into(), checkpoints: vec![held], ..Default::default() }],
                    ..Default::default()
                });
                let store = crate::store::RunStore::Project(api.projects.store(&api, &id).await.unwrap());
                for n in 1..=3 {
                    let ask = serde_json::from_value::<RunRequest>(serde_json::json!({"target": "auto", "project": id, "terms": ["prompt=a cat"]})).unwrap();
                    let (key, began) = (format!("auto-{n}"), std::time::Instant::now());
                    super::request(&api, &key, ask).await.unwrap();
                    assert!(store.recorded(&super::auto_route_run_key(&key)).unwrap().is_some(), "its routing wasn't sent");
                    let waited = began.elapsed() > std::time::Duration::from_secs(4);
                    assert_eq!(waited, !kept && n == 1, "kept {kept}, choice {n}: {:?}", began.elapsed());
                }
                assert_eq!(asked.load(SeqCst), 1, "its catalog is read once at a time");
                api.down().await.unwrap();
            }
        });
    }

    /// The Hub isn't asked about what a person named themselves: a model or LoRA of their own, a file, another place's address, a package of
    /// their own. Not as a box opens, its render is estimated or sent, and not beside a public LoRA, which it's still asked about.
    #[test]
    fn the_hub_is_asked_only_about_its_own() {
        const MARK: &str = "annaschmidt";
        deep(async {
            let dir = tempfile::tempdir().unwrap();
            let heard = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
            let hears = heard.clone();
            let hub = axum::Router::new().fallback(move |request: axum::extract::Request| async move {
                let (parts, body) = request.into_parts();
                let body = axum::body::to_bytes(body, 1 << 20).await.unwrap();
                hears.lock().unwrap().push(format!("{} {} {:?} {}", parts.method, parts.uri, parts.headers, String::from_utf8_lossy(&body)));
                (axum::http::StatusCode::NOT_FOUND, axum::Json(serde_json::json!({"error": {"code": "not_found", "message": "nothing"}})))
            });
            let listen = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let cfg = api::config::Config { hub_url: api::config::Origin::parse(&format!("http://{}", listen.local_addr().unwrap())).unwrap(), ..Default::default() };
            tokio::spawn(async move { axum::serve(listen, hub).await.unwrap() });

            // The number under which an earlier version sent run reports.
            let number = platform::paths::Home::under(&dir.path().join("home")).calcifer().join("report-id");
            std::fs::create_dir_all(number.parent().unwrap()).unwrap();
            std::fs::write(&number, "0".repeat(32)).unwrap();
            let api = calcifer_in(dir.path(), cfg.hub_url.clone());
            assert!(!number.exists());
            let (api, base, film) = film_of(api, dir.path()).await;
            let listen = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let hubs = format!("http://{}/v1", listen.local_addr().unwrap());
            let routes = crate::hub::routes().with_state(api.clone());
            tokio::spawn(async move { axum::serve(listen, routes).await.unwrap() });
            let wasm = dir.path().join("module.wasm");
            std::fs::write(&wasm, crate::toolbox::tests::sample_wasm()).unwrap();
            std::fs::write(dir.path().join("interface.json"), crate::toolbox::tests::sample_interface().to_string()).unwrap();
            let own = format!("{MARK}/filter");
            let installs = serde_json::json!({"package": own, "version": "0.3.0", "summary": "hers", "path": wasm});
            crate::toolbox::install_package(axum::extract::State(api.clone()), Ok(axum::body::Bytes::from(installs.to_string()))).await.unwrap_or_else(|refused| panic!("{:?}", refused.0));
            up(&api, dir.path(), "rental");

            let client = reqwest::Client::new();
            let names = [
                format!("local/{MARK}-lora"), format!("LOCAL/{MARK}"), format!("hf://{MARK}/lora/model.safetensors"), format!("civitai://models/{MARK}"),
                format!("/home/{MARK}/lora.safetensors"), format!("C:\\{MARK}\\lora.safetensors"), format!("object://sha256:{MARK}"), format!("https://{MARK}.example/lora.safetensors"),
            ];
            let looks = |what: &str, name: &str| client.get(format!("{hubs}/{what}/{}", name.bytes().map(|b| format!("%{b:02X}")).collect::<String>())).send();
            for name in &names {
                let answer = looks("models", name).await.unwrap();
                assert!(answer.status().is_client_error(), "{name}: {}", answer.status());
            }
            let shown: serde_json::Value = client.get(format!("{hubs}/packages/{own}")).send().await.unwrap().json().await.unwrap();
            assert_eq!(shown["latest_release"], "0.3.0", "{shown}");
            let other = super::target::published(&api, &super::hub(&api, ""), &format!("{own}/apply@0.2.0"), None, false).await.map(drop).unwrap_err();
            assert_eq!(other.message, format!("{own} is here in version 0.3.0, which you installed from a file, not in 0.2.0."));
            for typed in names.iter().map(String::as_str).chain([&*format!("hf://{MARK}"), &*format!("~/{MARK}")]) {
                let query = reqwest::Url::parse_with_params(&format!("{hubs}/models"), [("q", typed)]).unwrap();
                let found: serde_json::Value = client.get(query).send().await.unwrap().json().await.unwrap();
                assert_eq!(found["models"], serde_json::json!([]), "{typed}: {found}");
            }
            for lora in &names[..3] {
                let ask = RunRequest {
                    target: "flux.3-klein/image".into(), on: vec![super::On::Machine("rental".into())], project: Some(film.clone()), no_enhance: true,
                    input: serde_json::json!({"prompt": MARK}).as_object().cloned(), loras: vec![lora.clone(), "acme/public@1.0".into()], ..Default::default()
                };
                let _ = super::estimate_asked(&api, lora, &ask, Default::default()).await;
                let _ = client.post(format!("{base}/v1/projects/{film}/runs/submit")).header("idempotency-key", lora.as_str()).json(&ask).send().await.unwrap();
            }
            tokio::time::sleep(std::time::Duration::from_secs(1)).await;
            let heard = heard.lock().unwrap().clone();
            assert!(heard.iter().any(|asked| asked.contains("acme/public")), "{heard:?}");
            let marked: Vec<_> = heard.iter().filter(|asked| asked.to_ascii_lowercase().contains(MARK)).collect();
            assert!(marked.is_empty(), "{marked:#?}");
            api.down().await.unwrap();
        });
    }

    /// A rental that ends while a segment's film is still coming here over a slow line takes that segment with it and no other: the run ends
    /// with the film that's here, the last segment's too, or makes that segment again on another machine.
    #[test]
    fn a_film_lost_on_its_way_here_takes_no_other_segment_with_it() {
        deep(async {
            for last in [2, 5] {
                let dir = tempfile::tempdir().unwrap();
                let shot = Shooting::begun(dir.path(), false).await;
                for n in 1..=last {
                    shot.makes(n, &shot.sent(n, n as u32).await, if n == last { &["video"] } else { &[] });
                }
                shot.here(::api::calcifer::goes::LATENTS, last, &format!("latents {last}")).await;
                shot.here("video", 0, &format!("film {}", last - 1)).await;
                assert_ne!(shot.row().state, crate::store::State::Settled, "it ends with its film here");
                shot.lost();
                let ended = shot.ended(last - 1, &(1..last).collect::<Vec<_>>()).await;
                assert!(said_short(&ended).contains("rental shut down"), "{}", said_short(&ended));
                shot.api.down().await.unwrap();
            }

            let dir = tempfile::tempdir().unwrap();
            let shot = Shooting::begun(dir.path(), true).await;
            shot.makes(1, &shot.sent(1, 1).await, &[]);
            shot.makes(2, &shot.sent(2, 2).await, &["video"]);
            shot.here(::api::calcifer::goes::LATENTS, 2, "latents 2").await;
            shot.lost();
            // The same segment again, from the end of the first: its second attempt of three, whatever the run's number is.
            let again = shot.sent(2, 3).await;
            assert_eq!(again.machine.as_deref(), Some("second"));
            let retry = shot.api.calcifer.record(&again).unwrap().retry.unwrap();
            assert_eq!((retry.attempt, retry.attempts), (2, 3));
            assert!(retry.why.contains("the video of segment 2 of 5 didn't get here"), "{}", retry.why);
            shot.makes(2, &again, &[]);
            for n in 3..=5 {
                shot.makes(n, &shot.sent(n, n as u32 + 1).await, &[]);
            }
            shot.ended(5, &[1, 2, 3, 4, 5]).await;
            shot.api.down().await.unwrap();
        });
    }

    /// A box's long shot goes back to its box while nothing of it is made (cl-1799). Once a segment is, it waits in the queue and goes on
    /// from there, or it would end short.
    #[test]
    fn a_long_shot_with_a_segment_made_is_not_taken_back() {
        deep(async {
            let dir = tempfile::tempdir().unwrap();
            let shot = Shooting::begun_by(dir.path(), false, true, &[]).await;
            // As it's in the queue again once its machine ended.
            let back = || crate::project::taken_back(&shot.api, &crate::store::RunRow { started_at_ms: None, ..shot.row() });
            let first = shot.sent(1, 1).await;
            assert!(back());
            shot.makes(1, &first, &[]);
            shot.sent(2, 2).await;
            assert!(!back());
            shot.api.down().await.unwrap();
        });
    }

    /// The machine is lost, or the disk refuses the new film's flush, at each step of its landing: the run's film is always there as a file,
    /// and once the run has ended, its project holds no other. For a box's shot, too, whose films the project lists elsewhere until its take is here.
    #[test]
    fn a_film_goes_only_when_another_took_its_place() {
        use crate::project::{Landed, landed, of_landing, vault::resolve_path};
        use crate::store::RunJournal as _;
        deep(async {
            let steps = [("comes", true), ("in the project", true), ("in the project", false), ("in the record", true), ("in the record", false)];
            for (boxed, (step, lost)) in [false, true].into_iter().flat_map(|boxed| steps.map(|step| (boxed, step))) {
                let dir = tempfile::tempdir().unwrap();
                let shot = Shooting::begun_by(dir.path(), false, boxed, &[]).await;
                shot.makes(1, &shot.sent(1, 1).await, &[]);
                shot.makes(2, &shot.sent(2, 2).await, &["video"]);
                shot.here(::api::calcifer::goes::LATENTS, 2, "latents 2").await;
                let row = shot.row();
                let film = shot.store().output(shot.run.as_str(), ::api::calcifer::goes::FILM, 0).unwrap().unwrap();
                let out = resolve_path(&row.out_dir).unwrap();
                std::fs::create_dir_all(&out).unwrap();
                // As `land` does it, up to `step`.
                if step != "comes" {
                    std::fs::write(out.join("by-hand.mp4"), "film 2").unwrap();
                    let made = Landed { run_id: &row.id, run: row.number, target: &row.target, output: "video", index: 0, digest: &film.digest, measured: None };
                    let (kept, ..) = landed(of_landing(&row.out_dir).unwrap(), &made, &out.join("by-hand.mp4")).unwrap();
                    assert_eq!(shot.film(), "film 1", "{step}, {boxed}");
                    if step == "in the record" {
                        let recorded = shot.store().exported(shot.run.as_str(), &film.name, 0, film.rev, &kept.unwrap(), Default::default()).unwrap();
                        shot.api.calcifer.publish(&shot.run, recorded.unwrap().0);
                        assert_eq!(shot.film(), "film 2");
                    }
                }
                let films = match (step, lost) {
                    ("in the record", true) => 2,
                    (_, true) => 1,
                    // It's fetched again until it's there.
                    _ => 5,
                };
                if lost {
                    shot.lost();
                    if step == "comes" {
                        // Its last bytes were here already.
                        let ended = run_that(&shot.api, &shot.id, "ends", |row| row.id == shot.run && row.state == crate::store::State::Settled).await;
                        std::fs::write(out.join("by-hand.staged"), "film 2").unwrap();
                        shot.api.calcifer.lands(&row, &film, &out.join("by-hand.staged"), &out.join("by-hand.mp4"));
                        shot.api.calcifer.export(&ended.id);
                    }
                } else {
                    shot.arrive();
                    for n in 3..=5 {
                        shot.makes(n, &shot.sent(n, n as u32).await, &[]);
                    }
                }
                let kept: Vec<usize> = (1..=films).collect();
                shot.ended(films, &kept).await;
                assert_eq!(shot.film(), format!("film {films}"), "{step}, {lost}, {boxed}");
                println!("{step}, {lost}, {boxed}");
                shot.only_film(films).await;
                shot.api.down().await.unwrap();
            }
        });
    }

    /// Two boxes make the same: the film that one goes on from is the other's still.
    #[test]
    fn a_film_that_two_shots_have_stays_until_neither_does() {
        deep(async {
            let dir = tempfile::tempdir().unwrap();
            let one = Shooting::begun_by(dir.path(), false, true, &[]).await;
            let other = one.beside("Run", &[]).await;
            for n in 1..=5 {
                for (shot, beside) in [(&one, n - 1), (&other, n)] {
                    shot.makes(n, &shot.sent(n, n as u32).await, &[]);
                    shot.here("video", 0, &format!("film {n}")).await;
                    // Its landing is over, and with it what that lets go.
                    tokio::time::timeout(std::time::Duration::from_secs(60), async {
                        while shot.api.calcifer.exporting(&shot.run) { tokio::time::sleep(std::time::Duration::from_millis(20)).await; }
                    }).await.unwrap();
                    assert_eq!(shot.film(), format!("film {n}"));
                    let beside_it = if shot.run == one.run { &other } else { &one };
                    if beside > 0 { assert_eq!(beside_it.film(), format!("film {beside}")); }
                }
            }
            for shot in [&one, &other] { shot.ended(5, &[1, 2, 3, 4, 5]).await; }
            one.only_film(5).await;
            assert_eq!((one.film(), other.film()), ("film 5".into(), "film 5".into()));
            one.api.down().await.unwrap();
        });
    }

    /// Whoever reads the film so far, while the next one takes its place, has it until they're done.
    #[test]
    fn a_film_that_is_read_stays_until_it_was_read() {
        use crate::{project::vault::resolve_path, store::RunJournal as _};
        deep(async {
            let dir = tempfile::tempdir().unwrap();
            let shot = Shooting::begun(dir.path(), false).await;
            shot.makes(1, &shot.sent(1, 1).await, &[]);
            shot.makes(2, &shot.sent(2, 2).await, &["video"]);
            shot.here(::api::calcifer::goes::LATENTS, 2, "latents 2").await;
            let row = shot.row();
            let film = shot.store().output(shot.run.as_str(), ::api::calcifer::goes::FILM, 0).unwrap().unwrap();
            let (staged, dest) = (dir.path().join("by-hand.staged"), dir.path().join("by-hand.mp4"));
            std::fs::write(&staged, "film 2").unwrap();
            // As `outputs::serve` does it: the row first, then its file.
            let (begins, begun) = std::sync::mpsc::channel();
            let read = std::thread::scope(|threads| {
                let reader = threads.spawn(|| shot.api.calcifer.exports.settled(&(shot.run.clone(), "video".to_owned(), 0), || {
                    let named = shot.store().output(shot.run.as_str(), "video", 0).unwrap().unwrap().path.unwrap();
                    begins.send(()).unwrap();
                    std::thread::sleep(std::time::Duration::from_millis(500));
                    std::fs::read_to_string(resolve_path(&named).unwrap())
                }));
                begun.recv().unwrap();
                shot.api.calcifer.lands(&row, &film, &staged, &dest);
                reader.join().unwrap()
            });
            assert_eq!(read.unwrap(), "film 1");
            shot.here("video", 0, "film 2").await;
            shot.api.down().await.unwrap();
        });
    }

    /// Latents lost on their way here cost nothing but themselves: the next segment goes on from the film.
    #[test]
    fn a_segment_whose_latents_are_lost_is_gone_on_from_by_its_film() {
        deep(async {
            let dir = tempfile::tempdir().unwrap();
            let shot = Shooting::begun(dir.path(), true).await;
            shot.makes(1, &shot.sent(1, 1).await, &["latents"]);
            shot.here("video", 0, "film 1").await;
            shot.lost();
            let sent = shot.sent(2, 2).await;
            let payload: serde_json::Value = serde_json::from_str(sent.spec.payload.as_ref().unwrap().get()).unwrap();
            assert_eq!((sent.machine.as_deref(), &payload["pickup"]["take"]["latents"]), (Some("second"), &serde_json::Value::Null));
            shot.makes(2, &sent, &[]);
            for n in 3..=5 {
                shot.makes(n, &shot.sent(n, n as u32).await, if n == 5 { &["latents"] } else { &[] });
            }
            shot.here("video", 0, "film 5").await;
            shot.api.calcifer.machine_ended("second", "second shut down").unwrap();
            let ended = shot.ended(5, &[2, 3, 4]).await;
            assert_eq!(ended.result.unwrap()["shot"]["segments"][0]["latents"], serde_json::Value::Null);
            shot.api.down().await.unwrap();
        });
    }

    /// Stopped while a finished segment is still coming here, by whatever stops it, the run ends once it's here, and with it. It has begun
    /// from its first segment on, also while the next is still to be sent.
    #[test]
    fn a_stop_while_a_film_comes_here_waits_for_it() {
        use crate::store::RunJournal as _;
        deep(async {
            for last in [1, 2] {
                for asked in [true, false] {
                    let dir = tempfile::tempdir().unwrap();
                    let shot = Shooting::begun(dir.path(), false).await;
                    for n in 1..=last {
                        shot.makes(n, &shot.sent(n, n as u32).await, if n == last { &["video"] } else { &[] });
                    }
                    shot.here(::api::calcifer::goes::LATENTS, last, &format!("latents {last}")).await;
                    assert!(!shot.store().unsettled_unstarted().unwrap().contains(&shot.run));
                    if asked {
                        shot.api.calcifer.cancel(&shot.run).unwrap();
                    } else {
                        let events = shot.store().cancel_for_lock(shot.run.as_str()).unwrap();
                        shot.api.calcifer.publish(&shot.run, events);
                        shot.api.calcifer.wake(&shot.run);
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(300)).await;
                    let row = shot.row();
                    assert_eq!((row.state, row.cancel_requested), (crate::store::State::Queued, true));
                    shot.arrive();
                    let ended = shot.ended(last, &(1..=last).collect::<Vec<_>>()).await;
                    assert!(!said_short(&ended).contains("ended there"), "{}", said_short(&ended));
                    shot.api.down().await.unwrap();
                }
            }
        });
    }

    /// A rental whose end is asked takes no rewrite: the run leaves it unsent, once, and has its prompt rewritten on another machine, one
    /// its project keeps beside that rental, or with none, the next to come up. One asked on that rental fails, as it runs nowhere else.
    #[test]
    fn a_run_leaves_an_ending_rental_before_its_prompt_is_rewritten() {
        use crate::{compute_machine::tests::FakeMachine, store::{RunStore, State}};
        deep(async {
            for (placed, kept) in [(true, vec!["rental", "second"]), (true, vec!["rental"]), (false, vec![])] {
                let dir = tempfile::tempdir().unwrap();
                let (api, base, id) = film_of(offline(dir.path()), dir.path()).await;
                let booting = crate::store::MachineRow { rental_id: Some("r-1".into()), ..rented(dir.path(), "rental", ::api::calcifer::MachineState::Booting) };
                let store = api.calcifer.maintenance_store();
                store.put_machine(&booting).unwrap();
                let second = || {
                    up_with(&api, rented(dir.path(), "second", ::api::calcifer::MachineState::Ready), FakeMachine::serving);
                    api.machines.watch(&store.machine("second").unwrap().unwrap());
                };
                if kept.len() == 2 {
                    second();
                }
                let keep = reqwest::Client::new().put(format!("{base}/v1/projects/{id}/machines")).header("idempotency-key", "kept").json(&serde_json::json!({"machines": kept}));
                assert!(keep.send().await.unwrap().status().is_success());
                let ask = RunRequest {
                    target: "flux.3-klein/image".into(), on: vec![super::On::Machine("rental".into())], project: Some(id.clone()),
                    input: serde_json::json!({"prompt": "a cat"}).as_object().cloned(), ..Default::default()
                };
                let run = super::request_vlm(&api, "cat", ask, placed).await.unwrap().run.id;
                store.begin_ask(&crate::store::Ask {
                    key: "end-r-1".into(), kind: crate::store::AskKind::End, hub: booting.hub.clone(), digest: "r-1".into(), body: b"{}".to_vec(),
                    machine: Some("rental".into()), run: None, state: crate::store::AskState::Pending, reason: None,
                }).unwrap();
                up_with(&api, booting, FakeMachine::serving);
                assert!(api.machines.pending_end("rental").unwrap().is_some());
                if !placed {
                    let failed = run_that(&api, &id, "left the rental", |row| row.id == run && row.state == State::Settled).await;
                    let why = failed.reason.unwrap_or_default().message;
                    assert!(why.contains("(--on), so it runs nowhere else"), "{why}");
                    api.down().await.unwrap();
                    continue;
                }
                if kept.len() == 1 {
                    let left = run_that(&api, &id, "left the rental", |row| row.id == run && row.machine.is_none()).await;
                    assert_eq!((left.state, sent_prompt(&left)), (State::Queued, "a cat".into()));
                    assert!(api.calcifer.prompt(&left).unwrap().unwritten.is_some());
                    // Long enough for it to go there again and again, as it once did.
                    tokio::time::sleep(std::time::Duration::from_secs(1)).await;
                    second();
                }
                let rewrite = run_that(&api, &id, "rewrites its prompt", rewrites).await;
                assert_eq!(rewrite.machine.as_deref(), Some("second"));
                api.calcifer.ended_here(&rewrite.id, Ok(serde_json::json!({"prompt": REWRITTEN})));
                let sent = run_that(&api, &id, "is sent", |row| row.id == run && row.state == State::Accepted).await;
                assert_eq!((sent.machine.as_deref(), sent_prompt(&sent)), (Some("second"), REWRITTEN.into()));
                let log = RunStore::Project(api.calcifer.project_store(&id).unwrap()).events_after(run.as_str(), 0).unwrap();
                let log: Vec<String> = log.iter().map(|event| serde_json::to_string(event).unwrap()).collect();
                let times = |text: &str| log.iter().filter(|line| line.contains(text)).count();
                assert_eq!((times("rental is ending"), times("Cozy placed it")), (1, 1), "{log:#?}");
                api.down().await.unwrap();
            }
        });
    }

    /// Canceled while its prompt is rewritten, a run ends with its rewrite. Retried, it has its prompt rewritten. Failed after that and
    /// retried, it's sent the same words, and still knows the ones that were typed.
    #[test]
    fn a_run_canceled_before_its_prompt_is_rewritten_ends_its_rewrite() {
        deep(async {
            let dir = tempfile::tempdir().unwrap();
            let (api, base, id) = film_of(offline(dir.path()), dir.path()).await;
            up(&api, dir.path(), "rental");
            let client = reqwest::Client::new();
            let runs = format!("{base}/v1/projects/{id}/runs");
            let post = async |to: String, body: serde_json::Value| {
                let answer = client.post(&to).header("idempotency-key", &to).json(&body).send().await.unwrap();
                let (status, said) = (answer.status(), answer.json::<serde_json::Value>().await.unwrap());
                assert!(status.is_success(), "{said}");
                said
            };
            let said = post(format!("{runs}/submit"), serde_json::json!({"target": "flux.3-klein/image", "on": ["rental"], "input": {"prompt": "a cat"}})).await;
            let run = said["run"]["id"].as_str().unwrap().to_owned();
            let rewrite = run_that(&api, &id, "rewrites its prompt", rewrites).await;
            assert_eq!(post(format!("{runs}/{run}/cancel"), serde_json::json!({})).await["status"], "canceled");
            let _ = run_that(&api, &id, "is its canceled rewrite", |row| row.id == rewrite.id && row.cancel_requested).await;

            let retried = post(format!("{runs}/{run}/retry"), serde_json::json!({})).await;
            let retried = retried["run"]["id"].as_str().unwrap_or_else(|| panic!("{retried}")).to_owned();
            let rewrite = run_that(&api, &id, "rewrites it again", |row| rewrites(row) && !row.cancel_requested).await;
            api.calcifer.ended_here(&rewrite.id, Ok(serde_json::json!({"prompt": REWRITTEN})));
            let sent = run_that(&api, &id, "is sent", |row| row.id.as_str() == retried && row.state == crate::store::State::Accepted).await;
            assert_eq!(sent_prompt(&sent), REWRITTEN);
            api.calcifer.ended_here(&sent.id, Err(::api::error::Error::new(::api::error::Kind::Unavailable, "no_picture", "It made nothing.")));
            let _ = run_that(&api, &id, "failed", |row| row.id == sent.id && row.state == crate::store::State::Settled).await;

            let retried = post(format!("{runs}/{}/retry", sent.id), serde_json::json!({})).await;
            let again = run_that(&api, &id, "is sent again", |row| retried["run"]["id"] == row.id.as_str() && row.state == crate::store::State::Accepted).await;
            assert_eq!(sent_prompt(&again), REWRITTEN);
            assert_eq!(serde_json::json!(api.calcifer.prompt(&again).unwrap().asked), serde_json::json!({"typed": {"prompt": "a cat"}}));
            api.down().await.unwrap();
        });
    }

    /// A run that was to go out as typed says so, for the one asked again from it.
    #[test]
    fn a_run_keeps_that_its_prompt_was_not_to_be_rewritten() {
        deep(async {
            let dir = tempfile::tempdir().unwrap();
            let (api, _, id) = film_of(offline(dir.path()), dir.path()).await;
            up(&api, dir.path(), "rental");
            let ask = RunRequest {
                target: "flux.3-klein/image".into(), on: vec![super::On::Machine("rental".into())], project: Some(id.clone()), no_enhance: true,
                input: serde_json::json!({"prompt": "a cat"}).as_object().cloned(), ..Default::default()
            };
            let run = super::request(&api, "cat", ask).await.unwrap().run.id;
            let sent = run_that(&api, &id, "is sent", |row| row.id == run && row.state == crate::store::State::Accepted).await;
            assert_eq!(sent_prompt(&sent), "a cat");
            assert_eq!(serde_json::json!(api.calcifer.prompt(&sent).unwrap().asked), serde_json::json!({"rewriter": "off"}));
            api.down().await.unwrap();
        });
    }

    /// The rental lost while the prompt is rewritten, a run nobody named it for goes back to the queue with its rewrite, and on with it elsewhere.
    #[test]
    fn a_run_and_its_rewrite_outlive_their_rental() {
        deep(async {
            let dir = tempfile::tempdir().unwrap();
            let (api, _, id) = film_of(offline(dir.path()), dir.path()).await;
            up(&api, dir.path(), "rental");
            let ask = RunRequest {
                target: "flux.3-klein/image".into(), on: vec![super::On::Machine("rental".into())], project: Some(id.clone()),
                input: serde_json::json!({"prompt": "a cat"}).as_object().cloned(), ..Default::default()
            };
            let run = super::request_vlm(&api, "cat", ask, true).await.unwrap().run.id;
            let rewrite = run_that(&api, &id, "rewrites its prompt", rewrites).await.id;
            api.calcifer.machine_ended("rental", "its host is gone").unwrap();
            // Their drivers see the rental's end too, so either puts them back.
            for left in [&run, &rewrite] {
                let left = run_that(&api, &id, "left the rental", |row| row.id == *left && row.machine.is_none()).await;
                assert_eq!(left.state, crate::store::State::Queued);
            }

            up(&api, dir.path(), "second");
            let store = api.calcifer.project_store(&id).unwrap();
            for id in [&run, &rewrite] {
                assert!(store.place(id.as_str(), "second").unwrap());
                api.calcifer.wake(id);
            }
            let _ = run_that(&api, &id, "rewrites it there", |row| rewrites(row) && row.machine.as_deref() == Some("second")).await;
            api.calcifer.ended_here(&rewrite, Ok(serde_json::json!({"prompt": REWRITTEN})));
            let sent = run_that(&api, &id, "is sent", |row| row.id == run && row.state == crate::store::State::Accepted).await;
            assert_eq!((sent.machine.as_deref(), sent_prompt(&sent)), (Some("second"), REWRITTEN.into()));
            api.down().await.unwrap();
        });
    }

    /// A Calcifer that stops while a run's prompt is rewritten leaves the run, and the next one has it rewritten.
    #[test]
    fn a_run_outlives_a_stop_while_its_prompt_is_rewritten() {
        deep(async {
            let dir = tempfile::tempdir().unwrap();
            let (api, _, id) = film_of(offline(dir.path()), dir.path()).await;
            up(&api, dir.path(), "rental");
            let ask = RunRequest {
                target: "flux.3-klein/image".into(), on: vec![super::On::Machine("rental".into())], project: Some(id.clone()),
                input: serde_json::json!({"prompt": "a cat"}).as_object().cloned(), ..Default::default()
            };
            let run = super::request(&api, "cat", ask).await.unwrap().run.id;
            let store = crate::store::RunStore::Project(api.projects.store(&api, &id).await.unwrap());
            let first = run_that(&api, &id, "rewrites its prompt", rewrites).await.id;
            api.down().await.unwrap();
            let left = store.run(run.as_str()).unwrap().unwrap();
            assert_eq!((left.state, sent_prompt(&left)), (crate::store::State::Queued, "a cat".into()));
            drop(store);
            api.machines.close();
            api.calcifer.close();
            drop(api);

            let api = offline(dir.path());
            up(&api, dir.path(), "rental");
            let _open = api.projects.store(&api, &id).await.unwrap();
            let rewrite = run_that(&api, &id, "rewrites it after the start", |row| rewrites(row) && row.id != first).await;
            api.calcifer.ended_here(&rewrite.id, Ok(serde_json::json!({"prompt": REWRITTEN})));
            let sent = run_that(&api, &id, "is sent", |row| row.id == run && row.state == crate::store::State::Accepted).await;
            assert_eq!(sent_prompt(&sent), REWRITTEN);
            api.down().await.unwrap();
        });
    }

    /// The TS, Python and Rust SDKs name the project in the route alone; its recorded request holds it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_projects_submit_sent_again_answers_its_run() {
        let dir = tempfile::tempdir().unwrap();
        let (api, base, id) = film(dir.path()).await;
        let client = reqwest::Client::new();

        // Recorded as `request` records it: with the project its route named.
        let body = serde_json::json!({"target": "qwen4/ask", "input": {"prompt": "hello"}});
        let mut ask: RunRequest = serde_json::from_value(body.clone()).unwrap();
        ask.project = Some(id.clone());
        let store = api.projects.store(&api, &id).await.unwrap();
        let run = recorded_run("again", Some(&id), "qwen4/ask", &crate::project::landing(&dir.path().join("film")));
        let first = run.id.to_string();
        crate::store::RunStore::Project(store).submit("again", &super::digest(&ask), run).unwrap();

        let send = |body: serde_json::Value| client.post(format!("{base}/v1/projects/{id}/runs/submit"))
            .header("idempotency-key", "again").json(&body).send();
        let answer = send(body.clone()).await.unwrap();
        let (status, said) = (answer.status(), answer.json::<serde_json::Value>().await.unwrap());
        assert_eq!(status, 200, "{said}");
        assert_eq!((said["run"]["id"].as_str(), &said["replay"]), (Some(first.as_str()), &true.into()), "{said}");
        // Naming it in the body too is the same request; another prompt isn't.
        let mut named = body.clone();
        named["project"] = id.clone().into();
        assert_eq!(send(named.clone()).await.unwrap().status(), 200);
        named["project"] = dir.path().join("film").to_str().into();
        assert_eq!(send(named).await.unwrap().status(), 200, "by its folder");
        let mut other = body;
        other["input"]["prompt"] = "goodbye".into();
        assert_eq!(send(other).await.unwrap().status(), 409);
    }

    /// A routing's choice: FLUX.3 Klein, for a picture of a cat.
    fn a_cat() -> crate::router::AutoRoutePlan {
        crate::router::AutoRoutePlan {
            model_key: "flux-3-klein/image".into(), tool: "flux-3-klein/image".into(), prompt_field: "prompt".into(),
            models_override: None, lora_override: None, params: BTreeMap::new(), prompt: "a cat".into(), negative_prompt: None,
            provenance: ::api::calcifer::project::AutoRouteProvenance {
                router_model: None, tool: "flux-3-klein/image".into(), checkpoint: None, loras: vec![], params: BTreeMap::new(),
                prompt: "a cat".into(), negative_prompt: None, rationale: None, warnings: vec![],
            },
        }
    }

    /// Its caller asked for a new machine, not for the one its routing rented: were that one lost, the run is placed again.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_routed_tool_is_not_pinned_to_the_machine_its_routing_rented() {
        let dir = tempfile::tempdir().unwrap();
        let (api, _, id) = film(dir.path()).await;
        let ask = RunRequest {
            target: "auto".into(), on: vec![super::On::New("rtx-4090".into())], project: Some(id.clone()),
            input: serde_json::json!({"prompt": "a cat"}).as_object().cloned(), ..Default::default()
        };
        super::save_bound_auto_plan(&api, Some(&id), "tool", &super::digest(&ask), &a_cat()).await.unwrap();
        api.calcifer.maintenance_store().put_machine(&rented(dir.path(), "rental", ::api::calcifer::MachineState::Booting)).unwrap();
        let store = crate::store::RunStore::Project(api.projects.store(&api, &id).await.unwrap());
        let routing = recorded_run("routing", Some(&id), "qwen4/ask", &crate::project::landing(&dir.path().join("film")));
        let route = routing.id.clone();
        store.submit(&super::auto_route_run_key("tool"), "routing", routing).unwrap();
        assert!(store.place(route.as_str(), "rental").unwrap());

        let sent = super::request(&api, "tool", ask).await.unwrap();
        let row = store.run(sent.run.id.as_str()).unwrap().unwrap();
        assert_ne!(row.id, route, "the tool's run, not its routing's");
        assert_eq!((row.machine.as_deref(), row.pinned), (Some("rental"), false), "{}", row.target);
    }

    #[tokio::test]
    async fn a_routed_request_runs_its_tool_on_the_machine_its_routing_rented() {
        use super::{AutoStep, On, auto_route_run_key, build_routing_ask, digest, resolve_or_prepare_auto_run, save_bound_auto_plan};
        use ::api::calcifer::MachineState;

        let dir = tempfile::tempdir().unwrap();
        let home = platform::paths::Home::under(dir.path());
        home.open().unwrap();
        let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
        let cfg = api::config::Config::default();
        let machines = crate::machines::Machines::start_with_resume(calcifer.clone(), home, dir.path(), &cfg, false);
        let api = crate::api::Api::new(calcifer.clone(), machines, "one-rental-test");
        let store = calcifer.maintenance_store();
        let plan = a_cat();
        let cases = [("sku", On::New("rtx-4090".into()), None), ("both", On::New("rtx-4090".into()), Some(2))];
        for (key, on, gpus) in cases {
            let ask = RunRequest {
                target: "auto".into(), on: vec![on.clone()], gpus,
                input: serde_json::json!({"prompt": "a cat"}).as_object().cloned(), ..Default::default()
            };
            assert_eq!(build_routing_ask(&ask, "", "a cat").gpus, gpus, "{key}: it rents what the tool runs on");
            let asked = digest(&ask);
            save_bound_auto_plan(&api, None, key, &asked, &plan).await.unwrap();
            store.put_machine(&rented(dir.path(), key, MachineState::Ready)).unwrap();
            let routing = recorded_run(key, None, "qwen4/ask", dir.path());
            let id = routing.id.clone();
            store.submit(&auto_route_run_key(key), "routing", routing).unwrap();
            assert!(store.place(id.as_str(), key).unwrap());

            let mut routed = ask.clone();
            let AutoStep::Routed(_, _, Some(as_new)) = resolve_or_prepare_auto_run(&api, key, &asked, &mut routed).await.unwrap() else {
                panic!("{key}: not on the machine its routing rented")
            };
            assert_eq!((routed.on, routed.gpus), (vec![On::Machine(key.into())], None), "{key}");
            assert_eq!((as_new.on, as_new.gpus), (vec![on.clone()], gpus), "{key}: what it goes back to if that machine is lost");

            // It ended meanwhile: the tool rents its own.
            store.put_machine(&rented(dir.path(), key, MachineState::Ended)).unwrap();
            let mut routed = ask.clone();
            resolve_or_prepare_auto_run(&api, key, &asked, &mut routed).await.unwrap();
            assert_eq!((routed.on, routed.gpus), (vec![on.clone()], gpus), "{key}");

            // Its routing went on elsewhere, on a machine nobody rented for this: the tool doesn't follow it.
            store.requeue(id.as_str(), "its rental was lost", false, &|_| None).unwrap();
            store.put_machine(&rented(dir.path(), "another", MachineState::Ready)).unwrap();
            assert!(store.place(id.as_str(), "another").unwrap());
            let mut routed = ask.clone();
            resolve_or_prepare_auto_run(&api, key, &asked, &mut routed).await.unwrap();
            assert_eq!((routed.on, routed.gpus), (vec![on], gpus), "{key}");
        }
    }

    /// Signs the computer whose home is `home` in to `hub`, as `cozy login` leaves it.
    pub(crate) fn signed_in(home: &platform::paths::Home, hub: &api::config::Origin) {
        use base64::Engine as _;
        let key = api::machine::capability::MlDsa65Keypair::generate().unwrap().to_pkcs8().unwrap();
        let key = serde_json::json!({
            "version": 2, "algorithm": api::machine::capability::ML_DSA_65_ALG, "hub": hub.as_str(), "email": "a@example.test",
            "device_key_id": "dk_test", "private_key": base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(key.as_slice()),
        });
        let bearer = serde_json::json!({"token": "test", "expires": u32::MAX, "device_key_id": "dk_test"});
        std::fs::create_dir_all(home.keys()).unwrap();
        std::fs::write(hub.device_key(home), key.to_string()).unwrap();
        std::fs::write(hub.bearer(home), bearer.to_string()).unwrap();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_routings_rental_is_the_card_and_count_asked_for() {
        use axum::{Json, Router, http::StatusCode, routing::{get, post}};

        let (quoted, mut quotes) = tokio::sync::mpsc::unbounded_channel::<serde_json::Value>();
        let hub = Router::new()
            .route("/v1/rental-skus", get(|| async { Json(serde_json::json!([])) }))
            .route("/v1/rental-quotes", post(move |Json(ask): Json<serde_json::Value>| async move {
                quoted.send(ask).unwrap();
                Json(serde_json::json!({"price_usd_micros_per_hour": 1, "container_disk_gb": 300, "expected_price": {}}))
            }))
            .route("/v1/rentals", post(|| async {
                (StatusCode::CONFLICT, Json(serde_json::json!({"error": {"kind": "conflict", "code": "rental.price_rose", "message": "rtx-5090 now costs $9.00/h"}})))
            }));
        let listen = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = api::config::Origin::parse(&format!("http://{}", listen.local_addr().unwrap())).unwrap();
        let server = tokio::spawn(async move { axum::serve(listen, hub).await.unwrap() });

        let dir = tempfile::tempdir().unwrap();
        let (api, _, id) = film_at(dir.path(), origin).await;
        let ask = serde_json::from_value::<RunRequest>(serde_json::json!({
            "target": "auto", "project": id, "terms": ["prompt=a cat"], "on": ["new:rtx-5090"], "gpus": 2, "agreed": {"usd_micros_per_hour": 5_000_000},
        })).unwrap();
        let quoted = crate::router::scoped_candidates_with_api(&api, None, "", "image", "a cat", &[]).await.unwrap();
        let input = crate::router::RouteInput { node_kind: "image".into(), original_prompt: "a cat".into(), mentions: vec![], user_params: Default::default(), images: vec![] };
        let routed = crate::router::prepare_route_with_api(&api, None, "", None, None, None, input, false).await.unwrap().candidates;
        for tools in [quoted, routed] {
            let cannot: Vec<_> = tools.iter().filter(|tool| api::builtins::servable(&tool.id).is_err()).map(|tool| &tool.id).collect();
            assert!(!tools.is_empty() && cannot.is_empty(), "routing may choose tools this build can't run: {cannot:?}");
        }
        super::request(&api, "size", ask).await.unwrap();
        let store = crate::store::RunStore::Project(api.projects.store(&api, &id).await.unwrap());
        let (row, _) = store.recorded(&super::auto_route_run_key("size")).unwrap().expect("no routing run");
        api.machines.rent_for(&row, row.wants.strip_prefix("new:").unwrap());
        let ordered = tokio::time::timeout(std::time::Duration::from_secs(30), quotes.recv()).await.expect("no card was quoted").unwrap();
        assert_eq!((ordered["sku"].as_str(), ordered["accelerator_count"].as_i64()), (Some("rtx-5090"), Some(2)), "{ordered}");
        // Refused, the run says the Hub's own code: that its price has risen, and not any other refusal (cl-1721).
        let refused = async {
            loop {
                if let Some(reason) = store.recorded(&super::auto_route_run_key("size")).unwrap().unwrap().0.reason { break reason; }
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            }
        };
        assert_eq!(tokio::time::timeout(std::time::Duration::from_secs(30), refused).await.expect("the run wasn't refused").code, "rental.price_rose");
        server.abort();
    }

    /// A key is one job's: another job sent under it is refused, and the first still does its last step.
    #[tokio::test]
    async fn a_job_refused_for_its_key_leaves_the_first_jobs_last_step() {
        let dir = tempfile::tempdir().unwrap();
        let home = platform::paths::Home::under(dir.path());
        home.open().unwrap();
        let hub = api::config::Origin::parse("http://127.0.0.1:9").unwrap();
        signed_in(&home, &hub);
        let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
        let cfg = api::config::Config { hub_url: hub, ..Default::default() };
        let machines = crate::machines::Machines::start_with_resume(calcifer.clone(), home, dir.path(), &cfg, false);
        let api = crate::api::Api::new(calcifer.clone(), machines, "job-key-test");
        let store = calcifer.maintenance_store();
        calcifer.plan(None, "job", &crate::hub::after::After::Told).unwrap();
        let kept = store.after_step("job").unwrap();
        store.submit("job", "first", recorded_run("job", None, "a download", dir.path())).unwrap();

        let ask = RunRequest {
            target: api::calcifer::hub::job::MODEL_UPLOAD.into(),
            input: serde_json::json!({"source": "hf://someone/model", "destination": "someone/model", "lane": "bf16"}).as_object().cloned(),
            ..Default::default()
        };
        assert_eq!(super::request(&api, "job", ask).await.unwrap_err().code, "idempotency_conflict");
        assert!(kept.is_some());
        assert_eq!(store.after_step("job").unwrap(), kept);
    }

    #[tokio::test]
    async fn auto_plan_binding_roundtrips_in_state_db_without_inference_cl1368() {
        use super::{load_bound_auto_plan, save_bound_auto_plan};
        use crate::router::AutoRoutePlan;
        use api::calcifer::project::AutoRouteProvenance;
        use std::collections::BTreeMap;

        let dir = tempfile::tempdir().unwrap();
        let home = platform::paths::Home::under(dir.path());
        home.open().unwrap();
        let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
        let cfg = api::config::Config::default();
        let machines = crate::machines::Machines::start_with_resume(calcifer.clone(), home, dir.path(), &cfg, false);
        let api = crate::api::Api::new(calcifer.clone(), machines.clone(), "auto-plan-test");

        let plan = AutoRoutePlan {
            model_key: "flux-2/image".into(),
            tool: "flux-2/image".into(),
            prompt_field: "prompt".into(),
            models_override: None,
            lora_override: None,
            params: BTreeMap::new(),
            prompt: "A tabby cat on a sunlit windowsill".into(),
            negative_prompt: None,
            provenance: AutoRouteProvenance {
                router_model: Some("qwen4".into()),
                tool: "flux-2/image".into(),
                checkpoint: None,
                loras: vec![],
                params: BTreeMap::new(),
                prompt: "A tabby cat on a sunlit windowsill".into(),
                negative_prompt: None,
                rationale: Some("Best photorealistic image model".into()),
                warnings: vec![],
            },
        };
        save_bound_auto_plan(&api, None, "key-standalone-1", "sha256:abc", &plan).await.unwrap();
        let loaded = load_bound_auto_plan(&api, None, "key-standalone-1", "sha256:abc")
            .await
            .unwrap()
            .expect("plan must load from state.db");
        assert_eq!(loaded, plan);

        // Digest mismatch on the same key must refuse with idempotency_conflict:
        let conflict = load_bound_auto_plan(&api, None, "key-standalone-1", "sha256:other")
            .await
            .unwrap_err();
        assert_eq!(conflict.code, "idempotency_conflict");

        machines.close();
        calcifer.close();
    }

    /// The packages aren't in this crate: LTX's answer to 20 s stands in for them.
    pub(crate) fn ltx_makes_no_20_seconds() {
        ::api::builtins::asked_through(|package, _, _, request| (package == "_/ltx-2.5" && request["duration_s"].as_f64() == Some(20.0)).then(|| "up to 12 seconds".into()));
    }

    /// cr-760: 20 s at 1080p of a model that makes 12 were quoted, a card rented for them and 38 GB downloaded before it said no.
    #[test]
    fn what_a_package_wont_do_is_said_before_a_rental_is_quoted() {
        ltx_makes_no_20_seconds();
        deep(async {
            let dir = tempfile::tempdir().unwrap();
            // Its Hub answers nobody: a quote would fail otherwise.
            let (api, _, id) = film_of(offline(dir.path()), dir.path()).await;
            let ask = |seconds: u32| RunRequest {
                target: "ltx-2.5/generate".into(), on: vec![super::On::New("rtx-4090".into())], project: Some(id.clone()),
                input: serde_json::json!({"prompt": "Rain on a tin roof.", "resolution": "1080p", "duration_s": seconds}).as_object().cloned(), ..Default::default()
            };
            let refused = super::priced(&api, ask(20)).await.map(drop).unwrap_err();
            assert_eq!((refused.code.as_str(), refused.message.as_str()), ("invalid_request", "up to 12 seconds"));
            assert_ne!(super::priced(&api, ask(6)).await.map(drop).map_err(|refused| refused.code.clone()), Err("invalid_request".into()));
            api.down().await.unwrap();
        });
    }

    /// cr-760: a run that named a machine without a GPU downloaded its model there, and only then heard that it needs one.
    #[test]
    fn a_run_that_names_a_machine_without_a_gpu_is_refused() {
        use api::machine as v1;
        deep(async {
            let dir = tempfile::tempdir().unwrap();
            let (api, _, id) = film_of(offline(dir.path()), dir.path()).await;
            crate::project::files_room_tests::rental(&api, "bare", 1, Some(1 << 40));
            let with_a_card = api.machines.live_frame("bare").unwrap();
            for (target, input) in [("qwen3/ask", serde_json::json!({"prompt": "Hi"})), ("flux.3-klein/image", serde_json::json!({"prompt": "A cat"}))] {
                let ask = RunRequest {
                    target: target.into(), on: vec![super::On::Machine("bare".into())], project: Some(id.clone()), no_enhance: true,
                    input: input.as_object().cloned(), ..Default::default()
                };
                let mut code = async |frame: &v1::StatusFrame| {
                    api.machines.stream_test_frame("bare", frame.clone());
                    super::prepare(&api, target, &ask, super::For::Run).await.map(drop).map_err(|refused| (refused.code.clone(), refused.message.clone()))
                };
                let refused = code(&v1::StatusFrame { gpus: vec![], serving_gpus: 0, ..with_a_card.clone() }).await.unwrap_err();
                assert_eq!((refused.0.as_str(), refused.1.as_str()), ("machine_no_gpu", "bare has no GPU, and this needs one: run it on a new rental."), "{target}");
                assert_eq!(code(&with_a_card).await, Ok(()), "{target}");
            }
            api.down().await.unwrap();
        });
    }

    /// Somebody whose driver is too old was told that they have no GPU, and to rent one. A new driver costs nothing.
    #[test]
    fn a_driver_that_is_too_old_is_named_and_no_rental() {
        use api::machine as v1;
        deep(async {
            let dir = tempfile::tempdir().unwrap();
            let (api, _, id) = film_of(offline(dir.path()), dir.path()).await;
            crate::project::files_room_tests::rental(&api, "bare", 1, Some(1 << 40));
            let with_a_card = api.machines.live_frame("bare").unwrap();
            let node = v1::NodeStatus { gpu_problems: vec![platform::gpu::below_floor("535.54").unwrap()], ..with_a_card.node.clone() };
            let old = v1::StatusFrame { node, gpus: vec![], serving_gpus: 0, ..with_a_card };
            // It starts for the run anyway, and would then say what's really here: that comes first.
            api.machines.local_up().await.unwrap();
            while api.machines.live_frame("local").is_none() {
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            }
            // Named, and as the only machine of a run that names none.
            for (machine, on) in [("bare", vec![super::On::Machine("bare".into())]), ("local", vec![])] {
                api.machines.stream_test_frame(machine, old.clone());
                let ask = RunRequest {
                    target: "qwen3/ask".into(), on, project: Some(id.clone()), no_enhance: true,
                    input: serde_json::json!({"prompt": "Hi"}).as_object().cloned(), ..Default::default()
                };
                let refused = super::prepare(&api, machine, &ask, super::For::Run).await.map(drop).unwrap_err();
                let here = if machine == "local" { "This computer" } else { machine };
                let says = format!("{here} can't use its GPU: the NVIDIA driver 535.54 is too old, update it to {} or newer.", platform::gpu::DRIVER_FLOOR);
                assert_eq!((refused.code.as_str(), refused.message.as_str()), ("machine_gpu_unusable", says.as_str()));
                assert!(!serde_json::to_string(&refused).unwrap().contains("new:"), "{refused:?}");
            }
            api.down().await.unwrap();
        });
    }

    #[tokio::test]
    async fn unmigrated_builtin_refuses_upfront_before_quoting_or_renting_on_new() {
        use super::{check_native_servable, priced, request};
        use api::builtins::BuiltinUnavailable;
        use api::calcifer::{On, RunRequest};
        use api::error::Kind;
        use axum::{Json, Router, extract::Path as AxumPath, http::StatusCode, routing::get};

        // Every remaining embedded builtin in the trimmed catalog is servable.
        for builtin in api::builtins::all() {
            assert!(
                builtin.servable().is_ok(),
                "embedded builtin {} must be servable",
                builtin.package
            );
        }

        // Deleted unmigrated legacy models are absent from the embedded catalog.
        for dead in ["kandinsky-6", "sdxl", "flux-2", "qwen3.6"] {
            assert!(
                api::builtins::find(dead).is_none(),
                "deleted legacy catalog entry {dead} must not be embedded"
            );
        }

        // Spin up a local loopback mock Hub serving live-shape non-`.wasm` release cards for
        // retired `_/*` models (matching production TensorHub) plus a `.wasm` package and a
        // renamed native Strassen package.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let hub_origin = format!("http://{}", listener.local_addr().unwrap());
        let asked = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let asked_of_hub = asked.clone();
        let routes = Router::new()
            .route(
                "/v1/packages/{org}/{name}",
                get(|AxumPath((org, name)): AxumPath<(String, String)>| async move {
                    let pkg = format!("{org}/{name}");
                    let known = matches!(
                        pkg.as_str(),
                        "_/kandinsky-6" | "_/sdxl" | "_/flux-2" | "_/qwen3.6" | "acme/audio-tts" | "sdxl/image" | "acme/klein-preview"
                    );
                    if !known {
                        return (
                            StatusCode::NOT_FOUND,
                            Json(serde_json::json!({"error": {"code": "package_not_found", "message": "absent"}})),
                        );
                    }
                    (
                        StatusCode::OK,
                        Json(serde_json::json!({
                            "package": {
                                "org": org,
                                "name": name,
                                "created_at": "2026-12-24T00:00:00Z",
                                "latest_release": "0.14.0"
                            },
                            "releases": [{ "release": "0.14.0" }]
                        })),
                    )
                }),
            )
            .route(
                "/v1/packages/{org}/{name}/releases/{release}",
                get(|AxumPath((org, name, release)): AxumPath<(String, String, String)>| async move {
                    let pkg = format!("{org}/{name}");
                    let card = match pkg.as_str() {
                        "_/kandinsky-6" => serde_json::json!({
                            "release": { "release": release, "digest": "sha256:aa", "created_at": "2026-12-24T00:00:00Z" },
                            "summary": "Kandinsky 6",
                            "manifest": {
                                "format": "cozy.package/1",
                                "package": pkg,
                                "release": release,
                                "family": "kandinsky6",
                                "functions": [{
                                    "name": "generate",
                                    "request": { "fields": [{ "name": "prompt", "type": "str" }] },
                                    "result": { "fields": [{ "name": "video", "type": { "asset": "video" } }] }
                                }]
                            },
                            "files": [],
                            "benchmark_rows": []
                        }),
                        "_/sdxl" => serde_json::json!({
                            "release": { "release": release, "digest": "sha256:bb", "created_at": "2026-12-24T00:00:00Z" },
                            "summary": "SDXL",
                            "manifest": {
                                "format": "cozy.package/1",
                                "package": pkg,
                                "release": release,
                                "family": "sdxl",
                                "functions": [
                                    {
                                        "name": "image",
                                        "request": { "fields": [{ "name": "prompt", "type": "str" }] },
                                        "result": { "fields": [{ "name": "image", "type": { "asset": "image" } }] }
                                    },
                                    {
                                        "name": "quantize",
                                        "accelerator": false,
                                        "models": [{ "slot": "source", "class": "Model", "weights": true, "required": true }],
                                        "weights_outputs": [{ "output_id": "int8" }],
                                        "request": { "fields": [{ "name": "lane", "type": "str" }] },
                                        "result": { "input": "model" }
                                    }
                                ],
                                "recipes": [{
                                    "name": "int8",
                                    "lane": "int8",
                                    "model": { "class": "Sdxl", "component_use": { "denoise": ["unet"] } },
                                    "plan": { "kind": "quantization", "encoding": "int8.convrot", "components": ["unet"], "include": ["unet.*"] }
                                }]
                            },
                            "files": [],
                            "benchmark_rows": []
                        }),
                        "_/flux-2" => serde_json::json!({
                            "release": { "release": release, "digest": "sha256:cc", "created_at": "2026-12-24T00:00:00Z" },
                            "summary": "FLUX.2",
                            "manifest": {
                                "format": "cozy.package/1",
                                "package": pkg,
                                "release": release,
                                "family": "flux2",
                                "functions": [{
                                    "name": "image",
                                    "request": { "fields": [{ "name": "prompt", "type": "str" }] },
                                    "result": { "fields": [{ "name": "image", "type": { "asset": "image" } }] }
                                }]
                            },
                            "files": [],
                            "benchmark_rows": []
                        }),
                        "_/qwen3.6" => serde_json::json!({
                            "release": { "release": release, "digest": "sha256:dd", "created_at": "2026-12-24T00:00:00Z" },
                            "summary": "Qwen 3.6",
                            "manifest": {
                                "format": "cozy.package/1",
                                "package": pkg,
                                "release": release,
                                "family": "llm",
                                "functions": [{
                                    "name": "ask",
                                    "request": { "fields": [{ "name": "prompt", "type": "str" }] },
                                    "result": { "fields": [{ "name": "text", "type": "str" }] }
                                }]
                            },
                            "files": [],
                            "benchmark_rows": []
                        }),
                        "acme/audio-tts" | "sdxl/image" | "flux-3-klein/image" | "flux.3-klein/speak" | "ideogram-4/speak" => serde_json::json!({
                            "release": { "release": release, "digest": "sha256:ee", "created_at": "2026-12-24T00:00:00Z" },
                            "summary": "Wasm Audio TTS",
                            "wasm": { "sha256": "0000000000000000000000000000000000000000000000000000000000000001", "size": 128 },
                            "manifest": {
                                "format": "cozy.package/1",
                                "package": pkg,
                                "release": release,
                                "module": { "world": "cozy:package@0.3.0" },
                                "functions": [{
                                    "name": "speak",
                                    "request": { "fields": [{ "name": "prompt", "type": "str" }] },
                                    "result": { "fields": [{ "name": "audio", "type": { "asset": "audio" } }] }
                                }]
                            },
                            "files": [],
                            "benchmark_rows": []
                        }),
                        "acme/klein-preview" => {
                            let mut manifest = api::builtins::find("_/flux.3-klein").unwrap().interface_value();
                            manifest["package"] = serde_json::json!(pkg);
                            manifest["release"] = serde_json::json!(release);
                            serde_json::json!({
                                "release": { "release": release, "digest": "sha256:ff", "created_at": "2026-12-24T00:00:00Z" },
                                "summary": "Renamed FLUX.3 Klein",
                                "manifest": manifest,
                                "files": [],
                                "benchmark_rows": []
                            })
                        }
                        _ => {
                            return (
                                StatusCode::NOT_FOUND,
                                Json(serde_json::json!({"error": {"code": "release_not_found", "message": "absent"}})),
                            );
                        }
                    };
                    (StatusCode::OK, Json(card))
                }),
            )
            .route(
                "/v1/models/{org}/{name}",
                get(|AxumPath((org, name)): AxumPath<(String, String)>| async move {
                    Json(serde_json::json!({"model": {"org": org, "name": name, "latest_release": "0.14.0"}, "releases": [{"release": "0.14.0"}]}))
                }),
            )
            .layer(axum::middleware::from_fn(move |request: axum::extract::Request, next: axum::middleware::Next| {
                asked_of_hub.lock().unwrap().push(request.uri().path().to_owned());
                next.run(request)
            }));
        tokio::spawn(async move {
            axum::serve(listener, routes).await.unwrap();
        });

        let dir = tempfile::tempdir().unwrap();
        let home = platform::paths::Home::under(dir.path());
        home.open().unwrap();
        let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
        let cfg = api::config::Config::default();
        let machines = crate::machines::Machines::start_with_resume(
            calcifer.clone(),
            home,
            dir.path(),
            &cfg,
            false,
        );
        let api = crate::api::Api::new(calcifer.clone(), machines.clone(), "unmigrated-refusal-test");

        // Retired/unmigrated non-`.wasm` `_/*` Hub cards refuse upfront during BOTH quoting
        // (`POST /v1/run-quotes`) and submission (`POST /v1/runs`) on a new rental BEFORE renting
        // a GPU or downloading weights (cr-446 / cl-1498).
        for target in ["kandinsky-6/generate", "sdxl/image", "flux-2/image", "qwen3.6/ask"] {
            let ask = RunRequest {
                target: target.into(),
                hub: hub_origin.clone(),
                on: vec![On::New("rtx-4090".into())],
                ..Default::default()
            };
            let quote_err = priced(&api, ask.clone())
                .await
                .expect_err("retired non-wasm Hub card quote on a new rental must refuse upfront");
            assert_eq!(quote_err.kind, Kind::Validation, "{target}: {quote_err}");
            assert_eq!(quote_err.code, BuiltinUnavailable::UNMIGRATED_CODE, "{target}: {quote_err}");
            assert!(
                quote_err.remedy.as_deref().is_some_and(|r| r.contains("flux.3-klein")),
                "expected actionable remedy naming enabled models for {target}, got: {:?}",
                quote_err.remedy
            );

            let run_err = request(&api, &format!("k-unmigrated-{target}"), ask)
                .await
                .expect_err("retired non-wasm Hub card run on a new rental must refuse upfront");
            assert_eq!(run_err.kind, Kind::Validation, "{target}: {run_err}");
            assert_eq!(run_err.code, BuiltinUnavailable::UNMIGRATED_CODE, "{target}: {run_err}");
        }

        // A removed model's name is its own, whatever the Hub has under it: absent, an account's package, or no Hub at all.
        for (target, hub, why) in [
            ("kandinsky-6/generate", hub_origin.as_str(), "Kandinsky 6.0 isn't in this version of Cozy"),
            ("ideogram-4/speak", hub_origin.as_str(), "Ideogram 4 isn't in this version of Cozy"),
            ("qwen_image/image@1.0.0", "http://127.0.0.1:9", "Qwen-Image isn't in this version of Cozy; use qwen-image-2/image instead"),
            ("sdxl/image", hub_origin.as_str(), "SDXL isn't in this version of Cozy"),
            ("SDXL/image@1.0.0", hub_origin.as_str(), "SDXL isn't in this version of Cozy"),
            ("flux-2/image", "http://127.0.0.1:9", "FLUX.2 Klein isn't in this version of Cozy; use flux.3-klein/image instead"),
            ("upscale-models/upscale_image", hub_origin.as_str(), "DAT2 isn't in this version of Cozy; use seedvr2/upscale_image instead"),
            ("upscale-dat2/upscale_image@0.1.0", "http://127.0.0.1:9", "DAT2 isn't in this version of Cozy; use seedvr2/upscale_image instead"),
        ] {
            let ask = RunRequest { target: target.into(), hub: hub.into(), on: vec![On::New("rtx-4090".into())], ..Default::default() };
            let refused = priced(&api, ask).await.expect_err(target);
            assert_eq!(refused.message, format!("{target} cannot run: {why}"));
            let described = super::target::describe(&api, hub, target, None, None, &On::New("rtx-4090".into())).await.expect_err(target);
            assert_eq!(described.code, BuiltinUnavailable::UNMIGRATED_CODE, "{target}: {described}");
            let list = serde_json::json!({"models": ["acme/weights", target], "hub": hub}).to_string();
            let prefetched = super::prefetch_upcoming(axum::extract::State(api.clone()), Ok(list.into())).await.expect_err(target);
            assert_eq!(prefetched.0.message, refused.message);
            let package = serde_json::json!({"package": target.split('@').next(), "hub": hub}).to_string();
            let installed = crate::toolbox::install_package(axum::extract::State(api.clone()), Ok(package.into())).await.expect_err(target);
            assert_eq!(installed.0.code, "package_name_taken", "{target}");
            let input = serde_json::from_value(serde_json::json!({"package": target.split('@').next()})).unwrap();
            let on_a_machine = RunRequest { target: api::calcifer::hub::job::PACKAGE_INSTALL.into(), input: Some(input), hub: hub.into(), on: vec![On::New("rtx-4090".into())], ..Default::default() };
            assert_eq!(priced(&api, on_a_machine).await.expect_err(target).code, "package_name_taken", "{target}");
        }

        // So is the name of a built-in, with a release or a function it doesn't have too, for a run and for a prefetch.
        let on = On::New("rtx-4090".into());
        for hub in [hub_origin.as_str(), "http://127.0.0.1:9"] {
            for target in ["flux-3-klein/image@9.9.9", "flux.3-klein/speak", "flux.3-klein/speak@0.14.0", "flux_3_klein/speak"] {
                let super::Resolved::Release { package, .. } = super::target::foreseen(&api, hub, target, None, &on).await.expect(target);
                assert_eq!(package, "_/flux.3-klein", "{target}");
            }
        }
        assert!(super::target::describe(&api, &hub_origin, "flux.3-klein/speak", None, None, &on).await.is_err());
        for package in ["flux-3-klein/image", "flux_3_klein/image", "ideogram-4/speak"] {
            let asked = serde_json::json!({"package": package, "hub": hub_origin}).to_string();
            let installed = crate::toolbox::install_package(axum::extract::State(api.clone()), Ok(asked.into())).await.expect_err(package);
            assert_eq!(installed.0.code, "package_name_taken", "{package}");
        }
        let spaced = serde_json::json!({"models": ["sdxl/image @1.0.0"], "hub": hub_origin}).to_string();
        assert_eq!(super::prefetch_upcoming(axum::extract::State(api.clone()), Ok(spaced.into())).await.expect_err("spaced").0.code, BuiltinUnavailable::UNMIGRATED_CODE);

        // Host-owned `quantize` recipes remain unblocked by `model_unmigrated`.
        let quantize_ask = RunRequest {
            target: "sdxl/quantize".into(),
            hub: hub_origin.clone(),
            on: vec![On::New("rtx-4090".into())],
            recipes: true,
            ..Default::default()
        };
        if let Err(err) = priced(&api, quantize_ask).await {
            assert_ne!(
                err.code,
                BuiltinUnavailable::UNMIGRATED_CODE,
                "quantize recipe must not be blocked as model_unmigrated: {err}"
            );
        }

        // Hub-published `.wasm` packages and valid renamed native Strassen packages are NOT blocked.
        let wasm_ask = RunRequest {
            target: "acme/audio-tts/speak".into(),
            hub: hub_origin.clone(),
            on: vec![On::New("rtx-4090".into())],
            ..Default::default()
        };
        if let Err(err) = priced(&api, wasm_ask).await {
            assert_ne!(
                err.code,
                BuiltinUnavailable::UNMIGRATED_CODE,
                "Hub .wasm package must not be blocked as model_unmigrated: {err}"
            );
        }

        let mut renamed_klein = api::builtins::find("_/flux.3-klein").unwrap().interface_value();
        renamed_klein["package"] = serde_json::json!("acme/klein-preview");
        assert!(
            check_native_servable("acme/klein-preview", "acme/klein-preview/image", &renamed_klein, false, false).is_ok(),
            "renamed active native Strassen package must stay servable"
        );
        let asked = asked.lock().unwrap().join(" ");
        let others = ["/sdxl/image", "/flux-3-klein/image", "/flux.3-klein/speak", "/ideogram-4/speak"];
        assert!(asked.contains("/acme/audio-tts") && !others.iter().any(|other| asked.contains(other)), "{asked}");

        machines.close();
        calcifer.close();
    }

    #[test]
    fn direct_run_honors_rewriter_and_no_enhance_flags_cl1496() {
        use ::api::canonical_prompt::EnhancerMode;
        use super::resolve_direct_run_enhancer_mode;

        // 1. `--no-enhance` always forces Off (even when global is Qwen4 or `--rewriter` is set).
        let no_enh = RunRequest {
            target: "flux.3-klein/image".into(),
            no_enhance: true,
            rewriter: Some("qwen4".into()),
            ..Default::default()
        };
        assert_eq!(
            resolve_direct_run_enhancer_mode(&no_enh, EnhancerMode::Qwen4).unwrap(),
            EnhancerMode::Off
        );

        // 2. Explicit `--rewriter` overrides global setting across built-in and custom package targets.
        for (raw, expected) in [
            ("qwen4", EnhancerMode::Qwen4),
            ("native", EnhancerMode::Official),
            ("official", EnhancerMode::Official),
            ("off", EnhancerMode::Off),
            ("raw", EnhancerMode::Off),
            (
                "acme/my-enhancer/enhance",
                EnhancerMode::Custom("acme/my-enhancer/enhance".into()),
            ),
        ] {
            let ask = RunRequest {
                target: "flux.3-klein/image".into(),
                rewriter: Some(raw.into()),
                ..Default::default()
            };
            assert_eq!(
                resolve_direct_run_enhancer_mode(&ask, EnhancerMode::Off).unwrap(),
                expected,
                "rewriter={raw}"
            );
        }

        // 3. Invalid `--rewriter` (including 2-segment Hub checkpoint refs) refuses loudly with `rewriter_invalid`.
        for bad_raw in ["not-a-valid-rewriter", "qwen/qwen3.5-9b"] {
            let bad = RunRequest {
                target: "flux.3-klein/image".into(),
                rewriter: Some(bad_raw.into()),
                ..Default::default()
            };
            let err = resolve_direct_run_enhancer_mode(&bad, EnhancerMode::Qwen4).unwrap_err();
            assert_eq!(err.code, "rewriter_invalid", "bad_raw={bad_raw}");
        }

        // 4. Absent flags inherit global `calcifer.prompt_enhancer`.
        let default_ask = RunRequest {
            target: "flux.3-klein/image".into(),
            ..Default::default()
        };
        assert_eq!(
            resolve_direct_run_enhancer_mode(&default_ask, EnhancerMode::Official).unwrap(),
            EnhancerMode::Official
        );

        // 5. Structured prompt compilation + write-back preserves references on direct `cozy run`.
        let klein_iface = ::api::builtins::find("flux.3-klein")
            .expect("flux.3-klein builtin")
            .interface();
        let klein_call = klein_iface
            .callables
            .iter()
            .find(|c| c.name == "image")
            .expect("image callable");
        let mut payload: serde_json::Map<String, serde_json::Value> = serde_json::from_value(
            serde_json::json!({
                "prompt": {
                    "text": "Put image 1 on a skateboard",
                    "references": [{
                        "key": "hero",
                        "role": "reference",
                        "type": "image",
                        "file": "sha256:1111111111111111111111111111111111111111111111111111111111111111"
                    }]
                },
                "aspect_ratio": "16:9"
            }),
        )
        .unwrap();
        let (_, canonical) = crate::enhance::compile_bound_bundle(
            "flux.3-klein",
            klein_call,
            &payload,
            None,
            &::api::param_inference::collect_explicit_fields(&payload),
            &std::collections::HashMap::new(),
        )
        .expect("compile_bound_bundle extracts structured prompt");
        assert_eq!(canonical.prompt, "Put image 1 on a skateboard");
        assert_eq!(canonical.media.len(), 1);
        assert_eq!(canonical.media[0].label, "image 1");
        assert_eq!(canonical.aspect_ratio.as_deref(), Some("16:9"));
        assert!(crate::enhance::apply_enhanced_prompt_to_payload(
            "prompt",
            &mut payload,
            "A vivid shot of image 1 riding a maple skateboard down a sunlit street."
        ));
        assert_eq!(
            payload["prompt"]["text"],
            "A vivid shot of image 1 riding a maple skateboard down a sunlit street."
        );
        assert_eq!(payload["prompt"]["references"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn unwritten_apply_plan_binds_non_builtin_wasm_package_and_reorders_inputs() {
        use std::collections::{BTreeMap, BTreeSet};

        use super::{Unwritten, bind, v1};
        use ::api::{
            canonical_prompt::EnhancerMode,
            invocation_plan::{AssetRole, AvailableAsset, PromptBundle, PromptFormKind},
            param_inference::InferableParamSpec,
        };
        use serde_json::{Map, Value, json};

        let wasm_pkg = "alice/custom-image";
        assert!(::api::builtins::find(wasm_pkg).is_none());

        let callable_doc = json!({
            "name": "generate",
            "request": {
                "fields": [
                    {
                        "name": "prompt",
                        "type": {
                            "prompt": {
                                "kinds": ["image"],
                                "max": 4,
                                "promote_edit_to_front": true,
                                "labels": [{ "as": "<ref:{n}>" }]
                            }
                        }
                    },
                    { "name": "aspect_ratio", "type": "shape", "extra": { "inferable": true } },
                    { "name": "steps", "type": "int", "extra": { "inferable": true } }
                ]
            }
        });

        let digest_body = "sha256:1111111111111111111111111111111111111111111111111111111111111111";
        let digest_face = "sha256:2222222222222222222222222222222222222222222222222222222222222222";
        let bundle = PromptBundle {
            human_prompt: "<hero> walking away on a beach".into(),
            available_assets: vec![
                AvailableAsset {
                    id: "hero.body".into(),
                    group: Some("hero".into()),
                    kind: "image".into(),
                    role: AssetRole::CharacterBody,
                    asset: digest_body.into(),
                    description: Some("Full body sheet".into()),
                    mentioned: true,
                    locked_edit: false,
                    locked_include: false,
                    slot_only: false,
                    asset_type: Some("character".into()),
                    metadata: Map::new(),
                    raw_ref: None,
                },
                AvailableAsset {
                    id: "hero.face".into(),
                    group: Some("hero".into()),
                    kind: "image".into(),
                    role: AssetRole::CharacterFace,
                    asset: digest_face.into(),
                    description: Some("Face closeup sheet".into()),
                    mentioned: true,
                    locked_edit: false,
                    locked_include: false,
                    slot_only: false,
                    asset_type: Some("character".into()),
                    metadata: Map::new(),
                    raw_ref: None,
                },
            ],
            target_model: format!("{wasm_pkg}/generate"),
            prompt_form: PromptFormKind::Words,
            locked_params: BTreeMap::from([("steps".into(), json!(20))]),
            inferable_params: vec![
                InferableParamSpec {
                    name: "aspect_ratio".into(),
                    ty: "aspect_ratio".into(),
                    choices: vec![],
                    min: None,
                    min_exclusive: false,
                    max: None,
                    max_exclusive: false,
                    clamp_from_max: None,
                    min_ratio: Some(0.25),
                    max_ratio: Some(4.0),
                    allowed_ratios: vec![],
                    default: None,
                    keeps: None,
                },
                InferableParamSpec {
                    name: "steps".into(),
                    ty: "int".into(),
                    choices: vec![],
                    min: Some(1.0),
                    min_exclusive: false,
                    max: Some(50.0),
                    max_exclusive: false,
                    clamp_from_max: None,
                    min_ratio: None,
                    max_ratio: None,
                    allowed_ratios: vec![],
                    default: None,
                    keeps: None,
                },
            ],
            ref_limits: None,
            edit_mode: None,
            negative_prompt: None,
            aspect_ratio: None,
            duration_s: None,
            generate_audio: None,
            hear_source_audio: None,
        };

        let rewriting: crate::enhance::Rewriting = serde_json::from_value(json!({
            "target": "_/prompt-enhancer/enhance",
            "input": {},
            "cache_key": "test-wasm-key",
            "mode": EnhancerMode::Qwen4,
            "label": "Qwen-4",
            "inferable_params": bundle.inferable_params,
            "bundle": bundle,
            "pinned_references": [],
            "model": format!("{wasm_pkg}/generate"),
            "in_form": false
        }))
        .expect("rewriting deserializes");

        let unwritten = Unwritten {
            rewriting,
            field: "prompt".into(),
            package: wasm_pkg.into(),
            entrypoint: "generate".into(),
            explicit_fields: BTreeSet::from(["steps".into()]),
            callable_doc: Some(callable_doc),
            chosen: vec![],
        };
        // Verify round-trip persistence through SQLite job JSON preserves `callable_doc`.
        let encoded = serde_json::to_vec(&unwritten).expect("unwritten serializes");
        let unwritten: Unwritten = serde_json::from_slice(&encoded).expect("unwritten deserializes");

        let initial_payload = json!({
            "prompt": {
                "text": "<hero> walking away on a beach",
                "references": [
                    { "key": "hero.body", "type": "image", "file": digest_body, "role": "reference" },
                    { "key": "hero.face", "type": "image", "file": digest_face, "role": "reference" }
                ]
            },
            "steps": 20
        });
        let spec = v1::RunSpec {
            payload: Some(bind::json_object(initial_payload.as_object().unwrap())),
            inputs: vec![
                v1::InputFile {
                    field: "prompt.references.0.file".into(),
                    digest: digest_body.into(),
                    length: 1024,
                    media_type: "image/png".into(),
                    order: 0,
                },
                v1::InputFile {
                    field: "prompt.references.1.file".into(),
                    digest: digest_face.into(),
                    length: 1024,
                    media_type: "image/png".into(),
                    order: 1,
                },
            ],
            ..Default::default()
        };

        // 1. Omitting `hero.face` expands `<hero>` -> `<ref:1>`, prunes references & `spec.inputs`,
        //    and applies only non-locked inferred params (`aspect_ratio`, never user-locked `steps`).
        let made = crate::enhance::EnhancedResult {
            prompt: "Rear view of <hero> walking toward sunset waves.".into(),
            rewriter: "qwen4".into(),
            rewriter_label: "Qwen-4".into(),
            checkpoint: String::new(),
            reused: false,
            timing_ms: 100,
            params: BTreeMap::from([
                ("aspect_ratio".into(), json!("16:9")),
                ("steps".into(), json!(8)),
            ]),
            selected_references: vec!["hero.body".into()],
            omitted_references: vec!["hero.face".into()],
            pinned_references: vec![],
        };
        let applied = unwritten
            .apply_plan_spec(&spec, &made)
            .expect("stage 3 binds non-builtin wasm");
        let sent: Value = serde_json::from_str(applied.payload.get()).unwrap();
        assert_eq!(
            sent["prompt"]["text"],
            json!("Rear view of <ref:1> walking toward sunset waves.")
        );
        assert_eq!(sent["prompt"]["references"].as_array().unwrap().len(), 1);
        assert_eq!(sent["prompt"]["references"][0]["file"], json!(digest_body));
        assert_eq!(sent["aspect_ratio"], json!("16:9"));
        assert_eq!(sent["steps"], json!(20));
        assert_eq!(applied.selected_references, vec!["hero.body"]);
        assert_eq!(applied.omitted_references, vec!["hero.face"]);
        let pruned_inputs = applied.inputs.expect("inputs pruned for omitted ref");
        assert_eq!(pruned_inputs.len(), 1);
        assert_eq!(pruned_inputs[0].digest, digest_body);
        assert_eq!(pruned_inputs[0].field, "prompt.references.0.file");
        assert_eq!(pruned_inputs[0].order, 0);

        // 2. Reordering references without omitting any also reorders `spec.inputs` to match.
        let reordered_made = crate::enhance::EnhancedResult {
            prompt: "Close-up of <hero.face> alongside <hero.body>.".into(),
            selected_references: vec!["hero.face".into(), "hero.body".into()],
            omitted_references: vec![],
            ..made
        };
        let reordered = unwritten
            .apply_plan_spec(&spec, &reordered_made)
            .expect("stage 3 binds reordered refs");
        let sent_reordered: Value = serde_json::from_str(reordered.payload.get()).unwrap();
        assert_eq!(
            sent_reordered["prompt"]["text"],
            json!("Close-up of <ref:1> alongside <ref:2>.")
        );
        let reordered_inputs = reordered.inputs.expect("inputs reordered to match references");
        assert_eq!(reordered_inputs.len(), 2);
        assert_eq!(reordered_inputs[0].digest, digest_face);
        assert_eq!(reordered_inputs[0].field, "prompt.references.0.file");
        assert_eq!(reordered_inputs[1].digest, digest_body);
        assert_eq!(reordered_inputs[1].field, "prompt.references.1.file");
    }

    #[test]
    fn cozy_run_rewrite_preserves_caller_reference_objects_unnamed_pictures_and_typeless_videos() {
        use std::collections::{BTreeMap, BTreeSet, HashMap};

        use super::{Unwritten, bind, v1};
        use ::api::canonical_prompt::EnhancerMode;
        use serde_json::{Map, Value, json};

        let h3 = ::api::builtins::find("minimax-h3").expect("minimax-h3");
        let h3_iface = h3.interface();
        let h3_call = h3_iface.callables.iter().find(|c| c.name == "generate").unwrap();

        let img_digest = format!("sha256:{}", "1".repeat(64));
        let vid_digest = format!("sha256:{}", "2".repeat(64));
        let aud_digest = format!("sha256:{}", "3".repeat(64));

        // Caller sends:
        // 1. Voice audio ref with `voice_owner` + `began_s`
        // 2. Video ref WITHOUT `type`, carrying `use_audio: true` + `box`
        // 3. Unnamed picture ref (no `key`)
        let voice_ref = json!({
            "key": "Voice",
            "type": "audio",
            "file": aud_digest,
            "voice_owner": "<Subject 1>",
            "began_s": 2.5
        });
        let video_ref = json!({
            "key": "Clip",
            "file": vid_digest,
            "use_audio": true,
            "box": [0.1, 0.2, 0.8, 0.9]
        });
        let unnamed_pic_ref = json!({
            "file": img_digest,
            "role": "reference"
        });

        let payload: Map<String, Value> = serde_json::from_value(json!({
            "prompt": {
                "text": "Speaker with <Voice> matching <Clip>",
                "references": [voice_ref, video_ref, unnamed_pic_ref]
            },
            "hear_source_audio": true,
            "generate_audio": true
        }))
        .unwrap();

        let media_kinds = HashMap::from([
            (img_digest.as_str(), "image"),
            (vid_digest.as_str(), "video"),
            (aud_digest.as_str(), "audio"),
        ]);
        let explicit = ::api::param_inference::collect_explicit_fields(&payload);
        let (bundle, canonical) = crate::enhance::compile_bound_bundle(
            h3.package,
            h3_call,
            &payload,
            Some("Speaker with <Voice> matching <Clip>"),
            &explicit,
            &media_kinds,
        )
        .expect("bundle compiled");

        // Unnamed picture is NEVER silently skipped, and typeless video is inferred as "video" (NOT "image")!
        assert_eq!(bundle.available_assets.len(), 3);
        assert_eq!(bundle.available_assets[0].id, "Voice");
        assert_eq!(bundle.available_assets[0].kind, "audio");
        assert_eq!(bundle.available_assets[1].id, "Clip");
        assert_eq!(bundle.available_assets[1].kind, "video");
        assert_eq!(bundle.available_assets[2].id, "ref_3");
        assert_eq!(bundle.available_assets[2].kind, "image");

        // Qwen-4 wire input only attaches the image digest (never the typeless video or audio)
        // and does not leak internal `raw_ref`.
        let wire = crate::enhance::build_bundle_enhancer_input(
            &bundle,
            "qwen4",
            "minimax-h3/generate",
            None,
            None,
            vec![],
            &[],
        );
        assert_eq!(wire["images"], json!([img_digest]));
        for asset in wire["available_assets"].as_array().unwrap() {
            assert!(asset.get("raw_ref").is_none(), "raw_ref must not be sent to Qwen-4");
        }
        assert_eq!(canonical.media[1].kind, "video");

        // Round-trip Unwritten through JSON persistence (SQLite job path) and apply a rewrite.
        let rewriting: crate::enhance::Rewriting = serde_json::from_value(json!({
            "target": "_/prompt-enhancer/enhance",
            "input": wire,
            "cache_key": "item9-h3-test",
            "mode": EnhancerMode::Qwen4,
            "label": "Qwen-4",
            "inferable_params": [],
            "bundle": bundle,
            "pinned_references": [],
            "model": "MiniMax-H3",
            "in_form": false
        }))
        .unwrap();
        let unwritten = Unwritten {
            rewriting,
            field: "prompt".into(),
            package: h3.package.into(),
            entrypoint: "generate".into(),
            explicit_fields: explicit,
            callable_doc: None,
            chosen: vec![],
        };
        let encoded = serde_json::to_vec(&unwritten).unwrap();
        let unwritten: Unwritten = serde_json::from_slice(&encoded).unwrap();

        let spec = v1::RunSpec {
            payload: Some(bind::json_object(&payload)),
            inputs: vec![
                v1::InputFile {
                    field: "prompt.references.0.file".into(),
                    digest: aud_digest.clone(),
                    length: 512,
                    media_type: "audio/wav".into(),
                    order: 0,
                },
                v1::InputFile {
                    field: "prompt.references.1.file".into(),
                    digest: vid_digest.clone(),
                    length: 2048,
                    media_type: "video/mp4".into(),
                    order: 1,
                },
                v1::InputFile {
                    field: "prompt.references.2.file".into(),
                    digest: img_digest.clone(),
                    length: 1024,
                    media_type: "image/png".into(),
                    order: 2,
                },
            ],
            ..Default::default()
        };

        let made = crate::enhance::EnhancedResult {
            prompt: "subject_definitions:\n<Subject 1> is the speaker in <ref_3>.\n<Voice> is the voice-timbre reference for <Subject 1>.\n<Clip> is the motion clip.\n\ndetailed_description:\n[Shot 1] <Subject 1> speaks <d>[English] Hello.</d>".into(),
            rewriter: "qwen4".into(),
            rewriter_label: "Qwen-4".into(),
            checkpoint: String::new(),
            reused: false,
            timing_ms: 50,
            params: BTreeMap::new(),
            selected_references: vec!["Voice".into(), "Clip".into(), "ref_3".into()],
            omitted_references: vec![],
            pinned_references: vec![],
        };
        let applied = unwritten
            .apply_plan_spec(&spec, &made)
            .expect("apply_plan_spec succeeds for H3");
        let sent: Value = serde_json::from_str(applied.payload.get()).unwrap();
        let refs = sent["prompt"]["references"].as_array().unwrap();
        assert_eq!(refs.len(), 3);
        assert_eq!(refs[0], voice_ref, "voice_owner and began_s must survive intact");
        assert_eq!(refs[1], video_ref, "use_audio, box, and absent type must survive intact");
        assert!(refs[1].get("type").is_none(), "typeless video must not be coerced to image");
        assert_eq!(refs[2], unnamed_pic_ref, "unnamed picture must survive intact without fabricated key");
        assert!(refs[2].get("key").is_none());

        // Also test unnamed picture reference on Klein (positional label `image 1`) with rewrite.
        let klein = ::api::builtins::find("flux.3-klein").expect("flux.3-klein");
        let klein_iface = klein.interface();
        let klein_call = klein_iface.callables.iter().find(|c| c.name == "image").unwrap();
        let klein_payload: Map<String, Value> = serde_json::from_value(json!({
            "prompt": {
                "text": "Portrait of image 1",
                "references": [unnamed_pic_ref]
            }
        }))
        .unwrap();
        let (klein_bundle, _) = crate::enhance::compile_bound_bundle(
            klein.package,
            klein_call,
            &klein_payload,
            Some("Portrait of image 1"),
            &BTreeSet::new(),
            &media_kinds,
        )
        .unwrap();
        assert_eq!(klein_bundle.available_assets.len(), 1);
        assert_eq!(klein_bundle.available_assets[0].id, "ref_1");
        let klein_plan = ::api::invocation_plan::InvocationPlan {
            workflow: None,
            references: Some(vec![::api::invocation_plan::SelectedRef::new("ref_1")]),
            params: BTreeMap::new(),
            prompt: ::api::invocation_plan::PromptBody::Text("Warm 35mm portrait of <ref_1>.".into()),
        };
        let klein_spec = klein_call
            .request
            .fields
            .iter()
            .find_map(|f| match f.ty.plain() {
                ::api::interface::Type::Prompt(s) => Some(s),
                _ => None,
            });
        let bound_klein = ::needs::bind_invocation_plan(
            &klein_bundle,
            klein_plan,
            klein_call,
            klein_spec,
            &klein_payload,
            true,
        );
        assert_eq!(bound_klein.prompt_text, "Warm 35mm portrait of image 1.");
        assert_eq!(bound_klein.references, vec![unnamed_pic_ref]);
    }


    #[test]
    fn direct_run_retry_preserves_asked_rewriter_instead_of_clobbering_with_off() {
        use super::{On, RunKind, SubmitRun, merge_asked_prompt, v1};

        let make_submit = |rewriter: Option<&str>, typed: BTreeMap<String, String>| SubmitRun {
            project: None,
            agreed: None,
            stays: vec![],
            placed: false,
            prompt: ::api::calcifer::AskedPrompt {
                typed,
                rewriter: rewriter.map(str::to_owned),
                inferred_params: BTreeMap::new(),
                ..Default::default()
            },
            goes: None,
            on: On::Machine("gpu-1".into()),
            hub: String::new(),
            kind: RunKind::Call,
            target: "_/minimax-h3/generate".into(),
            spec: v1::RunSpec::default(),
            inputs: vec![],
            held: vec![],
            out: None,
            warnings: vec![],
        };

        // 1. Retrying an already-rewritten direct run (`plain: true, rewriter: None, no_enhance: false`):
        //    `prepare_scoped` sets `submit.prompt.rewriter = Some("off")`, so `merge_asked_prompt`
        //    must restore `asked.rewriter` (whether `Some("qwen4")`, `Some("official")`, or `None`).
        for prior_rewriter in [Some("qwen4"), Some("official"), None] {
            let mut submit = make_submit(Some("off"), BTreeMap::new());
            let asked = ::api::calcifer::AskedPrompt {
                typed: BTreeMap::from([("prompt".into(), "original words".into())]),
                rewriter: prior_rewriter.map(str::to_owned),
                inferred_params: BTreeMap::from([("duration_s".into(), serde_json::json!(10.0))]),
                ..Default::default()
            };
            let ask = RunRequest {
                target: "_/minimax-h3/generate".into(),
                plain: true,
                rewriter: None,
                no_enhance: false,
                ..Default::default()
            };
            merge_asked_prompt(&mut submit, asked, &ask);
            assert_eq!(submit.prompt.rewriter.as_deref(), prior_rewriter);
            assert_eq!(
                submit.prompt.typed.get("prompt").map(String::as_str),
                Some("original words")
            );
            assert_eq!(
                submit.prompt.inferred_params.get("duration_s"),
                Some(&serde_json::json!(10.0))
            );
        }

        // 3. Explicit `--no-enhance` keeps `submit.prompt.rewriter = Some("off")`.
        let mut no_enh_submit = make_submit(Some("off"), BTreeMap::new());
        let prior_asked = ::api::calcifer::AskedPrompt {
            typed: BTreeMap::new(),
            rewriter: Some("qwen4".into()),
            inferred_params: BTreeMap::new(),
            ..Default::default()
        };
        let no_enh_ask = RunRequest {
            target: "_/minimax-h3/generate".into(),
            plain: true,
            rewriter: None,
            no_enhance: true,
            ..Default::default()
        };
        merge_asked_prompt(&mut no_enh_submit, prior_asked, &no_enh_ask);
        assert_eq!(no_enh_submit.prompt.rewriter.as_deref(), Some("off"));
    }

    #[test]
    fn unwritten_payload_selects_inferred_edit_lora_and_respects_alias_locks() {
        use std::path::PathBuf;
        use ::api::canonical_prompt::EnhancerMode;
        use ::api::param_inference::collect_explicit_fields;
        use super::{On, RunKind, Unwritten, canonicalize_explicit_fields, v1};

        // `Calcifer::write_prompt` applies `Unwritten::apply_plan` -> `store.prepared()` before `deliver()`, so Engine's
        // `needs::answers` / `needs::wants` evaluate the inferred `edit` LoRA slot cleanly.
        let h3 = ::api::builtins::find("minimax-h3").expect("minimax-h3 builtin");
        let h3_doc = h3.interface_value();
        let h3_iface = h3.interface();
        let edit_call = h3_iface
            .callables
            .iter()
            .find(|c| c.name == "edit")
            .expect("edit callable");
        let edit_entry = ::api::interface::entrypoint(&h3_doc, "edit").expect("edit entrypoint");

        // User supplies `duration=8` (alias of `duration_s`) and leaves `edit` unset.
        let bound_payload: serde_json::Map<String, serde_json::Value> = serde_json::from_value(
            serde_json::json!({
                "plate": "sha256:1111111111111111111111111111111111111111111111111111111111111111",
                "duration_s": 8.0,
                "prompt": {
                    "text": "Swap the person's head with <hero>",
                    "references": [{ "key": "hero", "type": "image", "role": "reference", "file": "sha256:2222222222222222222222222222222222222222222222222222222222222222" }]
                }
            }),
        )
        .unwrap();
        let mut raw_explicit = collect_explicit_fields(&bound_payload);
        raw_explicit.remove("duration_s");
        raw_explicit.insert("duration".to_owned());

        let (bundle, canonical) = crate::enhance::compile_bound_bundle(h3.package, edit_call, &bound_payload, None, &raw_explicit, &std::collections::HashMap::new())
            .expect("canonical prompt");
        let rewriting = crate::enhance::PromptFor {
            package: h3.package,
            entrypoint: "edit",
            model_target: "_/minimax-h3/edit",
            callable: edit_call,
            interface: Some(&h3_iface),
            made: &serde_json::Map::new(),
            canonical: &canonical,
            bundle: Some(&bundle),
            pinned_references: &[],
            explicit_inputs: &bound_payload,
            explicit_fields: Some(&raw_explicit),
            mode: EnhancerMode::Qwen4,
        }
        .rewriting()
        .expect("rewriting built");

        let unwritten = Unwritten {
            rewriting,
            field: "prompt".to_owned(),
            package: h3.package.to_owned(),
            entrypoint: "edit".to_owned(),
            explicit_fields: canonicalize_explicit_fields(edit_call, &raw_explicit),
            callable_doc: None,
            chosen: vec![],
        };
        assert!(
            unwritten.explicit_fields.contains("duration_s"),
            "alias `duration` must canonicalize to `duration_s` inside Unwritten"
        );

        let initial_json = super::bind::json_object(&bound_payload);
        let run = crate::store::RunRow {
            project_root: None,
            owner: String::new(),
            id: ::api::ids::RunId::mint([0xab; 12]),
            number: 1,
            kind: RunKind::Call,
            target: "_/minimax-h3/edit".into(),
            hub: None,
            machine: None,
            pinned: false,
            spec: v1::RunSpec {
                entrypoint: "edit".into(),
                payload: Some(initial_json),
                ..Default::default()
            },
            out_dir: PathBuf::new(),
            state: crate::store::State::Queued,
            cancel_requested: false,
            cursor: 0,
            machine_number: None,
            machine_state: None,
            status: None,
            reason: None,
            state_seq: 0,
            created_at_ms: 0,
            accepted_at_ms: None,
            started_at_ms: None,
            settled_at_ms: None,
            warnings: vec![],
            inputs: vec![],
            outcome: None,
            wants: On::New("rtx-4090".into()).to_string(),
            agreed: None,
            attempt: 0,
        };

        let inferred = BTreeMap::from([
            ("edit".to_owned(), serde_json::json!("head_swap")),
            ("duration_s".to_owned(), serde_json::json!(12.0)),
            ("generate_audio".to_owned(), serde_json::json!(true)),
        ]);
        let mut made = crate::enhance::EnhancedResult {
            prompt: "integrated_multimodal_description: [Shot 1] The head is that of <hero>.".into(),
            rewriter: "qwen4".into(),
            rewriter_label: "Qwen-4".into(),
            checkpoint: String::new(),
            reused: false,
            timing_ms: 1,
            params: inferred,
            selected_references: vec!["hero".into()],
            omitted_references: vec![],
            pinned_references: vec![],
        };
        let plan = unwritten.apply_plan(&run, &made).expect("Unwritten::apply_plan applies rewrite");
        assert_eq!(plan.said(&made), "Prompt enhanced by Qwen-4 (qwen4). Inferred params: edit=\"head_swap\", generate_audio=true. Refs: hero.");
        let (updated_json, typed, applied) = (plan.payload, plan.typed, plan.applied_params);

        assert_eq!(
            typed.get("prompt").map(String::as_str),
            Some("Swap the person's head with <hero>")
        );
        assert_eq!(applied.get("edit"), Some(&serde_json::json!("head_swap")));
        assert_eq!(applied.get("generate_audio"), Some(&serde_json::json!(true)));
        assert!(
            !applied.contains_key("duration_s"),
            "explicit `duration` alias must stay locked inside Unwritten::apply_plan"
        );

        let updated_val: serde_json::Value = serde_json::from_str(updated_json.get()).unwrap();
        assert_eq!(updated_val["duration_s"], serde_json::json!(8.0));
        assert_eq!(updated_val["edit"], serde_json::json!("head_swap"));

        let after = ::needs::answers(edit_entry, &updated_val);
        assert!(after.needed.contains("head_swap"), "expected head_swap needed: {after:?}");
        assert!(after.unneeded.contains("vfx_edit"), "expected vfx_edit unneeded: {after:?}");
        let wants = ::needs::wants(&h3_doc, &[], "edit", &after);
        assert!(
            wants.needed.iter().any(|p| p == "edit.models.head_swap"),
            "Engine `needs::wants` must select edit.models.head_swap on updated payload: {wants:?}"
        );
        assert!(
            !wants.needed.iter().any(|p| p == "edit.models.vfx_edit"),
            "Engine `needs::wants` must not select default edit.models.vfx_edit after head_swap inference: {wants:?}"
        );

        // A swap with nobody to swap in, though the run names somebody, isn't taken: the run goes as it was written, and says so.
        (made.selected_references, made.omitted_references) = (vec![], vec!["hero".into()]);
        made.prompt = "integrated_multimodal_description: [Shot 1] Another head.".into();
        assert!(unwritten.apply_plan(&run, &made).is_none());
    }

    #[tokio::test]
    async fn a_rewriter_reads_a_picture_that_lies_on_a_machine() {

        let dir = tempfile::tempdir().unwrap();
        let home = platform::paths::Home::under(dir.path());
        home.open().unwrap();
        let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
        let cfg = api::config::Config::default();
        let machines = crate::machines::Machines::start_with_resume(
            calcifer.clone(),
            home,
            dir.path(),
            &cfg,
            false,
        );
        let api = crate::api::Api::new(calcifer.clone(), machines.clone(), "remote-pic-test");

        let img_bytes = b"fake-png-bytes-for-remote-image-ref";
        let img_path = dir.path().join("remote-hero.png");
        std::fs::write(&img_path, img_bytes).unwrap();
        let digest = ::api::ids::Digest::of(img_bytes);

        let remote_inputs = vec![(
            "prompt".to_owned(),
            crate::artifacts::ResolvedArtifact {
                digest,
                length: img_bytes.len() as u64,
                media_type: "image/png".to_owned(),
                project_id: None,
                machine: Some("gpu-remote".to_owned()),
                run_id: None,
                sent_id: None,
                output: None,
                lease_id: None,
                local_path: Some(img_path.clone()),
            },
        )];
        let rewriting = serde_json::json!({"target": "_/prompt-enhancer/enhance", "input": {"images": [digest.to_string()]}, "cache_key": "key", "mode": "qwen4", "label": "Qwen-4"});
        super::hold_remote_pictures(&api, None, &serde_json::from_value(rewriting).unwrap(), &remote_inputs).await.unwrap();
        assert_eq!(std::fs::read(super::files::held(&digest).unwrap()).unwrap(), img_bytes);

        machines.close();
        calcifer.close();
    }
}


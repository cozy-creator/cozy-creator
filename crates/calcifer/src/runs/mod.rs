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
    interface::{Callable, Interface, Slot},
    machine::{self as v1, WarmLevel},
};
use serde::Deserialize;
use sha2::{Digest as _, Sha256};

use crate::{api::{Api, IdempotencyKey, Refusal, parse}, hub::{jobs::Job, sizes}, project::vault, store::RunJournal};

pub(crate) mod bind;
pub(crate) mod clip;
pub(crate) mod files;
pub(crate) mod report;
pub(crate) mod spec;
pub(crate) mod target;

use bind::Terms;
use target::Resolved;
use crate::rentals::Placing;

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
/// for the `qwen4/ask` routing run plus a scoped ceiling across eligible candidate tools for the
/// request's modality, inputs, and constraints.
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
            // Quote `qwen4/ask` + scoped ceiling across eligible candidate tools for this request.
            return Box::pin(quote_auto_ceiling(api, &ask)).await;
        }
    }
    let (bound, jobs) = match prepare(api, "quote", &ask, For::Quote).await? {
        Prepared::Run { submit, jobs, .. } => (submit, jobs),
        Prepared::Install(_) | Prepared::Cozy(..) => unreachable!("a published target installs nothing first"),
    };
    // A `new` run that a machine up or on its way finishes sooner goes there, and rents nothing (cl-915).
    if !matches!(bound.on, On::New(_)) {
        return Ok(None);
    }
    api.machines.hubs.client(&bound.hub)?;
    Ok(Some(api.machines.run_quote(&bound, &jobs).await?))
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

async fn estimate_asked(api: &Arc<Api>, key: &str, ask: &RunRequest, copies: Copies) -> Result<Json<RunEstimate>, Refusal> {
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
                message: format!(
                    "Tool will be chosen when routing runs (qwen4/ask + scoped {} ceiling).",
                    parsed.node_kind
                ),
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

#[derive(Deserialize)]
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
    let pinned = if !named_list.is_empty() || asked.project.is_some() {
        crate::placement::candidates(
            api,
            &crate::placement::Work {
                project: asked.project.as_deref(),
                named: &named_list,
                fallback: false,
                remote_only: false,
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
    request_with_priority(api, key, ask, v1::RequestPriority::Background).await
}

/// Like [`request`], stamping an explicit scheduling `priority` onto the submitted `RunSpec`
/// (`xs-262`, Owner decision 2026-12-17: live user-blocked VLM requests use
/// [`v1::RequestPriority::Interactive`]; standard generation renders use
/// [`v1::RequestPriority::Background`]).
pub(crate) async fn request_with_priority(
    api: &Arc<Api>,
    key: &str,
    ask: RunRequest,
    priority: v1::RequestPriority,
) -> Result<Submitted, Error> {
    request_with_priority_inner(api, key, ask, priority).await
}

/// Internal submission entry for Calcifer's own VLM calls (`vlm.rs`).
pub(crate) async fn request_vlm(
    api: &Arc<Api>,
    key: &str,
    ask: RunRequest,
    priority: v1::RequestPriority,
) -> Result<Submitted, Error> {
    request_with_priority_inner(api, key, ask, priority).await
}

async fn request_with_priority_inner(
    api: &Arc<Api>,
    key: &str,
    ask: RunRequest,
    priority: v1::RequestPriority,
) -> Result<Submitted, Error> {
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
        // The run waits behind cozy's own update: its client follows it, then asks again (cl-978).
        Prepared::Cozy(run, note) => {
            let mut notes = vec![note];
            if let Some(auto) = auto_note {
                notes.insert(0, auto);
            }
            Ok(Submitted { run, replay: false, notes, preparing: true })
        }
        Prepared::Run { mut submit, jobs, mut notes, offers } => {
            submit.spec.priority = priority;
            // Its caller asked for a new machine, not this one: were it lost, the run is placed again.
            submit.placed |= as_new.is_some();
            if let Some(auto) = auto_note {
                notes.insert(0, auto);
            }
            keep_jobs(api, submit.project.as_deref(), key, &jobs).await?;
            let given = given(&submit);
            let project = submit.out.as_deref().and_then(crate::project::of_landing).map(Path::to_owned);
            let mut offer = offers.into_iter().next().unwrap_or_default().into_iter().find(|offer| offer.machine == submit.on);
            // A quantization's call, or a warm set asked of a machine, is one of Calcifer's jobs (cl-1028); anything else here is a
            // project's run, whose row keeps none.
            let task = match job {
                crate::store::Task::None if submit.kind == ::api::calcifer::Kind::Warm => crate::store::Task::Warm,
                job => job,
            };
            let mut submitted = match calcifer.submit_under(key, &digest, submit, task).await.map_err(refused) {
                // The machine placement chose went as it was sent (a pod releasing itself that second, cl-920): placed again, once.
                Err(e) if (ask.on.len() != 1 || as_new.is_some()) && crate::project::GONE.contains(&e.code.as_str()) => {
                    if let Some(AsNew { on, gpus }) = as_new.take() {
                        (ask.on, ask.gpus) = (on, gpus);
                    }
                    let Prepared::Run { mut submit, jobs, .. } = prepare(api, key, &ask, For::Run).await? else { return Err(e) };
                    keep_jobs(api, submit.project.as_deref(), key, &jobs).await?;
                    submit.spec.priority = priority;
                    offer = None;
                    calcifer.submit_under(key, &digest, submit, task).await.map_err(refused)?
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
                let uploads = crate::project::private_upload_root(api,&project.to_string_lossy()).ok().flatten().map(|root|root.join(".vault-uploads"));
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
        .map_err(|e| Error::internal("auto_plan_decode", e.to_string()))?;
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
        ..Default::default()
    }
}

/// Quotes a `model=auto` run without running any paid VLM inference (Owner decision 2026-12-16,
/// cl-1368): computes a single scoped ceiling covering the `qwen4/ask` routing run plus all
/// eligible candidate tools for the request's modality, inputs, and constraints.
async fn quote_auto_ceiling(api: &Arc<Api>, ask: &RunRequest) -> Result<Option<RunQuote>, Error> {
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
    let node_kind = parse_auto_request(ask)?.node_kind;
    let resolved_hub = hub(api, &ask.hub);
    let (jobs, tools) = auto_jobs(api, ask, &on).await?;
    let mut quoted = api.machines.rental_quote(&resolved_hub, sku.as_deref(), &jobs).await?;
    let scope_note = format!(
        "Tool will be chosen when routing runs (qwen4/ask + scoped {node_kind} ceiling across {tools} eligible tools)."
    );
    quoted.why = Some(match quoted.why.take() {
        Some(existing) if !existing.trim().is_empty() => format!("{scope_note} {existing}"),
        _ => scope_note,
    });
    Ok(Some(quoted))
}

/// What the one rental of a `model=auto` request serves: its routing run and every tool the routing may choose, and how many
/// tools those are. Its quote prices them, and its routing run rents for them (`Machines::rent_for`).
async fn auto_jobs(api: &Arc<Api>, ask: &RunRequest, on: &On) -> Result<(Vec<Placing>, usize), Error> {
    let parsed = parse_auto_request(ask)?;
    let project_id = match ask.project.as_deref() {
        Some(project) => Some(api.projects.store(api, project).await?.project_id().to_owned()),
        None => None,
    };
    let resolved_hub = hub(api, &ask.hub);
    api.machines.hubs.client(&resolved_hub)?;

    let scoped = crate::router::scoped_candidates_with_api(
        api,
        project_id.as_deref(),
        &resolved_hub,
        &parsed.node_kind,
        &parsed.original_prompt,
        &[],
    )
    .await?;

    let mut targets: Vec<String> = vec!["qwen4/ask".to_owned()];
    for tool in &scoped {
        if !targets.iter().any(|t| t.eq_ignore_ascii_case(&tool.id)) {
            targets.push(tool.id.clone());
        }
    }

    let each = futures_util::future::try_join_all(targets.iter().map(|target_id| {
        let resolved_hub = &resolved_hub;
        Box::pin(async move {
            let Ok(resolved) = target::foreseen(api, resolved_hub, target_id, None, on).await else { return Ok(None) };
            let package = resolved.package();
            let interface = package.interface();
            let Some(function) = package.named.as_deref().or_else(|| target::only_function(&interface)) else { return Ok(None) };
            let lane = ask.lane.as_deref().unwrap_or_default();
            let call = sizes::Call { package: &package, function, request: None, models: sizes::Models::new(), lane, gpus: ask.gpus.unwrap_or(0) };
            sizes::sized(api, resolved_hub, &call).await.map(|sized| Some(sized.needs))
        })
    }));
    let mut jobs: Vec<Placing> = vec![];
    for placing in each.await?.into_iter().flatten() {
        if !jobs.contains(&placing) {
            jobs.push(placing);
        }
    }
    Ok((jobs, scoped.len()))
}

/// Keeps what the run asked under `key` rents for, before it is asked (none: it rents nothing): its own call, for a routing run each
/// tool it may choose too, and for an enhancer's the call it enhances. `rent_for` reads it, also after a restart.
pub(crate) async fn keep_jobs(
    api: &Arc<Api>,
    project: Option<&str>,
    key: &str,
    jobs: &[Placing],
) -> Result<(), Error> {
    if jobs.is_empty() {
        return Ok(());
    }
    let body = serde_json::to_vec(jobs).map_err(|e| Error::internal("jobs_encode", e.to_string()))?;
    let answer = crate::store::Answer { digest: String::new(), status: 200, content_type: "application/json".into(), body };
    let key = jobs_key(key);
    match project {
        Some(project) => api.projects.store(api, project).await?.keep_answer(&key, &answer).map_err(store),
        None => api.calcifer.maintenance_store().keep_answer(&key, &answer).map_err(store),
    }
}

/// What `run` rents for (`keep_jobs`), read from `runs`, where that run is; empty for a job that calls no function.
pub(crate) fn kept_jobs(runs: &crate::store::RunStore<'_>, run: &str) -> crate::store::Result<Vec<Placing>> {
    let Some(key) = runs.key(run)?.map(|key| jobs_key(&key)) else { return Ok(vec![]) };
    let kept = match runs {
        crate::store::RunStore::Maintenance(store) => store.answer(&key)?,
        crate::store::RunStore::Project(store) => store.answer(&key)?,
    };
    Ok(kept.and_then(|answer| serde_json::from_slice(&answer.body).ok()).unwrap_or_default())
}

fn jobs_key(key: &str) -> String {
    format!("{key}:jobs")
}

/// What the run to ask under `key` was already said to rent for.
async fn jobs_said(api: &Arc<Api>, project: Option<&str>, key: &str) -> Vec<Placing> {
    let kept = match project {
        Some(project) => (api.projects.store(api, project).await.ok()).and_then(|store| store.answer(&jobs_key(key)).ok().flatten()),
        None => api.calcifer.maintenance_store().answer(&jobs_key(key)).ok().flatten(),
    };
    kept.and_then(|answer| serde_json::from_slice(&answer.body).ok()).unwrap_or_default()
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
///   `--on new` is requested), then validates and binds its plan on completion.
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
            if let [on @ On::New(_)] = ask.on.as_slice() {
                let (jobs, _) = auto_jobs(api, ask, on).await?;
                keep_jobs(api, ask.project.as_deref(), &route_key, &jobs).await?;
            }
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
    let rented = run.wants == "new" || run.wants.starts_with("new:");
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
pub(crate) fn asked(row: &crate::store::RunRow) -> Option<api::calcifer::RunAsked> {
    let mut input: serde_json::Map<String, serde_json::Value> = serde_json::from_str(row.spec.payload.as_ref()?.get()).ok()?;
    let seed = input.get("seed").and_then(serde_json::Value::as_i64);
    let reference = |source: &str, model: &str, manifest: &str, release: &str| match (source, manifest, release) {
        (source, ..) if !source.is_empty() => source.to_owned(),
        (_, manifest, _) if !manifest.is_empty() => format!("{model}@{manifest}"),
        (_, _, release) if !release.is_empty() => format!("{model}@{release}"),
        _ => model.to_owned(),
    };
    // A run sent before the weight was named `strength` (xs-282) kept it as `scale`: what it was asked stays what it says.
    let models = row.spec.models.iter().map(|choice| {
        let lora: Vec<_> = (choice.adapters.iter())
            .map(|a| serde_json::json!({"ref": reference(&a.source, &a.model, &a.manifest, &a.release), "strength": a.retired_scale.as_deref().unwrap_or(&a.strength).parse::<f64>().unwrap_or(1.0)}))
            .collect();
        let mut chosen = serde_json::json!({});
        if !lora.is_empty() {
            chosen["lora"] = lora.into();
        }
        if !choice.model.is_empty() || !choice.source.is_empty() {
            chosen["ref"] = reference(&choice.source, &choice.model, &choice.manifest, &choice.release).into();
        }
        (choice.parameter.clone(), chosen)
    });
    let models: serde_json::Map<_, _> = models.collect();
    if !models.is_empty() {
        input.insert("models".into(), models.into());
    }
    Some(api::calcifer::RunAsked { target: row.target.clone(), input, seed })
}

/// The ask's identity: what it asks, whatever price it was quoted since.
pub(crate) fn digest(ask: &RunRequest) -> String {
    let asked = RunRequest { agreed: None, ..ask.clone() };
    format!("sha256:{}", hex::encode(Sha256::digest(serde_json::to_vec(&asked).expect("serializes"))))
}

enum Prepared {
    /// The submission, what it rents for on a new machine, what binding it said, and its machines' offers where they were asked, for
    /// each copy quoted.
    Run { submit: SubmitRun, jobs: Vec<Placing>, notes: Vec<Note>, offers: Vec<Vec<crate::placement::Offer>> },
    /// Local code's install, still running.
    Install(api::calcifer::Run),
    /// cozy's own update for the release the run takes (cl-978), and the line it says.
    Cozy(api::calcifer::Run, Note),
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
        _ => format!("Updating {machine} to cozy {} first.", crate::update::this_release()),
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
    if let Some(named) = ask.project.as_deref() {
        let store = api.projects.store(api, named).await?;
        store.admit_new_work().map_err(|error| refused(error.into()))?;
    }
    api::calcifer::machine_set(&ask.on)?;
    // Validate `--rewriter` upfront for `For::Quote`, `For::Estimate`, and `For::Run` alike so
    // an invalid rewriter flag refuses before placement, quoting, or rental provisioning (`cl-1496`).
    let direct_enhancer_mode =
        resolve_direct_run_enhancer_mode(ask, api.machines.prompt_enhancer())?;
    let candidates = crate::placement::candidates(
        api,
        &crate::placement::Work::named(ask.project.as_deref(), &ask.on),
    )?;
    let set = candidates.machines;
    let placement_warnings = candidates.warnings;
    let mut on = set.first().cloned().unwrap_or_else(|| default_on(api));
    validate_provisioning_gpus(&on, ask.gpus, ask.warm.is_some())?;
    // A machine on an older minor this computer may move is updated first, which the client follows, then asks again (cl-1069). Before
    // anything is resolved there, local code's install too. Of several, placement does this for each.
    if let (On::Machine(machine), For::Run, 1) = (&on, purpose, set.len()) {
        // Not known yet: its driver asks again before it sends.
        match api.machines.current(&machine).await {
            Ok(Some(update)) => return Ok(Prepared::Install(update)),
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
    let mut resolved = match purpose {
        For::Run => Box::pin(target::resolve(api, &hub, &ask.target, ask.code.as_ref(), &on, given)).await?,
        For::Quote | For::Estimate(_) => Box::pin(target::foreseen(api, &hub, &ask.target, ask.code.as_ref(), &on)).await?,
    };
    {
        let Resolved::Release { package, card, release, wasm, .. } = &mut resolved;
        if let Some(builtin) = builtin_override_for_card(package, card, release.as_deref(), wasm.is_some()) {
            merge_builtin_interface_fields(builtin, &mut card.interface);
        }
    }
    // cozy updates itself first for a release only a newer cozy's line runs (cl-978); a quote or an estimate says so.
    let cozy = match &resolved {
        Resolved::Release { cozy: Some(wanted), .. } if purpose == For::Run => {
            let (run, note) = crate::cozy::update(api, wanted).await?;
            return Ok(Prepared::Cozy(run, note));
        }
        Resolved::Release { cozy: Some(wanted), .. } => Some(Note { level: NoteLevel::Info, message: wanted.said() }),
        _ => None,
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
    // Refused or listed before anything starts or installs.
    let Some(function) = function.or(target::only_function(interface).filter(|_| given)) else {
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
    // placement, or provisioning a `--on new` rental! Host-owned `quantize` recipes and valid
    // renamed native Strassen packages remain allowed.
    if ask.code.is_none() {
        check_native_servable(package, &named, card_doc, has_wasm, interface.runs_recipes(callable))?;
    }
    let staged_card: Option<(String, Vec<StagedInput>)> = match &resolved {
        Resolved::Release { wasm: Some(installed), .. } if purpose == For::Run => {
            Some(installed.stage_card()?)
        }
        Resolved::Release { builtin_card: Some(builtin), .. } if purpose == For::Run => {
            let (digest, input) = target::stage_builtin_card(builtin)?;
            Some((digest, vec![input]))
        }
        Resolved::Release { package, card, .. }
            if purpose == For::Run
                && api::builtins::is_builtin(package)
                && !card.has_wasm_artifact() =>
        {
            let (digest, input) = target::stage_release_card(card)?;
            Some((digest, vec![input]))
        }
        _ => None,
    };
    let code = {
        let Resolved::Release { package, card, release: explicit_release, wasm, .. } = &resolved;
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
            builtin_override: builtin_override_for_card(package, card, explicit_release.as_deref(), wasm.is_some()),
            files: extra_files,
            on: on.clone(),
        }
    };
    let (mut submit, mut notes, remote_inputs) = Box::pin(call(api, code, callable, ask, key, &hub)).await?;
    for warning in placement_warnings {
        notes.push(Note { level: NoteLevel::Warning, message: warning });
    }
    let preferred_machines: Vec<String> = remote_inputs
        .iter()
        .filter_map(|(_, resolved)| resolved.machine.clone())
        .collect();
    // The price its renter agreed to (`POST /v1/run-quotes`), which a `new` run is admitted on: dropped here since cl-716 B, so every
    // `--on new` that would rent was refused `quote_unagreed` (cl-1066).
    submit.agreed = ask.agreed.clone();
    // Placed by its machines' quotes, the payload bound: a published release among several, and every machine when asked for them.
    let input: Option<serde_json::Value> = submit.spec.payload.as_ref().and_then(|payload| serde_json::from_str(payload.get()).ok());
    // Its size and cost as its function's estimate reads the payload (cl-1286): its own variables, else the guess.
    let cost = match input.as_ref() {
        Some(inp) => {
            let req_schema = callable.request.clone();
            let estimate = callable.estimate.clone();
            let inp = inp.clone();
            tokio::task::spawn_blocking(move || std::sync::Arc::new(::needs::Cost::declared(&req_schema, &estimate, &inp)))
                .await
                .ok()
        }
        None => None,
    };
    let size = cost.as_ref().map(|cost| cost.size.clone()).unwrap_or_default();
    // Existing machines always schedule multi-GPU width automatically (`0`); `ask.gpus` only
    // selects the rental size when provisioning with `--on new[:sku]`.
    let gpus = 0;
    let (estimates, count) = match purpose {
        For::Estimate(count) => (true, count),
        _ => (false, 1),
    };
    let mut offers = vec![];
    // A machine the run names that has no GPU, where nothing measured says it runs without one: it goes there, warned, as asked (the
    // release session, 11-18: fix, don't refuse); the refusal is placement's, for a run naming none.
    let mut named_gpuless = false;
    // Placed among machines here rather than named: one of several, or a `new` run a machine up or on its way finishes sooner.
    let mut placed = set.len() > 1;
    // One machine is quoted too, for its disk's room (cl-1175): a run whose weights it has no room for never starts to download them.
    let one = purpose == For::Run && matches!(on, On::Machine(_));
    // What a new machine is rented for: what its asker said, else this call.
    let said = match &on {
        On::New(_) => jobs_said(api, ask.project.as_deref(), key).await,
        _ => vec![],
    };
    // An enhancer's run told what to rent for goes on that new machine: one up now may not suit the call it enhances (cl-1496).
    let consider_instead_of_renting = should_consider_instead_of_renting(&on, ask.gpus) && (said.is_empty() || !key.starts_with("vlm-"));
    let jobs = match &on {
        On::New(sku) if said.is_empty() => {
            let spec = &submit.spec;
            let package = resolved.package();
            let call = sizes::Call { package: &package, function: &callable.name, request: input.as_ref(), models: chosen_models(&spec.models), lane: &spec.lane, gpus: spec.gpus };
            match sizes::sized(api, &hub, &call).await {
                Ok(sized) => vec![sized.needs],
                // The GPU it names is rented whatever is known of its models.
                Err(_) if sku.is_some() => vec![Placing { accelerator: needs_gpu, gpus: Some(spec.gpus).filter(|gpus| *gpus > 0), ..Placing::default() }],
                Err(why) => return Err(why),
            }
        }
        _ => said,
    };
    match &resolved {
        Resolved::Release { .. } if set.len() > 1 || estimates || one => {
            let (chosen, offered, said) = crate::project::run_on(api, &set, &hub, &resolved.package(), &callable.name, input.as_ref(), &submit.spec.models, size, gpus, needs_gpu, count, !estimates, &preferred_machines).await;
            named_gpuless = !ask.on.is_empty() && matches!(&chosen, Err(e) if e.code == "machine_no_gpu");
            // Why a machine quoted nothing is an estimate's answer; a run goes to the one that finishes soonest, and says nothing of the others.
            if estimates {
                notes.extend(said.into_iter().map(|message| Note { level: NoteLevel::Info, message }));
            }
            // None of them can run it (no room for its weights; no GPU, and nothing measured says it runs without one;
            // or fewer GPUs in service than explicitly asked): refused before anything downloads, with the rental its asker may choose instead.
            if let Err(e) = &chosen
                && matches!(e.code.as_str(), "machine_disk_full" | "machine_no_gpu" | api::estimate::INSUFFICIENT_GPUS)
                && !estimates
                && !named_gpuless
            {
                return Err(e.clone().next(format!("cozy run {} … --on new", ask.target)));
            }
            if set.len() > 1 {
                on = match chosen {
                    Ok((chosen, fell_back)) => {
                        // None of those named could take it: where a run naming none goes, which isn't what was asked.
                        notes.extend(fell_back.map(|message| Note { level: NoteLevel::Warning, message }));
                        chosen
                    }
                    // An estimate shows each machine's refusal; a run nothing can take is refused, naming them.
                    Err(_) if estimates || named_gpuless => on,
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
        Resolved::Release { .. } if consider_instead_of_renting => {
            let run = Weighed { project: ask.project.as_deref(), hub: &hub, read: resolved.package(), function: &callable.name, spec: &submit.spec, jobs: &jobs, size, gpus, gpu: needs_gpu };
            if let Some((machine, said, offered)) = instead_of_renting(api, run).await {
                // Not what was asked: said as a warning, which every client shows.
                notes.push(Note { level: NoteLevel::Warning, message: format!("{named}: {said}") });
                (on, offers, placed) = (machine, offered, true);
            }
        }
        _ => {}
    }
    submit.on = on.clone();
    api::calcifer::local_usable(&submit.on.to_string())?;
    if purpose == For::Run && !remote_inputs.is_empty() {
        resolve_remote_inputs_for_target(api, &mut submit, &mut notes, remote_inputs).await?;
    }
    // Bug 1 (`cl-1496`): honor `--rewriter` / `--no-enhance` (and Settings `calcifer.prompt_enhancer`)
    // on direct `cozy run` invocations during execution (never during quotes, estimates, warming,
    // quantize, or internal plain calls).
    if purpose == For::Run
        && ask.warm.is_none()
        && !ask.recipes
        && !ask.plain
        && !interface.runs_recipes(callable)
    {
        if direct_enhancer_mode != ::api::canonical_prompt::EnhancerMode::Off
            && !callable.no_enhance
            && !crate::enhance::is_non_enhanced_package(package)
            && crate::project::binder::primary_prompt_field(callable).is_some()
        {
            let eligible = ::api::builtins::find(package).is_some()
                || interface.prompt_guide.is_some()
                || ask.rewriter.is_some();
            if eligible
                && let Some(mut payload_map) = submit
                    .spec
                    .payload
                    .as_ref()
                    .and_then(|p| serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(p.get()).ok())
                && let Some(canonical) = crate::enhance::compile_bound_prompt(callable, &payload_map)
            {
                // Ensure any local-path reference images attached via `cozy run` (`submit.inputs`)
                // are held in Calcifer's staged file store so the enhancer run can resolve their
                // `sha256:...` digests even when they were not uploaded through `ask.paths`.
                hold_staged_prompt_images(api, submit.project.as_deref(), &canonical, &submit.inputs)
                    .await;
                let made = direct_run_made_models(&submit.spec.models);
                // When `--on new` is requested (and no existing machine beat renting above), pass
                // `[submit.on]` + `submit.agreed` + `jobs` so Calcifer rents
                // ONE pod sized for the target model, runs enhancement on it, and reuses that same
                // pod for the target run instead of silently routing to an unintended machine.
                let enhance_on = match &submit.on {
                    On::Machine(_) | On::New(_) => vec![submit.on.clone()],
                    _ => ask.on.clone(),
                };
                let (enhance_agreed, rent_for_jobs) = if matches!(submit.on, On::New(_)) {
                    (
                        submit.agreed.clone(),
                        jobs.clone(),
                    )
                } else {
                    (None, Vec::new())
                };
                let outcome = api
                    .enhancer
                    .enhance_canonical(
                        api,
                        crate::enhance::EnhanceRequest {
                            package,
                            entrypoint: &callable.name,
                            model_target: &named,
                            callable,
                            interface: Some(interface),
                            made: &made,
                            canonical: &canonical,
                            mode: direct_enhancer_mode,
                            project_id: submit.project.as_deref(),
                            on: enhance_on,
                            hub: hub.clone(),
                            agreed: enhance_agreed,
                            rent_for_jobs,
                            speculative: false,
                            force: false,
                            hard_fail: false,
                            cancel: None,
                        },
                    )
                    .await?;
                // Reuse a newly rented `--on new` pod on BOTH `Enhanced` and `Skipped` outcomes so
                // a failed/empty enhancement never causes `submit` to double-rent a second GPU pod,
                // while `rented_new` guarantees we never divert onto an unrelated existing machine.
                let (rented_machine, rented_new) = match &outcome {
                    crate::enhance::EnhanceOutcome::Enhanced(res) if !res.reused => {
                        (res.executed_machine.as_deref(), res.rented_new)
                    }
                    crate::enhance::EnhanceOutcome::Skipped {
                        executed_machine,
                        rented_new,
                        ..
                    } => (executed_machine.as_deref(), *rented_new),
                    _ => (None, false),
                };
                if matches!(submit.on, On::New(_))
                    && rented_new
                    && let Some(machine) = rented_machine
                    && api.machines.gone(machine).is_none()
                {
                    submit.on = On::Machine(machine.to_owned());
                    submit.spec.gpus = 0;
                }
                match outcome {
                    crate::enhance::EnhanceOutcome::Enhanced(res) => {
                        if crate::enhance::apply_enhanced_prompt_to_payload(
                            callable,
                            &mut payload_map,
                            &res.prompt,
                        ) {
                            let canonical_json =
                                bind::json_object(&payload_map);
                            submit.spec.payload = Some(canonical_json);
                            notes.push(Note {
                                level: NoteLevel::Info,
                                message: format!(
                                    "Prompt enhanced by {} ({}).",
                                    res.rewriter_label, res.rewriter
                                ),
                            });
                        }
                    }
                    crate::enhance::EnhanceOutcome::Skipped { note, .. } => {
                        notes.push(Note {
                            level: NoteLevel::Warning,
                            message: note,
                        });
                    }
                    crate::enhance::EnhanceOutcome::Off => {}
                }
            }
        }
    }
    // What its machines quoted placed it by what says it runs there (cl-1279); local code, which none quotes, and a machine named
    // for it, go where named, warned.
    if (offers.is_empty() || named_gpuless)
        && let Some(warning) = gpuless(api, &submit.on, gpu, &named).await.filter(|_| ask.warm.is_none())
    {
        notes.push(Note { level: NoteLevel::Warning, message: warning });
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
        && let Ok(Some(update)) = api.machines.current(machine).await
    {
        return Ok(Prepared::Install(update));
    }
    if let Resolved::Release { moved: Some(moved), .. } = &resolved {
        notes.push(moved.clone());
    }
    notes.extend(cozy);
    Ok(Prepared::Run { submit, jobs, notes, offers })
}

/// A published function's run asked `--on new`, as placement weighs it.
struct Weighed<'a> {
    project: Option<&'a str>,
    hub: &'a str,
    read: crate::project::Package,
    function: &'a str,
    spec: &'a v1::RunSpec,
    /// What it rents for.
    jobs: &'a [Placing],
    size: v1::JobSize,
    gpus: u32,
    gpu: bool,
}

/// Where a `new` run goes instead of a rental (cl-915, Paul 11-12): the soonest finish of the
/// eligible non-local machines from `placement::candidates` (which keeps peers out for encrypted
/// projects, cl-1363), when it is sooner than a new rental's boot, preparation and run on the card
/// its Hub would place it on; what it says of that, and the offers. None: it rents.
async fn instead_of_renting(api: &Arc<Api>, run: Weighed<'_>) -> Option<(On, String, Vec<Vec<crate::placement::Offer>>)> {
    let candidates = crate::placement::candidates(
        api,
        &crate::placement::Work::instead_of_renting(run.project),
    )
    .ok()?;
    let set = candidates.machines;
    if set.is_empty() {
        return None;
    }
    let input: Option<serde_json::Value> = run.spec.payload.as_ref().and_then(|payload| serde_json::from_str(payload.get()).ok());
    let (chosen, offers, _) = crate::project::run_on(api, &set, run.hub, &run.read, run.function, input.as_ref(), &run.spec.models, run.size.clone(), run.gpus, run.gpu, 1, false, &[]).await;
    let (chosen, _) = chosen.ok()?;
    let offer = offers.first()?.iter().find(|offer| offer.machine == chosen && offer.fits)?.clone();
    let rental = api.machines.new_rental(run.hub, run.jobs.first()?).await.ok()?;
    let way = crate::rentals::OnItsWay { ready_at_ms: 0, card: rental.card.clone(), gpus: rental.gpus };
    // Its time on that card: this computer's runs there, else its release's benchmarks (cl-1024). A machine whose finish is known wins
    // over a rental whose time is unknown, and one whose finish is unknown never over a rental's known one (Paul, 11-19); with both
    // unknown, what is up now goes before a new rental.
    let target = run.read.estimated(run.function);
    let one_ms = api.calcifer.typical_ms(&target, &way.card, &run.size).map(|(ms, _)| ms);
    let prepare_ms = api::estimate::prepare_ms(false, rental.fetch_bytes, api::estimate::LINK, 0.0);
    let now = crate::store::now_ms();
    let new_finish = one_ms.map(|one_ms| now + rental.boot_ms + (prepare_ms + one_ms) as i64);
    let card = rental.card.to_uppercase();
    let (finish, new_finish) = match (offer.finish_at_ms, new_finish) {
        (Some(finish), Some(new_finish)) if finish >= new_finish => return None,
        (None, Some(_)) => return None,
        (Some(finish), new_finish) => (finish, new_finish),
        (None, None) => {
            let said = format!("{chosen} can run it, and neither its time there nor a new {card}'s is known, so the run goes there and nothing new is rented.");
            return Some((chosen, said, offers));
        }
    };
    let here = crate::placement::within(finish - now);
    let than = match new_finish {
        Some(at) => format!("sooner than a new {card} ({})", crate::placement::within(at - now)),
        None => format!("and a new {card}'s time is unknown"),
    };
    let said = match offer.waits_for(now) {
        Some(waits) => format!("{chosen} is on its way and would finish it {here}, {than}. The run {waits}, and nothing new is rented."),
        None => format!("{chosen} would finish it {here}, {than}, so the run goes there and nothing new is rented."),
    };
    Some((chosen, said, offers))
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

/// Ensures any local-path image inputs bound into `submit.inputs` are held in Calcifer's staged
/// file store before dispatching the enhancer run, so `_/prompt-enhancer/enhance` can resolve
/// their `sha256:...` digests even when `cozy run` read local paths directly (`cl-1496`).
async fn hold_staged_prompt_images(
    api: &Arc<Api>,
    project_id: Option<&str>,
    canonical: &::api::canonical_prompt::CanonicalPrompt,
    inputs: &[StagedInput],
) {
    let paths: Vec<(::api::ids::Digest, std::path::PathBuf)> = canonical
        .media
        .iter()
        .filter(|m| m.kind.eq_ignore_ascii_case("image") && m.asset.starts_with("sha256:"))
        .filter_map(|m| {
            let digest: ::api::ids::Digest = m.asset.parse().ok()?;
            let staged = inputs.iter().find(|s| s.digest == digest)?;
            Some((digest, staged.path.clone()))
        })
        .collect();
    if paths.is_empty() {
        return;
    }
    let api_hold = api.clone();
    let project = project_id.map(str::to_owned);
    let scope_root = crate::private_io::current().map(|scope| scope.storage.view_root);
    let _ = tokio::task::spawn_blocking(move || {
        for (digest, path) in paths {
            let already_held = match scope_root.as_deref() {
                Some(root) => files::held_for(root, &digest).is_some(),
                None => files::held(&digest).is_some(),
            };
            if already_held {
                continue;
            }
            if let Ok(bytes) = std::fs::read(&path) {
                let _ = match project.as_deref() {
                    Some(proj) => files::hold_in(&api_hold, proj, &bytes),
                    None => files::hold(&bytes),
                };
            }
        }
    })
    .await;
}

/// The models a run names, by parameter, as its sizes are read.
fn chosen_models(models: &[v1::ModelChoice]) -> sizes::Models {
    let written = |choice: &v1::ModelChoice| match choice {
        choice if choice.model.is_empty() => choice.source.clone(),
        choice if !choice.manifest.is_empty() => format!("{}@{}", choice.model, choice.manifest),
        choice if choice.release.is_empty() => choice.model.clone(),
        choice => format!("{}@{}", choice.model, choice.release),
    };
    (models.iter().map(|choice| (::api::model_ref::slot_leaf(&choice.parameter).to_owned(), (written(choice), choice.lane.clone()))))
        .filter(|(param, (written, _))| !param.is_empty() && !written.is_empty())
        .collect()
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
    /// Built-in manifest eligible to override stale Hub slot defaults, when resolved unpinned from Hub.
    builtin_override: Option<&'static api::builtins::BuiltinPackage>,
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

fn should_consider_instead_of_renting(on: &On, gpus: Option<u32>) -> bool {
    matches!(on, On::New(None)) && gpus.is_none()
}

fn validate_provisioning_gpus(on: &On, gpus: Option<u32>, warm: bool) -> Result<(), Error> {
    if gpus.is_some() && !warm && !matches!(on, On::New(_)) {
        return Err(Error::new(
            Kind::Usage,
            "gpus_requires_new",
            "--gpus only sets the GPU count when provisioning a new machine with --on new[:sku]; multi-GPU execution on existing machines is automatic.",
        )
        .next("cozy machine rent <sku> --gpus <N>"));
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
) -> Result<(SubmitRun, Vec<Note>, Vec<(String, crate::artifacts::ResolvedArtifact)>), Error> {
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
        verify_plan: ask.verify_plan,
    };
    let target = format!("{}/{}", code.package, callable.name);
    let (spec, bound, out) = match ask.warm {
        Some(level) => {
            if ask.gpus.is_some() {
                notes.push(Note { level: NoteLevel::Warning, message: "The GPU count only applies to a run, so Cozy ignored it while warming up.".into() });
            }
            let (mut models, payload) = bind::warm_choices(
                &target, code.release, code.interface, callable, &terms, level == WarmLevel::Gpu, &mut notes,
            )
            .await?;
            if let Some(builtin) = code.builtin_override {
                apply_builtin_default_overrides(builtin, &callable.name, &callable.models, &mut models);
            }
            (call.warm(level, &models, payload)?, None, None)
        }
        None => {
            let mut bound = bind::bind(&target, code.release, code.summary, code.interface, callable, &terms).await?;
            if let Some(builtin) = code.builtin_override {
                apply_builtin_default_overrides(builtin, &callable.name, &callable.models, &mut bound.models);
            }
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
    submission.inputs.extend(code.files.iter().cloned());
    Ok((submission, notes, remote_inputs))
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
                    source: Some(v1::Source::Release(v1::Release {
                        package,
                        release: card.release.clone(),
                        digest: card.digest().unwrap_or_default().to_owned(),
                        card: String::new(),
                    })),
                    entrypoint,
                    lane: lane.clone(),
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
            interface: None,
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
        api.machines.lists.clear_machine(&machine_name);
        if let Ok((row, link)) = api.machines.linked(&machine_name) {
            let _ = link.upcoming(&v1::Upcoming { jobs: vec![] }).await;
            let _ = link.prepare(&v1::Prepare { items: vec![] }).await;
            cleared.push(row.name);
        } else if target.is_some() && !target.is_some_and(|t| t.eq_ignore_ascii_case("all")) {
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

/// Whether `hub_release <= builtin_release` using PEP 440 version comparison (falls back to exact match).
fn release_at_most(hub_release: &str, builtin_release: &str) -> bool {
    match (
        hub_release.trim_start_matches('v').parse::<pep440_rs::Version>(),
        builtin_release.trim_start_matches('v').parse::<pep440_rs::Version>(),
    ) {
        (Ok(hub), Ok(builtin)) => hub <= builtin,
        _ => hub_release == builtin_release,
    }
}

/// Returns the embedded built-in package eligible to override stale Hub slot defaults:
/// - Must be a published Hub package (`!is_wasm`, not locally installed `.wasm`).
/// - Must not be explicitly pinned (`explicit_release.is_none()`).
/// - Must match a known built-in whose embedded release is `>= hub_release`, so newer future Hub
///   releases are never downgraded.
pub(crate) fn builtin_override_for(
    package: &str,
    hub_release: &str,
    explicit_release: Option<&str>,
    is_wasm: bool,
) -> Option<&'static api::builtins::BuiltinPackage> {
    if is_wasm || explicit_release.is_some() {
        return None;
    }
    let builtin = api::builtins::find(package)?;
    release_at_most(hub_release, builtin.release).then_some(builtin)
}

/// Same as [`builtin_override_for`], but also respects card-level revision and timestamp
/// tie-breakers so a newer cached TensorHub card is never overridden by an older embedded manifest.
pub(crate) fn builtin_override_for_card(
    package: &str,
    card: &api::hub::cards::Card,
    explicit_release: Option<&str>,
    is_wasm: bool,
) -> Option<&'static api::builtins::BuiltinPackage> {
    let builtin = builtin_override_for(package, &card.release, explicit_release, is_wasm)?;
    (!api::hub::cards::card_is_newer_than_builtin(card, builtin)).then_some(builtin)
}

fn merge_builtin_callable_into(builtin_callable: &Callable, callable: &mut Callable) {
    for field in &builtin_callable.request.fields {
        if let Some(existing) = callable
            .request
            .fields
            .iter_mut()
            .find(|f| f.name == field.name)
        {
            if let (api::interface::Type::Prompt(dst_spec), api::interface::Type::Prompt(src_spec)) =
                (&mut existing.ty, &field.ty)
            {
                if dst_spec.labels.is_empty() && !src_spec.labels.is_empty() {
                    dst_spec.labels = src_spec.labels.clone();
                    dst_spec.promote_edit_to_front = src_spec.promote_edit_to_front;
                    dst_spec.normalize_dots = src_spec.normalize_dots;
                }
                if dst_spec.min.is_none() {
                    dst_spec.min = src_spec.min;
                }
            }
            if !existing.extra.contains_key("aliases")
                && let Some(aliases) = field.extra.get("aliases")
            {
                existing.extra.insert("aliases".into(), aliases.clone());
            }
        } else {
            callable.request.fields.push(field.clone());
            let default_key = format!("request/{}", field.name);
            if let Some(default_val) = builtin_callable.invocable.defaults.get(&default_key) {
                callable
                    .invocable
                    .defaults
                    .entry(default_key)
                    .or_insert_with(|| default_val.clone());
            }
        }
    }
    if callable.prompting.is_none() {
        callable.prompting = builtin_callable.prompting.clone();
    }
    for (k, v) in &builtin_callable.retired_fields {
        callable
            .retired_fields
            .entry(k.clone())
            .or_insert_with(|| v.clone());
    }
    if let (Some(dst_tool), Some(src_tool)) =
        (callable.tool.as_mut(), builtin_callable.tool.as_ref())
    {
        for tag in &src_tool.reserved {
            if !dst_tool
                .reserved
                .iter()
                .any(|existing| existing.eq_ignore_ascii_case(tag))
            {
                dst_tool.reserved.push(tag.clone());
            }
        }
    }
}

/// Merge any request fields, `PromptSpec` label rules, prompting bindings, and retired fields
/// declared by a newer embedded built-in interface (`crates/api/builtins/*.json`) that are missing
/// from a lagging published Hub release callable without altering or removing existing Hub fields.
pub(crate) fn merge_builtin_callable_fields(
    builtin: &api::builtins::BuiltinPackage,
    callable: &mut Callable,
) {
    let builtin_iface = builtin.interface();
    let Some(builtin_callable) = builtin_iface.callables.iter().find(|c| c.name == callable.name) else {
        return;
    };
    merge_builtin_callable_into(builtin_callable, callable);
}

/// Merge missing request fields, `PromptSpec` rules, and `prompting` profiles from a newer
/// embedded built-in interface across every matching callable of a lagging Hub release's [`Interface`].
pub(crate) fn merge_builtin_interface_fields(
    builtin: &api::builtins::BuiltinPackage,
    interface: &mut Interface,
) {
    let builtin_iface = builtin.interface();
    if interface.prompting.is_empty() && !builtin_iface.prompting.is_empty() {
        interface.prompting = builtin_iface.prompting.clone();
    }
    for (k, v) in &builtin_iface.retired_fields {
        interface
            .retired_fields
            .entry(k.clone())
            .or_insert_with(|| v.clone());
    }
    for callable in &mut interface.callables {
        let Some(builtin_callable) = builtin_iface.callables.iter().find(|c| c.name == callable.name) else {
            continue;
        };
        merge_builtin_callable_into(builtin_callable, callable);
    }
}

/// When a built-in tool's embedded interface (`crates/api/builtins/*.json`) updates a slot's
/// default model ahead of the published Hub package release (e.g. `_/flux-2/image` switching
/// its default from `flux-2-dev` to `flux-2-klein-9b`), materialize that built-in default as an
/// explicit slot binding whenever the caller left the slot's base model unspecified.
pub(crate) fn apply_builtin_default_overrides(
    builtin: &api::builtins::BuiltinPackage,
    function: &str,
    hub_slots: &[Slot],
    models: &mut Vec<api::choices::Choice>,
) {
    let builtin_iface = builtin.interface();
    let Some(builtin_callable) = builtin_iface.callables.iter().find(|c| c.name == function) else {
        return;
    };
    for builtin_slot in &builtin_callable.models {
        let Some(builtin_default) = builtin_slot.default.as_deref().filter(|d| !d.is_empty()) else {
            continue;
        };
        let Some(hub_slot) = hub_slots
            .iter()
            .find(|s| s.path == builtin_slot.path || (!s.param.is_empty() && s.param == builtin_slot.param))
        else {
            continue;
        };
        if hub_slot.default.as_deref() == Some(builtin_default) {
            continue;
        }
        let slot_key = if hub_slot.param.is_empty() { hub_slot.path.as_str() } else { hub_slot.param.as_str() };
        if let Some(existing) = models.iter_mut().find(|c| {
            c.slot == slot_key
                || c.slot == hub_slot.path
                || (!hub_slot.param.is_empty() && c.slot == hub_slot.param)
        }) {
            if existing.reference.is_none() {
                existing.reference = Some(builtin_default.to_owned());
            }
        } else {
            models.push(api::choices::Choice {
                slot: slot_key.to_owned(),
                reference: Some(builtin_default.to_owned()),
                adapters: Vec::new(),
            });
        }
    }
}

/// Warns that a GPU function sent to a ready machine with no supported GPU (an NVIDIA GPU, or an
/// Apple Silicon Mac's own) runs on its CPU, slowly, or is refused there, and how to rent one.
async fn gpuless(api: &Api, on: &On, gpu: bool, target: &str) -> Option<String> {
    let On::Machine(name) = on else { return None };
    if !gpu {
        return None;
    }
    // What its open Status stream last said, else asked now (cl-1172: a round trip a GPU run).
    let gpuless = match api.machines.named(name).ok().flatten().and_then(|row| api.machines.live_frame(&row.name)) {
        Some(frame) => frame.node.phase == v1::NodePhase::Ready && frame.gpus.is_empty(),
        None => api.machines.show(name).await.ok()?.status.is_some_and(|s| s.node.phase == v1::NodePhase::Ready && s.gpus.is_empty()),
    };
    gpuless.then(|| {
        format!(
            "{name} has no supported GPU, so {target} runs on its CPU: slowly, or not at all if it loads a model. Rent a GPU to run it properly."
        )
    })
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
/// in this build (`cr-446` / `cl-1498`) BEFORE quoting, placement, or renting a `--on new` GPU:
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
mod tests {
    use std::collections::BTreeMap;

    use api::calcifer::RunRequest;
    use api::choices::{Adapter, Choice};
    use api::interface::Slot;

    use super::{
        apply_auto_plan_to_request, apply_builtin_default_overrides, builtin_override_for,
        is_auto_run_request, merge_builtin_callable_fields, parse_auto_request,
        merge_builtin_interface_fields,
    };
    use crate::store::RunJournal as _;

    fn hub_slot(path: &str, param: &str, default: Option<&str>) -> Slot {
        Slot {
            path: path.to_owned(),
            param: param.to_owned(),
            class: "Flux2".to_owned(),
            weights: false,
            default: default.map(str::to_owned),
            lane: None,
            phase: None,
            encoded_leaves: None,
            on_demand: false,
            components: vec![],
            component_use: BTreeMap::new(),
            loras: None,
            label: None,
            primary: None,
            hidden: false,
            incompatible_models: vec![],
            visible_when: None,
        }
    }

    #[test]
    fn builtin_override_gating() {
        // Older or matching Hub release on unpinned non-wasm builtin: eligible.
        assert!(builtin_override_for("_/flux.3-klein", "0.13.1", None, false).is_some());
        assert!(builtin_override_for("_/flux.3-klein", "0.13.2", None, false).is_some());
        assert!(builtin_override_for("_/flux.3-klein", "v0.13.1", None, false).is_some());
        // Newer future Hub release must never be downgraded.
        assert!(builtin_override_for("_/flux.3-klein", "0.13.3", None, false).is_none());
        assert!(builtin_override_for("_/flux.3-klein", "0.14.0", None, false).is_none());
        // Explicitly pinned release must preserve the pinned release's default.
        assert!(builtin_override_for("_/flux.3-klein", "0.13.1", Some("0.13.1"), false).is_none());
        // Locally installed .wasm packages must keep their own defaults.
        assert!(builtin_override_for("_/flux.3-klein", "0.13.1", None, true).is_none());
        // Unknown / third-party packages are untouched.
        assert!(builtin_override_for("alice/custom-flux", "0.1.0", None, false).is_none());
    }

    #[test]
    fn apply_builtin_default_overrides_materializes_when_hub_lags() {
        let builtin = builtin_override_for("_/flux.3-klein", "0.13.1", None, false).expect("flux.3-klein builtin");
        let slots = vec![hub_slot("image.models.model", "model", Some("black-forest-labs/flux-3-klein-old@0.1.0"))];
        let mut models = Vec::new();
        apply_builtin_default_overrides(builtin, "image", &slots, &mut models);
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].slot, "model");
        assert_eq!(
            models[0].reference.as_deref(),
            Some("black-forest-labs/flux-3-klein@0.1.0")
        );
    }

    #[test]
    fn apply_builtin_default_overrides_respects_explicit_choice_and_keeps_loras() {
        let builtin = builtin_override_for("_/flux.3-klein", "0.13.1", None, false).expect("flux.3-klein builtin");
        let slots = vec![hub_slot("image.models.model", "model", Some("black-forest-labs/flux-3-klein-old@0.1.0"))];

        // Caller explicitly chose a base model: must not overwrite it.
        let mut explicit = vec![Choice {
            slot: "model".to_owned(),
            reference: Some("black-forest-labs/flux-3-klein-old@0.1.0".to_owned()),
            adapters: vec![],
        }];
        apply_builtin_default_overrides(builtin, "image", &slots, &mut explicit);
        assert_eq!(explicit.len(), 1);
        assert_eq!(explicit[0].reference.as_deref(), Some("black-forest-labs/flux-3-klein-old@0.1.0"));

        // Caller attached only a LoRA (reference: None): fills built-in default while keeping LoRAs.
        let mut lora_only = vec![Choice {
            slot: "model".to_owned(),
            reference: None,
            adapters: vec![Adapter { reference: "org/style@0.1.0".to_owned(), strength: "0.8".to_owned() }],
        }];
        apply_builtin_default_overrides(builtin, "image", &slots, &mut lora_only);
        assert_eq!(lora_only.len(), 1);
        assert_eq!(
            lora_only[0].reference.as_deref(),
            Some("black-forest-labs/flux-3-klein@0.1.0")
        );
        assert_eq!(lora_only[0].adapters.len(), 1);
        assert_eq!(lora_only[0].adapters[0].reference, "org/style@0.1.0");
    }

    #[test]
    fn apply_builtin_default_overrides_skips_matching_and_guards_empty_param() {
        let builtin = builtin_override_for("_/flux.3-klein", "0.13.1", None, false).expect("flux.3-klein builtin");

        // When Hub default already matches built-in default, no choice is emitted.
        let matching = vec![hub_slot("image.models.model", "model", Some("black-forest-labs/flux-3-klein@0.1.0"))];
        let mut models = Vec::new();
        apply_builtin_default_overrides(builtin, "image", &matching, &mut models);
        assert!(models.is_empty());

        // When hub_slot.param is empty, an unrelated Choice with slot == "" must NOT be matched.
        let empty_param_slots = vec![hub_slot("image.models.model", "", Some("black-forest-labs/flux-3-klein-old@0.1.0"))];
        let mut with_empty = vec![Choice {
            slot: String::new(),
            reference: None,
            adapters: vec![],
        }];
        apply_builtin_default_overrides(builtin, "image", &empty_param_slots, &mut with_empty);
        assert_eq!(with_empty.len(), 2);
        assert_eq!(with_empty[0].slot, "");
        assert_eq!(with_empty[0].reference, None);
        assert_eq!(with_empty[1].slot, "image.models.model");
        assert_eq!(
            with_empty[1].reference.as_deref(),
            Some("black-forest-labs/flux-3-klein@0.1.0")
        );
    }

    #[test]
    fn merge_builtin_interface_fields_exposes_megapixels_and_edit_frame_on_lagging_hub_cards() {
        let klein = builtin_override_for("_/flux.3-klein", "0.13.1", None, false)
            .expect("flux.3-klein@0.13.1 must be eligible for builtin override");
        let stale_klein_doc = serde_json::json!({
            "format": "cozy.package.interface/1",
            "entrypoints": [{
                "name": "generate",
                "request": {"fields": [{"name": "prompt", "type": "str"}]}
            }]
        });
        let mut stale_klein = api::interface::Interface::parse(&stale_klein_doc).unwrap();
        assert!(stale_klein.callables[0].field("megapixels").is_none());
        merge_builtin_interface_fields(klein, &mut stale_klein);
        assert!(
            stale_klein.callables[0].field("megapixels").is_some(),
            "flux.3-klein/generate must inherit megapixels from builtin schema"
        );

        let qwen = builtin_override_for("_/qwen-image-2", "0.17.0", None, false)
            .expect("qwen-image-2@0.17.0 must be eligible for builtin override");
        let stale_qwen_doc = serde_json::json!({
            "format": "cozy.package.interface/1",
            "entrypoints": [{
                "name": "image",
                "request": {"fields": [{"name": "prompt", "type": {"prompt": ["image"]}}]}
            }]
        });
        let mut stale_qwen = api::interface::Interface::parse(&stale_qwen_doc).unwrap();
        assert!(stale_qwen.callables[0].field("edit_frame").is_none());
        merge_builtin_callable_fields(qwen, &mut stale_qwen.callables[0]);
        assert!(
            stale_qwen.callables[0].field("edit_frame").is_some(),
            "qwen-image-2/image must inherit edit_frame from builtin schema"
        );
    }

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

        assert!(validate_provisioning_gpus(&On::New(None), Some(4), false).is_ok());
        assert!(validate_provisioning_gpus(&On::New(Some("h100".into())), Some(4), false).is_ok());
        assert!(validate_provisioning_gpus(&On::Machine("local".into()), None, false).is_ok());
        assert!(validate_provisioning_gpus(&On::Machine("pod-a".into()), Some(2), true).is_ok());

        for on in [On::Any, On::Machine("local".into()), On::Machine("pod-a".into())] {
            let err = validate_provisioning_gpus(&on, Some(2), false).unwrap_err();
            assert_eq!(err.code, "gpus_requires_new");
        }
    }

    #[test]
    fn explicit_provisioning_gpus_skips_instead_of_renting_diversion() {
        use super::{On, should_consider_instead_of_renting};

        assert!(should_consider_instead_of_renting(&On::New(None), None));
        assert!(!should_consider_instead_of_renting(&On::New(None), Some(2)));
        assert!(!should_consider_instead_of_renting(&On::New(None), Some(4)));
        assert!(!should_consider_instead_of_renting(&On::New(Some("h100".into())), None));
        assert!(!should_consider_instead_of_renting(&On::Machine("pod-a".into()), None));
    }

    #[test]
    fn auto_quote_keys_and_digest_ignore_agreed_and_scope_image_ceiling_cl1368() {
        use super::{auto_plan_key, auto_route_run_key, build_routing_ask, digest, parse_auto_request};
        use api::calcifer::{Agreed, On, RunRequest};

        let mut req_unagreed = RunRequest {
            target: "auto".into(),
            on: vec![On::New(None)],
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
        assert_eq!(routing_ask.on, vec![On::New(None)]);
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

    fn rented(dir: &std::path::Path, name: &str, state: ::api::calcifer::MachineState) -> crate::store::MachineRow {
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
        let home = platform::paths::Home::under(&dir.join("home"));
        home.open().unwrap();
        signed_in(&home, &hub);
        let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
        let cfg = api::config::Config { hub_url: hub, ..Default::default() };
        let machines = crate::machines::Machines::start_with_resume(calcifer.clone(), home, dir, &cfg, false);
        let api = crate::api::Api::new(calcifer, machines, "film-test");
        let routes = crate::project::routes(&api).with_state(api.clone());
        let listen = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listen.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listen, routes).await.unwrap() });
        let made: serde_json::Value = reqwest::Client::new().post(format!("{base}/v1/projects"))
            .json(&serde_json::json!({"path": dir.join("film"), "unencrypted": true}))
            .send().await.unwrap().json().await.unwrap();
        let id = made["id"].as_str().unwrap_or_else(|| panic!("no project: {made}")).to_owned();
        (api, base, id)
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
            target: "auto".into(), on: vec![super::On::New(None)], project: Some(id.clone()),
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
        let cases = [
            ("new", On::New(None), None),
            ("sku", On::New(Some("rtx-4090".into())), None),
            ("gpus", On::New(None), Some(2)),
            ("both", On::New(Some("rtx-4090".into())), Some(2)),
        ];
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
    fn signed_in(home: &platform::paths::Home, hub: &api::config::Origin) {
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
    async fn a_routings_rental_is_sized_for_the_tools_it_may_choose() {
        use axum::{Json, Router, routing::{get, post}};

        let (quoted, mut quotes) = tokio::sync::mpsc::unbounded_channel::<serde_json::Value>();
        // Each built-in's own models, by their sizes: Qwen4 has 1 GB, any other 40 GB.
        let slots = api::builtins::BUILTINS.iter().flat_map(|builtin| builtin.interface().callables).flat_map(|callable| callable.models);
        let versions: std::collections::BTreeSet<String> = slots
            .filter_map(|slot| Some(slot.default?.split_once('@')?.1.to_owned()))
            .chain(crate::vlm::default_qwen4_checkpoint().split_once('@').map(|(_, release)| release.to_owned()))
            .collect();
        let headers = std::sync::Arc::new([("small", 1), ("large", 40)].map(|(name, gb)| (name, crate::hub::sizes::tests::header(&[("model", "w", gb * 1_000_000_000)]).to_cbor().unwrap())));
        let read = headers.clone();
        let card = move |org: String, name: String| {
            let bytes = &headers[usize::from(!name.starts_with("qwen4"))].1;
            let header = tensorfs::format::ObjectRef::of(bytes);
            let lane = serde_json::json!({"checkpoint": format!("sha256:{}", header.sha256), "header": {"sha256": header.sha256, "length": header.length}, "bytes": 1});
            let releases: Vec<_> = versions.iter().map(|version| serde_json::json!({"version": version, "visibility": "public", "lanes": {"int8": lane}})).collect();
            serde_json::json!({"model": {"org": org, "name": name}, "releases": releases})
        };
        let hub = Router::new()
            .route("/v1/rental-skus", get(|| async { Json(serde_json::json!([])) }))
            .route("/v1/execution-environment", get(|| async { Json(serde_json::json!({"environment": {}})) }))
            .route("/v1/models/{org}/{name}", get(move |axum::extract::Path((org, name)): axum::extract::Path<(String, String)>| async move { Json(card(org, name)) }))
            .route("/blobs/{a}/{b}/{sha256}", get(move |axum::extract::Path((_, _, sha256)): axum::extract::Path<(String, String, String)>| async move {
                read.iter().map(|(_, bytes)| bytes.clone()).find(|bytes| tensorfs::format::ObjectRef::of(bytes).sha256 == sha256).unwrap()
            }))
            .route("/v1/rental-placements", post(|Json(ask): Json<serde_json::Value>| async move {
                let bytes = ask["models"][0]["lanes"]["int8"]["card_bytes"].as_u64().unwrap_or(0);
                let (name, vram, disk) = if bytes < 24 << 30 { ("rtx-4090", 24, 60) } else { ("rtx-pro-6000", 96, 400) };
                Json(serde_json::json!({"machines": [
                    {"name": name, "accelerator_model": name, "vram_gb": vram, "accelerator_count": 1, "container_disk_gb": disk},
                ]}))
            }))
            .route("/v1/rental-quotes", post(move |Json(ask): Json<serde_json::Value>| async move {
                quoted.send(ask).unwrap();
                Json(serde_json::json!({"price_usd_micros_per_hour": 1, "container_disk_gb": 400, "expected_price": {}}))
            }));
        let listen = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = api::config::Origin::parse(&format!("http://{}", listen.local_addr().unwrap())).unwrap();
        tensorfs::fetch::declare_local([origin.as_str()]).unwrap();
        let server = tokio::spawn(async move { axum::serve(listen, hub).await.unwrap() });

        let dir = tempfile::tempdir().unwrap();
        let (api, _, id) = film_at(dir.path(), origin).await;
        let ask = serde_json::from_value::<RunRequest>(serde_json::json!({
            "target": "auto", "project": id, "terms": ["prompt=a cat"], "on": ["new"], "agreed": {"usd_micros_per_hour": 5_000_000},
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
        api.machines.rent_for(&row, None);
        let ordered = tokio::time::timeout(std::time::Duration::from_secs(30), quotes.recv()).await.expect("no card was quoted").unwrap();
        assert_eq!((ordered["sku"].as_str(), ordered["container_disk_gb"].as_i64()), (Some("rtx-pro-6000"), Some(400)), "{ordered}");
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
        for dead in ["ltx-2.5", "sdxl", "flux-2", "qwen3.6"] {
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
                        "_/ltx-2.5" | "_/sdxl" | "_/flux-2" | "_/qwen3.6" | "acme/audio-tts" | "sdxl/image" | "acme/klein-preview"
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
                        "_/ltx-2.5" => serde_json::json!({
                            "release": { "release": release, "digest": "sha256:aa", "created_at": "2026-12-24T00:00:00Z" },
                            "summary": "LTX-2.5",
                            "manifest": {
                                "format": "cozy.package/1",
                                "package": pkg,
                                "release": release,
                                "family": "ltx25",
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
                        "acme/audio-tts" | "sdxl/image" => serde_json::json!({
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
        // (`POST /v1/run-quotes`) and submission (`POST /v1/runs`) on `--on new` BEFORE renting
        // a GPU or downloading weights (cr-446 / cl-1498).
        for target in ["ltx-2.5/generate", "sdxl/image", "flux-2/image", "qwen3.6/ask"] {
            let ask = RunRequest {
                target: target.into(),
                hub: hub_origin.clone(),
                on: vec![On::New(None)],
                ..Default::default()
            };
            let quote_err = priced(&api, ask.clone())
                .await
                .expect_err("retired non-wasm Hub card quote on --on new must refuse upfront");
            assert_eq!(quote_err.kind, Kind::Validation, "{target}: {quote_err}");
            assert_eq!(quote_err.code, BuiltinUnavailable::UNMIGRATED_CODE, "{target}: {quote_err}");
            assert!(
                quote_err.remedy.as_deref().is_some_and(|r| r.contains("flux.3-klein")),
                "expected actionable remedy naming enabled models for {target}, got: {:?}",
                quote_err.remedy
            );

            let run_err = request(&api, &format!("k-unmigrated-{target}"), ask)
                .await
                .expect_err("retired non-wasm Hub card run on --on new must refuse upfront");
            assert_eq!(run_err.kind, Kind::Validation, "{target}: {run_err}");
            assert_eq!(run_err.code, BuiltinUnavailable::UNMIGRATED_CODE, "{target}: {run_err}");
        }

        // A removed model's name is its own, whatever the Hub has under it: absent, an account's package, or no Hub at all.
        for (target, hub, why) in [
            ("kandinsky-6/generate", hub_origin.as_str(), "Kandinsky 6.0 isn't in this version of Cozy"),
            ("sdxl/image", hub_origin.as_str(), "SDXL isn't in this version of Cozy"),
            ("SDXL/image@1.0.0", hub_origin.as_str(), "SDXL isn't in this version of Cozy"),
            ("flux-2/image", "http://127.0.0.1:9", "FLUX.2 Klein isn't in this version of Cozy; use flux.3-klein/image instead"),
            ("upscale-models/upscale_image", hub_origin.as_str(), "DAT2 isn't in this version of Cozy; use seedvr2/upscale_image instead"),
            ("upscale-dat2/upscale_image@0.1.0", "http://127.0.0.1:9", "DAT2 isn't in this version of Cozy; use seedvr2/upscale_image instead"),
        ] {
            let ask = RunRequest { target: target.into(), hub: hub.into(), on: vec![On::New(None)], ..Default::default() };
            let refused = priced(&api, ask).await.expect_err(target);
            assert_eq!(refused.message, format!("{target} cannot run: {why}"));
            let described = super::target::describe(&api, hub, target, None, None, &On::New(None)).await.expect_err(target);
            assert_eq!(described.code, BuiltinUnavailable::UNMIGRATED_CODE, "{target}: {described}");
            let list = serde_json::json!({"models": ["acme/weights", target], "hub": hub}).to_string();
            let prefetched = super::prefetch_upcoming(axum::extract::State(api.clone()), Ok(list.into())).await.expect_err(target);
            assert_eq!(prefetched.0.message, refused.message);
            let package = serde_json::json!({"package": target.split('@').next(), "hub": hub}).to_string();
            let installed = crate::toolbox::install_package(axum::extract::State(api.clone()), Ok(package.into())).await.expect_err(target);
            assert_eq!(installed.0.code, "package_name_taken", "{target}");
            let input = serde_json::from_value(serde_json::json!({"package": target.split('@').next()})).unwrap();
            let on_a_machine = RunRequest { target: api::calcifer::hub::job::PACKAGE_INSTALL.into(), input: Some(input), hub: hub.into(), on: vec![On::New(None)], ..Default::default() };
            assert_eq!(priced(&api, on_a_machine).await.expect_err(target).code, "package_name_taken", "{target}");
        }

        // Host-owned `quantize` recipes remain unblocked by `model_unmigrated`.
        let quantize_ask = RunRequest {
            target: "sdxl/quantize".into(),
            hub: hub_origin.clone(),
            on: vec![On::New(None)],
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
            on: vec![On::New(None)],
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
        assert!(asked.contains("/acme/audio-tts") && !asked.contains("/sdxl/image"), "{asked}");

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
        let canonical = crate::enhance::compile_bound_prompt(klein_call, &payload)
            .expect("compile_bound_prompt extracts structured prompt");
        assert_eq!(canonical.prompt, "Put image 1 on a skateboard");
        assert_eq!(canonical.media.len(), 1);
        assert_eq!(canonical.media[0].label, "image 1");
        assert_eq!(canonical.aspect_ratio.as_deref(), Some("16:9"));
        assert!(crate::enhance::apply_enhanced_prompt_to_payload(
            klein_call,
            &mut payload,
            "A vivid shot of image 1 riding a maple skateboard down a sunlit street."
        ));
        assert_eq!(
            payload["prompt"]["text"],
            "A vivid shot of image 1 riding a maple skateboard down a sunlit street."
        );
        assert_eq!(payload["prompt"]["references"].as_array().unwrap().len(), 1);
    }
}


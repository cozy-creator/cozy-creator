//! What an ask does once its run's machine completes it, before the run settles: an upload's
//! trigger and strength set at the Hub, an install's older releases removed. Every client gets it,
//! and one that stops following never skips it. Each is kept in `state.db` by the ask's idempotency
//! key before the run is submitted, so a Calcifer that stops in between does it when it next hears
//! the outcome; the result says what was done (`result.after`, `api::calcifer::hub::AfterRun`).

use api::{
    calcifer::{self as wire, Environment, On, Status, SubmitRun},
    config::Origin,
    error::Error,
    calcifer::hub::{AfterRun, Displayed, Retired},
    ids::RunId,
    machine::{self as v1, Source},
    model_ref::{ModelId, ModelKind},
};
use serde::{Deserialize, Serialize};
use tracing::warn;

use crate::{Calcifer, store::RunJournal};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "step", rename_all = "snake_case")]
pub(crate) enum After {
    /// Sets `model`'s triggers and strength: these, else (`offered`) the triggers its source states
    /// (Civitai's trainedWords, a Hugging Face card's instance_prompt, each one entry), which the machine's result names.
    Display {
        model: String,
        #[serde(default)]
        triggers: Option<Vec<String>>,
        strength: Option<f64>,
        offered: bool,
    },
    /// Installing over an installed package updates it: the machine's older releases of `package`
    /// on the same Hub go once the new one is in. A newer one stays (a pre-release, or one the Hub
    /// yanked since).
    Retire { package: String },
    /// Local code installed: what its machine's Runtime read of it is kept for that source and Runtime, whatever asked for the
    /// install (a run, `cozy package install`), so what reads it next (the page's tools, `fit`) has what the machine said.
    Keep(crate::local_code::Filed),
    /// A project's local code installed: its reading stays out of this computer's store (cl-984), but the project's tool list reads the
    /// new code, so that's told (`tools.changed`).
    Told,
}

impl Calcifer {
    /// Keeps `after` for the ask under `key`, before its run is submitted.
    pub(crate) fn plan(&self, project: Option<&str>, key: &str, after: &After) -> Result<(), Error> {
        let step = serde_json::to_string(after).expect("a step serializes");
        match project { Some(project) => self.project_store(project).and_then(|store| store.plan_after(key,&step)), None => self.maintenance_store().plan_after(key,&step) }.map_err(|e| Error::internal("calcifer_store", e.to_string()))
    }

    /// Forgets the step kept under `key`: its run was refused.
    pub(crate) fn unplan(&self, project: Option<&str>, key: &str) {
        if let Err(e) = match project { Some(project) => self.project_store(project).and_then(|store| store.forget_after(key)), None => self.maintenance_store().forget_after(key) } {
            warn!("an ask's step stays: {e}");
        }
    }

    /// Run `id`'s step, if its ask kept one: done when its machine succeeded, then forgotten.
    pub(crate) async fn after(&self, id: &RunId, outcome: &mut v1::Outcome) {
        let Ok(Some(key)) = self.with_run_store(id.as_str(), |store| store.key(id.as_str())) else { return };
        let Ok(Some(step)) = self.with_run_store(id.as_str(), |store| store.after_step(&key)) else { return };
        if outcome.status == "succeeded" {
            match serde_json::from_str::<After>(&step) {
                Ok(after) => self.apply(id, after, outcome).await,
                Err(e) => warn!(run = %id, "an ask's step is unreadable: {e}"),
            }
        }
        let _ = self.with_run_store(id.as_str(), |store| store.forget_after(&key));
    }

    async fn apply(&self, id: &RunId, after: After, outcome: &mut v1::Outcome) {
        let (Some(machines), Ok(Some(row))) = (self.machines(), self.with_run_store(id.as_str(), |store| store.run(id.as_str()))) else { return };
        let mut result: serde_json::Value = (outcome.result.as_ref())
            .and_then(|json| serde_json::from_str(json.0.get()).ok())
            .unwrap_or_else(|| serde_json::json!({}));
        let hub = row.hub.clone().map(String::from).unwrap_or_else(|| machines.hubs.default_origin());
        let mut done = AfterRun::default();
        match after {
            After::Display { model, triggers, strength, offered } => {
                let stated: Vec<String> = (result["models"][0]["triggers"].as_array().into_iter().flatten().filter(|_| offered))
                    .filter_map(|t| t.as_str().map(str::trim).filter(|t| !t.is_empty()).map(str::to_owned))
                    .collect();
                done.display = display(&machines, &hub, model, triggers, stated, strength).await;
            }
            After::Retire { package } => {
                let release = result["release"].as_str().unwrap_or_default().to_owned();
                if let Some(machine) = &row.machine {
                    done.retired = retire(&machines, id, machine, &package, &release).await;
                }
            }
            After::Told => {
                crate::events::tools_changed();
                return;
            }
            After::Keep(filed) => {
                let row = row.machine.as_deref().and_then(|name| machines.named(name).ok().flatten());
                // Local code is listed as its kept interface says, a public repository's too (cl-1127): a reading kept anew is told.
                if let Some(runtime) = row
                    .and_then(|row| machines.frame(&row.name))
                    .and_then(|frame| crate::local_code::runtime_cache_key(&frame.node.executor_backend, &frame.node.version, ""))
                    && crate::local_code::keep(machines.hubs.home(), &filed, &runtime, &result["interface"])
                {
                    crate::events::tools_changed();
                }
                return;
            }
        }
        if let Some(object) = result.as_object_mut() {
            object.insert("after".into(), serde_json::to_value(&done).expect("serializes"));
        }
        match v1::Json::parse(result.to_string()) {
            Ok(json) => outcome.result = Some(json),
            Err(e) => warn!(run = %id, "an ask's step is unrecordable: {e}"),
        }
    }
}

/// Sets an upload's display metadata at `hub`: the uploader's `triggers` and `strength`, else the triggers its source `stated`. A
/// LoRA ships with both (Paul, 11-18: "Every LoRA published to hub should ship with this metadata"): what its card has stays, else
/// it has no trigger and strength 1.0, each said in `defaulted`. The upload stands either way. None: a model given neither.
pub(super) async fn display(
    machines: &crate::machines::Machines,
    hub: &str,
    model: String,
    triggers: Option<Vec<String>>,
    stated: Vec<String>,
    strength: Option<f64>,
) -> Option<Displayed> {
    let triggers = triggers.or_else(|| (!stated.is_empty()).then_some(stated));
    let mut shown = Displayed { model, triggers: triggers.clone().unwrap_or_default(), strength, ..Default::default() };
    let login = || crate::rentals::login(hub);
    let set = async {
        let model_id = ModelId::hub(&shown.model)?;
        let client = machines.hubs.client(&Origin::parse(hub)?)?;
        let card = (client.get_model(&model_id.org, &model_id.name).await).map_err(|e| e.refusal(login))?.model;
        let lora = card.kind.or_else(|| card.role.as_deref().and_then(ModelKind::from_role)) == Some(ModelKind::Lora);
        if !lora && triggers.is_none() && strength.is_none() {
            return Ok(false);
        }
        if lora && triggers.is_none() {
            match card.triggers.is_empty() {
                true => shown.defaulted.push("no trigger: neither its source nor its upload gives one".into()),
                false => shown.triggers = card.triggers,
            }
        }
        let mut set_strength = strength.is_some();
        if lora && strength.is_none() {
            match card.strength {
                Some(kept) => shown.strength = Some(kept),
                None => {
                    (shown.strength, set_strength) = (Some(1.0), true);
                    shown.defaulted.push("strength 1.0: neither its source nor its upload gives one".into());
                }
            }
        }
        if triggers.is_some() || set_strength {
            let triggers = triggers.is_some().then_some(shown.triggers.as_slice());
            let strength = set_strength.then_some(shown.strength);
            (client.set_model_display(&model_id.org, &model_id.name, triggers, strength).await).map_err(|e| e.refusal(login))?;
        }
        Ok::<_, api::error::Error>(true)
    };
    match set.await {
        Ok(false) => None,
        Ok(true) => Some(shown),
        Err(e) => Some(Displayed { error: Some(e.to_string()), ..shown }),
    }
}

/// Removes the older releases of `package` that `machine` holds from the Hub `release` came
/// from: one remove run each, under a key named for the install, so asking again repeats none.
async fn retire(
    machines: &std::sync::Arc<crate::machines::Machines>,
    id: &RunId,
    machine: &str,
    package: &str,
    release: &str,
) -> Vec<Retired> {
    let held = match crate::machines::fresh(machines, machine, &[]).await {
        Ok(held) => held,
        Err(e) => {
            warn!(run = %id, "an install's older releases stay: {e}");
            return vec![];
        }
    };
    let envs: Vec<&Environment> = held.status.iter().flat_map(|s| &s.environments).collect();
    let canonical = |hub: &str| Origin::parse(hub).map_or_else(|_| hub.to_owned(), String::from);
    let Some(hub) = (envs.iter())
        .find(|env| env.package == package && env.release == release)
        .map(|env| canonical(&env.hub))
    else {
        return vec![];
    };
    let older = envs.iter().filter(|env| {
        env.package == package
            && canonical(&env.hub) == hub
            && env.release != release
            && tensorfs::format::newest_by([env.release.as_str(), release], |r| *r) == Some(release)
    });
    let mut retired = vec![];
    for env in older {
        let submit = SubmitRun { project: crate::private_io::current().map(|scope|scope.storage.project_id),
            agreed: None,
            stays: vec![],
            placed: false,
            on: On::Machine(machine.to_owned()),
            hub: hub.clone(),
            kind: wire::Kind::Remove,
            target: format!("{package}@{}", env.release),
            spec: v1::RunSpec {
                kind: v1::RunKind::Remove,
                source: Some(Source::Installation(env.installation.clone())),
                ..Default::default()
            },
            inputs: vec![],
            held: vec![],
            out: crate::private_io::current().map(|scope|crate::project::landing(&crate::project::vault::logical(&scope.storage.view_root))),
            warnings: vec![],
        };
        let key = format!("retire-{id}-{}", env.installation);
        let ran = settled(&machines.calcifer, &key, submit).await;
        retired.push(Retired {
            package: package.to_owned(),
            release: env.release.clone(),
            left: ran.as_ref().is_ok_and(|run| run.status == Status::Completed),
            reason: match ran {
                Ok(run) if run.status == Status::Completed => None,
                Ok(run) => Some(failure(&run)),
                Err(e) => Some(e.to_string()),
            },
        });
    }
    retired
}

/// `submit` under `key`, waited for until it settles.
pub(crate) async fn settled(calcifer: &std::sync::Arc<Calcifer>, key: &str, submit: SubmitRun) -> Result<wire::Run, crate::Error> {
    let mut events = calcifer.subscribe();
    let run = calcifer.submit(key, submit, crate::store::Task::Remove).await?.run;
    loop {
        if let Some(row) = calcifer.run_store(run.id.as_str())?.run(run.id.as_str())?
            && row.state == crate::store::State::Settled
        {
            return calcifer.record(&row);
        }
        match events.recv().await {
            Ok(_) | Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {}
            Err(tokio::sync::broadcast::error::RecvError::Closed) => {
                return Err(crate::Error::Invalid("Cozy is stopping.".into()));
            }
        }
    }
}

/// Why a settled run did not succeed, as `machine: reason (code)`.
pub(crate) fn failure(run: &wire::Run) -> String {
    let machine = run.machine.as_deref().unwrap_or("the machine");
    match &run.reason {
        Some(reason) => format!("{machine}: {} ({})", reason.message, reason.code),
        None => {
            let status = format!("{:?}", run.status).to_lowercase();
            format!("{machine}: the run ended {status}")
        }
    }
}

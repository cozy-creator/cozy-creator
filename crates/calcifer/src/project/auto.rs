//! Which of the models that suit a box on Auto makes it: Qwen4 names up to three, best first (`router::Ranked`). On a person's own computer
//! what's installed goes before what would be downloaded; on any other machine the best that has room does, whatever lies there, and Cozy's
//! own models before other people's packages.
use std::sync::Arc;

use api::{
    calcifer::{On, project::AutoBetter, tool::CatalogTool},
    error::Error,
    machine as v1,
};
use futures_util::future::BoxFuture;
use serde_json::{Map, Value, json};

use super::{Ask, Asking, Doc, Lock, Package, Reach, Standing, Target, Told, Walk, cannot, fit, folder, host::{self, Host}, vlm_routes};
use crate::{
    api::Api,
    placement::{self, Offer},
    router::{AutoRoutePlan, Ranked},
    store::now_ms,
};

/// A model that suits, as the machines have it that may make the box.
#[derive(Default)]
struct Found {
    offers: Vec<Offer>,
    /// All of it is installed on this computer.
    here: bool,
    /// What it's asked with: its package, function, choices and request.
    asked: Option<(Package, String, Map<String, Value>, Value)>,
}

impl Found {
    fn has_room(&self) -> bool {
        self.offers.iter().any(|offer| offer.fits)
    }

    /// The machine it would go to takes it as it comes: another machine always, a person's own computer if nothing is downloaded to it.
    fn suits_its_machine(&self) -> bool {
        placement::soonest(&self.offers, now_ms()).is_some_and(|offer| self.here || !offer.machine.is_local())
    }
}

/// Which of `found`, best first, makes it. The first if none can: it waits, and says why.
fn first(found: &[Found]) -> usize {
    let suits = found.iter().position(Found::suits_its_machine);
    suits.or_else(|| found.iter().position(Found::has_room)).unwrap_or(0)
}

/// The box that's made: its folder, its render and its name.
#[derive(Clone, Copy)]
pub(crate) struct Boxed<'a> {
    folder: &'a folder::Folder,
    ask: &'a str,
    name: &'a str,
}

/// The one of `ranked` that makes `boxed` (none: a run of no box) on one of `on`. Boxed here, so that it takes no room on its caller's stack.
pub(crate) fn settle<'a>(api: &'a Arc<Api>, hub: &'a str, on: &'a [On], ranked: Ranked, boxed: Option<Boxed<'a>>) -> BoxFuture<'a, AutoRoutePlan> {
    Box::pin(settled(api, hub, on, ranked, boxed))
}

async fn settled(api: &Arc<Api>, hub: &str, on: &[On], ranked: Ranked, boxed: Option<Boxed<'_>>) -> AutoRoutePlan {
    let Ranked { mut plans, judged } = ranked;
    if judged && on.iter().any(|on| !on.is_local()) {
        common_first(&mut plans);
    }
    let hub = crate::runs::hub(api, hub);
    let mut all = vec![found(api, &hub, on, &plans[0], boxed).await.unwrap_or_default()];
    if !all[0].suits_its_machine() {
        let others = plans[1..].iter().map(|plan| found(api, &hub, on, plan, boxed));
        all.extend(futures_util::future::join_all(others).await.into_iter().map(Option::unwrap_or_default));
    }
    let at = first(&all);
    let better = match at > 0 && judged {
        true => Some(AutoBetter { tool: plans[0].tool.clone(), line: better(&plans[0].title, lacks(api, &hub, &all[0]).await), rationale: plans[0].provenance.rationale.take() }),
        false => None,
    };
    let mut plan = plans.swap_remove(at);
    plan.provenance.better = better;
    plan
}

/// Of models that all suit, Cozy's own go before another's package, unless the person's words name that. The first keeps what Qwen4 said.
pub(super) fn common_first(plans: &mut Vec<AutoRoutePlan>) {
    let goes_first = |plan: &AutoRoutePlan| {
        let package = plan.tool.rsplit_once('/').map_or(plan.tool.as_str(), |(package, _)| package);
        let words = plan.prompt.to_lowercase();
        api::builtins::is_builtin(package) || [&plan.title, package.rsplit('/').next().unwrap_or(package)].iter().any(|name| words.contains(&name.to_lowercase()))
    };
    let Some(at) = plans.iter().position(goes_first).filter(|at| *at > 0) else { return };
    let said = plans[0].provenance.rationale.take().unwrap_or_default();
    let mut plan = plans.remove(at);
    plan.provenance.rationale = Some(format!("Common models go first on another machine. Qwen4 had named {}: {said}", plans[0].title));
    plans.insert(0, plan);
}

fn better(title: &str, bytes: u64) -> String {
    match bytes {
        0 => format!("{title} would suit this better, but it isn't here."),
        bytes => format!("{title} would suit this better and takes {}.", api::room::bytes(bytes)),
    }
}

/// How much of `found` would be downloaded where it had no room, else where it has, as that machine gets it; 0: nobody says.
async fn lacks(api: &Arc<Api>, hub: &str, found: &Found) -> u64 {
    let Some((package, function, made, request)) = &found.asked else { return 0 };
    let Some(offer) = placement::unable(&found.offers).filter(|offer| !offer.no_gpu()).or(found.offers.iter().find(|offer| offer.fits)) else { return 0 };
    let Some(frame) = api.machines.frame(&offer.machine.to_string()) else { return 0 };
    let models = fit::checkpoints(api, hub, package, function, made, Some(request), Some(&frame)).await;
    models.iter().map(|model| model.bytes).sum()
}

async fn found(api: &Arc<Api>, hub: &str, on: &[On], plan: &AutoRoutePlan, boxed: Option<Boxed<'_>>) -> Option<Found> {
    let host = Host::new(api);
    let package = match boxed {
        Some(boxed) => host.foreseen(hub, &plan.tool, &boxed.folder.dir, on).await,
        None => host.read_published(hub, &plan.tool, on.first().unwrap_or(&On::Machine("local".into()))).await,
    }.ok()?;
    let function = package.maker().ok()??.function;
    let asked = boxed.and_then(|boxed| Asking::routed(boxed.folder, boxed.ask, boxed.name, plan)?.request(boxed.name, &package, &function));
    let request = asked.unwrap_or_else(|| {
        let params = plan.params.clone().into_iter().chain([(plan.prompt_field.clone(), plan.prompt.clone().into())]);
        Value::Object(params.collect())
    });
    let made = plan.made();
    let here = on.iter().any(On::is_local) && api.machines.frame("local").is_some_and(|frame| fit::all_on(&package, &function, &made, &request, &frame));
    // The Hub is asked nothing about what's all here.
    let models = match here && on.iter().all(On::is_local) {
        true => vec![],
        false => fit::checkpoints(api, hub, &package, &function, &made, Some(&request), None).await,
    };
    let interface = package.interface();
    let gpu = interface.callables.iter().find(|callable| callable.name == function).is_some_and(|callable| interface.needs_gpu(callable));
    let named = package.estimated(&function);
    let job = placement::Job { key: plan.tool.clone(), target: named.clone(), function: named, models, gpu, on: on.to_vec(), ..Default::default() };
    let (offers, _) = placement::offers_now(api, &[job]).await;
    Some(Found { offers: offers.into_iter().next().unwrap_or_default(), here, asked: Some((package, function, made, request)) })
}

/// Cozy's own packages among `tools`: what's known of another one, the Hub would have to be asked.
async fn built_in<'a>(api: &Arc<Api>, hub: &str, tools: &'a [CatalogTool]) -> Vec<(&'a CatalogTool, Package, String)> {
    let (host, here) = (Host::new(api), On::Machine("local".into()));
    let mut found = vec![];
    for tool in tools.iter().filter(|tool| api::builtins::is_builtin(&tool.package)) {
        if let Ok(package) = host.read_published(hub, &tool.id, &here).await && let Ok(Some(maker)) = package.maker() {
            found.push((tool, package, maker.function));
        }
    }
    found
}

/// Reads what the Hub says of the models of `tools`, so that whichever is chosen is quoted without waiting for it.
pub(crate) async fn read_ahead(api: &Arc<Api>, hub: &str, tools: &[CatalogTool], prompt: &str) {
    let (request, made) = (json!({"prompt": prompt}), Map::new());
    let tools = built_in(api, hub, tools).await;
    let each = tools.iter().map(|(_, package, function)| fit::checkpoints(api, hub, package, function, &made, Some(&request), None));
    futures_util::future::join_all(each).await;
}

impl Walk {
    /// Has Qwen4 name what suits box `i`, which is on Auto, for its job `key`, and keeps the one that makes it: the next plan quotes and places
    /// that as any other box's, and the job has its turn again.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn asks_auto(&self, ask: &Ask, doc: &Doc, stand: &[Standing], lock: &Lock, i: usize, key: &str, target: &Target, member: &host::Member, original_prompt: String) -> Result<(), Error> {
        let name = &doc.assets[i].name;
        let (standing, raw_inputs) = (&stand[i], doc.inputs_of(i));
        // It looks at the pictures as it chooses, so they have to be here first.
        for read in &standing.reads {
            let of = &doc.assets[read.asset].name;
            for sha256 in read.files.values() {
                let Some(file) = lock.files.get(sha256).filter(|file| file.media() == Some("image")) else { continue };
                match self.reach(file, &[]).await {
                    Reach::Fetch => self.fetching(key, name, of, sha256, &file.machine, Some(member)).await?,
                    Reach::Gone if folder::main_of(&read.files) == Some(sha256) => {
                        return Err(cannot(name, format!("<{of}>'s picture was only on {}, and Cozy can't get it from there", file.machine)));
                    }
                    _ => {}
                }
            }
        }
        let api = self.host.api();
        let backend = crate::vlm::VlmBackend::resolve(&api, Some(&self.project.id))?;
        let (mentions, image_targets) = vlm_routes::collect_rewrite_context(
            self.folder(),
            doc,
            lock,
            stand,
            &original_prompt,
            true,
        )?;
        let images = vlm_routes::load_vlm_images(&backend, image_targets).await?;
        let user_params = vlm_routes::user_params_of(&raw_inputs);
        let route_input = crate::router::RouteInput {
            node_kind: doc.assets[i].kind.clone(),
            original_prompt,
            mentions,
            user_params,
            images,
            on: target.on.clone(),
        };
        let cancel = Some(vlm_routes::project_cancel_signal(&api, &self.project.root));
        member.leave();
        let prepared = crate::router::prepare_route_with_api(&api, Some(&self.project.id), &target.hub, route_input, false).await?;
        let routed = crate::router::route(&backend, &prepared, v1::Priority::Normal, self.may_download(key, true), cancel).await;
        if let Err(why) = &routed && let Some(bytes) = crate::vlm::unagreed(why).filter(|_| !self.asks_nobody(key)) {
            self.waits_for_word(key, name, bytes, &["Qwen4".to_owned()], true)?;
            self.project.walker.lock().expect("walker lock").again.insert(key.to_owned());
            return Ok(());
        }
        let boxed = Boxed { folder: self.folder(), ask: &ask.id, name };
        let plan = settle(&api, &target.hub, &target.on, routed?.0, Some(boxed)).await;
        let mut picked = plan.tool.clone();
        if let Some(checkpoint) = &plan.provenance.checkpoint {
            picked.push_str(&format!(" ({checkpoint})"));
        }
        if !plan.provenance.loras.is_empty() {
            let loras: Vec<&str> = plan.provenance.loras.iter().map(|lora| lora.model.as_str()).collect();
            picked.push_str(&format!(" + LoRAs [{}]", loras.join(", ")));
        }
        self.say(Told::Said {
            message: match &plan.provenance.better {
                Some(better) => format!("{name}: Auto routed to {picked}. {}", better.line),
                None => format!("{name}: Auto routed to {picked}."),
            },
            name: Some(name.to_owned()),
        });
        for warning in &plan.provenance.warnings {
            self.say(Told::Warning { message: format!("{name}: {warning}"), name: Some(name.to_owned()) });
        }
        // The next plan quotes and places it as any other box, and it has its turn again.
        let mut walker = self.project.walker.lock().expect("walker lock");
        walker.routes.insert(key.to_owned(), plan);
        walker.again.insert(key.to_owned());
        Ok(())
    }
}

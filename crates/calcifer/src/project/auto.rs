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
    let named: Vec<String> = plans.iter().map(|plan| plan.tool.clone()).collect();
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
    // Not Qwen4's order, but the fixed one: that says nothing of what suits better.
    if !judged {
        return plans.swap_remove(at);
    }
    let takes = if suits_better(&plans, &named, at) { lacks(api, &hub, &all[0]).await } else { 0 };
    taken(plans, &named, at, takes)
}

/// Of models that all suit, Cozy's own go before another's package, unless the person's words name that.
fn common_first(plans: &mut [AutoRoutePlan]) {
    plans.sort_by_key(|plan| {
        let package = plan.tool.rsplit_once('/').map_or(plan.tool.as_str(), |(package, _)| package);
        let words = plan.prompt.to_lowercase();
        !(api::builtins::is_builtin(package) || [&plan.title, package.rsplit('/').next().unwrap_or(package)].iter().any(|name| words.contains(&name.to_lowercase())))
    });
}

/// `plans[at]` as its take says it, where Qwen4 `named` them in that order. The first of `plans` suits better if Qwen4 named it before that one
/// too, and `takes` this much. One that went before a package that Qwen4 had named first says so.
fn taken(mut plans: Vec<AutoRoutePlan>, named: &[String], at: usize, takes: u64) -> AutoRoutePlan {
    let first = plans.iter().position(|plan| plan.tool == named[0]).unwrap_or(0);
    let better = suits_better(&plans, named, at).then(|| AutoBetter { tool: plans[0].tool.clone(), line: better(&plans[0].title, takes), rationale: plans[0].provenance.rationale.clone() });
    let passed = (first > at).then(|| format!("Common models go first on another machine. Qwen4 had named {}: {}", plans[first].title, plans[first].provenance.rationale.as_deref().unwrap_or_default()));
    let mut plan = plans.swap_remove(at);
    plan.provenance.better = better;
    if passed.is_some() {
        plan.provenance.rationale = passed;
    }
    plan
}

fn suits_better(plans: &[AutoRoutePlan], named: &[String], at: usize) -> bool {
    let place = |plan: &AutoRoutePlan| named.iter().position(|tool| *tool == plan.tool);
    place(&plans[0]) < place(&plans[at])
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

/// Reads what the Hub says of the models of `tools`, so that whichever is chosen is quoted without waiting for it. Nothing of those that are
/// installed where only the person's own computer may make it.
pub(crate) async fn read_ahead(api: &Arc<Api>, hub: &str, tools: &[CatalogTool], prompt: &str, on: &[On]) {
    let (request, made) = (json!({"prompt": prompt}), Map::new());
    let own = api.machines.frame("local").filter(|_| on.iter().all(On::is_local));
    let mut tools = built_in(api, hub, tools).await;
    tools.retain(|(_, package, function)| !own.as_ref().is_some_and(|own| fit::all_on(package, function, &made, &request, own)));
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

#[cfg(test)]
mod tests {
    use super::*;

    const THEIRS: (&str, &str) = ("acme/photo-xl/generate", "Photo XL");
    const KLEIN: (&str, &str) = ("flux.3-klein/image", "FLUX.3 Klein");
    const IDEOGRAM: (&str, &str) = ("ideogram-4-6/image", "Ideogram 4.6");

    /// What Qwen4 named for `words`, best first, ordered for another machine; and that order's tools.
    fn ordered(words: &str, tools: &[(&str, &str)]) -> (Vec<AutoRoutePlan>, Vec<String>, Vec<String>) {
        let mut plans: Vec<AutoRoutePlan> = tools.iter().enumerate().map(|(at, (tool, title))| {
            let provenance = json!({"tool": tool, "prompt": words, "rationale": (at == 0).then(|| format!("{title} suits."))});
            serde_json::from_value(json!({"model_key": tool, "tool": tool, "title": title, "prompt_field": "prompt", "models_override": null, "lora_override": null, "params": {}, "prompt": words, "negative_prompt": null, "provenance": provenance})).unwrap()
        }).collect();
        let named = plans.iter().map(|plan| plan.tool.clone()).collect();
        common_first(&mut plans);
        let order = plans.iter().map(|plan| plan.tool.clone()).collect();
        (plans, named, order)
    }

    /// Of models that all suit, all of Cozy's own go before somebody else's package, in Qwen4's order, unless the person names that one.
    #[test]
    fn common_models_go_first_unless_another_is_named() {
        assert_eq!(ordered("a kettle", &[THEIRS, KLEIN, IDEOGRAM]).2, [KLEIN.0, IDEOGRAM.0, THEIRS.0]);
        assert_eq!(ordered("a kettle", &[IDEOGRAM, THEIRS, KLEIN]).2, [IDEOGRAM.0, KLEIN.0, THEIRS.0]);
        assert_eq!(ordered("a kettle", &[THEIRS]).2, [THEIRS.0]);
        for named in ["a fox, made with photo xl", "a fox by acme/photo-xl"] {
            assert_eq!(ordered(named, &[THEIRS, KLEIN]).2, [THEIRS.0, KLEIN.0]);
        }
    }

    /// What suits better is Qwen4's word, whatever goes first.
    #[test]
    fn a_take_says_what_qwen4_said_of_it() {
        let says = |tools: &[(&str, &str)], at: usize| {
            let (plans, named, _) = ordered("a kettle", tools);
            let AutoRoutePlan { tool, provenance, .. } = taken(plans, &named, at, 11_000_000_000);
            (tool, provenance.rationale, provenance.better.map(|better| (better.line, better.rationale)))
        };
        let passed = Some("Common models go first on another machine. Qwen4 had named Photo XL: Photo XL suits.".to_owned());
        assert_eq!(says(&[THEIRS, KLEIN], 0), (KLEIN.0.into(), passed.clone(), None));
        // Klein has no room: the one that Qwen4 had named first makes it after all.
        assert_eq!(says(&[THEIRS, KLEIN], 1), (THEIRS.0.into(), Some("Photo XL suits.".into()), None));
        // Klein has none, and Ideogram makes it, which Qwen4 had named after both.
        assert_eq!(says(&[THEIRS, KLEIN, IDEOGRAM], 1), (IDEOGRAM.0.into(), passed, Some(("FLUX.3 Klein would suit this better and takes 11 GB.".into(), None))));
        assert_eq!(says(&[KLEIN, IDEOGRAM], 1), (IDEOGRAM.0.into(), None, Some(("FLUX.3 Klein would suit this better and takes 11 GB.".into(), Some("FLUX.3 Klein suits.".into())))));
        assert_eq!(says(&[KLEIN, IDEOGRAM], 0), (KLEIN.0.into(), Some("FLUX.3 Klein suits.".into()), None));
    }
}

//! What a model is, from its header: only a LoRA's factors or weights of its own, its family, and what it holds. A model's family is the
//! label its owner gives it on the Hub, else what its header verifies as; a slot takes models of its default's family (Paul, 11-12). The
//! Hub's catalog carries only the label, so headers are read here, for a box's choices and a model's details; the picker reads none.
//! A header is small and never changes, so each is read once and cached in memory for the process's lifetime.
use std::{
    collections::{BTreeSet, HashMap},
    sync::{Mutex, OnceLock},
    time::{Duration, Instant},
};

use futures_util::{StreamExt as _, stream};
use ::api::hub::{Client, types};
use api::{
    config::Origin,
    choices::Choice,
    error::{Error, Kind},
    calcifer::hub::{FamilyFrom, FoundModel, ModelContentKind},
    interface::{Callable, Interface, Slot},
    model_ref::{ModelKind, ModelRef},
    calcifer::tool::Tool,
};
use tensorfs::{
    Endpoint,
    format::{Header, ObjectRef},
};
use tensorfs_tools::family::{Facts, parts::Reads};

use super::{quantize::distribution, reader};
use crate::api::Api;

/// How many one list reads at once.
const READS: usize = 16;

/// A header, by its Hub and sha256.
type Key = (String, String);

/// What's been read for the process's lifetime.
static READ: OnceLock<Mutex<HashMap<Key, Facts>>> = OnceLock::new();

fn read_so_far() -> &'static Mutex<HashMap<Key, Facts>> {
    READ.get_or_init(|| Mutex::new(HashMap::new()))
}

fn key(hub: &Origin, header: &types::ObjectRef) -> Key {
    (hub.to_string(), header.sha256.clone())
}

fn kept(key: &Key) -> Option<Facts> {
    read_so_far().lock().expect("read lock").get(key).cloned()
}

fn keep(key: Key, facts: Facts) {
    read_so_far().lock().expect("read lock").insert(key, facts);
}

/// Its newest release's plainest lane, else, to its members, its newest checkpoint.
fn header_of(card: &types::ModelCard) -> Option<&types::ObjectRef> {
    let public = card.releases.iter().filter(|release| release.visibility == api::model_ref::ReleaseVisibility::Public);
    let released = api::release::newest_listed(public, |release| &release.version).and_then(|release| release.lanes.values().next()).map(|lane| &lane.header);
    released.or(card.checkpoints.first().map(|checkpoint| &checkpoint.header))
}

/// What `header` is. One that can't be read says nothing, and a later list asks again.
async fn read(endpoint: &Endpoint, hub: &Origin, header: &types::ObjectRef) -> Option<Facts> {
    let key = key(hub, header);
    if let Some(facts) = kept(&key) {
        return Some(facts);
    }
    let object = ObjectRef { sha256: header.sha256.clone(), length: header.length as u64 };
    let bytes = (endpoint.document(&object).await).inspect_err(|why| tracing::debug!("header {}: {}", header.sha256, why.detail)).ok()?;
    let facts = Facts::of(&Header::from_cbor(&bytes).ok()?)?;
    keep(key, facts.clone());
    Some(facts)
}

/// A model's family: its owner's label, else what its weights verify as; and where it comes from. A label its weights also say is theirs.
pub(super) fn family(label: Option<String>, weights: Option<&str>) -> (Option<String>, Option<FamilyFrom>) {
    match (label.filter(|label| !label.is_empty()), weights) {
        (Some(label), Some(weights)) if label.eq_ignore_ascii_case(weights) => (Some(label), Some(FamilyFrom::Weights)),
        (Some(label), _) => (Some(label), Some(FamilyFrom::Owner)),
        (None, Some(weights)) => (Some(weights.to_owned()), Some(FamilyFrom::Weights)),
        (None, None) => (None, None),
    }
}

/// What one card's header says.
pub(super) async fn of_card(api: &Api, hub: &Origin, card: &types::ModelCard) -> Option<Facts> {
    let header = header_of(card)?;
    if let Some(facts) = kept(&key(hub, header)) {
        return Some(facts);
    }
    let endpoint = distribution(&reader(api, hub).ok()?, hub).await.ok()?;
    read(&endpoint, hub, header).await
}

/// Each row says what it is, from the card it was read from; and what each header said.
pub(super) async fn said(api: &Api, hub: &Origin, cards: &[types::ModelCard], models: &mut [FoundModel]) -> Vec<Option<Facts>> {
    let headers: Vec<Option<types::ObjectRef>> = cards.iter().map(|card| header_of(card).cloned()).collect();
    let unread = headers.iter().flatten().any(|header| kept(&key(hub, header)).is_none());
    let endpoint = match (unread, reader(api, hub)) {
        (true, Ok(client)) => distribution(&client, hub).await.ok(),
        _ => None,
    };
    let endpoint = endpoint.as_ref();
    let reads = headers.into_iter().map(|header| async move {
        let header = header?;
        match endpoint {
            Some(endpoint) => read(endpoint, hub, &header).await,
            None => kept(&key(hub, &header)),
        }
    });
    let facts: Vec<Option<Facts>> = stream::iter(reads).buffered(READS).collect().await;
    for (row, facts) in models.iter_mut().zip(&facts) {
        let weights = facts.as_ref().and_then(|facts| facts.family.as_deref());
        (row.family, row.family_from) = family(row.family.take(), weights);
        row.content_kind = facts.as_ref().map(content_kind);
    }
    facts
}

/// The family and kind of each model that Cozy's own tools read by default. Each names its release, so what it is never changes and the Hub isn't
/// asked for it as the tools are listed. `a_box_and_the_tools_ask_nothing_that_is_known_here` fails for one that's missing; the Hub's answer to it is in
/// `kept-families.json` in Cozy's cache once a page has listed the tools.
const OURS: &[(&str, Option<&str>, ModelKind)] = &[
    ("alibaba-pai/minimax-h3-turbo-lora@1.0.1", Some("minimax-h3"), ModelKind::Lora),
    ("alibaba-pai/qwen-image-2.1-fun-acc@0.1.1", Some("qwen-image-2"), ModelKind::Lora),
    ("alissonerdx/minimax-h3-character-swap@0.1.0", Some("minimax-h3"), ModelKind::Lora),
    ("alissonerdx/minimax-h3-head-swap@0.1.0", Some("minimax-h3"), ModelKind::Lora),
    ("alissonerdx/minimax-h3-motion-transfer@0.1.0", Some("minimax-h3"), ModelKind::Lora),
    ("alissonerdx/minimax-h3-style-transfer@0.1.0", Some("minimax-h3"), ModelKind::Lora),
    ("alissonerdx/minimax-h3-vfx-edit@0.1.0", Some("minimax-h3"), ModelKind::Lora),
    ("atomicchat/qwen-image-2.1-text-encoder-abliterated@0.2.1", Some("qwen-image-2"), ModelKind::Base),
    ("ausboss/restore@0.1.0", Some("qwen-image-2"), ModelKind::Lora),
    ("black-forest-labs/flux-3-klein-base@0.1.0", Some("flux-3-klein"), ModelKind::Base),
    ("black-forest-labs/flux-3-klein-upsampler@0.2.0", Some("flux-3-klein-upsampler"), ModelKind::Base),
    ("black-forest-labs/flux-3-klein@0.1.0", Some("flux-3-klein"), ModelKind::Base),
    ("bytedance-seed/seedvr2-7b@0.1.1", Some("seedvr2"), ModelKind::Base),
    ("darrellbest/qwen-image-2.1-pe-i2i-abliterated@0.1.0", Some("qwen-image-2-pe-i2i"), ModelKind::Base),
    ("dreamfast/qwen3-vl-4b-heretic-klein@0.2.0", Some("flux-3-klein"), ModelKind::Base),
    ("efficient-large-model/open-h3-regenerate-2k@0.1.0", Some("minimax-h3"), ModelKind::Lora),
    ("ideogram-ai/ideogram-4-6-dev@0.1.0", Some("ideogram-4-6"), ModelKind::Base),
    ("kopper/relayvsr@0.2.1", Some("relayvsr"), ModelKind::Base),
    ("lbh-123-ai/h3-latent-upscaler@0.1.2", Some("h3-latent-upscaler"), ModelKind::Base),
    ("lightricks/ltx-2.5@0.2.0", Some("ltx-2-5"), ModelKind::Base),
    ("lightricks/union-control@0.1.0", Some("ltx-2-5"), ModelKind::Lora),
    ("llmfan46/qwen3-vl-32b-instruct-ultra-uncensored-heretic@0.1.1", Some("minimax-h3"), ModelKind::Base),
    ("llmfan46/qwen3.8-27b-uncensored-heretic-native-mtp-preserved@0.1.0", Some("qwen3"), ModelKind::Base),
    ("madebyollin/texture-fix-vae@0.3.0", Some("qwen-image-2"), ModelKind::Base),
    ("matlowai/orb360@0.1.1", Some("minimax-h3"), ModelKind::Lora),
    ("minimaxai/minimax-h3-image-pe@0.1.0", Some("minimax-h3-image-pe"), ModelKind::Base),
    ("minimaxai/minimax-h3-image@0.1.1", Some("minimax-h3-image"), ModelKind::Base),
    ("minimaxai/minimax-h3@1.0.0-rc.8", Some("minimax-h3"), ModelKind::Base),
    ("openuncensored/qwen4-35b-a3b-uncensored@0.4.0-rc.1", Some("qwen4"), ModelKind::Base),
    ("pottokao/qwen-image-2.1-pe-t2i-abliterated@0.1.0", Some("qwen-image-2-pe-t2i"), ModelKind::Base),
    ("prunaai/p-h3-image@0.2.1", Some("p-h3-image"), ModelKind::Base),
    ("qwen/qwen-image-2.1@0.1.0", Some("qwen-image-2"), ModelKind::Base),
    ("qwen/qwen3-vl-8b-instruct@0.1.1", Some("qwen3-vl-8b"), ModelKind::Base),
    ("qwen/qwen3.5-9b@0.2.2", None, ModelKind::Base),
    ("sand-ai/magi-2@0.1.0", Some("magi-2"), ModelKind::Base),
    ("sand-ai/magi-2-preview@0.1.0", Some("magi-2-preview"), ModelKind::Base),
    ("zhengpeng7/birefnet@0.1.0", Some("birefnet"), ModelKind::Base),
];

fn ours(reference: &str) -> Option<DefaultModel> {
    OURS.iter().find(|(held, ..)| *held == reference).map(|(_, family, kind)| DefaultModel { family: family.map(str::to_owned), kind: Some(*kind) })
}

/// How long the family a package's model is named by stands: its owner can change the label.
const NAMED_FOR: Duration = Duration::from_secs(600);

/// The family and kind of each declared default, by Hub and reference, when read.
#[derive(Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
struct DefaultModel {
    family: Option<String>,
    kind: Option<ModelKind>,
}

static NAMED: OnceLock<Mutex<HashMap<String, (Instant, DefaultModel)>>> = OnceLock::new();

/// What was read so far, kept across a restart in Cozy's cache (`kept-families.json`): a restart's first list says them (cl-1010).
fn named_so_far(api: &Api) -> &'static Mutex<HashMap<String, (Instant, DefaultModel)>> {
    NAMED.get_or_init(|| {
        let raw = std::fs::read(kept_families(api)).ok();
        let kept: HashMap<String, (i64, DefaultModel)> = raw.and_then(|bytes| serde_json::from_slice(&bytes).ok()).unwrap_or_default();
        let now = crate::store::now_ms();
        let at = |ms: i64| Instant::now().checked_sub(Duration::from_millis((now - ms).max(0) as u64)).unwrap_or_else(Instant::now);
        Mutex::new(kept.into_iter().map(|(key, (ms, model))| (key, (at(ms), model))).collect())
    })
}

fn kept_families(api: &Api) -> std::path::PathBuf {
    api.machines.hubs.home().cache_dir().join("kept-families.json")
}

/// Keeps what was read so far for the next start, each with when (Unix ms).
fn keep_families(api: &Api) {
    let now = (crate::store::now_ms(), Instant::now());
    let kept: HashMap<String, (i64, DefaultModel)> = named_so_far(api).lock().expect("named lock").iter()
        .map(|(key, (at, model))| (key.clone(), (now.0 - now.1.duration_since(*at).as_millis() as i64, model.clone()))).collect();
    let path = kept_families(api);
    if let Some(parent) = path.parent() {
        let _ = platform::durable::private_dir(parent);
    }
    let _ = platform::durable::replace(&path, &serde_json::to_vec(&kept).expect("serializes"), 0o600);
}

/// A declared default: its family label or header, its real checkpoint kind, and its card for tag caching.
async fn named(client: &Client, endpoint: &Endpoint, hub: &Origin, default: &str) -> Option<(DefaultModel, types::ModelCard)> {
    let reference = ModelRef::parse(default).ok()?;
    let model_id = match &reference {
        ModelRef::Hub { model, .. } | ModelRef::Checkpoint { model, .. } => model,
        _ => return None,
    };
    let card = (client.get_model(&model_id.org, &model_id.name).await).inspect_err(|why| tracing::debug!("{default}: {why}")).ok()?;
    let facts = match reference_header(&card, &reference) {
        Some(header) => read(endpoint, hub, header).await,
        None => None,
    };
    let model = DefaultModel {
        family: family(card.model.family.clone(), facts.as_ref().and_then(|facts| facts.family.as_deref())).0,
        kind: known_kind(&card, facts.as_ref()),
    };
    Some((model, card))
}

fn known_kind(card: &types::ModelCard, facts: Option<&Facts>) -> Option<ModelKind> {
    facts.map(|facts| if facts.lora { ModelKind::Lora } else { ModelKind::Base })
        .or(card.model.kind).or_else(|| card.model.role.as_deref().and_then(ModelKind::from_role))
}

fn reference_header<'a>(card: &'a types::ModelCard, reference: &ModelRef) -> Option<&'a types::ObjectRef> {
    match reference {
        ModelRef::Hub { release: Some(release), .. } => card.releases.iter().find(|held| held.version == *release)?.lanes.values().next().map(|lane| &lane.header),
        ModelRef::Hub { release: None, .. } => header_of(card),
        ModelRef::Checkpoint { checkpoint, .. } => card.checkpoints.iter().find(|held| held.id == checkpoint.as_str()).map(|held| &held.header)
            .or_else(|| card.releases.iter().flat_map(|release| release.lanes.values()).find(|lane| lane.checkpoint == checkpoint.as_str()).map(|lane| &lane.header)),
        _ => None,
    }
}

/// The release a named one resolves to: the newest public one of its series after it, as Engine resolves it
/// (`api::release::newest_fix`). What a quote reads of a slot's model too (`project::fit`), so it names what its machine holds.
pub(crate) fn newest_fix<'a>(release: &'a str, card: &'a types::ModelCard) -> &'a str {
    let public = card.releases.iter().filter(|held| held.visibility == api::model_ref::ReleaseVisibility::Public).map(|held| held.version.as_str());
    api::release::newest_fix(release, public).unwrap_or(release)
}

/// What `reference` is, as the run that names it loads it: a named release as the newest fix it resolves to, an unnamed one as the
/// newest, a checkpoint as itself. None: it isn't a Hub model, or its card or header can't be read now.
async fn held(api: &Api, client: &Client, endpoint: Option<&Endpoint>, hub: &Origin, reference: &str) -> Option<(types::ModelCard, Facts)> {
    let parsed = ModelRef::parse(reference).ok()?;
    let model = match &parsed {
        ModelRef::Hub { model, .. } | ModelRef::Checkpoint { model, .. } => model,
        _ => return None,
    };
    let card = client.get_model(&model.org, &model.name).await.inspect_err(|why| tracing::debug!("{reference}: {why}")).ok()?;
    api.machines.hubs.model_tags.record_card(hub.as_str(), &card);
    let parsed = match parsed {
        ModelRef::Hub { model, release: Some(release) } => ModelRef::Hub { release: Some(newest_fix(&release, &card).to_owned()), model },
        other => other,
    };
    let header = reference_header(&card, &parsed)?;
    let facts = match endpoint {
        Some(endpoint) => read(endpoint, hub, header).await,
        None => kept(&key(hub, header)),
    }?;
    Some((card, facts))
}

/// The family a slot's LoRAs are judged by: what the header says, else the owner's label.
fn adapts(card: &types::ModelCard, facts: &Facts) -> Option<String> {
    facts.family.clone().or_else(|| card.model.family.clone().filter(|label| !label.is_empty()))
}

/// A function's slots as its choices name them: its own by parameter, its calls' by path.
pub(crate) fn slots_of<'a>(interface: &'a Interface, callable: &'a Callable) -> Vec<(&'a str, &'a Slot)> {
    let own = callable.models.iter().map(|slot| (slot.param.as_str(), slot));
    own.chain(interface.call_slots(callable).into_iter().map(|slot| (slot.path.as_str(), slot))).collect()
}

/// How `slot` reads its checkpoint: the components its function fetches, and an LM's token loop at any size.
pub(crate) fn reads(slot: &Slot) -> Reads<'_> {
    Reads { components: &slot.components, any_size: slot.phase.as_deref() == Some("decode") }
}

/// Refuses a box's choice its slot can't take: a model where a LoRA goes or the other way, a model of another family label than the
/// default's (Paul 11-12: by label, as the picker offers), a LoRA of another family, or one lacking what a step-distilled LoRA slot's
/// default keeps. `slots` are a function's own by parameter and its calls' by path, as [`Choice::slot`] names them. A slot with no
/// default, one that reads raw weights, and a header the Hub can't give now are the loader's to judge.
pub(crate) async fn check_choices(api: &Api, hub: &str, slots: &[(&str, &Slot)], choices: &[Choice]) -> Result<(), Error> {
    let chosen: Vec<(&Slot, &Choice)> = (choices.iter())
        .filter(|choice| choice.reference.is_some() || !choice.adapters.is_empty())
        .filter_map(|choice| slots.iter().find(|(key, _)| *key == choice.slot).map(|(_, slot)| (*slot, choice)))
        .filter(|(slot, _)| !slot.weights && slot.default.is_some())
        .collect();
    if chosen.is_empty() {
        return Ok(());
    }
    let Ok(origin) = Origin::parse(hub) else { return Ok(()) };
    let Ok(client) = reader(api, &origin) else { return Ok(()) };
    let endpoint = distribution(&client, &origin).await.ok();
    let (client, endpoint, hub) = (&client, endpoint.as_ref(), &origin);
    for (slot, choice) in chosen {
        let default = slot.default.as_deref().unwrap_or_default();
        let Some((default_card, default_facts)) = held(api, client, endpoint, hub, default).await else { continue };
        let named = &choice.slot;
        let same_family = |want: &str, reference: &str, card: &types::ModelCard, facts: &Facts| match adapts(card, facts) {
            Some(got) if !got.eq_ignore_ascii_case(want) => Err(Error::new(Kind::Validation, "model_choice_family", format!("{named} takes {want} LoRAs, but {reference} is for {got}."))),
            _ => Ok(()),
        };
        if let Some(reference) = choice.reference.as_deref()
            && let Some((card, facts)) = held(api, client, endpoint, hub, reference).await
        {
            match (default_facts.lora, facts.lora) {
                (false, true) => {
                    return Err(Error::new(Kind::Validation, "model_choice_kind", format!("{named} takes a model, but {reference} is a LoRA. Add it as a LoRA instead."))
                        .next(format!("cozy run … --lora {named}={reference}")));
                }
                (false, false) => {
                    let labelled = |card: &types::ModelCard, facts: &Facts| family(card.model.family.clone(), facts.family.as_deref()).0;
                    if let Some((want, got)) = labelled(&default_card, &default_facts).zip(labelled(&card, &facts)).filter(|(want, got)| !want.eq_ignore_ascii_case(got)) {
                        return Err(Error::new(Kind::Validation, "model_choice_family", format!("{named} takes a {want} model, but {reference} is {got}.")));
                    }
                }
                (true, false) => {
                    return Err(Error::new(Kind::Validation, "model_choice_kind", format!("{named} takes a LoRA, but {reference} is a model.")));
                }
                (true, true) => {
                    if let Some(want) = adapts(&default_card, &default_facts) {
                        same_family(&want, reference, &card, &facts)?;
                    }
                    if let Some(why) = default_facts.parts.keeps_lacking(&facts.parts, reads(slot)) {
                        return Err(Error::new(Kind::Validation, "model_choice_unloadable", format!("{named} can't load {reference}: {why}.")));
                    }
                }
            }
        }
        for adapter in &choice.adapters {
            let Some((card, facts)) = held(api, client, endpoint, hub, &adapter.reference).await else { continue };
            if !facts.lora {
                return Err(Error::new(Kind::Validation, "model_choice_kind", format!("{} is a model, not a LoRA for {named}. Choose it as the model instead.", adapter.reference))
                    .next(format!("cozy run … --model {named}={}", adapter.reference)));
            }
            if let Some(want) = adapts(&default_card, &default_facts) {
                same_family(&want, &adapter.reference, &card, &facts)?;
            }
        }
    }
    Ok(())
}

/// Each declared slot says the family and kind of its default checkpoint, as read so far: a list never waits on the Hub for them.
/// Those not read, or read more than [`NAMED_FOR`] ago, are read behind it, one read at a time, and told as `tools.changed` (cl-1010, cl-1126).
pub(crate) fn families(api: &std::sync::Arc<Api>, hub: &str, tools: &mut [Tool]) {
    static READING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let defaults: BTreeSet<String> = tools.iter().flat_map(|tool| tool.models.iter().chain(tool.model.iter())).filter_map(|model| model.default.clone()).collect();
    let Ok(origin) = Origin::parse(hub) else { return };
    let (found, unread): (HashMap<String, DefaultModel>, Vec<String>) = {
        let held = named_so_far(api).lock().expect("named lock");
        let known = |default: &String| ours(default).or_else(|| Some(held.get(&format!("{origin} {default}"))?.1.clone()));
        let found = defaults.iter().filter_map(|default| Some((default.clone(), known(default)?))).collect();
        let fresh = |default: &&String| held.get(&format!("{origin} {default}")).is_some_and(|(at, _)| at.elapsed() < NAMED_FOR);
        (found, defaults.iter().filter(|default| ours(default).is_none() && !fresh(default)).cloned().collect())
    };
    if !unread.is_empty() && !READING.swap(true, std::sync::atomic::Ordering::AcqRel) {
        let api = api.clone();
        tokio::spawn(async move {
            let read = async {
                let Ok(client) = reader(&api, &origin) else { return };
                let Ok(endpoint) = distribution(&client, &origin).await else { return };
                let (api, client, endpoint, origin) = (&api, &client, &endpoint, &origin);
                let reads = unread.into_iter().map(|default| async move {
                    let read = named(client, endpoint, origin, &default).await;
                    (default, read)
                });
                let reads: Vec<(String, Option<(DefaultModel, types::ModelCard)>)> = stream::iter(reads).buffered(READS).collect().await;
                let mut cards = Vec::new();
                let changed = {
                    let mut held = named_so_far(api).lock().expect("named lock");
                    let mut changed = false;
                    for (default, read) in reads {
                        let model = match read {
                            Some((model, card)) => {
                                cards.push(card);
                                model
                            }
                            None => DefaultModel::default(),
                        };
                        let was = held.insert(format!("{origin} {default}"), (Instant::now(), model.clone()));
                        changed |= was.is_none_or(|(_, was)| was != model);
                    }
                    changed
                };
                if !cards.is_empty() {
                    api.machines.hubs.model_tags.record_cards(origin.as_str(), &cards);
                }
                keep_families(api);
                if changed {
                    crate::events::tools_changed();
                }
            };
            let _ = tokio::time::timeout(Duration::from_secs(60), read).await;
            READING.store(false, std::sync::atomic::Ordering::Release);
        });
    }
    for tool in tools {
        for model in tool.models.iter_mut().chain(tool.model.iter_mut()) {
            let facts = model.default.as_ref().and_then(|default| found.get(default));
            model.family = facts.and_then(|facts| facts.family.clone());
            model.kind = facts.and_then(|facts| facts.kind);
        }
    }
}

/// What a header's facts say a checkpoint is: a LoRA, else a family's model, else a component.
pub(crate) fn content_kind(facts: &Facts) -> ModelContentKind {
    match (facts.lora, &facts.family) {
        (true, _) => ModelContentKind::Lora,
        (false, Some(_)) => ModelContentKind::Weights,
        (false, None) => ModelContentKind::Component,
    }
}

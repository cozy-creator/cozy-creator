//! `/v1/models`: the Hub's model catalog, and a model's family, releases and deletion as a member
//! of its org. Signed in, a search also lists the caller's own unreleased (private) models and a
//! model lists its checkpoints to its org's members.
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    path::{Path as FsPath, PathBuf},
    sync::{Arc, Mutex, atomic::{AtomicBool, Ordering}},
    time::{Duration, Instant},
};

use futures_util::{StreamExt as _, stream};

use axum::{
    Json,
    body::Bytes,
    extract::{
        Path, Query, State,
        rejection::{BytesRejection, QueryRejection},
    },
};
use ::api::hub::types;
use api::{
    config::Origin,
    error::{Error, Kind},
    calcifer::hub::{
        At, Families, FoundModel, ModelAuthor, ModelCheckpoint, ModelDeleted, ModelDetail, ModelEdit, ModelEdited,
        ModelLane, ModelRelease, ModelReleaseAsk, ModelReleased, ModelSearch, Provenance,
    },
    model_ref::{self as refs, ModelId, ModelRef},
    names::shown,
};
use serde::Deserialize;

use super::{checkpoints, origin, reader, refusal, signed_in};
use crate::api::{Api, Refusal, parse};

#[derive(Deserialize)]
pub(super) struct Search {
    hub: Option<String>,
    /// Search text, or exactly `org/name`.
    q: Option<String>,
    family: Option<String>,
    /// Tags every row has, and tags none has, comma-separated.
    tag: Option<String>,
    no_tag: Option<String>,
    /// 1–100; 20 when absent.
    limit: Option<u32>,
    #[serde(default)]
    offset: u32,
    role: Option<String>,
    #[serde(default)]
    include_expert: bool,
    include: Option<String>,
}

fn wants_expert(include_expert: bool, include: Option<&str>) -> bool {
    include_expert
        || include.is_some_and(|raw| {
            raw.split(',')
                .any(|part| part.trim().eq_ignore_ascii_case("expert"))
        })
}

/// A comma-separated list's items.
fn listed(text: Option<&str>) -> Vec<String> {
    text.unwrap_or_default().split(',').map(str::trim).filter(|t| !t.is_empty()).map(str::to_owned).collect()
}

/// A page of the Hub's search: its default most.
const PAGE: u32 = 200;
/// The most models a family's search reads for headers that say it with no label.
const READ_AT_MOST: u32 = 1000;
/// How many cards a search reads at once.
const CARDS: usize = 16;

/// `GET /v1/models`: one row per model, its card read for its newest release and lanes, all at once. Where the Hub can't be reached, the models
/// that this computer keeps the cards of.
pub(super) async fn search(
    State(api): State<Arc<Api>>,
    query: Result<Query<Search>, QueryRejection>,
) -> Result<Json<ModelSearch>, Refusal> {
    let Query(ask) = query?;
    let hub = origin(&api, ask.hub.as_deref())?;
    match search_there(&api, &hub, &ask).await {
        Err(Refusal(why)) if why.kind == Kind::Unavailable => search_kept(&api, &hub, &ask).map(Json).ok_or(Refusal(why)),
        answered => answered,
    }
}

/// `search` among what this computer keeps. None: it keeps nothing.
fn search_kept(api: &Api, hub: &Origin, ask: &Search) -> Option<ModelSearch> {
    let entries = api.machines.hubs.model_tags.entries_for_hub(hub.as_str());
    if entries.is_empty() {
        return None;
    }
    let words = ask.q.as_deref().unwrap_or_default().to_lowercase();
    let is = |wanted: &Option<String>, held: &Option<String>| {
        let wanted = wanted.as_deref().map(str::trim).filter(|wanted| !wanted.is_empty());
        wanted.is_none_or(|wanted| held.as_deref().is_some_and(|held| held.eq_ignore_ascii_case(wanted)))
    };
    let (tags, no_tags) = (listed(ask.tag.as_deref()), listed(ask.no_tag.as_deref()));
    let expert = wants_expert(ask.include_expert, ask.include.as_deref());
    let models: Vec<FoundModel> = entries.into_iter()
        .filter(|held| words.split_whitespace().all(|word| std::iter::once(&held.model).chain(&held.tags).any(|said| said.to_lowercase().contains(word))))
        .filter(|held| tags.iter().all(|tag| held.tags.contains(tag)) && !no_tags.iter().any(|tag| held.tags.contains(tag)))
        .filter(|held| is(&ask.family, &held.family) && is(&ask.role, &held.role))
        .map(|held| FoundModel {
            model_kind: held.kind(), content_kind: held.content_kind(), model: held.model, role: held.role, family: held.family, tags: held.tags, triggers: held.triggers, strength: held.strength,
            expert: held.expert.filter(|_| expert), ..Default::default()
        })
        .collect();
    let total = models.len() as i64;
    Some(ModelSearch { kept: true, ..page(models, total, ask.offset, ask.limit.unwrap_or(20).clamp(1, 100), false) })
}

async fn search_there(api: &Arc<Api>, hub: &Origin, ask: &Search) -> Result<Json<ModelSearch>, Refusal> {
    let client = reader(api, hub)?;
    let limit = ask.limit.unwrap_or(20).clamp(1, 100);
    let wanted = ask.offset.saturating_add(limit);
    let role = ask.role.as_deref().map(str::trim).filter(|role| !role.is_empty());
    if role.is_some_and(|role| !matches!(role, "model" | "lora")) {
        return Err(Refusal(Error::new(Kind::Usage, "catalog_role_invalid", "The role must be model or lora.")));
    }
    let q = ask.q.as_deref().map(str::trim).filter(|q| !q.is_empty());
    if q.is_some_and(::api::model_ref::a_source) {
        return Ok(Json(ModelSearch::default()));
    }
    let family = ask.family.as_deref().map(str::trim).filter(|family| !family.is_empty());
    let include_expert = wants_expert(ask.include_expert, ask.include.as_deref());
    // A role is the Hub's own listing, a family's by its label too: paged there, no header read (Paul 11-12).
    let upstream_paged = role.is_some();
    // One word that is org/name is that model; anything else is search text.
    let tagged = ask.tag.as_deref().is_some_and(|t| !t.trim().is_empty()) || ask.no_tag.as_deref().is_some_and(|t| !t.trim().is_empty());
    let exact = match (family, q, tagged) {
        (None, Some(one), false) if one.contains('/') && !one.contains(char::is_whitespace) => ModelId::parse(one).ok(),
        _ => None,
    };
    let (tags, no_tags) = (listed(ask.tag.as_deref()), listed(ask.no_tag.as_deref()));
    // With a family: what the Hub labels so, page by page, then the rest, whose header alone may say it (`checkpoints::said`).
    let (mut names, mut total, mut newest) = (Vec::new(), 0, None);
    if exact.is_none() {
        let mut held: BTreeSet<(String, String)> = BTreeSet::new();
        // A Hub that pages nothing (no `offset`) answers its first page again: what's new ends it.
        let mut take = |names: &mut Vec<types::ModelSummary>, models: Vec<types::ModelSummary>| {
            let before = names.len();
            names.extend(models.into_iter().filter(|m| held.insert((m.org.clone(), m.name.clone()))));
            names.len() - before
        };
        loop {
            let answer = (client.search_models_with_expert(q, family, &tags, &no_tags, limit, if family.is_none() || upstream_paged { ask.offset } else { names.len() as u32 }, role, include_expert).await).map_err(|e| refusal(hub, e))?;
            api.machines.hubs.model_tags.record_summaries(hub.as_str(), &answer.models, include_expert);
            total = answer.search.total;
            let read = take(&mut names, answer.models);
            if upstream_paged || family.is_none() || read == 0 || names.len() as u32 >= wanted || names.len() as i64 >= total {
                break;
            }
        }
        // Then every other model, the Hub's pages of them, up to READ_AT_MOST: one whose header alone says it has no label to find it by.
        if family.is_some() && !upstream_paged {
            newest = Some(names.len());
            let (mut seen, mut offset) = (BTreeSet::new(), 0);
            while offset < READ_AT_MOST {
                let answer = (client.search_models_with_expert(q, None, &tags, &no_tags, PAGE, offset, role, include_expert).await).map_err(|e| refusal(hub, e))?;
                api.machines.hubs.model_tags.record_summaries(hub.as_str(), &answer.models, include_expert);
                let fresh = answer.models.iter().filter(|m| seen.insert((m.org.clone(), m.name.clone()))).count();
                offset += answer.models.len() as u32;
                take(&mut names, answer.models);
                if fresh == 0 || offset as i64 >= answer.search.total {
                    break;
                }
            }
        }
    }
    let cards = match &exact {
        Some(model_id) => vec![client.get_model(&model_id.org, &model_id.name).await.map_err(|e| refusal(hub, e))?],
        None => {
            let reads = names.into_iter().map(|model| {
                let client = client.clone();
                async move { client.get_model(&model.org, &model.name).await }
            });
            let cards: Vec<Result<types::ModelCard, _>> = stream::iter(reads).buffered(CARDS).collect().await;
            cards.into_iter().collect::<Result<Vec<_>, _>>().map_err(|e| refusal(hub, e))?
        }
    };
    api.machines.hubs.model_tags.record_cards(hub.as_str(), &cards);
    if exact.is_some() {
        total = 1;
    }
    let mut models: Vec<FoundModel> = cards.iter().map(found).collect();
    if !include_expert {
        for row in &mut models {
            row.expert = None;
        }
    }
    // An exact model name is shown whatever its role, including a LoRA under `model ls`.
    let role = role.filter(|_| exact.is_none());
    if role.is_none() {
        checkpoints::said(api, hub, &cards, &mut models).await;
    }
    if let Some(family) = family.filter(|_| !upstream_paged) {
        let is = |row: &FoundModel| row.family.as_deref().is_some_and(|its| its.eq_ignore_ascii_case(family));
        let labelled = |card: &types::ModelCard| card.model.family.as_deref().is_some_and(|its| its.eq_ignore_ascii_case(family));
        // Of the rest, those its label doesn't already count.
        let from = newest.unwrap_or(cards.len());
        total += cards[from..].iter().zip(&models[from..]).filter(|(card, row)| is(*row) && !labelled(*card)).count() as i64;
        models.retain(is);

    }
    // What the Hub's page holds of another role, or of none it says, is left out here.
    retain_role(&mut models, role);
    if exact.is_some() { total = models.len() as i64; }
    Ok(Json(page(models, total, ask.offset, limit, (upstream_paged || family.is_none()) && exact.is_none())))
}

fn retain_role(models: &mut Vec<FoundModel>, role: Option<&str>) {
    if let Some(role) = role { models.retain(|model| model.role.as_deref() == Some(role)); }
}


fn page(models: Vec<FoundModel>, total: i64, offset: u32, limit: u32, already_paged: bool) -> ModelSearch {
    let models = if already_paged { models } else { models.into_iter().skip(offset as usize).take(limit as usize).collect() };
    let older = (total - offset as i64 - models.len() as i64).max(0);
    ModelSearch { models, total, older, kept: false }
}

#[cfg(test)]
mod pagination_tests {
    use super::*;

    #[test]
    fn catalog_preserves_recommended_strength_including_zero() {
        for strength in [None, Some(0.0), Some(0.75)] {
            let card: types::ModelCard = serde_json::from_value(serde_json::json!({
                "model": {"org": "author", "name": "adapter", "strength": strength}
            })).unwrap();
            assert_eq!(found(&card).strength, strength);
        }
    }

    /// A slot's own LoRA is filled in as those on a model are; what was given stays, and a model that is no LoRA gets none.
    #[test]
    fn every_lora_without_a_strength_is_found() {
        let lora = |strength: &str| ::api::machine::Adapter { model: "author/look".into(), strength: strength.into(), ..Default::default() };
        let slot = |strength: Option<&str>, adapters| ::api::machine::ModelChoice { model: "author/own".into(), strength: strength.map(Into::into), adapters, ..Default::default() };
        for (mut choice, found) in [
            (slot(Some(""), vec![]), vec!["author/own"]),
            (slot(Some("0"), vec![]), vec![]),
            (slot(None, vec![lora(""), lora("0.5")]), vec!["author/look"]),
        ] {
            assert_eq!(without_strength(&mut choice).map(|(_, model, _)| model.to_owned()).collect::<Vec<_>>(), found);
        }
    }

    /// A slot's own LoRA takes what the Hub last said of it. One that's here and of which nothing is known runs at 1, says so, and its card
    /// isn't asked for; a slot left at its default has no strength to fill in, and is said nothing of.
    #[tokio::test]
    async fn a_slots_own_lora_takes_its_known_strength_and_asks_for_none() {
        let hub = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        hub.set_nonblocking(true).unwrap();
        let origin = Origin::parse(&format!("http://{}", hub.local_addr().unwrap())).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let home = platform::paths::Home::under(dir.path());
        home.open().unwrap();
        let config = ::api::config::Config { hub_url: origin.clone(), ..Default::default() };
        let machines = crate::machines::Machines::start_with_resume(crate::Calcifer::open(&home.calcifer()).unwrap(), home, dir.path(), &config, false);
        let card: types::ModelCard = serde_json::from_value(serde_json::json!({
            "model": {"org": "author", "name": "known", "role": "lora", "strength": 0.6}, "releases": [], "checkpoints": []
        })).unwrap();
        machines.hubs.model_tags.record_card(origin.as_str(), &card);
        let held = ::api::machine::Model { model: "author/held".into(), ..Default::default() };
        machines.record_test_frame("local", ::api::machine::StatusFrame { models: vec![held], ..Default::default() });
        let slot = |model: &str, strength: Option<&str>| ::api::machine::ModelChoice { model: model.into(), strength: strength.map(Into::into), ..Default::default() };
        let mut models = vec![slot("author/known", Some("")), slot("author/held", Some("")), slot("author/known", Some("0")), slot("author/held", None)];
        let warnings = recommended(&machines, origin.as_str(), &mut [&mut models]).await;
        assert_eq!(models.iter().map(|slot| slot.strength.as_deref()).collect::<Vec<_>>(), [Some("0.6"), Some("1"), Some("0"), None]);
        assert!(matches!(&warnings[..], [one] if one.message.starts_with("author/held: ")), "{:?}", warnings.iter().map(|one| &one.message).collect::<Vec<_>>());
        assert!(hub.accept().is_err(), "nobody is asked");
    }

    fn rows(names: &[&str]) -> Vec<FoundModel> {
        names.iter().map(|name| FoundModel { model: (*name).into(), ..Default::default() }).collect()
    }

    #[test]
    fn changed_card_roles_cannot_leak_into_a_filtered_page() {
        let mut models = vec![
            FoundModel { model: "author/still-model".into(), role: Some("model".into()), ..Default::default() },
            FoundModel { model: "author/changed-to-lora".into(), role: Some("lora".into()), ..Default::default() },
        ];
        retain_role(&mut models, Some("model"));
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].model, "author/still-model");
    }

    #[test]
    fn hub_pages_are_not_offset_twice() {
        let page = page(rows(&["second", "third"]), 4, 1, 2, true);
        assert_eq!(page.models[0].model, "second");
        assert_eq!((page.total, page.older), (4, 1));
    }

    #[test]
    fn resolved_family_and_exact_matches_apply_offset() {
        let page = page(rows(&["first", "second", "third"]), 3, 1, 1, false);
        assert_eq!(page.models[0].model, "second");
        assert_eq!(page.older, 1);
        assert!(super::page(rows(&["exact"]), 1, 1, 20, false).models.is_empty());
    }

    #[test]
    fn canonical_kind_only_cards_and_pages_preserve_role_filters() {
        for (kind, role, other) in [("base", "model", "lora"), ("lora", "lora", "model")] {
            let model = serde_json::json!({"org": "author", "name": "weights", "kind": kind});
            let card: types::ModelCard = serde_json::from_value(serde_json::json!({"model": model})).unwrap();
            assert!(card.model.role.is_none());
            assert_eq!(canonical_role(&card.model).as_deref(), Some(role));
            let mut models = vec![found(&card)];
            retain_role(&mut models, Some(role));
            assert_eq!(models.len(), 1);
            assert_eq!(models[0].role.as_deref(), Some(role));
            retain_role(&mut models, Some(other));
            assert!(models.is_empty());
        }
        let legacy: types::ModelSummary = serde_json::from_value(serde_json::json!({"role": "model"})).unwrap();
        assert_eq!(canonical_role(&legacy).as_deref(), Some("model"));
    }
}

/// Adapt the supported catalog role filter from the canonical model kind.
fn canonical_role(model: &types::ModelSummary) -> Option<String> {
    model.kind.map(|kind| match kind {
        api::model_ref::ModelKind::Base => "model".to_owned(),
        api::model_ref::ModelKind::Lora => "lora".to_owned(),
    }).or_else(|| model.role.clone())
}

fn found(card: &types::ModelCard) -> FoundModel {
    let public = card.releases.iter().filter(|release| release.visibility == api::model_ref::ReleaseVisibility::Public);
    let release = api::release::newest_listed(public, |release| &release.version);
    let lanes = match release {
        Some(r) => r.lanes.keys().cloned().collect(),
        None => (card.checkpoints.iter().map(|c| c.lane.clone()))
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect(),
    };
    FoundModel {
        model: shown(&format!("{}/{}", card.model.org, card.model.name)),
        role: canonical_role(&card.model),
        family: card.model.family.clone().filter(|f| !f.is_empty()),
        family_from: None,
        release: release.map(|r| r.version.clone()),
        lanes,
        private: release.is_none(),
        author: card.model.author.clone().map(author),
        strength: card.model.strength,
        triggers: card.model.triggers.clone(),
        source: card.model.source.clone().filter(|s| !s.is_empty()),
        content_kind: None,
        model_kind: card.model.kind.or_else(|| card.model.role.as_deref().and_then(api::model_ref::ModelKind::from_role)),
        tags: card.model.tags.clone(),
        expert: card.model.expert.clone(),
    }
}

pub(super) fn author(author: types::ModelAuthor) -> ModelAuthor {
    ModelAuthor { org: author.org, name: author.name, parked: author.parked, reserved: author.reserved }
}

#[derive(Deserialize)]
pub(super) struct Info {
    hub: Option<String>,
    /// One release, by version.
    release: Option<String>,
    /// What this computer keeps of its card will do: its family, tags, triggers and strength, without its releases. The Hub is asked only where
    /// nothing is kept.
    #[serde(default)]
    kept: bool,
}

/// `GET /v1/models/{org}/{name}`.
pub(super) async fn info(
    State(api): State<Arc<Api>>,
    Path((org, name)): Path<(String, String)>,
    query: Result<Query<Info>, QueryRejection>,
) -> Result<Json<ModelDetail>, Refusal> {
    let Query(ask) = query?;
    let hub = origin(&api, ask.hub.as_deref())?;
    let model_id = ModelId::parse(&format!("{org}/{name}")).map_err(Refusal)?;
    // Of a person's own there's no card anywhere.
    if ask.kept && !::api::model_ref::hubs(&model_id.org, &model_id.name) {
        return Ok(Json(ModelDetail { model: model_id.to_string(), ..Default::default() }));
    }
    let held = || api.machines.hubs.model_tags.entry(hub.as_str(), &model_id);
    if ask.kept && let Some(held) = held().filter(|held| held.whole) {
        return Ok(Json(held.into()));
    }
    let named = ask.release.is_some();
    match detail(&api, &hub, &model_id, ask.release).await {
        Err(Refusal(why)) if why.kind == Kind::Unavailable && !named => {
            held().map(|held| Json(ModelDetail { kept: true, ..held.into() })).ok_or(Refusal(why))
        }
        answered => answered.map(Json),
    }
}

/// A model as its card and its header say: its releases (one, when named) and, to its members, its checkpoints.
async fn detail(api: &Api, hub: &Origin, model_id: &ModelId, release: Option<String>) -> Result<ModelDetail, Refusal> {
    let card = (reader(api, hub)?.get_model(&model_id.org, &model_id.name).await).map_err(|e| refusal(hub, e))?;
    api.machines.hubs.model_tags.record_card(hub.as_str(), &card);
    let facts = checkpoints::of_card(api, hub, &card).await;
    let role = canonical_role(&card.model);
    let (family, family_from) = checkpoints::family(card.model.family.clone(), facts.as_ref().and_then(|f| f.family.as_deref()));
    let releases: Vec<ModelRelease> = (card.releases.into_iter())
        .filter(|r| release.as_ref().is_none_or(|s| *s == r.version))
        .map(|r| ModelRelease {
            version: r.version,
            visibility: r.visibility,
            created_at: r.created_at,
            mirror: r.mirror,
            by_admin: r.by_admin,
            lanes: (r.lanes.into_iter())
                .map(|(lane, l)| ModelLane {
                    lane,
                    checkpoint: l.checkpoint,
                    bytes: l.bytes,
                    kinds: l.kinds,
                    provenance: l.provenance.map(provenance),
                })
                .collect(),
        })
        .collect();
    if let Some(release) = release.filter(|_| releases.is_empty()) {
        return Err(Refusal(
            Error::not_found("model_release_not_found", format!("There's no release {release} of {model_id}."))
                .next(format!("cozy model ls {model_id}")),
        ));
    }
    let checkpoints = (card.checkpoints.into_iter())
        .map(|c| ModelCheckpoint { checkpoint: c.id, lane: c.lane, bytes: c.bytes, releases: c.releases, created_at: c.created_at })
        .collect();
    Ok(ModelDetail {
        model: model_id.to_string(),
        role,
        family,
        family_from,
        weights_family: facts.as_ref().and_then(|f| f.family.clone()),
        content_kind: facts.as_ref().map(super::checkpoints::content_kind),
        model_kind: card.model.kind.or_else(|| card.model.role.as_deref().and_then(api::model_ref::ModelKind::from_role)),
        created_at: card.model.created_at,
        source: card.model.source.filter(|s| !s.is_empty()),
        author: card.model.author.map(author),
        triggers: card.model.triggers,
        strength: card.model.strength,
        tags: card.model.tags,
        expert: card.model.expert,
        releases,
        checkpoints,
        kept: false,
    })
}

fn provenance(p: types::ModelLaneProvenance) -> Provenance {
    Provenance {
        package: p.package,
        release: p.release,
        recipe: p.recipe,
        fingerprint: p.fingerprint,
        source: p.source,
        plan: p.plan,
    }
}

/// `PATCH /v1/models/{org}/{name}`: what its owner sets. Its family (empty or `none` clears the label, and its weights' family
/// shows), its triggers (none clears them) and its recommended strength (null clears it); an absent field is kept.
pub(super) async fn edit(
    State(api): State<Arc<Api>>,
    Path((org, name)): Path<(String, String)>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Json<ModelEdited>, Refusal> {
    let edit: ModelEdit = parse(&body?)?;
    let hub = origin(&api, edit.hub.as_deref())?;
    let model_id = ModelId::hub(&format!("{org}/{name}")).map_err(Refusal)?;
    if edit.family.is_none()
        && edit.triggers.is_none()
        && edit.strength.is_none()
        && !edit.tags_change()
        && edit.expert.is_none()
    {
        return Err(Refusal(Error::new(
            Kind::Usage,
            "model_edit_empty",
            "name what changes: family, tags, triggers, strength or expert",
        )));
    }
    let client = signed_in(&api, &hub)?;
    let mut warnings = Vec::new();
    if edit.family.is_some() || edit.tags_change() || edit.expert.is_some() {
        let family = edit.family.as_deref().map(str::trim).map(|f| (if f.eq_ignore_ascii_case("none") { "" } else { f }).to_owned());
        let update = types::ModelUpdate {
            family,
            tags: None,
            add_tags: edit.add_tags,
            remove_tags: edit.remove_tags,
            expert: edit.expert,
        };
        let answer = (client.update_model(&model_id.org, &model_id.name, &update).await).map_err(|e| refusal(&hub, e))?;
        warnings = answer.warnings;
    }
    if edit.triggers.is_some() || edit.strength.is_some() {
        let answer = (client.set_model_display(&model_id.org, &model_id.name, edit.triggers.as_deref(), edit.strength).await).map_err(|e| refusal(&hub, e))?;
        warnings.extend(answer.warnings);
    }
    Ok(Json(ModelEdited { model: detail(&api, &hub, &model_id, None).await?, warnings }))
}

/// `GET /v1/families`: the families TensorFS tells from a header, for an owner to pick from.
pub(super) async fn families() -> Json<Families> {
    Json(Families { families: tensorfs_tools::family::family_names().iter().map(|&s| s.to_owned()).collect() })
}

/// `POST /v1/models/{org}/{name}/releases`.
pub(super) async fn release(
    State(api): State<Arc<Api>>,
    Path((org, name)): Path<(String, String)>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Json<ModelReleased>, Refusal> {
    let ModelReleaseAsk { hub, version, checkpoints } = parse(&body?)?;
    let hub = origin(&api, hub.as_deref())?;
    let model_id = ModelId::hub(&format!("{org}/{name}")).map_err(Refusal)?;
    let version = refs::label("version", &version).map_err(Refusal)?;
    let checkpoints = (checkpoints.iter().map(|c| refs::checkpoint(c)).collect::<Result<Vec<_>, _>>()).map_err(Refusal)?;
    let client = signed_in(&api, &hub)?;
    let release = (client.publish_model_release(&model_id.org, &model_id.name, &version, &checkpoints).await)
        .map_err(|e| refusal(&hub, e))?;
    Ok(Json(ModelReleased {
        model: model_id.to_string(),
        version: release.version,
        created_at: release.created_at,
        lanes: release.lanes.into_iter().map(|(lane, l)| (lane, l.checkpoint)).collect(),
        warnings: release.warnings,
    }))
}

/// `POST /v1/models/{org}/{name}/releases/{version}/unpublish`.
pub(super) async fn unpublish(
    State(api): State<Arc<Api>>,
    Path((org, name, version)): Path<(String, String, String)>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Json<api::calcifer::hub::ModelUnpublished>, Refusal> {
    let ask: At = parse(&body?)?;
    let hub = origin(&api, ask.hub.as_deref())?;
    let model = ModelId::hub(&format!("{org}/{name}")).map_err(Refusal)?;
    let version = refs::label("version", &version).map_err(Refusal)?;
    let result = signed_in(&api, &hub)?.unpublish_model_release(&model.org, &model.name, &version).await.map_err(|error| refusal(&hub, error))?;
    Ok(Json(result))
}

/// `DELETE /v1/models/{org}/{name}`: the whole model.
pub(super) async fn delete(
    State(api): State<Arc<Api>>,
    Path((org, name)): Path<(String, String)>,
    query: Result<Query<At>, QueryRejection>,
) -> Result<Json<ModelDeleted>, Refusal> {
    deleted(&api, query?.0, &org, &name, None, None).await
}

/// `DELETE /v1/models/{org}/{name}/releases/{version}`: its version is never published again.
pub(super) async fn delete_release(
    State(api): State<Arc<Api>>,
    Path((org, name, version)): Path<(String, String, String)>,
    query: Result<Query<At>, QueryRejection>,
) -> Result<Json<ModelDeleted>, Refusal> {
    deleted(&api, query?.0, &org, &name, Some(version), None).await
}

/// `DELETE /v1/models/{org}/{name}/checkpoints/{checkpoint}`: a checkpoint no release names.
pub(super) async fn delete_checkpoint(
    State(api): State<Arc<Api>>,
    Path((org, name, checkpoint)): Path<(String, String, String)>,
    query: Result<Query<At>, QueryRejection>,
) -> Result<Json<ModelDeleted>, Refusal> {
    let checkpoint = refs::checkpoint(&checkpoint).map_err(Refusal)?;
    deleted(&api, query?.0, &org, &name, None, Some(checkpoint)).await
}

async fn deleted(
    api: &Api,
    at: At,
    org: &str,
    name: &str,
    release: Option<String>,
    checkpoint: Option<String>,
) -> Result<Json<ModelDeleted>, Refusal> {
    let hub = origin(api, at.hub.as_deref())?;
    let model_id = ModelId::hub(&format!("{org}/{name}")).map_err(Refusal)?;
    let client = signed_in(api, &hub)?;
    let gone = match (&release, &checkpoint) {
        (Some(version), _) => client.delete_model_release(&model_id.org, &model_id.name, version).await,
        (None, Some(id)) => client.delete_model_checkpoint(&model_id.org, &model_id.name, id).await,
        (None, None) => client.delete_model(&model_id.org, &model_id.name).await,
    };
    gone.map_err(|e| refusal(&hub, e))?;
    if release.is_none() && checkpoint.is_none() {
        api.machines.hubs.model_tags.remove(hub.as_str(), &model_id);
    }
    Ok(Json(ModelDeleted { model: model_id.to_string(), release, checkpoint }))
}

#[cfg(test)]
mod model_visibility_tests {
    use super::*;

    #[test]
    fn private_owner_history_does_not_become_the_default_public_release() {
        let card: types::ModelCard = serde_json::from_value(serde_json::json!({
            "model": {"org": "author", "name": "adapter", "kind": "lora"},
            "releases": [
                {"version": "2.0", "visibility": "private", "lanes": {}},
                {"version": "1.0", "visibility": "public", "lanes": {}}
            ],
            "checkpoints": []
        })).unwrap();
        let row = found(&card);
        assert_eq!(row.role.as_deref(), Some("lora"));
        assert_eq!(row.model_kind, Some(api::model_ref::ModelKind::Lora));
        assert_eq!(row.release.as_deref(), Some("1.0"));
        assert!(!row.private);
        let mut private = card;
        private.releases.retain(|release| release.visibility == api::model_ref::ReleaseVisibility::Private);
        let row = found(&private);
        assert!(row.private);
        assert!(row.release.is_none());
    }
}

/// How many cards are read at once for the LoRA strengths a run doesn't name.
const RECOMMENDED_CONCURRENCY: usize = 8;
/// How long each of them is waited for.
const RECOMMENDED_TIMEOUT: Duration = Duration::from_secs(5);

/// The LoRAs of a choice that were given without a strength, the slot's own model among them where that is one: source, model, and the
/// strength to fill in.
fn without_strength(choice: &mut ::api::machine::ModelChoice) -> impl Iterator<Item = (&str, &str, &mut String)> {
    let ::api::machine::ModelChoice { source, model, strength, adapters, .. } = choice;
    let (source, model): (&str, &str) = (source, model);
    let own = strength.iter_mut().map(move |strength| (source, model, strength));
    let on_it = adapters.iter_mut().filter(|a| a.retired_scale.is_none()).map(|a| (a.source.as_str(), a.model.as_str(), &mut a.strength));
    own.chain(on_it).filter(|(.., strength)| strength.is_empty())
}

/// Each LoRA in `models` given without a strength, at its recommended one, else 1: the one default for `cozy run --lora <ref>`, a box's
/// LoRAs and a warm set. It's what the Hub last said of it (`ModelTags`). Only for one it said nothing of, and that isn't on this computer,
/// is its card asked for. A source or local alias takes 1; so does one whose strength isn't known, with a warning (cl-1401).
pub(crate) async fn recommended(machines: &Arc<crate::machines::Machines>, hub: &str, models: &mut [&mut [::api::machine::ModelChoice]]) -> Vec<::api::calcifer::Warning> {
    let hubs = &machines.hubs;
    let hub = if hub.trim().is_empty() { hubs.default_origin() } else { hub.trim().to_owned() };
    // Each with the Hub model whose card says it, if it's one.
    let named = |source: &str, model: &str| (source.is_empty() && !model.starts_with("local/") && model.split('/').count() == 2).then(|| model.to_owned());
    let open: Vec<(Option<String>, &mut String)> = models.iter_mut().flat_map(|models| models.iter_mut()).flat_map(without_strength)
        .map(|(source, model, strength)| (named(source, model), strength)).collect();
    let unknown: BTreeSet<String> = open.iter().filter_map(|(model, _)| model.clone()).filter(|model| hubs.model_tags.strength_for(&hub, model).is_none()).collect();
    let here = if unknown.is_empty() { vec![] } else { machines.models_here().await };
    let read = stream::iter(unknown).map(|model| {
        let (hub, held) = (&hub, here.iter().any(|held| held.model == model));
        async move {
            let card = async {
                if held {
                    return Err("it's on this computer without it, and `cozy lora install` reads it".to_owned());
                }
                let (org, name) = model.split_once('/').expect("org/name");
                let client = hubs.reader(hub).map_err(|why| why.into_message())?;
                let card = tokio::time::timeout(RECOMMENDED_TIMEOUT, client.get_model(org, name)).await;
                card.map_err(|_| format!("timed out after {}s", RECOMMENDED_TIMEOUT.as_secs()))?.map_err(|why| why.to_string())
            };
            let read = card.await.map(|card| {
                hubs.model_tags.record_card(hub, &card);
                card.model.strength
            });
            (model, read)
        }
    });
    let read: BTreeMap<String, Result<Option<f64>, String>> = read.buffer_unordered(RECOMMENDED_CONCURRENCY).collect().await;
    for (model, unset) in open {
        let strength = model.and_then(|model| match read.get(&model) {
            Some(read) => read.clone().ok(),
            None => hubs.model_tags.strength_for(&hub, &model),
        });
        *unset = strength.flatten().and_then(|strength| refs::strength(&strength.to_string()).ok()).unwrap_or_else(|| "1".to_owned());
    }
    let unread = read.into_iter().filter_map(|(model, read)| Some((model, read.err()?)));
    unread.map(|(model, why)| ::api::calcifer::Warning {
        code: "lora_strength_defaulted".into(),
        message: format!("{model}: its recommended strength isn't known ({why}), so it runs at 1."),
    }).collect()
}

/// What the Hub says of each model that an install names is kept, beside the install.
pub(crate) fn keep_cards(machines: &Arc<crate::machines::Machines>, hub: &str, models: &[::api::machine::ModelChoice]) {
    let names: BTreeSet<String> = models.iter().filter(|choice| choice.source.is_empty() && !choice.model.starts_with("local/")).map(|choice| choice.model.clone()).collect();
    let (machines, hub) = (machines.clone(), if hub.trim().is_empty() { machines.hubs.default_origin() } else { hub.trim().to_owned() });
    tokio::spawn(async move {
        for (org, name) in names.iter().filter_map(|model| model.split_once('/')) {
            let Ok(client) = machines.hubs.reader(&hub) else { return };
            if let Ok(card) = client.get_model(org, name).await {
                machines.hubs.model_tags.record_card(&hub, &card);
            }
        }
    });
}

/// Maximum number of Hub models kept in the local catalog cache (`kept-model-catalog.json`).
const MAX_KEPT_MODELS: usize = 2048;
/// Maximum byte size read from `kept-model-catalog.json` on startup (8 MiB).
const MAX_KEPT_CATALOG_BYTES: u64 = 8 << 20;
/// Short TTL for passive background catalog refreshes (`sync_expert_catalog`).
const EXPERT_SYNC_TTL: Duration = Duration::from_secs(120);

/// Rich per-model catalog metadata cached from TensorHub summaries/cards and persisted across
/// restarts in `kept-model-catalog.json` under Calcifer's home directory.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub(crate) struct CatalogModelEntry {
    pub(crate) model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) family: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) tags: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) triggers: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) strength: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) expert: Option<api::calcifer::hub::ModelExpert>,
    /// Its triggers and strength were read too, whether it has any or not.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub(crate) whole: bool,
}

impl From<CatalogModelEntry> for ModelDetail {
    fn from(held: CatalogModelEntry) -> Self {
        Self {
            model_kind: held.kind(), content_kind: held.content_kind(), model: held.model, role: held.role, family: held.family, tags: held.tags, triggers: held.triggers, strength: held.strength, expert: held.expert,
            ..Default::default()
        }
    }
}

impl CatalogModelEntry {
    fn kind(&self) -> Option<api::model_ref::ModelKind> {
        self.role.as_deref().and_then(api::model_ref::ModelKind::from_role)
    }

    /// A LoRA is one by its card alone. Whether any other is a whole model or a part of one only its header says, which isn't kept here.
    fn content_kind(&self) -> Option<api::calcifer::hub::ModelContentKind> {
        (self.kind() == Some(api::model_ref::ModelKind::Lora)).then_some(api::calcifer::hub::ModelContentKind::Lora)
    }

    fn is_empty_metadata(&self) -> bool {
        self.role.is_none()
            && self.family.is_none()
            && self.tags.is_empty()
            && self.triggers.is_empty()
            && self.strength.is_none()
            && self.expert.is_none()
    }
}

/// Cached model catalog metadata (tags, role, family, LoRA triggers/strength, and structured
/// TensorHub `expert` knowledge) kept across restarts in `kept-model-catalog.json` under
/// Cozy's cache directory.
///
/// Reads are strictly in-memory (zero network I/O) so hot paths such as
/// `POST /v1/projects/{id}/rewrite` resolve checkpoint dialect tags and expert rules without blocking.
pub(crate) struct ModelTags {
    path: PathBuf,
    kept: Mutex<HashMap<String, CatalogModelEntry>>,
    last_sync: Mutex<HashMap<String, Instant>>,
    persist: Mutex<()>,
    /// Somebody waited for the catalog as nothing was kept.
    waited: AtomicBool,
    /// The catalog is being read beside what goes on (`catch_up`).
    reading: AtomicBool,
}

impl ModelTags {
    /// Loads previously kept model catalog entries from `cache_dir/kept-model-catalog.json`.
    pub(crate) fn load(cache_dir: &FsPath) -> Self {
        let path = cache_dir.join("kept-model-catalog.json");
        let mut kept: HashMap<String, CatalogModelEntry> = std::fs::metadata(&path)
            .ok()
            .filter(|meta| meta.is_file() && meta.len() <= MAX_KEPT_CATALOG_BYTES)
            .and_then(|_| std::fs::read(&path).ok())
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
            .unwrap_or_default();
        evict_excess(&mut kept, &BTreeSet::new());
        Self {
            path,
            kept: Mutex::new(kept),
            last_sync: Mutex::new(HashMap::new()),
            persist: Mutex::new(()),
            waited: AtomicBool::new(false),
            reading: AtomicBool::new(false),
        }
    }

    /// Records catalog metadata from one Hub model card, persisting to disk only when the cache changes.
    pub(crate) fn record_card(&self, hub: &str, card: &types::ModelCard) {
        self.record_cards(hub, std::slice::from_ref(card));
    }

    /// Records catalog metadata from a batch of Hub model cards, persisting to disk only when the cache changes.
    pub(crate) fn record_cards(&self, hub: &str, cards: &[types::ModelCard]) {
        let summaries: Vec<&types::ModelSummary> = cards.iter().map(|c| &c.model).collect();
        self.record_summary_refs(hub, &summaries, true);
    }

    /// Records catalog metadata from a batch of Hub model summaries (from `GET /v1/models`).
    /// When `include_expert` is false, any previously cached `expert`, `triggers`, and `strength`
    /// fields are preserved.
    pub(crate) fn record_summaries(
        &self,
        hub: &str,
        summaries: &[types::ModelSummary],
        include_expert: bool,
    ) {
        let refs: Vec<&types::ModelSummary> = summaries.iter().collect();
        self.record_summary_refs(hub, &refs, include_expert);
    }

    fn record_summary_refs(
        &self,
        hub: &str,
        summaries: &[&types::ModelSummary],
        include_expert: bool,
    ) {
        let mut changed = false;
        {
            let mut kept = self
                .kept
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut fresh = BTreeSet::new();
            for summary in summaries {
                let Some(key) = model_tags_key(hub, &summary.org, &summary.name) else {
                    continue;
                };
                let existing = (!include_expert).then(|| kept.get(&key)).flatten();
                match entry_from_summary(summary, existing, include_expert) {
                    None => {
                        changed |= kept.remove(&key).is_some();
                    }
                    Some(entry) => {
                        fresh.insert(key.clone());
                        if kept.get(&key) != Some(&entry) {
                            kept.insert(key, entry);
                            changed = true;
                        }
                    }
                }
            }
            if evict_excess(&mut kept, &fresh) {
                changed = true;
            }
        }
        if changed {
            self.persist();
        }
    }

    /// Evicts cached metadata for a deleted model.
    pub(crate) fn remove(&self, hub: &str, model: &ModelId) {
        let Some(key) = model_tags_key(hub, &model.org, &model.name) else {
            return;
        };
        let changed = self
            .kept
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&key)
            .is_some();
        if changed {
            self.persist();
        }
    }

    /// What's kept of `model`'s card.
    fn entry(&self, hub: &str, model: &ModelId) -> Option<CatalogModelEntry> {
        let key = model_tags_key(hub, &model.org, &model.name)?;
        self.kept.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(&key).cloned()
    }

    /// Returns cached tags for `reference` (accepting `org/name`, `org/name@release`,
    /// `org/name@sha256:...`, or `:component` suffixes) without any network I/O.
    pub(crate) fn tags_for(&self, hub: &str, reference: &str) -> Vec<String> {
        let Some(key) = reference_tags_key(hub, reference) else {
            return Vec::new();
        };
        self.kept
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)
            .map(|entry| entry.tags.clone())
            .unwrap_or_default()
    }

    /// The strength the Hub last recommended for the LoRA `model` (none set: `Some(None)`), if it said anything of it.
    fn strength_for(&self, hub: &str, model: &str) -> Option<Option<f64>> {
        let key = reference_tags_key(hub, model)?;
        self.kept.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(&key).map(|entry| entry.strength)
    }

    /// Returns cached TensorHub `expert` metadata for `reference` without any network I/O.
    pub(crate) fn expert_for(
        &self,
        hub: &str,
        reference: &str,
    ) -> Option<api::calcifer::hub::ModelExpert> {
        let key = reference_tags_key(hub, reference)?;
        self.kept
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)
            .and_then(|entry| entry.expert.clone())
    }

    /// Returns all cached catalog entries for `hub`, sorted deterministically by model name.
    pub(crate) fn entries_for_hub(&self, hub: &str) -> Vec<CatalogModelEntry> {
        let Ok(origin) = Origin::parse(hub) else {
            return Vec::new();
        };
        let prefix = format!("{origin} ");
        let mut out: Vec<CatalogModelEntry> = self
            .kept
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .filter(|(key, _)| key.starts_with(&prefix))
            .map(|(_, entry)| entry.clone())
            .collect();
        out.sort_by(|a, b| a.model.cmp(&b.model));
        out
    }

    fn synced_recently(&self, hub: &str, ttl: Duration) -> bool {
        let Ok(origin) = Origin::parse(hub) else {
            return false;
        };
        self.last_sync
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(origin.as_str())
            .is_some_and(|at| at.elapsed() < ttl)
    }

    /// Whether `hub`'s catalog was ever read as a whole here, and not only a card now and then.
    fn read_whole(&self, hub: &str) -> bool {
        Origin::parse(hub).is_ok_and(|origin| std::fs::read_to_string(self.path.with_extension("whole")).is_ok_and(|read| read == origin.as_str()))
    }

    /// `whole`: to its last page.
    fn mark_synced(&self, hub: &str, whole: bool) {
        if let Ok(origin) = Origin::parse(hub) {
            if whole {
                let _ = platform::durable::swap(&self.path.with_extension("whole"), origin.as_str().as_bytes(), 0o600);
            }
            self.last_sync
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(origin.to_string(), Instant::now());
        }
    }

    fn persist(&self) {
        let _guard = self
            .persist
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let bytes = {
            let kept = self
                .kept
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            serde_json::to_vec(&*kept).ok()
        };
        if let Some(bytes) = bytes {
            if let Some(parent) = self.path.parent() {
                let _ = platform::durable::private_dir(parent);
            }
            // Cache file is rebuildable from Hub metadata: atomic swap without blocking on fsync/sync_dir.
            let _ = platform::durable::swap(&self.path, &bytes, 0o600);
        }
    }
}

/// Bounded refresh of TensorHub's full expert catalog (`GET /v1/models?include=expert&limit=200`),
/// paging through every page (not only the first 200: `th-447`) and caching for
/// [`EXPERT_SYNC_TTL`] unless `force_refresh` is true. Sends zero prompt text to the Hub and
/// fails gracefully to cached entries when offline or when an older Hub rejects `include=expert`.
pub(crate) async fn sync_expert_catalog(api: &Api, hub: &Origin, force_refresh: bool) -> bool {
    if !force_refresh && api.machines.hubs.model_tags.synced_recently(hub.as_str(), EXPERT_SYNC_TTL) {
        return true;
    }
    let Ok(client) = reader(api, hub) else {
        return false;
    };
    const MAX_EXPERT_PAGES: u32 = 50;
    let mut all_models: Vec<types::ModelSummary> = Vec::new();
    let (mut offset, mut whole) = (0u32, true);
    for _ in 0..MAX_EXPERT_PAGES {
        let fetch = client.search_models_with_expert(None, None, &[], &[], PAGE, offset, None, true);
        match tokio::time::timeout(crate::toolbox::HUB_LATE, fetch).await {
            Ok(Ok(answer)) => {
                let page_len = answer.models.len() as u32;
                let total = answer.search.total;
                all_models.extend(answer.models);
                offset = offset.saturating_add(page_len);
                if page_len < PAGE || (total > 0 && offset as i64 >= total) {
                    break;
                }
            }
            Ok(Err(why)) => {
                tracing::debug!("expert catalog sync for {hub} (offset {offset}) fell back to cache: {why}");
                if all_models.is_empty() {
                    return false;
                }
                whole = false;
                break;
            }
            Err(_) => {
                tracing::debug!("expert catalog sync for {hub} (offset {offset}) timed out; using cached entries");
                if all_models.is_empty() {
                    return false;
                }
                whole = false;
                break;
            }
        }
    }
    api.machines.hubs.model_tags
        .record_summaries(hub.as_str(), &all_models, true);
    api.machines.hubs.model_tags.mark_synced(hub.as_str(), whole);
    true
}

/// What's kept of `hub`'s models for a choice to be made now. It's taken as it is, from whichever version it was kept by. If the catalog was
/// never read as a whole here, that goes on beside it, one read at a time, for the next choice. Only where nothing at all is kept is the Hub
/// waited for, once: a second choice goes by what's installed.
pub(crate) async fn catch_up(api: &Arc<Api>, hub: &Origin) {
    let tags = &api.machines.hubs.model_tags;
    let nothing = tags.entries_for_hub(hub.as_str()).is_empty();
    if !nothing && tags.read_whole(hub.as_str()) || tags.reading.swap(true, Ordering::AcqRel) {
        return;
    }
    let (done, read) = tokio::sync::oneshot::channel::<()>();
    let (reads, of) = (api.clone(), hub.clone());
    api.machines.spawn(async move {
        sync_expert_catalog(&reads, &of, false).await;
        reads.machines.hubs.model_tags.reading.store(false, Ordering::Release);
        drop(done);
    });
    if nothing && !tags.waited.swap(true, Ordering::AcqRel) {
        let _ = read.await;
    }
}

#[derive(Deserialize, Default)]
pub(crate) struct DiscoverAsked {
    hub: Option<String>,
    q: Option<String>,
    capability: Option<String>,
    style: Option<String>,
    kind: Option<String>,
    lineage: Option<String>,
    nsfw: Option<String>,
    limit: Option<u32>,
}

/// `GET /v1/discover`: ranks models and LoRAs locally from Calcifer's synced catalog without
/// sending prompt text to TensorHub (`th-447`, `cl-1369`). Falls back to embedded official
/// lineage guides when the Hub is unreachable and no catalog entries are cached.
pub(crate) async fn discover(
    State(api): State<Arc<Api>>,
    query: Result<Query<DiscoverAsked>, QueryRejection>,
) -> Result<Json<types::DiscoverResponse>, Refusal> {
    let Query(asked) = query?;
    let hub = origin(&api, asked.hub.as_deref())?;
    let limit = asked.limit.unwrap_or(20).clamp(1, 100);
    let synced = sync_expert_catalog(&api, &hub, false).await;
    let entries = api.machines.hubs.model_tags.entries_for_hub(hub.as_str());

    let query_text = asked
        .q
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or_default();
    let cap_norm = asked
        .capability
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase);
    let style_norm = asked
        .style
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase);
    let kind_norm = asked
        .kind
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase);
    let lineage_norm = asked
        .lineage
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|raw| {
            api::guides::find(raw)
                .map(|g| g.lineage.as_str())
                .unwrap_or(raw)
                .to_ascii_lowercase()
        });
    let nsfw_mode = asked
        .nsfw
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase);

    if !synced && entries.is_empty() {
        let tokens: Vec<String> = query_text
            .split_whitespace()
            .map(str::to_ascii_lowercase)
            .collect();
        let guides: Vec<api::guides::LineageGuide> = api::guides::all()
            .iter()
            .filter(|g| {
                if let Some(cap) = cap_norm.as_deref()
                    && !g.capabilities.iter().any(|c| c.eq_ignore_ascii_case(cap))
                {
                    return false;
                }
                if let Some(st) = style_norm.as_deref()
                    && !g.styles.iter().any(|s| s.eq_ignore_ascii_case(st))
                {
                    return false;
                }
                if let Some(lin) = lineage_norm.as_deref()
                    && !g.lineage.eq_ignore_ascii_case(lin)
                    && !g.family.eq_ignore_ascii_case(lin)
                {
                    return false;
                }
                if !tokens.is_empty() {
                    let hay = format!(
                        "{} {} {} {} {}",
                        g.lineage,
                        g.family,
                        g.summary,
                        g.capabilities.join(" "),
                        g.styles.join(" ")
                    )
                    .to_ascii_lowercase();
                    if !tokens.iter().all(|tok| hay.contains(tok)) {
                        return false;
                    }
                }
                true
            })
            .take(limit as usize)
            .cloned()
            .collect();
        return Ok(Json(types::DiscoverResponse {
            source: "offline-guides".into(),
            hub: hub.as_str().into(),
            models: Vec::new(),
            total: 0,
            limit,
            query: query_text.into(),
            guides,
        }));
    }

    let tokens: Vec<String> = query_text
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '-' && c != '_' && c != ':')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase)
        .collect();

    let mut scored: Vec<(f64, types::DiscoverModel)> = Vec::new();
    for entry in entries {
        let kind = match entry.role.as_deref() {
            Some("lora") => "lora",
            _ => "checkpoint",
        };
        if let Some(want_kind) = kind_norm.as_deref()
            && !kind.eq_ignore_ascii_case(want_kind)
        {
            continue;
        }
        let family = entry.family.clone().unwrap_or_default();
        let inferred_lineage = api::guides::infer_lineage(
            entry.family.as_deref(),
            Some(&entry.model),
            &entry.tags,
        )
        .unwrap_or_default();
        if let Some(want_lin) = lineage_norm.as_deref()
            && !inferred_lineage.eq_ignore_ascii_case(want_lin)
            && !family.eq_ignore_ascii_case(want_lin)
        {
            continue;
        }
        let guide = (!inferred_lineage.is_empty())
            .then(|| api::guides::find(&inferred_lineage))
            .flatten();
        let capabilities: Vec<String> = entry
            .expert
            .as_ref()
            .filter(|e| !e.capabilities.is_empty())
            .map(|e| e.capabilities.clone())
            .or_else(|| guide.map(|g| g.capabilities.clone()))
            .unwrap_or_default();
        let styles: Vec<String> = entry
            .expert
            .as_ref()
            .filter(|e| !e.styles.is_empty())
            .map(|e| e.styles.clone())
            .or_else(|| guide.map(|g| g.styles.clone()))
            .unwrap_or_default();
        if let Some(want_cap) = cap_norm.as_deref()
            && !capabilities.iter().any(|c| c.eq_ignore_ascii_case(want_cap))
        {
            continue;
        }
        if let Some(want_style) = style_norm.as_deref()
            && !styles.iter().any(|s| s.eq_ignore_ascii_case(want_style))
        {
            continue;
        }
        let is_nsfw = entry
            .tags
            .iter()
            .any(|t| t.eq_ignore_ascii_case("nsfw"))
            || styles
                .iter()
                .any(|s| s.to_ascii_lowercase().contains("nsfw"));
        match nsfw_mode.as_deref() {
            Some("false") if is_nsfw => continue,
            Some("only") if !is_nsfw => continue,
            _ => {}
        }

        let summary = entry
            .expert
            .as_ref()
            .and_then(|e| e.summary.clone())
            .filter(|s| !s.trim().is_empty())
            .or_else(|| guide.map(|g| g.summary.clone()))
            .unwrap_or_default();

        let mut score = 0.0f64;
        if !tokens.is_empty() {
            let model_l = entry.model.to_ascii_lowercase();
            let family_l = family.to_ascii_lowercase();
            let lin_l = inferred_lineage.to_ascii_lowercase();
            let summary_l = summary.to_ascii_lowercase();
            let tags_l: Vec<String> = entry.tags.iter().map(|t| t.to_ascii_lowercase()).collect();
            let triggers_l: Vec<String> = entry.triggers.iter().map(|t| t.to_ascii_lowercase()).collect();
            let mut matched_all = true;
            for tok in &tokens {
                let mut tok_score = 0.0f64;
                if triggers_l.iter().any(|t| t == tok) {
                    tok_score += 5.0;
                } else if triggers_l.iter().any(|t| t.contains(tok)) {
                    tok_score += 3.0;
                }
                if tags_l.iter().any(|t| t == tok) {
                    tok_score += 4.0;
                } else if tags_l.iter().any(|t| t.contains(tok)) {
                    tok_score += 2.0;
                }
                if model_l.contains(tok) {
                    tok_score += 3.0;
                }
                if family_l.contains(tok) || lin_l.contains(tok) {
                    tok_score += 2.0;
                }
                if summary_l.contains(tok) {
                    tok_score += 1.0;
                }
                if tok_score == 0.0 {
                    matched_all = false;
                    break;
                }
                score += tok_score;
            }
            if !matched_all {
                continue;
            }
        }

        let (org, name) = entry
            .model
            .split_once('/')
            .map(|(o, n)| (o.to_owned(), n.to_owned()))
            .unwrap_or_else(|| ("_".to_owned(), entry.model.clone()));
        scored.push((
            score,
            types::DiscoverModel {
                org,
                name,
                model: entry.model,
                kind: kind.to_owned(),
                family,
                lineage: inferred_lineage.to_owned(),
                summary,
                capabilities,
                styles,
                tags: entry.tags,
                triggers: entry.triggers,
                strength: entry.strength,
                score: (score > 0.0).then_some(score),
                private: false,
                expert: entry.expert,
                created_at: String::new(),
            },
        ));
    }

    scored.sort_by(|(sa, ma), (sb, mb)| {
        sb.partial_cmp(sa)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| ma.model.cmp(&mb.model))
    });
    let total = scored.len() as u32;
    let models: Vec<types::DiscoverModel> = scored
        .into_iter()
        .take(limit as usize)
        .map(|(_, m)| m)
        .collect();

    Ok(Json(types::DiscoverResponse {
        source: "tensorhub".into(),
        hub: hub.as_str().into(),
        models,
        total,
        limit,
        query: query_text.into(),
        guides: Vec::new(),
    }))
}

#[derive(Deserialize, Default)]
pub(crate) struct GuidesAsked {
    hub: Option<String>,
    lineage: Option<String>,
    family: Option<String>,
}

/// `GET /v1/guides`: serves official model lineage prompt guides through Calcifer (syncing via
/// Calcifer's Hub client when reachable, with offline fallback to embedded guides: `cl-1369`).
pub(crate) async fn guides(
    State(api): State<Arc<Api>>,
    query: Result<Query<GuidesAsked>, QueryRejection>,
) -> Result<Json<serde_json::Value>, Refusal> {
    let Query(asked) = query?;
    let hub = origin(&api, asked.hub.as_deref())?;
    let lineage = asked
        .lineage
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let family = asked
        .family
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let (registry, live) = match reader(&api, &hub) {
        Ok(client) => client.lineage_guides_or_embedded(lineage, family).await,
        Err(_) => {
            let mut guides: Vec<api::guides::LineageGuide> = api::guides::all().to_vec();
            if let Some(lin) = lineage {
                if let Some(found) = api::guides::find(lin) {
                    guides = vec![found.clone()];
                } else {
                    guides.clear();
                }
            } else if let Some(fam) = family {
                guides.retain(|g| g.family.eq_ignore_ascii_case(fam));
            }
            (
                api::guides::LineageGuideRegistry {
                    schema: api::guides::PACKAGE_GUIDES_SCHEMA.to_owned(),
                    version: api::guides::registry().version,
                    guides,
                },
                false,
            )
        }
    };
    Ok(Json(serde_json::json!({
        "schema": registry.schema,
        "version": registry.version,
        "source": if live { "tensorhub" } else { "offline-embedded" },
        "guides": registry.guides,
    })))
}

fn entry_from_summary(
    summary: &types::ModelSummary,
    existing: Option<&CatalogModelEntry>,
    include_expert: bool,
) -> Option<CatalogModelEntry> {
    let org = summary.org.trim();
    let name = summary.name.trim();
    if name.is_empty() {
        return None;
    }
    let raw = if org.is_empty() {
        name.to_owned()
    } else {
        format!("{org}/{name}")
    };
    let model = shown(&raw);
    let role = canonical_role(summary).or_else(|| existing.and_then(|e| e.role.clone()));
    let family = summary
        .family
        .clone()
        .filter(|f| !f.is_empty())
        .or_else(|| existing.and_then(|e| e.family.clone()));
    let tags = summary.tags.clone();
    let (triggers, strength, expert) = if include_expert {
        (
            summary.triggers.clone(),
            summary.strength,
            summary.expert.clone(),
        )
    } else {
        (
            if summary.triggers.is_empty() {
                existing.map_or_else(Vec::new, |e| e.triggers.clone())
            } else {
                summary.triggers.clone()
            },
            summary
                .strength
                .or_else(|| existing.and_then(|e| e.strength)),
            summary
                .expert
                .clone()
                .or_else(|| existing.and_then(|e| e.expert.clone())),
        )
    };
    let entry = CatalogModelEntry {
        model,
        role,
        family,
        tags,
        triggers,
        strength,
        expert,
        whole: include_expert || existing.is_some_and(|e| e.whole),
    };
    (!entry.is_empty_metadata()).then_some(entry)
}

/// Bounds `kept` to at most [`MAX_KEPT_MODELS`] entries, preferring to retain keys in `protect`.
fn evict_excess<V>(kept: &mut HashMap<String, V>, protect: &BTreeSet<String>) -> bool {
    if kept.len() <= MAX_KEPT_MODELS {
        return false;
    }
    let mut overflow = kept.len() - MAX_KEPT_MODELS;
    let mut removable: Vec<String> = kept
        .keys()
        .filter(|key| !protect.contains(*key))
        .cloned()
        .collect();
    removable.sort_unstable();
    for key in removable.into_iter().take(overflow) {
        kept.remove(&key);
        overflow -= 1;
    }
    if overflow > 0 {
        let mut remaining: Vec<String> = kept.keys().cloned().collect();
        remaining.sort_unstable();
        for key in remaining.into_iter().take(overflow) {
            kept.remove(&key);
        }
    }
    true
}

fn model_tags_key(hub: &str, org: &str, name: &str) -> Option<String> {
    let org = org.trim();
    let name = name.trim();
    if name.is_empty() {
        return None;
    }
    let raw = if org.is_empty() {
        name.to_owned()
    } else {
        format!("{org}/{name}")
    };
    let id = ModelId::parse(&raw).ok()?;
    let origin = Origin::parse(hub).ok()?;
    Some(format!("{origin} {id}"))
}

fn reference_tags_key(hub: &str, reference: &str) -> Option<String> {
    let (raw, _) = refs::components(reference.trim());
    let model = match ModelRef::parse(raw).ok()? {
        ModelRef::Hub { model, .. } | ModelRef::Checkpoint { model, .. } => model,
        ModelRef::Local(_) | ModelRef::Provider(_) => return None,
    };
    let origin = Origin::parse(hub).ok()?;
    Some(format!("{origin} {model}"))
}

#[cfg(test)]
mod model_tags_tests {
    use super::*;

    fn card(org: &str, name: &str, tags: &[&str]) -> types::ModelCard {
        serde_json::from_value(serde_json::json!({
            "model": {
                "org": org,
                "name": name,
                "tags": tags,
            }
        }))
        .unwrap()
    }

    #[test]
    fn model_tags_cache_persists_normalizes_refs_and_evicts() {
        let dir = tempfile::tempdir().unwrap();
        let hub = "https://tensorhub.com";
        let store = ModelTags::load(dir.path());

        store.record_cards(
            hub,
            &[
                card(
                    "crody",
                    "nova-anime-xl",
                    &["anime", "dialect-illustrious", "illustrious", "sdxl"],
                ),
                card("purplesmartai", "pony-diffusion-v6-xl", &["dialect-pony", "sdxl"]),
            ],
        );

        let reloaded = ModelTags::load(dir.path());
        let expected = vec![
            "anime".to_owned(),
            "dialect-illustrious".to_owned(),
            "illustrious".to_owned(),
            "sdxl".to_owned(),
        ];
        assert_eq!(reloaded.tags_for("https://tensorhub.com/", "crody/nova-anime-xl"), expected);
        assert_eq!(reloaded.tags_for(hub, "Crody/Nova-Anime-XL@0.1.0"), expected);
        assert_eq!(reloaded.tags_for(hub, "crody/nova-anime-xl@latest"), expected);
        assert_eq!(reloaded.tags_for(hub, "crody/nova-anime-xl:unet"), expected);
        assert_eq!(
            reloaded.tags_for(hub, &format!("crody/nova-anime-xl@sha256:{}", "a".repeat(64))),
            expected
        );
        assert!(reloaded.tags_for(hub, "local/my-checkpoint").is_empty());
        assert!(reloaded.tags_for(hub, "civitai://376130").is_empty());
        assert!(reloaded.tags_for("https://other.example", "crody/nova-anime-xl").is_empty());

        // Clearing tags on an updated card evicts stale cached tags.
        reloaded.record_card(hub, &card("crody", "nova-anime-xl", &[]));
        assert!(reloaded.tags_for(hub, "crody/nova-anime-xl").is_empty());
        assert!(ModelTags::load(dir.path()).tags_for(hub, "crody/nova-anime-xl").is_empty());

        // Deleting a model evicts its cached tags.
        let pony = ModelId::parse("purplesmartai/pony-diffusion-v6-xl").unwrap();
        reloaded.remove(hub, &pony);
        assert!(reloaded.tags_for(hub, "purplesmartai/pony-diffusion-v6-xl").is_empty());
        assert!(ModelTags::load(dir.path()).tags_for(hub, "purplesmartai/pony-diffusion-v6-xl").is_empty());
    }

    #[test]
    fn model_tags_cache_handles_corrupt_or_oversized_files_and_bounds_entries() {
        let hub = "https://tensorhub.com";

        // Corrupt JSON falls back cleanly to an empty cache.
        let corrupt_dir = tempfile::tempdir().unwrap();
        std::fs::write(corrupt_dir.path().join("kept-model-catalog.json"), b"{not valid json").unwrap();
        let store = ModelTags::load(corrupt_dir.path());
        assert!(store.tags_for(hub, "crody/nova-anime-xl").is_empty());

        // Oversized cache file exceeding MAX_KEPT_CATALOG_BYTES is ignored on load.
        let big_dir = tempfile::tempdir().unwrap();
        let oversized = vec![b' '; (MAX_KEPT_CATALOG_BYTES as usize) + 1];
        std::fs::write(big_dir.path().join("kept-model-catalog.json"), oversized).unwrap();
        let big_store = ModelTags::load(big_dir.path());
        assert!(big_store.tags_for(hub, "crody/nova-anime-xl").is_empty());

        // Bounded eviction caps entries at MAX_KEPT_MODELS while keeping newly recorded models.
        let cap_dir = tempfile::tempdir().unwrap();
        let cap_store = ModelTags::load(cap_dir.path());
        let batch: Vec<types::ModelCard> = (0..=MAX_KEPT_MODELS)
            .map(|i| card("org", &format!("m-{i:04}"), &["sdxl"]))
            .collect();
        cap_store.record_cards(hub, &batch);
        assert_eq!(cap_store.kept.lock().unwrap().len(), MAX_KEPT_MODELS);

        cap_store.record_card(hub, &card("aaa", "fresh-pony", &["dialect-pony"]));
        assert_eq!(cap_store.kept.lock().unwrap().len(), MAX_KEPT_MODELS);
        assert_eq!(cap_store.tags_for(hub, "aaa/fresh-pony"), vec!["dialect-pony".to_owned()]);
    }

    #[test]
    fn model_catalog_cache_persists_expert_metadata() {
        let dir = tempfile::tempdir().unwrap();
        let hub = "https://tensorhub.com";
        let store = ModelTags::load(dir.path());

        // Record rich expert summaries (with include_expert=true) and persist to kept-model-catalog.json.
        let expert_summary: types::ModelSummary = serde_json::from_value(serde_json::json!({
            "org": "crody",
            "name": "nova-anime-xl",
            "role": "model",
            "family": "sdxl",
            "tags": ["anime", "dialect-illustrious"],
            "expert": {
                "summary": "Crisp cel-shaded anime SDXL fine-tune",
                "capabilities": ["t2i"],
                "styles": ["anime"],
                "prompting": {
                    "dialect": "illustrious",
                    "rules": "Use Danbooru tags starting with masterpiece, best quality.",
                    "supports_negative_prompt": true,
                    "default_negative_prompt": "worst quality, low quality, blurry",
                    "avoid": ["long prose"]
                },
                "recommended": { "cfg": 6.0, "steps": 28, "megapixels": 1.0 }
            }
        }))
        .unwrap();
        let lora_summary: types::ModelSummary = serde_json::from_value(serde_json::json!({
            "org": "studio",
            "name": "ink-lines-lora",
            "kind": "lora",
            "family": "sdxl",
            "tags": ["ink"],
            "triggers": ["ink_lineart"],
            "strength": 0.75,
            "expert": {
                "summary": "Clean ink lineart LoRA",
                "styles": ["illustration"]
            }
        }))
        .unwrap();
        store.record_summaries(hub, &[expert_summary, lora_summary], true);
        assert!(dir.path().join("kept-model-catalog.json").is_file());
        // What was read of it is no whole catalog until its last page came, and is one after a restart.
        store.mark_synced(hub, false);
        assert!(!store.read_whole(hub));
        store.mark_synced(hub, true);

        // 3. Reload from disk and verify normalized lookup + entries_for_hub.
        let reloaded = ModelTags::load(dir.path());
        assert!(reloaded.read_whole(hub) && !reloaded.read_whole("https://hub.example"));
        let exp = reloaded
            .expert_for("https://tensorhub.com/", "Crody/Nova-Anime-XL@0.2.0:unet")
            .expect("expert reloaded");
        assert_eq!(
            exp.summary.as_deref(),
            Some("Crisp cel-shaded anime SDXL fine-tune")
        );
        assert_eq!(
            exp.prompting.as_ref().and_then(|p| p.dialect.as_deref()),
            Some("illustrious")
        );

        let entries = reloaded.entries_for_hub(hub);
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].model, "crody/nova-anime-xl");
        assert_eq!(entries[1].model, "studio/ink-lines-lora");
        assert_eq!(entries[1].role.as_deref(), Some("lora"));
        assert_eq!(entries[1].triggers, vec!["ink_lineart".to_owned()]);
        assert_eq!(entries[1].strength, Some(0.75));

        // 4. Non-expert search summaries MUST NOT wipe cached expert metadata.
        let lean_summary: types::ModelSummary = serde_json::from_value(serde_json::json!({
            "org": "crody",
            "name": "nova-anime-xl",
            "role": "model",
            "family": "sdxl",
            "tags": ["anime", "dialect-illustrious", "featured"]
        }))
        .unwrap();
        reloaded.record_summaries(hub, &[lean_summary], false);
        assert!(reloaded.expert_for(hub, "crody/nova-anime-xl").is_some());
        assert!(
            reloaded
                .tags_for(hub, "crody/nova-anime-xl")
                .contains(&"featured".to_owned())
        );

        // 5. `wants_expert` handles both boolean and `include=expert` query forms.
        assert!(!wants_expert(false, None));
        assert!(wants_expert(true, None));
        assert!(wants_expert(false, Some("expert")));
        assert!(wants_expert(false, Some("other, expert")));
        assert!(!wants_expert(false, Some("other")));
    }
}


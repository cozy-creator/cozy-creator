//! `/v1/models`: the Hub's model catalog, and a model's family, releases and deletion as a member
//! of its org. Signed in, a search also lists the caller's own unreleased (private) models and a
//! model lists its checkpoints to its org's members.
use std::{
    collections::{BTreeSet, HashMap},
    path::{Path as FsPath, PathBuf},
    sync::{Arc, Mutex, OnceLock},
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

/// `GET /v1/models`: one row per model, its card read for its newest release and lanes, all at once.
pub(super) async fn search(
    State(api): State<Arc<Api>>,
    query: Result<Query<Search>, QueryRejection>,
) -> Result<Json<ModelSearch>, Refusal> {
    let Query(ask) = query?;
    let hub = origin(&api, ask.hub.as_deref())?;
    let client = reader(&api, &hub)?;
    let limit = ask.limit.unwrap_or(20).clamp(1, 100);
    let wanted = ask.offset.saturating_add(limit);
    let role = ask.role.as_deref().map(str::trim).filter(|role| !role.is_empty());
    if role.is_some_and(|role| !matches!(role, "model" | "lora")) {
        return Err(Refusal(Error::new(Kind::Usage, "catalog_role_invalid", "The role must be model or lora.")));
    }
    let q = ask.q.as_deref().map(str::trim).filter(|q| !q.is_empty());
    let family = ask.family.as_deref().map(str::trim).filter(|family| !family.is_empty());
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
            let answer = (client.search_models_by_role(q, family, &tags, &no_tags, limit, if family.is_none() || upstream_paged { ask.offset } else { names.len() as u32 }, role).await).map_err(|e| refusal(&hub, e))?;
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
                let answer = (client.search_models_by_role(q, None, &tags, &no_tags, PAGE, offset, role).await).map_err(|e| refusal(&hub, e))?;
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
        Some(model_id) => vec![client.get_model(&model_id.org, &model_id.name).await.map_err(|e| refusal(&hub, e))?],
        None => {
            let reads = names.into_iter().map(|model| {
                let client = client.clone();
                async move { client.get_model(&model.org, &model.name).await }
            });
            let cards: Vec<Result<types::ModelCard, _>> = stream::iter(reads).buffered(CARDS).collect().await;
            cards.into_iter().collect::<Result<Vec<_>, _>>().map_err(|e| refusal(&hub, e))?
        }
    };
    api.model_tags.record_cards(hub.as_str(), &cards);
    if exact.is_some() {
        total = 1;
    }
    let mut models: Vec<FoundModel> = cards.iter().map(found).collect();
    // An exact model name is shown whatever its role, including a LoRA under `model ls`.
    let role = role.filter(|_| exact.is_none());
    if role.is_none() {
        checkpoints::said(&api, &hub, &cards, &mut models).await;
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
    ModelSearch { models, total, older }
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
    Ok(Json(detail(&api, &hub, &model_id, ask.release).await?))
}

/// A model as its card and its header say: its releases (one, when named) and, to its members, its checkpoints.
async fn detail(api: &Api, hub: &Origin, model_id: &ModelId, release: Option<String>) -> Result<ModelDetail, Refusal> {
    let card = (reader(api, hub)?.get_model(&model_id.org, &model_id.name).await).map_err(|e| refusal(hub, e))?;
    api.model_tags.record_card(hub.as_str(), &card);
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
        releases,
        checkpoints,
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
    if edit.family.is_none() && edit.triggers.is_none() && edit.strength.is_none() && !edit.tags_change() {
        return Err(Refusal(Error::new(Kind::Usage, "model_edit_empty", "name what changes: family, tags, triggers or strength")));
    }
    let client = signed_in(&api, &hub)?;
    let mut warnings = Vec::new();
    if edit.family.is_some() || edit.tags_change() {
        let family = edit.family.as_deref().map(str::trim).map(|f| (if f.eq_ignore_ascii_case("none") { "" } else { f }).to_owned());
        let update = types::ModelUpdate { family, tags: None, add_tags: edit.add_tags, remove_tags: edit.remove_tags };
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
    Json(Families { families: tensorfs::family::families().iter().map(|f| f.name.clone()).collect() })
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
        api.model_tags.remove(hub.as_str(), &model_id);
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

/// How long a LoRA's recommended strength, as read from its card, stands: its owner can change it.
const RECOMMENDED_FOR: Duration = Duration::from_secs(600);

static RECOMMENDED: OnceLock<Mutex<HashMap<String, (Instant, Option<f64>)>>> = OnceLock::new();

/// Each LoRA in `models` given without a strength, at its recommended one (its card's on `hub`), else 1: the one
/// default for `cozy run --lora <ref>`, a box's LoRAs and a warm set. A source, a local alias or an unread card takes 1.
pub(crate) async fn recommended(hubs: &crate::rentals::Hubs, hub: &str, models: &mut [::api::machine::ModelChoice]) {
    let hub = if hub.trim().is_empty() { hubs.default_origin() } else { hub.trim().to_owned() };
    let cache = RECOMMENDED.get_or_init(Default::default);
    for adapter in models.iter_mut().flat_map(|choice| choice.adapters.iter_mut()).filter(|a| a.scale.is_empty()) {
        let mut strength = None;
        if let (true, Some((org, name))) = (adapter.source.is_empty(), adapter.model.split_once('/'))
            && org != "local"
            && !name.contains('/')
        {
            let key = format!("{hub} {org}/{name}");
            let held = cache.lock().expect("recommended lock").get(&key).filter(|(at, _)| at.elapsed() < RECOMMENDED_FOR).map(|(_, s)| *s);
            strength = match held {
                Some(strength) => strength,
                None => match hubs.reader(&hub) {
                    Ok(client) => match client.get_model(org, name).await {
                        Ok(card) => {
                            cache.lock().expect("recommended lock").insert(key, (Instant::now(), card.model.strength));
                            card.model.strength
                        }
                        Err(why) => {
                            tracing::debug!("{org}/{name}: its recommended strength is unread: {why}");
                            None
                        }
                    },
                    Err(_) => None,
                },
            };
        }
        adapter.scale = strength.and_then(|s| refs::strength(&s.to_string()).ok()).unwrap_or_else(|| "1".to_owned());
    }
}

/// Maximum number of Hub models kept in the local tag cache (`kept-model-tags.json`).
const MAX_KEPT_MODELS: usize = 2048;
/// Maximum byte size read from `kept-model-tags.json` on startup (4 MiB).
const MAX_KEPT_TAGS_BYTES: u64 = 4 << 20;

/// Cached model discovery tags read from Hub model cards, kept across restarts in
/// `kept-model-tags.json` under Calcifer's home directory.
///
/// Reads are strictly in-memory (zero network I/O) so hot paths such as
/// `POST /v1/projects/{id}/rewrite` resolve checkpoint dialect tags without blocking.
pub(crate) struct ModelTags {
    path: PathBuf,
    kept: Mutex<HashMap<String, Vec<String>>>,
    persist: Mutex<()>,
}

impl ModelTags {
    /// Loads previously kept model tags from `calcifer_dir/kept-model-tags.json`, if present.
    pub(crate) fn load(calcifer_dir: &FsPath) -> Self {
        let path = calcifer_dir.join("kept-model-tags.json");
        let mut kept: HashMap<String, Vec<String>> = std::fs::metadata(&path)
            .ok()
            .filter(|meta| meta.is_file() && meta.len() <= MAX_KEPT_TAGS_BYTES)
            .and_then(|_| std::fs::read(&path).ok())
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
            .unwrap_or_default();
        evict_excess(&mut kept, &BTreeSet::new());
        Self {
            path,
            kept: Mutex::new(kept),
            persist: Mutex::new(()),
        }
    }

    /// Records tags from one Hub model card, persisting to disk only when the cache changes.
    pub(crate) fn record_card(&self, hub: &str, card: &types::ModelCard) {
        self.record_cards(hub, std::slice::from_ref(card));
    }

    /// Records tags from a batch of Hub model cards, persisting to disk only when the cache changes.
    pub(crate) fn record_cards(&self, hub: &str, cards: &[types::ModelCard]) {
        let mut changed = false;
        {
            let mut kept = self
                .kept
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut fresh = BTreeSet::new();
            for card in cards {
                let Some(key) = model_tags_key(hub, &card.model.org, &card.model.name) else {
                    continue;
                };
                if card.model.tags.is_empty() {
                    changed |= kept.remove(&key).is_some();
                } else {
                    fresh.insert(key.clone());
                    if kept.get(&key) != Some(&card.model.tags) {
                        kept.insert(key, card.model.tags.clone());
                        changed = true;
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

    /// Evicts cached tags for a deleted model.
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
            .cloned()
            .unwrap_or_default()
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

/// Bounds `kept` to at most [`MAX_KEPT_MODELS`] entries, preferring to retain keys in `protect`.
fn evict_excess(kept: &mut HashMap<String, Vec<String>>, protect: &BTreeSet<String>) -> bool {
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
        std::fs::write(corrupt_dir.path().join("kept-model-tags.json"), b"{not valid json").unwrap();
        let store = ModelTags::load(corrupt_dir.path());
        assert!(store.tags_for(hub, "crody/nova-anime-xl").is_empty());

        // Oversized cache file exceeding MAX_KEPT_TAGS_BYTES is ignored on load.
        let big_dir = tempfile::tempdir().unwrap();
        let oversized = vec![b' '; (MAX_KEPT_TAGS_BYTES as usize) + 1];
        std::fs::write(big_dir.path().join("kept-model-tags.json"), oversized).unwrap();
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
}


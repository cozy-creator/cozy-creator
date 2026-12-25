//! What a call needs of a machine, in plain sizes: what its Hub places it by (th-476), and what this computer's GPU is weighed
//! against (cl-1548). Its package's description names its models and their headers say how large each is, so a built-in, a published
//! and a person's own package are sized alike.
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    sync::{Arc, LazyLock, Mutex},
};

use ::api::hub::types::{self, RentalPlacementLane, RentalPlacementModel, RentalPlacementRequest};
use api::{
    choices::{holds_lora, main_slots},
    error::{Error, Kind},
    interface::Slot,
    model_ref::ModelRef,
};
use serde_json::Value;
use tensorfs::{
    format::{Component, Dtype, Header},
    precision::{Profile, is_cpu_resident_tensor},
};

use super::{headers, origin, quantize::distribution, reader, refusal};
use crate::{
    api::{Api, Refusal},
    project::Package,
};

/// What a model works in on the card beside its weights: 1.1 GiB measured of Qwen4 35B, 1.3 GiB of MiniMax H3 at 5 s.
const WORKING: u64 = 3 << 29;

/// A call to size.
pub(crate) struct Call<'a> {
    pub package: &'a Package,
    pub function: &'a str,
    /// What it is asked, which its package's rules read; none: each model it may wait for counts.
    pub request: Option<&'a Value>,
    /// The models in place of its slots' own.
    pub models: Models,
    /// Its main model's lane; empty: its machine's pick.
    pub lane: &'a str,
    /// 0: as many as its Hub picks.
    pub gpus: u32,
}

/// Models by the parameter they are for: each one's reference and lane (empty: its machine's pick).
pub(crate) type Models = BTreeMap<String, (String, String)>;

/// A call's sizes, and which of `needs.models` each of its parameters loads.
pub(crate) struct Sized {
    pub needs: RentalPlacementRequest,
    pub loads: Vec<(String, usize)>,
}

/// One checkpoint a call reads, for every slot that names it.
struct Read<'a> {
    written: String,
    lane: String,
    plain: bool,
    slots: Vec<&'a Slot>,
}

pub(crate) async fn sized(api: &Api, hub: &str, call: &Call<'_>) -> Result<Sized, Error> {
    let interface = call.package.interface();
    let callable = (interface.callables.iter().find(|callable| callable.name == call.function))
        .ok_or_else(|| Error::not_found("function_not_found", format!("{} has no function {}.", call.package.name, call.function)))?;
    let wants = crate::project::wanted(call.package, call.function, call.request).await;
    let waits = |slot: &Slot| wants.needed.iter().chain(wants.either.iter().flatten()).any(|path| *path == slot.path);
    let mut models = call.models.clone();
    if let Some(builtin) = call.package.builtin_override {
        let mut newer = vec![];
        crate::runs::apply_builtin_default_overrides(builtin, call.function, &callable.models, &mut newer);
        for choice in newer {
            if let Some(reference) = choice.reference {
                models.entry(choice.slot).or_insert((reference, String::new()));
            }
        }
    }
    let mut slots: Vec<&Slot> = callable.models.iter().filter(|slot| waits(slot)).collect();
    for called in &callable.calls {
        // Another package's rules aren't here: each model it may load counts.
        let ours = interface.callables.iter().any(|own| own.name == called.function);
        slots.extend(called.models.iter().filter(|slot| !ours || waits(slot)));
    }
    let built = slots.iter().enumerate().filter(|(_, slot)| !slot.weights && !holds_lora(&slot.param, &slot.class));
    let mains = main_slots(built.map(|(at, slot)| (at, slot.primary == Some(true), !slot.on_demand)));
    let main = mains.first().copied().unwrap_or(0);
    let mut reads: Vec<Read> = vec![];
    let mut loads = vec![];
    for (at, slot) in slots.iter().enumerate() {
        // One its Hub doesn't hold (a file, another site's) is sized as the slot's own: the same architecture.
        let given = models.get(&slot.param).filter(|(written, _)| hub_model(written)).cloned();
        let Some((written, given_lane)) = given.or_else(|| Some((slot.default.clone()?, String::new()))) else { continue };
        let own = || slot.lane.clone().unwrap_or_default();
        let lane = [(if mains.contains(&at) { call.lane } else { "" }).to_owned(), given_lane, own()].into_iter().find(|lane| !lane.is_empty()).unwrap_or_default();
        let plain = slot.weights || slot.encoded_leaves.as_deref() != Some("accept");
        let held = reads.iter().position(|read| (&read.written, &read.lane, read.plain) == (&written, &lane, plain));
        let held = held.unwrap_or_else(|| {
            reads.push(Read { written, lane, plain, slots: vec![] });
            reads.len() - 1
        });
        reads[held].slots.push(slot);
        loads.push((at, slot.param.clone(), held));
    }
    let mut sizes = futures_util::future::try_join_all(reads.iter().map(|read| lanes(api, hub, read))).await?;
    // Its main model goes first.
    let first = loads.iter().find(|(at, ..)| *at == main).map_or(0, |(.., held)| *held);
    if first > 0 {
        let moved = sizes.remove(first);
        sizes.insert(0, moved);
    }
    let place = |held: usize| match held.cmp(&first) {
        std::cmp::Ordering::Less => held + 1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => held,
    };
    Ok(Sized {
        needs: RentalPlacementRequest {
            accelerator: interface.gpu(callable),
            models: sizes,
            decode: slots.get(main).is_some_and(|slot| slot.phase.as_deref() == Some("decode")),
            degrees: callable.parallel_degrees.iter().chain(callable.calls.iter().flat_map(|called| &called.gpus)).copied().filter(|gpus| *gpus > 1).collect::<BTreeSet<_>>().into_iter().collect(),
            gpus: Some(call.gpus).filter(|gpus| *gpus > 0),
            sku: None,
        },
        loads: loads.into_iter().map(|(_, param, held)| (param, place(held))).collect(),
    })
}

/// The least memory a card needs to hold what `needs` has on it at one time: its models take turns there, each in its smallest lane.
pub(crate) fn least(needs: &RentalPlacementRequest) -> u64 {
    let encoded = |lane: &RentalPlacementLane| lane.kinds.iter().any(|kind| matches!(Dtype::parse(kind), Dtype::Other(_)));
    (needs.models.iter())
        .filter_map(|model| model.lanes.values().filter(|lane| !model.plain || !encoded(lane)).map(|lane| lane.card_bytes).min())
        .max()
        .unwrap_or(0)
}

fn hub_model(written: &str) -> bool {
    matches!(ModelRef::parse(written), Ok(ModelRef::Hub { .. } | ModelRef::Checkpoint { .. }))
}

/// What `read` is in each lane it may load.
async fn lanes(api: &Api, hub: &str, read: &Read<'_>) -> Result<RentalPlacementModel, Error> {
    let (model, release, checkpoint) = match ModelRef::parse(&read.written)? {
        ModelRef::Hub { model, release } => (model, release, None),
        ModelRef::Checkpoint { model, checkpoint } => (model, None, Some(checkpoint.to_string())),
        _ => return Err(Error::validation("model_unsized", format!("{} is on no Hub, so Cozy can't tell its size.", read.written))),
    };
    let hub = origin(api, Some(hub)).map_err(|Refusal(e)| e)?;
    let client = reader(api, &hub).map_err(|Refusal(e)| e)?;
    let card = client.get_model(&model.org, &model.name).await.map_err(|e| refusal(&hub, e).0)?;
    api.model_tags.record_card(hub.as_str(), &card);
    // A named release as its machine resolves it: its newest fix.
    let release = release.as_deref().map(|release| super::checkpoints::newest_fix(release, &card));
    let (_, held) = headers::lanes(&card, &model, release, checkpoint.as_deref(), Some(read.lane.as_str()).filter(|lane| !lane.is_empty()))?;
    // Every slot's components, and which of them are on the card together.
    let fetched: Vec<Vec<String>> = read.slots.iter().map(|slot| slot.fetched_components()).collect();
    let components: BTreeSet<String> = match fetched.iter().any(Vec::is_empty) {
        true => BTreeSet::new(),
        false => fetched.iter().flatten().cloned().collect(),
    };
    let stages: BTreeSet<Vec<String>> = (read.slots.iter().zip(&fetched))
        .flat_map(|(slot, fetched)| match slot.component_use.is_empty() {
            true => vec![fetched.clone()],
            false => {
                let uses = slot.component_use.values().map(|used| used.iter().filter(|name| fetched.contains(name)).cloned().collect());
                uses.filter(|used: &Vec<String>| !used.is_empty()).collect()
            }
        })
        .collect();
    let endpoint = tokio::sync::OnceCell::new();
    let of = |header: types::ObjectRef| {
        let (hub, client, endpoint, components, stages) = (&hub, &client, &endpoint, &components, &stages);
        async move {
            let key = (hub.to_string(), header.sha256.clone(), components.clone(), stages.clone());
            if let Some(kept) = KEPT.lock().expect("sizes lock").get(&key) {
                return Ok::<_, Error>(kept.as_ref().clone());
            }
            let endpoint = endpoint.get_or_try_init(|| async { distribution(client, hub).await.map_err(|Refusal(e)| e) }).await?;
            let size = size(&headers::header(endpoint, &header).await?, components, stages)?;
            KEPT.lock().expect("sizes lock").insert(key, Arc::new(size.clone()));
            Ok(size)
        }
    };
    let sizes = futures_util::future::try_join_all(held.iter().map(|lane| of(lane.header.clone()))).await?;
    Ok(RentalPlacementModel { plain: read.plain, lanes: held.into_iter().map(|lane| lane.lane).zip(sizes).collect() })
}

/// A header never changes, so what it says is kept: by Hub, header, the components read and those on the card together.
type Kept = HashMap<(String, String, BTreeSet<String>, BTreeSet<Vec<String>>), Arc<RentalPlacementLane>>;
static KEPT: LazyLock<Mutex<Kept>> = LazyLock::new(Mutex::default);

/// `header`'s sizes for a call that fetches `components` (none: all) and has each of `stages` on the card by itself (an empty one: all).
fn size(header: &Header, components: &BTreeSet<String>, stages: &BTreeSet<Vec<String>>) -> Result<RentalPlacementLane, Error> {
    let on_card = |component: &Component| -> u64 {
        (component.tensors.iter().filter(|tensor| !is_cpu_resident_tensor(&tensor.key)))
            .flat_map(|tensor| tensor.locations())
            .map(|(_, at)| at.length)
            .sum()
    };
    let stage = |names: &Vec<String>| -> u64 {
        (header.components().iter()).filter(|component| names.is_empty() || names.contains(&component.name)).map(on_card).sum()
    };
    let held: Vec<String> = components.iter().filter(|name| header.component(name).is_some()).cloned().collect();
    let chunks = tensorfs::fetch::wanted(header, (!held.is_empty()).then_some(held.as_slice()))
        .map_err(|why| Error::new(Kind::Unavailable, "header_invalid", format!("Cozy can't read a model's header ({}).", why.detail)))?;
    let profile = Profile::of(header);
    Ok(RentalPlacementLane {
        family: profile.family,
        kinds: profile.kinds,
        card_bytes: stages.iter().map(stage).max().unwrap_or(0) + WORKING,
        fetch_bytes: chunks.iter().map(|chunk| chunk.length).sum(),
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use tensorfs::format::{Body, ClassRef, Location, Metadata, ObjectRef, Tensor};

    use super::*;

    /// A header whose components (its name, one tensor's key and bytes) are only as large as it says.
    pub(crate) fn header(components: &[(&str, &str, u64)]) -> Header {
        let chunks = components.iter().enumerate().map(|(at, (.., bytes))| ObjectRef { sha256: format!("{at:064x}"), length: *bytes }).collect();
        let components = (components.iter().enumerate())
            .map(|(at, (name, key, bytes))| Component {
                name: (*name).into(),
                class: ClassRef::new("cozy", "1", "Net"),
                tensors: vec![Tensor {
                    key: (*key).into(),
                    dtype: Dtype::BF16,
                    shape: vec![bytes / 2],
                    body: Body::Data(Location { chunk: at as u64, offset: 0, length: *bytes }),
                }],
                ..Default::default()
            })
            .collect();
        Header::new(chunks, None, components, Metadata::new()).unwrap()
    }

    /// MiniMax H3 loads one of its two transformers for a take, then its VAE; Gemma's embedding table stays in RAM.
    #[test]
    fn a_card_needs_what_is_on_it_at_one_time() {
        let names = |names: &[&str]| names.iter().map(|name| (*name).to_owned()).collect::<Vec<_>>();
        let h3 = header(&[("transformer", "w", 21_000), ("transformer_ref", "w", 21_000), ("vae", "w", 3_000)]);
        let both = BTreeSet::from([names(&["transformer"]), names(&["transformer_ref"]), names(&["vae"])]);
        let fetched: BTreeSet<String> = names(&["transformer", "transformer_ref", "vae"]).into_iter().collect();
        let said = size(&h3, &fetched, &both).unwrap();
        assert_eq!((said.card_bytes, said.fetch_bytes), (21_000 + WORKING, 45_000));
        let take: BTreeSet<String> = names(&["transformer", "vae"]).into_iter().collect();
        assert_eq!(size(&h3, &take, &BTreeSet::from([names(&["transformer", "vae"])])).unwrap().card_bytes, 24_000 + WORKING);

        let gemma = header(&[("model", "w", 9_000), ("table", "per_layer_token_embd.weight", 5_000)]);
        let said = size(&gemma, &BTreeSet::new(), &BTreeSet::from([vec![]])).unwrap();
        assert_eq!((said.card_bytes, said.fetch_bytes), (9_000 + WORKING, 14_000));
    }
}

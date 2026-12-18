//! Rentals through their Hubs. A Hub is read to rent, end and list, to follow a booting rental
//! to its address, and to ask whether a rental that stays unreachable still exists; never per
//! run. Every rent and end is an ask recorded before it is made, under the key the Hub gets as
//! its idempotency key, so a Calcifer that stops mid-ask asks again under the same key. Only the
//! Hub's word (failed, released) ends a rental here; a rental is never replaced.
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::Duration,
};

use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use platform::paths::Home;
use api::{
    calcifer::{
        Agreed, Attempt, Ended, HubListing, HubProblem, Machine, MachineKind, MachineState, On,
        Quote, Alternative, Reason, Rental, RentalHistory, RentalRow, RentalSku, RentalSkus,
        RentalSum, Rented, Replaced, RunQuote, SubmitRun, Warning,
    },
    config,
    error::{Error, Kind, STOPPING},
    ids::RunId,
    machine as v1,
};
use api::machine::capability::MlDsa65Keypair;
use ::api::hub::{Client, types};
use sha2::{Digest as _, Sha256};
use serde::{Deserialize, Serialize};
use tracing::warn;

use crate::{
    machines::{Machines, internal, lock, not_found, pin_of, write_key},
    store::{Ask, AskKind, AskState, Endpoint, MachineRow, RunJournal, RunRow, State},
};

/// The Hubs Calcifer rents from, and what each last listed.
pub(crate) struct Hubs {
    http: reqwest::Client,
    home: Home,
    /// The configured Hub, as Calcifer loaded it.
    pub(crate) hub: config::Origin,
    /// Each Hub's last word, kept across a restart (`kept-hub-listings.json`): a machine list answers it at once, and the Hubs are listed
    /// again beside the answers (cl-1010: `cozy machine ls` waited on every Hub's listing, 1 to 15 s on Paul's laptop).
    listings: Mutex<HashMap<String, Listing>>,
    /// Whether a listing of the Hubs is going: one at a time.
    listing_now: std::sync::atomic::AtomicBool,
    /// This computer's account at each Hub and where machines read it, for runs' access.
    pub(crate) facts: Mutex<HashMap<config::Origin, crate::access::Facts>>,
}

/// A boot its Hub keeps no history for: about this long from its attempt's start to serving (cl-915).
pub(crate) const BOOT_MS: i64 = 240_000;
/// A boot past its expected time is expected to take as long again as it is overdue, and at least this.
const OVERDUE_MS: i64 = 30_000;
/// An order its Hub has had no pod for this long waits for capacity: it isn't coming by any time known.
const NO_STOCK_MS: i64 = 60_000;

/// A rental on its way, by its Hub's last word.
pub(crate) struct OnItsWay {
    /// When it should serve, on this computer's clock.
    pub ready_at_ms: i64,
    /// Its card (`RTX 4090`); empty where its Hub didn't say.
    pub card: String,
    pub gpus: u32,
}

/// What a `new` run would rent (`Machines::new_rental`).
pub(crate) struct NewRental {
    pub card: String,
    pub gpus: u32,
    /// From its order to serving: its Hub's recent boots of it, else a typical boot.
    pub boot_ms: i64,
    pub weight_bytes: u64,
}

/// A Hub's last word: its listing, and every rental read since by id.
#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
struct Listing {
    listed_at_ms: Option<i64>,
    rentals: HashMap<String, types::Rental>,
    problem: Option<HubProblem>,
    signed_out: bool,
    /// When `signed_out` was caused by the Hub refusing a specific device key, its id, so a
    /// newly enrolled ML-DSA-65 key on disk clears the stale signed-out state immediately.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    refused_key_id: Option<String>,
}

impl Hubs {
    pub(crate) fn new(home: &Home, hub: config::Origin) -> Self {
        Self {
            http: ::api::hub::http(None).expect("the webpki roots alone"),
            home: home.clone(),
            hub,
            listings: Mutex::default(),
            listing_now: std::sync::atomic::AtomicBool::new(false),
            facts: Mutex::default(),
        }
    }

    /// Each Hub's last word as state.db kept it (`hub_listings`), what a start answers until its own listing: of the Hubs in
    /// use only (the configured one and those of live rentals), as a listing keeps.
    pub(crate) fn load_listings(&self, kept: Vec<(String, String)>, rows: &[MachineRow]) {
        let in_use = self.origins(rows);
        let mut listings = lock(&self.listings);
        for (hub, listing) in kept.into_iter().filter(|(hub, _)| in_use.contains(hub)) {
            // Signed out there since (no valid ML-DSA-65 key), what it said then is no one's now.
            let keyed = config::Origin::parse(&hub)
                .is_ok_and(|origin| ::api::hub::DeviceKey::is_valid_on_disk(&origin.device_key(&self.home)));
            match serde_json::from_str::<Listing>(&listing) {
                Ok(_) if !keyed => {
                    listings.entry(hub).or_insert(Listing { signed_out: true, ..Listing::default() });
                }
                Ok(listing) => {
                    listings.entry(hub).or_insert(listing);
                }
                Err(e) => warn!(hub, "a kept Hub listing reads as nothing: {e}"),
            }
        }
    }

    /// Each Hub in use's last word, as state.db keeps it; a Hub no longer in use (one a rental that ended was asked of) is
    /// forgotten, as its word is no one's now: reported signed out, it held Rent off on the page for good.
    fn kept_listings(&self, in_use: &[String]) -> Vec<(String, String)> {
        let mut listings = lock(&self.listings);
        listings.retain(|hub, _| in_use.contains(hub));
        (listings.iter()).map(|(hub, listing)| (hub.clone(), serde_json::to_string(listing).expect("a listing serializes"))).collect()
    }

    /// This computer's Hub, as its config names it.
    pub(crate) fn default_origin(&self) -> String {
        self.hub.to_string()
    }

    /// This computer's `~/.cozy`.
    pub(crate) fn home(&self) -> &Home {
        &self.home
    }

    /// A client for public reads: signed in when this computer holds a valid device key, else anonymous.
    pub(crate) fn reader(&self, origin: &str) -> Result<Client, Error> {
        config::Origin::parse(origin)?;
        match self.client(origin) {
            Ok(client) => Ok(client),
            Err(e) if e.kind == Kind::Credential => self.anonymous(origin),
            Err(e) => Err(e),
        }
    }

    /// Whether `namespace`'s index on `hub` serves `distribution`, PEP 503 normalized: its page answers (cl-871). Asked where
    /// this computer dials the Hub, as its client does.
    pub(crate) async fn serves(&self, hub: &config::Origin, namespace: &str, distribution: &str) -> Result<bool, Error> {
        let page = format!("{}/v1/index/{namespace}/simple/{distribution}/", hub.as_str().trim_end_matches('/'));
        let unreached = |why: String| Error::new(Kind::Unavailable, "index_unreachable", format!("Cozy couldn't reach the package index at {page}: {why}."));
        let status = self.http.get(&page).send().await.map_err(|e| unreached(e.to_string()))?.status();
        match status {
            reqwest::StatusCode::NOT_FOUND => Ok(false),
            status if status.is_success() => Ok(true),
            status => Err(unreached(format!("it answered {status}"))),
        }
    }

    /// A client for what the Hub tells anyone: its catalog, its stock, its software target.
    pub(crate) fn anonymous(&self, origin: &str) -> Result<Client, Error> {
        config::Origin::parse(origin)?;
        Ok(Client::connect(origin, self.http.clone(), ::api::hub::Credential::Anonymous))
    }

    /// A client speaking as this computer's device key at the Hub.
    pub(crate) fn client(&self, origin: &str) -> Result<Client, Error> {
        Client::signed_in(&config::Origin::parse(origin)?, &self.home, self.http.clone(), || login(origin))
    }

    /// Remembers what a Hub said of one rental.
    fn seen(&self, origin: &str, rental: types::Rental) {
        lock(&self.listings)
            .entry(origin.to_owned())
            .or_default()
            .rentals
            .insert(rental.rental_id.clone(), rental);
    }

    fn rental(&self, origin: &str, id: &str) -> Option<types::Rental> {
        lock(&self.listings)
            .get(origin)
            .filter(|listing| !listing.signed_out)
            .and_then(|listing| listing.rentals.get(id).cloned())
    }

    /// Why a rental is ending, by its Hub's last word.
    pub(crate) fn closing(&self, row: &MachineRow) -> Option<String> {
        closing(&self.rental(&row.hub, row.rental_id.as_deref()?)?)
    }

    /// A rental's price an hour as its Hub last said it.
    pub(crate) fn hourly(&self, row: &MachineRow) -> Option<i64> {
        Some(hourly(&self.rental(&row.hub, row.rental_id.as_deref()?)?))
    }

    /// A rental's provider as its Hub last said it.
    pub(crate) fn provider(&self, row: &MachineRow) -> Option<String> {
        self.rental(&row.hub, row.rental_id.as_deref()?)?.provider.filter(|provider| !provider.is_empty())
    }

    /// A rental's GPUs as its Hub last said them.
    pub(crate) fn gpus(&self, row: &MachineRow) -> Option<u32> {
        let rental = self.rental(&row.hub, row.rental_id.as_deref()?)?;
        u32::try_from(rental.accelerator_count).ok()
    }

    /// A rental with no address yet, by its Hub's last word: when it should serve, its card and GPUs. None when it isn't coming by any
    /// time known: its Hub hasn't said of it yet (it's read within seconds of its order), it ended or was stopped, or its Hub has no pod
    /// for it and can't buy one now.
    pub(crate) fn on_its_way(&self, row: &MachineRow, now: i64) -> Option<OnItsWay> {
        let rental = self.rental(&row.hub, row.rental_id.as_deref()?)?;
        let ready_at_ms = ready_at(&rental, now)?;
        let gpus = u32::try_from(rental.accelerator_count).unwrap_or_default();
        Some(OnItsWay { ready_at_ms, card: rental.requested_accelerator_model.clone(), gpus })
    }

    /// Adds the Hub's word to a recorded rental: its prices and times, whether its Hub answered
    /// the last listing, and what it's said as until its Hub names its host.
    pub(crate) fn describe(&self, machine: &mut Machine, asked: Option<&Ask>) {
        let ordered = asked.and_then(|ask| RentBody::of(ask).ok()).map(|body| body.request);
        let listings = lock(&self.listings);
        let listing = listings.get(&machine.hub);
        // Signed out there, a listing kept from before says nothing of the rental now (cl-1010, #3618).
        let heard = listing.filter(|listing| !listing.signed_out);
        let rental = (machine.rental_id.as_ref()).and_then(|id| heard?.rentals.get(id));
        machine.placeholder = placeholder(machine, rental, ordered.as_ref());
        let Some(listing) = listing else {
            return;
        };
        machine.unverified = listing.problem.is_some() || listing.signed_out;
        if let Some(rental) = rental {
            machine.rental = Some(view(rental, ordered.map(|request| request.sku)));
        }
    }

    /// Clears cached `signed_out` / credential-refusal state for `origin` as soon as a new
    /// ML-DSA-65 device key is saved, so `/v1/machines` stops reporting `signed_out` immediately.
    pub(crate) fn mark_signed_in(&self, origin: &str) {
        let mut listings = lock(&self.listings);
        if let Some(listing) = listings.get_mut(origin)
            && listing.signed_out
        {
            listing.signed_out = false;
            listing.problem = None;
            listing.refused_key_id = None;
        }
    }

    /// Marks `origin` signed out immediately after local device-key erasure.
    pub(crate) fn mark_signed_out(&self, origin: &str) {
        let mut listings = lock(&self.listings);
        *listings.entry(origin.to_owned()).or_default() = Listing {
            signed_out: true,
            ..Listing::default()
        };
    }

    /// Reconciles cached `signed_out` entries against valid ML-DSA-65 device keys on disk so an
    /// out-of-band login or key replacement clears stale `signed_out` state without restarting
    /// Calcifer. Returns `true` when any Hub transitioned back to signed-in and needs a refresh.
    pub(crate) fn reconcile_disk_keys(&self) -> bool {
        let mut listings = lock(&self.listings);
        let mut cleared = false;
        for (origin, listing) in listings.iter_mut() {
            if !listing.signed_out {
                continue;
            }
            let Ok(hub) = config::Origin::parse(origin) else {
                continue;
            };
            if let ::api::hub::DeviceKeyFile::Valid(key) =
                ::api::hub::DeviceKey::inspect(&hub.device_key(&self.home))
                && listing.refused_key_id.as_deref() != Some(key.id.as_str())
            {
                listing.signed_out = false;
                listing.problem = None;
                listing.refused_key_id = None;
                cleared = true;
            }
        }
        cleared
    }

    /// Every Hub's last listing: when each answered, which did not, and which this computer is
    /// not signed in to.
    pub(crate) fn listing(&self) -> (Vec<HubListing>, Vec<HubProblem>, Vec<String>) {
        let listings = lock(&self.listings);
        let (mut hubs, mut problems, mut signed_out) = (vec![], vec![], vec![]);
        for (origin, listing) in listings.iter() {
            if let Some(at) = listing.listed_at_ms {
                hubs.push(HubListing {
                    hub: origin.clone(),
                    listed_at_ms: at,
                });
            }
            problems.extend(listing.problem.clone());
            if listing.signed_out {
                signed_out.push(origin.clone());
            }
        }
        (hubs, problems, signed_out)
    }

    /// The configured Hub and every Hub a live rental was asked of.
    fn origins(&self, rows: &[MachineRow]) -> Vec<String> {
        let mut origins = vec![self.hub.to_string()];
        for row in rows
            .iter()
            .filter(|r| r.kind == MachineKind::Rental && r.state != MachineState::Ended)
        {
            if !origins.contains(&row.hub) {
                origins.push(row.hub.clone());
            }
        }
        origins
    }
}

impl Machines {
    /// The Hub's price for renting `sku` at `hub` in `shape`, exactly as a rent would ask it.
    /// Nothing is recorded or kept.
    pub(crate) async fn quote(&self, hub: &str, sku: &str, shape: Shape) -> Result<Quote, Error> {
        let origin = config::Origin::parse(hub)?;
        let mut shape = shape;
        let (dev_mode, use_ssh) = *lock(&self.dev_ssh);
        shape.ssh_key = resolve_rental_ssh_key(shape.ssh_key, dev_mode, use_ssh, &self.user_home)?;
        let (request, ..) = request(sku, shape);
        Ok(quote_of(&self.quoted(&origin, &request).await?))
    }

    /// What `hub` has for rent now, cheapest first by its fewest GPUs.
    pub(crate) async fn rental_skus(&self, hub: &str) -> Result<RentalSkus, Error> {
        let reader = self.hubs.anonymous(hub)?;
        let mut skus = reader.list_rental_skus().await.map_err(|e| hub_refusal(hub, e))?;
        skus.retain(|sku| !sku.widths.is_empty());
        let hourly = |sku: &RentalSku| sku.widths[0].price_usd_micros_per_hour;
        skus.sort_by(|a, b| hourly(a).cmp(&hourly(b)).then_with(|| a.name.cmp(&b.name)));
        Ok(RentalSkus { rental_skus: skus })
    }

    /// `sku` as `hub`'s catalog spells it, in any case, with or without its hyphens (`RTX 4090`,
    /// `rtx4090`); as written when the catalog has no such product, for the Hub to refuse by name.
    pub(crate) async fn spelled_sku(&self, hub: &str, sku: &str) -> String {
        let plain = |text: &str| text.chars().filter(char::is_ascii_alphanumeric).collect::<String>().to_ascii_lowercase();
        let listed = match self.hubs.anonymous(hub) {
            Ok(reader) => reader.list_rental_skus().await.unwrap_or_default(),
            Err(_) => vec![],
        };
        let same = listed.into_iter().find(|listed| plain(&listed.name) == plain(sku));
        same.map_or_else(|| sku.to_owned(), |listed| listed.name)
    }

    /// An explicit ask for `gpus` of `sku` is honoured or refused, never widened to another card
    /// or count; the refusal names which absence it hit. A product the Hub cannot sell, for
    /// whatever reason, reads as out of stock.
    pub(crate) async fn admit_sku(&self, hub: &str, sku: &str, gpus: u32) -> Result<(), Error> {
        let reader = self.hubs.anonymous(hub)?;
        let status = reader.get_rental_sku_status(sku, gpus).await.map_err(|e| hub_refusal(hub, e))?;
        match status.known && status.offered {
            true => Ok(()),
            false => Err(sku_refusal(sku, gpus, &status)),
        }
    }

    /// Every rental of this account at `hub` started at or after `since_ms`, newest first, with
    /// what each cost and the sums per UTC day and in all. An operator's Hub also says what the
    /// providers billed; a renter's never does.
    pub(crate) async fn history(&self, hub: &str, since_ms: Option<i64>) -> Result<RentalHistory, Error> {
        let listing = self.hubs.client(hub)?.list_rentals("all").await.map_err(|e| hub_refusal(hub, e))?;
        let now = crate::store::now_ms();
        let instant = |at: &str| {
            ms(at).ok_or_else(|| {
                let message = format!("The Hub at {hub} sent a rental time Cozy can't read: {at:?}.");
                Error::new(Kind::Unavailable, "hub.rental_time_invalid", message)
            })
        };
        let mut rentals = vec![];
        for r in listing.rentals {
            let started_at_ms = instant(&r.created_at)?;
            if since_ms.is_some_and(|since| started_at_ms < since) {
                continue;
            }
            let ended_at_ms = r.ended_at.as_deref().map(instant).transpose()?;
            // Its host's name, as `machine ls` showed it; one never placed on a host had none (never its handle).
            let named = hub_name(&r).or_else(|| Some(r.name.clone()).filter(|name| !name.starts_with(HANDLE)));
            rentals.push(RentalRow {
                ran_s: (ended_at_ms.unwrap_or(now) - started_at_ms) / 1000,
                sku: r.sku.unwrap_or(r.requested_accelerator_model),
                gpus: u32::try_from(r.accelerator_count).unwrap_or_default(),
                rental_id: r.rental_id,
                name: named.unwrap_or_else(|| "—".into()),
                state: r.state,
                started_at_ms,
                ended_at_ms,
                spend_usd_micros: r.spend_usd_micros,
                spend_basis: r.spend_basis,
                provider_cost_basis: r.provider_cost_basis.filter(|b| !b.is_empty()),
                provider_cost_usd_micros: r.provider_cost_usd_micros,
            });
        }
        rentals.sort_by_key(|row| std::cmp::Reverse(row.started_at_ms));
        let (mut days, mut total) = (std::collections::BTreeMap::<String, RentalSum>::new(), RentalSum::default());
        for row in &rentals {
            let day = utc_day(row.started_at_ms);
            days.entry(day.clone()).or_insert_with(|| RentalSum { day: Some(day), ..RentalSum::default() }).add(row);
            total.add(row);
        }
        Ok(RentalHistory { since_ms, days: days.into_values().rev().collect(), total, rentals })
    }

    /// Rents a machine at `hub` under `key`: the same key again answers the same rental.
    pub(crate) async fn rent(
        self: &Arc<Self>,
        key: &str,
        hub: &str,
        sku: &str,
        shape: Shape,
    ) -> Result<Rented, Error> {
        let sku = self.spelled_sku(hub, sku).await;
        let (ask, fresh) = self.ask_rent(key, hub, &sku, shape, None, true).await?;
        self.rented(ask, fresh).await
    }

    /// The one rental for every job of `jobs` at `hub` (a render's, cl-1066), placed as `rental_quote` quotes it, at most the price
    /// `agreed`: what the render's ask keeps, for its walk to order once the ask is committed. Nothing is ordered here.
    pub(crate) async fn render_order(&self, hub: &str, sku: Option<&str>, jobs: &[Placing], agreed: Agreed) -> Result<RenderOrder, Error> {
        let placed = self.placed_for(hub, jobs, sku).await?;
        Ok(RenderOrder { sku: placed.sku, gpus: placed.gpus, disk_gb: placed.disk_gb, fallbacks: placed.fallbacks, agreed })
    }

    /// Render `order`'s rental under `key` (a render's walk asks it as it sends its first job: cl-1066), its machine once its Hub takes
    /// the order. The same key again joins that order; one asking another rental under it is refused (`ask_rent`). A Hub that doesn't
    /// answer is asked again and waited on: a slow Hub reads as ordering, never a refusal. The order is its render's: once `over` says
    /// the render is, it buys nothing more and what it placed is ended (`withdrawn`).
    pub(crate) async fn rent_for_render(self: &Arc<Self>, key: &str, hub: &str, order: &RenderOrder, over: Over) -> Result<String, Error> {
        lock(&self.renders).insert(key.to_owned(), over);
        let rented: Result<String, Error> = async {
            let shape = Shape { gpus: order.gpus, disk_gb: order.disk_gb, agreed: Some(order.agreed), fallbacks: order.fallbacks.clone(), ..Shape::default() };
            let (mut ask, _) = self.ask_rent(key, hub, &order.sku, shape, None, false).await?;
            while ask.state == AskState::Pending {
                let (answer, answered) = tokio::sync::oneshot::channel();
                let (me, asking) = (self.clone(), ask.clone());
                // Its loop if none asks yet, else the loop's next answer.
                self.spawn(async move {
                    let _ = me.ask_hub(&asking, Some(answer), false).await;
                });
                match answered.await {
                    Ok(Ok(row)) => return Ok(row.name),
                    Ok(Err(error)) if error.kind != Kind::Unavailable => return Err(error),
                    Ok(Err(_)) => {}
                    Err(_) => return Err(Error::new(Kind::Unavailable, STOPPING, "Cozy is stopping. Try again once it's back.")),
                }
                ask = self.store().ask(key).map_err(internal)?.ok_or_else(|| not_found(key))?;
            }
            Ok(self.rented(ask, false).await?.machine.name)
        }
        .await;
        // Settled, it has no owner to ask; a restart that finds it waiting asks again under its key.
        lock(&self.renders).remove(key);
        rented
    }

    /// Stops render order `key` if its Hub hasn't taken it: the render it was for was canceled (cl-1066).
    pub(crate) fn stop_render_order(&self, key: &str) -> Result<(), Error> {
        match self.store().ask(key).map_err(internal)? {
            Some(ask) if ask.state == AskState::Pending => self.stop_order(ask).map(drop),
            _ => Ok(()),
        }
    }

    /// An order as its asker hears it: its machine once its Hub takes it, or why not.
    async fn rented(self: &Arc<Self>, ask: Ask, fresh: bool) -> Result<Rented, Error> {
        let quote = quote_of(&RentBody::of(&ask)?.quote);
        let row = match ask.state {
            AskState::Done => {
                let name = ask.machine.as_deref().unwrap_or_default();
                let rows = self.store().machines_named(name).map_err(internal)?;
                rows.into_iter().next().ok_or_else(|| not_found(name))?
            }
            AskState::Failed => {
                return Err(Error::new(
                    Kind::Conflict,
                    "rental_refused",
                    ask.reason.unwrap_or_default(),
                )
                .next("cozy machine rent"));
            }
            // Asked apart from this call: a caller that stops waiting leaves the ask asked.
            AskState::Pending => {
                let (answer, answered) = tokio::sync::oneshot::channel();
                let me = self.clone();
                self.spawn(async move {
                    let _ = me.ask_hub(&ask, Some(answer), false).await;
                });
                answered.await.map_err(|_| {
                    Error::new(Kind::Unavailable, STOPPING, "Cozy is stopping. Try again once it's back.")
                })??
            }
        };
        Ok(Rented {
            machine: self.picture(&row)?,
            quote,
            replay: !fresh,
        })
    }

    /// Records a rent ask under `key` with the Hub's quote for its exact request, and the
    /// rental's key; an ask the key already names is answered, if it asked for the same. A rent
    /// the Hub will not quote records nothing. `joins`: an order for the same rental its Hub hasn't
    /// answered, under another key, answers it (a person's rent asked again); a run's or a render's
    /// is its own.
    async fn ask_rent(
        &self,
        key: &str,
        hub: &str,
        sku: &str,
        shape: Shape,
        run: Option<RunId>,
        joins: bool,
    ) -> Result<(Ask, bool), Error> {
        let origin = config::Origin::parse(hub)?;
        let mut shape = shape;
        let (dev_mode, use_ssh) = *lock(&self.dev_ssh);
        shape.ssh_key = resolve_rental_ssh_key(shape.ssh_key, dev_mode, use_ssh, &self.user_home)?;
        shape.image = resolve_rental_image(shape.image);
        let mut intent = serde_json::json!({"hub": origin, "sku": sku, "gpus": shape.gpus,
            "disk_gb": shape.disk_gb});
        // Its SSH key, provider and image are part of what it asks: a rent with another key or
        // image never joins or replays an order without it (one rented `--ssh` came up keyless
        // that way).
        for (field, value) in [
            ("ssh_key", &shape.ssh_key),
            ("provider", &shape.provider),
            ("image", &shape.image),
        ] {
            if let Some(value) = value {
                intent[field] = value.as_str().into();
            }
        }
        let digest = hex::encode(Sha256::digest(intent.to_string()));
        if let Some(asked) = self.store().ask(key).map_err(internal)? {
            if asked.kind != AskKind::Rent || asked.digest != digest {
                return Err(Error::new(
                    Kind::Conflict,
                    "idempotency_conflict",
                    format!("The key {key:?} was already used for a different rental."),
                ));
            }
            return Ok((asked, false));
        }
        // A rent its Hub has not answered is this computer's one order for what it asks: asking
        // again, under any key, never buys a second pod.
        if joins
            && let Some(order) = self.unanswered_order(&digest)?
        {
            return Ok((order, false));
        }
        // An ask the Hub would refuse unasked, or one this computer cannot sign, records nothing.
        if !(1..=200).contains(&key.len()) {
            let message = format!("The key {key:?} must be 1 to 200 characters.");
            return Err(Error::new(Kind::Usage, "idempotency_key_invalid", message));
        }
        let (mut request, alias, signer) = request(sku, shape);
        let quote = self.quoted(&origin, &request).await?;
        // The Hub's cap is the one price check: an order dearer than the price agreed, else this
        // quote's, rents nothing (409 rental.price_rose). It reads 0 as no cap, so 0 is sent as 1.
        let cap = request.max_usd_micros_per_hour.unwrap_or(quote.price_usd_micros_per_hour);
        request.max_usd_micros_per_hour = Some(cap.max(1));
        // Hold an in-flight guard on `alias` BEFORE writing `rental-<alias>.pem` so a concurrent
        // `list_hubs()` orphan sweep can never delete the freshly minted key before `begin_ask`
        // persists the pending ask in `state.db`.
        struct MintingKey<'a>(&'a Machines, String);
        impl Drop for MintingKey<'_> {
            fn drop(&mut self) {
                lock(&self.0.minting_rental_keys).remove(&self.1);
            }
        }
        lock(&self.minting_rental_keys).insert(alias.clone());
        let _minting = MintingKey(self, alias.clone());
        write_key(&self.home.rental_key(&alias), &signer)?;
        let project_owned = run.as_ref().is_some_and(|r| self.project_run(r)) || key.starts_with("render-");
        let ask = Ask {
            key: key.to_owned(),
            kind: AskKind::Rent,
            hub: origin.into(),
            digest,
            body: serde_json::to_vec(&RentBody { request, quote, stopped: false, project_owned }).expect("serializes"),
            machine: Some(alias.clone()),
            run,
            state: AskState::Pending,
            reason: None,
        };
        // A project's run is named in its own journal alone (cl-1066, no traces): Calcifer's row of the order keeps no run.
        let recorded = Ask { run: ask.run.clone().filter(|run| !self.project_run(run)), ..ask };
        let began = self.store().begin_ask(&recorded).map_err(|e| match e {
            crate::store::StoreError::Conflict(_) => Error::new(
                Kind::Conflict,
                "idempotency_conflict",
                format!("The key {key:?} was already used for a different rental."),
            ),
            e => internal(e),
        });
        drop(_minting);
        let (ask, fresh) = match began {
            Ok((ask, fresh)) => {
                if !fresh {
                    self.cleanup_rental_alias_key(&alias);
                }
                (ask, fresh)
            }
            Err(err) => {
                self.cleanup_rental_alias_key(&alias);
                return Err(err);
            }
        };
        Ok((ask, fresh))
    }

    /// The Hub's price for `request`; a refusal is the Hub's.
    async fn quoted(
        &self,
        origin: &config::Origin,
        request: &types::RentalRequest,
    ) -> Result<types::RentalQuote, Error> {
        let client = self.hubs.client(origin)?;
        client.quote_rental(request).await.map_err(|e| hub_refusal(origin, e))
    }

    /// Makes a recorded rent ask. The Hub's acceptance records the rental as a booting machine
    /// (no endpoint: its runs wait in the outbox) in the transaction that ends the ask; its
    /// refusal, of this computer's credential too, ends the ask and the run it was made for. A Hub
    /// that does not answer is asked again under the same key, paced, so one ask buys at most one
    /// pod (the Hub answers a key it holds with that rental); `told` hears the first answer, or
    /// that there was none. Until it stops ([`Self::withdraw`]): it buys nothing more once `cozy
    /// machine end` stopped it, the run it was made for ended, or its project was locked.
    async fn ask_hub(
        self: &Arc<Self>,
        ask: &Ask,
        mut told: Option<tokio::sync::oneshot::Sender<Result<MachineRow, Error>>>,
        resumed: bool,
    ) -> Result<MachineRow, Error> {
        let mut pause = Duration::ZERO;
        {
            let mut asking = lock(&self.asking);
            if let Some(waiting) = asking.get_mut(&ask.key) {
                // Asked again while its loop asks (a caller's retry under its key: 44499990978, cl-1311): `told` waits on the
                // loop's next answer, never a refusal of its own order. Only a caller that isn't told hears it is on order.
                waiting.extend(told);
                return Err(order_pending(ask));
            }
            asking.insert(ask.key.clone(), Vec::new());
        }
        let mut tell = |answer: &Result<MachineRow, Error>| {
            let waiting = lock(&self.asking).get_mut(&ask.key).map(std::mem::take).unwrap_or_default();
            for told in told.take().into_iter().chain(waiting) {
                let _ = told.send(answer.clone());
            }
        };
        let _asking = Asking(self, &ask.key);
        if resumed {
            // On restart (cl-1367), check the account's live rentals for this order's alias BEFORE
            // buying: follow a pod the Hub already placed, and if none exists and no unlocked
            // project claimed the order, forget it without buying anything.
            let alias = ask.machine.clone().unwrap_or_default();
            let mut check_pause = Duration::ZERO;
            loop {
                if self.withdrawn(ask)? {
                    let stopped = self.withdraw(ask).await;
                    tell(&stopped);
                    return stopped;
                }
                if alias.is_empty() {
                    break;
                }
                let listed = match self.hubs.client(&ask.hub) {
                    Ok(client) => client.list_rentals("live").await.map_err(|e| hub_refusal(&ask.hub, e)),
                    Err(e) => Err(e),
                };
                match listed {
                    Ok(listing) => {
                        if let Some(rental) = listing.rentals.into_iter().find(|r| r.name == alias) {
                            return self.settle_placed_rental(ask, rental, &mut tell).await;
                        }
                        if is_project_order(ask) && self.ask_run(ask).is_none() && !lock(&self.renders).contains_key(&ask.key) {
                            // Unclaimed project order (e.g. locked vault or vanished run) with no live pod:
                            // forget it without buying so unlocking later can re-order under the same key.
                            let _ = self.store().delete_ask(&ask.key);
                            self.cleanup_rental_alias_key(&alias);
                            self.calcifer.machine_changed();
                            let forgotten = Err(Error::new(Kind::Conflict, "rental_stopped", STOPPED));
                            tell(&forgotten);
                            return forgotten;
                        }
                        break;
                    }
                    Err(e) if e.kind != Kind::Unavailable => {
                        if is_project_order(ask) && self.ask_run(ask).is_none() && !lock(&self.renders).contains_key(&ask.key) {
                            let _ = self.store().delete_ask(&ask.key);
                            self.cleanup_rental_alias_key(&alias);
                            self.calcifer.machine_changed();
                            let refused = Err(e);
                            tell(&refused);
                            return refused;
                        }
                        break;
                    }
                    Err(e) => {
                        warn!(ask = ask.key, "checking resumed order on {}: {e}", ask.hub);
                        lock(&self.unanswered).insert(ask.key.clone(), e.message.clone());
                        self.calcifer.machine_changed();
                        check_pause = e.wait_or((check_pause * 2).clamp(Duration::from_secs(2), Duration::from_secs(60)));
                        tell(&Err(e));
                        tokio::select! {
                            () = tokio::time::sleep(check_pause) => {}
                            () = self.end_waits.notified() => {}
                        }
                    }
                }
            }
        }
        loop {
            if self.withdrawn(ask)? {
                let stopped = self.withdraw(ask).await;
                tell(&stopped);
                return stopped;
            }
            match self.ask_once(ask).await {
                Err(error) if error.kind != Kind::Unavailable => {
                    let reason = said(&error);
                    self.store()
                        .settle_ask(&ask.key, Err(&reason))
                        .map_err(internal)?;
                    if let Some(alias) = ask.machine.as_deref() {
                        self.cleanup_rental_alias_key(alias);
                    }
                    let run = self.ask_run(ask);
                    self.unclaim_run_order(&ask.key);
                    if let Some(run) = &run {
                        let reason = Reason {
                            code: "rental_refused".into(),
                            message: reason,
                            next: error.next.clone(),
                            ..Default::default()
                        };
                        self.calcifer.fail(run, reason).map_err(internal)?;
                    }
                    let refused = Err(error);
                    tell(&refused);
                    return refused;
                }
                Err(e) => {
                    warn!(ask = ask.key, "asking {} again: {e}", ask.hub);
                    lock(&self.unanswered).insert(ask.key.clone(), e.message.clone());
                    self.calcifer.machine_changed();
                    let name = ask.machine.as_deref().unwrap_or(&ask.key);
                    pause = e.wait_or((pause * 2).clamp(Duration::from_secs(2), Duration::from_secs(60)));
                    tell(&Err(e.remedy(format!(
                        "Cozy keeps asking with the same key, so it rents one machine at most. It shows as {name}; end it to cancel the order."
                    )).next(format!("cozy machine end {name}"))));
                    tokio::select! {
                        () = tokio::time::sleep(pause) => {}
                        () = self.end_waits.notified() => {}
                    }
                }
                Ok(rental) => {
                    return self.settle_placed_rental(ask, rental, &mut tell).await;
                }
            }
        }
    }

    async fn settle_placed_rental(
        self: &Arc<Self>,
        ask: &Ask,
        rental: types::Rental,
        tell: &mut impl FnMut(&Result<MachineRow, Error>),
    ) -> Result<MachineRow, Error> {
        let alias = ask.machine.clone().unwrap_or_default();
        // Asked under its alias; the boot follower takes the Hub's name for it.
        let row = MachineRow {
            name: alias.clone(),
            kind: MachineKind::Rental,
            trust: crate::store::Trust::Own,
            hub: ask.hub.clone(),
            rental_id: Some(rental.rental_id.clone()),
            endpoint: None,
            key: self.home.rental_key(&alias),
            state: MachineState::Booting,
            served: false,
            reason: None,
            tier: None,
        };
        // An order stopped while this answer was on its way is released.
        if self.withdrawn(ask)? {
            let id = rental.rental_id.clone();
            self.hubs.seen(&ask.hub, rental);
            self.calcifer.put_machine(&row).map_err(internal)?;
            self.store()
                .settle_ask(&ask.key, Err(STOPPED_ENDED_POD))
                .map_err(internal)?;
            self.ask_end(&end_key(&id), &row.hub, &id, Some(row.name.clone()), EndBody::default())?;
            let run = self.ask_run(ask);
            self.unclaim_run_order(&ask.key);
            if let Some(run) = &run {
                let reason = Reason {
                    code: "rental_refused".into(),
                    message: STOPPED_ENDED_POD.into(),
                    ..Default::default()
                };
                self.calcifer.fail(run, reason).map_err(internal)?;
            }
            let refused = Err(Error::new(Kind::Conflict, "rental_stopped", STOPPED_ENDED_POD).next("cozy machine rent"));
            tell(&refused);
            return refused;
        }
        self.hubs.seen(&ask.hub, rental);
        self.store()
            .settle_ask(&ask.key, Ok(Some(&row)))
            .map_err(internal)?;
        self.calcifer.machine_changed();
        let run = self.ask_run(ask);
        self.unclaim_run_order(&ask.key);
        if let Some(run) = &run {
            self.calcifer.place(run, &row.name).map_err(internal)?;
        }
        self.follow_boot(row.clone());
        self.placing.notify_one();
        // A dev home's RC `cozy` is fetched while it boots (cl-1201).
        self.rc_ready.notify_one();
        tell(&Ok(row.clone()));
        Ok(row)
    }

    /// The in-memory order key for a project run (cl-1066, cl-1367): deterministic digest of its id.
    pub(crate) fn project_run_order_key(run: &RunId) -> String {
        format!("run-{}", &hex::encode(Sha256::digest(format!("cozy rent\0{}", run)))[..40])
    }

    /// Associates a pending rental order key with its project run in memory only (no trace in state.db).
    pub(crate) fn claim_run_order(&self, key: &str, run: &RunId) {
        lock(&self.claims).insert(key.to_owned(), run.clone());
    }

    /// The project run that claimed `key` in this Calcifer process, if any.
    pub(crate) fn claimed_run(&self, key: &str) -> Option<RunId> {
        lock(&self.claims).get(key).cloned()
    }

    /// Releases an in-memory order claim once its ask settles.
    pub(crate) fn unclaim_run_order(&self, key: &str) {
        lock(&self.claims).remove(key);
    }

    /// The run owning `ask`, either stored on the ask (standalone) or claimed in memory (project run).
    fn ask_run(&self, ask: &Ask) -> Option<RunId> {
        ask.run.clone().or_else(|| self.claimed_run(&ask.key))
    }

    /// Whether `run` is a project's: its journal is its project's, not Calcifer's own.
    fn project_run(&self, run: &RunId) -> bool {
        matches!(self.calcifer.run_store(run.as_str()), Ok(crate::store::RunStore::Project(_)))
    }

    /// Whether `ask` is to buy nothing more: stopped by `cozy machine end`, or its run has ended.
    /// Cl-1375: `ORDER_OPEN_FOR` (1 h wall-clock order abort) is deleted; `withdrawn()` is the signal.
    fn withdrawn(&self, ask: &Ask) -> Result<bool, Error> {
        let stopped = (self.store().ask(&ask.key).map_err(internal)?)
            .is_none_or(|now| RentBody::of(&now).is_ok_and(|body| body.stopped));
        // A project's run is read from its project's journal (cl-1066, cl-1367): claimed in memory so cancel withdraws after restart.
        // One whose project isn't open now is not over: the rental it agreed to comes, and idles out unused.
        let run_over = match self.ask_run(ask) {
            Some(run) => match self.calcifer.run_store(run.as_str()) {
                Ok(store) => store.run(run.as_str()).map_err(internal)?.is_none_or(|row| row.state == State::Settled),
                Err(_) => false,
            },
            None => false,
        };
        // A render's, by its walk here alone (cl-1066); one whose project isn't open now is not over, as a project's run.
        let over = lock(&self.renders).get(&ask.key).cloned();
        Ok(stopped || run_over || over.is_some_and(|over| over()))
    }

    /// Settles a withdrawn ask once its Hub answers: what an unanswered attempt may have placed is
    /// in its listing under the name it was asked with, and is ended.
    async fn withdraw(self: &Arc<Self>, ask: &Ask) -> Result<MachineRow, Error> {
        let name = ask.machine.clone().unwrap_or_default();
        let mut pause = Duration::ZERO;
        let mut ended_pod = false;
        loop {
            let listed = match self.hubs.client(&ask.hub) {
                Ok(client) => client.list_rentals("live").await.map_err(|e| hub_refusal(&ask.hub, e)),
                Err(e) => Err(e),
            };
            match listed {
                Ok(listing) => {
                    for rental in listing.rentals.iter().filter(|rental| rental.name == name) {
                        warn!(ask = ask.key, rental = rental.rental_id, "the stopped order was placed: ending it");
                        self.ask_end(&end_key(&rental.rental_id), &ask.hub, &rental.rental_id, None, EndBody::default())?;
                        ended_pod = true;
                    }
                    break;
                }
                // Refused, it cannot be read: what it placed shows in `machine ls` once it can.
                Err(e) if e.kind != Kind::Unavailable => {
                    warn!(ask = ask.key, "reading what the stopped order placed: {e}");
                    break;
                }
                Err(e) => warn!(ask = ask.key, "reading what the stopped order placed: {e}"),
            }
            pause = (pause * 2).clamp(Duration::from_secs(2), Duration::from_secs(60));
            tokio::time::sleep(pause).await;
        }
        let message = if ended_pod { STOPPED_ENDED_POD } else { STOPPED };
        self.store().settle_ask(&ask.key, Err(message)).map_err(internal)?;
        if let Some(alias) = ask.machine.as_deref() {
            self.cleanup_rental_alias_key(alias);
        }
        let run = self.ask_run(ask);
        self.unclaim_run_order(&ask.key);
        if let Some(run) = &run {
            let reason = Reason { code: "rental_stopped".into(), message: message.into(), ..Default::default() };
            self.calcifer.fail(run, reason).map_err(internal)?;
        }
        self.calcifer.machine_changed();
        Err(Error::new(Kind::Conflict, "rental_stopped", message))
    }

    /// The orders being placed: rent asks no machine records yet, each a booting machine under
    /// the name it was asked with. Nothing bills for one the Hub has not taken.
    pub(crate) fn orders(&self) -> Result<Vec<Machine>, Error> {
        let asks = self.store().pending_asks().map_err(internal)?;
        Ok(asks.iter().filter(|ask| ask.kind == AskKind::Rent).map(|ask| self.order(ask)).collect())
    }

    /// One order as `cozy machine ls` lists it.
    pub(crate) fn order(&self, ask: &Ask) -> Machine {
        let row = MachineRow {
            name: ask.machine.clone().unwrap_or_else(|| ask.key.clone()),
            kind: MachineKind::Rental,
            trust: crate::store::Trust::Own,
            hub: ask.hub.clone(),
            rental_id: None,
            endpoint: None,
            key: Default::default(),
            state: MachineState::Booting,
            served: false,
            reason: None,
            tier: None,
        };
        let mut machine = Machine::from(&row);
        machine.placeholder = placeholder(&machine, None, RentBody::of(ask).ok().map(|body| body.request).as_ref());
        match RentBody::of(ask).is_ok_and(|body| body.stopped) {
            true => {
                machine.state = MachineState::Ending;
                machine.ending = Some(format!("waiting for {} to answer, then ending whatever the order rented", ask.hub));
            }
            false => {
                machine.boot = Some(match lock(&self.unanswered).get(&ask.key) {
                    Some(why) => format!("ordering, still waiting for the Hub: {why}"),
                    None => "ordering".into(),
                });
            }
        }
        machine
    }

    /// The order that goes by `text`, the name it was asked with.
    pub(crate) fn order_named(&self, text: &str) -> Result<Option<Ask>, Error> {
        let asks = self.store().pending_asks().map_err(internal)?;
        Ok(asks.into_iter().find(|ask| ask.kind == AskKind::Rent && ask.machine.as_deref().is_some_and(|name| name.eq_ignore_ascii_case(text))))
    }

    /// Stops an order: it buys nothing more, and its loop ends what it may have placed.
    pub(crate) fn stop_order(&self, mut ask: Ask) -> Result<Ended, Error> {
        let mut body = RentBody::of(&ask)?;
        body.stopped = true;
        ask.body = serde_json::to_vec(&body).expect("serializes");
        self.store().rewrite_ask(&ask.key, &ask.body).map_err(internal)?;
        self.end_waits.notify_waiters();
        self.calcifer.machine_changed();
        Ok(Ended { machine: self.order(&ask), changed: true, abandoned: vec![] })
    }

    /// The renter's order for `digest` that its Hub has not answered, if there is one.
    fn unanswered_order(&self, digest: &str) -> Result<Option<Ask>, Error> {
        let asks = self.store().pending_asks().map_err(internal)?;
        let unanswered = lock(&self.unanswered);
        Ok(asks.into_iter().find(|ask| {
            ask.kind == AskKind::Rent
                && ask.run.is_none()
                && !is_project_order(ask)
                && !lock(&self.claims).contains_key(&ask.key)
                && !lock(&self.renders).contains_key(&ask.key)
                && ask.digest == digest
                && unanswered.contains_key(&ask.key)
                && !RentBody::of(ask).is_ok_and(|body| body.stopped)
        }))
    }

    async fn ask_once(&self, ask: &Ask) -> Result<types::Rental, Error> {
        let client = self.hubs.client(&ask.hub)?;
        let request = RentBody::of(ask)?.request;
        client.create_rental(&ask.key, &request).await.map_err(|e| hub_refusal(&ask.hub, e))
    }

    /// Rents a machine for an unplaced run (`--on new[:<sku>]`) under a key the run names, so a
    /// Calcifer that stops mid-ask asks again for the same rental. Unless the run names both the
    /// product and its GPUs, the Hub places it (on the named product): the cheapest per run of the
    /// machines fast enough, named on the run.
    pub(crate) fn rent_for(self: &Arc<Self>, run: &RunRow, sku: Option<&str>) {
        if !lock(&self.renting).insert(run.id.clone()) {
            return;
        }
        let (me, run, sku) = (self.clone(), run.clone(), sku.map(str::to_owned));
        self.spawn(async move {
            // A project's run is named by a digest of its id (cl-1066): the same order across restarts, and nothing in Calcifer's own
            // store that names the run or its project (no traces once it locks). Calcifer's own run, by its id.
            let project = me.project_run(&run.id);
            let key = match project {
                true => Self::project_run_order_key(&run.id),
                false => format!("run-{}", run.id),
            };
            if project {
                me.claim_run_order(&key, &run.id);
            }
            let asked = async {
                if let Some(ask) = me.store().ask(&key).map_err(internal)? {
                    return Ok(ask);
                }
                let hub = run.hub.as_deref().unwrap_or_default();
                let placed = me.placed_for(hub, &[Placing::of(&run.spec)], sku.as_deref()).await?;
                // The Hub's placement is kept on the run as a warning naming the product, its price and why.
                if !placed.why.is_empty() {
                    let warning = Warning { code: "placement".into(), message: placed.why.clone() };
                    me.calcifer.warn(&run.id, &warning).map_err(internal)?;
                }
                // Until its machine is named, the run says what it rents.
                let card = placed.sku.replace(['-', '_'], " ").to_uppercase();
                me.calcifer.renting(&run.id, match placed.gpus {
                    Some(n) if n > 1 => format!("renting {n}× {card}"),
                    _ => format!("renting {card}"),
                });
                // The placement's disk is sized for the run's weights; a run whose price nobody agreed to gets at least the
                // default. One agreed to a price keeps the disk that price was quoted at: more would be refused as dearer.
                let disk_gb = placed.disk_gb.map(|gb| if run.agreed.is_none() { gb.max(DISK_GB) } else { gb });
                let shape = Shape {
                    gpus: placed.gpus,
                    disk_gb,
                    agreed: run.agreed,
                    fallbacks: placed.fallbacks,
                    ..Shape::default()
                };
                let asked = me.ask_rent(&key, hub, &placed.sku, shape, Some(run.id.clone()), false);
                Ok(asked.await?.0)
            };
            // The order's run, here and in this Calcifer alone for a project's. Join an already-running
            // resumed `ask_hub` loop via oneshot instead of failing `rental_order_pending` (cl-1367).
            let rented = match asked.await.map(|ask| Ask { run: Some(run.id.clone()), ..ask }) {
                Ok(mut ask) => {
                    loop {
                        match ask.state {
                            AskState::Pending => {
                                let (answer, answered) = tokio::sync::oneshot::channel();
                                let (me_ask, asking) = (me.clone(), ask.clone());
                                me.spawn(async move {
                                    let _ = me_ask.ask_hub(&asking, Some(answer), false).await;
                                });
                                match answered.await {
                                    Ok(Ok(row)) => {
                                        break me.calcifer.place(&run.id, &row.name).map(drop).map_err(internal);
                                    }
                                    Ok(Err(error)) if error.kind != Kind::Unavailable => {
                                        break Err(error);
                                    }
                                    Ok(Err(_)) => {}
                                    Err(_) => {
                                        break Err(Error::new(
                                            Kind::Unavailable,
                                            STOPPING,
                                            "Cozy is stopping. Try again once it's back.",
                                        ));
                                    }
                                }
                                match me.store().ask(&key).map_err(internal) {
                                    Ok(Some(latest)) => ask = Ask { run: Some(run.id.clone()), ..latest },
                                    Ok(None) => {
                                        break Err(Error::new(Kind::Conflict, "rental_stopped", STOPPED));
                                    }
                                    Err(e) => {
                                        break Err(e);
                                    }
                                }
                            }
                            AskState::Done => {
                                let name = ask.machine.unwrap_or_default();
                                break me
                                    .calcifer
                                    .place(&run.id, &name)
                                    .map(drop)
                                    .map_err(internal);
                            }
                            AskState::Failed => {
                                break Err(Error::new(
                                    Kind::Conflict,
                                    "rental_refused",
                                    ask.reason.unwrap_or_default(),
                                )
                                .next("cozy machine rent"));
                            }
                        }
                    }
                }
                Err(error) => Err(error),
            };
            if project {
                me.unclaim_run_order(&key);
            }
            if let Err(error) = rented
                && let Err(e) = me.calcifer.fail(&run.id, reason(error))
            {
                match project {
                    true => warn!("failing a project's run that rented: {e}"),
                    false => warn!(run = %run.id, "failing it: {e}"),
                }
            }
            lock(&me.renting).remove(&run.id);
        });
    }

    /// The one rental at `hub` for every job of `jobs` (a run sends one, a render several: cl-1066), on `sku` when named: the product
    /// to rent, its GPU count and the machines the Hub may buy instead. A product and GPU count named are rented as named; else each
    /// job is placed, and the pick with the most memory a GPU rents for all, with as many GPUs and as large a disk as any of them needs.
    async fn placed_for(&self, hub: &str, jobs: &[Placing], sku: Option<&str>) -> Result<Placed, Error> {
        let sku = match sku {
            Some(sku) => Some(self.spelled_sku(hub, sku).await),
            None => None,
        };
        let gpus = jobs.iter().map(|job| job.gpus).max().filter(|gpus| *gpus > 0);
        if let (Some(sku), Some(_)) = (&sku, gpus) {
            return Ok(Placed { sku: sku.clone(), gpus, ..Placed::default() });
        }
        let mut distinct: Vec<&Placing> = vec![];
        jobs.iter().for_each(|job| if !distinct.contains(&job) { distinct.push(job) });
        let each = futures_util::future::try_join_all(distinct.into_iter().map(|job| self.place(hub, job, sku.as_deref()))).await?;
        let (most, disk_gb) = (each.iter().filter_map(|placed| placed.gpus).max(), each.iter().filter_map(|placed| placed.disk_gb).max());
        let largest = each.into_iter().max_by_key(|placed| (placed.vram_gb, placed.gpus.unwrap_or(1)));
        let placed = largest.ok_or_else(|| Error::new(Kind::Usage, "rent_nothing", "Nothing here needs a machine, so nothing was rented."))?;
        // Another job's pick takes more GPUs: the rental has as many, and the Hub buys nothing smaller instead.
        if most > placed.gpus {
            let why = format!("{} With {} GPUs, as another of its jobs takes.", placed.why, most.unwrap_or(1)).trim_start().to_owned();
            return Ok(Placed { gpus: most, disk_gb, fallbacks: vec![], why, ..placed });
        }
        Ok(Placed { gpus: placed.gpus.or(gpus), disk_gb, ..placed })
    }

    /// Where `hub` places `job`, on `sku` when named. A named product the Hub cannot place on (local
    /// code, weights it does not hold) is rented as named, at one GPU.
    async fn place(&self, hub: &str, job: &Placing, sku: Option<&str>) -> Result<Placed, Error> {
        match (self.placement(hub, job, sku).await, sku) {
            (Ok(placed), _) => Ok(placed),
            (Err(e), Some(sku)) => Ok(Placed {
                sku: sku.into(),
                why: match e.code.as_str() {
                    "placement_needs_release" => String::new(),
                    _ => format!("{sku}, as you asked (the Hub couldn't pick one itself: {})", e.message.trim_end_matches('.')),
                },
                ..Placed::default()
            }),
            (Err(e), None) => Err(e),
        }
    }

    /// What `hub` places `job` on: the pick, why in words, and the alternatives a quote shows (the
    /// cheapest per run and the fastest, else the next machines in the Hub's order).
    async fn placement(&self, hub: &str, job: &Placing, sku: Option<&str>) -> Result<Placed, Error> {
        let Some((package, release)) = &job.release else {
            return Err(Error::new(
                Kind::Usage,
                "placement_needs_release",
                "The Hub can only pick a machine for a published package. Run your own code on a machine \
                 you have, or name the GPU to rent.",
            )
            .next("cozy machine rent"));
        };
        let request = types::RentalPlacementRequest {
            package: package.clone(),
            release: Some(release.clone()).filter(|r| !r.is_empty()),
            function: job.function.clone(),
            lane: Some(job.lane.clone()).filter(|lane| !lane.is_empty()),
            gpus: Some(job.gpus).filter(|gpus| *gpus > 0),
            sku: sku.map(str::to_owned),
        };
        let client = self.hubs.client(hub)?;
        let placement = client.place_rental(&request).await.map_err(|e| hub_refusal(hub, e))?;
        let Some(top) = placement.machines.first() else {
            let why: Vec<String> = placement
                .excluded
                .iter()
                .map(|e| format!("{} ×{}: {}", e.name, e.accelerator_count, e.reason))
                .collect();
            return Err(Error::new(
                Kind::Capacity,
                "placement_none_fits",
                format!(
                    "No machine the Hub rents right now can run this: {}.",
                    why.join("; ")
                ),
            )
            .next("cozy machine rent"));
        };
        let fast = placement.machines.iter().filter(|m| m.fast == Some(true)).count();
        let rule = match (top.fast, top.speed) {
            (_, None) => format!("the cheapest of {} machines", placement.machines.len()),
            (Some(true), _) => format!("the cheapest per run of the {fast} fast enough"),
            _ => format!("the fastest of {}, though none is fast enough", placement.machines.len()),
        };
        let why = format!(
            "The Hub picked {} ({}× {}, {}GB), {rule}, for {}GB of weights.",
            top.name,
            top.accelerator_count,
            top.accelerator_model,
            top.vram_gb,
            placement.weight_bytes / 1_000_000_000,
        );
        // The Hub may buy the next machines down its order instead (as fast, when the pick is),
        // never above the price agreed for the pick.
        let others: Vec<_> = placement.machines[1..]
            .iter()
            .filter(|m| top.fast != Some(true) || m.fast == Some(true))
            .collect();
        let disk = others.iter().fold(top.container_disk_gb, |disk, m| disk.max(m.container_disk_gb));
        let fallbacks = others
            .iter()
            .map(|m| types::RentalFallback {
                sku: m.name.clone(),
                accelerator_count: Some(m.accelerator_count),
            })
            .collect();
        Ok(Placed {
            sku: top.name.clone(),
            card: top.accelerator_model.clone(),
            boot_ms: top.boot_seconds.filter(|s| s.is_finite() && *s > 0.0).map(|s| (s * 1e3) as i64),
            weight_bytes: u64::try_from(placement.weight_bytes).unwrap_or_default(),
            gpus: u32::try_from(top.accelerator_count).ok(),
            vram_gb: u32::try_from(top.vram_gb).unwrap_or_default(),
            disk_gb: u32::try_from(disk).ok().filter(|d| *d > 0),
            fallbacks,
            why,
            alternatives: alternatives(&placement.machines),
            warnings: placement.warnings.clone(),
        })
    }

    /// What a `new` run would rent and its price, as `rent_for` would ask it: nothing is rented.
    pub(crate) async fn run_quote(&self, submit: &SubmitRun) -> Result<RunQuote, Error> {
        let On::New(sku) = &submit.on else {
            return Err(Error::new(Kind::Usage, "quote_needs_new", "Only a run on a new rental has a price."));
        };
        self.rental_quote(&submit.hub, sku.as_deref(), &[Placing::of(&submit.spec)]).await
    }

    /// What one rental at `hub` for every job of `jobs` costs, on `sku` when named: a `new` run's (one job) and a render's (each job it
    /// sends, cl-1066), as `rent_for` and `render_order` would ask it. Nothing is rented.
    pub(crate) async fn rental_quote(&self, hub: &str, sku: Option<&str>, jobs: &[Placing]) -> Result<RunQuote, Error> {
        let placed = self.placed_for(hub, jobs, sku).await?;
        // A product named is honoured or refused, as `cozy machine rent` names it.
        if sku.is_some() {
            self.admit_sku(hub, &placed.sku, placed.gpus.unwrap_or(1)).await?;
        }
        let shape = Shape { gpus: placed.gpus, disk_gb: placed.disk_gb, ..Shape::default() };
        let quote = self.quote(hub, &placed.sku, shape).await?;
        Ok(RunQuote {
            sku: placed.sku,
            gpus: placed.gpus,
            quote,
            why: Some(placed.why).filter(|w| !w.is_empty()),
            alternatives: placed.alternatives,
            warnings: placed.warnings,
        })
    }

    /// What a `new` run of `spec` would rent, as `rent_for` would ask the Hub to place it, for weighing against machines up or on their
    /// way (cl-915): its product, card and GPUs, how long a rental of it takes to serve, and the weights it fetches. Nothing is rented.
    pub(crate) async fn new_rental(&self, hub: &str, spec: &v1::RunSpec) -> Result<NewRental, Error> {
        let placed = self.placement(hub, &Placing::of(spec), None).await?;
        Ok(NewRental {
            card: placed.card,
            gpus: placed.gpus.unwrap_or(1).max(1),
            boot_ms: placed.boot_ms.unwrap_or(BOOT_MS),
            weight_bytes: placed.weight_bytes,
        })
    }

    /// Asks again what a Calcifer that stopped had asked a Hub and not heard back. A run asked
    /// for is held from placement meanwhile.
    pub(crate) fn resume_asks(self: &Arc<Self>) {
        let pending = match self.store().pending_asks() {
            Ok(pending) => pending,
            Err(e) => return warn!("reading pending asks: {e}"),
        };
        for ask in pending {
            let run = self.ask_run(&ask);
            if let Some(run) = &run {
                lock(&self.renting).insert(run.clone());
            }
            // Asked before this Calcifer: whether the Hub took it is not known here.
            if ask.kind == AskKind::Rent {
                lock(&self.unanswered).insert(ask.key.clone(), "Cozy restarted before it answered".into());
            }
            let me = self.clone();
            self.spawn(async move {
                if ask.kind == AskKind::End {
                    return me.finish_end(ask).await;
                }
                if let Err(e) = me.ask_hub(&ask, None, true).await {
                    warn!(ask = ask.key, "asked again: {e}");
                }
                if let Some(run) = me.ask_run(&ask).or(run) {
                    lock(&me.renting).remove(&run);
                }
            });
        }
        // An end that failed before this Calcifer is asked again, paced, while its rental stands: it may still bill (cl-977).
        for ask in self.store().failed_end_asks().unwrap_or_default() {
            let standing = ask.machine.as_deref().and_then(|name| self.row(name).ok())
                .is_some_and(|row| row.kind == MachineKind::Rental && row.state != MachineState::Ended);
            if !standing {
                continue;
            }
            let me = self.clone();
            self.spawn(async move {
                tokio::time::sleep(END_AGAIN_FIRST).await;
                let failed = me.store().ask(&ask.key).ok().flatten().is_some_and(|now| now.state == AskState::Failed);
                if failed && me.store().reopen_ask(&ask.key).is_ok() {
                    me.calcifer.machine_changed();
                    me.finish_end(ask).await;
                }
            });
        }
    }

    /// Follows a booting rental at its Hub until it has an address (then its runs are sent) or
    /// the Hub says it ended. The Hub's name for the pod replaces the one it was asked under
    /// until it serves.
    pub(crate) fn follow_boot(self: &Arc<Self>, row: MachineRow) {
        let Some(id) = row.rental_id.clone() else {
            return;
        };
        if !lock(&self.booting).insert(id.clone()) {
            return;
        }
        let me = self.clone();
        self.spawn(async move {
            me.boot(row).await;
            lock(&me.booting).remove(&id);
        });
    }

    async fn boot(self: &Arc<Self>, mut row: MachineRow) {
        let id = row.rental_id.clone().unwrap_or_default();
        // While a pod boots, one cheap read of our own Hub every 2 s: the address is seen within 2 s
        // of the pod serving, however long the boot's last phase took. An order with no pod yet
        // (the Hub holds an out-of-stock one until its renter ends it) changes rarely: its reads
        // back off to a minute, as a failing read's do, after its first: an order with stock is placed in seconds, and its host's
        // name is shown as soon as its Hub has it (Paul 11-12). Its runs wait for it all the same.
        const BOOTING: Duration = Duration::from_secs(2);
        const WAITING: Duration = Duration::from_secs(60);
        let placing = std::time::Instant::now();
        let mut pause = BOOTING;
        loop {
            match self.store().machine(&row.name) {
                Ok(Some(now)) if now.state != MachineState::Ended && now.endpoint.is_none() => {
                    row.served = now.served;
                }
                _ => return,
            }
            match self.hubs.read(&row.hub, &id).await {
                Ok(rental) => {
                    if let Some(named) = hub_name(&rental)
                        && named != row.name
                        && !row.served
                    {
                        match self.calcifer.rename_machine(&row.name, &named) {
                            Ok(true) => {
                                let seen = lock(&self.seen).remove(&row.name);
                                lock(&self.seen).insert(named.clone(), seen.unwrap_or_default());
                                row.name = named;
                            }
                            Ok(false) => {}
                            Err(e) => {
                                warn!(machine = row.name, "taking the Hub's name {named}: {e}")
                            }
                        }
                    }
                    let boot = boot_phase(&rental);
                    {
                        let mut seen = lock(&self.seen);
                        let seen = seen.entry(row.name.clone()).or_default();
                        (seen.boot, seen.attempt) = (boot, attempt(&rental));
                    }
                    self.calcifer.machine_changed();
                    if gone(&rental.state) {
                        return self.ended(&row.name, &cause(&rental));
                    }
                    if let Some(endpoint) = endpoint(&rental) {
                        row.endpoint = Some(endpoint);
                        row.state = MachineState::Ready;
                        if let Err(e) = self.calcifer.put_machine(&row) {
                            warn!(machine = row.name, "recording its address: {e}");
                            continue;
                        }
                        if let Some(seen) = lock(&self.seen).get_mut(&row.name) {
                            (seen.boot, seen.attempt) = (None, None);
                        }
                        self.calcifer.machine_changed();
                        return self.watch(&row);
                    }
                    pause = match no_pod_yet(&rental) && placing.elapsed() > WAITING {
                        true => (pause * 2).min(WAITING),
                        false => BOOTING,
                    };
                }
                Err(e) => {
                    warn!(machine = row.name, "reading its boot: {e}");
                    pause = e.wait_or((pause * 2).min(WAITING));
                }
            }
            tokio::time::sleep(pause).await;
        }
    }

    /// Asks a rental's Hub about it after it did not answer, and acts on the word: an ended
    /// rental ends here, and one serving at a new address is recorded there and followed. None:
    /// not a rental, or its Hub did not answer.
    pub(crate) async fn hub_word(self: &Arc<Self>, name: &str) -> Option<Word> {
        let mut row = self.store().machine(name).ok()??;
        let id = row.rental_id.clone()?;
        let rental = match self.hubs.read(&row.hub, &id).await {
            Ok(rental) => rental,
            Err(e) => {
                warn!(machine = name, "asking its Hub: {e}");
                return None;
            }
        };
        self.calcifer.machine_changed();
        if gone(&rental.state) {
            let cause = cause(&rental);
            self.ended(name, &cause);
            return Some(Word::Gone(cause));
        }
        if let Some(reason) = closing(&rental) {
            // Its runs hear it now rather than at their next try.
            self.calcifer.touch(name);
            return Some(Word::Closing(reason));
        }
        match endpoint(&rental) {
            Some(endpoint) if row.endpoint.as_ref() != Some(&endpoint) => {
                row.endpoint = Some(endpoint);
                if let Err(e) = self.calcifer.put_machine(&row) {
                    warn!(machine = name, "recording its new address: {e}");
                    return Some(Word::Up);
                }
                self.watch(&row);
                Some(Word::Moved)
            }
            Some(_) => Some(Word::Up),
            None if rental.state == "ready" => Some(Word::Up),
            // Its Hub is placing it on another host (th-405: its host's link measured under the floor). The address it had is no
            // machine's now: what that host held returns to Calcifer's queue, and its new boot is followed to its new address.
            None if row.endpoint.is_some() && rental.boot.as_ref().is_some_and(|boot| boot.replanned_from.is_some()) => {
                (row.endpoint, row.state) = (None, MachineState::Booting);
                if let Err(e) = self.calcifer.put_machine(&row) {
                    warn!(machine = name, "recording that its Hub is placing it on another host: {e}");
                    return Some(Word::Booting);
                }
                self.rebooting(name, boot_phase(&rental), attempt(&rental));
                if let Err(e) = self.calcifer.machine_replaced(name, &replaced_why(name, &rental)) {
                    warn!(machine = name, "returning what its last host held to the queue: {e}");
                }
                self.follow_boot(row);
                Some(Word::Replaced)
            }
            None => Some(Word::Booting),
        }
    }

    /// Lists every Hub's live rentals. A recorded rental its Hub no longer lists is read by id,
    /// and ends here only if the Hub says it ended: an absence is not an answer.
    pub(crate) async fn list_hubs(self: &Arc<Self>) {
        let rows = match self.store().machines() {
            Ok(rows) => rows,
            Err(e) => return warn!("reading the machines: {e}"),
        };
        let in_use = self.hubs.origins(&rows);
        let mut lists = tokio::task::JoinSet::new();
        for origin in in_use.clone() {
            let me = self.clone();
            lists.spawn(async move { me.list_hub(&origin).await });
        }
        lists.join_all().await;
        let all_hubs_clean = {
            let listings = lock(&self.hubs.listings);
            !in_use.is_empty()
                && in_use.iter().all(|origin| {
                    listings.get(origin).is_some_and(|listing| {
                        listing.listed_at_ms.is_some()
                            && listing.problem.is_none()
                            && !listing.signed_out
                    })
                })
        };
        self.prune_ended_rental_artifacts(all_hubs_clean);
        if let Err(e) = self.store().keep_hub_listings(&self.hubs.kept_listings(&in_use)) {
            warn!("keeping the Hubs' last listing: {e}");
        }
        self.hubs.learn().await;
        self.calcifer.machine_changed();
    }

    /// The Hubs listed again beside the answers, one listing at a time: what asks for it answers the last one now, and hears the new
    /// one as a machine change.
    pub(crate) fn refresh_hubs(self: &Arc<Self>) {
        use std::sync::atomic::Ordering;
        if self.hubs.listing_now.swap(true, Ordering::AcqRel) {
            return;
        }
        struct Going<'a>(&'a std::sync::atomic::AtomicBool);
        impl Drop for Going<'_> {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Release);
            }
        }
        let me = self.clone();
        self.spawn(async move {
            let _going = Going(&me.hubs.listing_now);
            let _took = crate::took::Took::new("list_hubs");
            me.list_hubs().await;
        });
    }

    /// Clears cached `signed_out` state for `hub`, notifies subscribers, and refreshes Hub
    /// listings in the background after a new ML-DSA-65 device key is saved.
    pub(crate) fn account_signed_in(self: &Arc<Self>, hub: &config::Origin) {
        self.hubs.mark_signed_in(hub.as_str());
        self.calcifer.machine_changed();
        self.refresh_hubs();
    }

    /// Marks `hub` signed out in memory and notifies subscribers after erasing its local key.
    pub(crate) fn account_signed_out(self: &Arc<Self>, hub: &config::Origin) {
        self.hubs.mark_signed_out(hub.as_str());
        self.calcifer.machine_changed();
    }

    async fn list_hub(self: &Arc<Self>, origin: &str) {
        let client = match self.hubs.client(origin) {
            Ok(client) => client,
            Err(_) => {
                let mut listings = lock(&self.hubs.listings);
                // Signed out, what the Hub last said of this account's rentals is no one's now: nothing of it is shown.
                *listings.entry(origin.to_owned()).or_default() = Listing { signed_out: true, ..Listing::default() };
                return;
            }
        };
        let key_id = match client.credential() {
            ::api::hub::Credential::User(session) => Some(session.key().id.clone()),
            _ => None,
        };
        let rentals = match client.list_rentals("live").await {
            Ok(listing) => listing.rentals,
            Err(e) => {
                let error = hub_refusal(origin, e);
                let mut listings = lock(&self.hubs.listings);
                let listing = listings.entry(origin.to_owned()).or_default();
                listing.signed_out = error.kind == Kind::Credential;
                if listing.signed_out {
                    // A key the Hub refused (revoked, another account's) reads no rental of this account.
                    (listing.listed_at_ms, listing.rentals) = (None, HashMap::new());
                    listing.refused_key_id = key_id;
                }
                let error = error.into_inner();
                listing.problem = Some(HubProblem {
                    hub: origin.to_owned(),
                    code: error.cause.unwrap_or(error.code),
                    message: error.message,
                });
                return;
            }
        };
        let listed: Vec<String> = rentals.iter().map(|r| r.rental_id.clone()).collect();
        {
            let mut listings = lock(&self.hubs.listings);
            let listing = listings.entry(origin.to_owned()).or_default();
            listing.listed_at_ms = Some(crate::store::now_ms());
            (listing.signed_out, listing.problem, listing.refused_key_id) = (false, None, None);
            listing.rentals = rentals
                .iter()
                .map(|r| (r.rental_id.clone(), r.clone()))
                .collect();
        }
        let Ok(rows) = self.store().machines() else {
            return;
        };
        for rental in rentals.iter().filter(|rental| !gone(&rental.state)) {
            self.adopt(origin, rental, &rows);
        }
        for row in rows {
            if row.kind == MachineKind::Rental
                && row.hub == origin
                && row.state != MachineState::Ended
                && row
                    .rental_id
                    .as_ref()
                    .is_some_and(|id| !listed.contains(id))
            {
                self.hub_word(&row.name).await;
            }
        }
    }

    /// Records a live rental of this account that another of its clients ordered as one of this
    /// controller's machines: the Hub grants each device the account signed in on every one of its
    /// rentals, so this computer reaches it with its device key at that Hub. One this controller
    /// ordered itself (its key is here) is its order's to record.
    fn adopt(self: &Arc<Self>, origin: &str, rental: &types::Rental, rows: &[MachineRow]) {
        let ours = crate::machines::valid_name(&rental.name).is_ok() && self.home.rental_key(&rental.name).exists();
        if ours || rows.iter().any(|row| row.rental_id.as_deref() == Some(rental.rental_id.as_str())) {
            return;
        }
        let Ok(hub) = config::Origin::parse(origin) else { return };
        let endpoint = endpoint(rental);
        let row = MachineRow {
            name: hub_name(rental).unwrap_or_else(|| rental.rental_id.to_ascii_lowercase()),
            kind: MachineKind::Rental,
            trust: crate::store::Trust::Own,
            hub: origin.to_owned(),
            rental_id: Some(rental.rental_id.clone()),
            state: if endpoint.is_some() { MachineState::Ready } else { MachineState::Booting },
            endpoint,
            key: hub.device_key(&self.home),
            served: false,
            reason: None,
            tier: None,
        };
        match self.store().adopt(&row) {
            Ok(Some(row)) if row.endpoint.is_some() => self.watch(&row),
            Ok(Some(row)) => self.follow_boot(row),
            Ok(None) => {}
            Err(e) => warn!(rental = rental.rental_id, "recording another client's rental: {e}"),
        }
    }

    /// Collects every `rental-*.pem` path and `rental_id` currently belonging to a live/booting
    /// rental, pending rent/end ask, in-flight `ask_rent` key mint, or live Hub listing so
    /// pruning never deletes an active key or SSH known_hosts entry. Fails closed (`Err`) if
    /// `state.db` cannot be read so callers skip pruning rather than deleting live artifacts.
    fn protected_rental_artifacts(
        &self,
    ) -> Result<
        (
            std::collections::HashSet<std::path::PathBuf>,
            std::collections::HashSet<String>,
        ),
        crate::store::StoreError,
    > {
        let mut keys = std::collections::HashSet::new();
        let mut ids = std::collections::HashSet::new();
        for alias in lock(&self.minting_rental_keys).iter() {
            keys.insert(self.home.rental_key(alias));
        }
        for row in self.store().machines()? {
            if row.state == MachineState::Ended {
                continue;
            }
            if is_rental_pem_in_keys_dir(&self.home, &row.key) {
                keys.insert(row.key);
            }
            keys.insert(self.home.rental_key(&row.name));
            if let Some(id) = row.rental_id {
                keys.insert(self.home.rental_key(&id));
                ids.insert(id);
            }
        }
        for ask in self.store().pending_asks()? {
            if let Some(alias) = ask.machine {
                keys.insert(self.home.rental_key(&alias));
            }
            if ask.kind == AskKind::End
                && let Some(id) = ask.key.strip_prefix("end-")
            {
                keys.insert(self.home.rental_key(id));
                ids.insert(id.to_owned());
            }
        }
        let listings = lock(&self.hubs.listings);
        for listing in listings.values() {
            for rental in listing.rentals.values() {
                if !gone(&rental.state) {
                    keys.insert(self.home.rental_key(&rental.name));
                    keys.insert(self.home.rental_key(&rental.rental_id));
                    ids.insert(rental.rental_id.clone());
                }
            }
        }
        Ok((keys, ids))
    }

    /// Deletes the ephemeral `rental-*.pem` key(s) and `ssh/<rental_id>.known_hosts` entry of a
    /// rental that has just ended, preserving any key still referenced by a live rental or ask
    /// and never touching identity keys (`owner.pem`, `peers.json`, `device-*.json`).
    pub(crate) fn cleanup_ended_rental_artifacts(&self, name: &str) {
        let Ok(Some(row)) = self.store().machine(name) else {
            return;
        };
        if row.kind != MachineKind::Rental {
            return;
        }
        let (protected_keys, protected_ids) = match self.protected_rental_artifacts() {
            Ok(sets) => sets,
            Err(e) => {
                warn!(machine = name, "skipping rental artifact cleanup: {e}");
                return;
            }
        };
        remove_rental_key_if_unprotected(&self.home, &row.key, &protected_keys);
        remove_rental_key_if_unprotected(&self.home, &self.home.rental_key(&row.name), &protected_keys);
        if let Some(id) = row.rental_id.as_deref() {
            remove_rental_key_if_unprotected(&self.home, &self.home.rental_key(id), &protected_keys);
            remove_ssh_known_hosts_if_unprotected(&self.home, id, &protected_ids);
        }
    }

    /// Deletes an ephemeral `rental-<alias>.pem` minted for a rent ask that was refused or
    /// withdrawn before creating a live rental.
    fn cleanup_rental_alias_key(&self, alias: &str) {
        let Ok((protected_keys, _)) = self.protected_rental_artifacts() else {
            return;
        };
        remove_rental_key_if_unprotected(&self.home, &self.home.rental_key(alias), &protected_keys);
    }

    /// Safe prune sweep for ended rentals: always removes `rental-*.pem` and `ssh/*.known_hosts`
    /// belonging to rentals confirmed `Ended` in `state.db`. When `sweep_orphans` is true (after
    /// every active Hub listed cleanly), also sweeps any orphaned `rental-*.pem` and
    /// `ssh/*.known_hosts` files not referenced by any live rental or pending ask.
    pub(crate) fn prune_ended_rental_artifacts(&self, sweep_orphans: bool) {
        let (protected_keys, protected_ids) = match self.protected_rental_artifacts() {
            Ok(sets) => sets,
            Err(e) => {
                warn!("skipping rental artifact prune: {e}");
                return;
            }
        };
        let Ok(rows) = self.store().machines() else {
            return;
        };
        for row in rows {
            if row.kind != MachineKind::Rental || row.state != MachineState::Ended {
                continue;
            }
            remove_rental_key_if_unprotected(&self.home, &row.key, &protected_keys);
            remove_rental_key_if_unprotected(&self.home, &self.home.rental_key(&row.name), &protected_keys);
            if let Some(id) = row.rental_id.as_deref() {
                remove_rental_key_if_unprotected(&self.home, &self.home.rental_key(id), &protected_keys);
                remove_ssh_known_hosts_if_unprotected(&self.home, id, &protected_ids);
            }
        }
        if sweep_orphans {
            prune_orphan_rental_files(&self.home, &protected_keys, &protected_ids);
        }
    }

    /// Ends one of this controller's machines: a rental at its Hub, `ending` until the Hub affirms
    /// the pod gone, or an added machine. The end is an ask recorded now and carried out once the
    /// outputs of its runs have landed here, unless `force`; asked again, it is the same end (and
    /// `force` stops its wait). Its runs' outputs not landed when `force` ends it are given up.
    pub(crate) fn end_here(self: &Arc<Self>, row: MachineRow, force: bool) -> Result<Ended, Error> {
        let owed = self.calcifer.owed_on(&row.name).map_err(internal)?;
        let abandoned = match force {
            true => owed.iter().map(ToString::to_string).collect(),
            false => vec![],
        };
        let pending = self.pending_end(&row.name)?;
        // A peer machine nothing holds is removed now: tell the peer and delete our link key.
        if row.kind == MachineKind::Peer && pending.is_none() && (force || owed.is_empty()) {
            let leaving = self.clone();
            let peer_row = row.clone();
            self.spawn(async move {
                leaving.leave_peer(&peer_row).await;
            });
            self.ended(&row.name, "removed from this computer");
            let machine = self.picture(&self.row(&row.name)?)?;
            return Ok(Ended { machine, changed: true, abandoned });
        }
        let key = match pending {
            Some(ask) => ask.key,
            None => match &row.rental_id {
                Some(id) => end_key(id),
                // An added machine's name is given again once it is removed.
                None => format!("remove-{}-{}", row.name, crate::store::now_ms()),
            },
        };
        // For rentals, always enter the output wait when `!force` so `outputs_landed` checks both
        // this computer's owed list AND the pod's unsaved outputs across all clients (`cl-1374` §5).
        let wait = !force && (row.kind == MachineKind::Rental || !owed.is_empty());
        let body = EndBody { wait, ..Default::default() };
        self.ask_end(&key, &row.hub, row.rental_id.as_deref().unwrap_or_default(), Some(row.name.clone()), body)?;
        Ok(Ended {
            machine: self.picture(&row)?,
            changed: true,
            abandoned,
        })
    }

    /// The end asked of `name` and not yet carried out.
    pub(crate) fn pending_end(&self, name: &str) -> Result<Option<Ask>, Error> {
        let asks = self.store().pending_asks().map_err(internal)?;
        Ok(asks.into_iter().find(|ask| ask.kind == AskKind::End && ask.machine.as_deref() == Some(name)))
    }

    /// `name` says it released itself: its Hub is asked to end it, the end any `machine end`
    /// asks, so it ends here only once the Hub affirms it gone, and a release that did not reach
    /// the Hub is made. An end asked already keeps its course.
    pub(crate) fn released_itself(self: &Arc<Self>, name: &str) -> Result<(), Error> {
        let row = self.row(name)?;
        let Some(id) = row.rental_id.as_deref().filter(|_| row.state != MachineState::Ended) else {
            return Ok(());
        };
        if self.pending_end(name)?.is_some() {
            return Ok(());
        }
        self.ask_end(&end_key(id), &row.hub, id, Some(row.name.clone()), EndBody { by_pod: true, ..Default::default() })
    }

    /// Why the last end asked of a live rental failed: nothing was ended.
    pub(crate) fn failed_end(&self, row: &MachineRow) -> Result<Option<String>, Error> {
        let Some(id) = row.rental_id.as_deref().filter(|_| row.state != MachineState::Ended) else {
            return Ok(None);
        };
        let ask = self.store().ask(&end_key(id)).map_err(internal)?;
        Ok(ask.filter(|ask| ask.state == AskState::Failed).map(|ask| ask.reason.unwrap_or_default()))
    }

    /// Records the end under `key` (`end.wait`: once its runs' outputs land) and carries it out; one
    /// recorded already keeps its course, unless this one stops its wait.
    fn ask_end(
        self: &Arc<Self>,
        key: &str,
        hub: &str,
        id: &str,
        machine: Option<String>,
        end: EndBody,
    ) -> Result<(), Error> {
        let body = serde_json::to_vec(&end).expect("serializes");
        let ask = Ask {
            key: key.to_owned(),
            kind: AskKind::End,
            hub: hub.to_owned(),
            digest: id.to_owned(),
            body: body.clone(),
            machine,
            run: None,
            state: AskState::Pending,
            reason: None,
        };
        let (ask, fresh) = self.store().begin_ask(&ask).map_err(internal)?;
        let reopened = ask.state == AskState::Failed;
        if reopened {
            self.store().reopen_ask(&ask.key).map_err(internal)?;
        }
        // Asked again: once more after it failed, or with its wait stopped.
        if reopened || (!fresh && ask.state != AskState::Done && EndBody::of(&ask).wait && !end.wait) {
            self.store().rewrite_ask(&ask.key, &body).map_err(internal)?;
            self.end_waits.notify_waiters();
        }
        // A pending end shows the machine `ending`.
        self.calcifer.machine_changed();
        if fresh || reopened {
            let me = self.clone();
            self.spawn(async move { me.finish_end(ask).await });
        }
        Ok(())
    }

    /// Whether the end asked under `key` is still waiting for unsaved outputs (false once `--force`
    /// cleared `wait` or the ask settled).
    fn end_still_waits(&self, key: &str) -> bool {
        self.store()
            .ask(key)
            .ok()
            .flatten()
            .is_some_and(|ask| EndBody::of(&ask).wait)
    }

    /// While the end asked under `key` waits for them, the outputs `name`'s runs owe this
    /// computer; none once it no longer waits.
    pub(crate) fn end_owes(&self, key: &str, name: &str) -> Vec<crate::outputs::Owed> {
        match self.end_still_waits(key) {
            true => self.calcifer.owed_on(name).unwrap_or_default(),
            false => vec![],
        }
    }

    /// Queries the pod in one call (`GET /v1/outputs/unsaved`) for non-ephemeral outputs not yet
    /// marked durably saved by any client (`cl-1374` §5). Distinguishes older pre-`cl-1374` pods
    /// (`404`/`405`), locked rental vaults (`423`), self-released pods (`machine_released`), and
    /// unreachable/crashed pods so `cozy machine end` never deadlocks billing a dead/old/locked pod.
    async fn pod_unsaved_outputs(&self, name: &str) -> PodUnsaved {
        let Some(link) = self.calcifer.machine(name).ok().and_then(|(_, link, _, _)| link) else {
            return PodUnsaved::Unreachable;
        };
        classify_pod_unsaved_result(link.unsaved_outputs().await)
    }

    /// Clears `body.wait` on the end ask once nothing is unsaved so `picture()` transitions from
    /// waiting-for-outputs to shutting down.
    fn clear_end_wait(&self, key: &str, name: &str) {
        lock(&self.end_wait_status).remove(name);
        if let Ok(Some(ask)) = self.store().ask(key) {
            let mut body = EndBody::of(&ask);
            if body.wait {
                body.wait = false;
                if let Ok(encoded) = serde_json::to_vec(&body) {
                    let _ = self.store().rewrite_ask(key, &encoded);
                }
            }
        }
        self.calcifer.machine_changed();
    }

    /// Waits until nothing is unsaved on `name` (this computer's owed list PLUS the pod's unsaved
    /// outputs from every client via `GET /v1/outputs/unsaved`), or `--force` stops the wait, or
    /// the machine has already ended (`cl-1374` §5; Owner decision 2026-12-16, Q9–Q10).
    ///
    /// No clock ever destroys outputs: on a download stall or link drop while outputs are known
    /// unsaved, the rental stays alive, logs/notifies ONCE that it is still billing, and resumes as
    /// soon as bytes move again. Driven purely by export events and the machine watch (no periodic
    /// polling).
    async fn outputs_landed(&self, key: &str, name: &str) {
        struct ClearWait<'a> {
            machines: &'a Machines,
            name: &'a str,
        }
        impl Drop for ClearWait<'_> {
            fn drop(&mut self) {
                lock(&self.machines.end_wait_status).remove(self.name);
            }
        }
        let _clear = ClearWait { machines: self, name };

        let mut events = self.calcifer.subscribe();
        let mut machine_watch = self.calcifer.machine(name).ok().map(|(_, _, watch, _)| watch);
        let mut tracker = EndWaitTracker::new(tokio::time::Instant::now(), END_STALL_NOTICE_AFTER);
        let mut seen_remote_unsaved = false;
        let mut last_remote_unsaved: Vec<v1::UnsavedOutput> = Vec::new();
        let mut last_status_line: Option<String> = None;

        loop {
            let stopped = self.end_waits.notified();
            if !self.end_still_waits(key) {
                return;
            }
            if self
                .store()
                .machine(name)
                .ok()
                .flatten()
                .is_some_and(|row| row.state == MachineState::Ended)
            {
                return;
            }
            let local_owed = self.calcifer.owed_on(name).unwrap_or_default();
            let pod_answer = self.pod_unsaved_outputs(name).await;
            if let PodUnsaved::List(ref remote) = pod_answer {
                if !remote.is_empty() {
                    seen_remote_unsaved = true;
                }
                last_remote_unsaved = remote.clone();
            }

            let (pod_reachable, pod_locked) =
                match decide_end_wait(local_owed.is_empty(), &pod_answer, seen_remote_unsaved) {
                    EndWaitDecision::Release => {
                        self.clear_end_wait(key, name);
                        return;
                    }
                    EndWaitDecision::ReleaseLockedWarning => {
                        warn!(
                            machine = name,
                            "ending machine whose rental vault is locked (423) with no known unsaved outputs; releasing rental"
                        );
                        self.clear_end_wait(key, name);
                        return;
                    }
                    EndWaitDecision::KeepWaiting {
                        pod_reachable,
                        pod_locked,
                    } => (pod_reachable, pod_locked),
                };

            let now = tokio::time::Instant::now();
            let summary = merge_unsaved_summary(&local_owed, &last_remote_unsaved);
            let hourly = self.hourly(name);
            let update = tracker.observe(&summary, pod_reachable && !pod_locked, now);
            let status_line = match update {
                EndWaitUpdate::StalledOnce(stalled_for) => {
                    let line =
                        format_stall_notice(&summary, stalled_for, pod_reachable, pod_locked, hourly);
                    warn!(
                        machine = name,
                        unsaved = summary.count,
                        other_clients = summary.other_client_count,
                        bytes = summary.total_bytes,
                        pod_reachable,
                        pod_locked,
                        "ending: {line}"
                    );
                    Some(line)
                }
                EndWaitUpdate::Resumed => {
                    tracing::info!(
                        machine = name,
                        unsaved = summary.count,
                        moved = summary.moved_bytes,
                        "output transfer resumed while ending machine"
                    );
                    format_waiting_status(&local_owed, &summary)
                }
                EndWaitUpdate::Waiting => {
                    if tracker.is_stalled() {
                        last_status_line.clone()
                    } else {
                        format_waiting_status(&local_owed, &summary)
                    }
                }
            };
            if status_line != last_status_line {
                match &status_line {
                    Some(line) => {
                        lock(&self.end_wait_status).insert(name.to_owned(), line.clone());
                    }
                    None => {
                        lock(&self.end_wait_status).remove(name);
                    }
                }
                last_status_line = status_line;
                self.calcifer.machine_changed();
            }

            let notice_at = tracker.next_stall_notice();
            tokio::select! {
                _ = stopped => {}
                _ = async {
                    match notice_at {
                        Some(at) => tokio::time::sleep_until(at).await,
                        None => std::future::pending::<()>().await,
                    }
                } => {}
                _ = async {
                    match machine_watch.as_mut() {
                        Some(watch) => {
                            if watch.changed().await.is_err() {
                                std::future::pending::<()>().await;
                            }
                        }
                        None => std::future::pending::<()>().await,
                    }
                } => {}
                _ = async {
                    loop {
                        match events.recv().await {
                            Ok((_, event)) if exports(&event) => return,
                            Ok(_) => {}
                            Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => return,
                            Err(tokio::sync::broadcast::error::RecvError::Closed) => std::future::pending::<()>().await,
                        }
                    }
                } => {}
            }
        }
    }

    /// Releases the rental at its Hub, then reads it until the Hub says it ended. A Hub that does not answer is asked again. One
    /// that does not know the rental and doesn't list it among the account's live rentals either: it's forgotten here. Else that
    /// proves nothing (`release_unconfirmed`), and one that refuses the release or this computer's sign-in ended nothing: either fails
    /// the ask, and the machine stays, showing why (`end_failed`), asked again on its backoff.
    async fn finish_end(self: Arc<Self>, ask: Ask) {
        if let Some(name) = &ask.machine {
            self.outputs_landed(&ask.key, name).await;
        }
        // A rental whose end failed may still bill: it is asked again, paced, for as long as it stands and nothing else asks
        // (cl-977). An end asked again meanwhile (`machine end`) carries on in its place.
        let mut again = END_AGAIN_FIRST;
        let mut ask = ask;
        while !self.end_once(&ask).await {
            if ask.hub.is_empty() {
                return;
            }
            tokio::time::sleep(again).await;
            again = (again * 2).min(END_AGAIN_MOST);
            // Read again: its machine may have been renamed meanwhile (its Hub named its host), and another end may have taken over.
            let now = match self.store().ask(&ask.key) {
                Ok(Some(now)) if now.state == AskState::Failed => now,
                _ => return,
            };
            let Some(name) = now.machine.clone() else { return };
            if !self.row(&name).is_ok_and(|row| row.state != MachineState::Ended) {
                return;
            }
            if let Err(e) = self.store().reopen_ask(&now.key) {
                return warn!(ask = now.key, "asking its end again: {e}");
            }
            warn!(machine = name, "asking its Hub again to end it: it may still bill");
            self.calcifer.machine_changed();
            ask = now;
        }
    }

    /// One course of the end asked under `ask`: true once its Hub affirms the pod gone (or an added machine is removed), false once
    /// it failed, settled as failed (`end_failed`). Its Hub silent past `END_UNCONFIRMED` after it took the release is noted on the
    /// ask (`end_unconfirmed`), and asked on.
    async fn end_once(self: &Arc<Self>, ask: &Ask) -> bool {
        let id = ask.digest.clone();
        // Its machine as named now: its Hub may have named its host since the end was asked (`rename_machine` moves the ask with it).
        let machine = || self.store().ask(&ask.key).ok().flatten().and_then(|now| now.machine).or_else(|| ask.machine.clone());
        let mut pause = Duration::ZERO;
        let settle = |outcome: Result<(), String>| {
            let settled = match &outcome {
                Ok(()) => self.store().settle_ask(&ask.key, Ok(None)),
                Err(reason) => self.store().settle_ask(&ask.key, Err(reason)),
            };
            if let Err(e) = settled {
                warn!(ask = ask.key, "{e}");
            }
            self.calcifer.machine_changed();
            outcome.is_ok()
        };
        // A paired peer machine is removed from this controller: tell the peer and delete our link key.
        if ask.hub.is_empty() {
            if let Some(name) = machine() {
                if let Ok(Some(row)) = self.store().machine(&name)
                    && row.kind == MachineKind::Peer
                {
                    self.leave_peer(&row).await;
                }
                self.ended(&name, "removed from this computer");
            }
            return settle(Ok(()));
        }
        let (mut released, mut noted) = (None::<tokio::time::Instant>, false);
        loop {
            pause = (pause * 2).clamp(Duration::from_secs(2), Duration::from_secs(30));
            let client = match self.hubs.client(&ask.hub) {
                Ok(client) => client,
                Err(e) => return settle(Err(said(&e))),
            };
            if released.is_none() {
                // Read now: an end asked again may have been rewritten.
                let by_pod = self.store().ask(&ask.key).ok().flatten().is_some_and(|now| EndBody::of(&now).by_pod);
                let release = client.release_rental(&id, by_pod).await;
                match release.map_err(|e| hub_refusal(&ask.hub, e)) {
                    // Released, or released already (a conflict): its end is read below.
                    Ok(()) => released = Some(tokio::time::Instant::now()),
                    Err(e) if e.kind == Kind::Conflict => released = Some(tokio::time::Instant::now()),
                    // A Hub that doesn't know it: forgotten here, said once on its machine (cl-1066), only when the account's own live
                    // rentals, read now, don't list it either. A 404 alone (a deploy, another account signed in) may yet bill: the end
                    // fails as before and is asked again on its long backoff.
                    Err(e) if e.kind == Kind::NotFound => {
                        let listed = client.list_rentals("live").await.map(|listing| listing.rentals.iter().any(|rental| rental.rental_id == id));
                        if let Ok(false) = listed {
                            if let Some(name) = machine() {
                                self.ended(&name, &format!("The Hub at {} has no rental {id}, so it is forgotten here.", ask.hub));
                            }
                            return settle(Ok(()));
                        }
                        return settle(Err(format!("the Hub at {} has no rental {id}, so nothing was ended", ask.hub)));
                    }
                    Err(e) if e.kind == Kind::Unavailable => {
                        warn!(rental = id, "releasing it: {e}");
                        pause = e.wait_or(pause);
                    }
                    Err(e) => return settle(Err(said(&e))),
                }
            }
            if let Some(at) = released {
                if !noted && at.elapsed() >= END_UNCONFIRMED {
                    noted = true;
                    let minutes = END_UNCONFIRMED.as_secs() / 60;
                    let said = format!("The Hub accepted the end {minutes}m ago but hasn't confirmed the rental is gone, so it may still be billing. Cozy keeps checking.");
                    match self.store().note_ask(&ask.key, &said) {
                        Ok(()) => self.calcifer.machine_changed(),
                        Err(e) => warn!(ask = ask.key, "{e}"),
                    }
                }
                match client.get_rental(&id).await {
                    Ok(rental) => {
                        let gone_now = gone(&rental.state).then(|| cause(&rental));
                        self.hubs.seen(&ask.hub, rental);
                        if let Some(cause) = gone_now {
                            if let Some(name) = machine() {
                                self.ended(&name, &cause);
                            }
                            return settle(Ok(()));
                        }
                    }
                    Err(e) => match hub_refusal(&ask.hub, e) {
                        e if e.kind == Kind::Credential => return settle(Err(said(&e))),
                        e => {
                            warn!(rental = id, "reading its end: {e}");
                            pause = e.wait_or(pause);
                        }
                    },
                }
            }
            tokio::time::sleep(pause).await;
        }
    }
}

impl Hubs {
    /// One rental as its Hub says it now.
    async fn read(&self, origin: &str, id: &str) -> Result<types::Rental, Error> {
        let client = self.client(origin)?;
        let rental = client.get_rental(id).await.map_err(|e| hub_refusal(origin, e))?;
        self.seen(origin, rental.clone());
        Ok(rental)
    }
}

/// A failed end is asked again this long after, doubling to `END_AGAIN_MOST` (cl-977: a rental whose end failed may still bill).
const END_AGAIN_FIRST: Duration = Duration::from_secs(60);
const END_AGAIN_MOST: Duration = Duration::from_secs(30 * 60);
/// How long a Hub may take, once it took a release, before the end shows `end_unconfirmed`: `cozy machine end`'s own wait.
const END_UNCONFIRMED: Duration = Duration::from_secs(300);
/// Result of querying `GET /v1/outputs/unsaved` on a rental during `cozy machine end` (`cl-1374`).
#[derive(Clone, Debug, PartialEq, Eq)]
enum PodUnsaved {
    /// Pod answered with its exact non-ephemeral unsaved outputs across all clients.
    List(Vec<v1::UnsavedOutput>),
    /// Older pre-`cl-1374` pod (`404`/`405`): fall back cleanly to this computer's `owed_on`.
    Unsupported,
    /// Pod's encrypted rental vault is locked (`423` `machine_locked`/`project_locked`/`vault_locked`).
    Locked,
    /// Pod already released itself (`machine_released`).
    Released,
    /// Pod could not be reached (link drop, VPN reconnect, crashed/wedged pod, or transient 5xx).
    Unreachable,
}

fn classify_pod_unsaved_result(
    res: Result<v1::UnsavedOutputsResponse, crate::link::LinkError>,
) -> PodUnsaved {
    use crate::link::LinkError;
    match res {
        Ok(resp) => PodUnsaved::List(resp.outputs),
        Err(LinkError::NotFound | LinkError::NoRun) => PodUnsaved::Unsupported,
        Err(LinkError::Refused { code, .. })
            if matches!(code.as_str(), "method_not_allowed" | "route_not_found") =>
        {
            PodUnsaved::Unsupported
        }
        Err(LinkError::Refused { code, .. })
            if matches!(
                code.as_str(),
                "machine_locked" | "project_locked" | "vault_locked" | "missing_vault_scope"
            ) =>
        {
            PodUnsaved::Locked
        }
        Err(LinkError::Released(_)) => PodUnsaved::Released,
        Err(_) => PodUnsaved::Unreachable,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EndWaitDecision {
    /// Release the rental cleanly now.
    Release,
    /// Log a warning that the rental vault is locked with no known unsaved outputs, then release.
    ReleaseLockedWarning,
    /// Keep the rental alive and keep waiting for unsaved outputs.
    KeepWaiting {
        pod_reachable: bool,
        pod_locked: bool,
    },
}

/// Pure decision rule for `outputs_landed` (`cl-1374` §5):
/// - Releases on `List([])` + empty local owed, `Unsupported` (404/405 pre-`cl-1374` pod) + empty
///   local owed, `Released`, or `Locked`/`Unreachable` when zero outputs are owed locally AND no
///   remote unsaved outputs were observed (preventing billing deadlocks on old/locked/dead pods).
/// - Keeps waiting whenever any output is owed locally OR previously observed unsaved remotely,
///   even across link drops, VPN reconnects, or transient vault locks.
fn decide_end_wait(
    local_owed_empty: bool,
    pod: &PodUnsaved,
    seen_remote_unsaved: bool,
) -> EndWaitDecision {
    match pod {
        PodUnsaved::List(remote) => {
            if local_owed_empty && remote.is_empty() {
                EndWaitDecision::Release
            } else {
                EndWaitDecision::KeepWaiting {
                    pod_reachable: true,
                    pod_locked: false,
                }
            }
        }
        PodUnsaved::Unsupported => {
            if local_owed_empty {
                EndWaitDecision::Release
            } else {
                EndWaitDecision::KeepWaiting {
                    pod_reachable: true,
                    pod_locked: false,
                }
            }
        }
        PodUnsaved::Released => EndWaitDecision::Release,
        PodUnsaved::Locked => {
            if local_owed_empty && !seen_remote_unsaved {
                EndWaitDecision::ReleaseLockedWarning
            } else {
                EndWaitDecision::KeepWaiting {
                    pod_reachable: true,
                    pod_locked: true,
                }
            }
        }
        PodUnsaved::Unreachable => {
            if local_owed_empty && !seen_remote_unsaved {
                EndWaitDecision::Release
            } else {
                EndWaitDecision::KeepWaiting {
                    pod_reachable: false,
                    pod_locked: false,
                }
            }
        }
    }
}

/// How long `cozy machine end` observes zero byte progress before logging/notifying ONCE that the
/// rental is still waiting and billing (`cl-1374` §5). NEVER releases the rental or destroys outputs.
const END_STALL_NOTICE_AFTER: Duration = Duration::from_secs(60);

/// Merged unsaved-output accounting across this computer's owed list and the pod's
/// `GET /v1/outputs/unsaved` list (from all clients).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct UnsavedSummary {
    /// Total unsaved outputs across this computer and other clients (deduplicated by digest).
    count: usize,
    /// Unsaved outputs reported by the pod that are not in this computer's owed list.
    other_client_count: usize,
    /// Total byte size of all unsaved outputs.
    total_bytes: u64,
    /// Bytes already moved into place by this computer's active exporters.
    moved_bytes: u64,
}

fn merge_unsaved_summary(
    local_owed: &[crate::outputs::Owed],
    remote_unsaved: &[v1::UnsavedOutput],
) -> UnsavedSummary {
    let mut local_digests: std::collections::HashSet<&str> =
        std::collections::HashSet::with_capacity(local_owed.len());
    let mut total_bytes = 0u64;
    let mut moved_bytes = 0u64;
    for item in local_owed {
        if !item.digest.is_empty() {
            local_digests.insert(item.digest.as_str());
        }
        total_bytes = total_bytes.saturating_add(item.length);
        moved_bytes = moved_bytes.saturating_add(item.moved);
    }
    let mut other_client_count = 0usize;
    let mut seen_remote: std::collections::HashSet<&str> = std::collections::HashSet::new();
    for item in remote_unsaved {
        if !item.digest.is_empty()
            && (local_digests.contains(item.digest.as_str())
                || !seen_remote.insert(item.digest.as_str()))
        {
            continue;
        }
        other_client_count += 1;
        total_bytes = total_bytes.saturating_add(item.length);
    }
    UnsavedSummary {
        count: local_owed.len() + other_client_count,
        other_client_count,
        total_bytes,
        moved_bytes,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EndWaitUpdate {
    Waiting,
    StalledOnce(Duration),
    Resumed,
}

/// Tracks byte/output progress during `cozy machine end` strictly for logging/notifying ONCE on a
/// stall and once on resumption (`cl-1374` §5). NEVER releases the rental or gives up outputs.
struct EndWaitTracker {
    last_progress_at: tokio::time::Instant,
    last_snapshot: Option<(usize, u64)>,
    stall_notice_after: Duration,
    stall_notified: bool,
}

impl EndWaitTracker {
    fn new(now: tokio::time::Instant, stall_notice_after: Duration) -> Self {
        Self {
            last_progress_at: now,
            last_snapshot: None,
            stall_notice_after,
            stall_notified: false,
        }
    }

    fn is_stalled(&self) -> bool {
        self.stall_notified
    }

    fn observe(
        &mut self,
        summary: &UnsavedSummary,
        pod_reachable: bool,
        now: tokio::time::Instant,
    ) -> EndWaitUpdate {
        let snapshot = (summary.count, summary.moved_bytes);
        let progressed = match self.last_snapshot {
            None => true,
            Some((prev_count, prev_moved)) => {
                summary.count < prev_count
                    || (summary.count == prev_count && summary.moved_bytes > prev_moved)
            }
        };
        self.last_snapshot = Some(snapshot);
        if progressed {
            self.last_progress_at = now;
            if self.stall_notified {
                self.stall_notified = false;
                return EndWaitUpdate::Resumed;
            }
        }
        let silent_for = now.saturating_duration_since(self.last_progress_at);
        if !self.stall_notified && (!pod_reachable || silent_for >= self.stall_notice_after) {
            self.stall_notified = true;
            return EndWaitUpdate::StalledOnce(silent_for);
        }
        EndWaitUpdate::Waiting
    }

    /// One-shot wakeup for the single stall notification; `None` once notified so the wait loop
    /// performs zero periodic polling while stalled (`cl-1374` §5).
    fn next_stall_notice(&self) -> Option<tokio::time::Instant> {
        (!self.stall_notified).then(|| self.last_progress_at + self.stall_notice_after)
    }
}

fn format_waiting_status(
    local_owed: &[crate::outputs::Owed],
    summary: &UnsavedSummary,
) -> Option<String> {
    if summary.other_client_count > 0 && local_owed.is_empty() {
        let noun = if summary.other_client_count == 1 { "output" } else { "outputs" };
        return Some(format!(
            "{} {noun} ({}) from another computer not saved yet; `--force` gives them up",
            summary.other_client_count,
            crate::bytes(summary.total_bytes as f64)
        ));
    }
    None
}

fn format_stall_notice(
    summary: &UnsavedSummary,
    stalled_for: Duration,
    pod_reachable: bool,
    pod_locked: bool,
    hourly_micros: Option<i64>,
) -> String {
    let noun = if summary.count == 1 { "output" } else { "outputs" };
    let billing = match hourly_micros {
        Some(micros) => format!("still billing ${:.2}/h", micros as f64 / 1e6),
        None => "still billing".to_owned(),
    };
    let why = if !pod_reachable {
        "machine unreachable (reconnecting)".to_owned()
    } else if pod_locked {
        "rental vault is locked (waiting for unlock)".to_owned()
    } else if summary.other_client_count > 0 && summary.other_client_count == summary.count {
        "waiting for another computer to save them".to_owned()
    } else {
        let mins = (stalled_for.as_secs() / 60).max(1);
        format!("no bytes for {mins} min")
    };
    let count = summary.count.max(1);
    let size = if summary.total_bytes > 0 {
        format!(" ({})", crate::bytes(summary.total_bytes as f64))
    } else {
        String::new()
    };
    format!("{count} {noun}{size} not saved, {why}; {billing}; `--force` gives them up")
}

/// The key a rental's end is asked under: one end per rental, asked again under the same key.
fn end_key(rental_id: &str) -> String {
    format!("end-{rental_id}")
}

/// An end ask as recorded: whether it waits for its machine's runs' outputs to land first, and
/// whether it passes on the machine's own release (`by_pod`) rather than this computer's end. One
/// recorded before ends waited (an empty body) does neither.
#[derive(serde::Serialize, serde::Deserialize, Default)]
struct EndBody {
    wait: bool,
    #[serde(default)]
    by_pod: bool,
}

impl EndBody {
    fn of(ask: &Ask) -> Self {
        serde_json::from_slice(&ask.body).unwrap_or_default()
    }
}

/// An event that may change what a machine's runs owe this computer: an output added, done or
/// landed, or a run settled.
/// Whether `event` can change an owed output or byte-transfer progress (`outputs_landed`, `cl-1374` §5).
fn exports(event: &api::calcifer::Event) -> bool {
    use api::calcifer::Event;
    !matches!(
        event,
        Event::Log { .. }
            | Event::Call { .. }
            | Event::Progress { .. }
            | Event::Waiting { .. }
            | Event::OutputDelta { .. }
            | Event::OutputTextDelta { .. }
    )
}

/// One job a rental is placed for, as its Hub places it: a published function's `(package, release)` (none: local code, which the Hub
/// can't place), its lane and GPUs (0: the Hub's pick). A run is one; a render sends several (cl-1066).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Placing {
    pub release: Option<(String, String)>,
    pub function: String,
    pub lane: String,
    pub gpus: u32,
}

impl Placing {
    /// What a run of `spec` is placed by.
    pub(crate) fn of(spec: &v1::RunSpec) -> Self {
        let release = match &spec.source {
            Some(v1::Source::Release(release)) => Some((release.package.clone(), release.release.clone())),
            _ => None,
        };
        Self { release, function: spec.entrypoint.clone(), lane: spec.lane.clone(), gpus: spec.gpus }
    }
}

/// Where a Hub places a run: the product, its GPU count, why in words, and other machines.
#[derive(Default)]
struct Placed {
    sku: String,
    /// Its card (`RTX 4090`), and how long a rental of it took to serve lately, by its Hub.
    card: String,
    boot_ms: Option<i64>,
    /// The weights a run fetches there.
    weight_bytes: u64,
    gpus: Option<u32>,
    /// Each of its GPUs' memory.
    vram_gb: u32,
    /// The disk the Hub priced the pick at (sized for the weights the run fetches), as large as
    /// any fallback's: the rental asks for it.
    disk_gb: Option<u32>,
    fallbacks: Vec<types::RentalFallback>,
    why: String,
    alternatives: Vec<Alternative>,
    /// What the Hub's placement said.
    warnings: Vec<String>,
}

/// Two machines beside the pick, against it: the cheapest per run and the fastest, each when it
/// is not the pick, filled from the Hub's order. None from a Hub that names no speeds.
fn alternatives(machines: &[types::RentalPlacementMachine]) -> Vec<Alternative> {
    let Some((top, rest)) = machines.split_first() else {
        return vec![];
    };
    let (Some(speed), Some(_)) = (top.speed, top.run_cost) else {
        return vec![];
    };
    let by = |key: fn(&types::RentalPlacementMachine) -> f64| {
        rest.iter().enumerate().min_by(|a, b| key(a.1).total_cmp(&key(b.1))).map(|(i, _)| i)
    };
    let cheapest = by(|m| m.run_cost.unwrap_or(f64::MAX)).filter(|&i| rest[i].run_cost < top.run_cost);
    let fastest = by(|m| -m.speed.unwrap_or(0.0)).filter(|&i| rest[i].speed > top.speed);
    let mut picked: Vec<(usize, &str)> = vec![];
    for (i, label) in [(cheapest, "cheaper per run"), (fastest, "faster")] {
        if let Some(i) = i.filter(|i| !picked.iter().any(|(p, _)| p == i)) {
            picked.push((i, label));
        }
    }
    for i in 0..rest.len() {
        if picked.len() < 2 && !picked.iter().any(|(p, _)| *p == i) {
            picked.push((i, ""));
        }
    }
    picked
        .into_iter()
        .map(|(i, label)| {
            let m = &rest[i];
            Alternative {
                sku: m.name.clone(),
                gpus: u32::try_from(m.accelerator_count).unwrap_or(1),
                label: label.into(),
                time: m.speed.filter(|s| *s > 0.0).map_or(0.0, |s| speed / s),
                usd_micros_per_hour: m.price_usd_micros_per_hour,
            }
        })
        .collect()
}

/// A rent ask as recorded: the exact request the Hub gets, and the quote it is held to.
#[derive(serde::Serialize, serde::Deserialize)]
struct RentBody {
    request: types::RentalRequest,
    quote: types::RentalQuote,
    /// `cozy machine end` stopped it.
    #[serde(default)]
    stopped: bool,
    /// Owned by a project run or render walk (cl-1367): its run/render is never stored in state.db (cl-1066).
    #[serde(default)]
    project_owned: bool,
}

fn is_project_order(ask: &Ask) -> bool {
    ask.run.is_none()
        && (ask.key.starts_with("run-")
            || ask.key.starts_with("render-")
            || RentBody::of(ask).is_ok_and(|body| body.project_owned))
}

/// Why a stopped order ended when no pod was placed.
const STOPPED: &str = "The order was stopped before the Hub answered (you ended it, its run ended, or its project was locked). Nothing is billed for it.";
/// Why a stopped order ended after the Hub had already placed a pod (which Cozy then ended).
const STOPPED_ENDED_POD: &str = "The order was stopped after the Hub placed a pod (you ended it, its run ended, or its project was locked); that pod was ended.";

/// One ask in flight: its loop's place, and what was said of it, are gone with it.
struct Asking<'a>(&'a Machines, &'a str);

impl Drop for Asking<'_> {
    fn drop(&mut self) {
        lock(&self.0.asking).remove(self.1);
        lock(&self.0.unanswered).remove(self.1);
    }
}

/// The answer to asking again for an order still being asked: it, and no second one.
fn order_pending(ask: &Ask) -> Error {
    let name = ask.machine.as_deref().unwrap_or(&ask.key);
    Error::new(
        Kind::Unavailable,
        "rental_order_pending",
        format!("{name} is already on order and the Hub ({}) hasn't answered yet, so Cozy didn't place a second one.", ask.hub),
    )
    .remedy("End it if you don't want it.")
    .next(format!("cozy machine end {name}"))
}

impl RentBody {
    fn of(ask: &Ask) -> Result<Self, Error> {
        serde_json::from_slice(&ask.body).map_err(|e| internal(format!("the recorded ask: {e}")))
    }
}

fn quote_of(quote: &types::RentalQuote) -> Quote {
    let expected = &quote.expected_price;
    Quote {
        usd_micros_per_hour: quote.price_usd_micros_per_hour,
        disk_gb: u32::try_from(quote.container_disk_gb).unwrap_or_default(),
        expected_hours: expected.hours,
        expected_download_gb: u32::try_from(expected.download_gb).unwrap_or_default(),
        expected_total_usd_micros: expected.total_usd_micros,
        agreed: Agreed { usd_micros_per_hour: quote.price_usd_micros_per_hour },
        warnings: quote.warnings.clone(),
        provider: quote.provider.clone().filter(|p| !p.is_empty()),
        datacenter: quote.datacenter.clone().filter(|d| !d.is_empty()),
    }
}

/// A Hub's failure as the API answers it, naming the Hub.
pub(crate) fn hub_refusal(origin: &str, e: ::api::hub::Error) -> Error {
    let mut error = e.refusal(|| login(origin));
    error.message = format!("{origin}: {}", error.message);
    error
}

/// `cozy login` for the Hub at `origin`, spelled by the config as it is now.
pub(crate) fn login(origin: &str) -> String {
    config::load_daemon(None).map(|loaded| loaded.config).unwrap_or_default().login(origin)
}

/// A refusal in one line, in words: what an ask records. A refused sign-in says what to do about it.
fn said(error: &Error) -> String {
    match error.kind {
        Kind::Credential => format!("{} (sign in to the Hub again)", error.message.trim_end_matches('.')),
        _ => error.message.clone(),
    }
}

/// A refusal as a run's reason.
pub(crate) fn reason(error: Error) -> Reason {
    let error = error.into_inner();
    Reason { message: error.message, code: error.code, next: error.next, ..Default::default() }
}

/// What a rental's Hub said of a machine that did not answer, once acted on.
pub(crate) enum Word {
    /// It ended here, for this cause.
    Gone(String),
    /// Its Hub is ending it (its provider stopped it, or it was released): why.
    Closing(String),
    /// It serves at a new address, now recorded and followed.
    Moved,
    /// Its Hub says its provider has not stopped it.
    Up,
    /// Its Hub says it is on its way, with no address yet.
    Booting,
    /// Its Hub is placing it on another host: the address it had is forgotten, its runs are back in the queue, and its boot is
    /// followed (th-405).
    Replaced,
}

/// Why a rental's runs left the host its Hub replaced, as their logs say it (`Store::requeue_machine`).
fn replaced_why(name: &str, rental: &types::Rental) -> String {
    match rental.boot.as_ref().and_then(|boot| boot.replanned_from.as_ref()).map(|from| from.failure_code.as_str()) {
        Some(SLOW_LINK) => format!("{name}'s host downloaded too slowly, so its Hub is moving it to another"),
        Some(code) => format!("{name}'s Hub is moving it to another host ({code})"),
        None => format!("{name}'s Hub is moving it to another host"),
    }
}

/// The Hub's code for an attempt whose machine measured its first download under the floor (th-405).
const SLOW_LINK: &str = "host_link_slow";

/// Why a rental is ending, by its Hub's word (Paul 11-17: a rental is up, ending or ended, never offline in between): its
/// provider stopped it, and the Hub destroys it (cl-1203; `degraded` is an older Hub's stopped rental), or its Hub is ending it.
fn closing(rental: &types::Rental) -> Option<String> {
    match rental.state.as_str() {
        // An older Hub's stopped rental (before th-404), which the Hub now releases.
        "degraded" => Some(format!("{} stopped it", rental.provider.as_deref().filter(|p| !p.is_empty()).unwrap_or("its provider"))),
        "release_requested" if rental.release_cause.as_deref() == Some("provider_stopped") => Some(cause(rental)),
        "release_requested" => Some(format!("the Hub is ending it ({})", cause(rental))),
        _ => None,
    }
}

/// When a rental on its way should serve, on this computer's clock (cl-915): when its Hub expects it from its provider and card's
/// boots and the phase it's in, else a typical boot from its attempt's start (its order's, before one); never before its image's pull
/// can end. One past that is expected to take as long again as it's overdue. None: it ended or was stopped, or its Hub has had no pod for
/// it a minute (no stock): not coming by any time known.
fn ready_at(rental: &types::Rental, now: i64) -> Option<i64> {
    if gone(&rental.state) || closing(rental).is_some() {
        return None;
    }
    let ordered = ms(&rental.created_at).unwrap_or(now);
    if rental.state == "pending_acquisition" && (rental.detail.as_deref().is_some_and(|d| !d.is_empty()) || now - ordered > NO_STOCK_MS) {
        return None;
    }
    let boot = rental.boot.as_ref();
    let started = boot.and_then(|b| ms(b.started_at.as_deref()?)).unwrap_or(ordered);
    let expected = boot.and_then(|b| ms(b.expected_ready_at.as_deref()?)).unwrap_or(started + BOOT_MS);
    let pulled = boot.and_then(|b| b.pull.as_ref()?.remaining_seconds).filter(|s| s.is_finite()).map_or(now, |s| now + (s * 1e3) as i64);
    let expected = expected.max(pulled);
    Some(match expected > now {
        true => expected,
        false => now + (now - expected).max(OVERDUE_MS),
    })
}

/// The Hub has no pod for this order yet: none can be bought now, or it is placing it again.
fn no_pod_yet(rental: &types::Rental) -> bool {
    rental.state == "pending_acquisition" || rental.boot.as_ref().is_some_and(|boot| boot.state == "replanning")
}

/// The Hub has proven the pod gone.
fn gone(state: &str) -> bool {
    matches!(state, "failed" | "released")
}

/// Why an ended rental ended: who released it, else the Hub's word for the order. Its last
/// attempt's failure comes last: an order that failed placing again failed for its own cause
/// (rent-3856416f's attempt found no capacity; the order then found no offer at its price).
fn cause(rental: &types::Rental) -> String {
    let given = |text: &Option<String>| text.clone().filter(|t| !t.is_empty());
    if rental.release_cause.as_deref() == Some("provider_stopped") {
        return format!("{} stopped it", rental.provider.as_deref().filter(|p| !p.is_empty()).unwrap_or("its provider"));
    }
    given(&rental.release_cause)
        .or_else(|| given(&rental.detail))
        .or_else(|| rental.failure.as_ref().map(|f| f.code.clone()))
        .unwrap_or_else(|| format!("the Hub says it {}", rental.state))
}

/// What a rental is said as while its name is a handle (Paul 11-12: the GPU's name as soon as it has one, never the
/// rental's id): booting or ending with the name it was ordered under, or adopted under its id, and booting on a host
/// other than the one its name is (placed again, it's another machine). `Renting an RTX 4090…`, `Renting 2× H100…`.
fn placeholder(machine: &Machine, rental: Option<&types::Rental>, ordered: Option<&types::RentalRequest>) -> Option<String> {
    let handle = machine.name.starts_with(HANDLE) || machine.rental_id.as_deref().is_some_and(|id| id.eq_ignore_ascii_case(&machine.name));
    let elsewhere = rental.is_some_and(|rental| hub_name(rental).as_deref() != Some(machine.name.as_str()));
    let unnamed = match machine.state {
        MachineState::Booting => handle || elsewhere,
        MachineState::Ending => handle,
        _ => false,
    };
    if machine.kind != MachineKind::Rental || !unnamed {
        return None;
    }
    let sku = (rental.and_then(|rental| rental.sku.clone()))
        .or_else(|| ordered.map(|request| request.sku.clone()))
        .or_else(|| rental.map(|rental| rental.requested_accelerator_model.clone()))
        .filter(|sku| !sku.is_empty())?;
    let gpus = (rental.map(|rental| rental.accelerator_count))
        .or_else(|| ordered.and_then(|request| request.accelerator_count))
        .unwrap_or(1);
    let what = sku.replace(['-', '_'], " ").to_uppercase();
    Some(match gpus {
        2.. => format!("Renting {gpus}× {what}…"),
        _ if what.starts_with(['A', 'E', 'F', 'H', 'I', 'L', 'M', 'N', 'O', 'R', 'S', 'X', '8']) => format!("Renting an {what}…"),
        _ => format!("Renting a {what}…"),
    })
}

/// The name the Hub gave the pod, when a machine can carry it.
fn hub_name(rental: &types::Rental) -> Option<String> {
    rental
        .machine_name
        .as_deref()
        .map(str::to_ascii_lowercase)
        .filter(|name| crate::machines::valid_name(name).is_ok())
}

/// A ready rental's address and pinned leaf, once the Hub publishes all of them.
fn endpoint(rental: &types::Rental) -> Option<Endpoint> {
    if rental.state != "ready" {
        return None;
    }
    let present = |field: &Option<String>| field.clone().filter(|v| !v.is_empty());
    Some(Endpoint {
        worker_id: present(&rental.worker_id)?,
        address: present(&rental.worker_address)?,
        addresses: vec![],
        pin: pin_of(rental.cert_pem.as_deref()?)?,
    })
}

/// A booting rental's phase, for people: a pending one's is why it is not bought yet (`waiting for
/// capacity: …`), as its Hub says. Between attempts the Hub places the order again: the attempt it
/// replaced failed, not the order, so a phase never carries that failure's code (cl-714: a renter's
/// retry loop read `provider.no_capacity` here as the order's end); `attempt.replaced` keeps it.
fn boot_phase(rental: &types::Rental) -> Option<String> {
    let boot = rental.boot.as_ref();
    let replaced = boot.filter(|b| b.state == "replanning").and_then(|b| b.replanned_from.as_ref());
    let pending = rental.detail.as_deref().filter(|d| {
        rental.state == "pending_acquisition" && !d.is_empty() && replaced.is_none_or(|r| r.failure_code != *d)
    });
    if let (Some(boot), Some(replaced)) = (boot, replaced) {
        let again = match replaced.failure_code == SLOW_LINK {
            true => format!("moving to a faster host (attempt {})", boot.attempt),
            false => format!("finding another machine (attempt {})", boot.attempt),
        };
        return Some(match pending {
            Some(why) => format!("{again}: {why}"),
            None => again,
        });
    }
    let words: Vec<&str> = [
        Some(pending.unwrap_or(rental.state.as_str())),
        boot.and_then(|b| b.phase.as_deref()),
        boot.and_then(|b| b.activity.as_deref()),
    ]
    .into_iter()
    .flatten()
    .filter(|w| !w.is_empty())
    .collect();
    // A boot that stands still is shown standing, by the Hub's clock: its renter decides.
    let still = boot
        .and_then(|b| Some(ms(&b.observed_at)? - ms(b.last_progress_at.as_deref()?)?))
        .map(|ms| ms / 60_000)
        .filter(|minutes| *minutes > 0)
        .map(|minutes| format!(" (no progress for {minutes}m)"));
    let pull = boot.and_then(|b| b.pull.as_ref()).and_then(pull_words);
    (!words.is_empty()).then(|| words.join(": ") + &pull.unwrap_or_default() + &still.unwrap_or_default())
}

/// The image pull as its Hub measured it, where its provider's log lets it: the bytes of the layers
/// in flight (not the image's), and a lower bound on what those have left of the pull alone.
fn pull_words(pull: &types::RentalPull) -> Option<String> {
    if !pull.observable {
        return None;
    }
    let (doing, done, total, rate) = match pull.download_total_bytes > 0 {
        true => ("", pull.download_bytes, pull.download_total_bytes, pull.download_bytes_per_second),
        false => ("extracting ", pull.extract_bytes, pull.extract_total_bytes, pull.extract_bytes_per_second),
    };
    let mut text = format!(" {doing}{} of {}", crate::bytes(done as f64), crate::bytes(total as f64));
    if let Some(rate) = rate.filter(|rate| *rate > 0.0) {
        text += &format!(", {}/s", crate::bytes(rate));
    }
    if let Some(left) = pull.remaining_seconds.filter(|left| left.is_finite()) {
        text += &format!(", at least {left:.0}s left");
    }
    text += &format!(", {} of {} layers", pull.layers_complete, pull.layers_observed);
    Some(text)
}

/// The attempt a booting rental is on, and the one it replaced.
fn attempt(rental: &types::Rental) -> Option<Attempt> {
    let boot = rental.boot.as_ref()?;
    Some(Attempt {
        number: boot.attempt,
        state: boot.state.clone(),
        started_at_ms: boot.started_at.as_deref().and_then(ms),
        last_progress_at_ms: boot.last_progress_at.as_deref().and_then(ms),
        observed_at_ms: ms(&boot.observed_at)?,
        replaced: boot.replanned_from.as_ref().and_then(|r| {
            Some(Replaced { number: r.attempt, failure: r.failure_code.clone(), ended_at_ms: ms(&r.ended_at)? })
        }),
    })
}

/// The rental's one price an hour, the Hub's.
fn hourly(rental: &types::Rental) -> i64 {
    rental.hourly_rate_usd_micros
}

fn view(rental: &types::Rental, sku: Option<String>) -> Rental {
    Rental {
        // The Hub names the machine bought, which may be a fallback of the one asked.
        sku: rental.sku.clone().filter(|s| !s.is_empty()).or(sku)
            .unwrap_or_else(|| rental.requested_accelerator_model.clone()),
        accelerator: rental.requested_accelerator_model.clone(),
        gpus: u32::try_from(rental.accelerator_count).unwrap_or_default(),
        usd_micros_per_hour: hourly(rental),
        spend_usd_micros: Some(rental.spend_usd_micros),
        spend_basis: Some(rental.spend_basis.clone()).filter(|b| !b.is_empty()),
        rented_at_ms: ms(&rental.created_at).unwrap_or_default(),
        ended_at_ms: rental.ended_at.as_deref().and_then(ms),
        disk_gb: u32::try_from(rental.container_disk_gb).unwrap_or_default(),
        failure: rental.failure.as_ref().map(|f| f.code.clone()),
        placement_note: rental.placement_note.clone().filter(|n| !n.is_empty()),
        unreachable_since_ms: rental.unreachable_since.as_deref().and_then(ms),
        base_worker_image_digest: Some(rental.base_worker_image_digest.clone())
            .filter(|d| !d.is_empty()),
        ssh: rental.ssh_address.clone().filter(|a| !a.is_empty()),
        ssh_key: rental.development,
        provider: rental.provider.clone().filter(|p| !p.is_empty()),
        datacenter: rental.datacenter.clone().filter(|d| !d.is_empty()),
        nfs_drive: rental.nfs_drive,
    }
}

/// A render's one rental (cl-1066), as its quote placed it: kept with the render's ask in its project's journal, and ordered by its walk.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct RenderOrder {
    pub sku: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpus: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disk_gb: Option<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fallbacks: Vec<types::RentalFallback>,
    pub agreed: Agreed,
}

/// Whether the render a rental is ordered for is over (cl-1066): its walk's answer, read as the order is asked.
pub(crate) type Over = Arc<dyn Fn() -> bool + Send + Sync>;

/// Resolve the effective SSH public key for a rental:
/// - Enforces `use_ssh => dev_mode` loudly.
/// - Preserves any explicit `requested` SSH public key override (e.g. `--ssh <file>`).
/// - When `requested` is absent and `dev_mode && use_ssh`, reads and validates the user's default
///   OpenSSH public key from `user_home/.ssh/` (`id_ed25519.pub`, `id_ecdsa.pub`, `id_rsa.pub`).
fn resolve_rental_ssh_key(
    requested: Option<String>,
    dev_mode: bool,
    use_ssh: bool,
    user_home: &std::path::Path,
) -> Result<Option<String>, Error> {
    config::validate_dev_ssh(dev_mode, use_ssh)?;
    if let Some(key) = requested.and_then(|value| {
        let trimmed = value.trim();
        (!trimmed.is_empty()).then(|| trimmed.to_owned())
    }) {
        return Ok(Some(key));
    }
    if dev_mode && use_ssh {
        let (_path, key) = config::read_default_ssh_public_key(user_home)?;
        return Ok(Some(key));
    }
    Ok(None)
}

/// Normalize an explicit rental image override (`--image`); empty or whitespace-only values
/// normalize to `None`.
fn resolve_rental_image(requested: Option<String>) -> Option<String> {
    requested.and_then(|value| {
        let trimmed = value.trim();
        (!trimmed.is_empty()).then(|| trimmed.to_owned())
    })
}

/// The machine a rent asks for, beyond its SKU, and the most its renter agreed to pay.
#[derive(Default)]
pub(crate) struct Shape {
    pub gpus: Option<u32>,
    pub disk_gb: Option<u32>,
    /// The one provider to buy from: dev-only `--provider`.
    pub provider: Option<String>,
    pub agreed: Option<Agreed>,
    /// Machines the Hub may buy instead, in order, at or below the asked one's price.
    pub fallbacks: Vec<types::RentalFallback>,
    /// An OpenSSH public key root logs in with.
    pub ssh_key: Option<String>,
    /// Optional worker container image override (`--image` or `COZY_RENTAL_IMAGE`).
    pub image: Option<String>,
}

/// The disk a rental asks for when its renter names none (Paul, 11-16: "300GB worker discs by default"). Asked for, it is
/// bought whatever it adds to the price; a host that offers less gets its largest, which the quote says.
pub(crate) const DISK_GB: u32 = 300;

/// What an order's name begins with: a handle Calcifer mints, shown as its [`placeholder`] until its Hub names the host.
const HANDLE: &str = "rent-";

/// The Hub's request for renting `sku` in `shape`, under a fresh alias and FIPS 204 `ML-DSA-65` signing key.
fn request(sku: &str, shape: Shape) -> (types::RentalRequest, String, MlDsa65Keypair) {
    let mut random = [0; 36];
    getrandom::fill(&mut random).expect("the OS provides randomness");
    let alias = format!("{HANDLE}{}", hex::encode(&random[..4]));
    let signer = MlDsa65Keypair::generate().expect("ML-DSA-65 rental signing key");
    let request = types::RentalRequest {
        accelerator_count: shape.gpus.map(i64::from),
        container_disk_gb: Some(i64::from(shape.disk_gb.unwrap_or(DISK_GB))),
        creator_public_key: URL_SAFE_NO_PAD.encode(signer.public_key()),
        fallbacks: shape.fallbacks,
        // The Hub holds a media plane's token hash; machines serve bytes over Read instead.
        media_token_sha256: hex::encode(Sha256::digest(&random[4..36])),
        name: alias.clone(),
        provider: shape.provider,
        sku: sku.to_owned(),
        development: shape.ssh_key.map(|ssh_public_key| types::RentalDevelopment { ssh_public_key }),
        max_usd_micros_per_hour: shape.agreed.map(|agreed| agreed.usd_micros_per_hour),
        image: resolve_rental_image(shape.image),
    };
    (request, alias, signer)
}

/// The UTC day of a unix-ms instant, `2026-10-30`.
fn utc_day(ms: i64) -> String {
    let at = jiff::Timestamp::from_millisecond(ms);
    at.map_or_else(|_| "?".into(), |at| at.to_zoned(jiff::tz::TimeZone::UTC).date().to_string())
}

fn sku_refusal(sku: &str, gpus: u32, status: &types::RentalSkuStatus) -> Error {
    let (ask, retry) = match gpus {
        1 => (sku.to_string(), format!("cozy machine rent {sku}")),
        _ => (format!("{sku} ×{gpus}"), format!("cozy machine rent {sku} --gpus {gpus}")),
    };
    if !status.known {
        return Error::new(
            Kind::Validation,
            "sku_unknown",
            format!("The Hub doesn't rent a machine called {sku:?}, so nothing was rented."),
        )
        .next("cozy machine rent");
    }
    // The Hub's reason, of the offer that frees first; an older Hub gives none.
    let why = match status.held_for.as_deref() {
        Some("no_capacity") => "isn't available from any provider Cozy can buy from",
        Some("failed_boot") => "is paused after a recent failed start",
        _ => "is paused",
    };
    let held = match status.unavailable_reason.as_deref() {
        Some("cooldown") => Some((
            "sku_cooldown",
            match &status.retry_after {
                Some(at) => format!("{ask} {why}. Try again after {at}."),
                None => format!("{ask} {why}. Try again shortly."),
            },
        )),
        Some("retry_in_progress") => Some((
            "sku_retry_in_progress",
            format!("{ask} {why} while another rental retries it. Try again once that one finishes."),
        )),
        _ => None,
    };
    if let Some((code, message)) = held {
        return Error::new(Kind::Capacity, code, message).next(retry).next("cozy machine rent");
    }
    let mut message = format!("No provider has {ask} right now, so nothing was rented.");
    if let Some(at) = &status.last_seen_at {
        message += &format!(" It was last offered at {at}.");
    }
    let offered: Vec<String> = (status.sku.iter())
        .flat_map(|s| &s.widths)
        .map(|w| w.accelerator_count.to_string())
        .collect();
    let error = match offered.first() {
        Some(first) => {
            message += &format!(" {sku} is available now with {} GPUs.", offered.join(" or "));
            Error::new(Kind::Capacity, "sku_out_of_stock", message).next(format!("cozy machine rent {sku} --gpus {first}"))
        }
        None => Error::new(Kind::Capacity, "sku_out_of_stock", message).next(retry),
    };
    error.next("cozy machine rent")
}

/// An RFC 3339 time of the Hub's, in unix milliseconds.
fn ms(at: &str) -> Option<i64> {
    at.parse::<jiff::Timestamp>().ok().map(|at| at.as_millisecond())
}

/// Strictly checks that `path` is a regular `rental-*.pem` file directly inside `home.keys()`.
/// Guarantees identity keys (`owner.pem`, `peers.json`, `device-*.json`) and external files can
/// never be unlinked by rental cleanup.
fn is_rental_pem_in_keys_dir(home: &Home, path: &std::path::Path) -> bool {
    path.parent() == Some(home.keys().as_path())
        && path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.starts_with("rental-") && name.ends_with(".pem"))
        && std::fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_file())
}

fn remove_rental_key_if_unprotected(
    home: &Home,
    path: &std::path::Path,
    protected_keys: &std::collections::HashSet<std::path::PathBuf>,
) {
    if !protected_keys.contains(path) && is_rental_pem_in_keys_dir(home, path) {
        let _ = std::fs::remove_file(path);
    }
}

/// Strictly checks that `path` is a regular `*.known_hosts` file directly inside `home.ssh()`.
/// Prevents symlinks or path-traversal rental IDs from ever unlinking files outside `home.ssh()`.
fn is_ssh_known_hosts_in_ssh_dir(home: &Home, path: &std::path::Path) -> bool {
    path.parent() == Some(home.ssh().as_path())
        && path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.ends_with(".known_hosts"))
        && std::fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_file())
}

fn remove_ssh_known_hosts_if_unprotected(
    home: &Home,
    rental_id: &str,
    protected_ids: &std::collections::HashSet<String>,
) {
    if protected_ids.contains(rental_id) {
        return;
    }
    let path = home.ssh_known_hosts(rental_id);
    if is_ssh_known_hosts_in_ssh_dir(home, &path) {
        let _ = std::fs::remove_file(&path);
    }
}

/// Sweeps `home.keys()` for orphaned `rental-*.pem` files and `home.ssh()` for orphaned
/// `*.known_hosts` files not in the active/pending protected sets.
fn prune_orphan_rental_files(
    home: &Home,
    protected_keys: &std::collections::HashSet<std::path::PathBuf>,
    protected_ids: &std::collections::HashSet<String>,
) {
    if let Ok(entries) = std::fs::read_dir(home.keys()) {
        for entry in entries.flatten() {
            let path = entry.path();
            remove_rental_key_if_unprotected(home, &path, protected_keys);
        }
    }
    if let Ok(entries) = std::fs::read_dir(home.ssh()) {
        for entry in entries.flatten() {
            let path = entry.path();
            if is_ssh_known_hosts_in_ssh_dir(home, &path)
                && let Some(rental_id) = path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .and_then(|name| name.strip_suffix(".known_hosts"))
                && !protected_ids.contains(rental_id)
            {
                let _ = std::fs::remove_file(&path);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rental_ssh_key_enforces_dev_mode_auto_attaches_default_pub_and_honors_explicit_override() {
        let dir = tempfile::tempdir().unwrap();
        let ssh_dir = dir.path().join(".ssh");
        std::fs::create_dir_all(&ssh_dir).unwrap();

        // Default `dev_mode = false, use_ssh = false` -> `None`.
        assert_eq!(resolve_rental_ssh_key(None, false, false, dir.path()).unwrap(), None);

        // `use_ssh = true` without `dev_mode = true` fails loudly even with an explicit key.
        let err = resolve_rental_ssh_key(None, false, true, dir.path()).unwrap_err();
        assert_eq!(err.code, "use_ssh_requires_dev_mode");

        // `dev_mode = true, use_ssh = true` with no `.pub` key fails clearly.
        let missing = resolve_rental_ssh_key(None, true, true, dir.path()).unwrap_err();
        assert_eq!(missing.code, "ssh_key_missing");

        // Falls back to `id_rsa.pub` when `id_ed25519.pub` is absent.
        let rsa_pub = "ssh-rsa AAAAB3NzaC1yc2EAAAADAQABAAABAQCtest rsa@local";
        std::fs::write(ssh_dir.join("id_rsa.pub"), format!("{rsa_pub}\n")).unwrap();
        assert_eq!(
            resolve_rental_ssh_key(None, true, true, dir.path()).unwrap().as_deref(),
            Some(rsa_pub)
        );

        // Prefers `id_ed25519.pub` over `id_rsa.pub` and attaches it onto the rental request.
        let ed_pub = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAItest ed25519@local";
        std::fs::write(ssh_dir.join("id_ed25519.pub"), format!("{ed_pub}\n")).unwrap();
        let auto_key = resolve_rental_ssh_key(None, true, true, dir.path()).unwrap();
        assert_eq!(auto_key.as_deref(), Some(ed_pub));
        let (req, _, _) = request(
            "rtx-5090",
            Shape { ssh_key: auto_key, ..Shape::default() },
        );
        assert_eq!(
            req.development.as_ref().map(|d| d.ssh_public_key.as_str()),
            Some(ed_pub)
        );

        // Explicit `ssh_key` override always wins over default `.pub`.
        let explicit = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIcustom custom@host";
        assert_eq!(
            resolve_rental_ssh_key(Some(explicit.into()), true, true, dir.path()).unwrap().as_deref(),
            Some(explicit)
        );
        assert_eq!(
            resolve_rental_ssh_key(Some(explicit.into()), false, false, dir.path()).unwrap().as_deref(),
            Some(explicit)
        );

        // Private key mistakenly placed in `id_ed25519.pub` is refused.
        std::fs::write(
            ssh_dir.join("id_ed25519.pub"),
            "-----BEGIN OPENSSH PRIVATE KEY-----\nabc\n-----END OPENSSH PRIVATE KEY-----\n",
        )
        .unwrap();
        let bad = resolve_rental_ssh_key(None, true, true, dir.path()).unwrap_err();
        assert_eq!(bad.code, "ssh_key_invalid");
    }

    #[test]
    fn rental_request_forwards_explicit_image_and_omits_when_unset() {
        // Unset -> `image: None` and omitted on the wire.
        let (req_none, _, _) = request("rtx-5090", Shape::default());
        assert_eq!(req_none.image, None);
        let wire_none = serde_json::to_value(&req_none).unwrap();
        assert!(wire_none.get("image").is_none());

        // Whitespace-only -> treated as unset.
        let (req_blank, _, _) = request(
            "rtx-5090",
            Shape {
                image: Some("   ".into()),
                ..Shape::default()
            },
        );
        assert_eq!(req_blank.image, None);

        // Explicit `shape.image` is forwarded cleanly.
        let (req_explicit, _, _) = request(
            "rtx-5090",
            Shape {
                image: Some("strassen-cu132-custom".into()),
                ..Shape::default()
            },
        );
        assert_eq!(req_explicit.image.as_deref(), Some("strassen-cu132-custom"));
        let wire_explicit = serde_json::to_value(&req_explicit).unwrap();
        assert_eq!(wire_explicit["image"], "strassen-cu132-custom");
    }

    fn owed_item(number: u64, length: u64, moved: u64) -> crate::outputs::Owed {
        crate::outputs::Owed {
            number,
            name: "image".into(),
            index: 0,
            length,
            moved,
            digest: format!("sha256:{number:064x}"),
        }
    }

    #[test]
    fn end_wait_tracker_never_releases_at_5m_stall_or_30m_trickle_and_logs_once() {
        let t0 = tokio::time::Instant::now();
        let mut tracker = EndWaitTracker::new(t0, Duration::from_secs(60));
        let stuck = merge_unsaved_summary(&[owed_item(1, 20 << 30, 128)], &[]);

        // Initial observation: still waiting, schedules single one-shot stall notice.
        assert_eq!(tracker.observe(&stuck, true, t0), EndWaitUpdate::Waiting);
        assert_eq!(tracker.next_stall_notice(), Some(t0 + Duration::from_secs(60)));

        // At 59s: still waiting.
        assert_eq!(
            tracker.observe(&stuck, true, t0 + Duration::from_secs(59)),
            EndWaitUpdate::Waiting
        );

        // At 60s: notifies ONCE (never releases!), and disables further timer wakes (zero polling).
        assert_eq!(
            tracker.observe(&stuck, true, t0 + Duration::from_secs(60)),
            EndWaitUpdate::StalledOnce(Duration::from_secs(60))
        );
        assert!(tracker.is_stalled());
        assert_eq!(tracker.next_stall_notice(), None);

        // Even after 5 minutes (old END_OUTPUTS_STALL_TIMEOUT) and 68 minutes (past old
        // END_OUTPUTS_MAX_WAIT 30m!), keeps waiting quietly without re-notifying or releasing!
        assert_eq!(
            tracker.observe(&stuck, true, t0 + Duration::from_secs(5 * 60)),
            EndWaitUpdate::Waiting
        );
        assert_eq!(
            tracker.observe(&stuck, true, t0 + Duration::from_secs(68 * 60)),
            EndWaitUpdate::Waiting
        );
        assert_eq!(tracker.next_stall_notice(), None);

        // When bytes move again after a 6-minute link drop, emits Resumed and re-arms stall notice.
        let moving = merge_unsaved_summary(&[owed_item(1, 20 << 30, 4096)], &[]);
        assert_eq!(
            tracker.observe(&moving, true, t0 + Duration::from_secs(69 * 60)),
            EndWaitUpdate::Resumed
        );
        assert!(!tracker.is_stalled());
        assert_eq!(
            tracker.next_stall_notice(),
            Some(t0 + Duration::from_secs(69 * 60 + 60))
        );
    }

    #[test]
    fn end_wait_merges_local_and_other_clients_unsaved_outputs_without_double_counting() {
        let local = vec![owed_item(1, 1000, 250)];
        let remote = vec![
            // Same digest as local[0]: deduplicated!
            v1::UnsavedOutput {
                run_id: "r1".into(),
                output: "video".into(),
                digest: local[0].digest.clone(),
                length: 1000,
                target: "ltx-2.5/generate".into(),
                actor: "device-a".into(),
            },
            // Another computer's unsaved output: counted!
            v1::UnsavedOutput {
                run_id: "r2".into(),
                output: "image".into(),
                digest: format!("sha256:{:064x}", 2),
                length: 5000,
                target: "flux.3/image".into(),
                actor: "device-b".into(),
            },
        ];
        let summary = merge_unsaved_summary(&local, &remote);
        assert_eq!(summary.count, 2);
        assert_eq!(summary.other_client_count, 1);
        assert_eq!(summary.total_bytes, 6000);
        assert_eq!(summary.moved_bytes, 250);

        let notice = format_stall_notice(&summary, Duration::from_secs(360), true, false, Some(740_000));
        assert!(notice.contains("2 outputs"), "notice: {notice}");
        assert!(notice.contains("still billing $0.74/h"), "notice: {notice}");
        assert!(notice.contains("--force"), "notice: {notice}");

        // Link drop / VPN reconnect (`pod_reachable == false`): notifies ONCE immediately, keeps
        // waiting with zero periodic timers, and formats an unreachable notice with billing rate.
        let t0 = tokio::time::Instant::now();
        let mut tracker = EndWaitTracker::new(t0, Duration::from_secs(60));
        assert_eq!(
            tracker.observe(&summary, false, t0),
            EndWaitUpdate::StalledOnce(Duration::ZERO)
        );
        assert_eq!(tracker.next_stall_notice(), None);
        assert_eq!(
            tracker.observe(&summary, false, t0 + Duration::from_secs(600)),
            EndWaitUpdate::Waiting
        );
        let drop_notice = format_stall_notice(&summary, Duration::ZERO, false, false, Some(740_000));
        assert!(drop_notice.contains("unreachable"), "drop_notice: {drop_notice}");
        assert!(drop_notice.contains("still billing $0.74/h"), "drop_notice: {drop_notice}");
    }

    #[test]
    fn end_wait_decision_prevents_billing_deadlocks_on_old_locked_or_dead_pods() {
        use crate::link::LinkError;

        // 1. Older pre-cl-1374 pod returning 404 or 405 -> Unsupported:
        //    releases immediately when local_owed is empty, waits while local_owed is non-empty.
        assert_eq!(
            classify_pod_unsaved_result(Err(LinkError::NotFound)),
            PodUnsaved::Unsupported
        );
        assert_eq!(
            classify_pod_unsaved_result(Err(LinkError::Refused {
                code: "method_not_allowed".into(),
                message: "405".into(),
                remedy: None,
                next: vec![],
            })),
            PodUnsaved::Unsupported
        );
        assert_eq!(
            decide_end_wait(true, &PodUnsaved::Unsupported, false),
            EndWaitDecision::Release
        );
        assert_eq!(
            decide_end_wait(false, &PodUnsaved::Unsupported, false),
            EndWaitDecision::KeepWaiting {
                pod_reachable: true,
                pod_locked: false,
            }
        );

        // 2. Locked rental vault returning 423 (`machine_locked` / `project_locked`) -> Locked:
        //    releases with warning when zero outputs are known unsaved, keeps waiting when outputs
        //    are owed locally or observed unsaved remotely.
        assert_eq!(
            classify_pod_unsaved_result(Err(LinkError::Refused {
                code: "machine_locked".into(),
                message: "locked".into(),
                remedy: None,
                next: vec![],
            })),
            PodUnsaved::Locked
        );
        assert_eq!(
            classify_pod_unsaved_result(Err(LinkError::Refused {
                code: "missing_vault_scope".into(),
                message: "missing scope".into(),
                remedy: None,
                next: vec![],
            })),
            PodUnsaved::Locked
        );
        assert_eq!(
            decide_end_wait(true, &PodUnsaved::Locked, false),
            EndWaitDecision::ReleaseLockedWarning
        );
        assert_eq!(
            decide_end_wait(false, &PodUnsaved::Locked, false),
            EndWaitDecision::KeepWaiting {
                pod_reachable: true,
                pod_locked: true,
            }
        );
        assert_eq!(
            decide_end_wait(true, &PodUnsaved::Locked, true),
            EndWaitDecision::KeepWaiting {
                pod_reachable: true,
                pod_locked: true,
            }
        );

        // 3. Crashed/wedged unreachable pod after outputs already landed locally:
        //    releases immediately when zero outputs are owed locally and no remote unsaved outputs
        //    were observed; keeps waiting across link drops when outputs ARE owed or observed!
        assert_eq!(
            classify_pod_unsaved_result(Err(LinkError::Unreachable("connection refused".into()))),
            PodUnsaved::Unreachable
        );
        assert_eq!(
            decide_end_wait(true, &PodUnsaved::Unreachable, false),
            EndWaitDecision::Release
        );
        assert_eq!(
            decide_end_wait(false, &PodUnsaved::Unreachable, false),
            EndWaitDecision::KeepWaiting {
                pod_reachable: false,
                pod_locked: false,
            }
        );
        assert_eq!(
            decide_end_wait(true, &PodUnsaved::Unreachable, true),
            EndWaitDecision::KeepWaiting {
                pod_reachable: false,
                pod_locked: false,
            }
        );

        // 4. Live cl-1374 pod with another client's unsaved output waits until list becomes empty.
        let other = vec![v1::UnsavedOutput {
            run_id: "r-other".into(),
            output: "video".into(),
            digest: format!("sha256:{:064x}", 7),
            length: 4096,
            target: "_/ltx-2.5/generate".into(),
            actor: "device-b".into(),
        }];
        assert_eq!(
            decide_end_wait(true, &PodUnsaved::List(other), true),
            EndWaitDecision::KeepWaiting {
                pod_reachable: true,
                pod_locked: false,
            }
        );
        assert_eq!(
            decide_end_wait(true, &PodUnsaved::List(vec![]), true),
            EndWaitDecision::Release
        );
    }

    #[test]
    fn prune_orphan_rental_files_deletes_ended_keys_and_ssh_but_preserves_active_and_identity() {
        let dir = tempfile::tempdir().unwrap();
        let home = Home::under(dir.path());
        std::fs::create_dir_all(home.keys()).unwrap();
        std::fs::create_dir_all(home.ssh()).unwrap();

        // Identity files that must NEVER be touched.
        let owner_pem = home.owner_key();
        let peers_json = home.keys().join("peers.json");
        let device_json = home.keys().join("device-abc.json");
        let device_bearer = home.keys().join("device-abc.bearer.json");
        for path in [&owner_pem, &peers_json, &device_json, &device_bearer] {
            std::fs::write(path, b"keep").unwrap();
        }

        // Active rental key + ssh known_hosts must be preserved.
        let active_key = home.rental_key("rent-live0001");
        let active_ssh = home.ssh_known_hosts("rental-live-1");
        std::fs::write(&active_key, b"active-key").unwrap();
        std::fs::write(&active_ssh, b"active-host").unwrap();

        // Ended / stale rental keys + ssh known_hosts must be pruned.
        let ended_alias_key = home.rental_key("rent-dead0002");
        let ended_id_key = home.rental_key("rental-dead-2");
        let ended_ssh = home.ssh_known_hosts("rental-dead-2");
        std::fs::write(&ended_alias_key, b"dead-key").unwrap();
        std::fs::write(&ended_id_key, b"dead-id-key").unwrap();
        std::fs::write(&ended_ssh, b"dead-host").unwrap();

        let protected_keys = std::collections::HashSet::from([active_key.clone()]);
        let protected_ids = std::collections::HashSet::from(["rental-live-1".to_owned()]);
        prune_orphan_rental_files(&home, &protected_keys, &protected_ids);

        // Protected identity & active rental files survive.
        for path in [
            &owner_pem,
            &peers_json,
            &device_json,
            &device_bearer,
            &active_key,
            &active_ssh,
        ] {
            assert!(path.is_file(), "expected {} to survive prune", path.display());
        }
        // Ended/stale rental artifacts are deleted.
        for path in [&ended_alias_key, &ended_id_key, &ended_ssh] {
            assert!(!path.exists(), "expected {} to be pruned", path.display());
        }
    }

    #[test]
    fn is_rental_pem_in_keys_dir_rejects_identity_keys_and_outside_paths() {
        let dir = tempfile::tempdir().unwrap();
        let home = Home::under(dir.path());
        std::fs::create_dir_all(home.keys()).unwrap();

        let rental = home.rental_key("rent-12345678");
        let owner = home.owner_key();
        let device = home.keys().join("device-deadbeef.json");
        let outside = dir.path().join("rental-outside.pem");
        for path in [&rental, &owner, &device, &outside] {
            std::fs::write(path, b"x").unwrap();
        }

        assert!(is_rental_pem_in_keys_dir(&home, &rental));
        assert!(!is_rental_pem_in_keys_dir(&home, &owner));
        assert!(!is_rental_pem_in_keys_dir(&home, &device));
        assert!(!is_rental_pem_in_keys_dir(&home, &outside));
    }

    #[tokio::test]
    async fn project_run_order_key_and_in_memory_claims_survive_without_state_db_traces_cl1367() {
        let dir = tempfile::tempdir().unwrap();
        let home = Home::under(dir.path());
        home.open().unwrap();
        let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
        let cfg = api::config::Config::default();
        let machines = Machines::start_with_resume(calcifer.clone(), home, dir.path(), &cfg, false);

        let run_id = RunId::mint([0xab; 12]);
        let key = Machines::project_run_order_key(&run_id);
        assert!(key.starts_with("run-"));
        assert!(!key.contains(run_id.as_str()), "digest key must never leak run id");
        assert_eq!(key, Machines::project_run_order_key(&run_id), "digest key must be deterministic across restarts");

        // Record a pending project-owned ask with run = None (cl-1066: no run trace in state.db):
        let ask = Ask {
            key: key.clone(),
            kind: AskKind::Rent,
            hub: "https://tensorhub.com".into(),
            digest: "d1".into(),
            body: serde_json::to_vec(&RentBody {
                request: types::RentalRequest {
                    sku: "rtx4090".into(),
                    name: "rent-abc".into(),
                    creator_public_key: "AAAA".into(),
                    media_token_sha256: "00".repeat(32),
                    accelerator_count: Some(1),
                    container_disk_gb: None,
                    max_usd_micros_per_hour: Some(100),
                    provider: None,
                    development: None,
                    image: None,
                    fallbacks: vec![],
                },
                quote: types::RentalQuote {
                    price_usd_micros_per_hour: 100,
                    container_disk_gb: 80,
                    expected_price: Default::default(),
                    provider: None,
                    datacenter: None,
                    warnings: vec![],
                },
                stopped: false,
                project_owned: true,
            })
            .unwrap(),
            machine: Some("rent-abc".into()),
            run: None,
            state: AskState::Pending,
            reason: None,
        };
        assert!(is_project_order(&ask));
        calcifer.store().begin_ask(&ask).unwrap();
        assert!(machines.claimed_run(&key).is_none());

        // Claiming associates key -> run_id purely in memory:
        machines.claim_run_order(&key, &run_id);
        assert_eq!(machines.claimed_run(&key), Some(run_id.clone()));
        assert_eq!(machines.ask_run(&ask), Some(run_id.clone()));

        // Unclaiming removes the in-memory link; delete_ask forgets an unclaimed pending order:
        machines.unclaim_run_order(&key);
        assert!(machines.claimed_run(&key).is_none());
        calcifer.store().delete_ask(&key).unwrap();
        assert!(calcifer.store().ask(&key).unwrap().is_none());

        machines.close();
        calcifer.close();
    }

    #[test]
    fn legacy_ed25519_key_treated_as_signed_out_and_reconciled_on_mldsa65_upgrade() {
        use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};

        let dir = tempfile::tempdir().unwrap();
        let home = Home::under(dir.path());
        std::fs::create_dir_all(home.keys()).unwrap();
        let hub = config::Origin::parse("https://hub.example").unwrap();
        let hubs = Hubs::new(&home, hub.clone());

        // Legacy v1 Ed25519 key on disk: `reader` falls back to anonymous instead of failing,
        // and `load_listings` treats the hub as signed out.
        let legacy_v1 = serde_json::to_vec(&serde_json::json!({
            "version": 1,
            "hub": hub.as_str(),
            "email": "alice@example.com",
            "device_key_id": "dk_legacy",
            "private_key": URL_SAFE_NO_PAD.encode([0x42u8; 32]),
        }))
        .unwrap();
        std::fs::write(hub.device_key(&home), &legacy_v1).unwrap();

        let reader = hubs.reader(hub.as_str()).expect("reader must fall back to anonymous");
        assert!(matches!(reader.credential(), ::api::hub::Credential::Anonymous));

        let kept_json = serde_json::to_string(&Listing {
            listed_at_ms: Some(1_700_000_000_000),
            signed_out: false,
            ..Listing::default()
        })
        .unwrap();
        hubs.load_listings(vec![(hub.to_string(), kept_json)], &[]);
        assert_eq!(hubs.listing().2, vec![hub.to_string()]);
        assert!(!hubs.reconcile_disk_keys(), "legacy key must not clear signed_out");

        // Writing a fresh ML-DSA-65 device key to disk clears cached signed_out immediately on reconcile.
        let write_mldsa = |id: &str| {
            let kp = ::api::machine::capability::MlDsa65Keypair::generate().unwrap();
            let pkcs8 = kp.to_pkcs8().unwrap();
            let raw = serde_json::to_vec(&serde_json::json!({
                "version": 2,
                "algorithm": "ml-dsa-65",
                "hub": hub.as_str(),
                "email": "alice@example.com",
                "device_key_id": id,
                "private_key": URL_SAFE_NO_PAD.encode(pkcs8.as_slice()),
            }))
            .unwrap();
            std::fs::write(hub.device_key(&home), raw).unwrap();
        };
        write_mldsa("dk_mldsa_1");
        assert!(hubs.reconcile_disk_keys(), "fresh ML-DSA-65 key must clear signed_out");
        assert!(hubs.listing().2.is_empty());
        let authed = hubs.reader(hub.as_str()).expect("reader uses valid ML-DSA-65 key");
        assert!(matches!(authed.credential(), ::api::hub::Credential::User(_)));

        // If the Hub refused `dk_mldsa_1` (revoked from another machine), reconcile must NOT
        // spuriously clear signed_out until a different key id is enrolled on disk.
        {
            let mut listings = lock(&hubs.listings);
            *listings.entry(hub.to_string()).or_default() = Listing {
                signed_out: true,
                refused_key_id: Some("dk_mldsa_1".into()),
                ..Listing::default()
            };
        }
        assert!(!hubs.reconcile_disk_keys(), "same refused key id must remain signed_out");
        assert_eq!(hubs.listing().2, vec![hub.to_string()]);

        write_mldsa("dk_mldsa_2");
        assert!(hubs.reconcile_disk_keys(), "new ML-DSA-65 key id must clear signed_out");
        assert!(hubs.listing().2.is_empty());
    }
}

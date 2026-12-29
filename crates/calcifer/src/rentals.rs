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
        Quote, Reason, Rental, RentalHistory, RentalRow, RentalSku, RentalSkus,
        RentalSum, Rented, Replaced, RunQuote, SubmitRun,
    },
    config,
    error::{Error, Kind, STOPPING},
    ids::RunId,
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
    /// What the Hubs last said of each model.
    pub(crate) model_tags: crate::hub::ModelTags,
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
            model_tags: crate::hub::ModelTags::load(&home.cache_dir()),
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
        Ok(Client::connect(origin, self.http.clone(), ::api::hub::Credential::Anonymous).at_once(true))
    }

    /// A client speaking as this computer's device key at the Hub.
    pub(crate) fn client(&self, origin: &str) -> Result<Client, Error> {
        Ok(Client::signed_in(&config::Origin::parse(origin)?, &self.home, self.http.clone(), || login(origin))?.at_once(true))
    }

    /// `client` for what ends a rental, which bills until its Hub hears of it: each call is tried, even if no connection came about a
    /// moment ago.
    pub(crate) fn insisting(&self, origin: &str) -> Result<Client, Error> {
        Ok(self.client(origin)?.at_once(false))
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
        let normalized_region = config::normalize_volume_region(shape.volume_region.as_deref())?;
        let (dev_mode, use_ssh) = *lock(&self.dev_ssh);
        shape.ssh_key = resolve_rental_ssh_key(shape.ssh_key, dev_mode, use_ssh, &self.user_home)?;
        let has_ssh = shape.ssh_key.is_some();
        let (request, ..) = request(sku, shape);
        let hub_quote = self.quoted(&origin, &request).await?;
        let mut out = quote_of(&hub_quote);
        if hub_quote.portable_volume_supported
            && !has_ssh
            && let Ok(account_id) = self.hubs.account_user_id(&origin).await
            && ::api::volume_key::needs_loss_acknowledgement(
                &origin,
                &self.home,
                &account_id,
                Some(&normalized_region),
            )
        {
            out.volume_key_loss_disclosure =
                Some(::api::volume_key::VOLUME_KEY_LOSS_DISCLOSURE.to_owned());
        }
        Ok(out)
    }

    /// What `hub` has for rent now, cheapest first by its fewest GPUs: for this account, as it may differ by who asks.
    pub(crate) async fn rental_skus(&self, hub: &str) -> Result<RentalSkus, Error> {
        let reader = self.hubs.reader(hub)?;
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
        let listed = match self.hubs.reader(hub) {
            Ok(reader) => reader.list_rental_skus().await.unwrap_or_default(),
            Err(_) => vec![],
        };
        let same = listed.into_iter().find(|listed| plain(&listed.name) == plain(sku));
        same.map_or_else(|| sku.to_owned(), |listed| listed.name)
    }

    /// An explicit ask for `gpus` of `sku` is honoured or refused, never widened to another card
    /// or count; the refusal names which absence it hit.
    pub(crate) async fn admit_sku(&self, hub: &str, sku: &str, gpus: u32) -> Result<(), Error> {
        let reader = self.hubs.reader(hub)?;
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

    /// The one rental of `gpus` of `sku` at `hub` for a render (cl-1066), as `rental_quote` quotes it, at most the price `agreed`: what
    /// the render's ask keeps, for its walk to order once the ask is committed. Nothing is ordered here.
    pub(crate) async fn render_order(&self, hub: &str, sku: &str, gpus: Option<u32>, agreed: Agreed) -> RenderOrder {
        RenderOrder { sku: self.spelled_sku(hub, sku).await, gpus, agreed }
    }

    /// Render `order`'s rental under `key` (a render's walk asks it as it sends its first job: cl-1066), its machine once its Hub takes
    /// the order. The same key again joins that order; one asking another rental under it is refused (`ask_rent`). A Hub that doesn't
    /// answer is asked again and waited on: a slow Hub reads as ordering, never a refusal. The order is its render's: once `over` says
    /// the render is, it buys nothing more and what it placed is ended (`withdrawn`).
    pub(crate) async fn rent_for_render(self: &Arc<Self>, key: &str, hub: &str, order: &RenderOrder, over: Over) -> Result<String, Error> {
        lock(&self.renders).insert(key.to_owned(), over);
        let rented: Result<String, Error> = async {
            let shape = Shape {
                gpus: order.gpus,
                agreed: Some(order.agreed),
                acknowledge_volume_key_loss: order.agreed.acknowledge_volume_key_loss,
                ..Shape::default()
            };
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

    /// Rental order `key` buys nothing more, and what it placed is ended: a lock ended what it was for (cl-1733). Known here at once, also
    /// while Calcifer's own disk refuses to keep that, or the order isn't kept yet.
    pub(crate) fn call_off(&self, key: &str) {
        lock(&self.renders).insert(key.to_owned(), Arc::new(|| true));
        if let Err(error) = self.stop_render_order(key) { warn!("that a rental order was called off isn't kept: {}", error.code); }
        self.end_waits.notify_waiters();
    }

    /// What became of the rental that `run`, which nothing has begun, was placed on, if that ended before it ever came up and nobody ended it: said on its box (cl-1799).
    pub(crate) fn never_came(&self, run: &::api::calcifer::Run) -> Option<::api::calcifer::project::MissedRental> {
        let last = lock(&self.calcifer.awaited).get(&run.id).filter(|last| !last.is_empty()).cloned();
        let last = last.or_else(|| self.calcifer.with_run_store(run.id.as_str(), |store| store.came_from(run.id.as_str())).ok().flatten());
        let machine = last.or_else(|| run.placed.as_ref().map(|placed| placed.machine.clone())).or_else(|| run.machine.clone()).filter(|_| run.started_at_ms.is_none())?;
        let row = self.calcifer.machine_now(&machine).ok().flatten().filter(|row| row.kind == MachineKind::Rental && row.state == MachineState::Ended && !row.served)?;
        let why = row.reason.as_deref().filter(|why| *why != "owner_stop")?;
        let asked = self.store().rent_ask(&row.name).ok().flatten().and_then(|ask| RentBody::of(&ask).ok());
        let (sku, gpus) = asked.map(|RentBody { request, .. }| (request.sku, request.accelerator_count.and_then(|count| u32::try_from(count).ok()))).unzip();
        let (sku, gpus): (Option<String>, Option<u32>) = (sku, gpus.flatten());
        let card = sku.as_ref().map_or_else(|| "rental".to_owned(), |sku| cards(sku, gpus));
        let why = sku.as_ref().map_or_else(|| why.to_owned(), |sku| unfilled(why, sku, gpus));
        let free = row.rental_id.as_deref().and_then(|id| self.hubs.rental(&row.hub, id)).is_some_and(|rental| rental.spend_usd_micros == 0);
        let line = format!("The new {card} didn't come up{}: {}.", if free { " and cost nothing" } else { "" }, why.trim_end_matches('.'));
        Some(::api::calcifer::project::MissedRental { line, sku, gpus })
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
        // Its SSH key, provider, image and volume region are part of what it asks: a rent with
        // another key, image or region never joins or replays an order without it.
        for (field, value) in [
            ("ssh_key", &shape.ssh_key),
            ("provider", &shape.provider),
            ("image", &shape.image),
            ("volume_region", &shape.volume_region),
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
            // One agreed at a higher price isn't joined: it may be billed at that.
            let (most, now) = (RentBody::of(&order)?.request.max_usd_micros_per_hour, shape.agreed.map(|agreed| agreed.usd_micros_per_hour));
            if let (Some(most), Some(now)) = (most, now) && most > now {
                let mut dearer = order_pending(&order);
                let [most, now] = [most, now].map(::api::calcifer::usd_an_hour);
                dearer.message += &format!(" That one may cost up to {most}/h, more than the {now}/h agreed to now.");
                return Err(dearer);
            }
            return Ok((order, false));
        }
        // An ask the Hub would refuse unasked, or one this computer cannot sign, records nothing.
        if !(1..=200).contains(&key.len()) {
            let message = format!("The key {key:?} must be 1 to 200 characters.");
            return Err(Error::new(Kind::Usage, "idempotency_key_invalid", message));
        }
        let volume_region_asked = shape.volume_region.clone();
        let ack_loss = shape.acknowledge_volume_key_loss
            || shape.agreed.is_some_and(|a| a.acknowledge_volume_key_loss);
        let trusted_host_fingerprints = shape.trusted_host_fingerprints.clone();
        let (mut request, alias, signer) = request(sku, shape);
        let quote = self.quoted(&origin, &request).await?;
        let mut volume_account_id = None;
        let mut volume_region = None;
        let mut volume_host_proof = None;
        let mut volume_key_existed = false;
        if quote.portable_volume_supported && request.development.is_none() {
            let host_proof = quote.host_key_proof.clone().ok_or_else(|| {
                Error::new(
                    Kind::Unavailable,
                    "host_key_proof_missing",
                    "The Hub did not return post-quantum host attestation metadata for this portable volume rental.",
                )
            })?;
            let account_id = self.hubs.account_user_id(&origin).await?;
            let normalized_region = config::normalize_volume_region(volume_region_asked.as_deref())?;
            volume_key_existed = ::api::volume_key::VolumeKey::load_for_account(
                &origin,
                &self.home,
                &account_id,
                Some(&normalized_region),
            )?
            .is_some();
            let vol_key = ::api::volume_key::VolumeKey::load_or_create_for_account(
                &origin,
                &self.home,
                &account_id,
                Some(&normalized_region),
                ack_loss,
            )?;
            request.volume_id = Some(vol_key.volume_id.clone());
            request.sealed_volume_host_id = Some(host_proof.host_id.clone());
            // Never persist sealed or plaintext volume keys in state.db; `ask_once` proves the
            // target host over PQ-TLS and seals transiently right before `POST /v1/rentals`.
            request.sealed_volume_key_b64 = None;
            volume_account_id = Some(account_id);
            volume_region = Some(normalized_region);
            volume_host_proof = Some(host_proof);
        }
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
            body: serde_json::to_vec(&RentBody {
                request,
                quote,
                stopped: false,
                project_owned,
                volume_account_id,
                volume_region,
                volume_host_proof,
                volume_key_existed,
                trusted_host_fingerprints,
            })
            .expect("serializes"),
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
                            code: error.code.clone(),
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
        if let Ok(body) = RentBody::of(ask)
            && let Some(host_proof) = body.volume_host_proof
        {
            let _ = ::api::volume_key::HostPinStore::open(&self.home).record_rental_host(
                &ask.hub,
                &rental.rental_id,
                &host_proof.host_id,
            );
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
            let listed = match self.hubs.insisting(&ask.hub) {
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
        lock(&self.renders).remove(&ask.key);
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
        let body = RentBody::of(ask)?;
        let mut request = body.request;
        if let Some(volume_id) = request.volume_id.as_deref() {
            let origin = config::Origin::parse(&ask.hub)?;
            let account_id = match body.volume_account_id.as_deref() {
                Some(id) => id.to_owned(),
                None => self.hubs.account_user_id(&origin).await?,
            };
            let host_proof = body.volume_host_proof.as_ref().ok_or_else(|| {
                Error::new(
                    Kind::Unavailable,
                    "host_key_proof_missing",
                    "Missing post-quantum host attestation metadata for portable volume rental.",
                )
            })?;
            let vol_key = match ::api::volume_key::VolumeKey::load_for_account(
                &origin,
                &self.home,
                &account_id,
                body.volume_region.as_deref(),
            )? {
                Some(key) if key.volume_id == volume_id => key,
                _ => ::api::volume_key::VolumeKey::find_by_volume_id_for_account(
                    &origin,
                    &self.home,
                    &account_id,
                    volume_id,
                )?
                .ok_or_else(|| {
                    Error::new(
                        Kind::Validation,
                        "volume_key_missing",
                        ::api::volume_key::VOLUME_KEY_LOSS_DISCLOSURE,
                    )
                })?,
            };
            let scoped_volume_id = vol_key.scoped_volume_id()?;
            let sealed = crate::volume_proof::prove_and_seal(
                &self.home,
                &origin,
                host_proof,
                &vol_key,
                &scoped_volume_id,
                &request.creator_public_key,
                body.volume_key_existed,
                None,
                &body.trusted_host_fingerprints,
            )
            .await?;
            request.sealed_volume_key_b64 = Some(sealed);
            request.sealed_volume_host_id = Some(host_proof.host_id.clone());
        }
        client
            .create_rental(&ask.key, &request)
            .await
            .map_err(|e| hub_refusal(&ask.hub, e))
    }

    /// Wakes a parked rental on its Hub. When the rental attaches a client-keyed portable volume,
    /// Calcifer verifies the target host directly over pure PQ-TLS (`MLKEM1024` + `ML_DSA_65`),
    /// enforces its hub-scoped host identity pin and local rental-to-host binding (blocking key
    /// substitution or silent host swaps), seals this account's local 512-bit volume key to the
    /// host's verified `ML-KEM-1024` key bound to `(scoped_volume_id, host_id, kem_key_id,
    /// seal_nonce, creator_public_key)`, and sends only the opaque sealed envelope to the Hub.
    pub(crate) async fn wake_rental(
        self: &Arc<Self>,
        name: &str,
        volume_region: Option<String>,
        trusted_host_fingerprints: std::collections::BTreeMap<String, String>,
    ) -> Result<Machine, Error> {
        let mut row = self
            .named(name)?
            .ok_or_else(|| not_found(name))?;
        if row.kind != MachineKind::Rental {
            return Err(Error::new(
                Kind::Usage,
                "machine_not_rental",
                format!("{} is not a rental and cannot be woken.", row.name),
            ));
        }
        let rental_id = row.rental_id.clone().ok_or_else(|| {
            Error::new(
                Kind::Conflict,
                "rental_id_missing",
                format!("{} has no rental id yet.", row.name),
            )
        })?;
        let origin = config::Origin::parse(&row.hub)?;
        let client = self.hubs.client(&row.hub)?;
        let current = client
            .get_rental(&rental_id)
            .await
            .map_err(|e| hub_refusal(&row.hub, e))?;

        let mut wake_req = types::RentalWakeRequest::default();
        let mut verified_wake_host_id = None;
        if let Some(vol_id) = current
            .volume_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let account_id = self.hubs.account_user_id(&origin).await?;
            let vol_key = if let Some(region) = volume_region.as_deref() {
                match ::api::volume_key::VolumeKey::load_for_account(
                    &origin,
                    &self.home,
                    &account_id,
                    Some(region),
                )? {
                    Some(key) if key.volume_id == vol_id => Some(key),
                    _ => ::api::volume_key::VolumeKey::find_by_volume_id_for_account(
                        &origin,
                        &self.home,
                        &account_id,
                        vol_id,
                    )?,
                }
            } else {
                ::api::volume_key::VolumeKey::find_by_volume_id_for_account(
                    &origin,
                    &self.home,
                    &account_id,
                    vol_id,
                )?
            }
            .ok_or_else(|| {
                Error::new(
                    Kind::Validation,
                    "volume_key_missing",
                    ::api::volume_key::VOLUME_KEY_LOSS_DISCLOSURE,
                )
            })?;

            let host_proof = current.host_key_proof.as_ref().ok_or_else(|| {
                Error::new(
                    Kind::Unavailable,
                    "host_key_proof_missing",
                    "The Hub did not provide post-quantum host attestation metadata for waking this encrypted volume.",
                )
            })?;
            let creator_public_key = self.resolve_wake_creator_public_key(&row, &current)?;
            let pins = ::api::volume_key::HostPinStore::open(&self.home);
            let expected_host_id = pins.rental_host(origin.as_str(), &rental_id)?;
            let scoped_volume_id = vol_key.scoped_volume_id()?;
            let sealed = crate::volume_proof::prove_and_seal(
                &self.home,
                &origin,
                host_proof,
                &vol_key,
                &scoped_volume_id,
                &creator_public_key,
                true,
                expected_host_id.as_deref(),
                &trusted_host_fingerprints,
            )
            .await?;
            wake_req.volume_id = Some(vol_key.volume_id.clone());
            wake_req.sealed_volume_key_b64 = Some(sealed);
            wake_req.sealed_volume_host_id = Some(host_proof.host_id.clone());
            verified_wake_host_id = Some(host_proof.host_id.clone());
        }

        let woke = client
            .wake_rental(&rental_id, &wake_req)
            .await
            .map_err(|e| hub_refusal(&row.hub, e))?;
        if let Some(host_id) = verified_wake_host_id {
            let _ = ::api::volume_key::HostPinStore::open(&self.home).record_rental_host(
                origin.as_str(),
                &rental_id,
                &host_id,
            );
        }
        self.hubs.seen(&row.hub, woke.clone());
        // Re-read by `rental_id` in case a background boot follower renamed the row while
        // proving/waking (avoids a stale-name INSERT colliding with UNIQUE machines.rental_id).
        if let Some(latest) = self.named(&rental_id)? {
            row = latest;
        }
        if let Some(ep) = endpoint(&woke) {
            row.endpoint = Some(ep);
            row.state = MachineState::Ready;
            row.reason = None;
            self.calcifer.put_machine(&row).map_err(internal)?;
            self.watch(&row);
        } else {
            row.endpoint = None;
            row.state = MachineState::Booting;
            row.reason = None;
            self.calcifer.put_machine(&row).map_err(internal)?;
            self.follow_boot(row.clone());
        }
        self.calcifer.machine_changed();
        self.picture(&row)
    }

    /// Resolves and cross-checks the rental's `ML-DSA-65` owner public key (`creator_public_key`)
    /// bound into sealed volume key AAD during `wake_rental`.
    fn resolve_wake_creator_public_key(
        &self,
        row: &MachineRow,
        current: &types::Rental,
    ) -> Result<String, Error> {
        let local_pk = if self.ordered_here(row) {
            let signer = crate::machines::row_signer(row)?;
            Some(URL_SAFE_NO_PAD.encode(signer.public_key()))
        } else {
            None
        };
        let hub_pk = (!current.creator_public_key.trim().is_empty())
            .then(|| {
                ::api::volume_key::validate_creator_public_key_b64url(&current.creator_public_key)
            })
            .transpose()?;
        match (local_pk, hub_pk) {
            (Some(local), Some(hub)) if local != hub => Err(Error::new(
                Kind::Conflict,
                "creator_public_key_mismatch",
                "Refused to wake encrypted volume: Hub reported a different rental creator_public_key than this computer's local rental key.",
            )),
            (Some(local), _) => Ok(local),
            (None, Some(hub)) => Ok(hub),
            (None, None) => Err(Error::new(
                Kind::Validation,
                "creator_public_key_missing",
                "Cannot wake encrypted volume: rental creator_public_key is unavailable locally and was not reported by the Hub.",
            )),
        }
    }

    /// Rents `sku`, at the run's GPU count, for an unplaced run (`--on new:<sku>`) under a key the run names, so a Calcifer that stops
    /// mid-ask asks again for the same rental.
    pub(crate) fn rent_for(self: &Arc<Self>, run: &RunRow, sku: &str) {
        if !lock(&self.renting).insert(run.id.clone()) {
            return;
        }
        let (me, run, sku) = (self.clone(), run.clone(), sku.to_owned());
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
                ::api::calcifer::machine_set(&[On::New(sku.clone())])?;
                let hub = run.hub.as_deref().unwrap_or_default();
                let sku = me.spelled_sku(hub, &sku).await;
                let gpus = Some(run.spec.gpus).filter(|gpus| *gpus > 0);
                // Until its machine is named, the run says what it rents.
                me.calcifer.renting(&run.id, format!("renting {}", cards(&sku, gpus)));
                let shape = Shape {
                    gpus,
                    agreed: run.agreed,
                    acknowledge_volume_key_loss: run
                        .agreed
                        .is_some_and(|a| a.acknowledge_volume_key_loss),
                    ..Shape::default()
                };
                let asked = me.ask_rent(&key, hub, &sku, shape, Some(run.id.clone()), false);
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

    /// What a `new` run would rent and its price, as `rent_for` would ask it: nothing is rented.
    pub(crate) async fn run_quote(&self, submit: &SubmitRun) -> Result<RunQuote, Error> {
        let On::New(sku) = &submit.on else {
            return Err(Error::new(Kind::Usage, "quote_needs_new", "Only a run on a new rental has a price."));
        };
        ::api::calcifer::machine_set(std::slice::from_ref(&submit.on))?;
        self.rental_quote(&submit.hub, sku, Some(submit.spec.gpus).filter(|gpus| *gpus > 0)).await
    }

    /// What a rental of `gpus` (none: one) of `sku` at `hub` costs, for a run or for all a render sends (cl-1066), as `rent_for` and
    /// `render_order` would ask it. The product is honoured or refused, as `cozy machine rent` names it. Nothing is rented.
    pub(crate) async fn rental_quote(&self, hub: &str, sku: &str, gpus: Option<u32>) -> Result<RunQuote, Error> {
        let sku = self.spelled_sku(hub, sku).await;
        self.admit_sku(hub, &sku, gpus.unwrap_or(1)).await?;
        let quote = self.quote(hub, &sku, Shape { gpus, ..Shape::default() }).await?;
        Ok(RunQuote { sku, gpus, quote, note: None })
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

    /// Whether its Hub says that this account has no such rental.
    pub(crate) async fn not_this_accounts(&self, name: &str) -> bool {
        let Ok(Some(row)) = self.store().machine(name) else { return false };
        let Some(id) = row.rental_id.as_deref() else { return false };
        self.hubs.read(&row.hub, id).await.is_err_and(|e| e.kind == Kind::NotFound)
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
    pub(crate) async fn account_signed_in(self: &Arc<Self>, hub: &config::Origin) {
        self.hubs.mark_signed_in(hub.as_str());
        self.device_key_changed(hub).await;
        self.calcifer.machine_changed();
        self.refresh_hubs();
    }

    /// Marks `hub` signed out in memory and notifies subscribers after erasing its local key. Answers the rentals where an open project
    /// couldn't be locked.
    pub(crate) async fn account_signed_out(self: &Arc<Self>, hub: &config::Origin) -> Vec<String> {
        self.hubs.mark_signed_out(hub.as_str());
        let unlocked = self.device_key_changed(hub).await;
        self.calcifer.machine_changed();
        unlocked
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
    /// `state.db` cannot be read so callers skip pruning rather than deleting live artifacts. A rental goes from one to the next as this
    /// reads (cl-1798): so they're read in that order, the order and the machine it becomes in one step.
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
        let (rows, asks) = self.store().machines_and_asks()?;
        for row in rows {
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
        for ask in asks {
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
        // Listed before what needs them is read: a key made since is none of these.
        let files = if sweep_orphans { rental_files(&self.home) } else { vec![] };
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
        prune_orphan_rental_files(&self.home, &files, &protected_keys, &protected_ids);
    }

    /// Ends one of this controller's machines: a rental at its Hub (`ending` until the Hub affirms
    /// the pod gone), or an added peer machine.
    ///
    /// Owner decision (2026-12-18): `cozy machine end` releases rentals immediately without
    /// blocking on an "outputs not saved" safeguard (`cl-1430`).
    pub(crate) fn end_here(self: &Arc<Self>, row: MachineRow, _force: bool) -> Result<Ended, Error> {
        let pending = self.pending_end(&row.name)?;
        // A peer machine is removed now: tell the peer and delete our link key.
        if row.kind == MachineKind::Peer && pending.is_none() {
            let leaving = self.clone();
            let peer_row = row.clone();
            self.spawn(async move {
                leaving.leave_peer(&peer_row).await;
            });
            self.ended(&row.name, "removed from this computer");
            let machine = self.picture(&self.row(&row.name)?)?;
            return Ok(Ended { machine, changed: true, abandoned: vec![] });
        }
        let key = match pending {
            Some(ask) => ask.key,
            None => match &row.rental_id {
                Some(id) => end_key(id),
                // An added machine's name is given again once it is removed.
                None => format!("remove-{}-{}", row.name, crate::store::now_ms()),
            },
        };
        self.ask_end(&key, &row.hub, row.rental_id.as_deref().unwrap_or_default(), Some(row.name.clone()), EndBody::default())?;
        Ok(Ended {
            machine: self.picture(&row)?,
            changed: true,
            abandoned: vec![],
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
        self.ask_end(&end_key(id), &row.hub, id, Some(row.name.clone()), EndBody { by_pod: true })
    }

    /// Why the last end asked of a live rental failed: nothing was ended.
    pub(crate) fn failed_end(&self, row: &MachineRow) -> Result<Option<String>, Error> {
        let Some(id) = row.rental_id.as_deref().filter(|_| row.state != MachineState::Ended) else {
            return Ok(None);
        };
        let ask = self.store().ask(&end_key(id)).map_err(internal)?;
        Ok(ask.filter(|ask| ask.state == AskState::Failed).map(|ask| ask.reason.unwrap_or_default()))
    }

    /// Records the end under `key` and carries it out immediately; one recorded already keeps its
    /// course (reopening if a previous attempt failed).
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
            self.store().rewrite_ask(&ask.key, &body).map_err(internal)?;
        }
        // A pending end shows the machine `ending`.
        self.calcifer.machine_changed();
        if fresh || reopened {
            let me = self.clone();
            self.spawn(async move { me.finish_end(ask).await });
        }
        Ok(())
    }

    /// Releases the rental at its Hub, then reads it until the Hub says it ended. A Hub that does not answer is asked again. One
    /// that does not know the rental and doesn't list it among the account's live rentals either: it's forgotten here. Else that
    /// proves nothing (`release_unconfirmed`), and one that refuses the release or this computer's sign-in ended nothing: either fails
    /// the ask, and the machine stays, showing why (`end_failed`), asked again on its backoff.
    async fn finish_end(self: Arc<Self>, ask: Ask) {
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
            let client = match self.hubs.insisting(&ask.hub) {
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
/// The key a rental's end is asked under: one end per rental, asked again under the same key.
fn end_key(rental_id: &str) -> String {
    format!("end-{rental_id}")
}

/// An end ask as recorded: whether it passes on the machine's own release (`by_pod`) rather than
/// this computer's end. Legacy asks persisted with `"wait": true` deserialize cleanly and are
/// released immediately (`Owner decision (2026-12-18)`, `cl-1430`).
#[derive(serde::Serialize, serde::Deserialize, Default)]
struct EndBody {
    #[serde(default)]
    by_pod: bool,
}

impl EndBody {
    fn of(ask: &Ask) -> Self {
        serde_json::from_slice(&ask.body).unwrap_or_default()
    }
}

/// A rent ask as recorded: the exact request the Hub gets, and the quote it is held to.
/// Never stores plaintext or sealed volume keys in SQLite.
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
    /// Non-secret account identifier scoping this rental's local portable volume key file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    volume_account_id: Option<String>,
    /// Non-secret region scoping this rental's local portable volume key file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    volume_region: Option<String>,
    /// Non-secret post-quantum host attestation metadata for direct PQ-TLS proof before sealing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    volume_host_proof: Option<types::HostKeyProof>,
    /// Whether the regional volume key already existed before this rental was asked.
    #[serde(default)]
    volume_key_existed: bool,
    /// Explicitly approved `(host_id -> sha256_identity_fingerprint)` pins supplied by the caller.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    trusted_host_fingerprints: std::collections::BTreeMap<String, String>,
}

pub(crate) fn is_project_order(ask: &Ask) -> bool {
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
        agreed: Agreed {
            usd_micros_per_hour: quote.price_usd_micros_per_hour,
            acknowledge_volume_key_loss: false,
        },
        warnings: quote.warnings.clone(),
        provider: quote.provider.clone().filter(|p| !p.is_empty()),
        datacenter: quote.datacenter.clone().filter(|d| !d.is_empty()),
        portable_volume_supported: quote.portable_volume_supported,
        volume_key_loss_disclosure: None,
    }
}

/// A Hub's failure as the API answers it, naming the Hub.
pub(crate) fn hub_refusal(origin: &str, e: ::api::hub::Error) -> Error {
    let mut error = e.refusal(|| login(origin));
    // What it says to the person renting, as it says it.
    if !matches!(error.code.as_str(), "rental.paused" | "rental.sku_paused") {
        error.message = format!("{origin}: {}", error.message);
    }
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

/// `gpus` cards `sku` as people read them, counted from two on: `RTX A4000`, `2× RTX 4090`.
pub(crate) fn cards(sku: &str, gpus: Option<u32>) -> String {
    let count = gpus.filter(|gpus| *gpus > 1).map(|gpus| format!("{gpus}× ")).unwrap_or_default();
    count + &sku.replace(['-', '_'], " ").to_uppercase()
}

/// Why its Hub got none of `gpus` cards `sku` for an order, as people read it.
fn unfilled(why: &str, sku: &str, gpus: Option<u32>) -> String {
    let card = cards(sku, gpus);
    if !why.contains(' ') {
        return "its provider didn't get it started".to_owned();
    }
    if why.starts_with("every ") || [" is on sale from any provider", " is on sale now"].iter().any(|none| why.contains(none)) {
        return format!("no {card} is free anywhere right now");
    }
    // `1.000 USD per hour`, as its price was agreed to: `$1.00/h`.
    let mut said = String::new();
    let mut rest = why;
    while let Some((before, after)) = rest.split_once(" USD per hour") {
        let (words, amount) = before.rsplit_once(' ').unwrap_or(("", before));
        said += &amount.parse::<f64>().map_or_else(|_| format!("{before} USD per hour"), |usd| format!("{words} ${usd:.2}/h"));
        rest = after;
    }
    (said + rest).replace(&format!("{sku} x{}", gpus.unwrap_or(1)), &card)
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
    let what = cards(&sku, None);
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

/// How far a booting rental is, for people (the Hub's own words are `Attempt::phase`): a pending one's is why it is not bought yet
/// (`waiting for capacity: …`), as its Hub says. Between attempts the Hub places the order again: the attempt it
/// replaced failed, not the order, so a phase never carries that failure's code (cl-714: a renter's
/// retry loop read `provider.no_capacity` here as the order's end); `attempt.replaced` keeps it.
fn boot_phase(rental: &types::Rental) -> Option<String> {
    let boot = rental.boot.as_ref();
    let replaced = boot.filter(|b| b.state == "replanning").and_then(|b| b.replanned_from.as_ref());
    let pending = rental.detail.as_deref().filter(|d| {
        rental.state == "pending_acquisition" && !d.is_empty() && replaced.is_none_or(|r| r.failure_code != *d)
    });
    if let (Some(boot), Some(replaced)) = (boot, replaced) {
        let again = match replaced.failure_code.as_str() {
            SLOW_LINK => format!("moving to a faster host (attempt {})", boot.attempt),
            // The machine's own word (`Broken::code`), after which its Hub gets another (th-482).
            "gpus_unusable" | "stuck_in_driver" => "its GPU didn't work, looking for another one".to_owned(),
            _ => format!("finding another machine (attempt {})", boot.attempt),
        };
        return Some(match pending {
            Some(why) => format!("{again}: {why}"),
            None => again,
        });
    }
    // Its container runs from the phase `host` on: before that it's its provider's to start, image and all.
    let ours = boot.is_some_and(|b| matches!(b.phase.as_deref(), Some("host" | "runtime")));
    let (words, pull) = match (pending, rental.state.as_str()) {
        (Some(why), _) => (why, None),
        (None, "pending_acquisition") => ("looking for a free one", None),
        (None, "acquiring" | "booting") if ours => ("Cozy is starting on it", None),
        (None, "acquiring" | "booting") => match boot.and_then(|b| b.pull.as_ref()).and_then(pull_words) {
            Some(pull) => ("its provider is loading Cozy:", Some(pull)),
            None => ("its provider is starting it", None),
        },
        (None, state) => (state, None),
    };
    // A boot that stands still is shown standing, by the Hub's clock: its renter decides.
    let still = boot
        .and_then(|b| Some(ms(&b.observed_at)? - ms(b.last_progress_at.as_deref()?)?))
        .map(|ms| ms / 60_000)
        .filter(|minutes| *minutes > 0)
        .map(|minutes| format!(" (no progress for {minutes}m)"));
    (!words.is_empty()).then(|| words.to_owned() + &pull.unwrap_or_default() + &still.unwrap_or_default())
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
        phase: Some([boot.phase.as_deref(), boot.activity.as_deref()].into_iter().flatten().filter(|word| !word.is_empty()).collect::<Vec<_>>().join(": ")).filter(|phase| !phase.is_empty()),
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
        volume_id: rental.volume_id.clone().filter(|v| !v.is_empty()),
    }
}

/// A render's one rental (cl-1066), as its quote priced it: kept with the render's ask in its project's journal, and ordered by its walk.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct RenderOrder {
    pub sku: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpus: Option<u32>,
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
    /// An OpenSSH public key root logs in with.
    pub ssh_key: Option<String>,
    /// Optional worker container image override (`--image` or `COZY_RENTAL_IMAGE`).
    pub image: Option<String>,
    /// Optional region scoping this account's local portable encrypted volume key file.
    pub volume_region: Option<String>,
    /// Explicit acknowledgement of first-use portable encrypted volume key loss disclosure.
    pub acknowledge_volume_key_loss: bool,
    /// Explicitly approved `(host_id -> sha256_identity_fingerprint)` pins for unpinned remote hosts.
    pub trusted_host_fingerprints: std::collections::BTreeMap<String, String>,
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
        // The Hub holds a media plane's token hash; machines serve bytes over Read instead.
        media_token_sha256: hex::encode(Sha256::digest(&random[4..36])),
        name: alias.clone(),
        provider: shape.provider,
        sku: sku.to_owned(),
        development: shape.ssh_key.map(|ssh_public_key| types::RentalDevelopment { ssh_public_key }),
        max_usd_micros_per_hour: shape.agreed.map(|agreed| agreed.usd_micros_per_hour),
        image: resolve_rental_image(shape.image),
        volume_id: None,
        sealed_volume_key_b64: None,
        sealed_volume_host_id: None,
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

/// What is in `home.keys()` and `home.ssh()` now.
fn rental_files(home: &Home) -> Vec<std::path::PathBuf> {
    let dirs = [home.keys(), home.ssh()].into_iter().filter_map(|dir| std::fs::read_dir(dir).ok());
    dirs.flat_map(|entries| entries.flatten()).map(|entry| entry.path()).collect()
}

/// Deletes those of `files` (`rental_files`) that are a rental's key or its `*.known_hosts`, and in neither of the protected sets.
fn prune_orphan_rental_files(
    home: &Home,
    files: &[std::path::PathBuf],
    protected_keys: &std::collections::HashSet<std::path::PathBuf>,
    protected_ids: &std::collections::HashSet<String>,
) {
    for path in files {
        remove_rental_key_if_unprotected(home, path, protected_keys);
        if is_ssh_known_hosts_in_ssh_dir(home, path)
            && let Some(rental_id) = path.file_name().and_then(|name| name.to_str()).and_then(|name| name.strip_suffix(".known_hosts"))
            && !protected_ids.contains(rental_id)
        {
            let _ = std::fs::remove_file(path);
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use ::api::machine as v1;
    use std::sync::atomic::{AtomicBool, Ordering};

    /// The Hub's phases of a boot in plain words, and its own words beside them for whoever looks closer (cl-1799).
    #[test]
    fn how_far_a_rental_is_is_said_in_words() {
        let said = |state: &str, phase: &str, activity: Option<&str>, pull: bool| {
            let pull = pull.then(|| types::RentalPull { observable: true, download_bytes: 1_000_000_000, download_total_bytes: 3_000_000_000, layers_complete: 2, layers_observed: 9, ..Default::default() });
            let boot = types::RentalBoot { attempt: 1, state: "booting".into(), phase: Some(phase.into()), activity: activity.map(Into::into), observed_at: "2026-12-28T01:13:00Z".into(), pull, ..Default::default() };
            let rental = types::Rental { state: state.into(), boot: Some(boot), ..Default::default() };
            (boot_phase(&rental).unwrap(), attempt(&rental).unwrap().phase.unwrap())
        };
        assert_eq!(said("booting", "container", None, false), ("its provider is starting it".into(), "container".into()));
        assert_eq!(said("booting", "container", None, true).0, "its provider is loading Cozy: 1GB of 3GB, 2 of 9 layers");
        assert_eq!(said("booting", "host", None, true), ("Cozy is starting on it".into(), "host".into()));
        assert_eq!(said("booting", "runtime", Some("machine: rc-autoupdate"), false), ("Cozy is starting on it".into(), "runtime: machine: rc-autoupdate".into()));
    }

    /// th-482: the Hub replaces a machine that can't open its GPUs, and the person reads one sentence for it.
    #[test]
    fn a_rental_replaced_for_its_gpu_says_so() {
        let replaced = |code: &str, detail: Option<&str>| {
            boot_phase(&types::Rental {
                state: "pending_acquisition".into(),
                detail: detail.map(Into::into),
                boot: Some(types::RentalBoot {
                    attempt: 2,
                    state: "replanning".into(),
                    replanned_from: Some(types::ReplannedBoot { attempt: 1, failure_code: code.into(), ..Default::default() }),
                    ..Default::default()
                }),
                ..Default::default()
            })
            .unwrap()
        };
        for code in ["gpus_unusable", "stuck_in_driver"] {
            assert_eq!(replaced(code, None), "its GPU didn't work, looking for another one");
        }
        assert_eq!(replaced("gpus_unusable", Some("1 taken")), "its GPU didn't work, looking for another one: 1 taken");
        assert_eq!(replaced("provider_boot_error", None), "finding another machine (attempt 2)");
    }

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

    /// Regression for `Owner decision (2026-12-18)` (`cl-1430`): `cozy machine end` (even without
    /// `--force`) must proceed immediately to release a rental without blocking on an "outputs not
    /// saved" safeguard, and legacy persisted `EndBody { "wait": true }` asks must deserialize
    /// cleanly without stalling.
    #[tokio::test]
    async fn end_here_releases_rental_immediately_without_waiting_for_unsaved_outputs() {
        use crate::store::RunJournal as _;

        let dir = tempfile::tempdir().unwrap();
        let home = Home::under(&dir.path().join("cozy-home"));
        home.open().unwrap();
        std::fs::create_dir_all(home.calcifer()).unwrap();
        let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
        let config = api::config::Config {
            hub_url: api::config::Origin::parse("http://127.0.0.1:9").unwrap(),
            ..Default::default()
        };
        let machines = crate::machines::Machines::start(calcifer.clone(), home, dir.path(), &config);

        // Seed a live rental machine row.
        let rental_row = crate::store::MachineRow {
            name: "rinslet".into(),
            kind: MachineKind::Rental,
            trust: crate::store::Trust::Own,
            hub: "https://hub.example.test".into(),
            rental_id: Some("rental-rinslet-1".into()),
            endpoint: None,
            key: dir.path().join("rinslet.pem"),
            state: MachineState::Ready,
            served: true,
            reason: None,
            tier: None,
        };
        calcifer.store.put_machine(&rental_row).unwrap();

        // Seed a settled run on `rinslet` with an unexported (owed) output.
        let run_id = crate::RunId::mint([0x44u8; 12]);
        let store = calcifer.maintenance_store();
        let new = crate::store::NewRun {
            project: None,
            id: run_id.clone(),
            kind: api::calcifer::Kind::Call,
            target: "_/flux.3/image".into(),
            hub: None,
            machine: Some("rinslet".into()),
            pinned: true,
            spec: v1::RunSpec::default(),
            out_dir: dir.path().join("runs"),
            warnings: vec![],
            inputs: vec![],
            wants: None,
            agreed: None,
            stays: vec![],
            batch: String::new(),
            job: None,
            task: crate::store::Task::None,
        };
        let (_, fresh) = store.submit("idem-rinslet-1", "digest-rinslet-1", new).unwrap();
        assert!(fresh);
        assert!(store.mark_sent(run_id.as_str(), "rinslet").unwrap());
        store
            .accept(
                run_id.as_str(),
                "rinslet",
                &v1::RunState {
                    id: run_id.as_str().to_owned(),
                    number: 1,
                    state: "running".into(),
                    ..Default::default()
                },
            )
            .unwrap();
        let outcome = v1::Outcome {
            status: "succeeded".into(),
            outputs: vec![v1::Product {
                output: "image".into(),
                index: 0,
                rev: 1,
                length: 1024,
                digest: format!("sha256:{}", "c".repeat(64)),
                media_type: "image/png".into(),
                ..Default::default()
            }],
            ..Default::default()
        };
        store.settle(run_id.as_str(), &outcome, 1).unwrap();
        assert!(
            store.has_exports_owed_on("rinslet").unwrap(),
            "test setup must have an unexported output on rinslet"
        );

        // Ending without `--force` must NOT enter an output-wait hold!
        let ended = machines.end_here(rental_row, false).expect("end_here succeeds");
        assert!(ended.changed);
        assert!(ended.abandoned.is_empty());
        assert_eq!(ended.machine.state, MachineState::Ending);
        assert!(
            ended.machine.ending.is_none(),
            "ending rental must not block on unsaved outputs (got: {:?})",
            ended.machine.ending
        );

        // Legacy persisted `EndBody` with `"wait": true` deserializes cleanly.
        let legacy = Ask {
            key: "end-legacy".into(),
            kind: AskKind::End,
            hub: String::new(),
            digest: String::new(),
            body: br#"{"wait":true,"by_pod":true}"#.to_vec(),
            machine: None,
            run: None,
            state: AskState::Pending,
            reason: None,
        };
        assert!(EndBody::of(&legacy).by_pod);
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
        prune_orphan_rental_files(&home, &rental_files(&home), &protected_keys, &protected_ids);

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
                    volume_id: None,
                    sealed_volume_key_b64: None,
                    sealed_volume_host_id: None,
                },
                quote: types::RentalQuote {
                    price_usd_micros_per_hour: 100,
                    container_disk_gb: 80,
                    expected_price: Default::default(),
                    provider: None,
                    datacenter: None,
                    warnings: vec![],
                    portable_volume_supported: false,
                    host_key_proof: None,
                },
                stopped: false,
                project_owned: true,
                volume_account_id: None,
                volume_region: None,
                volume_host_proof: None,
                volume_key_existed: false,
                trusted_host_fingerprints: Default::default(),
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

    /// cl-1798: Cozy clears away the keys that nothing needs whenever machines are listed, also just as an order is made and becomes a
    /// machine. That one keeps its key, or nothing could ever be sent to it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_rental_keeps_its_key_as_its_order_becomes_a_machine() {
        let dir = tempfile::tempdir().unwrap();
        let home = Home::under(dir.path());
        home.open().unwrap();
        std::fs::create_dir_all(home.keys()).unwrap();
        let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
        let machines = Machines::start_with_resume(calcifer.clone(), home.clone(), dir.path(), &api::config::Config::default(), false);
        let aliases: Vec<String> = (0..200).map(|n| format!("rent-{n:08x}")).collect();
        let done = AtomicBool::new(false);
        std::thread::scope(|threads| {
            threads.spawn(|| while !done.load(Ordering::Acquire) { machines.prune_ended_rental_artifacts(true); });
            for alias in &aliases {
                // As `ask_rent` and `settle_placed_rental` do it.
                lock(&machines.minting_rental_keys).insert(alias.clone());
                std::fs::write(home.rental_key(alias), b"its key").unwrap();
                let ask = Ask {
                    key: format!("order-{alias}"), kind: AskKind::Rent, hub: "https://tensorhub.com".into(), digest: alias.clone(), body: vec![],
                    machine: Some(alias.clone()), run: None, state: AskState::Pending, reason: None,
                };
                calcifer.store().begin_ask(&ask).unwrap();
                lock(&machines.minting_rental_keys).remove(alias);
                let row = MachineRow {
                    name: alias.clone(), kind: MachineKind::Rental, trust: crate::store::Trust::Own, hub: ask.hub.clone(), rental_id: Some(format!("pr-{alias}")),
                    endpoint: None, key: home.rental_key(alias), state: MachineState::Booting, served: false, reason: None, tier: None,
                };
                calcifer.store().settle_ask(&ask.key, Ok(Some(&row))).unwrap();
            }
            done.store(true, Ordering::Release);
        });
        let lost: Vec<_> = aliases.iter().filter(|alias| !home.rental_key(alias).exists()).collect();
        assert!(lost.is_empty(), "{} of {} have no key: {lost:?}", lost.len(), aliases.len());
        machines.close();
        calcifer.close();
    }

    /// The Hub lists what this account may rent, so it has to know who asks; and what it says when nothing is, is said (cl-1120).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_list_is_asked_as_who_is_signed_in_and_says_when_rentals_are_paused() {
        use axum::{Json, Router, http::{HeaderMap, StatusCode}, routing::get};
        let answer = |headers: HeaderMap| async move {
            match headers.get("authorization").and_then(|value| value.to_str().ok()) {
                Some(bearer) if bearer.eq_ignore_ascii_case("bearer test") => {
                    let paused = serde_json::json!({"error": {"code": "rental.paused", "message": "Rentals are unavailable for the moment."}});
                    (StatusCode::CONFLICT, Json(paused))
                }
                _ => (StatusCode::OK, Json(serde_json::json!([]))),
            }
        };
        let app = Router::new().route("/v1/rental-skus", get(answer)).route("/v1/rental-skus/{name}", get(answer));
        let listen = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let hub = config::Origin::parse(&format!("http://{}", listen.local_addr().unwrap())).unwrap();
        let hub_gone = tokio::spawn(async move { axum::serve(listen, app).await.unwrap() }).abort_handle();
        let dir = tempfile::tempdir().unwrap();
        let home = Home::under(dir.path());
        home.open().unwrap();
        crate::runs::tests::signed_in(&home, &hub);
        let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
        let cfg = api::config::Config { hub_url: hub.clone(), ..Default::default() };
        let machines = Machines::start_with_resume(calcifer.clone(), home, dir.path(), &cfg, false);
        for refused in [machines.rental_skus(hub.as_str()).await.err(), machines.admit_sku(hub.as_str(), "rtx-4090", 1).await.err()] {
            let refused = refused.expect("rentals are paused");
            assert_eq!(refused.message, "Rentals are unavailable for the moment.");
            // Final: an order answered so isn't asked again until the Hub takes it.
            assert_ne!(refused.kind, Kind::Unavailable, "{refused:?}");
        }
        hub_gone.abort();
        machines.close();
        calcifer.close();
    }

    /// A rent asked again while its Hub hasn't answered the first is that one order, unless that one agreed to a higher price than this one
    /// does: then nothing is joined, and nothing more is ordered (cl-1721).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_unanswered_order_is_joined_at_no_higher_price_than_agreed() {
        use axum::{Json, Router, http::{HeaderMap, StatusCode}, routing::post};
        let orders = Arc::<Mutex<std::collections::BTreeSet<String>>>::default();
        let heard = orders.clone();
        let app = Router::new()
            .route("/v1/rental-quotes", post(|| async { Json(serde_json::json!({"price_usd_micros_per_hour": 1_440_000, "container_disk_gb": 300, "expected_price": {}})) }))
            .route("/v1/rentals", post(move |headers: HeaderMap| async move {
                lock(&heard).insert(headers["idempotency-key"].to_str().unwrap().to_owned());
                (StatusCode::SERVICE_UNAVAILABLE, Json(serde_json::json!({"error": {"kind": "unavailable", "code": "hub_restarting", "message": "Restarting"}})))
            }));
        let listen = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let hub = config::Origin::parse(&format!("http://{}", listen.local_addr().unwrap())).unwrap();
        let hub_gone = tokio::spawn(async move { axum::serve(listen, app).await.unwrap() }).abort_handle();

        let dir = tempfile::tempdir().unwrap();
        let home = Home::under(dir.path());
        home.open().unwrap();
        crate::runs::tests::signed_in(&home, &hub);
        let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
        let cfg = api::config::Config { hub_url: hub.clone(), ..Default::default() };
        let machines = Machines::start_with_resume(calcifer.clone(), home, dir.path(), &cfg, false);
        let rent = async |key: &str, usd_micros_per_hour| {
            let shape = Shape {
                agreed: Some(Agreed {
                    usd_micros_per_hour,
                    acknowledge_volume_key_loss: false,
                }),
                ..Shape::default()
            };
            machines.rent(key, hub.as_str(), "rtx-4090", shape).await.err().expect("no order was taken")
        };
        assert_eq!(rent("first", 1_440_000).await.code, "hub_restarting");
        let dearer = rent("cheaper", 1_100_000).await;
        assert!(dearer.code == "rental_order_pending" && dearer.message.contains("up to $1.44/h, more than the $1.10/h"), "{dearer:?}");
        assert_eq!(rent("same", 1_440_000).await.code, "hub_restarting");
        assert_eq!(*lock(&orders), ["first".to_owned()].into());
        hub_gone.abort();
        machines.close();
        calcifer.close();
    }

    #[test]
    fn why_an_order_found_nothing_is_said_in_words() {
        let said = |why: &str, gpus| unfilled(why, "rtx-4090", gpus);
        assert_eq!(said("no rtx-4090 x1 is on sale from any provider", None), "no RTX 4090 is free anywhere right now");
        assert_eq!(said("every rtx-4090 x2 on sale was tried for this order: 1 had no capacity twice", Some(2)), "no 2× RTX 4090 is free anywhere right now");
        assert_eq!(
            said("no rtx-4090 x1 is on sale at the 1.000 USD per hour agreed; the cheapest that fits costs 1.250 USD per hour", Some(1)),
            "no RTX 4090 is on sale at the $1.00/h agreed; the cheapest that fits costs $1.25/h"
        );
        assert_eq!(said("boot_idle", None), "its provider didn't get it started");
    }

    /// The projects are looked through before the first answer: only for a project's order, and only until it's found (cl-1549).
    #[cfg(target_os = "linux")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_start_looks_for_a_projects_order_no_further_than_its_project() {
        use crate::{project::vault::start_tests::{Opens, closed, made}, store::RunStore};
        let dir = tempfile::tempdir().unwrap();
        let base = platform::durable::canonical(dir.path()).unwrap();
        let home = Home::under(&base.join("home"));
        home.open().unwrap();
        let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
        let cfg = api::config::Config { hub_url: config::Origin::parse("http://127.0.0.1:9").unwrap(), ..Default::default() };
        let machines = Machines::start_with_resume(calcifer.clone(), home, &base, &cfg, false);
        let api = crate::api::Api::new(calcifer.clone(), machines.clone(), "orders-test");
        let folders: Vec<_> = (0..12).map(|n| base.join(format!("film-{n}"))).collect();
        let ids = made(&api, &folders).await;
        // The one used last has a run that waits for a machine of its own, held from placement as an order's run is.
        let (id, folder) = (&ids[11], &folders[11]);
        let run = crate::store::NewRun {
            project: Some(id.clone()), id: RunId::mint([7; 12]), kind: api::calcifer::Kind::Call, target: "qwen4/ask".into(), hub: None, machine: None,
            pinned: false, spec: Default::default(), out_dir: crate::project::landing(folder), warnings: vec![], inputs: vec![],
            wants: Some("new:rtx-4090".into()), agreed: None, stays: vec![], batch: String::new(), job: None, task: crate::store::Task::None,
        };
        let asked = run.id.clone();
        lock(&machines.renting).insert(asked.clone());
        RunStore::Project(api.projects.store(&api, id).await.unwrap()).submit("run", "d", run).unwrap();
        let waits = |key: &str| Ask {
            key: key.into(), kind: AskKind::Rent, hub: cfg.hub_url.to_string(), digest: key.into(), body: b"{}".to_vec(),
            machine: Some("rent-abc".into()), run: None, state: AskState::Pending, reason: None,
        };
        let open = || api.projects.accessible().len();
        // As a start finds them: none open.
        closed(&api);
        let opens = Opens::of(&folders);

        // Your own order, no project's.
        calcifer.store().begin_ask(&waits("mine")).unwrap();
        api.projects.claim_boot_orders(&api).await;
        assert!(opens.since().is_empty() && open() == 0);

        let key = Machines::project_run_order_key(&asked);
        calcifer.store().begin_ask(&waits(&key)).unwrap();
        api.projects.claim_boot_orders(&api).await;
        assert_eq!(machines.claimed_run(&key), Some(asked));
        assert_eq!(opens.since().into_iter().collect::<Vec<_>>(), [folder.clone()]);

        // One no project has is looked for in each, and opens none that has nothing going.
        calcifer.store().begin_ask(&waits("run-gone")).unwrap();
        api.projects.claim_boot_orders(&api).await;
        assert_eq!((opens.since().len(), open()), (12, 1));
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

    type Calls = Arc<Mutex<Vec<(String, Option<String>)>>>;

    /// A rental another computer ordered, `ryuk`: a machine behind real TLS that takes calls signed with the keys its `lease` names, and
    /// its Hub.
    pub(crate) struct Elsewhere {
        pub(crate) hub: config::Origin,
        pub(crate) pin: [u8; 32],
        pub(crate) lease: Arc<Mutex<Vec<String>>>,
        /// Each signed call the machine got, with its signer (none for one it refused), and each key the Hub revoked.
        pub(crate) calls: Calls,
        /// Whether the Hub has it as this account's.
        pub(crate) ours: Arc<AtomicBool>,
        /// The machine takes calls and answers none, as it never answers an unlock.
        pub(crate) silent: Arc<AtomicBool>,
        serving: [tokio::task::AbortHandle; 2],
    }

    impl Drop for Elsewhere {
        fn drop(&mut self) {
            self.serving.iter().for_each(|task| task.abort());
        }
    }

    impl Elsewhere {
        pub(crate) async fn new() -> Self {
            use ::api::machine::{NodePhase, StatusFrame, Swap, capability::{MlDsa65VerifyingKey, verify}};
            use axum::{Json, Router, http::{HeaderMap, Method, StatusCode, Uri}, response::{IntoResponse as _, Sse, sse::Event}, routing::{delete, get}};
            use futures_util::StreamExt as _;

            let (lease, calls) = (Arc::<Mutex<Vec<String>>>::default(), Calls::default());
            let (ours, silent) = (Arc::new(AtomicBool::new(true)), Arc::<AtomicBool>::default());
            let pin = Arc::new(std::sync::OnceLock::<[u8; 32]>::new());
            let refuse = |status: StatusCode, kind: &str, code: &str, why: String| {
                (status, Json(serde_json::json!({"error": {"kind": kind, "code": code, "message": why}}))).into_response()
            };
            let machine = Router::new().fallback({
                let (lease, calls, pin, silent) = (lease.clone(), calls.clone(), pin.clone(), silent.clone());
                move |method: Method, uri: Uri, headers: HeaderMap| async move {
                    let token = headers.get("authorization").and_then(|v| v.to_str().ok()).and_then(|v| v.strip_prefix("Cozy-Cap ")).unwrap_or("");
                    let keys: Vec<_> = lock(&lease).iter().map(|key| MlDsa65VerifyingKey::from_bytes(&URL_SAFE_NO_PAD.decode(key).unwrap()).unwrap()).collect();
                    let name = ::api::ids::Digest::from_bytes(*pin.get().unwrap()).to_string();
                    let signed = verify(token, &name, &keys, crate::store::now_ms() / 1000, "");
                    let path = uri.path().to_owned();
                    // A call that carries no signature asks which machine this is.
                    if !token.is_empty() {
                        let signer = signed.as_ref().ok().map(|(_, key)| URL_SAFE_NO_PAD.encode(key.as_bytes()));
                        lock(&calls).push((format!("{method} {path}"), signer));
                    }
                    if silent.load(Ordering::Acquire) {
                        return std::future::pending().await;
                    }
                    let mut frame = StatusFrame::default();
                    frame.node.capabilities = vec![::api::node_status::node_cap::FINGERPRINT_AUTH_V1.into()];
                    if token.is_empty() && path == "/v1/status" {
                        frame.swap = Some(Swap::Off);
                        return Json(frame).into_response();
                    }
                    if let Err(why) = signed {
                        return refuse(StatusCode::UNAUTHORIZED, "credential", "capability_invalid", why.to_string());
                    }
                    if path.ends_with("/unlock") {
                        return std::future::pending().await;
                    }
                    if method == Method::GET && path == "/v1/runs" {
                        return refuse(StatusCode::LOCKED, "conflict", "vault_locked", "it isn't open here".into());
                    }
                    if method == Method::POST && path.ends_with("/lock") {
                        return Json(serde_json::json!({"scope": "", "locked": true})).into_response();
                    }
                    if method == Method::POST && path == "/v1/runs" {
                        return refuse(StatusCode::CONFLICT, "conflict", "not_taken", "it takes no runs".into());
                    }
                    if path.starts_with("/v1/runs") {
                        return refuse(StatusCode::NOT_FOUND, "not_found", "run_not_found", "no such run".into());
                    }
                    (frame.node.phase, frame.swap) = (NodePhase::Ready, Some(Swap::Disk));
                    if headers.get("accept").is_some_and(|accept| accept == "text/event-stream") {
                        let first = Event::default().event("status").json_data(frame).unwrap();
                        let open = futures_util::stream::iter([Ok::<_, std::convert::Infallible>(first)]).chain(futures_util::stream::pending());
                        return Sse::new(open).into_response();
                    }
                    Json(frame).into_response()
                }
            });
            let (address, cert, answering) = crate::machine_client::tests::spawn_tls_router(machine).await;
            pin.set(pin_of(&cert).unwrap()).unwrap();

            let listed = serde_json::json!({
                "rental_id": "rental-1", "name": "rental-0a0b0c0d", "machine_name": "ryuk", "state": "ready",
                "worker_id": "worker-1", "worker_address": address, "cert_pem": cert,
            });
            let app = Router::new()
                .route("/v1/rentals", get({
                    let (ours, listed) = (ours.clone(), listed.clone());
                    move || async move { Json(serde_json::json!({"rentals": if ours.load(Ordering::Acquire) { vec![listed] } else { vec![] }})) }
                }))
                .route("/v1/rentals/{id}", get({
                    let ours = ours.clone();
                    move || async move {
                        match ours.load(Ordering::Acquire) {
                            true => Json(listed).into_response(),
                            false => refuse(StatusCode::NOT_FOUND, "not_found", "rental.not_found", "the rental is not visible to this caller".into()),
                        }
                    }
                }))
                .route("/v1/auth/v1/me/sign-in-keys/{id}", delete({
                    let (lease, calls) = (lease.clone(), calls.clone());
                    move || async move {
                        lock(&lease).clear();
                        lock(&calls).push(("revoked".into(), None));
                        StatusCode::NO_CONTENT
                    }
                }));
            let listen = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let hub = config::Origin::parse(&format!("http://{}", listen.local_addr().unwrap())).unwrap();
            // What a run's access is made of, in the test's own form.
            let at = hub.to_string();
            let app = app
                .route("/v1/accounts/current", get(|| async { Json(serde_json::json!({"name": "a", "user_id": "u", "orgs": []})) }))
                .route("/v1/execution-environment", get({
                    let at = at.clone();
                    move || async move { Json(serde_json::json!({"environment": {"TENSORHUB_ORIGIN": at, "TENSORHUB_PUBLIC_ORIGIN": at}})) }
                }))
                .route("/.well-known/oauth-protected-resource", get(move || async move {
                    Json(serde_json::json!({"resource": at, "authorization_servers": [], "authorization_details_types_supported": []}))
                }));
            let listing = tokio::spawn(async move { axum::serve(listen, app).await.unwrap() }).abort_handle();
            Self { hub, pin: *pin.get().unwrap(), lease, calls, ours, silent, serving: [answering, listing] }
        }

        /// Signs the computer at `home` in with a new key, which the lease names only once told to.
        pub(crate) fn sign_in(&self, home: &Home) -> String {
            crate::runs::tests::signed_in(home, &self.hub);
            ::api::hub::DeviceKey::load(&self.hub.device_key(home)).unwrap().public_key()
        }

        pub(crate) fn admit(&self, key: &str) {
            *lock(&self.lease) = vec![key.to_owned()];
        }

        pub(crate) async fn soon(&self, what: &str, done: impl Fn() -> bool) {
            let done = async { while !done() { tokio::time::sleep(Duration::from_millis(20)).await } };
            tokio::time::timeout(Duration::from_secs(30), done).await.unwrap_or_else(|_| {
                let calls: Vec<_> = lock(&self.calls).iter().map(|(call, signer)| (call.clone(), signer.as_ref().map(|key| key[..8].to_owned()))).collect();
                panic!("{what}: {calls:?}")
            });
        }

        fn computer(&self, dir: &std::path::Path) -> (Arc<crate::Calcifer>, Arc<Machines>, Home) {
            let home = Home::under(dir);
            home.open().unwrap();
            let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
            let cfg = config::Config { hub_url: self.hub.clone(), ..Default::default() };
            (calcifer.clone(), Machines::start_with_resume(calcifer, home.clone(), dir, &cfg, false), home)
        }
    }

    /// A rental another client of the account ordered answers this computer's device key, which the Hub's lease names on it, and no
    /// device the lease doesn't name (another account's). Signed out, nothing goes to it any more, over a connection held since either;
    /// signed in again, all is signed with the new key.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_rental_ordered_on_another_computer_answers_this_ones_device_key_cl1630() {
        use futures_util::StreamExt as _;

        let rental = Elsewhere::new().await;
        let (hub, calls) = (&rental.hub, &rental.calls);
        let dir = tempfile::tempdir().unwrap();
        let (calcifer, machines, home) = rental.computer(dir.path());
        rental.admit(&rental.sign_in(&home));
        machines.list_hub(hub.as_str()).await;

        let row = calcifer.maintenance_store().machine("ryuk").unwrap().expect("the Hub's rental isn't listed here");
        assert!(!machines.ordered_here(&row));
        let link = calcifer.link("ryuk").unwrap().unwrap();
        assert_eq!(link.status().await.unwrap().node.phase, ::api::machine::NodePhase::Ready);

        // Signed out of a key the Hub still names, as one from a file is (`cozy login --key`): the machine would still take it.
        let mut open = link.watch().await.unwrap();
        assert!(open.next().await.unwrap().is_ok());
        // Calcifer follows it too, with a call of its own: answered by now, so none is on its way as the calls are counted.
        rental.soon("Calcifer doesn't follow it", || machines.live_frame("ryuk").is_some()).await;
        std::fs::remove_file(hub.device_key(&home)).unwrap();
        assert!(machines.account_signed_out(hub).await.is_empty());
        let ends = async { while open.next().await.is_some() {} };
        tokio::time::timeout(Duration::from_secs(30), ends).await.expect("its status stream stays open");
        assert!(link.status().await.is_err(), "a connection held since before still commands it");
        assert!(calcifer.link("ryuk").err().unwrap().contains("isn't signed in"));
        lock(calls).clear();
        tokio::time::sleep(Duration::from_secs(2)).await; // Calcifer asks an unreachable machine again after 0.5 and 1 s
        assert!(lock(calls).is_empty(), "calls went to it, signed out");

        // Signed in again, Calcifer opens its status stream by itself.
        let key = rental.sign_in(&home);
        rental.admit(&key);
        machines.account_signed_in(hub).await;
        rental.soon("it isn't followed again", || !lock(calls).is_empty()).await;
        let link = calcifer.link("ryuk").unwrap().unwrap();
        assert!(link.status().await.is_ok());
        assert!(lock(calls).iter().all(|(_, signer)| signer.as_ref() == Some(&key)), "a call wasn't signed with the new key");

        // The machine's lease names another account's devices only.
        let other = MlDsa65Keypair::generate().unwrap();
        rental.admit(&URL_SAFE_NO_PAD.encode(other.public_key()));
        assert!(link.status().await.is_err(), "a device the lease doesn't name was let in");

        // The key that belongs to the machine or none: an unreadable one is refused, though another key of this computer reads.
        let own = home.rental_key("rental-0a0b0c0d");
        write_key(&own, &other).unwrap();
        std::fs::write(hub.device_key(&home), b"{").unwrap();
        assert_eq!(crate::machines::row_signer(&row).err().unwrap().code, "key_unreadable");
        rental.sign_in(&home);
        std::fs::write(&own, b"{").unwrap();
        let ordered = MachineRow { key: own, ..row };
        assert_eq!(crate::machines::row_signer(&ordered).err().unwrap().code, "key_unreadable");

        machines.close();
        calcifer.close();
    }

    /// What anybody may read off a rental never counts as its status here: where an encrypted project's work goes stands on its answer to a
    /// signed call.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_rentals_status_is_its_answer_to_a_signed_call() {
        let rental = Elsewhere::new().await;
        let dir = tempfile::tempdir().unwrap();
        let (calcifer, machines, home) = rental.computer(dir.path());
        let key = rental.sign_in(&home);
        machines.list_hub(rental.hub.as_str()).await;
        assert!(calcifer.link("ryuk").unwrap().unwrap().status().await.is_err(), "it doesn't know this key yet");
        assert!(machines.frame("ryuk").is_none());

        rental.admit(&key);
        rental.soon("Calcifer doesn't follow it", || machines.live_frame("ryuk").is_some()).await;
        assert_eq!(machines.live_frame("ryuk").unwrap().swap, Some(::api::machine::Swap::Disk));
        machines.close();
        calcifer.close();
    }

    /// A rental asks its Hub for the account's keys every few seconds, so it refuses a new one at first: a run waits until it takes it, and
    /// goes there as the run it was. One for a rental that isn't this account's fails.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_run_waits_until_a_rental_knows_this_computers_new_key() {
        let rental = Elsewhere::new().await;
        let dir = tempfile::tempdir().unwrap();
        let (calcifer, machines, home) = rental.computer(dir.path());
        let first = rental.sign_in(&home);
        rental.admit(&first);
        machines.list_hub(rental.hub.as_str()).await;
        assert!(calcifer.link("ryuk").unwrap().unwrap().status().await.is_ok());

        let sent = || lock(&rental.calls).iter().filter(|(call, _)| call == "POST /v1/runs").map(|(_, signer)| signer.clone()).collect::<Vec<_>>();
        let record = |key: &str| calcifer.record(&calcifer.maintenance_store().keyed(key).unwrap().unwrap()).unwrap();
        let limit = || ::api::calcifer::MachineUpdate { gpu_memory_limit: Some(0), ..Default::default() };

        let key = rental.sign_in(&home);
        machines.account_signed_in(&rental.hub).await;
        machines.update("waits", "ryuk", limit()).await.unwrap();
        let waits = |key: &str| record(key).waiting.is_some_and(|why| why.contains("doesn't know this computer's key yet"));
        rental.soon("the run doesn't say what it waits for", || waits("waits")).await;
        assert_eq!(record("waits").reason, None);
        assert!(!sent().iter().any(Option::is_some), "it was taken with a key the lease doesn't name");
        rental.admit(&key);
        rental.soon("the run wasn't sent with the new key", || sent().contains(&Some(key.clone()))).await;
        rental.soon("the machine's answer wasn't recorded", || record("waits").reason.is_some_and(|reason| reason.code == "not_taken")).await;

        // Signed in to another account, whose Hub knows no such rental.
        rental.sign_in(&home);
        machines.account_signed_in(&rental.hub).await;
        machines.update("fails", "ryuk", limit()).await.unwrap();
        rental.soon("the second run wasn't refused", || waits("fails")).await;
        rental.ours.store(false, Ordering::Release);
        rental.soon("the run of another account's rental still waits", || record("fails").reason.is_some()).await;
        let reason = record("fails").reason.unwrap();
        assert_eq!(reason.code, "machine_unauthorized");
        assert!(!reason.message.contains("Pair again"), "{}", reason.message);

        machines.close();
        calcifer.close();
    }

    /// End-to-end verification of zero-knowledge post-quantum portable volume rentals:
    /// 1. First-use quote surfaces exact loss disclosure; unacknowledged rent fails loudly before
    ///    writing any key file or calling `POST /v1/rentals`.
    /// 2. Acknowledged rent creates a per-account key file, directly proves the target host over
    ///    pure PQ-TLS (`MLKEM1024` + `ML_DSA_65`), pins the host's identity, seals the 512-bit
    ///    key with AAD `(scoped_volume_id, host_id, kem_key_id)`, sends ONLY the opaque sealed
    ///    blob to the Hub (zero plaintext in wire payload or SQLite `state.db`), and the host
    ///    recovers the exact 512-bit key.
    /// 3. `wake_rental` re-proves the pinned host over PQ-TLS, seals a fresh ciphertext, and
    ///    succeeds; if the Hub tries to redirect to a MITM host with a different `ML-DSA-65`
    ///    identity for the same `host_id`, Calcifer refuses with `host_identity_key_changed`.
    /// 4. Switching to a second account on the same Hub & region requires an independent
    ///    acknowledgement and produces an independent volume key file.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn zero_knowledge_portable_volume_rent_wake_mitm_and_per_account_isolation() {
        use axum::{
            Json, Router,
            extract::Path as AxumPath,
            routing::{get, post},
        };
        use crate::volume_proof::tests::MockPqKeyProofHost;

        let host = Arc::new(MockPqKeyProofHost::spawn("host-01").await);
        let mitm = Arc::new(MockPqKeyProofHost::spawn("host-01").await);
        let evil_host = Arc::new(MockPqKeyProofHost::spawn("host-evil-99").await);
        let use_mitm = Arc::new(AtomicBool::new(false));
        let use_evil_quote = Arc::new(AtomicBool::new(false));
        let use_evil_wake = Arc::new(AtomicBool::new(false));
        let active_user = Arc::new(Mutex::new("acct-alice".to_owned()));
        let create_bodies: Arc<Mutex<Vec<serde_json::Value>>> = Arc::default();
        let wake_bodies: Arc<Mutex<Vec<serde_json::Value>>> = Arc::default();
        let stored_vol_id: Arc<Mutex<Option<String>>> = Arc::default();

        let app = Router::new()
            .route(
                "/v1/accounts/current",
                get({
                    let active_user = active_user.clone();
                    move || {
                        let active_user = active_user.clone();
                        async move {
                            let uid = lock(&active_user).clone();
                            Json(serde_json::json!({"name": uid, "user_id": uid, "orgs": []}))
                        }
                    }
                }),
            )
            .route(
                "/v1/rental-quotes",
                post({
                    let host = host.clone();
                    let evil_host = evil_host.clone();
                    let use_evil_quote = use_evil_quote.clone();
                    move || {
                        let host = host.clone();
                        let evil_host = evil_host.clone();
                        let use_evil_quote = use_evil_quote.clone();
                        async move {
                            let proof = if use_evil_quote.load(Ordering::Acquire) {
                                evil_host.advertised(None)
                            } else {
                                host.advertised(None)
                            };
                            Json(serde_json::json!({
                                "price_usd_micros_per_hour": 1_500_000,
                                "container_disk_gb": 300,
                                "expected_price": {},
                                "portable_volume_supported": true,
                                "host_key_proof": proof,
                            }))
                        }
                    }
                }),
            )
            .route(
                "/v1/rentals",
                post({
                    let create_bodies = create_bodies.clone();
                    let stored_vol_id = stored_vol_id.clone();
                    let host = host.clone();
                    move |Json(body): Json<serde_json::Value>| {
                        let create_bodies = create_bodies.clone();
                        let stored_vol_id = stored_vol_id.clone();
                        let host = host.clone();
                        async move {
                            let vol_id = body
                                .get("volume_id")
                                .and_then(serde_json::Value::as_str)
                                .map(str::to_owned);
                            *lock(&stored_vol_id) = vol_id.clone();
                            let seq = {
                                let mut list = lock(&create_bodies);
                                list.push(body.clone());
                                list.len()
                            };
                            Json(serde_json::json!({
                                "rental_id": format!("pr-zk-{seq}"),
                                "name": body["name"],
                                "machine_name": format!("zk-box-{seq}"),
                                "state": "booting",
                                "sku": "rtx-pro-6000",
                                "requested_accelerator_model": "RTX PRO 6000",
                                "accelerator_count": 1,
                                "hourly_rate_usd_micros": 1_500_000,
                                "container_disk_gb": 300,
                                "creator_public_key": body["creator_public_key"],
                                "volume_id": vol_id,
                                "host_key_proof": host.advertised(None),
                                "created_at": "2026-12-28T00:00:00Z",
                            }))
                        }
                    }
                }),
            )
            .route(
                "/v1/rentals/{id}",
                get({
                    let host = host.clone();
                    let mitm = mitm.clone();
                    let evil_host = evil_host.clone();
                    let use_mitm = use_mitm.clone();
                    let use_evil_wake = use_evil_wake.clone();
                    let stored_vol_id = stored_vol_id.clone();
                    let active_user = active_user.clone();
                    let create_bodies = create_bodies.clone();
                    move |AxumPath(id): AxumPath<String>| {
                        let host = host.clone();
                        let mitm = mitm.clone();
                        let evil_host = evil_host.clone();
                        let use_mitm = use_mitm.clone();
                        let use_evil_wake = use_evil_wake.clone();
                        let stored_vol_id = stored_vol_id.clone();
                        let active_user = active_user.clone();
                        let create_bodies = create_bodies.clone();
                        async move {
                            let vol_id = lock(&stored_vol_id).clone();
                            let uid = lock(&active_user).clone();
                            let creator_pk = lock(&create_bodies)
                                .first()
                                .and_then(|b| b.get("creator_public_key"))
                                .and_then(serde_json::Value::as_str)
                                .unwrap_or_default()
                                .to_owned();
                            let scoped = vol_id
                                .as_deref()
                                .map(|v| ::api::volume_key::scope_volume_id(&uid, v).unwrap());
                            let proof = if use_evil_wake.load(Ordering::Acquire) {
                                evil_host.advertised(scoped)
                            } else if use_mitm.load(Ordering::Acquire) {
                                mitm.advertised(scoped)
                            } else {
                                host.advertised(scoped)
                            };
                            Json(serde_json::json!({
                                "rental_id": id,
                                "name": "rent-zk1",
                                "machine_name": "zk-box",
                                "state": "parked",
                                "sku": "rtx-pro-6000",
                                "requested_accelerator_model": "RTX PRO 6000",
                                "accelerator_count": 1,
                                "hourly_rate_usd_micros": 1_500_000,
                                "container_disk_gb": 300,
                                "creator_public_key": creator_pk,
                                "volume_id": vol_id,
                                "host_key_proof": proof,
                                "created_at": "2026-12-28T00:00:00Z",
                            }))
                        }
                    }
                }),
            )
            .route(
                "/v1/rentals/{id}/wake",
                post({
                    let wake_bodies = wake_bodies.clone();
                    let stored_vol_id = stored_vol_id.clone();
                    move |AxumPath(id): AxumPath<String>, Json(body): Json<serde_json::Value>| {
                        let wake_bodies = wake_bodies.clone();
                        let stored_vol_id = stored_vol_id.clone();
                        async move {
                            lock(&wake_bodies).push(body);
                            let vol_id = lock(&stored_vol_id).clone();
                            Json(serde_json::json!({
                                "rental_id": id,
                                "name": "rent-zk1",
                                "machine_name": "zk-box",
                                "state": "booting",
                                "sku": "rtx-pro-6000",
                                "requested_accelerator_model": "RTX PRO 6000",
                                "accelerator_count": 1,
                                "hourly_rate_usd_micros": 1_500_000,
                                "container_disk_gb": 300,
                                "volume_id": vol_id,
                                "created_at": "2026-12-28T00:00:00Z",
                            }))
                        }
                    }
                }),
            );

        let listen = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let hub = config::Origin::parse(&format!("http://{}", listen.local_addr().unwrap())).unwrap();
        let hub_task = tokio::spawn(async move { axum::serve(listen, app).await.unwrap() }).abort_handle();

        let dir = tempfile::tempdir().unwrap();
        let home = Home::under(dir.path());
        home.open().unwrap();
        crate::runs::tests::signed_in(&home, &hub);
        let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
        let cfg = api::config::Config { hub_url: hub.clone(), ..Default::default() };
        let machines = Machines::start_with_resume(calcifer.clone(), home.clone(), dir.path(), &cfg, false);

        // 1. First-use quote surfaces the exact plain-English loss disclosure.
        let quoted = machines
            .quote(
                hub.as_str(),
                "rtx-pro-6000",
                Shape {
                    volume_region: Some("us-east".into()),
                    ..Shape::default()
                },
            )
            .await
            .unwrap();
        assert!(quoted.portable_volume_supported);
        assert_eq!(
            quoted.volume_key_loss_disclosure.as_deref(),
            Some(::api::volume_key::VOLUME_KEY_LOSS_DISCLOSURE)
        );

        // 2. Unacknowledged rent fails loudly BEFORE creating any key file or calling Hub create.
        let unacked = machines
            .rent(
                "zk-unacked",
                hub.as_str(),
                "rtx-pro-6000",
                Shape {
                    volume_region: Some("us-east".into()),
                    acknowledge_volume_key_loss: false,
                    ..Shape::default()
                },
            )
            .await
            .unwrap_err();
        assert_eq!(unacked.code, "volume_key_loss_acknowledgement_required");
        assert_eq!(unacked.message, ::api::volume_key::VOLUME_KEY_LOSS_DISCLOSURE);
        assert!(
            !hub.account_volume_key(&home, "acct-alice", "us-east")
                .unwrap()
                .exists()
        );
        assert!(lock(&create_bodies).is_empty());

        // 3. Acknowledged rent creates per-account key, proves host directly over PQ-TLS, pins it,
        //    seals key with single-use seal_nonce + creator_public_key AAD, and sends ONLY opaque
        //    sealed_volume_key_b64 (zero plaintext anywhere!).
        let rented = machines
            .rent(
                "zk-acked",
                hub.as_str(),
                "rtx-pro-6000",
                Shape {
                    volume_region: Some("us-east".into()),
                    acknowledge_volume_key_loss: true,
                    ..Shape::default()
                },
            )
            .await
            .unwrap();
        let alice_key = ::api::volume_key::VolumeKey::load_for_account(
            &hub,
            &home,
            "acct-alice",
            Some("us-east"),
        )
        .unwrap()
        .expect("Alice volume key persisted");
        let alice_scoped = alice_key.scoped_volume_id().unwrap();

        let sent_create = lock(&create_bodies).clone();
        assert_eq!(sent_create.len(), 1);
        assert_eq!(sent_create[0]["volume_id"], alice_key.volume_id);
        assert_eq!(sent_create[0]["sealed_volume_host_id"], "host-01");
        assert!(sent_create[0].get("user_volume_key_hex").is_none());
        let create_creator_pk = sent_create[0]["creator_public_key"]
            .as_str()
            .expect("creator_public_key sent");
        let create_sealed = sent_create[0]["sealed_volume_key_b64"]
            .as_str()
            .expect("sealed_volume_key_b64 sent");
        let create_body_str = sent_create[0].to_string();
        assert!(!create_body_str.contains(&hex::encode(alice_key.key_bytes())));

        // Verify persisted ask in SQLite holds NO sealed or plaintext key bytes.
        let persisted_ask = calcifer.store().ask("zk-acked").unwrap().expect("ask recorded");
        let ask_body_text = String::from_utf8_lossy(&persisted_ask.body);
        assert!(!ask_body_text.contains(create_sealed));
        assert!(!ask_body_text.contains(&hex::encode(alice_key.key_bytes())));

        // Real host decapsulates the sealed envelope to recover the exact 512-bit volume key!
        let host_opened = host
            .unseal(create_sealed, &alice_scoped, create_creator_pk)
            .unwrap();
        assert_eq!(&host_opened, alice_key.key_bytes());
        // Replay of the exact same sealed blob MUST fail!
        assert!(host.unseal(create_sealed, &alice_scoped, create_creator_pk).is_err());

        // 3b. Compromised Hub returning brand-new host_id "host-evil-99" + attacker endpoint for
        //     Alice's EXISTING volume key MUST be BLOCKED (`host_identity_unpinned`)!
        use_evil_quote.store(true, Ordering::Release);
        let evil_rent_err = machines
            .rent(
                "zk-evil-host",
                hub.as_str(),
                "rtx-pro-6000",
                Shape {
                    volume_region: Some("us-east".into()),
                    acknowledge_volume_key_loss: true,
                    ..Shape::default()
                },
            )
            .await
            .unwrap_err();
        assert_eq!(evil_rent_err.code, "host_identity_unpinned");
        assert_eq!(
            evil_rent_err.metadata.as_ref().unwrap()["host_id"],
            "host-evil-99"
        );
        assert_eq!(
            lock(&create_bodies).len(),
            1,
            "blocked unpinned host MUST NOT transmit sealed key to Hub"
        );
        use_evil_quote.store(false, Ordering::Release);

        // 4. Wake re-proves the pinned host over PQ-TLS and sends a fresh sealed ciphertext + host_id.
        let machine_name = rented.machine.name.clone();
        let _woke = machines
            .wake_rental(&machine_name, Some("us-east".into()), Default::default())
            .await
            .expect("wake succeeds against pinned host");
        let sent_wakes = lock(&wake_bodies).clone();
        assert_eq!(sent_wakes.len(), 1);
        assert_eq!(sent_wakes[0]["volume_id"], alice_key.volume_id);
        assert_eq!(sent_wakes[0]["sealed_volume_host_id"], "host-01");
        assert!(sent_wakes[0].get("user_volume_key_hex").is_none());
        let wake_sealed = sent_wakes[0]["sealed_volume_key_b64"]
            .as_str()
            .expect("wake carries sealed_volume_key_b64");
        assert_ne!(wake_sealed, create_sealed, "fresh ML-KEM-1024 encapsulation on wake");
        assert_eq!(
            &host
                .unseal(wake_sealed, &alice_scoped, create_creator_pk)
                .unwrap(),
            alice_key.key_bytes()
        );

        // 5. MITM identity swap on wake MUST be refused loudly before calling Hub /wake!
        use_mitm.store(true, Ordering::Release);
        let mitm_err = machines
            .wake_rental(&machine_name, Some("us-east".into()), Default::default())
            .await
            .unwrap_err();
        assert_eq!(mitm_err.code, "host_identity_key_changed");
        assert_eq!(lock(&wake_bodies).len(), 1, "MITM wake MUST NOT transmit anything to Hub");
        use_mitm.store(false, Ordering::Release);

        // 5b. Silent host_id swap on wake MUST be refused loudly (`host_identity_unpinned`)!
        use_evil_wake.store(true, Ordering::Release);
        let swap_err = machines
            .wake_rental(&machine_name, Some("us-east".into()), Default::default())
            .await
            .unwrap_err();
        assert_eq!(swap_err.code, "host_identity_unpinned");
        assert_eq!(
            lock(&wake_bodies).len(),
            1,
            "host_id swap wake MUST NOT transmit anything to Hub"
        );
        use_evil_wake.store(false, Ordering::Release);

        // 6. Account B on the same Hub & region must acknowledge independently and gets its own key!
        *lock(&active_user) = "acct-bob".to_owned();
        crate::runs::tests::signed_in(&home, &hub);
        let bob_quote = machines
            .quote(
                hub.as_str(),
                "rtx-pro-6000",
                Shape {
                    volume_region: Some("us-east".into()),
                    ..Shape::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(
            bob_quote.volume_key_loss_disclosure.as_deref(),
            Some(::api::volume_key::VOLUME_KEY_LOSS_DISCLOSURE)
        );
        let bob_unacked = machines
            .rent(
                "zk-bob-unacked",
                hub.as_str(),
                "rtx-pro-6000",
                Shape {
                    volume_region: Some("us-east".into()),
                    acknowledge_volume_key_loss: false,
                    ..Shape::default()
                },
            )
            .await
            .unwrap_err();
        assert_eq!(bob_unacked.code, "volume_key_loss_acknowledgement_required");

        use_mitm.store(false, Ordering::Release);
        let _bob_rent = machines
            .rent(
                "zk-bob-acked",
                hub.as_str(),
                "rtx-pro-6000",
                Shape {
                    volume_region: Some("us-east".into()),
                    acknowledge_volume_key_loss: true,
                    ..Shape::default()
                },
            )
            .await
            .unwrap();
        let bob_key = ::api::volume_key::VolumeKey::load_for_account(
            &hub,
            &home,
            "acct-bob",
            Some("us-east"),
        )
        .unwrap()
        .expect("Bob gets his own volume key");
        assert_ne!(bob_key.volume_id, alice_key.volume_id);
        assert_ne!(bob_key.key_bytes(), alice_key.key_bytes());

        hub_task.abort();
        machines.close();
        calcifer.close();
    }
}

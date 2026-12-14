//! Single-Authority TensorFS Service (`cozy-creator#4351`, Phase 2).
//!
//! Consolidates checkpoint residency inspection, single-flight coalesced downloads, atomic GC
//! lease acquisition ([`StoreLease`]), progress subscriptions, and `ResidencyPolicy::ReadThrough`
//! healing behind one authoritative [`Service`] API.
//!
//! Pure safe Rust (`#![forbid(unsafe_code)]`) with zero async-runtime requirement so both
//! `--no-default-features` runtimes/tests and full `net` engine hosts share the exact same
//! authority.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::Duration;

use crate::format::ObjectRef;
use crate::lease::{normalize_digest, LeaseScope, LeaseSnapshot, LeaseTable, StoreLease};
use crate::store::{self, Checkpoint, Collected, Error, ObjectFetcher, Store};

/// Request passed to a [`ServiceBackend`] when one or more objects are absent locally.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FetchRequest {
    /// Checkpoint header or commit digest if the fetch is checkpoint-scoped.
    pub checkpoint_id: Option<String>,
    /// Component name if the fetch is component-scoped (e.g. `"transformer_ref"`).
    pub component: Option<String>,
    /// Exact missing objects that must be materialized into the backing [`Store`].
    pub objects: Vec<ObjectRef>,
}

/// Lifecycle phase of a [`ProgressEvent`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProgressPhase {
    Started,
    Downloading,
    Completed,
    Failed,
}

/// Progress update emitted by [`Service`] during a single-flight fetch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgressEvent {
    pub checkpoint_id: Option<String>,
    pub component: Option<String>,
    pub object: Option<String>,
    pub bytes_done: u64,
    pub bytes_total: u64,
    pub phase: ProgressPhase,
}

/// Identifier for an active progress subscription on [`Service`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SubscriptionId(u64);

type ProgressCallback = Arc<dyn Fn(&ProgressEvent) + Send + Sync>;

/// RAII progress subscription handle; dropping unsubscribes automatically.
pub struct ProgressSubscription {
    subscribers: Arc<Mutex<BTreeMap<SubscriptionId, ProgressCallback>>>,
    id: SubscriptionId,
}

impl std::fmt::Debug for ProgressSubscription {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProgressSubscription")
            .field("id", &self.id)
            .finish()
    }
}

impl Drop for ProgressSubscription {
    fn drop(&mut self) {
        let mut subs = self
            .subscribers
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        subs.remove(&self.id);
    }
}

/// Pluggable origin backend that materializes missing TensorFS objects into a [`Store`].
///
/// Implementations admit verified bytes into `store` (e.g., via `store.put` / `store.put_bytes`
/// or `tensorfs::fetch::Fetcher`) and report incremental `(bytes_done, bytes_total)` progress via
/// `on_progress`.
pub trait ServiceBackend: Send + Sync {
    fn fetch(
        &self,
        store: &Store,
        request: &FetchRequest,
        on_progress: &dyn Fn(u64, u64),
    ) -> store::Result<()>;
}

/// Strict-offline backend that refuses every miss with [`Error::Absent`].
#[derive(Clone, Copy, Debug, Default)]
pub struct OfflineBackend;

impl ServiceBackend for OfflineBackend {
    fn fetch(
        &self,
        _store: &Store,
        request: &FetchRequest,
        _on_progress: &dyn Fn(u64, u64),
    ) -> store::Result<()> {
        let missing = request
            .objects
            .first()
            .map(|o| o.sha256.clone())
            .or_else(|| request.checkpoint_id.clone())
            .unwrap_or_else(|| "unknown".to_owned());
        Err(Error::Absent(missing))
    }
}

/// Authoritative residency snapshot for a checkpoint or component subset.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidencyReport {
    pub checkpoint_id: String,
    pub header_present: bool,
    pub resident_objects: Vec<ObjectRef>,
    pub missing_objects: Vec<ObjectRef>,
    pub resident_bytes: u64,
    pub missing_bytes: u64,
    pub total_bytes: u64,
    pub leased_objects: usize,
}

impl ResidencyReport {
    /// True iff the checkpoint header and every requested object are resident locally.
    pub fn is_fully_resident(&self) -> bool {
        self.header_present && self.missing_objects.is_empty()
    }
}

#[derive(Clone, Debug)]
enum FlightError {
    Absent(String),
    Io(String),
    Failure(crate::Failure),
}

impl FlightError {
    fn from_store_error(err: &Error) -> Self {
        match err {
            Error::Absent(sha) => Self::Absent(sha.clone()),
            Error::Io {source, ..} => {
                if let Some(f) = source.get_ref().and_then(|e| e.downcast_ref::<crate::Failure>()) {
                    return Self::Failure(f.clone());
                }
                if let Some(r) = source.get_ref().and_then(|e| e.downcast_ref::<crate::err::Refusal>()) {
                    return Self::Failure(r.clone().into());
                }
                Self::Io(err.to_string())
            }
            Error::Format(f) => Self::Failure(f.clone().into()),
            other => Self::Failure(crate::Failure {
                kind: match other {
                    Error::Full { .. } | Error::Short { .. } => crate::Kind::Full,
                    Error::Mismatch { .. } => crate::Kind::Integrity,
                    _ => crate::Kind::Invalid,
                },
                detail: other.to_string(),
            }),
        }
    }

    fn into_store_error(self) -> Error {
        match self {
            Self::Absent(sha) => Error::Absent(sha),
            Self::Failure(failure) => Error::Io {
                op: "single-flight fetch",
                path: PathBuf::from("tensorfs-service"),
                source: io::Error::other(failure),
            },
            Self::Io(detail) => Error::Io {
                op: "single-flight fetch",
                path: PathBuf::from("tensorfs-service"),
                source: io::Error::other(detail),
            },
        }
    }
}

#[derive(Clone, Debug)]
enum FlightOutcome {
    Pending,
    Succeeded,
    Failed(FlightError),
}

struct InFlight {
    outcome: Mutex<FlightOutcome>,
    ready: Condvar,
}

impl InFlight {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            outcome: Mutex::new(FlightOutcome::Pending),
            ready: Condvar::new(),
        })
    }

    fn finish(&self, outcome: FlightOutcome) {
        let mut guard = self.outcome.lock().unwrap_or_else(PoisonError::into_inner);
        *guard = outcome;
        self.ready.notify_all();
    }

    fn wait(&self) -> store::Result<()> {
        let mut guard = self.outcome.lock().unwrap_or_else(PoisonError::into_inner);
        while matches!(*guard, FlightOutcome::Pending) {
            guard = self
                .ready
                .wait(guard)
                .unwrap_or_else(PoisonError::into_inner);
        }
        match &*guard {
            FlightOutcome::Succeeded => Ok(()),
            FlightOutcome::Failed(err) => Err(err.clone().into_store_error()),
            FlightOutcome::Pending => unreachable!(),
        }
    }
}

/// Ensures an in-flight batch is ALWAYS removed from the single-flight map and its waiters are
/// notified, even if the backend panics while fetching.
struct FlightGuard<'a> {
    map: &'a Mutex<HashMap<String, Arc<InFlight>>>,
    flight: Arc<InFlight>,
    digests: Vec<String>,
    settled: bool,
}

impl<'a> FlightGuard<'a> {
    fn complete(mut self, outcome: FlightOutcome) {
        self.settled = true;
        {
            let mut map = self.map.lock().unwrap_or_else(PoisonError::into_inner);
            for digest in &self.digests {
                if map
                    .get(digest)
                    .is_some_and(|existing| Arc::ptr_eq(existing, &self.flight))
                {
                    map.remove(digest);
                }
            }
        }
        self.flight.finish(outcome);
    }
}

impl Drop for FlightGuard<'_> {
    fn drop(&mut self) {
        if !self.settled {
            {
                let mut map = self.map.lock().unwrap_or_else(PoisonError::into_inner);
                for digest in &self.digests {
                    if map
                        .get(digest)
                        .is_some_and(|existing| Arc::ptr_eq(existing, &self.flight))
                    {
                        map.remove(digest);
                    }
                }
            }
            self.flight.finish(FlightOutcome::Failed(FlightError::Io(
                "in-flight fetch terminated unexpectedly".to_owned(),
            )));
        }
    }
}

/// Single-authority local TensorFS service coordinating residency checks, single-flight coalesced
/// downloads, atomic GC leases, progress reporting, and `ReadThrough` self-healing.
pub struct Service {
    store: Store,
    backend: Arc<dyn ServiceBackend>,
    in_flight: Mutex<HashMap<String, Arc<InFlight>>>,
    next_sub_id: AtomicU64,
    subscribers: Arc<Mutex<BTreeMap<SubscriptionId, ProgressCallback>>>,
}

impl std::fmt::Debug for Service {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Service")
            .field("root", &self.store.root())
            .field("active_leases", &self.store.leases().active_count())
            .finish()
    }
}

fn live(lease: StoreLease) -> store::Result<StoreLease> {
    if lease.is_active() { Ok(lease) } else { Err(expired()) }
}

fn expired() -> Error {
    Error::Io {
        op: "hold model inputs",
        path: PathBuf::from("tensorfs-service"),
        source: io::Error::new(io::ErrorKind::TimedOut, "residency lease expired before handoff"),
    }
}

impl Service {
    /// Create a new authoritative [`Service`] over `store` using `backend` for origin fetches.
    pub fn new(store: Store, backend: Arc<dyn ServiceBackend>) -> Arc<Self> {
        Arc::new(Self {
            store,
            backend,
            in_flight: Mutex::new(HashMap::new()),
            next_sub_id: AtomicU64::new(1),
            subscribers: Arc::new(Mutex::new(BTreeMap::new())),
        })
    }

    /// Create an offline [`Service`] (returns [`Error::Absent`] on miss while still providing
    /// residency inspection, atomic GC leases, and GC sweeps).
    pub fn offline(store: Store) -> Arc<Self> {
        Self::new(store, Arc::new(OfflineBackend))
    }

    /// Backing [`Store`] owned by this service.
    pub fn store(&self) -> &Store {
        &self.store
    }

    /// Atomic [`LeaseTable`] shared with the backing [`Store`].
    pub fn leases(&self) -> &Arc<LeaseTable> {
        self.store.leases()
    }

    /// Snapshot of every active GC lease on this store.
    pub fn active_leases(&self) -> Vec<LeaseSnapshot> {
        self.store.leases().active_leases()
    }

    /// True if `digest` is currently pinned by any active GC lease.
    pub fn is_object_leased(&self, digest: &str) -> bool {
        self.store.leases().is_object_leased(digest)
    }

    /// Subscribe to single-flight fetch progress events. Dropping the returned handle unsubscribes.
    pub fn subscribe_progress(
        &self,
        callback: impl Fn(&ProgressEvent) + Send + Sync + 'static,
    ) -> ProgressSubscription {
        let id = SubscriptionId(self.next_sub_id.fetch_add(1, Ordering::Relaxed));
        let mut subs = self
            .subscribers
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        subs.insert(id, Arc::new(callback));
        ProgressSubscription {
            subscribers: Arc::clone(&self.subscribers),
            id,
        }
    }

    /// Acquire an atomic RAII [`StoreLease`] pinning `scope` for `owner` (with optional `ttl`).
    pub fn acquire_lease(
        &self,
        scope: LeaseScope,
        owner: impl Into<String>,
        ttl: Option<Duration>,
    ) -> store::Result<StoreLease> {
        self.store.acquire_lease(scope, owner, ttl)
    }

    /// Inspect local residency for `checkpoint_id` (header or commit digest) and optional
    /// `components` (`None` inspects the entire checkpoint).
    ///
    /// Companion weightless metadata/tokenizer/processor/scheduler assets are included
    /// automatically by [`store::wanted`].
    pub fn inspect_residency(
        &self,
        checkpoint_id: &str,
        components: Option<&[String]>,
    ) -> store::Result<ResidencyReport> {
        let sha = normalize_digest(checkpoint_id);
        let Some((_header_ref, header, _tree_files)) = self.store.read_manifest_header(&sha)? else {
            return Ok(ResidencyReport {
                checkpoint_id: sha,
                header_present: false,
                resident_objects: Vec::new(),
                missing_objects: Vec::new(),
                resident_bytes: 0,
                missing_bytes: 0,
                total_bytes: 0,
                leased_objects: 0,
            });
        };
        // Legacy empty slices mean the same thing as ensure_components(&[]).
        let wanted = store::wanted(&header, components.filter(|names| !names.is_empty()))?;
        Ok(self.residency_report(sha, wanted))
    }

    /// Inspect local residency for the literal named `components` of `checkpoint_id` (header or
    /// commit digest) without inferring weightless companion components.
    ///
    /// Rejects an empty `components` slice with [`crate::format::Error::Invalid`].
    pub fn inspect_residency_exact(
        &self,
        checkpoint_id: &str,
        components: &[String],
    ) -> store::Result<ResidencyReport> {
        if components.is_empty() {
            return Err(crate::format::Error::Invalid(
                "empty list of required components".into(),
            )
            .into());
        }
        let sha = normalize_digest(checkpoint_id);
        let Some((_header_ref, header, _tree_files)) = self.store.read_manifest_header(&sha)? else {
            return Ok(ResidencyReport {
                checkpoint_id: sha,
                header_present: false,
                resident_objects: Vec::new(),
                missing_objects: Vec::new(),
                resident_bytes: 0,
                missing_bytes: 0,
                total_bytes: 0,
                leased_objects: 0,
            });
        };
        let wanted = store::wanted_exact(&header, Some(components))?;
        Ok(self.residency_report(sha, wanted))
    }

    fn residency_report(&self, checkpoint_id: String, wanted: Vec<ObjectRef>) -> ResidencyReport {
        let leased = self.store.leases().leased_objects();
        let mut resident_objects = Vec::new();
        let mut missing_objects = Vec::new();
        let mut resident_bytes = 0u64;
        let mut missing_bytes = 0u64;
        let mut leased_objects = 0usize;
        for obj in wanted {
            if leased.contains(&obj.sha256) {
                leased_objects += 1;
            }
            if self.store.holds(&obj) {
                resident_bytes = resident_bytes.saturating_add(obj.length);
                resident_objects.push(obj);
            } else {
                missing_bytes = missing_bytes.saturating_add(obj.length);
                missing_objects.push(obj);
            }
        }
        ResidencyReport {
            checkpoint_id,
            header_present: true,
            resident_objects,
            missing_objects,
            resident_bytes,
            missing_bytes,
            total_bytes: resident_bytes.saturating_add(missing_bytes),
            leased_objects,
        }
    }

    /// Ensure a single `object` is resident locally (coalescing concurrent fetches single-flight)
    /// and return an active [`StoreLease`] acquired *before* downloading so GC can never race the
    /// arrival of its bytes.
    pub fn ensure_object(
        &self,
        object: &ObjectRef,
        owner: impl Into<String>,
        ttl: Option<Duration>,
    ) -> store::Result<StoreLease> {
        let lease = self.store.acquire_lease(
            LeaseScope::Objects(BTreeSet::from([object.sha256.clone()])),
            owner,
            ttl,
        )?;
        self.ensure_objects_single_flight(None, None, std::slice::from_ref(object))?;
        live(lease)
    }

    /// Ensure all `objects` are resident locally (single-flight per object) and return an active
    /// [`StoreLease`] acquired before downloading.
    pub fn ensure_objects(
        &self,
        objects: &[ObjectRef],
        owner: impl Into<String>,
        ttl: Option<Duration>,
    ) -> store::Result<StoreLease> {
        let digests: BTreeSet<String> = objects.iter().map(|o| o.sha256.clone()).collect();
        let lease = self
            .store
            .acquire_lease(LeaseScope::Objects(digests), owner, ttl)?;
        self.ensure_objects_single_flight(None, None, objects)?;
        live(lease)
    }

    /// Ensure `components` (plus weightless companion tokenizer/processor/scheduler assets) of
    /// `checkpoint_id` are resident locally via single-flight coalesced downloads, returning an
    /// active [`StoreLease`] acquired before fetching.
    pub fn ensure_components(
        &self,
        checkpoint_id: &str,
        components: &[String],
        owner: impl Into<String>,
        ttl: Option<Duration>,
    ) -> store::Result<StoreLease> {
        let sha = normalize_digest(checkpoint_id);
        let scope = if components.is_empty() {
            LeaseScope::Checkpoint(sha.clone())
        } else {
            LeaseScope::Components {
                digest: sha.clone(),
                components: components.iter().cloned().collect(),
            }
        };
        // Acquire the StoreLease BEFORE reading the manifest header so GC cannot evict the
        // manifest between inspection and pinning (eliminating the read-then-lease TOCTOU window).
        let lease = self.store.acquire_lease(scope, owner, ttl)?;
        let Some((_header_ref, header, _tree_files)) = self.store.read_manifest_header(&sha)? else {
            return Err(Error::Absent(sha));
        };
        let query = (!components.is_empty()).then_some(components);
        let wanted = store::wanted(&header, query)?;
        if !lease.extend_objects(wanted.iter().map(|o| o.sha256.clone())) { return Err(expired()); }
        let component_label = match components {
            [one] => Some(one.clone()),
            _ => None,
        };
        self.ensure_objects_single_flight(Some(sha), component_label, &wanted)?;
        live(lease)
    }

    /// Ensure the literal named `components` of `checkpoint_id` are resident locally via
    /// single-flight coalesced downloads without inferring weightless companion components,
    /// returning an active [`StoreLease`] acquired before fetching.
    ///
    /// Rejects an empty `components` slice with [`crate::format::Error::Invalid`].
    pub fn ensure_components_exact(
        &self,
        checkpoint_id: &str,
        components: &[String],
        owner: impl Into<String>,
        ttl: Option<Duration>,
    ) -> store::Result<StoreLease> {
        if components.is_empty() {
            return Err(crate::format::Error::Invalid(
                "empty list of required components".into(),
            )
            .into());
        }
        let sha = normalize_digest(checkpoint_id);
        // Pin the manifest BEFORE reading its header so GC cannot evict it in between, without
        // expanding legacy companion components via `LeaseScope::Components`.
        let lease = self.store.acquire_lease(
            LeaseScope::Objects(BTreeSet::from([sha.clone()])),
            owner,
            ttl,
        )?;
        let Some((header_ref, header, tree_files)) = self.store.read_manifest_header(&sha)? else {
            return Err(Error::Absent(sha));
        };
        let wanted = store::wanted_exact(&header, Some(components))?;
        let pinned = std::iter::once(header_ref.sha256)
            .chain(tree_files.into_iter().map(|f| f.sha256))
            .chain(wanted.iter().map(|o| o.sha256.clone()));
        if !lease.extend_objects(pinned) {
            return Err(expired());
        }
        let component_label = match components {
            [one] => Some(one.clone()),
            _ => None,
        };
        self.ensure_objects_single_flight(Some(sha), component_label, &wanted)?;
        live(lease)
    }

    /// Ensure `checkpoint_id` (and `components`, or all components when `None`) is resident locally,
    /// acquire an atomic [`StoreLease`] *before* downloading, attach a `ReadThrough` fetcher, and
    /// return `(Checkpoint, StoreLease)`.
    pub fn ensure_resident(
        self: &Arc<Self>,
        checkpoint_id: &str,
        components: Option<&[String]>,
        owner: impl Into<String>,
        ttl: Option<Duration>,
    ) -> store::Result<(Checkpoint, StoreLease)> {
        let owner = owner.into();
        let sha = normalize_digest(checkpoint_id);
        let lease = match components {
            Some(comps) if !comps.is_empty() => {
                self.ensure_components(&sha, comps, owner.clone(), ttl)?
            }
            _ => {
                // Pin the checkpoint manifest and closure BEFORE reading the header.
                let lease = self.store.acquire_lease(
                    LeaseScope::Checkpoint(sha.clone()),
                    owner.clone(),
                    ttl,
                )?;
                let Some((_header_ref, header, _tree_files)) =
                    self.store.read_manifest_header(&sha)?
                else {
                    return Err(Error::Absent(sha));
                };
                let wanted = store::wanted(&header, None)?;
                if !lease.extend_objects(wanted.iter().map(|o| o.sha256.clone())) { return Err(expired()); }
                self.ensure_objects_single_flight(Some(sha.clone()), None, &wanted)?;
                lease
            }
        };
        let checkpoint = self
            .open_checkpoint_by_manifest(&sha)?
            .with_fetcher(self.fetcher_with_owner(owner, ttl));
        Ok((checkpoint, live(lease)?))
    }

    /// Acquire an authorized, length-pinned header before opening it. Digest-only
    /// opens cannot guess an absent header's length or fetch an arbitrary blob.
    /// No tensor chunks are downloaded until required.
    pub fn open_header(
        self: &Arc<Self>,
        header: &ObjectRef,
        owner: impl Into<String>,
        ttl: Option<Duration>,
    ) -> store::Result<(Checkpoint, StoreLease)> {
        let owner = owner.into();
        let lease = self.store.acquire_lease(
            LeaseScope::Objects(BTreeSet::from([header.sha256.clone()])),
            owner.clone(),
            ttl,
        )?;
        self.ensure_objects_single_flight(Some(header.sha256.clone()), None, std::slice::from_ref(header))?;
        let opened = self.store.checkpoint(header)?.with_fetcher(self.fetcher_with_owner(owner, ttl));
        Ok((opened, live(lease)?))
    }

    /// Open `checkpoint_id` immediately without eagerly downloading missing chunks, pinning its
    /// closure under an atomic [`StoreLease`] and attaching [`ResidencyPolicy::ReadThrough`]
    /// backed by this [`Service`].
    pub fn open_read_through(
        self: &Arc<Self>,
        checkpoint_id: &str,
        owner: impl Into<String>,
        ttl: Option<Duration>,
    ) -> store::Result<(Checkpoint, StoreLease)> {
        let owner = owner.into();
        let sha = normalize_digest(checkpoint_id);
        let lease =
            self.store
                .acquire_lease(LeaseScope::Checkpoint(sha.clone()), owner.clone(), ttl)?;
        let checkpoint = self
            .open_checkpoint_by_manifest(&sha)?
            .with_fetcher(self.fetcher_with_owner(owner, ttl));
        Ok((checkpoint, live(lease)?))
    }

    /// Create a [`ServiceFetcher`] implementing [`ObjectFetcher`] for
    /// `Checkpoint::with_fetcher(service.fetcher())` with default owner `"read_through"`.
    pub fn fetcher(self: &Arc<Self>) -> Arc<ServiceFetcher> {
        self.fetcher_with_owner("read_through", None)
    }

    /// Create a [`ServiceFetcher`] with an explicit owner tag and optional lease TTL.
    pub fn fetcher_with_owner(
        self: &Arc<Self>,
        owner: impl Into<String>,
        ttl: Option<Duration>,
    ) -> Arc<ServiceFetcher> {
        Arc::new(ServiceFetcher {
            service: Arc::clone(self),
            owner: owner.into(),
            ttl,
            leases: Mutex::new(BTreeMap::new()),
        })
    }

    /// Run a synchronous GC pass on the backing [`Store`]. Never deletes any leased object.
    pub fn collect_garbage(&self, need: u64, older_than: Duration) -> store::Result<Collected> {
        self.store.collect_garbage(need, older_than)
    }

    /// Free room for `incoming` bytes on the backing [`Store`]. Never deletes any leased object.
    pub fn make_room(&self, incoming: u64) -> store::Result<Collected> {
        self.store.make_room(incoming)
    }

    fn open_checkpoint_by_manifest(&self, sha: &str) -> store::Result<Checkpoint> {
        match self.store.read_manifest_header(sha)? {
            Some((header_ref, _header, tree_files)) if !tree_files.is_empty() => {
                // Manifest is a commit tree; open via `at_checkpoint` so tree + files stay held.
                let tree_ref = ObjectRef {
                    sha256: sha.to_owned(),
                    length: std::fs::metadata(self.store.path(&ObjectRef {
                        sha256: sha.to_owned(),
                        length: 0,
                    })?)
                    .map_err(|source| Error::Io {
                        op: "stat",
                        path: self.store.root().to_path_buf(),
                        source,
                    })?
                    .len(),
                };
                if let Ok(ck) = self.store.at_checkpoint(&tree_ref) {
                    return Ok(ck);
                }
                self.store.checkpoint(&header_ref)
            }
            Some((header_ref, _, _)) => self.store.checkpoint(&header_ref),
            None => Err(Error::Absent(sha.to_owned())),
        }
    }

    /// Single-flight coalesced materialization of `objects`.
    ///
    /// Guarantees deadlock-freedom: each caller registers its unclaimed missing objects under a
    /// single batch `InFlight`, completes its own backend fetch (notifying any waiters on its
    /// objects), and *then* waits on any older in-flight batches that already claimed overlapping
    /// objects.
    fn ensure_objects_single_flight(
        &self,
        checkpoint_id: Option<String>,
        component: Option<String>,
        objects: &[ObjectRef],
    ) -> store::Result<()> {
        if objects.is_empty() {
            return Ok(());
        }
        // Fast path: everything is already resident on disk.
        let mut missing = Vec::new();
        let mut seen = HashMap::new();
        for obj in objects {
            if let Some(length) = seen.insert(&obj.sha256, obj.length) {
                if length != obj.length {
                    return Err(crate::format::Error::Invalid(format!("conflicting lengths for {}", obj.id())).into());
                }
            } else if !self.store.holds(obj) {
                missing.push(obj.clone());
            }
        }
        if missing.is_empty() {
            return Ok(());
        }

        // Partition absent objects into those already claimed by an active flight vs. those this
        // caller will lead. Re-check `store.holds` under the lock so a leader that just finished
        // does not trigger a redundant re-fetch.
        let (mine, mine_flight, wait_for) = {
            let mut map = self
                .in_flight
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let mut mine = Vec::new();
            let mut wait_for: Vec<Arc<InFlight>> = Vec::new();
            for obj in missing {
                if self.store.holds(&obj) {
                    continue;
                }
                if let Some(existing) = map.get(&obj.sha256) {
                    if !wait_for.iter().any(|f| Arc::ptr_eq(f, existing)) {
                        wait_for.push(Arc::clone(existing));
                    }
                } else {
                    mine.push(obj);
                }
            }
            let mine_flight = if mine.is_empty() {
                None
            } else {
                let flight = InFlight::new();
                for obj in &mine {
                    map.insert(obj.sha256.clone(), Arc::clone(&flight));
                }
                Some(flight)
            };
            (mine, mine_flight, wait_for)
        };

        // Lead our claimed batch FIRST (never waiting on others while holding an unresolved flight).
        let mut lead_err: Option<Error> = None;
        if let Some(flight) = mine_flight {
            let digests: Vec<String> = mine.iter().map(|o| o.sha256.clone()).collect();
            let total_bytes: u64 = mine.iter().map(|o| o.length).sum();
            let single_object = (mine.len() == 1).then(|| mine[0].sha256.clone());
            let guard = FlightGuard {
                map: &self.in_flight,
                flight,
                digests,
                settled: false,
            };
            self.emit_progress(ProgressEvent {
                checkpoint_id: checkpoint_id.clone(),
                component: component.clone(),
                object: single_object.clone(),
                bytes_done: 0,
                bytes_total: total_bytes,
                phase: ProgressPhase::Started,
            });
            let request = FetchRequest {
                checkpoint_id: checkpoint_id.clone(),
                component: component.clone(),
                objects: mine,
            };
            let on_progress = |done: u64, total: u64| {
                self.emit_progress(ProgressEvent {
                    checkpoint_id: checkpoint_id.clone(),
                    component: component.clone(),
                    object: single_object.clone(),
                    bytes_done: done,
                    bytes_total: if total == 0 { total_bytes } else { total },
                    phase: ProgressPhase::Downloading,
                });
            };
            let result = self.backend.fetch(&self.store, &request, &on_progress).and_then(|()| {
                // Verify before broadcasting Completed or waking followers. A backend
                // returning Ok has not itself proved which files were admitted.
                for object in &request.objects {
                    if !self.store.holds(object) { return Err(Error::Absent(object.sha256.clone())); }
                }
                Ok(())
            });
            match result {
                Ok(()) => {
                    self.emit_progress(ProgressEvent {
                        checkpoint_id: checkpoint_id.clone(),
                        component: component.clone(),
                        object: single_object,
                        bytes_done: total_bytes,
                        bytes_total: total_bytes,
                        phase: ProgressPhase::Completed,
                    });
                    guard.complete(FlightOutcome::Succeeded);
                }
                Err(err) => {
                    self.emit_progress(ProgressEvent {
                        checkpoint_id: checkpoint_id.clone(),
                        component: component.clone(),
                        object: single_object,
                        bytes_done: 0,
                        bytes_total: total_bytes,
                        phase: ProgressPhase::Failed,
                    });
                    guard.complete(FlightOutcome::Failed(FlightError::from_store_error(&err)));
                    lead_err = Some(err);
                }
            }
        }

        // Wait on any older flights that already owned overlapping objects.
        let mut wait_err: Option<Error> = None;
        for flight in wait_for {
            if let Err(err) = flight.wait() {
                if wait_err.is_none() {
                    wait_err = Some(err);
                }
            }
        }

        if let Some(err) = lead_err.or(wait_err) {
            return Err(err);
        }

        // Final verification: every requested object must now be present locally.
        for obj in objects {
            if !self.store.holds(obj) {
                return Err(Error::Absent(obj.sha256.clone()));
            }
        }
        Ok(())
    }

    fn emit_progress(&self, event: ProgressEvent) {
        let callbacks: Vec<ProgressCallback> = {
            let subs = self
                .subscribers
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            subs.values().cloned().collect()
        };
        for cb in callbacks {
            cb(&event);
        }
    }
}

/// [`ObjectFetcher`] adapter returned by [`Service::fetcher`].
///
/// Wires `Checkpoint::with_fetcher(service.fetcher())` (`ResidencyPolicy::ReadThrough`) directly
/// into [`Service`]: every miss acquires an atomic [`StoreLease`] *before* running a coalesced
/// single-flight download, and retains the lease for the lifetime of this fetcher handle (dropping
/// it automatically when the owning [`Checkpoint`] drops).
pub struct ServiceFetcher {
    service: Arc<Service>,
    owner: String,
    ttl: Option<Duration>,
    /// Retained leases keyed by `(checkpoint_id, components, unowned_object)`:
    /// - Component-scoped misses key by `(ckpt_sha, Some(sorted_comps), None)` so N chunks of one
    ///   component (or one batched component set) share a single `StoreLease` + single OS `Hold` FD.
    /// - Unowned-object misses key by `(ckpt_sha, None, Some(obj_sha))`.
    leases: Mutex<BTreeMap<(String, Option<Vec<String>>, Option<String>), StoreLease>>,
}

impl std::fmt::Debug for ServiceFetcher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ServiceFetcher")
            .field("owner", &self.owner)
            .field("retained_leases", &self.active_lease_count())
            .finish()
    }
}

impl ServiceFetcher {
    /// Number of active leases currently retained by this fetcher handle (pruning expired entries).
    pub fn active_lease_count(&self) -> usize {
        let mut retained = self.leases.lock().unwrap_or_else(PoisonError::into_inner);
        if self.ttl.is_some() {
            retained.retain(|_, lease| lease.is_active());
        }
        retained.len()
    }

    /// Explicitly release all leases retained by this fetcher handle.
    pub fn release_leases(&self) {
        self.leases
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
    }

    fn retain_lease(
        &self,
        lease_key: (String, Option<Vec<String>>, Option<String>),
        lease: StoreLease,
    ) {
        // Retain one deduplicated active lease per scope key; prune expired entries and replace
        // any inactive/expired (or TTL-refreshed) entry with the freshly acquired lease.
        let mut retained = self.leases.lock().unwrap_or_else(PoisonError::into_inner);
        if self.ttl.is_some() {
            retained.retain(|_, existing| existing.is_active());
        }
        match retained.entry(lease_key) {
            std::collections::btree_map::Entry::Vacant(slot) => {
                slot.insert(lease);
            }
            std::collections::btree_map::Entry::Occupied(mut slot) => {
                if !slot.get().is_active() || self.ttl.is_some() {
                    slot.insert(lease);
                }
            }
        }
    }
}

impl ObjectFetcher for ServiceFetcher {
    fn ensure_component(
        &self,
        checkpoint_id: &str,
        component: Option<&str>,
        object: &str,
    ) -> store::Result<()> {
        let ckpt_sha = normalize_digest(checkpoint_id);
        let obj_sha = normalize_digest(object);
        let lease_key = match component {
            Some(comp) => (ckpt_sha.clone(), Some(vec![comp.to_owned()]), None),
            None => (ckpt_sha.clone(), None, Some(obj_sha.clone())),
        };

        let lease = if let Some(comp) = component {
            self.service.ensure_components_exact(
                &ckpt_sha,
                &[comp.to_owned()],
                self.owner.clone(),
                self.ttl,
            )?
        } else {
            // Pin manifest + target digest BEFORE reading the header so GC cannot evict the
            // manifest in between.
            let lease = self.service.store.acquire_lease(
                LeaseScope::Objects(BTreeSet::from([ckpt_sha.clone(), obj_sha.clone()])),
                self.owner.clone(),
                self.ttl,
            )?;
            let Some((_header_ref, header, _)) =
                self.service.store.read_manifest_header(&ckpt_sha)?
            else {
                return Err(Error::Absent(ckpt_sha));
            };
            let Some(target) = header.objects().find(|o| o.sha256 == obj_sha).cloned() else {
                return Err(Error::Absent(obj_sha));
            };
            self.service.ensure_objects_single_flight(
                Some(ckpt_sha),
                None,
                std::slice::from_ref(&target),
            )?;
            lease
        };

        self.retain_lease(lease_key, live(lease)?);
        Ok(())
    }

    fn ensure_components(
        &self,
        checkpoint_id: &str,
        components: &[(String, String)],
    ) -> store::Result<()> {
        let ckpt_sha = normalize_digest(checkpoint_id);
        let mut names = Vec::with_capacity(components.len());
        let mut seen = BTreeSet::new();
        for (component, _) in components {
            if seen.insert(component.clone()) {
                names.push(component.clone());
            }
        }
        let lease = self.service.ensure_components_exact(
            &ckpt_sha,
            &names,
            self.owner.clone(),
            self.ttl,
        )?;
        let lease_key = (ckpt_sha, Some(seen.into_iter().collect()), None);
        self.retain_lease(lease_key, live(lease)?);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{Body, ClassRef, Component, Dtype, Header, Location, Tensor};
    use std::io::Read as _;
    use std::sync::atomic::{AtomicBool, AtomicUsize};
    use std::sync::Barrier;
    use std::thread;
    use std::time::SystemTime;

    struct MockOrigin {
        blobs: HashMap<String, Vec<u8>>,
        fetch_calls: AtomicUsize,
        objects_fetched: AtomicUsize,
        delay: Duration,
        fail_with: Option<String>,
        panic_on_fetch: AtomicBool,
        on_enter: Option<Arc<dyn Fn() + Send + Sync>>,
    }

    impl MockOrigin {
        fn new(entries: impl IntoIterator<Item = (ObjectRef, Vec<u8>)>) -> Arc<Self> {
            let blobs = entries
                .into_iter()
                .map(|(obj, bytes)| (obj.sha256, bytes))
                .collect();
            Arc::new(Self {
                blobs,
                fetch_calls: AtomicUsize::new(0),
                objects_fetched: AtomicUsize::new(0),
                delay: Duration::ZERO,
                fail_with: None,
                panic_on_fetch: AtomicBool::new(false),
                on_enter: None,
            })
        }

        fn with_delay(mut self: Arc<Self>, delay: Duration) -> Arc<Self> {
            Arc::get_mut(&mut self).unwrap().delay = delay;
            self
        }

        fn with_on_enter(mut self: Arc<Self>, hook: impl Fn() + Send + Sync + 'static) -> Arc<Self> {
            Arc::get_mut(&mut self).unwrap().on_enter = Some(Arc::new(hook));
            self
        }
    }

    impl ServiceBackend for MockOrigin {
        fn fetch(
            &self,
            store: &Store,
            request: &FetchRequest,
            on_progress: &dyn Fn(u64, u64),
        ) -> store::Result<()> {
            self.fetch_calls.fetch_add(1, Ordering::SeqCst);
            if let Some(hook) = &self.on_enter {
                hook();
            }
            if self.panic_on_fetch.load(Ordering::SeqCst) {
                panic!("simulated backend panic");
            }
            if let Some(msg) = &self.fail_with {
                return Err(Error::Io {
                    op: "mock-fetch",
                    path: PathBuf::from("mock"),
                    source: io::Error::other(msg.clone()),
                });
            }
            if !self.delay.is_zero() {
                thread::sleep(self.delay);
            }
            let total: u64 = request.objects.iter().map(|o| o.length).sum();
            let mut done = 0u64;
            for obj in &request.objects {
                let Some(bytes) = self.blobs.get(&obj.sha256) else {
                    return Err(Error::Absent(obj.sha256.clone()));
                };
                store.put_bytes(bytes)?;
                self.objects_fetched.fetch_add(1, Ordering::SeqCst);
                done = done.saturating_add(obj.length);
                on_progress(done, total);
            }
            Ok(())
        }
    }

    fn build_two_component_checkpoint(
        store: &Store,
        c0_bytes: &[u8],
        c1_bytes: &[u8],
        tok_bytes: &[u8],
        admit_c0: bool,
        admit_c1: bool,
        admit_tok: bool,
    ) -> (ObjectRef, ObjectRef, ObjectRef, ObjectRef) {
        let c0 = ObjectRef::of(c0_bytes);
        let c1 = ObjectRef::of(c1_bytes);
        let tok = ObjectRef::of(tok_bytes);
        if admit_c0 {
            store.put_bytes(c0_bytes).unwrap();
        }
        if admit_c1 {
            store.put_bytes(c1_bytes).unwrap();
        }
        if admit_tok {
            store.put_bytes(tok_bytes).unwrap();
        }

        let mut tok_assets = BTreeMap::new();
        tok_assets.insert("tokenizer.json".into(), tok.clone());

        let header = Header::new(
            vec![c0.clone(), c1.clone()],
            None,
            vec![
                Component {
                    name: "transformer".into(),
                    class: ClassRef::new("diffusers", "0", "Transformer"),
                    tensors: vec![Tensor {
                        key: "block.0.weight".into(),
                        dtype: Dtype::U8,
                        shape: vec![c0_bytes.len() as u64],
                        body: Body::Data(Location {
                            chunk: 0,
                            offset: 0,
                            length: c0_bytes.len() as u64,
                        }),
                    }],
                    ..Default::default()
                },
                Component {
                    name: "transformer_ref".into(),
                    class: ClassRef::new("diffusers", "0", "TransformerRef"),
                    tensors: vec![Tensor {
                        key: "ref_block.0.weight".into(),
                        dtype: Dtype::U8,
                        shape: vec![c1_bytes.len() as u64],
                        body: Body::Data(Location {
                            chunk: 1,
                            offset: 0,
                            length: c1_bytes.len() as u64,
                        }),
                    }],
                    ..Default::default()
                },
                Component {
                    name: "tokenizer".into(),
                    class: ClassRef::new("transformers", "5", "Tokenizer"),
                    assets: tok_assets,
                    ..Default::default()
                },
            ],
            BTreeMap::new(),
        )
        .unwrap();
        let header_ref = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        (header_ref, c0, c1, tok)
    }

    fn backdate_file(path: &std::path::Path, age: Duration) {
        let ts = SystemTime::now().checked_sub(age).unwrap();
        platform::durable::set_times(path, std::fs::FileTimes::new().set_modified(ts)).unwrap();
    }

    #[test]
    fn gc_never_deletes_leased_objects_and_reclaims_unleased_then_reclaims_after_drop() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();
        let service = Service::offline(store.clone());

        // Checkpoint A (will be leased) and Checkpoint B (idle unleased) + unreferenced orphan.
        let a_bytes = vec![0x11u8; 4096];
        let b_bytes = vec![0x22u8; 4096];
        let tok_a = b"{\"tok\":\"a\"}".to_vec();
        let tok_b = b"{\"tok\":\"b\"}".to_vec();
        let orphan_bytes = vec![0x33u8; 2048];

        let (hdr_a, c_a, _, a_tok) =
            build_two_component_checkpoint(&store, &a_bytes, &a_bytes, &tok_a, true, true, true);
        let (hdr_b, c_b, _, b_tok) =
            build_two_component_checkpoint(&store, &b_bytes, &b_bytes, &tok_b, true, true, true);
        let orphan = store.put_bytes(&orphan_bytes).unwrap();

        // Register uses for both checkpoints, then backdate uses and blobs so everything is old.
        store.used(&hdr_a.sha256, [&hdr_a, &c_a, &a_tok]).unwrap();
        store.used(&hdr_b.sha256, [&hdr_b, &c_b, &b_tok]).unwrap();
        let old = Duration::from_secs(7200);
        for name in [&hdr_a.sha256, &hdr_b.sha256] {
            backdate_file(&store.root().join("uses").join(name), old);
        }
        for obj in [&hdr_a, &c_a, &a_tok, &hdr_b, &c_b, &b_tok, &orphan] {
            backdate_file(&store.path(obj).unwrap(), old);
        }

        // Acquire a StoreLease on Checkpoint A!
        let lease_a = service
            .acquire_lease(LeaseScope::Checkpoint(hdr_a.sha256.clone()), "run-active", None)
            .unwrap();
        assert!(service.is_object_leased(&hdr_a.sha256));
        assert!(service.is_object_leased(&c_a.sha256));
        assert!(service.is_object_leased(&a_tok.sha256));
        assert!(!service.is_object_leased(&c_b.sha256));

        // Run GC under maximum pressure (u64::MAX, Duration::ZERO).
        let first = service.collect_garbage(u64::MAX, Duration::ZERO).unwrap();

        // 0 leased objects deleted!
        assert!(store.holds(&hdr_a), "leased header A must survive GC");
        assert!(store.holds(&c_a), "leased chunk A must survive GC");
        assert!(store.holds(&a_tok), "leased asset A must survive GC");
        assert!(
            first.skipped_leased_objects >= 3,
            "GC must honestly report skipped leased objects, got {}",
            first.skipped_leased_objects
        );
        assert!(
            first.skipped_leased_bytes >= hdr_a.length + c_a.length + a_tok.length,
            "GC must honestly report skipped leased bytes"
        );

        // Unleased idle lane B + orphan ARE reclaimed!
        assert!(!store.holds(&hdr_b), "unleased header B must be reclaimed");
        assert!(!store.holds(&c_b), "unleased chunk B must be reclaimed");
        assert!(!store.holds(&b_tok), "unleased asset B must be reclaimed");
        assert!(!store.holds(&orphan), "unleased orphan must be reclaimed");
        assert!(first.objects >= 4);

        // Drop the StoreLease -> GC can now reclaim Checkpoint A cleanly!
        drop(lease_a);
        assert_eq!(service.active_leases().len(), 0);
        assert!(!service.is_object_leased(&c_a.sha256));

        // Backdate uses/blobs again in case touching happened during the first pass.
        backdate_file(&store.root().join("uses").join(&hdr_a.sha256), old);
        for obj in [&hdr_a, &c_a, &a_tok] {
            backdate_file(&store.path(obj).unwrap(), old);
        }

        let second = service.collect_garbage(u64::MAX, Duration::ZERO).unwrap();
        assert_eq!(second.skipped_leased_objects, 0);
        assert!(!store.holds(&hdr_a), "dropped lease header A must now be reclaimed");
        assert!(!store.holds(&c_a), "dropped lease chunk A must now be reclaimed");
        assert!(!store.holds(&a_tok), "dropped lease asset A must now be reclaimed");
    }

    #[test]
    fn concurrent_gc_vs_active_lease_readers_stress_test() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();
        let service = Service::offline(store.clone());

        let pinned_bytes = vec![0xA5u8; 8192];
        let pinned = store.put_bytes(&pinned_bytes).unwrap();
        let old = Duration::from_secs(7200);
        backdate_file(&store.path(&pinned).unwrap(), old);

        // Hold a StoreLease on `pinned` while hammering GC concurrently from another thread and
        // continuously reading `pinned` + creating/reclaiming unleased garbage blobs.
        let lease = service
            .acquire_lease(
                LeaseScope::Objects(BTreeSet::from([pinned.sha256.clone()])),
                "stress-reader",
                None,
            )
            .unwrap();

        let stop = Arc::new(AtomicBool::new(false));
        let gc_service = Arc::clone(&service);
        let gc_store = store.clone();
        let gc_stop = Arc::clone(&stop);
        let gc_thread = thread::spawn(move || {
            for i in 0..25u8 {
                if gc_stop.load(Ordering::Acquire) {
                    break;
                }
                let garbage = gc_store.put_bytes(&vec![i; 512]).unwrap();
                backdate_file(&gc_store.path(&garbage).unwrap(), old);
                let _ = gc_service.collect_garbage(u64::MAX, Duration::ZERO);
            }
        });

        for _ in 0..40 {
            let bytes = store.read(&pinned).expect("leased blob must never vanish under concurrent GC");
            assert_eq!(bytes, pinned_bytes);
            thread::yield_now();
        }
        stop.store(true, Ordering::Release);
        gc_thread.join().unwrap();

        assert!(store.holds(&pinned));
        drop(lease);
        backdate_file(&store.path(&pinned).unwrap(), old);
        let final_gc = service.collect_garbage(u64::MAX, Duration::ZERO).unwrap();
        assert!(!store.holds(&pinned), "once lease drops, GC must reclaim pinned blob");
        assert!(final_gc.objects >= 1);
    }

    #[test]
    fn single_flight_coalesces_8_concurrent_callers_into_one_origin_fetch() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();

        let c0_bytes = vec![0x10u8; 4096];
        let c1_bytes: Vec<u8> = (0..8192).map(|i| ((i * 7 + 3) % 251) as u8).collect();
        let tok_bytes = b"{\"vocab\":{\"cozy\":1}}".to_vec();

        // Only transformer (c0) is local; transformer_ref (c1) and tokenizer asset are absent.
        let (hdr, _c0, c1, tok) =
            build_two_component_checkpoint(&store, &c0_bytes, &c1_bytes, &tok_bytes, true, false, false);

        let origin = MockOrigin::new([
            (c1.clone(), c1_bytes.clone()),
            (tok.clone(), tok_bytes.clone()),
        ])
        .with_delay(Duration::from_millis(60));
        let service = Service::new(store.clone(), origin.clone());

        // Subscribe to progress events to verify progress reporting.
        let events = Arc::new(Mutex::new(Vec::<ProgressEvent>::new()));
        let events_sink = Arc::clone(&events);
        let _sub = service.subscribe_progress(move |ev| {
            events_sink.lock().unwrap().push(ev.clone());
        });

        // Residency report before fetch shows missing transformer_ref + companion tokenizer.
        let before = service
            .inspect_residency(&hdr.sha256, Some(&["transformer_ref".to_string()]))
            .unwrap();
        assert!(!before.is_fully_resident());
        assert_eq!(before.missing_objects.len(), 2);

        // Spawn 8 concurrent threads requesting the EXACT same missing component simultaneously!
        let barrier = Arc::new(Barrier::new(8));
        let mut handles = Vec::new();
        for idx in 0..8 {
            let svc = Arc::clone(&service);
            let bar = Arc::clone(&barrier);
            let hdr_sha = hdr.sha256.clone();
            let expected_c1 = c1_bytes.clone();
            let expected_tok = tok_bytes.clone();
            let c1_ref = c1.clone();
            let tok_ref = tok.clone();
            handles.push(thread::spawn(move || {
                bar.wait();
                let lease = svc
                    .ensure_components(
                        &hdr_sha,
                        &["transformer_ref".to_string()],
                        format!("worker-{idx}"),
                        None,
                    )
                    .unwrap();
                assert!(lease.is_active());
                assert!(svc.is_object_leased(&c1_ref.sha256));
                assert_eq!(svc.store().read(&c1_ref).unwrap(), expected_c1);
                assert_eq!(svc.store().read(&tok_ref).unwrap(), expected_tok);
                lease
            }));
        }

        let leases: Vec<StoreLease> = handles.into_iter().map(|h| h.join().unwrap()).collect();

        // Underlying origin fetch MUST have executed EXACTLY ONCE, not 8x!
        assert_eq!(
            origin.fetch_calls.load(Ordering::SeqCst),
            1,
            "8 concurrent callers must coalesce into exactly 1 origin fetch"
        );
        assert_eq!(
            origin.objects_fetched.load(Ordering::SeqCst),
            2,
            "each missing object must be fetched exactly once"
        );
        assert_eq!(service.active_leases().len(), 8);

        let after = service
            .inspect_residency(&hdr.sha256, Some(&["transformer_ref".to_string()]))
            .unwrap();
        assert!(after.is_fully_resident());
        assert_eq!(after.leased_objects, 2);

        let recorded = events.lock().unwrap();
        assert!(recorded.iter().any(|e| e.phase == ProgressPhase::Started));
        assert!(recorded.iter().any(|e| e.phase == ProgressPhase::Completed));

        // Dropping all 8 leases brings active lease count cleanly back to 0.
        drop(leases);
        assert_eq!(service.active_leases().len(), 0);
    }

    #[test]
    fn single_flight_recovers_waiters_cleanly_if_leader_panics_and_leaks_zero_leases() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();
        let payload = vec![0x99u8; 1024];
        let obj = ObjectRef::of(&payload);

        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let origin = MockOrigin::new([(obj.clone(), payload.clone())]).with_on_enter(move || {
            let _ = entered_tx.send(());
            // Give the waiter thread time to attach onto our `InFlight` condvar before panicking.
            thread::sleep(Duration::from_millis(50));
        });
        origin.panic_on_fetch.store(true, Ordering::SeqCst);
        let service = Service::new(store.clone(), origin.clone());

        let leader_svc = Arc::clone(&service);
        let leader_obj = obj.clone();
        let leader = thread::spawn(move || {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                let _ = leader_svc.ensure_object(&leader_obj, "panicking-leader", None);
            }))
        });

        // Wait until leader has claimed the flight and entered `backend.fetch`.
        entered_rx.recv().unwrap();

        // Spawn a second waiter thread that MUST attach to the leader's flight and wake cleanly
        // with an error when the leader unwinds (never hanging!).
        let waiter_svc = Arc::clone(&service);
        let waiter_obj = obj.clone();
        let waiter = thread::spawn(move || waiter_svc.ensure_object(&waiter_obj, "waiter", None));

        assert!(leader.join().unwrap().is_err(), "leader must panic");
        let waiter_res = waiter.join().unwrap();
        let err = waiter_res.expect_err("waiter must receive an error when leader panics");
        assert!(
            err.to_string().contains("terminated unexpectedly"),
            "unexpected waiter error: {err}"
        );

        // Zero stuck leases and zero stuck in-flight entries!
        assert_eq!(service.active_leases().len(), 0);
        assert!(!service.is_object_leased(&obj.sha256));
        assert!(service.in_flight.lock().unwrap().is_empty());

        // Subsequent healthy fetch succeeds cleanly after recovery.
        origin.panic_on_fetch.store(false, Ordering::SeqCst);
        let recovered = service.ensure_object(&obj, "recovered", None).unwrap();
        assert!(recovered.is_active());
        assert_eq!(store.read(&obj).unwrap(), payload);
    }

    #[test]
    fn backend_ack_without_an_object_cannot_report_completed() {
        struct Missing;
        impl ServiceBackend for Missing {
            fn fetch(&self, _: &Store, _: &FetchRequest, _: &dyn Fn(u64, u64)) -> store::Result<()> { Ok(()) }
        }
        let dir = tempfile::tempdir().unwrap();
        let svc = Service::new(Store::open(dir.path()).unwrap(), Arc::new(Missing));
        let phases = Arc::new(Mutex::new(Vec::new()));
        let recorded = phases.clone();
        let _sub = svc.subscribe_progress(move |p| recorded.lock().unwrap().push(p.phase));
        let target = ObjectRef::of(b"no such object");
        assert!(matches!(svc.ensure_object(&target, "test", None), Err(Error::Absent(id)) if id == target.sha256));
        assert_eq!(*phases.lock().unwrap(), [ProgressPhase::Started, ProgressPhase::Failed]);
        assert!(svc.active_leases().is_empty());
    }

    #[test]
    fn authorized_header_can_be_fetched_before_any_payload() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();
        let (header, weights, tokenizer) = crate::store::file::tests::fixture();
        let bytes = header.to_cbor().unwrap();
        let id = ObjectRef::of(&bytes);
        let token = ObjectRef::of(&tokenizer);
        let origin = MockOrigin::new([(id.clone(),bytes), (ObjectRef::of(&weights),weights), (token.clone(),tokenizer.clone())]);
        let service = Service::new(store.clone(), origin);
        assert!(!service.inspect_residency(&id.sha256,None).unwrap().header_present);
        let (opened, lease) = service.open_header(&id, "consumer", None).unwrap();
        assert!(lease.is_active() && !store.holds(&token));
        let all = service.inspect_residency(&id.sha256,None).unwrap();
        assert_eq!(service.inspect_residency(&id.sha256, Some(&[])).unwrap(), all);
        assert!(!all.is_fully_resident());
        assert_eq!(opened.asset("model","tokenizer.json").unwrap(),tokenizer);
        assert!(service.inspect_residency(&id.sha256,None).unwrap().is_fully_resident());
        assert!(service.ensure_object(&token, "expired", Some(Duration::ZERO)).is_err());
    }

    #[test]
    fn service_fetcher_dedups_component_chunks_and_replaces_expired_ttl_leases() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();

        // Two distinct chunks belonging to the SAME component `transformer_ref`.
        let chunk_a_bytes = vec![0x31u8; 2048];
        let chunk_b_bytes = vec![0x32u8; 2048];
        let chunk_a = ObjectRef::of(&chunk_a_bytes);
        let chunk_b = ObjectRef::of(&chunk_b_bytes);

        let header = Header::new(
            vec![chunk_a.clone(), chunk_b.clone()],
            None,
            vec![Component {
                name: "transformer_ref".into(),
                class: ClassRef::new("diffusers", "0", "TransformerRef"),
                tensors: vec![
                    Tensor {
                        key: "block.0.weight".into(),
                        dtype: Dtype::U8,
                        shape: vec![2048],
                        body: Body::Data(Location { chunk: 0, offset: 0, length: 2048 }),
                    },
                    Tensor {
                        key: "block.1.weight".into(),
                        dtype: Dtype::U8,
                        shape: vec![2048],
                        body: Body::Data(Location { chunk: 1, offset: 0, length: 2048 }),
                    },
                ],
                ..Default::default()
            }],
            BTreeMap::new(),
        )
        .unwrap();
        let hdr = store.put_bytes(&header.to_cbor().unwrap()).unwrap();

        let origin = MockOrigin::new([
            (chunk_a.clone(), chunk_a_bytes.clone()),
            (chunk_b.clone(), chunk_b_bytes.clone()),
        ]);
        let service = Service::new(store.clone(), origin);
        let fetcher = service.fetcher_with_owner("ttl_reader", Some(Duration::from_millis(40)));

        // Calling `ensure_component` for TWO different chunks of `transformer_ref` MUST deduplicate
        // to ONE retained `StoreLease` (keyed by `(ckpt, Some("transformer_ref"), None)`).
        fetcher
            .ensure_component(&hdr.sha256, Some("transformer_ref"), &chunk_a.sha256)
            .unwrap();
        fetcher
            .ensure_component(&hdr.sha256, Some("transformer_ref"), &chunk_b.sha256)
            .unwrap();
        assert_eq!(fetcher.active_lease_count(), 1);
        assert_eq!(service.active_leases().len(), 1);
        assert!(service.is_object_leased(&chunk_a.sha256));
        assert!(service.is_object_leased(&chunk_b.sha256));

        // After TTL expires, the lease becomes inactive and `active_lease_count()` prunes it.
        thread::sleep(Duration::from_millis(60));
        assert!(!service.is_object_leased(&chunk_a.sha256));
        assert_eq!(fetcher.active_lease_count(), 0);

        // Re-fetching replaces the expired slot cleanly with a fresh active lease instead of
        // dropping the fresh lease behind a dead entry.
        fetcher
            .ensure_component(&hdr.sha256, Some("transformer_ref"), &chunk_a.sha256)
            .unwrap();
        assert_eq!(fetcher.active_lease_count(), 1);
        assert!(
            service.is_object_leased(&chunk_a.sha256),
            "re-fetch after TTL expiry must install a fresh active lease"
        );
        assert!(service.is_object_leased(&chunk_b.sha256));
    }

    #[test]
    fn read_through_with_service_fetcher_heals_pins_coalesces_and_blocks_gc() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();

        let fl2va_bytes = vec![0x41u8; 4096];
        let ref2va_bytes: Vec<u8> = (0..4096).map(|i| ((i * 13 + 5) % 251) as u8).collect();
        let tok_bytes = b"{\"model\":\"h3\"}".to_vec();

        // Only fl2va (transformer) is local; transformer_ref + tokenizer are absent.
        let (hdr, _c_fl2va, c_ref2va, a_tok) = build_two_component_checkpoint(
            &store,
            &fl2va_bytes,
            &ref2va_bytes,
            &tok_bytes,
            true,
            false,
            false,
        );
        let origin = MockOrigin::new([
            (c_ref2va.clone(), ref2va_bytes.clone()),
            (a_tok.clone(), tok_bytes.clone()),
        ])
        .with_delay(Duration::from_millis(40));
        let service = Service::new(store.clone(), origin.clone());

        // Attach Service's ReadThrough fetcher to an opened Checkpoint.
        let fetcher = service.fetcher();
        let ck = store
            .checkpoint(&hdr)
            .unwrap()
            .with_fetcher(Arc::clone(&fetcher) as Arc<dyn ObjectFetcher>);

        // 4 concurrent readers hit the same absent chunk through ReadThrough -> coalesced into 1 fetch!
        let barrier = Arc::new(Barrier::new(4));
        let mut readers = Vec::new();
        for _ in 0..4 {
            let ck_clone = ck.clone();
            let bar = Arc::clone(&barrier);
            let expected = ref2va_bytes.clone();
            readers.push(thread::spawn(move || {
                bar.wait();
                let got = ck_clone.read("transformer_ref", "ref_block.0.weight").unwrap();
                assert_eq!(got, expected);
            }));
        }
        for r in readers {
            r.join().unwrap();
        }
        assert_eq!(
            origin.fetch_calls.load(Ordering::SeqCst),
            1,
            "concurrent ReadThrough misses must coalesce via Service single-flight"
        );
        assert_eq!(fetcher.active_lease_count(), 1, "concurrent reads must deduplicate retained lease");
        assert!(
            !store.holds(&a_tok),
            "exact read-through of transformer_ref must not eagerly download weightless tokenizer"
        );
        assert_eq!(ck.asset("tokenizer", "tokenizer.json").unwrap(), tok_bytes);

        // Both explicitly read components MUST be actively leased in LeaseTable!
        assert!(service.is_object_leased(&c_ref2va.sha256));
        assert!(service.is_object_leased(&a_tok.sha256));
        assert_eq!(fetcher.active_lease_count(), 2);

        // Backdate uses/blobs and run tight GC -> GC MUST NOT delete pinned blobs!
        let old = Duration::from_secs(7200);
        backdate_file(&store.root().join("uses").join(&hdr.sha256), old);
        for obj in [&hdr, &c_ref2va, &a_tok] {
            backdate_file(&store.path(obj).unwrap(), old);
        }
        let under_pin = service.collect_garbage(u64::MAX, Duration::ZERO).unwrap();
        assert!(store.holds(&c_ref2va), "GC must not delete ReadThrough-leased chunk");
        assert!(store.holds(&a_tok), "GC must not delete ReadThrough-leased asset");
        assert!(under_pin.skipped_leased_objects >= 2);

        // Verify bytes remain readable directly from disk.
        let mut buf = Vec::new();
        ck.object(&c_ref2va).unwrap().read_to_end(&mut buf).unwrap();
        assert_eq!(buf, ref2va_bytes);

        // Drop Checkpoint + ServiceFetcher -> lease count returns to 0 -> GC reclaims cleanly!
        drop(ck);
        drop(fetcher);
        assert_eq!(service.active_leases().len(), 0);
        assert!(!service.is_object_leased(&c_ref2va.sha256));

        backdate_file(&store.root().join("uses").join(&hdr.sha256), old);
        for obj in [&hdr, &c_ref2va, &a_tok] {
            backdate_file(&store.path(obj).unwrap(), old);
        }
        let after_drop = service.collect_garbage(u64::MAX, Duration::ZERO).unwrap();
        assert_eq!(after_drop.skipped_leased_objects, 0);
        assert!(!store.holds(&c_ref2va), "GC must reclaim chunk after Checkpoint/lease drops");
    }

    #[test]
    fn exact_component_selection_never_pulls_weightless_companions_and_rejects_empty() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();

        let dit_bytes = vec![0x51u8; 4096];
        let te_bytes = vec![0x52u8; 2048];
        let tok_bytes = br#"{"vocab":{"exact":1}}"#.to_vec();
        let dit_chunk = ObjectRef::of(&dit_bytes);
        let te_chunk = ObjectRef::of(&te_bytes);
        let tok_json = ObjectRef::of(&tok_bytes);

        let header = Header::new(
            vec![dit_chunk.clone(), te_chunk.clone()],
            None,
            vec![
                Component {
                    name: "transformer".into(),
                    class: ClassRef::new("diffusers", "0", "Transformer"),
                    tensors: vec![Tensor {
                        key: "block.0.weight".into(),
                        dtype: Dtype::U8,
                        shape: vec![dit_bytes.len() as u64],
                        body: Body::Data(Location {
                            chunk: 0,
                            offset: 0,
                            length: dit_bytes.len() as u64,
                        }),
                    }],
                    ..Default::default()
                },
                Component {
                    name: "text_encoder".into(),
                    class: ClassRef::new("transformers", "5", "TextEncoder"),
                    tensors: vec![Tensor {
                        key: "encoder.weight".into(),
                        dtype: Dtype::U8,
                        shape: vec![te_bytes.len() as u64],
                        body: Body::Data(Location {
                            chunk: 1,
                            offset: 0,
                            length: te_bytes.len() as u64,
                        }),
                    }],
                    ..Default::default()
                },
                Component {
                    name: "tokenizer".into(),
                    class: ClassRef::new("transformers", "5", "Tokenizer"),
                    assets: BTreeMap::from([("tokenizer.json".into(), tok_json.clone())]),
                    ..Default::default()
                },
            ],
            BTreeMap::new(),
        )
        .unwrap();
        let header_bytes = header.to_cbor().unwrap();
        let header_ref = ObjectRef::of(&header_bytes);

        let origin = MockOrigin::new([
            (header_ref.clone(), header_bytes),
            (dit_chunk.clone(), dit_bytes.clone()),
            (te_chunk.clone(), te_bytes.clone()),
            (tok_json.clone(), tok_bytes.clone()),
        ]);
        let service = Service::new(store.clone(), origin.clone());

        let (opened, _header_lease) = service.open_header(&header_ref, "consumer", None).unwrap();
        assert!(!store.holds(&dit_chunk));
        assert!(!store.holds(&te_chunk));
        assert!(!store.holds(&tok_json));

        // Exact selection via Checkpoint::ensure_component downloads ONLY dit_chunk.
        opened.ensure_component("transformer").unwrap();
        assert!(store.holds(&dit_chunk));
        assert!(!store.holds(&tok_json), "weightless companion tokenizer must not be pulled");
        assert!(!store.holds(&te_chunk), "unrequested text_encoder must not be pulled");
        assert_eq!(origin.objects_fetched.load(Ordering::SeqCst), 2); // header + dit_chunk
        assert!(service.is_object_leased(&dit_chunk.sha256));
        assert!(!service.is_object_leased(&tok_json.sha256));

        let exact_report = service
            .inspect_residency_exact(&header_ref.sha256, &["transformer".to_string()])
            .unwrap();
        assert!(exact_report.is_fully_resident());
        assert_eq!(exact_report.resident_objects, vec![dit_chunk.clone()]);

        // Empty slices are explicitly rejected as Invalid on exact selection APIs.
        let empty_ensure =
            service.ensure_components_exact(&header_ref.sha256, &[], "consumer", None);
        assert!(
            matches!(empty_ensure, Err(Error::Format(crate::format::Error::Invalid(_)))),
            "ensure_components_exact(&[]) must fail with Invalid, got {empty_ensure:?}"
        );
        let empty_inspect = service.inspect_residency_exact(&header_ref.sha256, &[]);
        assert!(
            matches!(empty_inspect, Err(Error::Format(crate::format::Error::Invalid(_)))),
            "inspect_residency_exact(&[]) must fail with Invalid, got {empty_inspect:?}"
        );

        // Batched exact ensure_components fetches both remaining components in one backend call.
        let calls_before = origin.fetch_calls.load(Ordering::SeqCst);
        opened
            .ensure_components(&["text_encoder".to_string(), "tokenizer".to_string()])
            .unwrap();
        assert_eq!(origin.fetch_calls.load(Ordering::SeqCst), calls_before + 1);
        assert!(store.holds(&te_chunk));
        assert!(store.holds(&tok_json));
        assert_eq!(opened.read("text_encoder", "encoder.weight").unwrap(), te_bytes);
        assert_eq!(opened.asset("tokenizer", "tokenizer.json").unwrap(), tok_bytes);
    }
}

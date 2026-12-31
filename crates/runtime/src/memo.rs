//! The machine tier of memoized Model methods (`stage/1`): the small results of costly
//! encoders, shared by every run on this machine and scoped only by their key. An executor
//! asks before it computes (`stage_memo_lookup`) and offers what it computed
//! (`stage_memo_store`). The tier manages itself, with no verb: an entry expires the caches'
//! TTL after it was written, the least recently used go beyond `STORE_BYTES` and in a low
//! disk's covering plan (`reclaim`), and on a low disk a new entry is not written (a miss,
//! never an error).
use crate::{
    device_executor::{Answer, Request, StageMemoStore},
    reclaim,
};
use platform::durable::{Mode, create_dir_below};
use std::{
    collections::{HashMap, HashSet},
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    sync::{Condvar, Mutex},
    time::{SystemTime, UNIX_EPOCH},
};
use tensorfs::sha256;

/// The largest result the tier takes (`256 MiB`, sized for LLM/VLM text-encoder hidden states).
pub(crate) const ENTRY_BYTES: u64 = 256 << 20;
const STORE_BYTES: u64 = 8 << 30;

pub(crate) struct Memo {
    root: PathBuf,
    state: Mutex<State>,
    settled: Condvar,
}

#[derive(Default)]
struct State {
    /// A key one run is computing: other lookups of it wait for the outcome.
    claims: HashMap<String, String>,
    /// The key each waiting run waits on: a wait that would close a cycle never starts.
    waits: HashMap<String, String>,
    /// (stage, numerics) scopes in which one key was computed twice, differently: reuse stops.
    disputed: HashSet<(String, String)>,
}

/// Whether `from` waits, directly or through the producers it waits on, on a key `run` claims.
fn waits_on(state: &State, from: &str, run: &str) -> bool {
    let mut seen = HashSet::new();
    let mut at = from;
    while seen.insert(at) {
        let Some(owner) = state.waits.get(at).and_then(|key| state.claims.get(key)) else {
            return false;
        };
        if owner == run {
            return true;
        }
        at = owner;
    }
    false
}

/// One entry on disk: `<root>/<key>/<sha256>-<cost µs>`.
struct Entry {
    path: PathBuf,
    sha256: String,
    cost_ms: f64,
}

fn key_ok(key: &str) -> bool {
    (16..=128).contains(&key.len()) && key.bytes().all(|b| b.is_ascii_alphanumeric())
}

impl Memo {
    pub(crate) fn open(root: PathBuf) -> io::Result<Self> {
        create_dir_below(root.parent().unwrap_or(&root), &root)?;
        Ok(Self {
            root,
            state: Mutex::default(),
            settled: Condvar::new(),
        })
    }

    fn entry(&self, key: &str) -> Option<Entry> {
        let path = fs::read_dir(self.root.join(key))
            .ok()?
            .flatten()
            .next()?
            .path();
        let name = path.file_name()?.to_str()?.to_owned();
        let (sha256, cost) = name.split_once('-')?;
        Some(Entry {
            path,
            sha256: sha256.into(),
            cost_ms: cost.parse::<u64>().ok()? as f64 / 1000.0,
        })
    }

    /// Answers a memo request (`seq`) of `run`, whose executor reads and writes `spool`; any
    /// other request is not this memo's.
    pub(crate) fn answer(&self, run: &str, spool: &Path, seq: u64, request: &Request) -> Answer {
        let (key, scope) = match request {
            Request::StageMemoLookup(r) => (&r.key, (r.stage.clone(), r.numerics.clone())),
            Request::StageMemoStore(r) => (&r.key, (r.stage.clone(), r.numerics.clone())),
            _ => return Answer::unavailable(seq),
        };
        if !key_ok(key) {
            return crate::device_executor::refused(seq, "memo_key_invalid", "a memo key is 16 to 128 letters and digits");
        }
        let mut answer = Answer::ok(seq);
        match request {
            Request::StageMemoStore(offer) => {
                let stored = self.store(spool, offer, &scope);
                self.settle(key, run);
                match stored {
                    Ok(reason) => (answer.stored, answer.reason) = (reason.is_empty(), reason.into()),
                    Err(error) => answer.reason = error.to_string(),
                }
                answer.disputed = answer.reason == "present" && self.disputed(&scope);
            }
            _ => match self.lookup(run, spool, key, &scope) {
                Ok(Some((local, cost_ms))) => (answer.local, answer.cost_ms) = (local, cost_ms),
                Ok(None) => answer.disputed = self.disputed(&scope),
                // An unreadable tier is a miss the run computes through.
                Err(error) => tracing::warn!("stage memo {}: {error}", &key[..16]),
            },
        }
        answer
    }

    /// The scope (stage, numerics) computed one key twice, differently.
    fn disputed(&self, scope: &(String, String)) -> bool {
        self.state.lock().unwrap().disputed.contains(scope)
    }

    /// A verified copy in the run's spool with what it cost to produce, or a miss that claims
    /// the key for this run.
    fn lookup(&self, run: &str, spool: &Path, key: &String, scope: &(String, String)) -> io::Result<Option<(String, f64)>> {
        loop {
            let entry = {
                let mut state = self.state.lock().unwrap();
                loop {
                    if state.disputed.contains(scope) {
                        return Ok(None);
                    }
                    if let Some(entry) = self.entry(key) {
                        break entry;
                    }
                    match state.claims.get(key) {
                        Some(owner) if owner != run => {
                            if waits_on(&state, owner, run) {
                                // Its producer waits, through others, on this run: computed here.
                                return Ok(None);
                            }
                            // Its producer stores, abandons, or its run ends: progress, not a clock.
                            state.waits.insert(run.into(), key.clone());
                            state = self.settled.wait(state).unwrap();
                            state.waits.remove(run);
                        }
                        _ => {
                            state.claims.insert(key.clone(), run.into());
                            return Ok(None);
                        }
                    }
                }
            };
            let mut raw = vec![];
            let read = File::open(&entry.path).and_then(|mut file| file.read_to_end(&mut raw));
            if read.is_err() || sha256::hex_digest(&raw) != entry.sha256 {
                // A missing or damaged entry is a miss, and goes.
                let _ = fs::remove_dir_all(self.root.join(key));
                continue;
            }
            let stamp = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos());
            let local = spool.join(format!("stage-memo-{}-{stamp}.safetensors", &key[..16]));
            // Never through a link.
            platform::durable::open_nofollow(&local, OpenOptions::new().write(true).create_new(true).mode(0o644))?
                .write_all(&raw)?;
            // Its last use, for the least-recently-used order.
            let _ = platform::durable::set_times(&entry.path, fs::FileTimes::new().set_modified(SystemTime::now()));
            return Ok(Some((local.to_string_lossy().into_owned(), entry.cost_ms)));
        }
    }

    /// Why the offered entry was not stored; empty when it was.
    fn store(&self, spool: &Path, offer: &StageMemoStore, scope: &(String, String)) -> io::Result<&'static str> {
        if offer.local.is_empty() {
            return Ok("declined"); // the executor's own decision; its reason is its own record
        }
        if offer.length == 0 || offer.length > ENTRY_BYTES {
            return Ok("too_large");
        }
        if reclaim::measure(&self.root)?.short().is_some() {
            return Ok("disk_low");
        }
        let Some(raw) = spooled(spool, Path::new(&offer.local), offer.length) else {
            return Ok("local");
        };
        let sha256 = sha256::hex_digest(&raw);
        let home = self.root.join(&offer.key);
        if let Some(existing) = self.entry(&offer.key) {
            if existing.sha256 != sha256 {
                self.state.lock().unwrap().disputed.insert(scope.clone());
            }
            return Ok("present");
        }
        // Written beside its home and renamed in whole: a reader never sees part of an entry.
        let staged = self
            .root
            .join(format!(".{}-{}", offer.key, std::process::id()));
        create_dir_below(&self.root, &staged)?;
        let cost_us = (offer.cost_ms.max(0.0) * 1000.0) as u64;
        fs::write(staged.join(format!("{sha256}-{cost_us}")), &raw)?;
        let _ = fs::remove_dir(&home); // an emptied home, if one is left
        match fs::rename(&staged, &home) {
            Ok(()) => Ok(""),
            Err(_) => {
                let _ = fs::remove_dir_all(&staged);
                Ok("present")
            }
        }
    }

    fn settle(&self, key: &str, run: &str) {
        let mut state = self.state.lock().unwrap();
        if state.claims.get(key).is_some_and(|owner| owner == run) {
            state.claims.remove(key);
            self.settled.notify_all();
        }
    }

    /// The run ended: whatever it was computing, its waiters compute themselves.
    pub(crate) fn release(&self, run: &str) {
        let mut state = self.state.lock().unwrap();
        let before = state.claims.len();
        state.claims.retain(|_, owner| owner != run);
        if state.claims.len() != before {
            self.settled.notify_all();
        }
    }

    /// Entries' homes, for a low disk's plan.
    pub(crate) fn homes(&self) -> Vec<PathBuf> {
        let homes = fs::read_dir(&self.root).into_iter().flatten().flatten();
        homes
            .filter(|home| {
                home.file_name()
                    .to_str()
                    .is_some_and(|key| self.entry(key).is_some())
            })
            .map(|home| home.path())
            .collect()
    }

    /// The TTL, then the cap; the least recently used go first. Answers how many went, and
    /// their bytes.
    pub(crate) fn sweep(&self) -> (usize, u64) {
        let Ok(homes) = fs::read_dir(&self.root) else {
            return (0, 0);
        };
        let (mut kept, mut total, mut dropped, mut freed) = (vec![], 0u64, 0, 0);
        for home in homes.flatten() {
            let path = home.path();
            let entry = home.file_name().to_str().and_then(|key| self.entry(key));
            let facts = entry.and_then(|e| fs::metadata(&e.path).ok());
            // Keep valid entries regardless of age (design/liveness.md §5, cl-1376); evict LRU
            // only when exceeding `STORE_BYTES` or under disk pressure.
            match facts {
                Some(facts) => {
                    total += facts.len();
                    kept.push((facts.modified().unwrap_or(UNIX_EPOCH), facts.len(), path));
                }
                // A home left without its entry (an interrupted store).
                None => {
                    if fs::remove_dir_all(&path).is_ok() {
                        dropped += 1;
                    }
                }
            }
        }
        kept.sort();
        for (_, size, path) in kept {
            if total <= STORE_BYTES {
                break;
            }
            if fs::remove_dir_all(&path).is_ok() {
                (total, dropped, freed) = (total - size, dropped + 1, freed + size);
            }
        }
        (dropped, freed)
    }
}

/// The executor's entry file: only from its own spool, never through a link, and exactly as
/// long as it said.
fn spooled(spool: &Path, local: &Path, length: u64) -> Option<Vec<u8>> {
    if local.parent() != Some(spool) {
        return None;
    }
    let file = platform::durable::open_nofollow(local, OpenOptions::new().read(true)).map_err(std::io::Error::from)
        .ok()?;
    if !file.metadata().ok()?.is_file() {
        return None;
    }
    let mut raw = vec![];
    file.take(length + 1).read_to_end(&mut raw).ok()?;
    (raw.len() as u64 == length).then_some(raw)
}

/// Isolation scope for in-process `.wasm` package `memo-get`/`memo-put` entries (`cl-1497`).
/// Prevents any cross-project or cross-vault collision between global, private-project, and
/// sealed-vault executions.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct MemoScope {
    pub vault_scope: Option<String>,
    pub private_project_id: Option<String>,
}

impl MemoScope {
    /// Captures the active thread/task's sealed-vault and local-private project scope.
    pub(crate) fn current() -> Self {
        Self {
            vault_scope: crate::sealed_vault::current_scope(),
            private_project_id: crate::private_io::current().map(|s| s.project_id),
        }
    }
}

/// Maximum scoped `(scope, actor, key) -> sha256:<hex>` entries tracked in RAM for `.wasm`
/// package `memo-get`/`memo-put` calls (`cl-1497`).
const MAX_PACKAGE_MEMO_ENTRIES: usize = 1024;

type MemoKey = (MemoScope, String, String);

/// Artifact lease owned by a [`MemoStore`] entry (`wasm-memo:<boot>:<scope_hash>:<key_hash>:<gen>:<idx>`).
/// Persists across runs on `zero_trace` / sealed-vault rentals and is released ONLY when the entry
/// is overwritten, LRU-evicted, purged on `close_private`/`lock_vault_scope`, or swept on restart.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct MemoLease {
    pub lease_id: String,
    pub actor_key: String,
    pub scope: MemoScope,
}

struct MemoEntry {
    digest: String,
    leases: Vec<MemoLease>,
}

/// Bounded scope- and actor-isolated index mapping `(MemoScope, actor, memo_key)` -> `sha256:<hex>`
/// digest stored in Engine's `Objects` store for in-process `cozy:package@0.3.0` `.wasm` runs,
/// together with its memo-owned `wasm-memo:*` artifact leases.
#[derive(Default)]
pub(crate) struct MemoStore {
    order: std::collections::VecDeque<MemoKey>,
    entries: HashMap<MemoKey, MemoEntry>,
    live_leases: HashSet<String>,
    /// Leases currently being created in SQLite before `put` commits them; prevents a concurrent
    /// `sweep_stale_leases` from deleting a brand-new `wasm-memo:*` lease mid-creation.
    pending_leases: HashSet<String>,
}

impl MemoStore {
    pub(crate) fn get(&self, scope: &MemoScope, actor: &str, key: &str) -> Option<String> {
        self.entries
            .get(&(scope.clone(), actor.to_owned(), key.to_owned()))
            .map(|entry| entry.digest.clone())
    }

    /// Returns whether `lease_id` is currently owned by a live or in-flight entry in this [`MemoStore`].
    pub(crate) fn is_live_lease(&self, lease_id: &str) -> bool {
        self.live_leases.contains(lease_id) || self.pending_leases.contains(lease_id)
    }

    /// Reserve in-flight `wasm-memo:*` lease IDs BEFORE inserting their SQLite rows so concurrent
    /// sweeps never observe them as orphaned.
    pub(crate) fn reserve_pending_leases(&mut self, lease_ids: &[String]) {
        for id in lease_ids {
            self.pending_leases.insert(id.clone());
        }
    }

    /// Release in-flight `wasm-memo:*` lease reservations (called by RAII drop guard on error or
    /// after commit).
    pub(crate) fn release_pending_leases(&mut self, lease_ids: &[String]) {
        for id in lease_ids {
            self.pending_leases.remove(id);
        }
    }

    /// Insert or overwrite `(scope, actor, key) -> digest` along with its memo-owned leases,
    /// returning any displaced or LRU-evicted leases to release outside the lock.
    pub(crate) fn put(
        &mut self,
        scope: MemoScope,
        actor: &str,
        key: &str,
        digest: String,
        leases: Vec<MemoLease>,
    ) -> Vec<MemoLease> {
        let mut released = Vec::new();
        for lease in &leases {
            self.pending_leases.remove(&lease.lease_id);
            self.live_leases.insert(lease.lease_id.clone());
        }
        let map_key = (scope, actor.to_owned(), key.to_owned());
        if let Some(prev) = self.entries.insert(
            map_key.clone(),
            MemoEntry { digest, leases },
        ) {
            for lease in &prev.leases {
                self.live_leases.remove(&lease.lease_id);
            }
            released.extend(prev.leases);
            return released;
        }
        self.order.push_back(map_key);
        while self.entries.len() > MAX_PACKAGE_MEMO_ENTRIES {
            let Some(evicted) = self.order.pop_front() else {
                break;
            };
            if let Some(prev) = self.entries.remove(&evicted) {
                for lease in &prev.leases {
                    self.live_leases.remove(&lease.lease_id);
                }
                released.extend(prev.leases);
            }
        }
        released
    }

    /// Purge every memo entry associated with local private project `project_id`
    /// (called on `close_private`, `project_gone`, and `project_gone_at`), returning
    /// `(purged_count, released_leases)`.
    pub(crate) fn purge_private_project(&mut self, project_id: &str) -> (usize, Vec<MemoLease>) {
        let mut released = Vec::new();
        let mut purged = 0usize;
        self.entries.retain(|(scope, _, _), entry| {
            if scope.private_project_id.as_deref() == Some(project_id) {
                purged += 1;
                for lease in &entry.leases {
                    self.live_leases.remove(&lease.lease_id);
                }
                released.extend(entry.leases.iter().cloned());
                false
            } else {
                true
            }
        });
        self.order
            .retain(|(scope, _, _)| scope.private_project_id.as_deref() != Some(project_id));
        (purged, released)
    }

    /// Purge every memo entry associated with sealed vault scope `vault_scope`
    /// (called on `lock_vault_scope`), returning `(purged_count, released_leases)`.
    pub(crate) fn purge_vault_scope(&mut self, vault_scope: &str) -> (usize, Vec<MemoLease>) {
        let mut released = Vec::new();
        let mut purged = 0usize;
        self.entries.retain(|(scope, _, _), entry| {
            if scope.vault_scope.as_deref() == Some(vault_scope) {
                purged += 1;
                for lease in &entry.leases {
                    self.live_leases.remove(&lease.lease_id);
                }
                released.extend(entry.leases.iter().cloned());
                false
            } else {
                true
            }
        });
        self.order
            .retain(|(scope, _, _)| scope.vault_scope.as_deref() != Some(vault_scope));
        (purged, released)
    }
}

/// Release displaced, evicted, or purged `wasm-memo:*` artifact leases on `zero_trace` machines.
/// Best-effort for scopes that are already locked or closed (those are cleaned up automatically by
/// `CompiledPackageCache::sweep_stale_leases` on the next unlock/reopen).
pub(crate) fn release_memo_leases(engine: &crate::execution::Engine, leases: Vec<MemoLease>) {
    if !engine.is_zero_trace() || leases.is_empty() {
        return;
    }
    let mut released_any = false;
    for lease in leases {
        let mut release_in_current = || {
            if matches!(
                engine.release_artifact_lease(&lease.actor_key, &lease.lease_id),
                Ok(crate::journal::DeleteLeaseOutcome::Deleted { .. })
            ) {
                released_any = true;
            }
        };
        crate::sealed_vault::within_scope_opt(lease.scope.vault_scope.as_deref(), || {
            if let Some(ref project_id) = lease.scope.private_project_id {
                if crate::private_io::current()
                    .as_ref()
                    .is_some_and(|cur| cur.project_id == *project_id)
                {
                    release_in_current();
                } else if let Some(private) = crate::private_io::verified_scopes()
                    .into_iter()
                    .find(|s| s.project_id == *project_id)
                {
                    crate::private_io::within(Some(private), release_in_current);
                }
            } else {
                release_in_current();
            }
        });
    }
    if released_any {
        crate::reclaim::wake_all();
    }
}

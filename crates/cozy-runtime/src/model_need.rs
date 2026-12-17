//! Deadlock-free, single-flight coalesced `Request::ModelNeed` IPC bridge for TensorFS
//! `ResidencyPolicy::ReadThrough` (`cozy-creator#4351`).
//!
//! Parallel weight-loading threads (e.g. rayon) that hit `Error::Absent` on different chunks of
//! the same unprefetched component coalesce behind a single in-flight `ModelNeed` IPC roundtrip
//! to `engine`. Frame writes share one `Mutex<W>` with main-thread progress frames, and incoming
//! `Answer` frames are demuxed by `seq` from the dedicated IPC reader thread.

use std::collections::BTreeMap;
use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock, mpsc};

use executor_api::{Answer, write_frame};
use serde_json::{Value, json};
use tensorfs::Selection;
use tensorfs::store::{Error as StoreError, ObjectFetcher, Result as StoreResult};

/// Frame-level writer sink shared between the main command loop and `IpcObjectFetcher`.
pub(crate) trait FrameSink: Send + Sync {
    fn send_frame(&self, value: &Value) -> io::Result<()>;
}

/// Thread-safe shared IPC stream writer ensuring progress frames, child-call requests, and
/// concurrent read-through `ModelNeed` requests never interleave bytes on the wire.
pub(crate) struct SharedWriter<W> {
    inner: Arc<Mutex<W>>,
}

impl<W> Clone for SharedWriter<W> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<W: Write + Send + 'static> SharedWriter<W> {
    pub(crate) fn new(writer: W) -> Self {
        Self {
            inner: Arc::new(Mutex::new(writer)),
        }
    }

    pub(crate) fn frame_sink(&self) -> Arc<dyn FrameSink> {
        Arc::new(self.clone())
    }
}

impl<W: Write + Send> FrameSink for SharedWriter<W> {
    fn send_frame(&self, value: &Value) -> io::Result<()> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        write_frame(&mut *guard, value)
    }
}

impl<W: Write> Write for SharedWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.write(buf)
    }

    fn write_all(&mut self, buf: &[u8]) -> io::Result<()> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.write_all(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.flush()
    }
}

/// Routes incoming `{"event": "answer", "seq": N, ...}` frames from the IPC reader thread to
/// waiting `ModelNeed` callers by `seq`, forwarding all other answers (e.g. `ChildCall`,
/// `ChildPoll`, `CheckpointItem`) to the session's fallback channel.
pub(crate) struct AnswerDemux {
    waiters: Mutex<BTreeMap<u64, mpsc::Sender<Answer>>>,
    fallback: Mutex<Option<mpsc::Sender<Answer>>>,
    closed: AtomicBool,
}

impl AnswerDemux {
    pub(crate) fn new(fallback: Option<mpsc::Sender<Answer>>) -> Self {
        Self {
            waiters: Mutex::new(BTreeMap::new()),
            fallback: Mutex::new(fallback),
            closed: AtomicBool::new(false),
        }
    }

    pub(crate) fn register(&self, seq: u64) -> Option<mpsc::Receiver<Answer>> {
        let mut waiters = self.waiters.lock().unwrap_or_else(|e| e.into_inner());
        if self.closed.load(Ordering::Acquire) {
            return None;
        }
        let (tx, rx) = mpsc::channel();
        waiters.insert(seq, tx);
        Some(rx)
    }

    pub(crate) fn cancel_waiter(&self, seq: u64) {
        self.waiters
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&seq);
    }

    /// Deliver one `Answer` frame from the reader thread. Never blocks.
    pub(crate) fn deliver(&self, answer: Answer) {
        let targeted = self
            .waiters
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&answer.seq);
        if let Some(tx) = targeted {
            let _ = tx.send(answer);
            return;
        }
        let fallback = self
            .fallback
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(tx) = fallback {
            let _ = tx.send(answer);
        }
    }

    /// Close the demux when the IPC reader thread exits so every blocked waiter wakes immediately.
    pub(crate) fn close(&self) {
        self.closed.store(true, Ordering::Release);
        self.waiters
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        *self.fallback.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum FetchKey {
    Component {
        checkpoint_id: String,
        component: String,
    },
    Object {
        checkpoint_id: String,
        object: String,
    },
    Selection {
        checkpoint_id: String,
        spec: String,
    },
    RepoFiles {
        checkpoint_id: String,
        paths: Vec<String>,
    },
}

#[derive(Clone, Debug)]
enum FetchError {
    Absent(String),
    Full(String),
    Cancelled { checkpoint_id: String },
    Io { checkpoint_id: String, message: String },
}

impl FetchError {
    fn into_store_error(self) -> StoreError {
        match self {
            Self::Absent(sha) => StoreError::Absent(sha),
            Self::Full(ckpt) => StoreError::Full {
                op: "fetch",
                path: PathBuf::from(ckpt),
            },
            Self::Cancelled { checkpoint_id } => StoreError::Io {
                op: "fetch",
                path: PathBuf::from(checkpoint_id),
                source: io::Error::new(io::ErrorKind::Interrupted, "model_need cancelled"),
            },
            Self::Io {
                checkpoint_id,
                message,
            } => StoreError::Io {
                op: "fetch",
                path: PathBuf::from(checkpoint_id),
                source: io::Error::other(message),
            },
        }
    }
}

struct InFlight {
    result: Mutex<Option<std::result::Result<(), FetchError>>>,
    ready: Condvar,
}

impl InFlight {
    fn new() -> Self {
        Self {
            result: Mutex::new(None),
            ready: Condvar::new(),
        }
    }

    fn wait(
        &self,
        checkpoint_id: &str,
        is_cancelled: &impl Fn() -> bool,
    ) -> std::result::Result<(), FetchError> {
        let mut guard = self.result.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(res) = guard.as_ref() {
                return res.clone();
            }
            if is_cancelled() {
                return Err(FetchError::Cancelled {
                    checkpoint_id: checkpoint_id.to_owned(),
                });
            }
            let (next_guard, _) = self
                .ready
                .wait_timeout(guard, std::time::Duration::from_millis(15))
                .unwrap_or_else(|e| e.into_inner());
            guard = next_guard;
        }
    }

    fn finish(&self, outcome: std::result::Result<(), FetchError>) {
        let mut guard = self.result.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            *guard = Some(outcome);
            self.ready.notify_all();
        }
    }
}

struct InFlightGuard<'a> {
    table: &'a Mutex<BTreeMap<FetchKey, Arc<InFlight>>>,
    key: FetchKey,
    entry: Arc<InFlight>,
    completed: bool,
}

impl<'a> InFlightGuard<'a> {
    fn complete(mut self, outcome: std::result::Result<(), FetchError>) {
        self.completed = true;
        self.table
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&self.key);
        self.entry.finish(outcome);
    }
}

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        if !self.completed {
            self.table
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&self.key);
            self.entry.finish(Err(FetchError::Io {
                checkpoint_id: match &self.key {
                    FetchKey::Component { checkpoint_id, .. }
                    | FetchKey::Object { checkpoint_id, .. }
                    | FetchKey::Selection { checkpoint_id, .. }
                    | FetchKey::RepoFiles { checkpoint_id, .. } => checkpoint_id.clone(),
                },
                message: "model_need leader aborted unexpectedly".into(),
            }));
        }
    }
}

/// Shared mutable slot holding the currently active invoke's cancellation flag (`cr-358`).
pub(crate) type ActiveCancelSlot = Arc<RwLock<Option<Arc<AtomicBool>>>>;

/// [`ObjectFetcher`] implementation that sends `Request::ModelNeed` over the parent IPC stream
/// and coalesces concurrent misses for the same `(checkpoint_id, component)` across threads.
///
/// Watches the active invoke's cancel flag (`cr-358`) so cancelling a run waiting on a large
/// on-demand fetch unblocks immediately instead of stalling the GPU lane behind `rx.recv()`.
pub(crate) struct IpcObjectFetcher {
    sink: Arc<dyn FrameSink>,
    demux: Arc<AnswerDemux>,
    request_seq: Arc<AtomicU64>,
    cancel_slot: ActiveCancelSlot,
    in_flight: Mutex<BTreeMap<FetchKey, Arc<InFlight>>>,
}

impl IpcObjectFetcher {
    pub(crate) fn new(
        sink: Arc<dyn FrameSink>,
        demux: Arc<AnswerDemux>,
        request_seq: Arc<AtomicU64>,
    ) -> Self {
        Self::with_cancel_slot(sink, demux, request_seq, Arc::new(RwLock::new(None)))
    }

    pub(crate) fn with_cancel_slot(
        sink: Arc<dyn FrameSink>,
        demux: Arc<AnswerDemux>,
        request_seq: Arc<AtomicU64>,
        cancel_slot: ActiveCancelSlot,
    ) -> Self {
        Self {
            sink,
            demux,
            request_seq,
            cancel_slot,
            in_flight: Mutex::new(BTreeMap::new()),
        }
    }

    #[inline]
    fn is_cancelled(&self) -> bool {
        self.cancel_slot
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Acquire))
    }

    fn run_rpc_filtered(
        &self,
        checkpoint_id: &str,
        components: &[String],
        object: &str,
        include_tensors: &[String],
        exclude_tensors: &[String],
        repo_files: &[String],
    ) -> std::result::Result<(), FetchError> {
        if self.is_cancelled() {
            return Err(FetchError::Cancelled {
                checkpoint_id: checkpoint_id.to_owned(),
            });
        }
        let seq = self.request_seq.fetch_add(1, Ordering::Relaxed);
        let Some(rx) = self.demux.register(seq) else {
            return Err(FetchError::Io {
                checkpoint_id: checkpoint_id.to_owned(),
                message: "engine IPC closed before model_need request".into(),
            });
        };
        let components: Vec<&str> = components
            .iter()
            .map(String::as_str)
            .filter(|c| !c.is_empty())
            .collect();
        let mut req = json!({
            "event": "request",
            "seq": seq,
            "kind": "model_need",
            "manifest": checkpoint_id,
            "components": components,
            "object": object,
        });
        if !include_tensors.is_empty() {
            req["include_tensors"] = json!(include_tensors);
        }
        if !exclude_tensors.is_empty() {
            req["exclude_tensors"] = json!(exclude_tensors);
        }
        if !repo_files.is_empty() {
            req["repo_files"] = json!(repo_files);
        }
        if let Err(err) = self.sink.send_frame(&req) {
            self.demux.cancel_waiter(seq);
            return Err(FetchError::Io {
                checkpoint_id: checkpoint_id.to_owned(),
                message: format!("failed to send model_need IPC frame: {err}"),
            });
        }
        let answer = loop {
            if self.is_cancelled() {
                self.demux.cancel_waiter(seq);
                return Err(FetchError::Cancelled {
                    checkpoint_id: checkpoint_id.to_owned(),
                });
            }
            match rx.recv_timeout(std::time::Duration::from_millis(15)) {
                Ok(ans) => break ans,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(FetchError::Io {
                        checkpoint_id: checkpoint_id.to_owned(),
                        message: "engine IPC closed while awaiting model_need answer".into(),
                    });
                }
            }
        };
        if answer.ok {
            return Ok(());
        }
        match answer.code.as_str() {
            "cancelled" | "canceled" => Err(FetchError::Cancelled {
                checkpoint_id: checkpoint_id.to_owned(),
            }),
            "capability_unavailable" | "unavailable" | "model_need_unsupported" => {
                Err(FetchError::Absent(object.to_owned()))
            }
            "machine_disk_full" => Err(FetchError::Full(checkpoint_id.to_owned())),
            code => Err(FetchError::Io {
                checkpoint_id: checkpoint_id.to_owned(),
                message: if answer.detail.is_empty() {
                    format!("model_need refused ({code})")
                } else {
                    format!("{code}: {}", answer.detail)
                },
            }),
        }
    }

    fn single_flight(
        &self,
        checkpoint_id: &str,
        key: FetchKey,
        run: impl FnOnce() -> std::result::Result<(), FetchError>,
    ) -> StoreResult<()> {
        if self.is_cancelled() {
            return Err(FetchError::Cancelled {
                checkpoint_id: checkpoint_id.to_owned(),
            }
            .into_store_error());
        }
        let (entry, is_leader) = {
            let mut table = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = table.get(&key) {
                (Arc::clone(existing), false)
            } else {
                let fresh = Arc::new(InFlight::new());
                table.insert(key.clone(), Arc::clone(&fresh));
                (fresh, true)
            }
        };

        if !is_leader {
            return entry
                .wait(checkpoint_id, &|| self.is_cancelled())
                .map_err(FetchError::into_store_error);
        }

        let guard = InFlightGuard {
            table: &self.in_flight,
            key,
            entry,
            completed: false,
        };
        let outcome = run();
        guard.complete(outcome.clone());
        outcome.map_err(FetchError::into_store_error)
    }
}

impl ObjectFetcher for IpcObjectFetcher {
    fn ensure_component(
        &self,
        checkpoint_id: &str,
        component: Option<&str>,
        object: &str,
    ) -> StoreResult<()> {
        let key = match component.filter(|c| !c.is_empty()) {
            Some(comp) => FetchKey::Component {
                checkpoint_id: checkpoint_id.to_owned(),
                component: comp.to_owned(),
            },
            None => FetchKey::Object {
                checkpoint_id: checkpoint_id.to_owned(),
                object: object.to_owned(),
            },
        };
        let comps: Vec<String> = component
            .filter(|c| !c.is_empty())
            .map(|c| vec![c.to_owned()])
            .unwrap_or_default();
        self.single_flight(checkpoint_id, key, || {
            self.run_rpc_filtered(checkpoint_id, &comps, object, &[], &[], &[])
        })
    }

    fn ensure_repo_files(&self, checkpoint_id: &str, paths: &[String]) -> StoreResult<()> {
        if paths.is_empty() {
            return Ok(());
        }
        let mut sorted: Vec<String> = paths.to_vec();
        sorted.sort();
        sorted.dedup();
        let key = FetchKey::RepoFiles {
            checkpoint_id: checkpoint_id.to_owned(),
            paths: sorted.clone(),
        };
        self.single_flight(checkpoint_id, key, || {
            self.run_rpc_filtered(checkpoint_id, &[], "", &[], &[], &sorted)
        })
    }

    fn ensure_selection(&self, checkpoint_id: &str, selections: &[Selection]) -> StoreResult<()> {
        if selections.is_empty() {
            return Ok(());
        }
        let mut repo_files: Vec<String> = Vec::new();
        for sel in selections {
            if let Selection::RepoFiles { paths } = sel {
                repo_files.extend(paths.iter().cloned());
            }
        }
        repo_files.sort();
        repo_files.dedup();

        let mut sent_repo_files = false;
        for sel in selections {
            let attach_repo: &[String] = if !sent_repo_files && !repo_files.is_empty() {
                sent_repo_files = true;
                &repo_files
            } else {
                &[]
            };
            match sel {
                Selection::MetadataOnly | Selection::RepoFiles { .. } => {
                    if !attach_repo.is_empty() {
                        sent_repo_files = false;
                    }
                }
                Selection::All => {
                    let key = FetchKey::Selection {
                        checkpoint_id: checkpoint_id.to_owned(),
                        spec: format!("all:{attach_repo:?}"),
                    };
                    self.single_flight(checkpoint_id, key, || {
                        self.run_rpc_filtered(checkpoint_id, &[], "", &[], &[], attach_repo)
                    })?;
                }
                Selection::Components(comps) | Selection::ExactComponents(comps) => {
                    let key = FetchKey::Selection {
                        checkpoint_id: checkpoint_id.to_owned(),
                        spec: format!("comps:{comps:?}:{attach_repo:?}"),
                    };
                    self.single_flight(checkpoint_id, key, || {
                        self.run_rpc_filtered(checkpoint_id, comps, "", &[], &[], attach_repo)
                    })?;
                }
                Selection::ComponentFilter {
                    component,
                    include,
                    exclude,
                    ..
                } => {
                    let include_slice = include.as_deref().unwrap_or(&[]);
                    let key = FetchKey::Selection {
                        checkpoint_id: checkpoint_id.to_owned(),
                        spec: format!(
                            "filter:{component}:{include_slice:?}:{exclude:?}:{attach_repo:?}"
                        ),
                    };
                    let comps = [component.clone()];
                    self.single_flight(checkpoint_id, key, || {
                        self.run_rpc_filtered(
                            checkpoint_id,
                            &comps,
                            "",
                            include_slice,
                            exclude,
                            attach_repo,
                        )
                    })?;
                }
                Selection::Tensors { component, keys } => {
                    let key = FetchKey::Selection {
                        checkpoint_id: checkpoint_id.to_owned(),
                        spec: format!("tensors:{component}:{keys:?}:{attach_repo:?}"),
                    };
                    let comps = [component.clone()];
                    self.single_flight(checkpoint_id, key, || {
                        self.run_rpc_filtered(checkpoint_id, &comps, "", keys, &[], attach_repo)
                    })?;
                }
                Selection::Assets { component, .. } | Selection::Part { component, .. } => {
                    let key = FetchKey::Selection {
                        checkpoint_id: checkpoint_id.to_owned(),
                        spec: format!("comp:{component}:{attach_repo:?}"),
                    };
                    let comps = [component.clone()];
                    self.single_flight(checkpoint_id, key, || {
                        self.run_rpc_filtered(checkpoint_id, &comps, "", &[], &[], attach_repo)
                    })?;
                }
            }
        }
        if !sent_repo_files && !repo_files.is_empty() {
            self.ensure_repo_files(checkpoint_id, &repo_files)?;
        }
        Ok(())
    }
}

/// Indirection allowing long-lived `Checkpoint` handles stored inside `LoadedConstruction` to
/// route `ModelNeed` requests through the currently active IPC transport, while defaulting to
/// `StrictOffline` (`Error::Absent`) when no live split IPC session is active.
#[derive(Default)]
pub(crate) struct SwappableObjectFetcher {
    inner: RwLock<Option<Arc<dyn ObjectFetcher>>>,
    cancel_slot: ActiveCancelSlot,
}

impl SwappableObjectFetcher {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Return the shared cancel-flag slot so [`IpcObjectFetcher::with_cancel_slot`] automatically
    /// observes whichever invoke is currently executing on this session (`cr-358`).
    pub(crate) fn cancel_slot(&self) -> ActiveCancelSlot {
        Arc::clone(&self.cancel_slot)
    }

    pub(crate) fn set(&self, fetcher: Option<Arc<dyn ObjectFetcher>>) {
        *self.inner.write().unwrap_or_else(|e| e.into_inner()) = fetcher;
    }

    pub(crate) fn scoped(
        self: &Arc<Self>,
        fetcher: Arc<dyn ObjectFetcher>,
    ) -> ActiveFetcherGuard {
        let previous = {
            let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
            guard.replace(fetcher)
        };
        ActiveFetcherGuard {
            slot: Arc::clone(self),
            previous,
        }
    }

    /// Bind an invoke's cancel flag for the duration of an `Invoke` / `PrepareRequest`,
    /// automatically restoring the previous flag on drop (`cr-358`).
    pub(crate) fn scoped_cancel(&self, cancel: Arc<AtomicBool>) -> ActiveCancelGuard {
        let previous = {
            let mut guard = self.cancel_slot.write().unwrap_or_else(|e| e.into_inner());
            guard.replace(cancel)
        };
        ActiveCancelGuard {
            slot: Arc::clone(&self.cancel_slot),
            previous,
        }
    }
}

pub(crate) struct ActiveCancelGuard {
    slot: ActiveCancelSlot,
    previous: Option<Arc<AtomicBool>>,
}

impl Drop for ActiveCancelGuard {
    fn drop(&mut self) {
        *self.slot.write().unwrap_or_else(|e| e.into_inner()) = self.previous.take();
    }
}

pub(crate) struct ActiveFetcherGuard {
    slot: Arc<SwappableObjectFetcher>,
    previous: Option<Arc<dyn ObjectFetcher>>,
}

impl Drop for ActiveFetcherGuard {
    fn drop(&mut self) {
        self.slot.set(self.previous.take());
    }
}

impl ObjectFetcher for SwappableObjectFetcher {
    fn ensure_component(
        &self,
        checkpoint_id: &str,
        component: Option<&str>,
        object: &str,
    ) -> StoreResult<()> {
        let active = {
            let guard = self.inner.read().unwrap_or_else(|e| e.into_inner());
            guard.clone()
        };
        match active {
            Some(fetcher) => fetcher.ensure_component(checkpoint_id, component, object),
            None => Err(StoreError::Absent(object.to_owned())),
        }
    }

    fn ensure_components(
        &self,
        checkpoint_id: &str,
        components: &[(String, String)],
    ) -> StoreResult<()> {
        let active = {
            let guard = self.inner.read().unwrap_or_else(|e| e.into_inner());
            guard.clone()
        };
        match active {
            Some(fetcher) => fetcher.ensure_components(checkpoint_id, components),
            None => Err(StoreError::Absent(
                components
                    .first()
                    .map(|(_, obj)| obj.clone())
                    .unwrap_or_else(|| checkpoint_id.to_owned()),
            )),
        }
    }

    fn ensure_selection(&self, checkpoint_id: &str, selections: &[Selection]) -> StoreResult<()> {
        let active = {
            let guard = self.inner.read().unwrap_or_else(|e| e.into_inner());
            guard.clone()
        };
        match active {
            Some(fetcher) => fetcher.ensure_selection(checkpoint_id, selections),
            None => Err(StoreError::Absent(checkpoint_id.to_owned())),
        }
    }

    fn ensure_repo_files(&self, checkpoint_id: &str, paths: &[String]) -> StoreResult<()> {
        let active = {
            let guard = self.inner.read().unwrap_or_else(|e| e.into_inner());
            guard.clone()
        };
        match active {
            Some(fetcher) => fetcher.ensure_repo_files(checkpoint_id, paths),
            None => Err(StoreError::Absent(
                paths
                    .first()
                    .cloned()
                    .unwrap_or_else(|| checkpoint_id.to_owned()),
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    use executor_api::{Request, read_frame};
    use tensorfs::format::{Body, ClassRef, Component, Dtype, Header, Location, ObjectRef, Tensor};
    use tensorfs::store::Store;

    #[test]
    fn ipc_read_through_coalesces_parallel_misses_and_heals_chunk_and_asset() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();

        let ref_chunk0: Vec<u8> = (0u32..4096).map(|i| ((i * 7 + 3) % 251) as u8).collect();
        let ref_chunk1: Vec<u8> = (0u32..4096).map(|i| ((i * 11 + 5) % 241) as u8).collect();
        let tok_json = b"{\"version\":\"1.0\",\"model\":{\"vocab\":{\"cozy\":7}}}".to_vec();

        // Chunks and tokenizer asset are NOT yet admitted into `store` — only the header is.
        let o0 = ObjectRef::of(&ref_chunk0);
        let o1 = ObjectRef::of(&ref_chunk1);
        let o_tok = ObjectRef::of(&tok_json);
        let mut tok_assets = BTreeMap::new();
        tok_assets.insert("tokenizer.json".into(), o_tok.clone());

        let header = Header::new(
            vec![o0.clone(), o1.clone()],
            None,
            vec![
                Component {
                    name: "transformer_ref".into(),
                    class: ClassRef::new("diffusers", "0", "TransformerRef"),
                    tensors: vec![
                        Tensor {
                            key: "block.0.weight".into(),
                            dtype: Dtype::U8,
                            shape: vec![4096],
                            body: Body::Data(Location {
                                chunk: 0,
                                offset: 0,
                                length: 4096,
                            }),
                        },
                        Tensor {
                            key: "block.1.weight".into(),
                            dtype: Dtype::U8,
                            shape: vec![4096],
                            body: Body::Data(Location {
                                chunk: 1,
                                offset: 0,
                                length: 4096,
                            }),
                        },
                    ],
                    ..Default::default()
                },
                Component {
                    name: "tokenizer".into(),
                    class: ClassRef::new("transformers", "5", "Tokenizer"),
                    tensors: vec![],
                    assets: tok_assets,
                    ..Default::default()
                },
            ],
            BTreeMap::new(),
        )
        .unwrap();
        let header_ref = store.put_bytes(&header.to_cbor().unwrap()).unwrap();

        let (mut engine_stream, runtime_stream) = platform::ipc::pair().unwrap();
        let mut runtime_reader = runtime_stream.try_clone().unwrap();
        let runtime_shutdown = runtime_stream.try_clone().unwrap();
        let shared_writer = SharedWriter::new(runtime_stream);
        let demux = Arc::new(AnswerDemux::new(None));
        let fetcher = Arc::new(IpcObjectFetcher::new(
            shared_writer.frame_sink(),
            Arc::clone(&demux),
            Arc::new(AtomicU64::new(1)),
        ));

        let reader_demux = Arc::clone(&demux);
        let reader_thread = std::thread::spawn(move || {
            while let Ok(Some(raw)) = read_frame(&mut runtime_reader) {
                if let Ok(val) = serde_json::from_slice::<Value>(&raw)
                    && val.get("event").and_then(Value::as_str) == Some("answer")
                    && let Ok(ans) = serde_json::from_value::<Answer>(val)
                {
                    reader_demux.deliver(ans);
                }
            }
            reader_demux.close();
        });

        let ref_need_count = Arc::new(AtomicUsize::new(0));
        let tok_need_count = Arc::new(AtomicUsize::new(0));
        let engine_ref_count = Arc::clone(&ref_need_count);
        let engine_tok_count = Arc::clone(&tok_need_count);
        let engine_store = store.clone();
        let expected_manifest = header_ref.sha256.clone();
        let c0_bytes = ref_chunk0.clone();
        let c1_bytes = ref_chunk1.clone();
        let t_bytes = tok_json.clone();

        let engine_thread = std::thread::spawn(move || {
            while let Ok(Some(raw)) = read_frame(&mut engine_stream) {
                let val: Value = serde_json::from_slice(&raw).unwrap();
                assert_eq!(val["event"], "request");
                let seq = val["seq"].as_u64().unwrap();
                let Request::ModelNeed(need) = Request::decode(val).unwrap() else {
                    panic!("expected Request::ModelNeed");
                };
                assert_eq!(need.manifest, expected_manifest);
                // Small delay so all 8 parallel worker threads pile onto the single-flight entry.
                std::thread::sleep(Duration::from_millis(25));
                match need.components.as_slice() {
                    [c] if c == "transformer_ref" => {
                        engine_ref_count.fetch_add(1, Ordering::SeqCst);
                        engine_store.put_bytes(&c0_bytes).unwrap();
                        engine_store.put_bytes(&c1_bytes).unwrap();
                        write_frame(&mut engine_stream, &Answer::ok(seq)).unwrap();
                    }
                    [c] if c == "tokenizer" => {
                        engine_tok_count.fetch_add(1, Ordering::SeqCst);
                        engine_store.put_bytes(&t_bytes).unwrap();
                        write_frame(&mut engine_stream, &Answer::ok(seq)).unwrap();
                    }
                    other => panic!("unexpected ModelNeed components: {other:?}"),
                }
            }
        });

        let ck = Arc::new(
            store
                .checkpoint(&header_ref)
                .unwrap()
                .with_fetcher(Arc::clone(&fetcher) as Arc<dyn ObjectFetcher>),
        );

        // Spawn 8 concurrent threads simultaneously reading both missing chunks of
        // `transformer_ref` + the missing `tokenizer/tokenizer.json` asset!
        let barrier = Arc::new(std::sync::Barrier::new(8));
        let mut workers = Vec::new();
        for tid in 0..8 {
            let ck = Arc::clone(&ck);
            let barrier = Arc::clone(&barrier);
            let exp0 = ref_chunk0.clone();
            let exp1 = ref_chunk1.clone();
            let exp_tok = tok_json.clone();
            workers.push(std::thread::spawn(move || {
                barrier.wait();
                if tid % 2 == 0 {
                    assert_eq!(ck.read("transformer_ref", "block.0.weight").unwrap(), exp0);
                } else {
                    assert_eq!(ck.read("transformer_ref", "block.1.weight").unwrap(), exp1);
                }
                assert_eq!(ck.asset("tokenizer", "tokenizer.json").unwrap(), exp_tok);
            }));
        }
        for w in workers {
            w.join().unwrap();
        }

        // Exactly ONE IPC roundtrip per missing component despite 8 concurrent threads!
        assert_eq!(ref_need_count.load(Ordering::SeqCst), 1);
        assert_eq!(tok_need_count.load(Ordering::SeqCst), 1);

        // Shut down streams cleanly and verify reader + engine threads exit with zero hang.
        let _ = runtime_shutdown.shutdown(std::net::Shutdown::Both);
        drop(runtime_shutdown);
        drop(ck);
        drop(fetcher);
        drop(shared_writer);
        engine_thread.join().unwrap();
        reader_thread.join().unwrap();
    }

    #[test]
    fn ipc_read_through_unblocks_immediately_on_eof_and_propagates_refusal() {
        let (mut engine_stream, runtime_stream) = platform::ipc::pair().unwrap();
        let mut runtime_reader = runtime_stream.try_clone().unwrap();
        let runtime_shutdown = runtime_stream.try_clone().unwrap();
        let shared_writer = SharedWriter::new(runtime_stream);
        let demux = Arc::new(AnswerDemux::new(None));
        let fetcher = Arc::new(IpcObjectFetcher::new(
            shared_writer.frame_sink(),
            Arc::clone(&demux),
            Arc::new(AtomicU64::new(1)),
        ));

        let reader_demux = Arc::clone(&demux);
        let reader_thread = std::thread::spawn(move || {
            while let Ok(Some(raw)) = read_frame(&mut runtime_reader) {
                if let Ok(val) = serde_json::from_slice::<Value>(&raw)
                    && val.get("event").and_then(Value::as_str) == Some("answer")
                    && let Ok(ans) = serde_json::from_value::<Answer>(val)
                {
                    reader_demux.deliver(ans);
                }
            }
            reader_demux.close();
        });

        let engine_thread = std::thread::spawn(move || {
            // 1st request: refuse with `model_fetch_failed`.
            let raw = read_frame(&mut engine_stream).unwrap().unwrap();
            let val: Value = serde_json::from_slice(&raw).unwrap();
            let seq = val["seq"].as_u64().unwrap();
            write_frame(
                &mut engine_stream,
                &Answer::refused(seq, "model_fetch_failed", "hub 503"),
            )
            .unwrap();

            // 2nd request: answer with `Answer::unavailable(seq)` (`capability_unavailable`).
            let raw = read_frame(&mut engine_stream).unwrap().unwrap();
            let val: Value = serde_json::from_slice(&raw).unwrap();
            let seq = val["seq"].as_u64().unwrap();
            write_frame(&mut engine_stream, &Answer::unavailable(seq)).unwrap();

            // 3rd request: drop socket immediately (EOF) without answering.
            let _ = read_frame(&mut engine_stream).unwrap().unwrap();
            drop(engine_stream);
        });

        let err1 = fetcher
            .ensure_component("deadbeef", Some("transformer_ref"), "obj1")
            .unwrap_err();
        assert!(
            err1.to_string().contains("model_fetch_failed: hub 503"),
            "unexpected error: {err1}"
        );

        let err_unavail = fetcher
            .ensure_component("deadbeef", Some("transformer_ref"), "obj_unavail")
            .unwrap_err();
        assert!(
            matches!(err_unavail, StoreError::Absent(ref sha) if sha == "obj_unavail"),
            "Answer::unavailable must map cleanly to StoreError::Absent, got: {err_unavail:?}"
        );

        let err2 = fetcher
            .ensure_component("deadbeef", Some("transformer_ref"), "obj2")
            .unwrap_err();
        assert!(
            err2.to_string().contains("IPC closed"),
            "expected immediate EOF error, got: {err2}"
        );

        let _ = runtime_shutdown.shutdown(std::net::Shutdown::Both);
        drop(runtime_shutdown);
        drop(fetcher);
        drop(shared_writer);
        engine_thread.join().unwrap();
        reader_thread.join().unwrap();
    }

    #[test]
    fn cr358_ipc_model_need_unblocks_immediately_on_cancel_flag() {
        let (mut engine_stream, runtime_stream) = platform::ipc::pair().unwrap();
        let mut runtime_reader = runtime_stream.try_clone().unwrap();
        let runtime_shutdown = runtime_stream.try_clone().unwrap();
        let shared_writer = SharedWriter::new(runtime_stream);
        let demux = Arc::new(AnswerDemux::new(None));
        let swappable = Arc::new(SwappableObjectFetcher::new());
        let fetcher = Arc::new(IpcObjectFetcher::with_cancel_slot(
            shared_writer.frame_sink(),
            Arc::clone(&demux),
            Arc::new(AtomicU64::new(1)),
            swappable.cancel_slot(),
        ));
        let _guard = swappable.scoped(Arc::clone(&fetcher) as Arc<dyn ObjectFetcher>);

        let reader_demux = Arc::clone(&demux);
        let reader_thread = std::thread::spawn(move || {
            while let Ok(Some(raw)) = read_frame(&mut runtime_reader) {
                if let Ok(val) = serde_json::from_slice::<Value>(&raw)
                    && val.get("event").and_then(Value::as_str) == Some("answer")
                    && let Ok(ans) = serde_json::from_value::<Answer>(val)
                {
                    reader_demux.deliver(ans);
                }
            }
            reader_demux.close();
        });

        // Engine reads the request and intentionally never answers (simulating a stalled fetch).
        let (got_req_tx, got_req_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let engine_thread = std::thread::spawn(move || {
            let raw = read_frame(&mut engine_stream).unwrap().unwrap();
            let _val: Value = serde_json::from_slice(&raw).unwrap();
            let _ = got_req_tx.send(());
            let _ = release_rx.recv();
            drop(engine_stream);
        });

        let cancel_flag = Arc::new(AtomicBool::new(false));
        let _cancel_guard = swappable.scoped_cancel(Arc::clone(&cancel_flag));

        let swappable_bg = Arc::clone(&swappable);
        let started = std::time::Instant::now();
        let waiter = std::thread::spawn(move || {
            swappable_bg.ensure_component("deadbeef", Some("transformer"), "obj_slow")
        });

        got_req_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        let cancel_at = std::time::Instant::now();
        cancel_flag.store(true, Ordering::Release);
        let err = waiter.join().unwrap().unwrap_err();
        let elapsed_after_cancel = cancel_at.elapsed();

        assert!(
            err.to_string().contains("cancelled"),
            "expected cancelled error, got: {err}"
        );
        assert!(
            elapsed_after_cancel < Duration::from_millis(500),
            "model_need waiter must unblock promptly on cancel, took {elapsed_after_cancel:?} (total {:?})",
            started.elapsed()
        );

        let _ = release_tx.send(());
        let _ = runtime_shutdown.shutdown(std::net::Shutdown::Both);
        drop(runtime_shutdown);
        drop(_cancel_guard);
        drop(_guard);
        drop(fetcher);
        drop(shared_writer);
        engine_thread.join().unwrap();
        reader_thread.join().unwrap();
    }

    #[test]
    fn ipc_ensure_selection_and_repo_files_emit_filtered_model_need_frames() {
        let (mut engine_stream, runtime_stream) = platform::ipc::pair().unwrap();
        let mut runtime_reader = runtime_stream.try_clone().unwrap();
        let runtime_shutdown = runtime_stream.try_clone().unwrap();
        let shared_writer = SharedWriter::new(runtime_stream);
        let demux = Arc::new(AnswerDemux::new(None));
        let swappable = Arc::new(SwappableObjectFetcher::new());
        let fetcher = Arc::new(IpcObjectFetcher::new(
            shared_writer.frame_sink(),
            Arc::clone(&demux),
            Arc::new(AtomicU64::new(1)),
        ));
        let _guard = swappable.scoped(Arc::clone(&fetcher) as Arc<dyn ObjectFetcher>);

        let reader_demux = Arc::clone(&demux);
        let reader_thread = std::thread::spawn(move || {
            while let Ok(Some(raw)) = read_frame(&mut runtime_reader) {
                if let Ok(val) = serde_json::from_slice::<Value>(&raw)
                    && val.get("event").and_then(Value::as_str) == Some("answer")
                    && let Ok(ans) = serde_json::from_value::<Answer>(val)
                {
                    reader_demux.deliver(ans);
                }
            }
            reader_demux.close();
        });

        let seen = Arc::new(Mutex::new(Vec::<executor_api::ModelNeed>::new()));
        let seen_bg = Arc::clone(&seen);
        let engine_thread = std::thread::spawn(move || {
            while let Ok(Some(raw)) = read_frame(&mut engine_stream) {
                let val: Value = serde_json::from_slice(&raw).unwrap();
                let seq = val["seq"].as_u64().unwrap();
                let Request::ModelNeed(need) = Request::decode(val).unwrap() else {
                    panic!("expected Request::ModelNeed");
                };
                seen_bg.lock().unwrap().push(need);
                write_frame(&mut engine_stream, &Answer::ok(seq)).unwrap();
            }
        });

        swappable
            .ensure_selection(
                "deadbeef",
                &[
                    Selection::ComponentFilter {
                        component: "transformer".into(),
                        include: None,
                        exclude: vec![
                            "transformer_blocks.*.adaln_proj.*".into(),
                            "time_embedder.*".into(),
                        ],
                        include_assets: true,
                    },
                    Selection::RepoFiles {
                        paths: vec![
                            "tables/index.json".into(),
                            "tables/adaln_fl2va.safetensors".into(),
                        ],
                    },
                ],
            )
            .unwrap();
        swappable
            .ensure_repo_files("deadbeef", &["tables/index.json".into()])
            .unwrap();

        let _ = runtime_shutdown.shutdown(std::net::Shutdown::Both);
        drop(runtime_shutdown);
        drop(_guard);
        drop(fetcher);
        drop(shared_writer);
        engine_thread.join().unwrap();
        reader_thread.join().unwrap();

        let captured = seen.lock().unwrap();
        assert_eq!(captured.len(), 2);
        assert_eq!(captured[0].components, vec!["transformer"]);
        assert_eq!(
            captured[0].exclude_tensors,
            vec!["transformer_blocks.*.adaln_proj.*", "time_embedder.*"]
        );
        assert_eq!(
            captured[0].repo_files,
            vec!["tables/adaln_fl2va.safetensors", "tables/index.json"]
        );
        assert!(captured[1].components.is_empty());
        assert_eq!(captured[1].repo_files, vec!["tables/index.json"]);
    }
}

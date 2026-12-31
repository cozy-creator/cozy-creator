//! Deadlock-free, single-flight coalesced `Request::ModelNeed` IPC bridge for TensorFS
//! `ResidencyPolicy::ReadThrough` (`cozy-creator#4351`).
//!
//! Parallel weight-loading threads (e.g. rayon) that hit `Error::Absent` on different chunks of
//! the same unprefetched component coalesce behind a single in-flight `ModelNeed` IPC roundtrip
//! to `engine`. Frame writes share one `Mutex<W>` with main-thread progress frames, and incoming
//! `Answer` frames are demuxed by `seq` from the dedicated IPC reader thread.

use std::collections::BTreeMap;
use std::io::{self, Write};
use std::ops::Deref;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock, mpsc};

use executor_api::{Answer, write_frame};
use platform::shm::SharedSlabRo;
use serde_json::{Value, json};
use tensorfs::store::{Error as StoreError, ObjectFetcher, Result as StoreResult};

/// Frame-level writer sink shared between the main command loop and `IpcObjectFetcher`.
pub(crate) trait FrameSink: Send + Sync {
    fn send_frame(&self, value: &Value) -> io::Result<()>;
    /// Sends a frame and, before any other, the shared memory it announces.
    fn send_frame_with_slab(&self, _value: &Value, _slab: &SharedSlabRo) -> io::Result<()> {
        Err(io::Error::new(io::ErrorKind::Unsupported, "this stream carries no shared memory"))
    }
    /// Write pre-framed length-prefixed wire bytes atomically under the shared stream lock.
    fn write_raw_framed(&self, bytes: &[u8]) -> io::Result<()> {
        if bytes.len() >= 4 {
            let val: Value = serde_json::from_slice(&bytes[4..])
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
            self.send_frame(&val)
        } else {
            Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "truncated frame bytes",
            ))
        }
    }
}

/// Marks each request sent through it as `request_id`'s, whose callbacks in the engine answer it.
struct RequestSink {
    sink: Arc<dyn FrameSink>,
    request_id: String,
}

impl FrameSink for RequestSink {
    fn send_frame(&self, value: &Value) -> io::Result<()> {
        let mut value = value.clone();
        value["request_id"] = json!(self.request_id);
        self.sink.send_frame(&value)
    }
}

pub(crate) fn sink_of_request(sink: &Arc<dyn FrameSink>, request_id: &str) -> Arc<dyn FrameSink> {
    Arc::new(RequestSink { sink: Arc::clone(sink), request_id: request_id.to_owned() })
}

/// `Write + Send` adapter backed by an [`Arc<dyn FrameSink>`] for concurrent LLM invoke threads
/// writing complete length-prefixed `executor_api::write_frame` packets atomically over one
/// shared IPC socket.
pub(crate) struct FrameSinkWriter(pub(crate) Arc<dyn FrameSink>);

impl Write for FrameSinkWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.write_raw_framed(buf)?;
        Ok(buf.len())
    }

    fn write_all(&mut self, buf: &[u8]) -> io::Result<()> {
        self.0.write_raw_framed(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Thread-safe shared IPC stream writer ensuring progress frames, child-call requests, and
/// concurrent read-through `ModelNeed` requests never interleave bytes on the wire.
pub(crate) struct SharedWriter<W> {
    inner: Arc<Mutex<W>>,
    send_slab: Option<SendSlab<W>>,
}

/// Sends shared memory over a stream that can carry it (`platform::shm::send_slab_fd`).
pub(crate) type SendSlab<W> = fn(&W, &SharedSlabRo) -> io::Result<()>;

impl<W> Clone for SharedWriter<W> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
            send_slab: self.send_slab,
        }
    }
}

impl<W: Write + Send + 'static> SharedWriter<W> {
    pub(crate) fn new(writer: W) -> Self {
        Self {
            inner: Arc::new(Mutex::new(writer)),
            send_slab: None,
        }
    }

    pub(crate) fn with_slabs(mut self, send_slab: Option<SendSlab<W>>) -> Self {
        self.send_slab = send_slab;
        self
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

    fn send_frame_with_slab(&self, value: &Value, slab: &SharedSlabRo) -> io::Result<()> {
        let send_slab = self.send_slab.ok_or_else(|| io::Error::new(io::ErrorKind::Unsupported, "this stream carries no shared memory"))?;
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        write_frame(&mut *guard, value)?;
        guard.flush()?;
        send_slab(&guard, slab)
    }

    fn write_raw_framed(&self, bytes: &[u8]) -> io::Result<()> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.write_all(bytes)?;
        guard.flush()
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

/// Wire `Answer` paired with any read-only `SharedSlabRo` (`memfd`/shm) slabs received
/// immediately after the frame over `SCM_RIGHTS` / `DuplicateHandle` (`cl-1495`).
pub(crate) struct DeliveredAnswer {
    pub answer: Answer,
    pub slabs: Vec<Arc<SharedSlabRo>>,
}

impl DeliveredAnswer {
    pub(crate) fn new(answer: Answer, slabs: Vec<Arc<SharedSlabRo>>) -> Self {
        Self { answer, slabs }
    }

    pub(crate) fn into_answer(self) -> Answer {
        self.answer
    }
}

impl From<Answer> for DeliveredAnswer {
    fn from(answer: Answer) -> Self {
        Self {
            answer,
            slabs: Vec::new(),
        }
    }
}

impl Deref for DeliveredAnswer {
    type Target = Answer;

    fn deref(&self) -> &Self::Target {
        &self.answer
    }
}

/// Routes incoming `{"event": "answer", "seq": N, ...}` frames (plus any attached `SCM_RIGHTS`
/// `SharedSlabRo` slabs) from the IPC reader thread to waiting callers by `seq` (keeping waiters
/// registered across intermediate `state == "progress" | "pending"` pushes for single-hop
/// `ChildCall` multiplexing, `cl-1495`), forwarding all other answers (e.g. `CheckpointItem`,
/// Wasm `call_builtin`) to the session's fallback channel.
pub(crate) struct AnswerDemux {
    waiters: Mutex<BTreeMap<u64, mpsc::Sender<DeliveredAnswer>>>,
    fallback: Mutex<Option<mpsc::Sender<DeliveredAnswer>>>,
    closed: AtomicBool,
}

impl AnswerDemux {
    pub(crate) fn new(fallback: Option<mpsc::Sender<DeliveredAnswer>>) -> Self {
        Self {
            waiters: Mutex::new(BTreeMap::new()),
            fallback: Mutex::new(fallback),
            closed: AtomicBool::new(false),
        }
    }

    pub(crate) fn register(&self, seq: u64) -> Option<mpsc::Receiver<DeliveredAnswer>> {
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

    /// Deliver one `Answer` frame (with optional `SCM_RIGHTS` shared-memory slabs) from the reader
    /// thread. Never blocks.
    ///
    /// Intermediate `state == "progress"` or `"pending"` frames leave the waiter registered under
    /// `answer.seq` so subsequent progress updates and the final completion push arrive on the
    /// same channel with zero polling round-trips (`cl-1495`).
    pub(crate) fn deliver(&self, delivered: impl Into<DeliveredAnswer>) {
        let delivered = delivered.into();
        let seq = delivered.answer.seq;
        let is_intermediate =
            delivered.answer.ok && matches!(delivered.answer.state.as_str(), "progress" | "pending");
        let targeted = {
            let mut waiters = self.waiters.lock().unwrap_or_else(|e| e.into_inner());
            if is_intermediate {
                waiters.get(&seq).cloned()
            } else {
                waiters.remove(&seq)
            }
        };
        if let Some(tx) = targeted {
            if tx.send(delivered).is_err() && is_intermediate {
                // Receiver dropped early; prune dead waiter so map never grows unboundedly.
                self.waiters
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&seq);
            }
            return;
        }
        let fallback = self
            .fallback
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(tx) = fallback {
            let _ = tx.send(delivered);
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
    Objects {
        checkpoint_id: String,
        objects: Vec<String>,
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
                    | FetchKey::Objects { checkpoint_id, .. } => checkpoint_id.clone(),
                },
                message: "model_need leader aborted unexpectedly".into(),
            }));
        }
    }
}

/// The invokes a session serves, oldest first, each with the flag that ends its waits (`cr-358`). There are several only while
/// calls of one loaded model run together; what that model reads on demand is then the oldest's.
pub(crate) type ServedRequests = Arc<RwLock<Vec<(String, Option<Arc<AtomicBool>>)>>>;

/// [`ObjectFetcher`] implementation that sends `Request::ModelNeed` over the parent IPC stream
/// and coalesces concurrent misses for the same `(checkpoint_id, component)` across threads.
///
/// Watches the served invoke's cancel flag (`cr-358`) so cancelling a run waiting on a large
/// on-demand fetch unblocks immediately instead of stalling the GPU lane behind `rx.recv()`.
pub(crate) struct IpcObjectFetcher {
    sink: Arc<dyn FrameSink>,
    demux: Arc<AnswerDemux>,
    request_seq: Arc<AtomicU64>,
    served: ServedRequests,
    in_flight: Mutex<BTreeMap<FetchKey, Arc<InFlight>>>,
}

impl IpcObjectFetcher {
    pub(crate) fn new(
        sink: Arc<dyn FrameSink>,
        demux: Arc<AnswerDemux>,
        request_seq: Arc<AtomicU64>,
    ) -> Self {
        Self::for_served(sink, demux, request_seq, ServedRequests::default())
    }

    pub(crate) fn for_served(
        sink: Arc<dyn FrameSink>,
        demux: Arc<AnswerDemux>,
        request_seq: Arc<AtomicU64>,
        served: ServedRequests,
    ) -> Self {
        Self {
            sink,
            demux,
            request_seq,
            served,
            in_flight: Mutex::new(BTreeMap::new()),
        }
    }

    #[inline]
    fn is_cancelled(&self) -> bool {
        self.served
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .first()
            .and_then(|(_, cancel)| cancel.as_ref())
            .is_some_and(|flag| flag.load(Ordering::Acquire))
    }

    fn run_rpc(
        &self,
        checkpoint_id: &str,
        components: &[String],
        object: &str,
        objects: &[String],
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
        if !objects.is_empty() {
            req["objects"] = json!(objects);
        }
        // Held until the request is out, so the call it names ends after it.
        let served = self.served.read().unwrap_or_else(|e| e.into_inner());
        if let Some((request_id, _)) = served.first() {
            req["request_id"] = json!(request_id);
        }
        let sent = self.sink.send_frame(&req);
        drop(served);
        if let Err(err) = sent {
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
                let missing = if !object.is_empty() {
                    object.to_owned()
                } else {
                    objects
                        .first()
                        .cloned()
                        .unwrap_or_else(|| checkpoint_id.to_owned())
                };
                Err(FetchError::Absent(missing))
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
            self.run_rpc(checkpoint_id, &comps, object, &[])
        })
    }

    fn ensure_objects(&self, checkpoint_id: &str, objects: &[String]) -> StoreResult<()> {
        if objects.is_empty() {
            return Ok(());
        }
        let mut sorted: Vec<String> = objects
            .iter()
            .filter(|o| !o.is_empty())
            .cloned()
            .collect();
        if sorted.is_empty() {
            return Ok(());
        }
        sorted.sort();
        sorted.dedup();
        let key = FetchKey::Objects {
            checkpoint_id: checkpoint_id.to_owned(),
            objects: sorted.clone(),
        };
        self.single_flight(checkpoint_id, key, || {
            self.run_rpc(checkpoint_id, &[], "", &sorted)
        })
    }
}

/// Indirection allowing long-lived `Checkpoint` handles stored inside `LoadedConstruction` to
/// route `ModelNeed` requests through the currently active IPC transport, while defaulting to
/// `StrictOffline` (`Error::Absent`) when no live split IPC session is active.
#[derive(Default)]
pub(crate) struct SwappableObjectFetcher {
    inner: RwLock<Option<Arc<dyn ObjectFetcher>>>,
    served: ServedRequests,
}

impl SwappableObjectFetcher {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// The invokes this session serves now, for [`IpcObjectFetcher::for_served`] (`cr-358`).
    pub(crate) fn served(&self) -> ServedRequests {
        Arc::clone(&self.served)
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

    /// Until the guard drops, what checkpoints read on demand is `request_id`'s, and `cancel` ends the wait for it (`cr-358`).
    pub(crate) fn serving(&self, request_id: &str, cancel: Option<Arc<AtomicBool>>) -> ServingGuard {
        self.served.write().unwrap_or_else(|e| e.into_inner()).push((request_id.to_owned(), cancel));
        ServingGuard { served: Arc::clone(&self.served), request_id: request_id.to_owned() }
    }
}

pub(crate) struct ServingGuard {
    served: ServedRequests,
    request_id: String,
}

impl Drop for ServingGuard {
    fn drop(&mut self) {
        let mut served = self.served.write().unwrap_or_else(|e| e.into_inner());
        if let Some(at) = served.iter().rposition(|(id, _)| *id == self.request_id) {
            served.remove(at);
        }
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

    fn ensure_objects(&self, checkpoint_id: &str, objects: &[String]) -> StoreResult<()> {
        let active = {
            let guard = self.inner.read().unwrap_or_else(|e| e.into_inner());
            guard.clone()
        };
        match active {
            Some(fetcher) => fetcher.ensure_objects(checkpoint_id, objects),
            None => Err(StoreError::Absent(
                objects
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
        let store = Store::shared(dir.path()).unwrap();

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
        let fetcher = Arc::new(IpcObjectFetcher::for_served(
            shared_writer.frame_sink(),
            Arc::clone(&demux),
            Arc::new(AtomicU64::new(1)),
            swappable.served(),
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
            let request: Value = serde_json::from_slice(&raw).unwrap();
            assert_eq!(request["request_id"], "job-1");
            let _ = got_req_tx.send(());
            let _ = release_rx.recv();
            drop(engine_stream);
        });

        let cancel_flag = Arc::new(AtomicBool::new(false));
        let _cancel_guard = swappable.serving("job-1", Some(Arc::clone(&cancel_flag)));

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
    fn a_read_is_sent_before_the_call_it_names_can_end() {
        struct EndsTheCallMeanwhile {
            serving: Mutex<Option<ServingGuard>>,
            sent: Mutex<Option<(Value, bool)>>,
        }
        impl FrameSink for EndsTheCallMeanwhile {
            fn send_frame(&self, value: &Value) -> io::Result<()> {
                let serving = self.serving.lock().unwrap().take();
                let (ended_tx, ended) = mpsc::channel();
                std::thread::spawn(move || {
                    drop(serving);
                    let _ = ended_tx.send(());
                });
                let ended_first = ended.recv_timeout(Duration::from_millis(200)).is_ok();
                *self.sent.lock().unwrap() = Some((value.clone(), ended_first));
                Err(io::ErrorKind::BrokenPipe.into())
            }
        }

        let swappable = SwappableObjectFetcher::new();
        let sink = Arc::new(EndsTheCallMeanwhile {
            serving: Mutex::new(Some(swappable.serving("job-1", None))),
            sent: Mutex::new(None),
        });
        let fetcher = IpcObjectFetcher::for_served(
            Arc::clone(&sink) as Arc<dyn FrameSink>,
            Arc::new(AnswerDemux::new(None)),
            Arc::new(AtomicU64::new(1)),
            swappable.served(),
        );
        fetcher.ensure_component("deadbeef", Some("transformer"), "obj").unwrap_err();

        let (request, ended_first) = sink.sent.lock().unwrap().take().unwrap();
        assert_eq!(request["request_id"], "job-1");
        assert!(!ended_first, "the call ended while its read was being sent");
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
            .ensure_objects(
                "deadbeef",
                &["2222".into(), "1111".into(), "2222".into()],
            )
            .unwrap();
        swappable
            .ensure_objects("deadbeef", &["3333".into()])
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
        assert!(captured[0].components.is_empty());
        assert_eq!(captured[0].objects, vec!["1111", "2222"]);
        assert!(captured[1].components.is_empty());
        assert_eq!(captured[1].objects, vec!["3333"]);
    }
}

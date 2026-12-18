//! Deadlock-free, single-flight coalesced `Request::ModelNeed` IPC bridge for TensorFS
//! `ResidencyPolicy::ReadThrough` inside `cozy-llama` (`cozy-creator#4351`).

use std::collections::BTreeMap;
use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock, mpsc};

use executor_api::{Answer, write_frame};
use serde_json::{Value, json};
use tensorfs::store::{Error as StoreError, ObjectFetcher, Result as StoreResult};

pub(crate) trait FrameSink: Send + Sync {
    fn send_frame(&self, value: &Value) -> io::Result<()>;
}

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

pub(crate) struct AnswerDemux {
    waiters: Mutex<BTreeMap<u64, mpsc::Sender<Answer>>>,
    closed: AtomicBool,
}

impl AnswerDemux {
    pub(crate) fn new() -> Self {
        Self {
            waiters: Mutex::new(BTreeMap::new()),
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

    pub(crate) fn deliver(&self, answer: Answer) {
        if let Some(tx) = self
            .waiters
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&answer.seq)
        {
            let _ = tx.send(answer);
        }
    }

    pub(crate) fn close(&self) {
        self.closed.store(true, Ordering::Release);
        self.waiters
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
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

    fn wait(&self) -> std::result::Result<(), FetchError> {
        let mut guard = self.result.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(res) = guard.as_ref() {
                return res.clone();
            }
            guard = self.ready.wait(guard).unwrap_or_else(|e| e.into_inner());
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

pub(crate) struct IpcObjectFetcher {
    sink: Arc<dyn FrameSink>,
    demux: Arc<AnswerDemux>,
    request_seq: AtomicU64,
    in_flight: Mutex<BTreeMap<FetchKey, Arc<InFlight>>>,
}

impl IpcObjectFetcher {
    pub(crate) fn new(sink: Arc<dyn FrameSink>, demux: Arc<AnswerDemux>) -> Self {
        Self {
            sink,
            demux,
            request_seq: AtomicU64::new(1),
            in_flight: Mutex::new(BTreeMap::new()),
        }
    }

    fn run_rpc(
        &self,
        checkpoint_id: &str,
        component: Option<&str>,
        object: &str,
        objects: &[String],
    ) -> std::result::Result<(), FetchError> {
        let seq = self.request_seq.fetch_add(1, Ordering::Relaxed);
        let Some(rx) = self.demux.register(seq) else {
            return Err(FetchError::Io {
                checkpoint_id: checkpoint_id.to_owned(),
                message: "parent IPC closed before model_need request".into(),
            });
        };
        let components: Vec<&str> = component.into_iter().filter(|c| !c.is_empty()).collect();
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
        if let Err(err) = self.sink.send_frame(&req) {
            self.demux.cancel_waiter(seq);
            return Err(FetchError::Io {
                checkpoint_id: checkpoint_id.to_owned(),
                message: format!("failed to send model_need IPC frame: {err}"),
            });
        }
        let answer = rx.recv().map_err(|_| FetchError::Io {
            checkpoint_id: checkpoint_id.to_owned(),
            message: "parent IPC closed while awaiting model_need answer".into(),
        })?;
        if answer.ok {
            return Ok(());
        }
        match answer.code.as_str() {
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
        key: FetchKey,
        run: impl FnOnce() -> std::result::Result<(), FetchError>,
    ) -> StoreResult<()> {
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
            return entry.wait().map_err(FetchError::into_store_error);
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
        self.single_flight(key, || self.run_rpc(checkpoint_id, component, object, &[]))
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
        self.single_flight(key, || self.run_rpc(checkpoint_id, None, "", &sorted))
    }
}

#[derive(Default)]
pub(crate) struct SwappableObjectFetcher {
    inner: RwLock<Option<Arc<dyn ObjectFetcher>>>,
}

impl SwappableObjectFetcher {
    pub(crate) fn new() -> Self {
        Self::default()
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

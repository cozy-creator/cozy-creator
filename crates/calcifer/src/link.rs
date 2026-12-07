//! One machine's API through `machine_client`: TLS that admits only the machine's
//! pinned leaf, every request carrying a fresh machine-scope Cozy-Cap signed by the key the
//! machine scopes its runs to. Control and SSE share one HTTP/2 connection; inputs upload as
//! ranged PUTs side by side on HTTP/1.1 lanes of their own.
use std::{
    path::Path,
    pin::Pin,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};

use api::{ids::Digest, machine as v1};
use ed25519_dalek::SigningKey;
use futures_util::{Stream, StreamExt as _, TryStreamExt as _};
use tokio::io::{AsyncReadExt as _, AsyncSeekExt as _};

use crate::{
    lanes::{self, Leg, Ranged},
    machine_client::{Auth, Bulk, Error, Machine},
    store,
};

/// A machine's bulk lanes, each its own HTTP/1.1 connections: output reads use them all, an
/// upload `UPLOAD_LANES` of them.
pub(crate) const LANES: usize = 8;
/// Parts of a run's upload in flight side by side, each on its own connection.
pub(crate) const UPLOAD_LANES: usize = 4;
/// The most one part of a run's upload carries.
pub(crate) const PART: u64 = 64 << 20;
/// What an upload reads from its file at a time.
const FRAME: usize = 64 << 10;

#[derive(Clone, Debug, thiserror::Error)]
pub(crate) enum LinkError {
    /// The machine answered that it has no record of the run (`run_not_found`).
    #[error("the machine has no record of the run")]
    NoRun,
    #[error("the machine has no such run")]
    NotFound,
    /// A refusal the same request cannot change: the machine will not take it.
    #[error("the machine refused it ({code}): {message}")]
    Refused { code: String, message: String, remedy: Option<String>, next: Vec<String> },
    /// The machine released itself (a rental's idle end): it is gone.
    #[error("the machine released itself: {0}")]
    Released(String),
    /// The machine does not admit the key (yet).
    #[error("the machine does not admit this key: {0}")]
    Unauthorized(String),
    /// No connection to it could be made: refused, reset or timed out while connecting, or TLS
    /// that failed. Try again.
    #[error("{0}")]
    Unreachable(String),
    /// Connected, but its answer broke off or was not one (a stream that ended, a 5xx): a busy
    /// machine, not an unreachable one. Ask again.
    #[error("{0}")]
    Unanswered(String),
    /// It answered with an internal failure of its own: its bug, not its being busy.
    #[error("{code}: {message}")]
    Broken { code: String, message: String },
}

impl From<Error> for LinkError {
    fn from(e: Error) -> Self {
        match e {
            Error::Refused { status: 404, error } if error.code == "run_not_found" => LinkError::NoRun,
            Error::Refused { status: 404, .. } => LinkError::NotFound,
            Error::Refused { error, .. } if error.code == "machine_released" => {
                LinkError::Released(error.into_message())
            }
            // The key is admitted: authorizing it again changes nothing.
            Error::Refused { status: 401, error } if error.code == "machine_clock" => {
                let error = error.into_inner();
                LinkError::Refused {
                    code: error.code,
                    message: error.message,
                    remedy: error.remedy,
                    next: error.next,
                }
            }
            Error::Refused { status: 401, error } => LinkError::Unauthorized(error.into_message()),
            Error::Refused { status, error } if status < 500 => {
                let error = error.into_inner();
                LinkError::Refused {
                    code: error.code,
                    message: error.message,
                    remedy: error.remedy,
                    next: error.next,
                }
            }
            Error::Refused { error, .. } if error.kind == api::error::Kind::Internal => {
                let error = error.into_inner();
                LinkError::Broken { code: error.code, message: error.message }
            }
            Error::Refused { error, .. } => {
                LinkError::Unanswered(format!("{}: {}", error.code, error.message))
            }
            Error::Unreachable(message) => LinkError::Unreachable(message),
            Error::Transport(message) | Error::Answer(message) => LinkError::Unanswered(message),
        }
    }
}

/// What a machine streams: a run's events after its cursor, or its Status frames.
pub(crate) type Live<T> = Pin<Box<dyn Stream<Item = Result<T, LinkError>> + Send>>;

#[derive(Clone)]
pub(crate) struct Link {
    machine: Machine,
    /// The bulk lanes, kept across transfers: a project's many small files reuse connections.
    lanes: Arc<Mutex<Vec<Option<Bulk>>>>,
}

impl Link {
    /// The machine at `endpoint`, connected on first use and again whenever it breaks.
    pub(crate) fn new(endpoint: &store::Endpoint, key: SigningKey) -> Result<Self, LinkError> {
        let auth = Auth::Key {
            key: Arc::new(key),
            worker: endpoint.worker_id.clone(),
        };
        Ok(Self {
            machine: Machine::new(&endpoint.address, endpoint.pin, auth)?,
            lanes: Arc::new(Mutex::new(vec![None; LANES])),
        })
    }

    pub(crate) fn with_private(&self, scope: crate::private_io::Scope) -> Self {
        Self { machine: self.machine.with_private(scope), lanes: Arc::new(Mutex::new(vec![None; LANES])) }
    }

    pub(crate) fn worker(&self) -> String { self.machine.identity() }

    pub(crate) async fn probe_private(&self) -> Result<(), LinkError> {
        self.machine.probe_private().await.map_err(LinkError::from)
    }

    pub(crate) async fn project_gone(&self, id: &str) -> Result<(), LinkError> {
        self.machine.project_gone(id).await.map_err(LinkError::from)
    }

    pub(crate) async fn project_gone_at(&self, view: &std::path::Path) -> Result<(), LinkError> {
        self.machine.project_gone_at(view).await.map_err(LinkError::from)
    }

    pub(crate) async fn close_private(&self) -> Result<(), LinkError> {
        self.machine.close_private().await.map_err(LinkError::from)
    }

    /// Bulk lane `i`, connected again when `fresh`.
    pub(crate) fn lane(&self, i: usize, fresh: bool) -> Option<Bulk> {
        let mut lanes = self.lanes.lock().unwrap_or_else(|e| e.into_inner());
        if fresh || lanes[i].is_none() {
            lanes[i] = self.machine.bulk().ok();
        }
        lanes[i].clone()
    }

    /// Sends `runs` as one admission (`POST /v1/runs/batch`; one run is a batch of one), with `objects` they read: each one's
    /// state, the machine's acceptance, in their order. The same id and spec again answer the run as it is; another spec is
    /// `run_id_conflict`. The answer goes on with the events of run `follow` from its start, as `events(follow, 0)` reads them
    /// (cl-1172): one round trip admits and follows it. None for the events from a machine that answers the batch alone.
    pub(crate) async fn admit(
        &self,
        runs: Vec<(store::Sent, v1::RunSpec)>,
        follow: &store::Sent,
        objects: Vec<v1::CarriedObject>,
    ) -> Result<(Vec<Result<v1::RunState, LinkError>>, Option<Live<v1::RunEvent>>), LinkError> {
        let runs = runs.into_iter().map(|(id, spec)| v1::RunRequest { id: id.as_str().to_owned(), spec }).collect();
        let batch = v1::RunBatch { runs, follow: follow.as_str().to_owned(), objects };
        let (answers, events) = self.machine.submit_batch(&batch).await?;
        let events: Option<Live<v1::RunEvent>> = events.map(|events| Box::pin(events.map_err(LinkError::from)) as Live<v1::RunEvent>);
        Ok((answers.into_iter().map(|answer| answer.map_err(LinkError::from)).collect(), events))
    }

    /// Sends an update (`POST /v1/runs`): what every TensorD takes, as it reaches a machine on another minor (`Machines::current`).
    pub(crate) async fn update(&self, id: store::Sent, spec: v1::RunSpec) -> Result<v1::RunState, LinkError> {
        Ok(self.machine.submit(&v1::RunRequest { id: id.as_str().to_owned(), spec }).await?)
    }

    /// The run's log after `after`: its state first, then its events until its outcome. Closing
    /// it never cancels.
    pub(crate) async fn events(&self, id: &store::Sent, after: u64) -> Result<Live<v1::RunEvent>, LinkError> {
        Ok(Box::pin(self.machine.events(id.as_str(), after).await?.map_err(LinkError::from)))
    }

    /// This key's upcoming jobs there, nearest first (cl-967).
    pub(crate) async fn upcoming(&self, list: &v1::Upcoming) -> Result<(), LinkError> {
        Ok(self.machine.upcoming(list).await?)
    }

    /// What this key expects demand for there with no job yet (cl-967).
    pub(crate) async fn prepare(&self, list: &v1::Prepare) -> Result<(), LinkError> {
        Ok(self.machine.prepare(list).await?)
    }

    /// The runs this key reads, newest first, before the run numbered `before` (0: the newest).
    pub(crate) async fn runs(&self, before: u64, limit: u32) -> Result<v1::RunList, LinkError> {
        Ok(self.machine.runs(before, limit).await?)
    }

    /// Attaches to the run: its state, and its events after `after`. `NoRun` when the machine
    /// never received it.
    pub(crate) async fn attach(
        &self,
        id: &store::Sent,
        after: u64,
    ) -> Result<(v1::RunState, Live<v1::RunEvent>), LinkError> {
        let mut events = self.events(id, after).await?;
        match events.next().await {
            Some(Ok(v1::RunEvent {
                event: v1::Event::State(state),
                ..
            })) => Ok((state, events)),
            Some(Err(e)) => Err(e),
            _ => Err(LinkError::Unanswered(
                "the machine's stream did not open with the run's state".into(),
            )),
        }
    }

    /// The machine's whole picture now.
    pub(crate) async fn status(&self) -> Result<v1::StatusFrame, LinkError> {
        Ok(self.machine.status().await?)
    }

    /// The machine's picture, then again whenever it changes.
    pub(crate) async fn watch(&self) -> Result<Live<v1::StatusFrame>, LinkError> {
        Ok(Box::pin(self.machine.watch().await?.map_err(LinkError::from)))
    }

    /// Starts a rental's idle clock over; answers the picture with its new deadline.
    pub(crate) async fn keepalive(&self) -> Result<v1::StatusFrame, LinkError> {
        Ok(self.machine.keepalive().await?)
    }

    pub(crate) async fn remove_model(&self, asked: &v1::RemoveModel) -> Result<v1::RemovedModel, LinkError> {
        Ok(self.machine.remove_model(asked).await?)
    }

    /// The identity frame the machine at `address` gives anyone who reaches it: its worker id,
    /// boot and version.
    pub(crate) async fn identity(address: &str, pin: [u8; 32]) -> Result<v1::StatusFrame, LinkError> {
        Ok(Machine::new(address, pin, Auth::None)?.status().await?)
    }

    /// The newest `lines` whole lines (0: all) of a log the machine keeps.
    pub(crate) async fn read_log(&self, log: &str, lines: u64, since_ms: Option<i64>) -> Result<Vec<u8>, LinkError> {
        Ok(self.machine.log(log, lines, since_ms).await?.to_vec())
    }

    /// A log's lines as `read_log` reads them, or those after `after` (a batch's place), then
    /// each batch as the machine appends it.
    pub(crate) async fn follow_log(
        &self,
        log: &str,
        lines: u64,
        after: Option<&str>,
    ) -> Result<Live<v1::LogLines>, LinkError> {
        let lines = self.machine.follow_log(log, lines, after).await?;
        Ok(Box::pin(lines.map_err(LinkError::from)))
    }

    /// Its GPUs' readings, once a second while followed (cl-1100).
    pub(crate) async fn follow_gpus(&self) -> Result<Live<v1::GpuUse>, LinkError> {
        let readings = self.machine.follow_gpus().await?;
        Ok(Box::pin(readings.map_err(LinkError::from)))
    }

    /// The run's newest preview; none while it has none. Asking keeps the machine making them.
    pub(crate) async fn preview(&self, id: &store::Sent) -> Result<Option<crate::machine_client::Preview>, LinkError> {
        Ok(self.machine.preview(id.as_str()).await?)
    }

    /// Asks the machine to cancel the run. A machine that never received it records it canceled,
    /// so a late send of it is answered with that.
    pub(crate) async fn cancel(&self, id: &store::Sent) -> Result<v1::RunState, LinkError> {
        Ok(self.machine.cancel(id.as_str()).await?)
    }

    /// How many bytes of the object the machine holds for this signer.
    pub(crate) async fn held(&self, digest: &Digest, length: u64) -> Result<u64, LinkError> {
        let held = self.machine.held(&digest.to_string()).await?;
        Ok(v1::held_bytes(&held).min(length))
    }

    /// What the machine holds of each of `digests`, asked in one round trip.
    pub(crate) async fn held_many(&self, digests: &[Digest]) -> Result<Vec<v1::Ranges>, LinkError> {
        let names: Vec<String> = digests.iter().map(Digest::to_string).collect();
        let held = self.machine.held_many(&names).await?;
        if held.len() != names.len() || held.iter().zip(&names).any(|(h, n)| h.digest != *n) {
            let other = "the machine answered for other objects than asked";
            return Err(LinkError::Unanswered(other.into()));
        }
        Ok(held.into_iter().map(|h| h.ranges).collect())
    }

    /// Lands `objects` (each its digest, length and the file it is), whole, in one request (`PUT /v1/objects`, cl-1123): what the
    /// machine holds of each after, in their order. One round trip for a tree of small files, where `write` takes a few each.
    pub(crate) async fn write_many(&self, objects: Vec<(Digest, u64, std::path::PathBuf)>) -> Result<Vec<v1::Ranges>, LinkError> {
        let lane = self.lane(0, false).ok_or_else(|| LinkError::Unreachable("no connection to the machine".into()))?;
        let names: Vec<String> = objects.iter().map(|(digest, ..)| digest.to_string()).collect();
        let framed: Vec<(Vec<u8>, u64, std::path::PathBuf)> = (objects.into_iter())
            .map(|(digest, length, path)| {
                let mut line = serde_json::to_vec(&v1::ObjectHeader { digest: digest.to_string(), length }).unwrap_or_default();
                line.push(b'\n');
                (line, length, path)
            })
            .collect();
        let total: u64 = framed.iter().map(|(line, length, _)| line.len() as u64 + length).sum();
        let body = futures_util::stream::iter(framed).then(|(line, length, path)| async move {
            let data = tokio::fs::read(&path).await?;
            if data.len() as u64 != length {
                return Err(std::io::Error::other(format!("{} changed: {} bytes, not {length}", path.display(), data.len())));
            }
            Ok::<_, std::io::Error>(bytes::Bytes::from([line, data].concat()))
        });
        let held = lane.put_objects(total, reqwest::Body::wrap_stream(body)).await?;
        if held.len() != names.len() || held.iter().zip(&names).any(|(h, n)| h.digest != *n) {
            return Err(LinkError::Unanswered("the machine answered for other objects than sent".into()));
        }
        Ok(held.into_iter().map(|h| h.ranges).collect())
    }

    /// Uploads the object at `path`: what the machine does not hold yet (`held`, as it last
    /// said), in parts of at most `most` bytes, `flights` of them side by side. `progress` hears what the machine holds as its
    /// stream says it lands, with the rate; an object the machine already holds is not written
    /// and `progress` hears nothing. A failed or stalled part resumes on a fresh connection; the
    /// upload gives up only when every lane has failed since a byte last moved, or a whole pass
    /// landed nothing.
    pub(crate) async fn write(
        &self,
        digest: &Digest,
        length: u64,
        path: &Path,
        mut held: v1::Ranges,
        (flights, most): (usize, u64),
        mut progress: impl FnMut(u64, Option<f64>),
    ) -> Result<(), LinkError> {
        let name = digest.to_string();
        // An empty object's ranges are empty whether the machine holds it or not, and it has no
        // parts: it goes as one empty PUT, which a machine that holds it answers at once.
        if length == 0 {
            let unreachable = || LinkError::Unreachable("no connection to the machine".into());
            let lane = self.lane(0, false).ok_or_else(unreachable)?;
            lane.put(&name, (0, 0, 0), Vec::new()).await?;
            progress(0, None);
            return Ok(());
        }
        if v1::held_bytes(&held) >= length {
            return Ok(());
        }
        let (from, started) = (v1::held_bytes(&held), Instant::now());
        let rate = |now: u64| {
            let seconds = started.elapsed().as_secs_f64().max(1e-3);
            Some(now.saturating_sub(from) as f64 / seconds)
        };
        progress(from, None);
        // The most the machine has said it holds, by its stream or a part's answer.
        let landed = Arc::new(AtomicU64::new(from));
        loop {
            let before = v1::held_bytes(&held);
            let parts = lanes::parts(&held, length, flights, most);
            let sent = lanes::transfer(parts, flights, |leg| {
                let lane = self.lane(leg.lane, leg.fresh);
                put(lane, name.clone(), path.to_owned(), length, leg, landed.clone())
            });
            let tell = async {
                // The machine says what it holds as bytes land; a machine that cannot say so is
                // heard only through its parts' answers.
                if let Ok(held) = self.machine.follow_held(&name, length).await {
                    let mut held = std::pin::pin!(held);
                    while let Some(Ok(now)) = held.next().await {
                        let now = landed.fetch_max(now, Ordering::Relaxed).max(now);
                        progress(now, rate(now));
                    }
                }
                std::future::pending::<()>().await
            };
            let sent = tokio::select! {
                sent = sent => sent,
                () = tell => unreachable!("it tells until the parts end"),
            };
            // A part answered with the whole object held: it is stored, with no HEAD to ask.
            let mut now = landed.load(Ordering::Relaxed);
            if now < length {
                held = self.machine.held(&name).await?;
                now = v1::held_bytes(&held);
            }
            if now >= length {
                progress(length, rate(length));
                return Ok(());
            }
            match sent {
                Err(Ranged::Stop(e)) => return Err(e),
                Err(Ranged::Again(message)) if now == before => {
                    return Err(LinkError::Unanswered(message));
                }
                _ if now == before => {
                    return Err(LinkError::Unanswered(format!(
                        "the machine holds {now} of the {length} bytes of {digest} and took no more"
                    )));
                }
                _ => {}
            }
        }
    }
}

/// Lands one part from `path` on `lane`, moving `leg.at` past each byte handed to it and `landed`
/// to what the machine answers it holds.
async fn put(
    lane: Option<Bulk>,
    digest: String,
    path: std::path::PathBuf,
    total: u64,
    leg: Leg,
    landed: Arc<AtomicU64>,
) -> Result<(), Ranged<LinkError>> {
    let lane = lane.ok_or_else(|| Ranged::Again("no connection to the machine".into()))?;
    let unreadable = |e: std::io::Error| {
        Ranged::Stop(LinkError::Refused {
            code: "input_unreadable".into(),
            message: format!("{}: {e}", path.display()),
            remedy: None,
            next: vec![],
        })
    };
    let mut file = tokio::fs::File::open(&path).await.map_err(unreadable)?;
    file.seek(std::io::SeekFrom::Start(leg.first))
        .await
        .map_err(unreadable)?;
    let length = leg.end - leg.first;
    let at = leg.at.clone();
    let body = tokio_util::io::ReaderStream::with_capacity(file.take(length), FRAME)
        .inspect_ok(move |bytes| {
            at.fetch_add(bytes.len() as u64, Ordering::Relaxed);
        });
    match lane
        .put(&digest, (leg.first, length, total), reqwest::Body::wrap_stream(body))
        .await
    {
        Ok(held) => {
            landed.fetch_max(v1::held_bytes(&held), Ordering::Relaxed);
            Ok(())
        }
        Err(e) => match LinkError::from(e) {
            LinkError::Unreachable(message) | LinkError::Unanswered(message) => {
                Err(Ranged::Again(message))
            }
            e => Err(Ranged::Stop(e)),
        },
    }
}

/// The TLS leaf (DER) the machine at `address` presents, whatever it is.
pub(crate) async fn presented_leaf(address: &str) -> Result<Vec<u8>, LinkError> {
    Ok(crate::machine_client::presented_leaf(address).await?)
}

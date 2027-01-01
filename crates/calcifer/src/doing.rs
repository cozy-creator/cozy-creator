//! What Calcifer itself does that takes a while, a disk or a network (cl-1761; Paul, 12-26: "as a general rule, all operations should be
//! shown in some sort of queue to the end-user"): a result coming home, files sent ahead, a project encrypted, Cozy's own update. Each is
//! listed as a machine's downloads and installs are (`Operation`), with the machine it's about (`Machine::operations`), while it lasts.
//! What a machine does itself, its Status lists. Some can be stopped (`Listed::stopped`).
use std::{
    collections::{BTreeMap, VecDeque},
    ops::Deref,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use ::api::calcifer::{Operation, OperationKind};
use ::api::error::{Error, Kind};
use axum::{extract::{Path as UrlPath, State}, http::StatusCode};
use tokio::sync::Notify;

use crate::{Calcifer, api::{Api, Refusal}, lock, project::Located};

/// How often the bytes of one are told while they move.
const TOLD: Duration = Duration::from_secs(1);

#[derive(Default)]
pub(crate) struct Doings {
    next: AtomicU64,
    going: Mutex<BTreeMap<u64, Going>>,
}

struct Going {
    machine: String,
    /// Its project's id and folder; none: it's this computer's own.
    project: Option<(String, PathBuf)>,
    operation: Operation,
    seen: (String, VecDeque<(Instant, u64)>),
    told: Instant,
    /// Told once somebody stops it.
    stop: Arc<Notify>,
    asked: bool,
    /// Broken off, it's simply done anew later: nothing waits for it.
    aside: bool,
}

/// One of them, listed until this is dropped.
pub(crate) struct Listed<C: Deref<Target = Calcifer>> {
    calcifer: C,
    id: u64,
}

impl Calcifer {
    /// `kind` of `subject` goes on with `machine` from now, `total` bytes of it to move (0: unknown).
    pub(crate) fn listed(&self, machine: &str, project: Option<&Located>, kind: OperationKind, subject: &str, total: u64) -> Listed<&Self> {
        Listed::of(self, machine, project, kind, subject, total)
    }

    /// Stops operation `id`. None: it's over. False: it can't be stopped.
    pub(crate) fn stop_operation(&self, id: &str) -> Option<bool> {
        let mut going = lock(&self.doings.going);
        let one = going.values_mut().find(|one| one.operation.id == id)?;
        if one.operation.stops {
            one.asked = true;
            one.stop.notify_one();
        }
        Some(one.operation.stops)
    }

    /// Whether Calcifer does anything that its own update waits for.
    pub(crate) fn does_more_than_update(&self) -> bool {
        lock(&self.doings.going).values().any(|one| one.operation.kind != OperationKind::Update && !one.aside)
    }

    /// What Calcifer does with `machine` now, as a view of `projects` reads it. Another project's, or a locked one's, is its kind alone.
    pub(crate) fn operations_with(&self, machine: &str, projects: &[String]) -> Vec<Operation> {
        let mut all: Vec<(Operation, Option<(String, PathBuf)>)> = lock(&self.doings.going)
            .values()
            .filter(|going| going.machine.eq_ignore_ascii_case(machine))
            .map(|going| (going.operation.clone(), going.project.clone()))
            .collect();
        all.extend(self.results_from(machine).into_iter().map(|(run, progress)| {
            let operation = Operation {
                id: format!("{} {}", OperationKind::Result, run.id),
                kind: OperationKind::Result,
                bytes_done: progress.bytes_done,
                bytes_total: progress.bytes_total,
                bytes_per_s: progress.bytes_per_s,
                eta_s: progress.eta_s,
                started_at_ms: run.settled_at_ms.unwrap_or_default(),
                runs: vec![run.number],
                names: vec![self.run_name(&run)],
                ..Default::default()
            };
            (operation, run.project_root.as_ref().map(|root| (run.owner.clone(), root.clone())))
        }));
        let read = |(id, root): &(String, PathBuf)| projects.contains(id) && !crate::project::vault::hidden(root);
        (all.into_iter().enumerate())
            .map(|(at, (operation, project))| match project {
                Some(project) if !read(&project) => Operation { id: format!("{} of another {at}", operation.kind), kind: operation.kind, unnamed: 1, ..Default::default() },
                project => Operation { project: project.map(|(id, _)| id), ..operation },
            })
            .collect()
    }
}

impl<C: Deref<Target = Calcifer>> Listed<C> {
    /// `Calcifer::listed`, by one who holds Calcifer for as long as it lasts.
    pub(crate) fn of(calcifer: C, machine: &str, project: Option<&Located>, kind: OperationKind, subject: &str, total: u64) -> Self {
        let id = calcifer.doings.next.fetch_add(1, Ordering::Relaxed);
        let operation = Operation {
            id: format!("{kind} {id}"),
            kind,
            subject: subject.to_owned(),
            display_label: subject.to_owned(),
            bytes_total: total,
            started_at_ms: crate::store::now_ms(),
            ..Default::default()
        };
        let project = project.map(|project| (project.id.clone(), project.root.clone()));
        lock(&calcifer.doings.going).insert(id, Going { machine: machine.to_owned(), project, operation, seen: Default::default(), told: Instant::now(), stop: Arc::default(), asked: false, aside: false });
        calcifer.machine_changed();
        Self { calcifer, id }
    }

    /// Nothing waits for it (`Going::aside`).
    pub(crate) fn aside(&self) {
        if let Some(one) = lock(&self.calcifer.doings.going).get_mut(&self.id) { one.aside = true; }
    }

    /// `done` of its bytes have moved.
    pub(crate) fn moved(&self, done: u64) {
        self.goes(|_| done);
    }

    /// `more` of its bytes have moved, of what several bring at once.
    pub(crate) fn moved_by(&self, more: u64) {
        self.goes(|done| done + more);
    }

    fn goes(&self, done: impl FnOnce(u64) -> u64) {
        let mut going = lock(&self.calcifer.doings.going);
        let Some(one) = going.get_mut(&self.id) else { return };
        one.operation.bytes_done = done(one.operation.bytes_done);
        let done = one.operation.bytes_done;
        let now = Instant::now();
        // The first of them are told at once: more may be long in coming.
        if !one.seen.1.is_empty() && now - one.told < TOLD {
            return;
        }
        one.told = now;
        let rate = crate::rate(&mut one.seen, "", done, now).filter(|rate| *rate >= 1.0);
        one.operation.bytes_per_s = rate;
        one.operation.eta_s = rate.filter(|_| one.operation.bytes_total > 0).map(|rate| (one.operation.bytes_total.saturating_sub(done) as f64 / rate).ceil() as i64);
        drop(going);
        self.calcifer.machine_changed();
    }

    /// Its own work begins only now, as it waited for another's: its time left counts from here.
    pub(crate) fn begins(&self) {
        if let Some(one) = lock(&self.calcifer.doings.going).get_mut(&self.id) {
            one.operation.started_at_ms = crate::store::now_ms();
            one.operation.stage.clear();
        }
        self.calcifer.machine_changed();
    }

    /// `done` of it is done, 0 to 1, where no bytes move.
    pub(crate) fn share(&self, done: f64) {
        if let Some(one) = lock(&self.calcifer.doings.going).get_mut(&self.id) {
            let took = (crate::store::now_ms() - one.operation.started_at_ms) as f64 / 1000.0;
            one.operation.share = Some(done.clamp(0.0, 1.0));
            // Its first moments say nothing of the rest.
            one.operation.eta_s = (took >= 2.0 && done > 0.0).then(|| (took * (1.0 - done).max(0.0) / done).ceil() as i64);
        }
        self.calcifer.machine_changed();
    }

    /// So many bytes more have to move, or fewer, as some were there already.
    pub(crate) fn due(&self, change: i64) {
        if let Some(one) = lock(&self.calcifer.doings.going).get_mut(&self.id) {
            one.operation.bytes_total = one.operation.bytes_total.saturating_add_signed(change);
        }
        self.calcifer.machine_changed();
    }

    /// It has `total` bytes to move, known only since it began.
    pub(crate) fn sized(&self, total: u64) {
        if let Some(one) = lock(&self.calcifer.doings.going).get_mut(&self.id) {
            one.operation.bytes_total = total;
        }
        self.calcifer.machine_changed();
    }

    /// It can be stopped (`Calcifer::stop_operation`) for as long as what this returns is waited for, which ends then.
    pub(crate) fn stopped(&self) -> impl Future<Output = ()> + use<C> where C: Clone {
        let stop = lock(&self.calcifer.doings.going).get_mut(&self.id).map(|one| {
            one.operation.stops = true;
            one.stop.clone()
        });
        self.calcifer.machine_changed();
        let waited = Waited { calcifer: self.calcifer.clone(), id: self.id };
        async move {
            let _waited = waited;
            match stop {
                Some(stop) => stop.notified().await,
                None => std::future::pending().await,
            }
        }
    }

    /// Whether somebody stopped it, and was told so.
    pub(crate) fn asked(&self) -> bool {
        lock(&self.calcifer.doings.going).get(&self.id).is_some_and(|one| one.asked)
    }

    /// Where it is now, in words.
    pub(crate) fn stage(&self, stage: &str) {
        if let Some(one) = lock(&self.calcifer.doings.going).get_mut(&self.id) {
            one.operation.stage = stage.to_owned();
        }
        self.calcifer.machine_changed();
    }
}

/// Somebody waits for operation `id` to be stopped, until this is dropped.
struct Waited<C: Deref<Target = Calcifer>> {
    calcifer: C,
    id: u64,
}

impl<C: Deref<Target = Calcifer>> Drop for Waited<C> {
    fn drop(&mut self) {
        if let Some(one) = lock(&self.calcifer.doings.going).get_mut(&self.id) {
            one.operation.stops = false;
        }
        self.calcifer.machine_changed();
    }
}

impl<C: Deref<Target = Calcifer>> Drop for Listed<C> {
    fn drop(&mut self) {
        lock(&self.calcifer.doings.going).remove(&self.id);
        self.calcifer.machine_changed();
    }
}

/// `DELETE /v1/operations/{id}`: stops what Calcifer itself does, one of `Machine::operations` that `stops`. One that's over is no error.
pub(crate) async fn stop(State(api): State<Arc<Api>>, UrlPath(id): UrlPath<String>) -> Result<StatusCode, Refusal> {
    match api.calcifer.stop_operation(&id) {
        Some(false) => Err(Refusal(Error::new(Kind::Conflict, "operation_goes_on", "This can't be stopped once it began."))),
        _ => Ok(StatusCode::NO_CONTENT),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Its own project's view reads all of it, everybody else's its kind alone, and it goes when it's over.
    #[test]
    fn what_goes_on_is_named_to_its_own_project_alone() {
        let dir = tempfile::tempdir().unwrap();
        let calcifer = Calcifer::open(dir.path()).unwrap();
        let mut told = calcifer.machines_changed();
        let listed = calcifer.listed("pod", Some(&Located::named("alpha", dir.path())), OperationKind::Send, "Files for hero", 100);
        assert!(told.has_changed().unwrap());
        told.mark_unchanged();
        listed.moved(40);
        assert!(told.has_changed().unwrap(), "its first bytes are told at once, however long the next take");
        let own = calcifer.operations_with("pod", &["alpha".into()]);
        assert_eq!((own.len(), own[0].display_label.as_str(), own[0].bytes_done, own[0].bytes_total, own[0].project.as_deref()), (1, "Files for hero", 40, 100, Some("alpha")));
        for projects in [vec![], vec!["beta".to_owned()]] {
            let theirs = calcifer.operations_with("pod", &projects);
            assert_eq!(theirs, [Operation { id: theirs[0].id.clone(), kind: OperationKind::Send, unnamed: 1, ..Default::default() }]);
            assert!(!serde_json::to_string(&theirs).unwrap().contains("alpha"));
        }
        assert!(calcifer.operations_with("local", &["alpha".into()]).is_empty());
        let stopped = listed.stopped();
        let now = || calcifer.operations_with("pod", &["alpha".into()]).remove(0);
        assert_eq!((now().stops, calcifer.stop_operation(&now().id)), (true, Some(true)));
        drop(stopped);
        assert_eq!((now().stops, calcifer.stop_operation(&now().id)), (false, Some(false)), "nobody waits to be told any more");
        drop(listed);
        assert!(calcifer.operations_with("pod", &["alpha".into()]).is_empty());
        let data = calcifer.listed("local", None, OperationKind::DatasetPush, "acme/pins", 0);
        data.due(100);
        data.moved_by(20);
        data.moved_by(10);
        data.due(-40);
        let now = calcifer.operations_with("local", &[]).remove(0);
        assert_eq!((now.bytes_done, now.bytes_total), (30, 60));
        drop(data);
        let film = calcifer.listed("local", Some(&Located::named("alpha", dir.path())), OperationKind::Edit, "harbour", 0);
        film.stage("waiting for another video");
        assert!(calcifer.does_more_than_update());
        film.aside();
        assert!(!calcifer.does_more_than_update(), "Cozy's update doesn't wait for what's done anew later");
        let earlier = |ms: i64| lock(&calcifer.doings.going).values_mut().for_each(|one| one.operation.started_at_ms -= ms);
        earlier(40_000);
        film.begins();
        earlier(4_000);
        film.share(0.1);
        let now = calcifer.operations_with("local", &["alpha".into()]).remove(0);
        assert!(now.stage.is_empty() && (36..=40).contains(&now.eta_s.unwrap()), "what it waited isn't counted: {now:?}");
        film.share(0.4);
        assert_eq!((calcifer.operations_with("local", &["alpha".into()])[0].share, calcifer.operations_with("local", &[])[0].share), (Some(0.4), None));
    }
    /// A stop that comes at the same moment as the work's end counts as well: it was answered that it's stopped.
    #[tokio::test]
    async fn a_run_of_calcifers_own_is_canceled_at_its_row_until_its_last_step() {
        use crate::store::RunJournal as _;
        use std::sync::atomic::AtomicBool;
        let dir = tempfile::tempdir().unwrap();
        let calcifer = Arc::new(Calcifer::open(dir.path()).unwrap());
        let committed = Arc::new(AtomicBool::new(false));
        let own = async |key: &str, sent: Arc<Notify>| {
            let (its, committed) = (calcifer.clone(), committed.clone());
            let work = move |here: crate::Here| async move {
                let row = its.listed("local", None, OperationKind::Publish, "acme/pins", 0);
                here.stopped_at(&row, async { sent.notified().await; Ok(()) }).await?;
                committed.store(true, Ordering::Relaxed);
                row.stage("committing");
                std::future::pending::<()>().await;
                Ok(serde_json::Value::Null)
            };
            calcifer.here(None, key, key, "test/own".into(), crate::store::Task::None, &Default::default(), vec![], work).await.unwrap().run.id
        };
        let mut told = calcifer.machines_changed();
        let mut until = async |is: &dyn Fn(&[Operation]) -> bool| {
            tokio::time::timeout(Duration::from_secs(30), async {
                loop {
                    let rows = calcifer.operations_with("local", &[]);
                    if is(&rows) { return rows; }
                    told.changed().await.unwrap();
                }
            }).await.expect("it never came")
        };
        for (key, first, then) in [("sending", false, false), ("sent, then stopped", true, false), ("stopped, then sent", false, true)] {
            let sent = Arc::new(Notify::new());
            let run = own(key, sent.clone()).await;
            let rows = until(&|rows| rows.first().is_some_and(|row| row.stops)).await;
            // Nothing else runs on this one thread between these.
            if first { sent.notify_one(); }
            assert_eq!(calcifer.stop_operation(&rows[0].id), Some(true));
            if then { sent.notify_one(); }
            until(&|rows| rows.is_empty()).await;
            let ended = || calcifer.record(&calcifer.store().run(run.as_str()).unwrap().unwrap()).unwrap().status;
            tokio::time::timeout(Duration::from_secs(30), async { while ended() != api::calcifer::Status::Canceled { tokio::time::sleep(Duration::from_millis(20)).await } }).await.expect(key);
            assert!(!committed.load(Ordering::Relaxed), "{key}");
        }
        let sent = Arc::new(Notify::new());
        sent.notify_one();
        own("committing", sent).await;
        let rows = until(&|rows| rows.first().is_some_and(|row| row.stage == "committing")).await;
        assert_eq!(calcifer.stop_operation(&rows[0].id), Some(false), "it's too late for that");
    }
}

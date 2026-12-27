//! What Calcifer itself does that takes a while, a disk or a network (cl-1761; Paul, 12-26: "as a general rule, all operations should be
//! shown in some sort of queue to the end-user"): a result coming home, files sent ahead, a project encrypted, Cozy's own update. Each is
//! listed as a machine's downloads and installs are (`Operation`), with the machine it's about (`Machine::operations`), while it lasts.
//! What a machine does itself, its Status lists.
use std::{
    collections::{BTreeMap, VecDeque},
    path::PathBuf,
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use ::api::calcifer::{Operation, OperationKind};

use crate::{Calcifer, lock, project::Located};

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
}

/// One of them, listed until this is dropped.
pub(crate) struct Listed<'a> {
    calcifer: &'a Calcifer,
    id: u64,
}

impl Calcifer {
    /// `kind` of `subject` goes on with `machine` from now, `total` bytes of it to move (0: unknown).
    pub(crate) fn listed(&self, machine: &str, project: Option<&Located>, kind: OperationKind, subject: &str, total: u64) -> Listed<'_> {
        let id = self.doings.next.fetch_add(1, Ordering::Relaxed);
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
        lock(&self.doings.going).insert(id, Going { machine: machine.to_owned(), project, operation, seen: Default::default(), told: Instant::now() });
        self.machine_changed();
        Listed { calcifer: self, id }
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

impl Listed<'_> {
    /// `done` of its bytes have moved.
    pub(crate) fn moved(&self, done: u64) {
        let mut going = lock(&self.calcifer.doings.going);
        let Some(one) = going.get_mut(&self.id) else { return };
        one.operation.bytes_done = done;
        let now = Instant::now();
        if now - one.told < TOLD {
            return;
        }
        one.told = now;
        let rate = crate::rate(&mut one.seen, "", done, now).filter(|rate| *rate >= 1.0);
        one.operation.bytes_per_s = rate;
        one.operation.eta_s = rate.filter(|_| one.operation.bytes_total > 0).map(|rate| (one.operation.bytes_total.saturating_sub(done) as f64 / rate).ceil() as i64);
        drop(going);
        self.calcifer.machine_changed();
    }

    /// Where it is now, in words.
    pub(crate) fn stage(&self, stage: &str) {
        if let Some(one) = lock(&self.calcifer.doings.going).get_mut(&self.id) {
            one.operation.stage = stage.to_owned();
        }
        self.calcifer.machine_changed();
    }
}

impl Drop for Listed<'_> {
    fn drop(&mut self) {
        lock(&self.calcifer.doings.going).remove(&self.id);
        self.calcifer.machine_changed();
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
        let told = calcifer.machines_changed();
        let listed = calcifer.listed("pod", Some(&Located::named("alpha", dir.path())), OperationKind::Send, "Files for hero", 100);
        assert!(told.has_changed().unwrap());
        listed.moved(40);
        let own = calcifer.operations_with("pod", &["alpha".into()]);
        assert_eq!((own.len(), own[0].display_label.as_str(), own[0].bytes_done, own[0].bytes_total, own[0].project.as_deref()), (1, "Files for hero", 40, 100, Some("alpha")));
        for projects in [vec![], vec!["beta".to_owned()]] {
            let theirs = calcifer.operations_with("pod", &projects);
            assert_eq!(theirs, [Operation { id: theirs[0].id.clone(), kind: OperationKind::Send, unnamed: 1, ..Default::default() }]);
            assert!(!serde_json::to_string(&theirs).unwrap().contains("alpha"));
        }
        assert!(calcifer.operations_with("local", &["alpha".into()]).is_empty());
        drop(listed);
        assert!(calcifer.operations_with("pod", &["alpha".into()]).is_empty());
    }
}

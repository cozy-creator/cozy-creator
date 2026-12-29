//! Encrypting a project has the computers that were joined to this one forget the runs they made of it (cl-1585). The project's own
//! database says which are left (`runs_to_forget`), and nothing outside it does. While the project is open, each computer is asked as
//! soon as it answers. It forgets a run once all that the run made has arrived here, and latents that it kept are fetched for that.
//! A rental isn't asked, as it keeps every run encrypted.
use std::{
    collections::{BTreeMap, BTreeSet, HashSet, hash_map::Entry},
    sync::{Arc, Mutex},
};

use rusqlite::params;

use crate::{
    link::LinkError,
    machines::Machines,
    project::{RunOwner, vault},
    store::{KEPT, MachineRow, OWED, Result, RunJournal, Sent},
};

/// Outputs that couldn't be fetched, by run, name and index: not tried again until the project is next opened.
pub(crate) type Lost = HashSet<(String, String, u32)>;

/// A run that a joined computer is to forget.
pub(crate) struct Elsewhere {
    machine: String,
    sent: Sent,
    run: String,
    name: String,
    made: Made,
}

/// Where a run's results are.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Made {
    /// All here.
    Here,
    /// Some on its way.
    Coming,
    /// Some that its computer kept, to be fetched.
    Kept,
    /// Some that nothing brings, whatever comes of the rest.
    There,
}

/// When another round can do more.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Next {
    Now,
    Later,
    Never,
}

/// Notes which finished runs the computers `joined` have. One sent again may have been on any of them before.
pub(crate) fn note(journal: &impl RunJournal, joined: &[String], name_now: impl Fn(&str) -> String) -> Result<()> {
    journal.journal_write(|tx| {
        tx.execute("DELETE FROM runs_to_forget", [])?;
        let runs: Vec<(String, Option<String>, u32)> = {
            let mut statement = tx.prepare("SELECT id, machine, attempt FROM runs WHERE state = 'settled' AND (machine <> 'local' OR attempt > 1) AND owner = ?1")?;
            let rows = statement.query_map([journal.journal_owner_id()], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?;
            rows.collect::<rusqlite::Result<_>>()?
        };
        for (id, machine, attempts) in runs {
            let last = machine.map(|machine| name_now(&machine));
            for attempt in 1..=attempts.max(1) {
                for on in joined.iter().filter(|name| attempt < attempts || Some(*name) == last.as_ref()) {
                    tx.execute("INSERT INTO runs_to_forget (machine, sent, run) VALUES (?1, ?2, ?3)", params![on, Sent::of(&id, attempt).as_str(), id])?;
                }
            }
        }
        Ok(())
    })
}

/// The computers, joined now or before, that have runs of an ordinary project. Deleting the project leaves those there.
pub(crate) fn computers(journal: &impl RunJournal, now: impl Fn(&str) -> Option<MachineRow>) -> Result<BTreeSet<String>> {
    let ran: Vec<String> = journal.journal_read(|conn| {
        let mut statement = conn.prepare("SELECT machine FROM runs WHERE machine IS NOT NULL UNION SELECT machine FROM run_came_from")?;
        Ok(statement.query_map([], |row| row.get(0))?.collect::<rusqlite::Result<_>>()?)
    })?;
    Ok(ran.iter().filter_map(|name| now(name)).filter(|row| row.trust.is_peer()).map(|row| row.name).collect())
}

/// Whether joined computers still have any.
pub(crate) fn any(journal: &impl RunJournal) -> Result<bool> {
    journal.journal_read(|conn| Ok(conn.query_row("SELECT EXISTS(SELECT 1 FROM runs_to_forget)", [], |r| r.get(0))?))
}

/// The runs that joined computers still have, those that may go first.
pub(crate) fn left(journal: &impl RunJournal) -> Result<Vec<Elsewhere>> {
    let mut left: Vec<Elsewhere> = journal.journal_read(|conn| {
        let mut statement = conn.prepare(&format!(
            "SELECT noted.machine, noted.sent, noted.run, runs.number, (SELECT key FROM project_keys ORDER BY ord DESC LIMIT 1),
                 NOT EXISTS (SELECT 1 FROM outputs WHERE outputs.run = noted.run AND exported_rev IS NOT rev),
                 EXISTS (SELECT 1 FROM outputs WHERE outputs.run = noted.run AND exported_rev IS NOT rev AND NOT ({OWED}) AND NOT ({KEPT})),
                 EXISTS (SELECT 1 FROM outputs WHERE outputs.run = noted.run AND {OWED})
             FROM runs_to_forget noted JOIN runs ON runs.id = noted.run ORDER BY runs.number"
        ))?;
        let rows = statement.query_map([], |r| {
            let (number, key): (i64, Option<String>) = (r.get(3)?, r.get(4)?);
            Ok(Elsewhere {
                machine: r.get(0)?,
                sent: Sent::kept(r.get(1)?),
                run: r.get(2)?,
                name: key.map_or_else(|| number.to_string(), |key| api::calcifer::project::run_label(&key, number as u64)),
                made: match (r.get(5)?, r.get(6)?, r.get(7)?) {
                    (true, _, _) => Made::Here,
                    (_, true, _) => Made::There,
                    (_, _, true) => Made::Coming,
                    _ => Made::Kept,
                },
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    })?;
    left.sort_by_key(|run| run.made);
    Ok(left)
}

/// `runs` are gone where they were.
pub(crate) fn forgotten(journal: &impl RunJournal, runs: &[Elsewhere]) -> Result<()> {
    journal.journal_write(|tx| {
        for run in runs {
            tx.execute("DELETE FROM runs_to_forget WHERE machine = ?1 AND sent = ?2", params![run.machine, run.sent.as_str()])?;
        }
        Ok(())
    })
}

/// What a person reads of the runs `named`, the first few of many.
fn line(says: String, mut named: Vec<String>) -> Option<String> {
    named.dedup();
    let more = named.len().saturating_sub(5);
    named.truncate(5);
    if more > 0 { named.push(format!("{more} more")); }
    (!named.is_empty()).then(|| format!("{says}: {}", named.join(", ")))
}

fn silent(name: &str) -> String {
    format!("The project's earlier runs are still on {name}. They go once it answers while the project is open.")
}

fn stays(name: &str, runs: Vec<String>) -> Option<String> {
    line(format!("Still on {name}, as something they made isn't here"), runs)
}

impl Machines {
    /// The computers joined to this one.
    pub(crate) fn joined(&self) -> Result<Vec<String>> {
        Ok(self.store().live_machines()?.into_iter().filter(|row| row.trust.is_peer()).map(|row| row.name).collect())
    }

    /// `runs` by the computer that has them, as that's called now. One that's joined no more can't be asked.
    fn by_computer(&self, runs: Vec<Elsewhere>) -> (Vec<Elsewhere>, BTreeMap<String, Vec<Elsewhere>>) {
        let (mut nobody, mut each) = (vec![], BTreeMap::<_, Vec<_>>::new());
        for run in runs {
            let name = self.calcifer.machine_name_now(&run.machine);
            if self.ended_here(&name) { nobody.push(run) } else { each.entry(name).or_default().push(run) }
        }
        (nobody, each)
    }

    /// What can't go of `runs` as it is now, for people.
    pub(crate) async fn still_there(&self, runs: Vec<Elsewhere>) -> Vec<String> {
        let mut said = vec![];
        for (name, runs) in self.by_computer(runs).1 {
            if self.answers_now(&name).await {
                said.extend(stays(&name, runs.into_iter().filter(|run| run.made == Made::There).map(|run| run.name).collect()));
            } else {
                said.push(silent(&name));
            }
        }
        said
    }

    /// Has it done for the encrypted project of `owner`, just opened, by one task. That never opens the project: it holds the opening it was
    /// given while it gets on, and goes on later only if somebody has the project open then. A lock ends it where it is.
    pub(crate) fn have_forgotten(self: &Arc<Self>, owner: RunOwner) {
        let id = owner.project_id().to_owned();
        match crate::lock(&self.forgetting).entry(id.clone()) {
            Entry::Occupied(mut again) => {
                *again.get_mut() = true;
                return;
            }
            Entry::Vacant(new) => {
                new.insert(false);
            }
        }
        let me = self.clone();
        self.spawn(async move {
            let (mut pause, never) = (crate::Pause::default(), tokio::sync::Notify::new());
            let (mut owner, lost) = (owner, Mutex::new(Lost::new()));
            loop {
                let next = tokio::select! {
                    next = me.forget_round(&owner, &lost) => next,
                    () = owner.closes() => Next::Never,
                };
                if next == Next::Now { continue; }
                // A lock that found a file it was fetching open tries again.
                vault::work_ended(owner.root());
                drop(owner);
                if next == Next::Later { pause.wait(&never, None).await; }
                let mut forgetting = crate::lock(&me.forgetting);
                // Opened again meanwhile.
                let again = forgetting.insert(id.clone(), false) == Some(true);
                let Some(open) = me.calcifer.owner_of(&id).filter(|_| again || next == Next::Later) else {
                    forgetting.remove(&id);
                    return;
                };
                if again { crate::lock(&lost).clear(); }
                owner = open;
            }
        });
    }

    /// The computers are asked side by side, and what's gone from one is noted at once: one that falls silent holds up no other.
    async fn forget_round(&self, owner: &RunOwner, lost: &Mutex<Lost>) -> Next {
        let Ok(runs) = owner.store().and_then(|store| left(&store)) else { return Next::Never };
        let (nobody, each) = self.by_computer(runs);
        if !noted(owner, &nobody) { return Next::Never; }
        let asked = each.into_iter().map(|(name, runs)| self.forget_at(owner, name, runs, lost));
        let Ok(rounds) = futures_util::future::try_join_all(asked).await else { return Next::Never };
        let (said, next): (Vec<_>, Vec<_>) = rounds.into_iter().unzip();
        vault::still_elsewhere(owner.root(), said.concat());
        next.into_iter().min().unwrap_or(Next::Never)
    }

    /// One round of computer `name`, which has `runs`: what's to be said of it, and when it can do more. An error if the project takes no note
    /// now, which ends the round of all.
    async fn forget_at(&self, owner: &RunOwner, name: String, runs: Vec<Elsewhere>, lost: &Mutex<Lost>) -> std::result::Result<(Vec<String>, Next), ()> {
        let mut answers = self.answers_now(&name).await;
        let Some(link) = self.calcifer.link(&name).ok().flatten().filter(|_| answers) else { return Ok((vec![silent(&name)], Next::Later)) };
        let _listed = runs.iter().any(|run| matches!(run.made, Made::Here | Made::Kept))
            .then(|| self.calcifer.listed(&name, Some(&owner.located()), api::calcifer::OperationKind::Other, "Deleting the project's earlier runs", 0));
        let (here, rest): (Vec<_>, Vec<_>) = runs.into_iter().partition(|run| run.made == Made::Here);
        let (mut gone, mut refused, mut stay, mut next) = (vec![], vec![], vec![], Next::Never);
        for run in here {
            match link.purge_artifacts(&run.sent).await {
                Ok(()) => gone.push(run),
                Err(LinkError::Refused { .. } | LinkError::Unauthorized(_) | LinkError::NotFound | LinkError::NoRun) => refused.push(run.name),
                Err(_) => {
                    answers = false;
                    break;
                }
            }
        }
        if !noted(owner, &gone) { return Err(()); }
        if !gone.is_empty() { next = Next::Now; }
        if !answers { return Ok((vec![silent(&name)], next.min(Next::Later))); }
        for run in rest {
            match run.made {
                Made::Kept => match self.calcifer.fetch_kept(owner, &run.run, lost).await {
                    (true, _) => next = Next::Now,
                    (false, true) => next = next.min(Next::Later),
                    (false, false) => stay.push(run.name),
                },
                Made::Coming => next = next.min(Next::Later),
                _ => stay.push(run.name),
            }
        }
        Ok((line(format!("{name} didn't delete these runs of the project"), refused).into_iter().chain(stays(&name, stay)).collect(), next))
    }
}

fn noted(owner: &RunOwner, gone: &[Elsewhere]) -> bool {
    gone.is_empty() || owner.store().is_ok_and(|store| forgotten(&store, gone).is_ok())
}

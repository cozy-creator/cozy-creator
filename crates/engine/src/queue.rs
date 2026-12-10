//! The order this machine offers its ready runs in (xs-047; Owner decision 2026-12-10):
//! warm-aware model affinity with bounded-starvation coalescing.
//!
//! - Non-job calls (a call sharing a GPU an ancestor holds, or on none) always come first in root
//!   order so orchestrators never deadlock.
//! - When starting a new turn on an idle GPU, prefer a ready job whose model is already resident
//!   on GPU (`warm`) so submitting `[B_1, A_2]` while `A` sits warm runs `A_2` first with zero
//!   eviction.
//! - While serving a model's turn, later arrivals for that same model coalesce into the turn so
//!   staggered mixed bursts (`A_1`, then `[B_1, A_2, C_1, B_2, D_1, A_3, C_2]`) minimize total
//!   model swaps (`A → B → C → D`, 3 swaps instead of 5–7).
//! - Strict starvation caps (`max_coalesce_batch = 4`, `max_starve_skips = 4`,
//!   `max_starve_age = 60s`) guarantee that no waiting job of another model can ever starve under
//!   a continuous stream of same-model arrivals or slow jobs.
use crate::journal::Execution;
use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

/// Maximum consecutive jobs coalesced into a single model's turn while another model waits.
pub(crate) const DEFAULT_MAX_COALESCE_BATCH: usize = 4;
/// Maximum number of times younger jobs of other models may overtake a waiting job before it
/// forces a turn switch.
pub(crate) const DEFAULT_MAX_STARVE_SKIPS: usize = 4;
/// Maximum wall-clock wait duration before the oldest waiting job of another model forces a turn
/// switch (prevents starvation behind long video/diffusion jobs).
pub(crate) const DEFAULT_MAX_STARVE_AGE: Duration = Duration::from_secs(60);

/// Whether `record` waits its turn as a job: a root, or a call on a GPU of its own (an orchestrator's, whose root holds none) in its
/// root's place, so a later run's call never goes ahead of an earlier run about to start (cl-1077). One sharing its family's GPU, or
/// on none, goes first.
pub(crate) fn job(record: &Execution) -> bool {
    record.invocation.parent.is_empty() || (record.invocation.degree > 0 && record.invocation.family.is_empty())
}

pub(crate) struct Queue {
    turn: Option<Turn>,
    /// Most recently started model and its consecutive served count (used so an unstarted cold
    /// turn yields back to a staggered warm arrival ONLY while within `max_coalesce_batch`).
    last_started: Option<(String, usize)>,
    /// Each ready job's `(root_seq, model)` from the most recent `order` pass.
    models: HashMap<String, (u64, String)>,
    /// How many times a younger job of another model started while this job was waiting.
    skips: HashMap<String, usize>,
    /// First instant each currently waiting job was observed in the ready queue.
    waiting_since: HashMap<String, Instant>,
    max_coalesce_batch: usize,
    max_starve_skips: usize,
    max_starve_age: Duration,
}

impl Default for Queue {
    fn default() -> Self {
        Self {
            turn: None,
            last_started: None,
            models: HashMap::new(),
            skips: HashMap::new(),
            waiting_since: HashMap::new(),
            max_coalesce_batch: DEFAULT_MAX_COALESCE_BATCH,
            max_starve_skips: DEFAULT_MAX_STARVE_SKIPS,
            max_starve_age: DEFAULT_MAX_STARVE_AGE,
        }
    }
}

/// One model's active coalesced turn.
struct Turn {
    model: String,
    /// Number of jobs started in this turn.
    served: usize,
    started: bool,
    /// Set when this turn was chosen because the previous model hit the batch or starvation cap,
    /// so an unstarted cold turn will NOT yield back to the capped model.
    cap_rotated_from: Option<String>,
}

impl Queue {
    #[cfg(test)]
    fn with_caps(max_coalesce_batch: usize, max_starve_skips: usize, max_starve_age: Duration) -> Self {
        Self {
            max_coalesce_batch: max_coalesce_batch.max(1),
            max_starve_skips: max_starve_skips.max(1),
            max_starve_age,
            ..Self::default()
        }
    }

    /// `ready` (by root acceptance) in offer order; `warm` names constructions currently resident
    /// on GPU; `model` names a job's model.
    pub(crate) fn order(
        &mut self,
        ready: Vec<Execution>,
        warm: &HashSet<String>,
        model: impl FnMut(&Execution) -> String,
    ) -> Vec<Execution> {
        self.order_at(ready, warm, Instant::now(), model)
    }

    fn order_at(
        &mut self,
        mut ready: Vec<Execution>,
        warm: &HashSet<String>,
        now: Instant,
        mut model: impl FnMut(&Execution) -> String,
    ) -> Vec<Execution> {
        let mut models = HashMap::new();
        for root in ready.iter().filter(|record| job(record)) {
            let known = self
                .models
                .remove(&root.id)
                .map(|(_, m)| m)
                .unwrap_or_else(|| model(root));
            models.insert(root.id.clone(), (root.root_seq(), known));
        }

        // Drop starvation bookkeeping for jobs no longer waiting in `ready`.
        self.skips.retain(|id, _| models.contains_key(id));
        self.waiting_since.retain(|id, _| models.contains_key(id));
        for id in models.keys() {
            self.waiting_since.entry(id.clone()).or_insert(now);
        }

        let roots: Vec<(&str, u64, &String)> = ready
            .iter()
            .filter_map(|r| {
                let (seq, m) = models.get(&r.id)?;
                Some((r.id.as_str(), *seq, m))
            })
            .collect();

        let is_starved = |id: &str| -> bool {
            let skips = self.skips.get(id).copied().unwrap_or(0);
            let waited = self
                .waiting_since
                .get(id)
                .map_or(Duration::ZERO, |since| now.saturating_duration_since(*since));
            skips >= self.max_starve_skips || waited >= self.max_starve_age
        };

        let warm_eligible = |m: &str| -> bool {
            warm.contains(m)
                && self
                    .last_started
                    .as_ref()
                    .is_none_or(|(last_m, served)| last_m != m || *served < self.max_coalesce_batch)
        };

        let oldest_starved = roots
            .first()
            .is_some_and(|(oldest_id, _, _)| is_starved(oldest_id));

        let mut cap_rotated = false;
        let keep_turn = self.turn.as_ref().is_some_and(|turn| {
            let has_same = roots.iter().any(|(_, _, m)| *m == &turn.model);
            if !has_same {
                return false;
            }
            let oldest_other = roots.iter().find(|(_, _, m)| *m != &turn.model);
            match oldest_other {
                None => true,
                Some((other_id, _, _)) => {
                    if turn.served >= self.max_coalesce_batch || is_starved(other_id) {
                        cap_rotated = true;
                        return false;
                    }
                    // If this turn has not started yet, is NOT warm on GPU, and was NOT forced by
                    // a batch/starvation cap rotation, yield immediately if a staggered arrival
                    // matches a warm GPU model (e.g. `A1` running, `B1` arrives at t=2.00s, `A2`
                    // arrives at t=2.05s -> coalesce `A2` ahead of `B1`!).
                    if !turn.started
                        && turn.cap_rotated_from.is_none()
                        && !warm.contains(turn.model.as_str())
                        && !oldest_starved
                        && roots.iter().any(|(_, _, m)| warm_eligible(m.as_str()))
                    {
                        return false;
                    }
                    true
                }
            }
        });

        if !keep_turn {
            let previous = self.turn.take().map(|turn| turn.model);
            let next_model = if let Some((oldest_id, _, oldest_model)) = roots.first() {
                if is_starved(oldest_id) {
                    // Hard fairness floor: an overdue/starved oldest job always gets the next turn.
                    Some((*oldest_model).clone())
                } else if cap_rotated {
                    // Previous turn hit batch/starvation cap: MUST rotate to a different model.
                    roots
                        .iter()
                        .find(|(_, _, m)| Some(*m) != previous.as_ref() && warm_eligible(m.as_str()))
                        .or_else(|| roots.iter().find(|(_, _, m)| Some(*m) != previous.as_ref()))
                        .or(roots.first())
                        .map(|(_, _, m)| (*m).clone())
                } else {
                    // Idle/fresh turn or staggered warm arrival: prefer an eligible warm GPU model
                    // first; otherwise fall back to oldest non-previous (or oldest overall).
                    roots
                        .iter()
                        .find(|(_, _, m)| warm_eligible(m.as_str()))
                        .or_else(|| roots.iter().find(|(_, _, m)| Some(*m) != previous.as_ref()))
                        .or(roots.first())
                        .map(|(_, _, m)| (*m).clone())
                }
            } else {
                None
            };
            self.turn = next_model.map(|model| {
                // Resume consecutive `served` count when coalescing back onto the active warm
                // model so staggered arrivals can never evade `max_coalesce_batch`.
                let resumed_served = match &self.last_started {
                    Some((last_m, count)) if last_m == &model => *count,
                    _ => 0,
                };
                Turn {
                    model,
                    served: resumed_served,
                    started: false,
                    cap_rotated_from: cap_rotated.then(|| previous.unwrap_or_default()),
                }
            });
        }

        let turn_model = self.turn.as_ref().map(|t| t.model.as_str());
        ready.sort_by_key(|record| match models.get(&record.id) {
            None => 0,
            Some((_, m)) if Some(m.as_str()) == turn_model => 1,
            Some(_) => 2,
        });
        self.models = models;
        ready
    }

    /// Job `run` started: advance its turn counter and charge one skip against any older waiting
    /// job of a different model so starvation caps trigger deterministically.
    pub(crate) fn started(&mut self, run: &Execution) {
        let Some((started_seq, started_model)) = self.models.get(&run.id).cloned() else {
            return;
        };
        match self.turn.as_mut() {
            Some(turn) if turn.model == started_model => {
                turn.started = true;
                turn.served = turn.served.saturating_add(1);
                turn.cap_rotated_from = None;
                self.last_started = Some((started_model.clone(), turn.served));
            }
            _ => {
                let next_count = match &self.last_started {
                    Some((last_m, count)) if last_m == &started_model => count.saturating_add(1),
                    _ => 1,
                };
                self.turn = Some(Turn {
                    model: started_model.clone(),
                    served: next_count,
                    started: true,
                    cap_rotated_from: None,
                });
                self.last_started = Some((started_model.clone(), next_count));
            }
        }
        // Charge one skip to every older waiting job of another model that `run` overtook.
        for (other_id, (other_seq, other_model)) in &self.models {
            if other_id != &run.id && other_model != &started_model && *other_seq < started_seq {
                let entry = self.skips.entry(other_id.clone()).or_insert(0);
                *entry = entry.saturating_add(1);
            }
        }
        self.skips.remove(&run.id);
        self.waiting_since.remove(&run.id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::journal::{CallMemo, Execution, Invocation, State};

    fn make_exec(id: &str, invocation: Invocation) -> Execution {
        Execution {
            id: id.to_owned(),
            idempotency_key: String::new(),
            invocation,
            submission: None,
            state: State::Queued,
            revision: 0,
            accepted_at_ms: 0,
            finished_at_ms: 0,
            acceptance_boot_id: String::new(),
            collected: false,
            revision_ceiling: 0,
            attempt: 0,
            waiting_reason: None,
            waiting: None,
            place: None,
            process: None,
            cancel_actor: None,
            canceled_before_acceptance: false,
            completed_units: 0,
            progress: None,
            progress_at_ms: 0,
            running_revision: 0,
            starting_at_ms: 0,
            started_at_ms: 0,
            executed_ms: 0,
            width: 0,
            fetched: None,
            needs: None,
            size: None,
            executor: None,
            result: None,
            pending_completion: None,
            failure: None,
            memo: CallMemo::default(),
        }
    }

    fn make_job(seq: u64, model: &str) -> Execution {
        let id = seq.to_string();
        make_exec(
            &id,
            Invocation {
                root: id.clone(),
                degree: 1,
                entrypoint: model.to_owned(),
                ..Invocation::default()
            },
        )
    }

    fn make_child_on_ancestor_gpu(id: &str, root_seq: u64) -> Execution {
        let root = root_seq.to_string();
        make_exec(
            id,
            Invocation {
                parent: root.clone(),
                root,
                family: "fam-1".to_owned(),
                degree: 1,
                entrypoint: "child".to_owned(),
                ..Invocation::default()
            },
        )
    }

    fn model_of(e: &Execution) -> String {
        e.invocation.entrypoint.clone()
    }

    #[test]
    fn warm_gpu_model_wins_idle_queue_to_avoid_unnecessary_eviction() {
        let mut q = Queue::default();
        let warm = HashSet::from(["A".to_owned()]);
        // Model A sits warm on GPU; [B_1 (seq 1), A_2 (seq 2)] arrive.
        let ready = vec![make_job(1, "B"), make_job(2, "A")];
        let ordered = q.order(ready, &warm, model_of);
        let ids: Vec<&str> = ordered.iter().map(|e| e.id.as_str()).collect();
        assert_eq!(ids, vec!["2", "1"], "warm model A (id=2) must run before cold B (id=1)");
    }

    #[test]
    fn staggered_mixed_burst_coalesces_to_minimum_three_swaps() {
        let mut q = Queue::default();
        let t0 = Instant::now();

        // t=0: A_1 (seq 1) starts on cold GPU.
        let r0 = q.order_at(vec![make_job(1, "A")], &HashSet::new(), t0, model_of);
        assert_eq!(r0[0].id, "1");
        q.started(&r0[0]);

        // t=2s: while A_1 ran, mixed burst [B1(2), A2(3), C1(4), B2(5), D1(6), A3(7), C2(8)] arrived.
        let mut remaining = vec![
            make_job(2, "B"),
            make_job(3, "A"),
            make_job(4, "C"),
            make_job(5, "B"),
            make_job(6, "D"),
            make_job(7, "A"),
            make_job(8, "C"),
        ];
        let mut warm = HashSet::from(["A".to_owned()]);
        let mut executed = vec!["1".to_owned()];
        let mut executed_models = vec!["A".to_owned()];
        let t1 = t0 + Duration::from_secs(2);

        while !remaining.is_empty() {
            let ordered = q.order_at(remaining, &warm, t1, model_of);
            let next = ordered[0].clone();
            let next_model = model_of(&next);
            q.started(&next);
            executed.push(next.id.clone());
            executed_models.push(next_model.clone());
            warm = HashSet::from([next_model]);
            remaining = ordered.into_iter().skip(1).collect();
        }

        assert_eq!(executed, vec!["1", "3", "7", "2", "5", "4", "8", "6"]);
        let swaps = executed_models
            .windows(2)
            .filter(|w| w[0] != w[1])
            .count();
        assert_eq!(swaps, 3, "4 models must execute in exactly 3 swaps");
    }

    #[test]
    fn starvation_cap_forces_switch_under_continuous_same_model_stream() {
        let mut q = Queue::with_caps(4, 4, Duration::from_secs(60));
        let t0 = Instant::now();

        // A1 (1) starts, then B1 (2) waits while A2..A6 (3..7) arrive continuously.
        let r0 = q.order_at(vec![make_job(1, "A")], &HashSet::new(), t0, model_of);
        q.started(&r0[0]);

        let mut remaining = vec![
            make_job(2, "B"),
            make_job(3, "A"),
            make_job(4, "A"),
            make_job(5, "A"),
            make_job(6, "A"),
            make_job(7, "A"),
        ];
        let warm = HashSet::from(["A".to_owned()]);
        let mut order_run = vec!["1".to_owned()];

        for _ in 0..7 {
            if remaining.is_empty() {
                break;
            }
            let ordered = q.order_at(remaining, &warm, t0 + Duration::from_secs(1), model_of);
            let next = ordered[0].clone();
            q.started(&next);
            order_run.push(next.id.clone());
            remaining = ordered.into_iter().skip(1).collect();
        }

        let b_pos = order_run
            .iter()
            .position(|id| id == "2")
            .expect("B1 (id=2) must execute");
        assert_eq!(
            b_pos, 4,
            "after max_coalesce_batch=4 jobs of A (1,3,4,5), B1 (2) MUST run next; got {order_run:?}"
        );
    }

    #[test]
    fn age_starvation_cap_forces_switch_even_after_one_slow_job() {
        let mut q = Queue::with_caps(4, 4, Duration::from_secs(60));
        let t0 = Instant::now();

        // A1 (1) starts; B1 (2) and A2 (3) arrive at t0.
        let r0 = q.order_at(
            vec![make_job(1, "A"), make_job(2, "B"), make_job(3, "A")],
            &HashSet::new(),
            t0,
            model_of,
        );
        assert_eq!(r0[0].id, "1");
        q.started(&r0[0]);

        // 65 seconds later, A1 finishes; B1 (2) exceeded max_starve_age (60s) and MUST run before A2 (3).
        let ordered = q.order_at(
            vec![make_job(2, "B"), make_job(3, "A")],
            &HashSet::from(["A".to_owned()]),
            t0 + Duration::from_secs(65),
            model_of,
        );
        assert_eq!(
            ordered[0].id, "2",
            "B1 (id=2) waited 65s >= 60s cap and must not be overtaken by warm A2 (id=3)"
        );
    }

    #[test]
    fn ancestor_gpu_child_calls_always_precede_queued_jobs() {
        let mut q = Queue::default();
        let warm = HashSet::from(["A".to_owned()]);
        let ready = vec![
            make_job(1, "B"),
            make_job(2, "A"),
            make_child_on_ancestor_gpu("child1", 0),
        ];
        let ordered = q.order(ready, &warm, model_of);
        assert_eq!(ordered[0].id, "child1");
        assert_eq!(ordered[1].id, "2");
        assert_eq!(ordered[2].id, "1");
    }

    #[test]
    fn staggered_warm_arrival_preempts_unstarted_cold_turn_but_respects_batch_cap() {
        let mut q = Queue::with_caps(4, 4, Duration::from_secs(60));
        let t0 = Instant::now();
        let warm_a = HashSet::from(["A".to_owned()]);

        // t=0: A1 starts on GPU 0.
        let r0 = q.order_at(vec![make_job(1, "A")], &HashSet::new(), t0, model_of);
        assert_eq!(r0[0].id, "1");
        q.started(&r0[0]);

        // t=2.00s: B1 arrives first while A1 is still running -> `order` runs with only B1 ready.
        let r1 = q.order_at(vec![make_job(2, "B")], &warm_a, t0 + Duration::from_millis(2000), model_of);
        assert_eq!(r1[0].id, "2");
        // Note: B1 did NOT start (GPU 0 still busy running A1).

        // t=2.05s (50ms later): A2 arrives while A1 is still running -> unstarted cold turn B MUST
        // yield to warm model A so A2 runs before B1!
        let r2 = q.order_at(
            vec![make_job(2, "B"), make_job(3, "A")],
            &warm_a,
            t0 + Duration::from_millis(2050),
            model_of,
        );
        assert_eq!(
            r2[0].id, "3",
            "staggered warm arrival A2 (id=3) must coalesce ahead of unstarted cold B1 (id=2)"
        );
        q.started(&r2[0]);

        // Now run A3 and A4 (total consecutive A served = 4 == max_coalesce_batch).
        for seq in [4u64, 5] {
            let r = q.order_at(
                vec![make_job(2, "B"), make_job(seq, "A")],
                &warm_a,
                t0 + Duration::from_millis(2100 + seq * 10),
                model_of,
            );
            assert_eq!(r[0].id, seq.to_string());
            q.started(&r[0]);
        }

        // Next, B1 is alone for a dispatch tick, then A5 arrives 50ms later: because A already hit
        // max_coalesce_batch (4), A5 MUST NOT preempt B1!
        let _ = q.order_at(vec![make_job(2, "B")], &warm_a, t0 + Duration::from_millis(2300), model_of);
        let r_capped = q.order_at(
            vec![make_job(2, "B"), make_job(6, "A")],
            &warm_a,
            t0 + Duration::from_millis(2350),
            model_of,
        );
        assert_eq!(
            r_capped[0].id, "2",
            "after max_coalesce_batch=4 consecutive A runs, staggered A5 must NOT preempt B1"
        );
    }
}

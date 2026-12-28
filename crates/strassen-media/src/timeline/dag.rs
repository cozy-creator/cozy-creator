//! Topological wave scheduler and deterministic 5-tier cycle elimination for
//! `video_timeline` v2 (`cl-1845` §3).
use std::collections::{BTreeMap, BTreeSet};

use serde::Serialize;

use super::{
    ShotRef, Timeline, extract_bracketed_mentions, name_key, parse_inline_frame_mention,
    unwrap_single_mention,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DepKind {
    ContinueMotion { carried_frames: u32 },
    KeyframeRef { keyframe_index: usize, selector: String },
    TrayRef { ref_index: usize, selector: String },
    PromptRef { selector: String },
}

impl DepKind {
    /// Visual-intent strength (smaller = break first in Tier 2 & Tier 4):
    /// `ContinueMotion (0) < TrayRef (1) < PromptRef (2) < KeyframeRef (3)`.
    fn strength(&self) -> u8 {
        match self {
            Self::ContinueMotion { .. } => 0,
            Self::TrayRef { .. } => 1,
            Self::PromptRef { .. } => 2,
            Self::KeyframeRef { .. } => 3,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DepEdge {
    /// Upstream shot that must finish first.
    pub from_shot: String,
    /// Downstream shot that consumes `from_shot`.
    pub to_shot: String,
    pub kind: DepKind,
    /// JSON field path in `video_timeline` for diagnostics / self-correction.
    pub field_path: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Schedule {
    /// Parallel execution waves: every shot in `waves[w]` has all upstream deps in `waves[0..w]`.
    pub waves: Vec<Vec<String>>,
    /// All dependency edges (used for UI hover arcs & blast-radius highlight).
    pub edges: Vec<DepEdge>,
    /// Flat deterministic execution order.
    pub order: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CycleError {
    /// Elementary cycle `[s_0, s_1, ..., s_{k-1}, s_0]` (length-1 self-loop is `[s_0, s_0]`).
    pub cycle_shots: Vec<String>,
    /// Every dependency edge connecting consecutive shots in `cycle_shots`.
    pub participating_edges: Vec<DepEdge>,
    /// Suggested single edge to eliminate according to the 5-tier deterministic priority.
    pub suggested_break: Option<DepEdge>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct BrokenConstraint {
    pub from_shot: String,
    pub to_shot: String,
    pub kind: DepKind,
    pub field_path: String,
    pub reason: String,
}

impl Timeline {
    /// Extract all intra-timeline shot dependency edges (`continue_from`, `refs`, `keyframes`, `prompt`).
    /// Editorial playback order NEVER adds dependency edges.
    pub fn dependency_edges(&self) -> Vec<DepEdge> {
        let canonical_by_key: BTreeMap<String, String> = self
            .shots
            .iter()
            .map(|s| (name_key(&s.id), s.id.clone()))
            .collect();
        let mut edges = Vec::new();
        for (si, shot) in self.shots.iter().enumerate() {
            if let Some(cf) = &shot.continue_from
                && let Some(from_id) = canonical_by_key.get(&name_key(&cf.shot_id))
            {
                edges.push(DepEdge {
                    from_shot: from_id.clone(),
                    to_shot: shot.id.clone(),
                    kind: DepKind::ContinueMotion {
                        carried_frames: cf.carried_frames,
                    },
                    field_path: format!("shots[{si}].continue_from"),
                });
            }
            for (ri, r) in shot.refs.iter().enumerate() {
                match r {
                    ShotRef::ShotFrame { shot_id, selector, .. } => {
                        if let Some(from_id) = canonical_by_key.get(&name_key(shot_id)) {
                            edges.push(DepEdge {
                                from_shot: from_id.clone(),
                                to_shot: shot.id.clone(),
                                kind: DepKind::TrayRef {
                                    ref_index: ri,
                                    selector: selector.selector_text(),
                                },
                                field_path: format!("shots[{si}].refs[{ri}]"),
                            });
                        }
                    }
                    ShotRef::ShotAnchor(anchor) => {
                        if let Some(from_id) = canonical_by_key.get(&name_key(&anchor.from_shot)) {
                            edges.push(DepEdge {
                                from_shot: from_id.clone(),
                                to_shot: shot.id.clone(),
                                kind: DepKind::TrayRef {
                                    ref_index: ri,
                                    selector: anchor.selector_summary(),
                                },
                                field_path: format!("shots[{si}].refs[{ri}]"),
                            });
                        }
                    }
                    ShotRef::Mention { mention, .. } => {
                        if let Some(inner) = unwrap_single_mention(mention)
                            && let Some(parsed) = parse_inline_frame_mention(inner)
                            && let Some(from_id) = canonical_by_key.get(&name_key(parsed.name))
                            && (parsed.selector.is_some() || (parsed.auto_time && parsed.cutout_subject.is_some()))
                        {
                            let selector = parsed
                                .selector
                                .map(|s| s.selector_text())
                                .unwrap_or_else(|| {
                                    format!("auto#cutout:{}", parsed.cutout_subject.unwrap_or_default())
                                });
                            edges.push(DepEdge {
                                from_shot: from_id.clone(),
                                to_shot: shot.id.clone(),
                                kind: DepKind::TrayRef {
                                    ref_index: ri,
                                    selector,
                                },
                                field_path: format!("shots[{si}].refs[{ri}].mention"),
                            });
                        }
                    }
                    ShotRef::Digest { .. } => {}
                }
            }
            for (ki, kf) in shot.keyframes.iter().enumerate() {
                if let Some(inner) = unwrap_single_mention(&kf.image)
                    && let Some(parsed) = parse_inline_frame_mention(inner)
                    && let Some(sel) = parsed.selector
                    && let Some(from_id) = canonical_by_key.get(&name_key(parsed.name))
                {
                    edges.push(DepEdge {
                        from_shot: from_id.clone(),
                        to_shot: shot.id.clone(),
                        kind: DepKind::KeyframeRef {
                            keyframe_index: ki,
                            selector: sel.selector_text(),
                        },
                        field_path: format!("shots[{si}].keyframes[{ki}].image"),
                    });
                }
            }
            for inner in extract_bracketed_mentions(&shot.prompt) {
                if let Some(parsed) = parse_inline_frame_mention(inner)
                    && let Some(from_id) = canonical_by_key.get(&name_key(parsed.name))
                    && (parsed.selector.is_some() || (parsed.auto_time && parsed.cutout_subject.is_some()))
                {
                    let selector = parsed
                        .selector
                        .map(|s| s.selector_text())
                        .unwrap_or_else(|| {
                            format!("auto#cutout:{}", parsed.cutout_subject.unwrap_or_default())
                        });
                    edges.push(DepEdge {
                        from_shot: from_id.clone(),
                        to_shot: shot.id.clone(),
                        kind: DepKind::PromptRef { selector },
                        field_path: format!("shots[{si}].prompt"),
                    });
                }
            }
        }
        edges
    }

    /// Deterministic sort key `(earliest_clip_at.unwrap_or(u32::MAX), shot_id)` for wave ordering
    /// and Tier-5 cycle tie-breaking.
    fn shot_sort_keys(&self) -> BTreeMap<String, (u32, String)> {
        let mut earliest: BTreeMap<String, u32> = BTreeMap::new();
        for clip in &self.clips {
            let key = name_key(&clip.shot_id);
            earliest
                .entry(key)
                .and_modify(|at| *at = (*at).min(clip.at))
                .or_insert(clip.at);
        }
        self.shots
            .iter()
            .map(|s| {
                let at = earliest.get(&name_key(&s.id)).copied().unwrap_or(u32::MAX);
                (s.id.clone(), (at, s.id.clone()))
            })
            .collect()
    }

    /// Compute parallel execution waves via Kahn's algorithm, decoupled from editorial playback order.
    /// Returns exact elementary `CycleError` diagnostics when any dependency cycle exists.
    pub fn schedule(&self) -> std::result::Result<Schedule, CycleError> {
        let edges = self.dependency_edges();
        let sort_keys = self.shot_sort_keys();

        // Deduplicate unique `(from_shot, to_shot)` directed arcs.
        let mut in_degree: BTreeMap<String, usize> =
            self.shots.iter().map(|s| (s.id.clone(), 0)).collect();
        let mut downstream: BTreeMap<String, BTreeSet<String>> =
            self.shots.iter().map(|s| (s.id.clone(), BTreeSet::new())).collect();
        let mut unique_arcs: BTreeSet<(String, String)> = BTreeSet::new();

        for edge in &edges {
            if unique_arcs.insert((edge.from_shot.clone(), edge.to_shot.clone())) {
                if let Some(deg) = in_degree.get_mut(&edge.to_shot) {
                    *deg += 1;
                }
                if let Some(ds) = downstream.get_mut(&edge.from_shot) {
                    ds.insert(edge.to_shot.clone());
                }
            }
        }

        let mut wave: Vec<String> = in_degree
            .iter()
            .filter(|(_, deg)| **deg == 0)
            .map(|(id, _)| id.clone())
            .collect();
        wave.sort_by(|a, b| sort_keys[a].cmp(&sort_keys[b]));

        let mut waves = Vec::new();
        let mut order = Vec::with_capacity(self.shots.len());
        let mut placed = BTreeSet::new();

        while !wave.is_empty() {
            let mut next_wave = Vec::new();
            for u in &wave {
                placed.insert(u.clone());
                order.push(u.clone());
            }
            for u in &wave {
                if let Some(neighbors) = downstream.get(u) {
                    for v in neighbors {
                        if let Some(deg) = in_degree.get_mut(v) {
                            *deg = deg.saturating_sub(1);
                            if *deg == 0 {
                                next_wave.push(v.clone());
                            }
                        }
                    }
                }
            }
            waves.push(wave);
            next_wave.sort_by(|a, b| sort_keys[a].cmp(&sort_keys[b]));
            wave = next_wave;
        }

        if order.len() == in_degree.len() {
            return Ok(Schedule { waves, edges, order });
        }

        // Exact elementary cycle extraction among unplaced nodes.
        let unplaced: BTreeSet<String> = in_degree
            .keys()
            .filter(|id| !placed.contains(*id))
            .cloned()
            .collect();

        // Start from the unplaced node with minimum sort_key. Walk upstream/downstream restricted
        // to unplaced nodes that have an outgoing edge inside `unplaced` (every node in a cycle
        // has in-degree >= 1 in the unplaced subgraph; walking upstream guarantees we never hit
        // a sink leaf attached downstream of a cycle!).
        let mut upstream_unplaced: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for (u, v) in &unique_arcs {
            if unplaced.contains(u) && unplaced.contains(v) {
                upstream_unplaced.entry(v.clone()).or_default().push(u.clone());
            }
        }
        for preds in upstream_unplaced.values_mut() {
            preds.sort_by(|a, b| sort_keys.get(a).cmp(&sort_keys.get(b)));
        }

        let Some(start) = unplaced
            .iter()
            .min_by(|a, b| sort_keys.get(*a).cmp(&sort_keys.get(*b)))
            .cloned()
        else {
            return Ok(Schedule { waves, edges, order });
        };

        let mut stack = vec![start];
        let cycle_shots = loop {
            let Some(cur) = stack.last() else {
                break Vec::new();
            };
            let Some(prev) = upstream_unplaced
                .get(cur)
                .and_then(|preds| preds.first())
                .cloned()
            else {
                let mut forward: Vec<String> = stack.into_iter().rev().collect();
                if let Some(first) = forward.first().cloned() {
                    forward.push(first);
                }
                break forward;
            };
            if let Some(pos) = stack.iter().position(|n| n == &prev) {
                // `stack` walked backwards (`to -> from`), so reverse `stack[pos..]` to get
                // forward dependency direction `[s_0 -> s_1 -> ... -> s_0]`.
                let mut forward: Vec<String> = stack[pos..].iter().rev().cloned().collect();
                forward.push(forward[0].clone());
                break forward;
            }
            stack.push(prev);
        };

        let cycle_arcs: BTreeSet<(String, String)> = cycle_shots
            .windows(2)
            .map(|w| (w[0].clone(), w[1].clone()))
            .collect();

        let participating_edges: Vec<DepEdge> = edges
            .iter()
            .filter(|e| cycle_arcs.contains(&(e.from_shot.clone(), e.to_shot.clone())))
            .cloned()
            .collect();

        let suggested_break = self
            .pick_cycle_arc_to_break(&cycle_shots, &participating_edges, None)
            .and_then(|(u, v, _)| {
                participating_edges
                    .iter()
                    .find(|e| e.from_shot == u && e.to_shot == v)
                    .cloned()
            });

        Err(CycleError {
            cycle_shots,
            participating_edges,
            suggested_break,
        })
    }

    /// Deterministically eliminate conflicting constraints on UI edit/reorder using the
    /// strict 5-tier priority (`cl-1845` §3.2) until the timeline DAG is acyclic.
    pub fn break_cycles(&mut self, prior: Option<&Timeline>) -> Vec<BrokenConstraint> {
        let mut broken = Vec::new();
        let max_iters = self.dependency_edges().len().saturating_add(1);
        for _ in 0..max_iters {
            let Err(cycle) = self.schedule() else {
                break;
            };
            let Some((u, v, reason)) =
                self.pick_cycle_arc_to_break(&cycle.cycle_shots, &cycle.participating_edges, prior)
            else {
                break;
            };
            let dropped = self.remove_arc_constraints(&u, &v, &reason);
            if dropped.is_empty() {
                break;
            }
            broken.extend(dropped);
        }
        broken
    }

    /// Transitive downstream closure including `root_shot_id` itself (what re-renders when
    /// `root_shot_id` is regenerated).
    pub fn downstream_closure(&self, root_shot_id: &str) -> BTreeSet<String> {
        let Some(root) = self.shot(root_shot_id) else {
            return BTreeSet::new();
        };
        let edges = self.dependency_edges();
        let mut adj: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for edge in edges {
            adj.entry(edge.from_shot).or_default().push(edge.to_shot);
        }
        let mut visited = BTreeSet::new();
        let mut stack = vec![root.id.clone()];
        while let Some(cur) = stack.pop() {
            if visited.insert(cur.clone())
                && let Some(nexts) = adj.get(&cur)
            {
                stack.extend(nexts.iter().cloned());
            }
        }
        visited
    }

    /// Transitive upstream prerequisites of `target_shot_id` (excluding `target_shot_id` itself),
    /// ordered according to `schedule().order` so prerequisites execute strictly before dependents.
    pub fn upstream_closure(&self, target_shot_id: &str) -> Vec<String> {
        let Some(target) = self.shot(target_shot_id) else {
            return Vec::new();
        };
        let edges = self.dependency_edges();
        let mut rev_adj: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for edge in edges {
            rev_adj.entry(edge.to_shot).or_default().push(edge.from_shot);
        }
        let mut needed = BTreeSet::new();
        let mut stack = vec![target.id.clone()];
        while let Some(cur) = stack.pop() {
            if let Some(preds) = rev_adj.get(&cur) {
                for p in preds {
                    if p != &target.id && needed.insert(p.clone()) {
                        stack.push(p.clone());
                    }
                }
            }
        }
        if let Ok(sched) = self.schedule() {
            sched.order.into_iter().filter(|id| needed.contains(id)).collect()
        } else {
            needed.into_iter().collect()
        }
    }

    /// Upstream dependency edges targeting `shot_id`.
    pub fn upstream_edges(&self, shot_id: &str) -> Vec<DepEdge> {
        let key = name_key(shot_id);
        self.dependency_edges()
            .into_iter()
            .filter(|e| name_key(&e.to_shot) == key)
            .collect()
    }

    /// Maximum `carried_frames` required by any downstream `continue_from` consumer of `shot_id`
    /// (at least 22 so exported tail latents always satisfy standard continuation).
    pub fn max_downstream_carried_frames(&self, shot_id: &str) -> u32 {
        let key = name_key(shot_id);
        self.shots
            .iter()
            .filter_map(|s| s.continue_from.as_ref())
            .filter(|cf| name_key(&cf.shot_id) == key)
            .map(|cf| cf.carried_frames)
            .max()
            .unwrap_or(22)
            .max(22)
    }

    /// Rank every directed arc `(u, v)` in `cycle_shots` using the exact 5-tier priority
    /// (`cl-1845` §3.2) and return the highest-priority arc to eliminate plus a human reason.
    fn pick_cycle_arc_to_break(
        &self,
        cycle_shots: &[String],
        cycle_edges: &[DepEdge],
        prior: Option<&Timeline>,
    ) -> Option<(String, String, String)> {
        let sort_keys = self.shot_sort_keys();
        let prior_arcs: BTreeSet<(String, String)> = prior
            .map(|p| {
                p.dependency_edges()
                    .into_iter()
                    .map(|e| (name_key(&e.from_shot), name_key(&e.to_shot)))
                    .collect()
            })
            .unwrap_or_default();

        let mut unique_arcs: Vec<(String, String)> = Vec::new();
        for pair in cycle_shots.windows(2) {
            let arc = (pair[0].clone(), pair[1].clone());
            if !unique_arcs.contains(&arc) {
                unique_arcs.push(arc);
            }
        }

        type BreakRank = (
            u8,
            u8,
            std::cmp::Reverse<(u32, String)>,
            std::cmp::Reverse<(u32, String)>,
        );
        let mut best: Option<(BreakRank, String, String, String)> = None;

        for (u, v) in unique_arcs {
            let arc_edges: Vec<&DepEdge> = cycle_edges
                .iter()
                .filter(|e| e.from_shot == u && e.to_shot == v)
                .collect();
            if arc_edges.is_empty() {
                continue;
            }
            let solely_continue = arc_edges
                .iter()
                .all(|e| matches!(e.kind, DepKind::ContinueMotion { .. }));
            let is_newly_added = prior.is_some()
                && !prior_arcs.contains(&(name_key(&u), name_key(&v)));
            let max_strength = arc_edges.iter().map(|e| e.kind.strength()).max().unwrap_or(3);
            let min_strength = arc_edges.iter().map(|e| e.kind.strength()).min().unwrap_or(3);

            // Smaller `(tier, sub_rank, Reverse(sort_key(v)), Reverse(sort_key(u)))` wins!
            let (tier, sub_rank, reason) = if solely_continue && !self.are_adjoining_on_same_track(&u, &v) {
                (
                    1u8,
                    0u8,
                    format!(
                        "Converted severed continuation `{u}` -> `{v}` to a hard cut (no longer adjoining on the same track)."
                    ),
                )
            } else if is_newly_added {
                (
                    2u8,
                    min_strength,
                    format!(
                        "Removed newly added dependency `{u}` -> `{v}` that closed a cycle."
                    ),
                )
            } else if solely_continue {
                (
                    3u8,
                    0u8,
                    format!(
                        "Converted continuation `{u}` -> `{v}` to a hard cut to break cycle."
                    ),
                )
            } else {
                (
                    4u8,
                    max_strength,
                    format!(
                        "Removed visual reference dependency `{u}` -> `{v}` to break cycle."
                    ),
                )
            };

            let key_v = sort_keys
                .get(&v)
                .cloned()
                .unwrap_or((u32::MAX, v.clone()));
            let key_u = sort_keys
                .get(&u)
                .cloned()
                .unwrap_or((u32::MAX, u.clone()));
            let rank = (tier, sub_rank, std::cmp::Reverse(key_v), std::cmp::Reverse(key_u));
            if best.as_ref().is_none_or(|(best_rank, ..)| rank < *best_rank) {
                best = Some((rank, u, v, reason));
            }
        }

        best.map(|(_, u, v, reason)| (u, v, reason))
    }

    /// True iff there exist clips `clip_u` and `clip_v` on the same track with
    /// `clip_u.at + clip_u.len() == clip_v.at`.
    fn are_adjoining_on_same_track(&self, u: &str, v: &str) -> bool {
        let u_key = name_key(u);
        let v_key = name_key(v);
        for cu in self.clips.iter().filter(|c| name_key(&c.shot_id) == u_key) {
            let u_end = cu.end_at();
            if self
                .clips
                .iter()
                .any(|cv| name_key(&cv.shot_id) == v_key && cv.track == cu.track && cv.at == u_end)
            {
                return true;
            }
        }
        false
    }

    /// Remove every dependency edge from `from_shot` to `to_shot` (`continue_from`, `refs`,
    /// `keyframes`, and `<from_shot:...>` tokens in `prompt`).
    fn remove_arc_constraints(
        &mut self,
        from_shot: &str,
        to_shot: &str,
        reason: &str,
    ) -> Vec<BrokenConstraint> {
        let from_key = name_key(from_shot);
        let to_key = name_key(to_shot);
        let Some(si) = self.shots.iter().position(|s| name_key(&s.id) == to_key) else {
            return Vec::new();
        };
        let shot = &mut self.shots[si];
        let mut dropped = Vec::new();

        if let Some(cf) = &shot.continue_from
            && name_key(&cf.shot_id) == from_key
        {
            let carried_frames = cf.carried_frames;
            shot.continue_from = None;
            dropped.push(BrokenConstraint {
                from_shot: from_shot.to_owned(),
                to_shot: shot.id.clone(),
                kind: DepKind::ContinueMotion { carried_frames },
                field_path: format!("shots[{si}].continue_from"),
                reason: reason.to_owned(),
            });
        }

        let mut kept_refs = Vec::with_capacity(shot.refs.len());
        for (ri, r) in std::mem::take(&mut shot.refs).into_iter().enumerate() {
            let matched = match &r {
                ShotRef::ShotFrame { shot_id, selector, .. } if name_key(shot_id) == from_key => {
                    Some((selector.selector_text(), format!("shots[{si}].refs[{ri}]")))
                }
                ShotRef::ShotAnchor(anchor) if name_key(&anchor.from_shot) == from_key => {
                    Some((anchor.selector_summary(), format!("shots[{si}].refs[{ri}]")))
                }
                ShotRef::Mention { mention, .. } => unwrap_single_mention(mention)
                    .and_then(parse_inline_frame_mention)
                    .and_then(|p| {
                        if name_key(p.name) != from_key {
                            return None;
                        }
                        if let Some(sel) = p.selector {
                            Some((sel.selector_text(), format!("shots[{si}].refs[{ri}].mention")))
                        } else if p.auto_time && p.cutout_subject.is_some() {
                            Some((
                                format!("auto#cutout:{}", p.cutout_subject.unwrap_or_default()),
                                format!("shots[{si}].refs[{ri}].mention"),
                            ))
                        } else {
                            None
                        }
                    }),
                _ => None,
            };
            if let Some((selector, field_path)) = matched {
                dropped.push(BrokenConstraint {
                    from_shot: from_shot.to_owned(),
                    to_shot: shot.id.clone(),
                    kind: DepKind::TrayRef { ref_index: ri, selector },
                    field_path,
                    reason: reason.to_owned(),
                });
            } else {
                kept_refs.push(r);
            }
        }
        shot.refs = kept_refs;

        let mut kept_kfs = Vec::with_capacity(shot.keyframes.len());
        for (ki, kf) in std::mem::take(&mut shot.keyframes).into_iter().enumerate() {
            let matched = unwrap_single_mention(&kf.image)
                .and_then(parse_inline_frame_mention)
                .and_then(|p| {
                    (name_key(p.name) == from_key)
                        .then_some(p.selector)
                        .flatten()
                        .map(|sel| sel.selector_text())
                });
            if let Some(selector) = matched {
                dropped.push(BrokenConstraint {
                    from_shot: from_shot.to_owned(),
                    to_shot: shot.id.clone(),
                    kind: DepKind::KeyframeRef { keyframe_index: ki, selector },
                    field_path: format!("shots[{si}].keyframes[{ki}].image"),
                    reason: reason.to_owned(),
                });
            } else {
                kept_kfs.push(kf);
            }
        }
        shot.keyframes = kept_kfs;

        let (stripped_prompt, removed_selectors) = strip_shot_mentions(&shot.prompt, &from_key);
        if !removed_selectors.is_empty() {
            shot.prompt = stripped_prompt;
            for selector in removed_selectors {
                dropped.push(BrokenConstraint {
                    from_shot: from_shot.to_owned(),
                    to_shot: shot.id.clone(),
                    kind: DepKind::PromptRef { selector },
                    field_path: format!("shots[{si}].prompt"),
                    reason: reason.to_owned(),
                });
            }
        }

        dropped
    }
}

/// Remove every `<from_shot:selector>` mention from `text`, returning cleaned text and removed selectors.
fn strip_shot_mentions(text: &str, from_key: &str) -> (String, Vec<String>) {
    let mut out = String::with_capacity(text.len());
    let mut removed = Vec::new();
    let mut rest = text;
    while let Some(open) = rest.find('<') {
        let after = &rest[open + 1..];
        let inner = after
            .find(['<', '>', '\n'])
            .filter(|&end| end > 0 && after.as_bytes()[end] == b'>')
            .map(|end| &after[..end]);
        if let Some(inner) = inner
            && let Some(parsed) = parse_inline_frame_mention(inner)
            && name_key(parsed.name) == from_key
            && (parsed.selector.is_some() || (parsed.auto_time && parsed.cutout_subject.is_some()))
        {
            out.push_str(&rest[..open]);
            removed.push(
                parsed
                    .selector
                    .map(|s| s.selector_text())
                    .unwrap_or_else(|| format!("auto#cutout:{}", parsed.cutout_subject.unwrap_or_default())),
            );
            rest = &after[inner.len() + 1..];
        } else {
            out.push_str(&rest[..=open]);
            rest = after;
        }
    }
    out.push_str(rest);
    if !removed.is_empty() {
        // Collapse double spaces left behind by token removal without altering newlines.
        let mut cleaned = String::with_capacity(out.len());
        let mut prev_space = false;
        for ch in out.chars() {
            if ch == ' ' {
                if !prev_space {
                    cleaned.push(ch);
                }
                prev_space = true;
            } else {
                prev_space = false;
                cleaned.push(ch);
            }
        }
        return (cleaned.trim().to_owned(), removed);
    }
    (out, removed)
}

//! Topological wave scheduler and cycle detection for `video_timeline` v2 (`cl-1845` §3).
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
    /// Suggested single edge to eliminate to break the cycle.
    pub suggested_break: Option<DepEdge>,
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
                    ShotRef::Mention { mention, .. } => {
                        if let Some(inner) = unwrap_single_mention(mention)
                            && let Some(parsed) = parse_inline_frame_mention(inner)
                            && let Some(sel) = parsed.selector
                            && let Some(from_id) = canonical_by_key.get(&name_key(parsed.name))
                        {
                            edges.push(DepEdge {
                                from_shot: from_id.clone(),
                                to_shot: shot.id.clone(),
                                kind: DepKind::TrayRef {
                                    ref_index: ri,
                                    selector: sel.selector_text(),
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
                    && let Some(sel) = parsed.selector
                    && let Some(from_id) = canonical_by_key.get(&name_key(parsed.name))
                {
                    edges.push(DepEdge {
                        from_shot: from_id.clone(),
                        to_shot: shot.id.clone(),
                        kind: DepKind::PromptRef {
                            selector: sel.selector_text(),
                        },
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

        let suggested_break = participating_edges.first().cloned();

        Err(CycleError {
            cycle_shots,
            participating_edges,
            suggested_break,
        })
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
}

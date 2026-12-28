//! Unified Scene & Temporal Continuity (`ContinuityLedger` + `ShotAnchor`) and
//! deterministic pure-Rust audio/frame watch helpers (`cl-1848`).
//!
//! `ContinuityLedger` lives directly inside `Timeline::continuity`, so it automatically
//! participates in Automerge CRDT sync, node-local undo/redo (`cl-1842`), and next-turn
//! user-edit change notifications (`cl-1846`).
use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use super::{FrameSelector, Rate, Timeline, TimelineIssue, is_valid_sha256, name_key};

pub const CONTINUITY_LEDGER_VERSION: u32 = 1;
pub const MAX_CONTINUITY_ENTITIES: usize = 32;
pub const MAX_CONTINUITY_PROPS: usize = 32;
pub const MAX_CONTINUITY_STATE_LOG: usize = 128;
pub const MAX_STATE_LOG_DELTAS: usize = 12;
pub const MAX_CONTINUITY_JSON_BYTES: usize = 32 * 1024;
pub const MAX_ANCHOR_KEY_LEN: usize = 64;
pub const MAX_SLUG_LEN: usize = 48;

fn default_ledger_version() -> u32 {
    CONTINUITY_LEDGER_VERSION
}

/// Who last authored/edited a shot prompt (prevents AI from silently clobbering user prose).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuthorKind {
    User,
    Ai,
}

/// VLM-observed & human-editable spatial/state continuity ledger for a video timeline.
/// Version 1; serialized cleanly inside `Timeline::continuity`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ContinuityLedger {
    /// Schema version (must be `1`).
    #[serde(default = "default_ledger_version")]
    pub version: u32,
    /// Persistent environment, room geometry, lighting, and prop placement.
    pub setting: SettingState,
    /// Tracked characters, animals, and hero props across shots (max 32).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub entities: Vec<EntityState>,
    /// Chronological / topological post-render state deltas observed in actual pixels (max 128).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub state_log: Vec<StateLogEntry>,
    /// Freeform director/user continuity notes; Qwen-4 treats these as authoritative and never overwrites them.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub manual_notes: String,
    /// Monotonic revision bumped on every ledger commit (used for downstream staleness checks).
    #[serde(default)]
    pub revision: u64,
}

impl Default for ContinuityLedger {
    fn default() -> Self {
        Self {
            version: CONTINUITY_LEDGER_VERSION,
            setting: SettingState::default(),
            entities: Vec::new(),
            state_log: Vec::new(),
            manual_notes: String::new(),
            revision: 0,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SettingState {
    /// Concise location identity (e.g. "Warm brick coffee bar, rainy night").
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub location: String,
    /// Spatial axes & landmarks ("Espresso counter along left wall; oak table center-right; glass door rear-left").
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub room_geometry: String,
    /// Key light direction, color temperature, and contrast.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub lighting: String,
    /// Dominant palette & texture cues.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub palette: String,
    /// Baseline room tone / ambience.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub audio_ambience: String,
    /// Tracked set props and their current physical positions/states (max 32).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub props: Vec<PropState>,
    /// Field names locked by the user (e.g. "lighting", "room_geometry", "prop:red_lamp").
    /// Qwen-4 MUST NOT overwrite locked fields; mismatches emit a structured warning instead.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub user_locked: BTreeSet<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PropState {
    pub id: String,
    pub name: String,
    /// Spatial location in room coordinates.
    pub position: String,
    /// Current physical condition.
    pub state: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_updated_shot_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EntityState {
    /// Stable slug (`"paul"`, `"bartender"`, `"tabby_cat"`).
    pub id: String,
    /// Human-readable label.
    pub name: String,
    pub kind: EntityKind,
    /// Whether backed by an external canvas asset or invented on-screen during generation.
    pub origin: EntityOrigin,
    /// Observed visual traits / wardrobe / continuity damage.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub appearance: String,
    /// Last observed spatial blocking & screen-direction state.
    #[serde(default)]
    pub blocking: BlockingState,
    /// Most recent rendered shot where this entity was visibly observed in pixels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_seen_shot_id: Option<String>,
    /// Canonical best anchor key for recovering this entity if invented-in-shot.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_anchor_key: Option<String>,
    /// True when the user explicitly edited or locked this entity entry.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub user_locked: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntityKind {
    Character,
    Animal,
    Prop,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum EntityOrigin {
    /// Backed by a project asset mention (`<Paul>`, `<Hero>`).
    UserReferenced { mention: String },
    /// Invented during video generation (no user reference photo); requires `ShotAnchor(SubjectCutout)` if returning after an absence.
    InventedInShot { shot_id: String, take_id: String },
    /// Pre-render planned placeholder before first pixel observation.
    Planned,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BlockingState {
    /// Relative room position ("behind espresso counter", "seated at center-right booth").
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub position: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screen_side: Option<ScreenSide>,
    /// Gaze/body orientation ("facing screen-right toward door").
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub facing: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScreenSide {
    Left,
    Center,
    Right,
    Offscreen,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StateLogEntry {
    pub shot_id: String,
    pub take_id: String,
    pub observed_at_ms: u64,
    /// Concise 1–2 sentence state transition observed in actual rendered pixels.
    pub summary: String,
    /// Atomic carry-forward facts for downstream shots (max 12).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub deltas: Vec<String>,
    /// Entity IDs actually visible in the rendered pixels of this take.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub visible_entities: Vec<String>,
    /// Entity IDs visible specifically in the final 1 s of this take (drives returning-subject anchor recommendations).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ending_entities: Vec<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub setting_changed: bool,
    pub source: EntrySource,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntrySource {
    VlmObserved,
    UserEdited,
}

/// Unified cross-shot visual anchor living directly inside `Shot.refs` (`ShotRef::ShotAnchor`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShotAnchor {
    /// Reference key used verbatim in the shot's prompt (`<bar_layout>`, `<bartender>`).
    pub key: String,
    /// Upstream shot ID in this same timeline (adds a first-class DAG edge `from_shot -> this_shot`).
    pub from_shot: String,
    /// Optional pinned upstream take ID; `None` tracks `from_shot`'s current approved/active take.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub take_id: Option<String>,
    /// Timestamp or automatic search window within `from_shot`.
    pub at: AnchorTime,
    /// Extraction mode: ~5 ms CPU full-frame vs. GPU subject cutout / clean background.
    pub mode: AnchorMode,
    /// Exact MiniMax-H3 semantic conditioning role (maps directly to `prompt_format.rs`).
    pub role: AnchorRole,
    /// Concise visual description carried into MiniMax-H3 `subject_definitions`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub description: String,
    /// Cached resolved image digest (content-addressed; invalidated when upstream video sha256 changes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolved_sha256: Option<String>,
    /// Upstream video digest that `resolved_sha256` was derived from (for O(1) staleness detection).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolved_from_video_sha256: Option<String>,
    pub added_by: AnchorAuthor,
}

impl ShotAnchor {
    /// True when the cached anchor image must be (re-)extracted because no digest is cached or
    /// the upstream shot's active video digest has changed.
    pub fn is_stale(&self, upstream_video_sha256: &str) -> bool {
        self.resolved_sha256.is_none()
            || self.resolved_from_video_sha256.as_deref() != Some(upstream_video_sha256)
    }

    /// Compact selector string for DAG edge diagnostics and cache keys.
    pub fn selector_summary(&self) -> String {
        let time = match &self.at {
            AnchorTime::Seconds { at_s } => format!("{at_s}s"),
            AnchorTime::Frame { frame } => frame.to_string(),
            AnchorTime::Last => "last".to_owned(),
            AnchorTime::Auto { from_s, until_s } => match (from_s, until_s) {
                (Some(f), Some(u)) => format!("auto({f}..{u}s)"),
                (Some(f), None) => format!("auto({f}..s)"),
                (None, Some(u)) => format!("auto(..{u}s)"),
                (None, None) => "auto".to_owned(),
            },
        };
        match &self.mode {
            AnchorMode::Frame => time,
            AnchorMode::SubjectCutout { subject } => format!("{time}#cutout:{subject}"),
            AnchorMode::CleanBackground { .. } => format!("{time}#background"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum AnchorTime {
    /// Exact timestamp in seconds (`<seg1:7.2s>`).
    Seconds { at_s: f64 },
    /// Exact 0-based frame index (`<seg1:172>`).
    Frame { frame: u32 },
    /// Final frame of the upstream shot (`<seg1:last>`).
    Last,
    /// Automatic best-frame selection over `[from_s, until_s]` (defaults to entire shot).
    /// Valid only for `SubjectCutout` / `CleanBackground`.
    Auto {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        from_s: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        until_s: Option<f64>,
    },
}

impl AnchorTime {
    /// Convert concrete single-frame timestamps into `FrameSelector`; returns `None` for `Auto`.
    pub fn as_frame_selector(&self) -> Option<FrameSelector> {
        match *self {
            Self::Seconds { at_s } => Some(FrameSelector::Seconds { at_s }),
            Self::Frame { frame } => Some(FrameSelector::Frame { frame }),
            Self::Last => Some(FrameSelector::Last),
            Self::Auto { .. } => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
pub enum AnchorMode {
    /// Full-frame extraction via `Mp4Reader::read_video_frames_at` (~5 ms CPU, 0 GPU).
    Frame,
    /// Head-and-shoulders / subject cutout on pure white via `SubjectExtractor`
    /// (`_/character/find_in_video` today; future `_/sam3` once `cr-580` lands).
    SubjectCutout { subject: String },
    /// Optional people-free architectural crop via `SubjectExtractor` (`place: true`).
    CleanBackground { description: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnchorRole {
    /// Maps to H3 `PromptReferenceKind::WorldState`.
    WorldState,
    /// Maps to H3 `role: "returns"`, `asset_type: "character"` (`RETURNS_SOMEBODY`).
    ReturnsSubject,
    /// Maps to H3 `role: "returns"`, `asset_type: "background"` (`RETURNS_PLACE`).
    ReturnsSetting,
    /// Standard image reference (`PromptReferenceKind::Subject` / `Prop`).
    Reference,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnchorAuthor {
    User,
    Qwen4,
}

/// Partial update to `SettingState`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SettingPatch {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub location: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub room_geometry: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lighting: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub palette: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_ambience: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub props_upsert: Vec<PropState>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub remove_prop_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lock_fields: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unlock_fields: Vec<String>,
}

/// Partial update to `ContinuityLedger`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ContinuityPatch {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub setting_patch: Option<SettingPatch>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub entity_upserts: Vec<EntityState>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub remove_entity_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state_delta: Option<StateLogEntry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manual_notes: Option<String>,
}

/// Outcome of merging a `ContinuityPatch` into `ContinuityLedger`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContinuityMergeResult {
    pub revision: u64,
    pub changed: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub skipped_locked_fields: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

/// Downstream shot candidate affected by an upstream ledger revision.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DownstreamSyncCandidate {
    pub shot_id: String,
    pub prompt_edited_by: AuthorKind,
    pub synced_ledger_rev: u64,
    pub ledger_revision: u64,
    /// True when the shot was manually edited by the user and must never be silently overwritten.
    pub requires_user_review: bool,
}

/// Valid ledger slug (`[a-z0-9_-]{1,48}`).
pub fn is_valid_slug(slug: &str) -> bool {
    (1..=MAX_SLUG_LEN).contains(&slug.len())
        && slug
            .bytes()
            .all(|b| matches!(b, b'a'..=b'z' | b'0'..=b'9' | b'_' | b'-'))
}

impl ContinuityLedger {
    /// Merge `patch` cleanly while strictly honoring user locks:
    /// - When `author == EntrySource::VlmObserved`, `user_locked` setting fields, `user_locked`
    ///   entities, `UserEdited` state log entries, and `manual_notes` are NEVER overwritten;
    ///   attempted writes are reported in `skipped_locked_fields`.
    /// - When `author == EntrySource::UserEdited`, all fields and lock toggles apply cleanly.
    pub fn apply_patch(
        &mut self,
        patch: ContinuityPatch,
        author: EntrySource,
    ) -> ContinuityMergeResult {
        let ai = author == EntrySource::VlmObserved;
        let mut skipped = Vec::new();
        let mut warnings = Vec::new();
        let mut changed = false;

        if self.version == 0 {
            self.version = CONTINUITY_LEDGER_VERSION;
        }

        if let Some(notes) = patch.manual_notes {
            if ai {
                skipped.push("manual_notes".to_owned());
                warnings.push("Preserved user manual_notes (authoritative; AI cannot overwrite).".into());
            } else if self.manual_notes != notes {
                self.manual_notes = notes;
                changed = true;
            }
        }

        if let Some(sp) = patch.setting_patch {
            if !ai {
                for field in sp.lock_fields {
                    if self.setting.user_locked.insert(field) {
                        changed = true;
                    }
                }
                for field in sp.unlock_fields {
                    if self.setting.user_locked.remove(&field) {
                        changed = true;
                    }
                }
            }
            let mut apply_setting_field = |field_name: &str, target: &mut String, next: Option<String>| {
                let Some(val) = next else { return };
                if ai && self.setting.user_locked.contains(field_name) {
                    if *target != val {
                        skipped.push(field_name.to_owned());
                        warnings.push(format!(
                            "Preserved user-locked setting field `{field_name}`."
                        ));
                    }
                    return;
                }
                if *target != val {
                    *target = val;
                    changed = true;
                }
            };
            apply_setting_field("location", &mut self.setting.location, sp.location);
            apply_setting_field("room_geometry", &mut self.setting.room_geometry, sp.room_geometry);
            apply_setting_field("lighting", &mut self.setting.lighting, sp.lighting);
            apply_setting_field("palette", &mut self.setting.palette, sp.palette);
            apply_setting_field("audio_ambience", &mut self.setting.audio_ambience, sp.audio_ambience);

            for prop in sp.props_upsert {
                let lock_key = format!("prop:{}", prop.id);
                if ai && self.setting.user_locked.contains(&lock_key) {
                    skipped.push(lock_key);
                    warnings.push(format!("Preserved user-locked prop `{}`.", prop.id));
                    continue;
                }
                if let Some(existing) = self.setting.props.iter_mut().find(|p| p.id == prop.id) {
                    if *existing != prop {
                        *existing = prop;
                        changed = true;
                    }
                } else if self.setting.props.len() < MAX_CONTINUITY_PROPS {
                    self.setting.props.push(prop);
                    changed = true;
                } else {
                    warnings.push(format!(
                        "Skipped prop `{}`: maximum {MAX_CONTINUITY_PROPS} tracked props reached.",
                        prop.id
                    ));
                }
            }

            for prop_id in sp.remove_prop_ids {
                let lock_key = format!("prop:{prop_id}");
                if ai && self.setting.user_locked.contains(&lock_key) {
                    skipped.push(lock_key);
                    warnings.push(format!("Preserved user-locked prop `{prop_id}`."));
                    continue;
                }
                let before = self.setting.props.len();
                self.setting.props.retain(|p| p.id != prop_id);
                if self.setting.props.len() != before {
                    changed = true;
                }
            }
        }

        for entity in patch.entity_upserts {
            if let Some(existing) = self.entities.iter_mut().find(|e| e.id == entity.id) {
                if ai && existing.user_locked {
                    skipped.push(format!("entity:{}", entity.id));
                    warnings.push(format!("Preserved user-locked entity `{}`.", entity.id));
                    continue;
                }
                if ai {
                    // For `UserReferenced` entities, AI only updates dynamic traits/blocking without
                    // replacing the authoritative `UserReferenced` origin or toggling `user_locked`.
                    let mut next = entity;
                    if matches!(existing.origin, EntityOrigin::UserReferenced { .. }) {
                        next.origin = existing.origin.clone();
                    }
                    next.user_locked = existing.user_locked;
                    if *existing != next {
                        *existing = next;
                        changed = true;
                    }
                } else if *existing != entity {
                    *existing = entity;
                    changed = true;
                }
            } else if self.entities.len() < MAX_CONTINUITY_ENTITIES {
                let mut next = entity;
                if ai {
                    next.user_locked = false;
                }
                self.entities.push(next);
                changed = true;
            } else {
                warnings.push(format!(
                    "Skipped entity `{}`: maximum {MAX_CONTINUITY_ENTITIES} tracked entities reached.",
                    entity.id
                ));
            }
        }

        for entity_id in patch.remove_entity_ids {
            if let Some(existing) = self.entities.iter().find(|e| e.id == entity_id)
                && ai
                && existing.user_locked
            {
                skipped.push(format!("entity:{entity_id}"));
                warnings.push(format!("Preserved user-locked entity `{entity_id}`."));
                continue;
            }
            let before = self.entities.len();
            self.entities.retain(|e| e.id != entity_id);
            if self.entities.len() != before {
                changed = true;
            }
        }

        if let Some(mut delta) = patch.state_delta {
            delta.source = author;
            let shot_key = name_key(&delta.shot_id);
            if let Some(existing) = self
                .state_log
                .iter_mut()
                .find(|entry| name_key(&entry.shot_id) == shot_key)
            {
                if ai && existing.source == EntrySource::UserEdited {
                    skipped.push(format!("state_log:{}", existing.shot_id));
                    warnings.push(format!(
                        "Preserved user-edited continuity state log for `{}`.",
                        existing.shot_id
                    ));
                } else if *existing != delta {
                    *existing = delta;
                    changed = true;
                }
            } else {
                if self.state_log.len() >= MAX_CONTINUITY_STATE_LOG {
                    // Drop oldest VlmObserved entry to remain within cap.
                    if let Some(pos) = self
                        .state_log
                        .iter()
                        .position(|e| e.source == EntrySource::VlmObserved)
                    {
                        self.state_log.remove(pos);
                    } else {
                        self.state_log.remove(0);
                    }
                }
                self.state_log.push(delta);
                changed = true;
            }
        }

        if changed {
            self.revision = self.revision.saturating_add(1);
        }

        ContinuityMergeResult {
            revision: self.revision,
            changed,
            skipped_locked_fields: skipped,
            warnings,
        }
    }

    /// Rename a shot ID across all continuity references.
    pub fn rename_shot(&mut self, old_key: &str, new_id: &str) {
        for prop in &mut self.setting.props {
            if prop
                .last_updated_shot_id
                .as_deref()
                .is_some_and(|id| name_key(id) == old_key)
            {
                prop.last_updated_shot_id = Some(new_id.to_owned());
            }
        }
        for entity in &mut self.entities {
            if entity
                .last_seen_shot_id
                .as_deref()
                .is_some_and(|id| name_key(id) == old_key)
            {
                entity.last_seen_shot_id = Some(new_id.to_owned());
            }
            if let EntityOrigin::InventedInShot { shot_id, .. } = &mut entity.origin
                && name_key(shot_id) == old_key
            {
                *shot_id = new_id.to_owned();
            }
        }
        for entry in &mut self.state_log {
            if name_key(&entry.shot_id) == old_key {
                entry.shot_id = new_id.to_owned();
            }
        }
    }

    /// Prune state_log / provenance entries pointing to deleted shots.
    pub fn prune_deleted_shots(&mut self, valid_shot_keys: &BTreeSet<String>) {
        self.state_log
            .retain(|entry| valid_shot_keys.contains(&name_key(&entry.shot_id)));
        for prop in &mut self.setting.props {
            if prop
                .last_updated_shot_id
                .as_deref()
                .is_some_and(|id| !valid_shot_keys.contains(&name_key(id)))
            {
                prop.last_updated_shot_id = None;
            }
        }
        for entity in &mut self.entities {
            if entity
                .last_seen_shot_id
                .as_deref()
                .is_some_and(|id| !valid_shot_keys.contains(&name_key(id)))
            {
                entity.last_seen_shot_id = None;
            }
        }
    }

    /// Identify downstream shots in `timeline` whose `synced_ledger_rev` lags behind `self.revision`.
    pub fn downstream_sync_candidates(
        &self,
        timeline: &Timeline,
        upstream_shot_id: &str,
    ) -> Vec<DownstreamSyncCandidate> {
        let up_key = name_key(upstream_shot_id);
        let closure = timeline.downstream_closure(upstream_shot_id);
        let mut out = Vec::new();
        for shot in &timeline.shots {
            if name_key(&shot.id) == up_key {
                continue;
            }
            if !closure.contains(&shot.id) || shot.synced_ledger_rev >= self.revision {
                continue;
            }
            let author = shot.prompt_edited_by.unwrap_or(AuthorKind::User);
            out.push(DownstreamSyncCandidate {
                shot_id: shot.id.clone(),
                prompt_edited_by: author,
                synced_ledger_rev: shot.synced_ledger_rev,
                ledger_revision: self.revision,
                requires_user_review: author == AuthorKind::User,
            });
        }
        out
    }

    /// Build a compact plain-text continuity brief for Qwen-4 when drafting or revising downstream shots.
    pub fn prompt_context_summary(&self, upstream_shot_ids: &[String]) -> String {
        let mut lines = Vec::new();
        lines.push(format!("ContinuityLedger v{} (rev {}):", self.version, self.revision));
        if !self.setting.location.is_empty() {
            lines.push(format!("- Location: {}", self.setting.location));
        }
        if !self.setting.room_geometry.is_empty() {
            lines.push(format!("- Room geometry: {}", self.setting.room_geometry));
        }
        if !self.setting.lighting.is_empty() {
            lines.push(format!("- Lighting: {}", self.setting.lighting));
        }
        if !self.setting.palette.is_empty() {
            lines.push(format!("- Palette: {}", self.setting.palette));
        }
        if !self.setting.audio_ambience.is_empty() {
            lines.push(format!("- Audio ambience: {}", self.setting.audio_ambience));
        }
        for prop in &self.setting.props {
            lines.push(format!(
                "- Prop `{}` ({}): {} [{}]",
                prop.id, prop.name, prop.position, prop.state
            ));
        }
        for entity in &self.entities {
            let side = entity
                .blocking
                .screen_side
                .map(|s| format!("{s:?}").to_lowercase())
                .unwrap_or_else(|| "unknown".into());
            let lock = if entity.user_locked { " [user_locked]" } else { "" };
            lines.push(format!(
                "- Entity `{}` ({}{lock}): appearance=\"{}\", blocking=\"{}\" (side={side}, facing=\"{}\")",
                entity.id, entity.name, entity.appearance, entity.blocking.position, entity.blocking.facing
            ));
        }
        let upstream_keys: BTreeSet<String> = upstream_shot_ids.iter().map(|s| name_key(s)).collect();
        for entry in &self.state_log {
            if !upstream_keys.is_empty() && !upstream_keys.contains(&name_key(&entry.shot_id)) {
                continue;
            }
            lines.push(format!("- Shot `{}` ({}): {}", entry.shot_id, entry.take_id, entry.summary));
            for delta in &entry.deltas {
                lines.push(format!("  * {delta}"));
            }
        }
        if !self.manual_notes.is_empty() {
            lines.push(format!("- Authoritative manual notes: {}", self.manual_notes));
        }
        lines.join("\n")
    }
}

/// Validate `ContinuityLedger` invariants and append structured diagnostics to `issues`.
pub(super) fn validate_continuity(
    ledger: &ContinuityLedger,
    shot_by_key: &BTreeMap<String, (usize, &super::Shot)>,
    issues: &mut Vec<TimelineIssue>,
) {
    if ledger.version != CONTINUITY_LEDGER_VERSION {
        issues.push(TimelineIssue::new(
            "continuity.version",
            "invalid_continuity_version",
            format!(
                "ContinuityLedger version must be {CONTINUITY_LEDGER_VERSION}, got {}.",
                ledger.version
            ),
            Some(format!("Set `continuity.version` to {CONTINUITY_LEDGER_VERSION}.")),
        ));
    }
    if ledger.entities.len() > MAX_CONTINUITY_ENTITIES {
        issues.push(TimelineIssue::new(
            "continuity.entities",
            "too_many_continuity_entities",
            format!(
                "ContinuityLedger has {} entities (max {MAX_CONTINUITY_ENTITIES}).",
                ledger.entities.len()
            ),
            Some(format!("Keep at most {MAX_CONTINUITY_ENTITIES} tracked entities.")),
        ));
    }
    if ledger.setting.props.len() > MAX_CONTINUITY_PROPS {
        issues.push(TimelineIssue::new(
            "continuity.setting.props",
            "too_many_continuity_props",
            format!(
                "ContinuityLedger has {} props (max {MAX_CONTINUITY_PROPS}).",
                ledger.setting.props.len()
            ),
            Some(format!("Keep at most {MAX_CONTINUITY_PROPS} tracked props.")),
        ));
    }
    if ledger.state_log.len() > MAX_CONTINUITY_STATE_LOG {
        issues.push(TimelineIssue::new(
            "continuity.state_log",
            "too_many_state_log_entries",
            format!(
                "ContinuityLedger has {} state_log entries (max {MAX_CONTINUITY_STATE_LOG}).",
                ledger.state_log.len()
            ),
            Some(format!("Keep at most {MAX_CONTINUITY_STATE_LOG} state_log entries.")),
        ));
    }

    let mut prop_ids = BTreeSet::new();
    for (pi, prop) in ledger.setting.props.iter().enumerate() {
        if !is_valid_slug(&prop.id) {
            issues.push(TimelineIssue::new(
                format!("continuity.setting.props[{pi}].id"),
                "invalid_continuity_slug",
                format!(
                    "Prop id `{}` must match [a-z0-9_-]{{1,{MAX_SLUG_LEN}}}.",
                    prop.id
                ),
                None,
            ));
        } else if !prop_ids.insert(prop.id.as_str()) {
            issues.push(TimelineIssue::new(
                format!("continuity.setting.props[{pi}].id"),
                "duplicate_continuity_slug",
                format!("Duplicate prop id `{}` in continuity.setting.props.", prop.id),
                None,
            ));
        }
    }

    let mut entity_ids = BTreeSet::new();
    for (ei, entity) in ledger.entities.iter().enumerate() {
        if !is_valid_slug(&entity.id) {
            issues.push(TimelineIssue::new(
                format!("continuity.entities[{ei}].id"),
                "invalid_continuity_slug",
                format!(
                    "Entity id `{}` must match [a-z0-9_-]{{1,{MAX_SLUG_LEN}}}.",
                    entity.id
                ),
                None,
            ));
        } else if !entity_ids.insert(entity.id.as_str()) {
            issues.push(TimelineIssue::new(
                format!("continuity.entities[{ei}].id"),
                "duplicate_continuity_slug",
                format!("Duplicate entity id `{}` in continuity.entities.", entity.id),
                None,
            ));
        }
    }

    for (li, entry) in ledger.state_log.iter().enumerate() {
        if !shot_by_key.contains_key(&name_key(&entry.shot_id)) {
            issues.push(TimelineIssue::new(
                format!("continuity.state_log[{li}].shot_id"),
                "unknown_continuity_shot",
                format!(
                    "Continuity state_log[{li}] references unknown shot `{}`.",
                    entry.shot_id
                ),
                Some("Reference an existing shot ID or prune deleted shots from state_log.".into()),
            ));
        }
        if entry.deltas.len() > MAX_STATE_LOG_DELTAS {
            issues.push(TimelineIssue::new(
                format!("continuity.state_log[{li}].deltas"),
                "too_many_state_log_deltas",
                format!(
                    "state_log[{li}] has {} deltas (max {MAX_STATE_LOG_DELTAS}).",
                    entry.deltas.len()
                ),
                Some(format!("Keep at most {MAX_STATE_LOG_DELTAS} deltas per shot.")),
            ));
        }
    }

    if let Ok(bytes) = serde_json::to_vec(ledger)
        && bytes.len() > MAX_CONTINUITY_JSON_BYTES
    {
        issues.push(TimelineIssue::new(
            "continuity",
            "continuity_ledger_too_large",
            format!(
                "Serialized ContinuityLedger is {} bytes (max {MAX_CONTINUITY_JSON_BYTES} bytes).",
                bytes.len()
            ),
            Some("Keep continuity summaries and state_log entries concise (<= 32 KiB total).".into()),
        ));
    }
}

/// Validate one `ShotAnchor` entry inside `shots[si].refs[ri]`.
pub(super) fn validate_shot_anchor(
    si: usize,
    ri: usize,
    anchor: &ShotAnchor,
    fps: Rate,
    fps_valid: bool,
    shot_by_key: &BTreeMap<String, (usize, &super::Shot)>,
    issues: &mut Vec<TimelineIssue>,
) {
    let prefix = format!("shots[{si}].refs[{ri}]");
    let key_trimmed = anchor.key.trim();
    if key_trimmed.is_empty() || key_trimmed.len() > MAX_ANCHOR_KEY_LEN || key_trimmed.contains(['<', '>', '\n']) {
        issues.push(TimelineIssue::new(
            format!("{prefix}.key"),
            "invalid_anchor_key",
            format!("ShotAnchor key `{}` must be 1..={MAX_ANCHOR_KEY_LEN} chars without angle brackets.", anchor.key),
            None,
        ));
    }
    let Some((_, target_shot)) = shot_by_key.get(&name_key(&anchor.from_shot)).copied() else {
        issues.push(TimelineIssue::new(
            format!("{prefix}.from_shot"),
            "unknown_ref_shot",
            format!("ShotAnchor `{}` names unknown upstream shot `{}`.", anchor.key, anchor.from_shot),
            Some("Point `from_shot` to an existing shot ID in `shots`.".into()),
        ));
        return;
    };

    match &anchor.mode {
        AnchorMode::Frame => {}
        AnchorMode::SubjectCutout { subject } if subject.trim().is_empty() => {
            issues.push(TimelineIssue::new(
                format!("{prefix}.mode.subject"),
                "empty_anchor_subject",
                format!("ShotAnchor `{}` SubjectCutout requires a non-empty `subject`.", anchor.key),
                None,
            ));
        }
        AnchorMode::CleanBackground { description } if description.trim().is_empty() => {
            issues.push(TimelineIssue::new(
                format!("{prefix}.mode.description"),
                "empty_anchor_description",
                format!("ShotAnchor `{}` CleanBackground requires a non-empty `description`.", anchor.key),
                None,
            ));
        }
        AnchorMode::SubjectCutout { .. } | AnchorMode::CleanBackground { .. } => {}
    }

    match &anchor.at {
        AnchorTime::Auto { from_s, until_s } => {
            if matches!(anchor.mode, AnchorMode::Frame) {
                issues.push(TimelineIssue::new(
                    format!("{prefix}.at"),
                    "auto_time_not_allowed_for_frame",
                    format!(
                        "ShotAnchor `{}` cannot use `at: auto` with `mode: frame`; specify `seconds`, `frame`, or `last`.",
                        anchor.key
                    ),
                    Some("Set `at` to `{ \"kind\": \"seconds\", \"at_s\": ... }` or `{ \"kind\": \"last\" }`.".into()),
                ));
            }
            if let Some(f) = *from_s
                && (!f.is_finite() || f < 0.0)
            {
                issues.push(TimelineIssue::new(
                    format!("{prefix}.at.from_s"),
                    "invalid_anchor_time",
                    format!("ShotAnchor `{}` from_s ({f}) must be finite and >= 0.", anchor.key),
                    None,
                ));
            }
            if let Some(u) = *until_s
                && (!u.is_finite() || u <= 0.0)
            {
                issues.push(TimelineIssue::new(
                    format!("{prefix}.at.until_s"),
                    "invalid_anchor_time",
                    format!("ShotAnchor `{}` until_s ({u}) must be finite and > 0.", anchor.key),
                    None,
                ));
            }
            if let (Some(f), Some(u)) = (*from_s, *until_s)
                && f >= u
            {
                issues.push(TimelineIssue::new(
                    format!("{prefix}.at"),
                    "invalid_anchor_window",
                    format!("ShotAnchor `{}` auto window [{f}, {u}] requires from_s < until_s.", anchor.key),
                    None,
                ));
            }
        }
        concrete => {
            if fps_valid
                && let Some(sel) = concrete.as_frame_selector()
                && let Err(e) = sel.resolve_editorial_frame(target_shot.frames, fps)
            {
                issues.push(TimelineIssue::new(
                    format!("{prefix}.at"),
                    "shot_frame_out_of_bounds",
                    e.to_string(),
                    None,
                ));
            }
        }
    }

    if let Some(sha) = &anchor.resolved_sha256
        && !is_valid_sha256(sha)
    {
        issues.push(TimelineIssue::new(
            format!("{prefix}.resolved_sha256"),
            "invalid_sha256",
            format!("ShotAnchor `{}` resolved_sha256 must be `sha256:<64 hex>`.", anchor.key),
            None,
        ));
    }
    if let Some(sha) = &anchor.resolved_from_video_sha256
        && !is_valid_sha256(sha)
    {
        issues.push(TimelineIssue::new(
            format!("{prefix}.resolved_from_video_sha256"),
            "invalid_sha256",
            format!(
                "ShotAnchor `{}` resolved_from_video_sha256 must be `sha256:<64 hex>`.",
                anchor.key
            ),
            None,
        ));
    }
}

/// Normalized `0..=1000` crop box for close-up inspection in `watch_shot` (`cl-1848` §2.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WatchFrameCrop {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl WatchFrameCrop {
    /// Validate `0..=1000` coordinates with minimum 50×50 box size staying strictly inside `0..=1000`.
    pub fn validate(self) -> std::result::Result<(), String> {
        if self.x > 1000 || self.y > 1000 {
            return Err("Crop x/y must be in 0..=1000.".into());
        }
        if !(50..=1000).contains(&self.width) || !(50..=1000).contains(&self.height) {
            return Err("Crop width/height must be in 50..=1000.".into());
        }
        if self.x.saturating_add(self.width) > 1000 || self.y.saturating_add(self.height) > 1000 {
            return Err("Crop box (x + width, y + height) must stay within 0..=1000.".into());
        }
        Ok(())
    }

    /// Resolve to pixel `(x, y, width, height)` inside an image of `img_w x img_h`.
    pub fn to_pixels(self, img_w: usize, img_h: usize) -> (usize, usize, usize, usize) {
        let px = ((self.x as u64 * img_w as u64) / 1000) as usize;
        let py = ((self.y as u64 * img_h as u64) / 1000) as usize;
        let pw = (((self.width as u64 * img_w as u64) + 500) / 1000).max(1) as usize;
        let ph = (((self.height as u64 * img_h as u64) + 500) / 1000).max(1) as usize;
        let x = px.min(img_w.saturating_sub(1));
        let y = py.min(img_h.saturating_sub(1));
        let w = pw.min(img_w.saturating_sub(x)).max(1);
        let h = ph.min(img_h.saturating_sub(y)).max(1);
        (x, y, w, h)
    }
}

/// Deterministic CPU audio diagnostics returned alongside `watch_shot` frames (`cl-1848` §2.1).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioDiagnostics {
    pub has_audio: bool,
    pub audio_duration_s: f64,
    pub av_duration_delta_ms: i64,
    pub rms_db_per_s: Vec<f64>,
    pub silence_spans_s: Vec<[f64; 2]>,
    pub clipping_samples: u64,
    pub speech_energy_spans_s: Vec<[f64; 2]>,
}

/// Compute `AudioDiagnostics` purely from planar stereo PCM slices (`left`, `right`) at `sample_rate`.
pub fn compute_audio_diagnostics_from_pcm(
    left: &[f32],
    right: &[f32],
    sample_rate: u32,
    video_duration_s: f64,
) -> AudioDiagnostics {
    let n = left.len().min(right.len());
    if n == 0 || sample_rate == 0 {
        return AudioDiagnostics {
            has_audio: false,
            audio_duration_s: 0.0,
            av_duration_delta_ms: -(video_duration_s.max(0.0) * 1000.0).round() as i64,
            rms_db_per_s: Vec::new(),
            silence_spans_s: if video_duration_s > 0.0 {
                vec![[0.0, (video_duration_s * 100.0).round() / 100.0]]
            } else {
                Vec::new()
            },
            clipping_samples: 0,
            speech_energy_spans_s: Vec::new(),
        };
    }

    let sr = sample_rate as usize;
    let audio_duration_s = n as f64 / f64::from(sample_rate);
    let av_duration_delta_ms = ((audio_duration_s - video_duration_s) * 1000.0).round() as i64;
    let mut clipping_samples = 0u64;
    for i in 0..n {
        if left[i].abs() >= 0.999 || right[i].abs() >= 0.999 {
            clipping_samples += 1;
        }
    }

    let sec_buckets = n.div_ceil(sr);
    let mut rms_db_per_s = Vec::with_capacity(sec_buckets);
    for b in 0..sec_buckets {
        let start = b * sr;
        let end = (start + sr).min(n);
        let mut sum_sq = 0.0f64;
        for i in start..end {
            let mono = 0.5 * (f64::from(left[i]) + f64::from(right[i]));
            sum_sq += mono * mono;
        }
        let rms = (sum_sq / (end - start).max(1) as f64).sqrt();
        let db = if rms <= 1e-5 {
            -96.0
        } else {
            (20.0 * rms.log10()).clamp(-96.0, 0.0)
        };
        rms_db_per_s.push((db * 10.0).round() / 10.0);
    }

    // 200 ms windows for silence and active speech-energy spans.
    let win = (sr / 5).max(1);
    let win_s = win as f64 / f64::from(sample_rate);
    let mut silence_spans_s: Vec<[f64; 2]> = Vec::new();
    let mut speech_energy_spans_s: Vec<[f64; 2]> = Vec::new();
    let mut cur_silence: Option<f64> = None;
    let mut cur_speech: Option<f64> = None;

    let round2 = |v: f64| (v * 100.0).round() / 100.0;
    let num_windows = n.div_ceil(win);
    for w in 0..num_windows {
        let start = w * win;
        let end = (start + win).min(n);
        let t0 = w as f64 * win_s;
        let t1 = (end as f64 / f64::from(sample_rate)).min(audio_duration_s);
        let mut sum_sq = 0.0f64;
        for i in start..end {
            let mono = 0.5 * (f64::from(left[i]) + f64::from(right[i]));
            sum_sq += mono * mono;
        }
        let rms = (sum_sq / (end - start).max(1) as f64).sqrt();
        let db = if rms <= 1e-5 { -96.0 } else { 20.0 * rms.log10() };
        let is_silent = db < -45.0;
        let is_speech = db >= -32.0;

        match (cur_silence, is_silent) {
            (None, true) => cur_silence = Some(t0),
            (Some(s), false) => {
                silence_spans_s.push([round2(s), round2(t0)]);
                cur_silence = None;
            }
            _ => {}
        }
        match (cur_speech, is_speech) {
            (None, true) => cur_speech = Some(t0),
            (Some(s), false) => {
                speech_energy_spans_s.push([round2(s), round2(t0)]);
                cur_speech = None;
            }
            _ => {}
        }
        if w + 1 == num_windows {
            if let Some(s) = cur_silence.take() {
                silence_spans_s.push([round2(s), round2(t1)]);
            }
            if let Some(s) = cur_speech.take() {
                speech_energy_spans_s.push([round2(s), round2(t1)]);
            }
        }
    }

    AudioDiagnostics {
        has_audio: true,
        audio_duration_s: (audio_duration_s * 1000.0).round() / 1000.0,
        av_duration_delta_ms,
        rms_db_per_s,
        silence_spans_s,
        clipping_samples,
        speech_energy_spans_s,
    }
}

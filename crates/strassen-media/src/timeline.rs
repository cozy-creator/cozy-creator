//! Canonical `video_timeline` v2 schema, v1 -> v2 upgrade, structural validation,
//! topological DAG scheduling, H3 frame-grid planning, and multi-track FFmpeg assembly (`cl-1845`).
//!
//! All frame intervals are 0-based and half-open `[start, end)` on `timeline.fps`.
//! Drafts may contain unplaced shots or gaps; rendering/assembly compiles full `[0, frames)` coverage.
use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{FrameGrid, MediaError, Result};

pub const TIMELINE_V1: u32 = 1;
pub const TIMELINE_V2: u32 = 2;
pub const MAX_SHOT_FRAMES_H3: u32 = 362;
pub const MAX_SHOT_KEYFRAMES: usize = 16;
pub const MAX_ASSEMBLY_PIECES: usize = 64;
pub const MAX_AUDIO_LANES: u8 = 4;
pub const VALID_CARRIED_FRAMES: [u32; 3] = [22, 39, 56];
pub const CONTINUITY_LEDGER_VERSION: u32 = 1;
pub const MAX_CONTINUITY_ENTITIES: usize = 32;
pub const MAX_CONTINUITY_PROPS: usize = 32;
pub const MAX_CONTINUITY_STATE_LOG: usize = 128;
pub const MAX_STATE_LOG_DELTAS: usize = 12;
pub const MAX_CONTINUITY_JSON_BYTES: usize = 32 * 1024;

/// Default MiniMax-H3 go cadence: 24 fps, `17n + 5` grid in `124..=362`, carrying 22 frames.
pub const H3_DEFAULT_GOES: Goes = Goes {
    fps: 24,
    grid: FrameGrid::new(17, 5, 124, 362),
    carries: 22,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rate {
    pub num: u32,
    pub den: u32,
}

impl Rate {
    /// Floating-point frames per second (`num / den`).
    pub fn as_f64(self) -> f64 {
        f64::from(self.num) / f64::from(self.den.max(1))
    }

    /// Whether this rate equals `fps` exactly (`num == den * fps`).
    pub fn equals_int(self, fps: u32) -> bool {
        self.den > 0 && u64::from(self.num) == u64::from(self.den) * u64::from(fps)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum VideoTrack {
    V1,
    V2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClipAudioMode {
    /// Play this clip's shot audio (default on V1).
    UseShot,
    /// Mute this clip's audio so underlying V1 / EditSource audio stays unbroken (default on V2).
    Mute,
    /// Replace underlying V1 / EditSource audio for `[clip.at, clip.at + clip.len())`.
    Replace,
    /// Mix V2 clip audio on top of underlying V1 / EditSource audio.
    Mix,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShotEditMode {
    CharacterSwap,
    HeadSwap,
    MotionTransfer,
    StyleTransfer,
    VfxEdit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShotRefRole {
    Reference,
    Voice,
    Style,
    Motion,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RefMediaKind {
    Image,
    Video,
    Audio,
}

/// Selector for a single frame extracted from another shot in the same timeline.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "by", rename_all = "snake_case", deny_unknown_fields)]
pub enum FrameSelector {
    /// 0-based frame index inside the target shot's editorial window `[0, shot.frames)`.
    Frame { frame: u32 },
    /// Seconds from the target shot's start `[0.0, (shot.frames - 1) / fps]`.
    Seconds { at_s: f64 },
    /// Final editorial frame of the target shot (`shot.frames - 1`, never H3 tail padding).
    Last,
}

impl FrameSelector {
    /// Format as Cozy mention suffix without leading colon (`"172"`, `"7.2s"`, `"last"`).
    pub fn selector_text(self) -> String {
        match self {
            Self::Frame { frame } => frame.to_string(),
            Self::Seconds { at_s } => format!("{at_s}s"),
            Self::Last => "last".to_owned(),
        }
    }

    /// Resolve to a 0-based editorial frame index within `[0, shot_frames)`.
    pub fn resolve_editorial_frame(self, shot_frames: u32, fps: Rate) -> Result<u32> {
        if shot_frames == 0 {
            return Err(MediaError::Config("Target shot has 0 frames.".into()));
        }
        let last = shot_frames - 1;
        match self {
            Self::Frame { frame } => {
                if frame >= shot_frames {
                    return Err(MediaError::Config(format!(
                        "Frame {frame} is past target shot's {shot_frames} editorial frames (valid: 0..={last})."
                    )));
                }
                Ok(frame)
            }
            Self::Seconds { at_s } => {
                if !at_s.is_finite() || at_s < 0.0 {
                    return Err(MediaError::Config(format!(
                        "Timestamp {at_s}s must be finite and >= 0."
                    )));
                }
                let fps_f = fps.as_f64();
                let raw = at_s * fps_f;
                // Allow within half a frame of the final editorial frame (e.g. `4.95s` on 120f @ 24fps).
                if raw > f64::from(shot_frames) - 0.5 + 1e-6 {
                    return Err(MediaError::Config(format!(
                        "Timestamp {at_s}s is past target shot's {shot_frames} editorial frames (max {:.3}s).",
                        f64::from(last) / fps_f
                    )));
                }
                Ok((raw.round() as u32).min(last))
            }
            Self::Last => Ok(last),
        }
    }
}

/// One non-time-aligned input chip in a shot's Reference Tray.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ShotRef {
    /// Canvas node mention (`<Hero>`, `<Hero.2>`, `<Video1:48-120>`, `<Video1:7.2s>`).
    Mention {
        mention: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        label: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        role: Option<ShotRefRole>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        voice_owner: Option<String>,
    },
    /// Cross-shot frame reference within THIS timeline (`<seg1:7.2s>`, `<seg1:172>`, `<seg1:last>`).
    ShotFrame {
        shot_id: String,
        selector: FrameSelector,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        label: Option<String>,
        /// Not the frame, but somebody by themselves, as this describes them, named `label`: they're looked for in that shot's film from
        /// `selector` to its end, so that they look the same here (`cl-1848`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        subject: Option<String>,
        /// `subject` is a place: a part of it with nobody in it.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        place: bool,
    },
    /// Content-addressed frozen project file (`sha256:<64 hex>`).
    Digest {
        sha256: String,
        media: RefMediaKind,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        take_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        label: Option<String>,
    },
}

impl ShotRef {
    /// The name and the looks of whom this takes over from another shot.
    pub fn whom(&self) -> Option<(&str, &str)> {
        match self {
            Self::ShotFrame { label, subject: Some(looks), .. } => Some((label.as_deref()?.trim(), looks.trim())),
            _ => None,
        }
    }
}

/// Pinned keyframe inside a shot at an exact timestamp (`cr-757`).
/// `at_s == 0.0` unifies `first_frame`; `round(at_s * fps) == shot.frames - 1` unifies `last_frame`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShotKeyframe {
    /// `<Image>`, `<Video1:7.2s>`, `<seg1:7.2s>`, `<seg1:last>`, or frozen `sha256:<64 hex>`.
    pub image: String,
    /// Seconds from the start of THIS shot (`0.0 <= at_s`, `round(at_s * fps) < shot.frames`).
    pub at_s: f64,
}

fn default_carried_frames() -> u32 {
    22
}

fn default_track_v1() -> VideoTrack {
    VideoTrack::V1
}

fn default_true() -> bool {
    true
}

/// Latent/motion continuation from another shot in the same timeline.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContinueFrom {
    pub shot_id: String,
    /// Must be 22, 39, or 56 (H3 `CONTEXT_FRAMES`).
    #[serde(default = "default_carried_frames")]
    pub carried_frames: u32,
    /// Frame index in `shot_id` where continuation starts (`carried_frames..=prev.frames`).
    /// `None` means `prev.frames` (enables zero-reencode latent handoff when `prev` ends on H3's grid).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub out_frame: Option<u32>,
}

/// The film a shot plays: what a run made of it. The plan never says it; whoever keeps the films puts it in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShotTake {
    pub take_id: String,
    pub video_sha256: String,
    /// H3's exported tail latents, which a shot that continues from it can start on.
    pub latents_sha256: Option<String>,
    /// How many frames of `video_sha256`, from `content_offset_frames` on, are this shot's.
    pub model_frames: u32,
    /// Where in `video_sha256` its frame 0 is: 0, or the pickup's length if H3 returned both joined.
    pub content_offset_frames: u32,
    /// How many tail frames `latents_sha256` holds: 0, 22, 39 or 56.
    pub latents_carry_frames: u32,
    pub seed: Option<u64>,
}

/// One concrete `<= 15 s` MiniMax-H3 invocation.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Shot {
    /// Unique identifier matching `[A-Za-z0-9_-]+`, case-insensitively unique, not `"self"`,
    /// and containing at least one non-digit (so `<seg1:7.2s>` and `<seg1:172>` are unambiguous).
    pub id: String,
    /// Optional human-friendly display label (e.g. `"Shot A"`, `"Establishing Wide"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// Optional stable UI palette index (`0..8`) shared across split clip slices of this shot.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<u8>,
    /// Editorial duration of this shot in timeline frames (`1..=362`; when `continue_from` is
    /// `Some`, `frames <= 362 - carried_frames`).
    pub frames: u32,
    /// Exact MiniMax-H3 script sent verbatim to the model for this shot.
    pub prompt: String,
    /// Optional latent/motion continuation from another shot. `None` = Hard Cut.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub continue_from: Option<ContinueFrom>,
    /// Non-time-aligned Reference Tray inputs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub refs: Vec<ShotRef>,
    /// Pinned temporal keyframes (`cr-757`, max 16, distinct quantized frames).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub keyframes: Vec<ShotKeyframe>,
    /// Set only when this shot overlaps an `EditSourceClip` (`_/minimax-h3/edit`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edit_mode: Option<ShotEditMode>,
    /// Backend/Qwen-4-inferred audio routing flags (hidden from user UI per cl-1843).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hear_source_audio: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generate_audio: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quality: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turbo: Option<bool>,
    #[serde(skip)]
    pub take: Option<ShotTake>,
}

/// One editorial placement of a slice `[in, out)` of a `Shot` on `V1` or `V2`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Clip {
    pub id: String,
    pub shot_id: String,
    #[serde(default = "default_track_v1")]
    pub track: VideoTrack,
    /// Output timeline frame where this clip begins (0-based).
    pub at: u32,
    /// Inclusive start frame inside `shot_id`.
    #[serde(rename = "in")]
    pub start: u32,
    /// Exclusive end frame inside `shot_id` (`start < end <= shot.frames`).
    #[serde(rename = "out")]
    pub end: u32,
    /// Defaults to `use_shot` on `V1` and `mute` on `V2`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_mode: Option<ClipAudioMode>,
    /// Linear gain adjustment in dB when `audio_mode` is `use_shot | replace | mix` (`[-60.0, 12.0]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_gain_db: Option<f64>,
}

impl Clip {
    pub fn len(&self) -> u32 {
        self.end.saturating_sub(self.start)
    }

    pub fn is_empty(&self) -> bool {
        self.end <= self.start
    }

    pub fn end_at(&self) -> u32 {
        self.at.saturating_add(self.len())
    }

    pub fn effective_audio_mode(&self) -> ClipAudioMode {
        self.audio_mode.unwrap_or(match self.track {
            VideoTrack::V1 => ClipAudioMode::UseShot,
            VideoTrack::V2 => ClipAudioMode::Mute,
        })
    }
}

/// Time-aligned Edit Source layer (`<Edit:Video1>`) frame-locked underneath edited shots and `Keep` windows.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EditSourceClip {
    pub id: String,
    /// Output timeline frame where the trimmed source starts.
    pub at: u32,
    /// Inclusive start frame in the source video.
    #[serde(rename = "in")]
    pub start: u32,
    /// Exclusive end frame in the source video (`start < end`).
    #[serde(rename = "out")]
    pub end: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub take_id: Option<String>,
    pub sha256: String,
    /// Display/rename-tracked mention (`<Video1>`); execution always resolves `sha256` from `lock.files`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_mention: Option<String>,
    /// Keep original source soundtrack continuously across `Keep` & `Edit` windows unless a shot sets `generate_audio: true`.
    #[serde(default = "default_true")]
    pub retain_audio: bool,
}

impl EditSourceClip {
    pub fn len(&self) -> u32 {
        self.end.saturating_sub(self.start)
    }

    pub fn is_empty(&self) -> bool {
        self.end <= self.start
    }

    pub fn end_at(&self) -> u32 {
        self.at.saturating_add(self.len())
    }
}

/// Time-aligned Audio layer (music stem, vocal stem, dialogue track).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AudioTrackClip {
    pub id: String,
    /// Audio lane index (0 = primary stem; supports stacked stems like dialogue + music, max 4 lanes).
    #[serde(default)]
    pub lane: u8,
    /// Output timeline frame where this audio clip starts.
    pub at: u32,
    /// Start offset inside the source audio file, in seconds (`>= 0.0`).
    #[serde(rename = "in_s")]
    pub start_s: f64,
    /// End offset inside the source audio file, in seconds (`> start_s`).
    #[serde(rename = "out_s")]
    pub end_s: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub take_id: Option<String>,
    pub sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_mention: Option<String>,
    /// Slice `[start_s, end_s)` into overlapping shots' `hear_source_audio` for lip-sync / beat alignment.
    #[serde(default = "default_true")]
    pub feed_to_model: bool,
    /// Final mix gain in dB (`[-60.0, 12.0]`, default `0.0`).
    #[serde(default)]
    pub gain_db: f64,
    /// Mute in final output (e.g. guide rhythm/click track fed to model only).
    #[serde(default)]
    pub muted: bool,
}

impl AudioTrackClip {
    /// Output timeline interval `[at, end)` covered by this audio clip (clamped to `timeline_frames`).
    pub fn output_interval(&self, fps: Rate, timeline_frames: u32) -> (u32, u32) {
        let dur_s = (self.end_s - self.start_s).max(0.0);
        let dur_frames = (dur_s * fps.as_f64()).ceil().max(1.0);
        let dur_u64 = if dur_frames.is_finite() && dur_frames <= u64::MAX as f64 {
            dur_frames as u64
        } else {
            u64::from(timeline_frames)
        };
        let end = (u64::from(self.at).saturating_add(dur_u64)).min(u64::from(timeline_frames)) as u32;
        (self.at.min(timeline_frames), end)
    }
}

fn default_ledger_version() -> u32 {
    CONTINUITY_LEDGER_VERSION
}

/// VLM-observed & human-editable spatial/state continuity ledger for a video timeline (`cl-1846`/`cl-1848`).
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
    /// Monotonic revision bumped on every ledger commit.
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

impl ContinuityLedger {
    /// Prune `state_log` and shot provenance entries pointing to deleted shots (`cl-1848`).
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
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SettingState {
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub location: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub room_geometry: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub lighting: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub palette: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub audio_ambience: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub props: Vec<PropState>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub user_locked: BTreeSet<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PropState {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub position: String,
    #[serde(default)]
    pub state: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_updated_shot_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EntityState {
    pub id: String,
    pub name: String,
    pub kind: EntityKind,
    pub origin: EntityOrigin,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub appearance: String,
    #[serde(default)]
    pub blocking: BlockingState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_seen_shot_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_anchor_key: Option<String>,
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
    UserReferenced { mention: String },
    InventedInShot { shot_id: String, take_id: String },
    Planned,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BlockingState {
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub position: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screen_side: Option<ScreenSide>,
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
    pub summary: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub deltas: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub visible_entities: Vec<String>,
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

/// Canonical `video_timeline` v2 document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Timeline {
    pub version: u32,
    pub fps: Rate,
    pub frames: u32,
    #[serde(default)]
    pub shots: Vec<Shot>,
    #[serde(default)]
    pub clips: Vec<Clip>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub edit_sources: Vec<EditSourceClip>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub audio_tracks: Vec<AudioTrackClip>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub continuity: Option<ContinuityLedger>,
}

/// Structured field-level diagnostic returned by `Timeline::validate_detailed`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimelineIssue {
    pub path: String,
    pub code: &'static str,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remedy: Option<String>,
}

impl TimelineIssue {
    fn new(
        path: impl Into<String>,
        code: &'static str,
        message: impl Into<String>,
        remedy: Option<String>,
    ) -> Self {
        Self {
            path: path.into(),
            code,
            message: message.into(),
            remedy,
        }
    }
}

/// Legacy v1 long-shot shared context (kept until `divide.rs` is retired in `cl-1846`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Same {
    pub look: String,
    pub people: Vec<String>,
    pub place: String,
    pub light: String,
    pub camera: String,
    pub sound: String,
    pub music: String,
}

/// Legacy v1 divided segment (kept until `divide.rs` is retired in `cl-1846`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Segment {
    pub start: u32,
    pub end: u32,
    pub prompt: String,
    #[serde(default)]
    pub ends: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub in_picture: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub place_in_picture: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
struct SourceV1 {
    at: u32,
    #[serde(rename = "in")]
    start: u32,
    #[serde(rename = "out")]
    end: u32,
    #[serde(default)]
    take_id: Option<String>,
    sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
struct SpanV1 {
    id: String,
    start: u32,
    end: u32,
    prompt: String,
    cut: bool,
    #[serde(default)]
    same: Option<Same>,
    #[serde(default)]
    segments: Option<Vec<Segment>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
struct TimelineV1 {
    version: u32,
    fps: Rate,
    frames: u32,
    #[serde(default)]
    source: Option<SourceV1>,
    generate: Vec<SpanV1>,
}

fn v1_sentence(text: &str) -> String {
    let text = text.trim();
    if text.is_empty() {
        return String::new();
    }
    let stop = if text.ends_with(['.', '!', '?', '"', '”', '…', '。']) {
        ""
    } else {
        "."
    };
    format!("{text}{stop}")
}

fn v1_person_name(entry: &str) -> &str {
    const SIGNS: [char; 6] = [':', '(', ',', ';', '—', '–'];
    entry.split_at(entry.find(SIGNS).unwrap_or(entry.len())).0.trim()
}

fn v1_words(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .collect()
}

fn v1_telling(text: &str) -> Vec<String> {
    const ARTICLES: [&str; 26] = [
        "the", "der", "die", "das", "den", "dem", "des", "ein", "eine", "einer", "einem", "einen",
        "une", "les", "los", "las", "una", "uno", "unos", "unas", "gli", "uma", "het", "een",
        "and", "und",
    ];
    v1_words(text)
        .into_iter()
        .filter(|w| w.len() > 2 && !ARTICLES.contains(&w.as_str()))
        .collect()
}

fn v1_speaks_of(texts: &[&str], entry: &str) -> bool {
    let telling = v1_telling(v1_person_name(entry));
    let has = |text: &str| {
        telling.iter().any(|word| {
            v1_words(text).iter().any(|other| other.starts_with(word))
                || (!word.is_ascii() && text.contains(word.as_str()))
        })
    };
    telling.is_empty() || texts.iter().any(|text| has(&text.to_lowercase()))
}

fn v1_segment_texts(seg: &Segment) -> Vec<&str> {
    let mut out = vec![seg.prompt.as_str(), seg.ends.as_str()];
    if let Some(in_pic) = &seg.in_picture {
        out.extend(in_pic.iter().map(String::as_str));
    }
    out
}

/// Format a legacy v1 span or divided segment into a canonical v2 shot prompt without losing any
/// authored text from `same` (`look`, `people`, `place`, `light`, `camera`, `sound`, `music`) or
/// per-segment fields (`prompt`, `ends`, `in_picture`, `place_in_picture`), matching the ordering
/// and audio section labels used by `api::calcifer::goes` and MiniMax-H3 (`cl-1845`).
fn format_v1_prompt(
    same: Option<&Same>,
    all_parts: &[Segment],
    part_idx: Option<usize>,
    raw_prompt: &str,
) -> String {
    let has_same = same.is_some_and(|s| {
        !s.look.trim().is_empty()
            || s.people.iter().any(|p| !p.trim().is_empty())
            || !s.place.trim().is_empty()
            || !s.light.trim().is_empty()
            || !s.camera.trim().is_empty()
            || !s.sound.trim().is_empty()
            || !s.music.trim().is_empty()
    });
    let prev_ends = part_idx
        .and_then(|i| i.checked_sub(1))
        .and_then(|i| all_parts.get(i))
        .map(|p| p.ends.trim())
        .filter(|s| !s.is_empty());
    let cur_part = part_idx.and_then(|i| all_parts.get(i));
    let cur_ends = cur_part.map(|p| p.ends.trim()).filter(|s| !s.is_empty());
    let cur_in_picture: Option<Vec<&str>> = cur_part.and_then(|p| {
        p.in_picture.as_ref().map(|list| {
            list.iter()
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .collect()
        })
    });
    let cur_place_in_picture = cur_part.and_then(|p| p.place_in_picture);

    if !has_same
        && prev_ends.is_none()
        && cur_ends.is_none()
        && cur_in_picture.as_ref().is_none_or(Vec::is_empty)
        && cur_place_in_picture.is_none()
    {
        return raw_prompt.to_owned();
    }

    let mut body: Vec<String> = Vec::new();
    if let Some(prev) = prev_ends {
        body.push(format!("The same take goes on without a cut. {}", v1_sentence(prev)));
    }
    if let Some(s) = same {
        if !s.look.trim().is_empty() {
            body.push(v1_sentence(&s.look));
        }
        if !s.camera.trim().is_empty() {
            body.push(v1_sentence(&s.camera));
        }
        let cur_texts = cur_part.map(v1_segment_texts).unwrap_or_default();
        for (n, who) in s.people.iter().enumerate() {
            if who.trim().is_empty() {
                continue;
            }
            let include = match cur_part {
                None => true,
                Some(_) => {
                    n == 0
                        || v1_speaks_of(&cur_texts, who)
                        || !all_parts.iter().any(|p| v1_speaks_of(&v1_segment_texts(p), who))
                }
            };
            if include {
                body.push(v1_sentence(who));
            }
        }
        if !s.light.trim().is_empty() {
            body.push(v1_sentence(&s.light));
        }
        if !s.place.trim().is_empty() {
            body.push(v1_sentence(&s.place));
        }
    }
    if !raw_prompt.trim().is_empty() {
        body.push(v1_sentence(raw_prompt));
    }
    if let Some(ends) = cur_ends {
        body.push(v1_sentence(ends));
    }
    let framing = match (cur_in_picture.as_deref(), cur_place_in_picture) {
        (Some(names), Some(true)) if !names.is_empty() => {
            Some(format!("In frame at end: {}; place in picture.", names.join(", ")))
        }
        (Some(names), Some(false)) if !names.is_empty() => {
            Some(format!("In frame at end: {}; place out of picture.", names.join(", ")))
        }
        (Some(names), None) if !names.is_empty() => {
            Some(format!("In frame at end: {}.", names.join(", ")))
        }
        (Some([]), Some(true)) | (None, Some(true)) => Some("Place in picture at end.".to_owned()),
        (Some([]), Some(false)) | (None, Some(false)) => {
            Some("Place out of picture at end.".to_owned())
        }
        _ => None,
    };
    if let Some(note) = framing {
        body.push(note);
    }

    let mut out = body.join(" ");
    if let Some(s) = same {
        if !s.sound.trim().is_empty() {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(&format!("overall_soundscape: {}", v1_sentence(&s.sound)));
        }
        if !s.music.trim().is_empty() {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(&format!("non_diegetic_music: {}", v1_sentence(&s.music)));
        }
    }
    out
}

impl TimelineV1 {
    fn validate(&self) -> Result<Vec<&SpanV1>> {
        let invalid = |why: &str| MediaError::Config(why.to_owned());
        let limit = i32::MAX as u32;
        if self.version != TIMELINE_V1 {
            return Err(invalid("Unsupported video timeline version."));
        }
        if self.fps.num == 0 || self.fps.den == 0 || self.frames == 0 || self.frames > limit {
            return Err(invalid(
                "A video needs a positive frame rate and 1 to 2147483647 frames.",
            ));
        }
        if let Some(src) = &self.source {
            if src.start >= src.end
                || src.end > limit
                || src.at >= self.frames
                || src.end - src.start > self.frames - src.at
            {
                return Err(invalid(
                    "The source trim must fit inside the output timeline.",
                ));
            }
            if !is_valid_sha256(&src.sha256)
                || src.take_id.as_ref().is_some_and(|id| id.trim().is_empty())
            {
                return Err(invalid(
                    "The source needs an exact sha256: digest and a valid take ID if supplied.",
                ));
            }
        }
        let mut ids = BTreeSet::new();
        let mut spans: Vec<&SpanV1> = self.generate.iter().collect();
        spans.sort_unstable_by_key(|s| s.start);
        let mut cursor = 0;
        for &span in &spans {
            if span.id.trim().is_empty() || !ids.insert(&span.id) {
                return Err(invalid(
                    "Every Generate span needs a distinct, nonempty ID.",
                ));
            }
            if span.start < cursor || span.start >= span.end || span.end > self.frames {
                return Err(invalid(
                    "Generate spans must fit the timeline without overlapping.",
                ));
            }
            if let Some(segments) = &span.segments {
                let filled = segments.iter().try_fold(span.start, |at, part| {
                    (part.start == at && part.end > at).then_some(part.end)
                });
                if filled != Some(span.end) {
                    return Err(invalid("A shot's segments must fill it without gaps."));
                }
            }
            cursor = span.end;
        }
        Ok(spans)
    }

    fn into_v2(self) -> Result<Timeline> {
        let sorted = self.validate()?;
        let mut edit_sources = Vec::new();
        let source_bounds = if let Some(src) = &self.source {
            let stop = src.at + (src.end - src.start);
            edit_sources.push(EditSourceClip {
                id: "source-0".to_owned(),
                at: src.at,
                start: src.start,
                end: src.end,
                take_id: src.take_id.clone(),
                sha256: src.sha256.clone(),
                source_mention: None,
                retain_audio: true,
            });
            Some((src.at, stop))
        } else {
            None
        };

        let mut used_shot_keys = BTreeSet::new();
        let mut alloc_shot_id = |raw: &str| -> String {
            let base = if is_valid_shot_id(raw) {
                raw.to_owned()
            } else {
                let cleaned: String = raw
                    .chars()
                    .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '_' | '-') { c } else { '_' })
                    .collect();
                format!("shot_{cleaned}")
            };
            let mut candidate = base.clone();
            let mut n = 2u32;
            while !used_shot_keys.insert(name_key(&candidate)) {
                candidate = format!("{base}_{n}");
                n += 1;
            }
            candidate
        };

        let mut shots = Vec::new();
        let mut clips = Vec::new();
        let mut prev_gen: Option<(String, u32, u32)> = None; // (shot_id, end_on_timeline, shot_frames)

        for span in sorted {
            if let Some(parts) = &span.segments
                && !parts.is_empty()
            {
                let mut prev_part_id: Option<(String, u32, u32)> = None;
                let mut part_num = 1usize;
                for (idx, part) in parts.iter().enumerate() {
                    let seg_prompt = if part.prompt.trim().is_empty() {
                        &span.prompt
                    } else {
                        &part.prompt
                    };
                    let formatted = format_v1_prompt(span.same.as_ref(), parts, Some(idx), seg_prompt);
                    for (p_start, p_end, in_source) in
                        split_at_source_edges(part.start, part.end, source_bounds)
                    {
                        let p_len = p_end - p_start;
                        if in_source {
                            let mut offset = 0u32;
                            while offset < p_len {
                                let len = (p_len - offset).min(MAX_SHOT_FRAMES_H3);
                                let shot_id = alloc_shot_id(&format!("{}__p{part_num}", span.id));
                                part_num += 1;
                                shots.push(Shot {
                                    id: shot_id.clone(),
                                    label: None,
                                    color: None,
                                    frames: len,
                                    prompt: formatted.clone(),
                                    continue_from: None,
                                    refs: Vec::new(),
                                    keyframes: Vec::new(),
                                    edit_mode: None,
                                    hear_source_audio: None,
                                    generate_audio: None,
                                    seed: None,
                                    quality: None,
                                    turbo: None,
                                    take: None,
                                });
                                clips.push(Clip {
                                    id: format!("clip-{shot_id}"),
                                    shot_id,
                                    track: VideoTrack::V1,
                                    at: p_start + offset,
                                    start: 0,
                                    end: len,
                                    audio_mode: None,
                                    audio_gain_db: None,
                                });
                                offset += len;
                            }
                            prev_part_id = None;
                            prev_gen = None;
                        } else {
                            let shot_id = alloc_shot_id(&format!("{}__p{part_num}", span.id));
                            part_num += 1;
                            let continue_from = prev_part_id
                                .as_ref()
                                .filter(|(_, p_prev_end, pf)| {
                                    *p_prev_end == p_start
                                        && *pf >= 22
                                        && p_len <= MAX_SHOT_FRAMES_H3 - 22
                                })
                                .map(|(pid, _, _)| ContinueFrom {
                                    shot_id: pid.clone(),
                                    carried_frames: 22,
                                    out_frame: None,
                                });
                            shots.push(Shot {
                                id: shot_id.clone(),
                                label: None,
                                color: None,
                                frames: p_len,
                                prompt: formatted.clone(),
                                continue_from,
                                refs: Vec::new(),
                                keyframes: Vec::new(),
                                edit_mode: None,
                                hear_source_audio: None,
                                generate_audio: None,
                                seed: None,
                                quality: None,
                                turbo: None,
                                take: None,
                            });
                            clips.push(Clip {
                                id: format!("clip-{shot_id}"),
                                shot_id: shot_id.clone(),
                                track: VideoTrack::V1,
                                at: p_start,
                                start: 0,
                                end: p_len,
                                audio_mode: None,
                                audio_gain_db: None,
                            });
                            let chain = (p_len <= MAX_SHOT_FRAMES_H3).then_some((shot_id, p_end, p_len));
                            prev_part_id = chain.clone();
                            prev_gen = chain;
                        }
                    }
                }
                continue;
            }

            let formatted = format_v1_prompt(span.same.as_ref(), &[], None, &span.prompt);
            let pieces = split_at_source_edges(span.start, span.end, source_bounds);
            let total_emitted: usize = pieces
                .iter()
                .map(|&(a, b, in_source)| {
                    if in_source {
                        (b - a).div_ceil(MAX_SHOT_FRAMES_H3) as usize
                    } else {
                        1
                    }
                })
                .sum();
            let mut part_num = 1usize;

            for (piece_idx, (p_start, p_end, in_source)) in pieces.into_iter().enumerate() {
                let p_len = p_end - p_start;
                if in_source {
                    // Edit shots over `source` must stay <= 362 frames per H3 edit plate;
                    // leave `edit_mode: None` so the box's own `edit` field stands.
                    let mut offset = 0u32;
                    while offset < p_len {
                        let len = (p_len - offset).min(MAX_SHOT_FRAMES_H3);
                        let raw_id = if total_emitted == 1 {
                            span.id.clone()
                        } else {
                            let id = format!("{}__p{part_num}", span.id);
                            part_num += 1;
                            id
                        };
                        let shot_id = alloc_shot_id(&raw_id);
                        shots.push(Shot {
                            id: shot_id.clone(),
                            label: None,
                            color: None,
                            frames: len,
                            prompt: formatted.clone(),
                            continue_from: None,
                            refs: Vec::new(),
                            keyframes: Vec::new(),
                            edit_mode: None,
                            hear_source_audio: None,
                            generate_audio: None,
                            seed: None,
                            quality: None,
                            turbo: None,
                            take: None,
                        });
                        clips.push(Clip {
                            id: format!("clip-{shot_id}"),
                            shot_id,
                            track: VideoTrack::V1,
                            at: p_start + offset,
                            start: 0,
                            end: len,
                            audio_mode: None,
                            audio_gain_db: None,
                        });
                        offset += len;
                    }
                    prev_gen = None;
                } else {
                    // Keep undivided standalone spans (including > 362-frame legacy drafts) as a
                    // single shot without duplicating the full prompt across slices.
                    let raw_id = if total_emitted == 1 {
                        span.id.clone()
                    } else {
                        let id = format!("{}__p{part_num}", span.id);
                        part_num += 1;
                        id
                    };
                    let shot_id = alloc_shot_id(&raw_id);
                    let continue_from = if !(piece_idx == 0 && span.cut) {
                        prev_gen
                            .as_ref()
                            .filter(|(_, p_prev_end, p_frames)| {
                                *p_prev_end == p_start
                                    && *p_frames >= 22
                                    && p_len <= MAX_SHOT_FRAMES_H3 - 22
                            })
                            .map(|(pid, _, _)| ContinueFrom {
                                shot_id: pid.clone(),
                                carried_frames: 22,
                                out_frame: None,
                            })
                    } else {
                        None
                    };
                    shots.push(Shot {
                        id: shot_id.clone(),
                        label: None,
                        color: None,
                        frames: p_len,
                        prompt: formatted.clone(),
                        continue_from,
                        refs: Vec::new(),
                        keyframes: Vec::new(),
                        edit_mode: None,
                        hear_source_audio: None,
                        generate_audio: None,
                        seed: None,
                        quality: None,
                        turbo: None,
                        take: None,
                    });
                    clips.push(Clip {
                        id: format!("clip-{shot_id}"),
                        shot_id: shot_id.clone(),
                        track: VideoTrack::V1,
                        at: p_start,
                        start: 0,
                        end: p_len,
                        audio_mode: None,
                        audio_gain_db: None,
                    });
                    prev_gen = (p_len <= MAX_SHOT_FRAMES_H3).then_some((shot_id, p_end, p_len));
                }
            }
        }

        Ok(Timeline {
            version: TIMELINE_V2,
            fps: self.fps,
            frames: self.frames,
            shots,
            clips,
            edit_sources,
            audio_tracks: Vec::new(),
            continuity: None,
        })
    }
}

/// Split `[start, end)` at `source_bounds` edges so no upgraded clip crosses an `EditSourceClip`.
fn split_at_source_edges(
    start: u32,
    end: u32,
    source_bounds: Option<(u32, u32)>,
) -> Vec<(u32, u32, bool)> {
    let Some((s_start, s_end)) = source_bounds else {
        return vec![(start, end, false)];
    };
    let mut cuts = vec![start, end];
    if start < s_start && s_start < end {
        cuts.push(s_start);
    }
    if start < s_end && s_end < end {
        cuts.push(s_end);
    }
    cuts.sort_unstable();
    cuts.dedup();
    cuts.windows(2)
        .filter(|w| w[0] < w[1])
        .map(|w| (w[0], w[1], w[0] >= s_start && w[1] <= s_end))
        .collect()
}

/// Case- and separator-insensitive canonical name key matching `needs::labels::name_key`.
pub fn name_key(name: &str) -> String {
    name.replace(['_', '-'], " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// Exact `sha256:<64 lowercase hex>` digest format validator.
pub fn is_valid_sha256(s: &str) -> bool {
    let Some(hex) = s.strip_prefix("sha256:") else {
        return false;
    };
    hex.len() == 64 && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Valid `Shot.id`: non-empty, `[A-Za-z0-9_-]+`, contains at least one non-digit, not `"self"`.
pub fn is_valid_shot_id(id: &str) -> bool {
    !id.is_empty()
        && id.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
        && !id.bytes().all(|b| b.is_ascii_digit())
        && !id.eq_ignore_ascii_case("self")
}

/// Parsed single-frame selector reference from `<name:selector>` or `<slot:name:selector>`.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedShotMention<'a> {
    pub name: &'a str,
    pub selector: Option<FrameSelector>,
    /// True if a colon span was present but is NOT a single-frame selector (e.g. `:48-120` range).
    pub non_single_span: bool,
}

fn parse_single_frame_selector(text: &str) -> Option<FrameSelector> {
    if text.eq_ignore_ascii_case("last") {
        return Some(FrameSelector::Last);
    }
    if text.contains('-') {
        return None;
    }
    if let Some(digits) = text.strip_suffix('s') {
        let (whole, frac) = digits.split_once('.').unwrap_or((digits, "0"));
        let plain = |p: &str| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit());
        if plain(whole) && plain(frac) {
            let at_s = digits.parse::<f64>().ok()?;
            if at_s.is_finite() && at_s >= 0.0 {
                return Some(FrameSelector::Seconds { at_s });
            }
        }
        return None;
    }
    if text.len() > 1 && text.starts_with('0') {
        return None;
    }
    if !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit()) {
        return text.parse::<u32>().ok().map(|frame| FrameSelector::Frame { frame });
    }
    None
}

fn is_known_media_slot_prefix(head: &str) -> bool {
    let key = head.replace('-', "_").to_ascii_lowercase();
    matches!(
        key.as_str(),
        "first_frame" | "firstframe" | "last_frame" | "lastframe" | "plate" | "mask" | "face"
    )
}

fn is_role_prefix(text: &str) -> bool {
    !text.is_empty()
        && text.as_bytes()[0].is_ascii_alphabetic()
        && text.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
}

fn looks_like_any_span(text: &str) -> bool {
    if parse_single_frame_selector(text).is_some() {
        return true;
    }
    let decimal_deg = |s: &str| -> bool {
        let Some(digits) = s.strip_suffix("deg") else { return false };
        let (w, f) = digits.split_once('.').unwrap_or((digits, "0"));
        !w.is_empty()
            && !f.is_empty()
            && w.bytes().all(|b| b.is_ascii_digit())
            && f.bytes().all(|b| b.is_ascii_digit())
    };
    if let Some((from, to)) = text.split_once('-') {
        if from.ends_with("deg") {
            return decimal_deg(from) && decimal_deg(to);
        }
        let uint = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
        return uint(from) && (to.is_empty() || uint(to));
    }
    decimal_deg(text)
}

/// Parse the inner text of `<...>` into `(name, optional single-frame selector)`.
/// Mirrors `calcifer::project::graph::mention` disambiguation for `<16:9>`, `<3:00>`, `<0:07>`,
/// `<https://...>`, and `<first-frame:last>`.
pub fn parse_inline_frame_mention(inner: &str) -> Option<ParsedShotMention<'_>> {
    let rest = if let Some((head, tail)) = inner.split_once(':') {
        if head.eq_ignore_ascii_case("edit") {
            tail
        } else if is_role_prefix(head) && !tail.starts_with("//") {
            if !tail.contains(':') && looks_like_any_span(tail) {
                if tail.eq_ignore_ascii_case("last") && is_known_media_slot_prefix(head) {
                    tail
                } else {
                    inner
                }
            } else {
                tail
            }
        } else {
            inner
        }
    } else {
        inner
    };

    let (head, raw_span) = match rest.split_once(':') {
        None => (rest, None),
        Some((h, s)) => (h, Some(s)),
    };
    let name = head.split('.').next()?;
    if name.is_empty() || !name.chars().all(|c| c.is_alphanumeric() || matches!(c, '_' | '-')) {
        return None;
    }
    match raw_span {
        None => Some(ParsedShotMention {
            name,
            selector: None,
            non_single_span: false,
        }),
        Some(span_str) => {
            if let Some(sel) = parse_single_frame_selector(span_str) {
                if name.bytes().all(|b| b.is_ascii_digit()) {
                    return None;
                }
                Some(ParsedShotMention {
                    name,
                    selector: Some(sel),
                    non_single_span: false,
                })
            } else if looks_like_any_span(span_str) {
                Some(ParsedShotMention {
                    name,
                    selector: None,
                    non_single_span: true,
                })
            } else {
                None
            }
        }
    }
}

/// Extract every `<...>` inner slice (without nested `<`, `>`, or newline) in order.
pub fn extract_bracketed_mentions(text: &str) -> Vec<&str> {
    let mut found = Vec::new();
    let mut rest = text;
    while let Some(open) = rest.find('<') {
        let after = &rest[open + 1..];
        match after.find(['<', '>', '\n']) {
            Some(end) if end > 0 && after.as_bytes()[end] == b'>' => {
                found.push(&after[..end]);
                rest = &after[end + 1..];
            }
            Some(end) => rest = &after[end..],
            None => break,
        }
    }
    found
}

/// If `text` is a single `<...>` mention, return its inner slice.
pub fn unwrap_single_mention(text: &str) -> Option<&str> {
    let trimmed = text.trim();
    let inner = trimmed.strip_prefix('<')?.strip_suffix('>')?;
    if inner.is_empty() || inner.contains(['<', '>', '\n']) {
        return None;
    }
    Some(inner)
}

impl Shot {
    /// As a person calls it: by its label, or `Shot 2` of `seg2` and `seg2_kfqwbmt`.
    pub fn called(&self) -> String {
        let number = self.id.strip_prefix("seg").and_then(|rest| rest.split('_').next()?.parse::<u32>().ok());
        self.label.clone().filter(|label| !label.trim().is_empty()).unwrap_or_else(|| number.map_or_else(|| self.id.clone(), |number| format!("Shot {number}")))
    }
}

impl Timeline {
    /// Parse canonical v2 OR seamlessly upgrade legacy v1 JSON into `Timeline` (v2).
    pub fn from_value(value: &Value) -> Result<Self> {
        let version = value
            .get("version")
            .and_then(Value::as_u64)
            .ok_or_else(|| MediaError::Config("Timeline needs an integer `version` (1 or 2).".into()))?;
        match version {
            2 => {
                // A plan saved while the films still stood in it.
                let mut plan = value.clone();
                for shot in plan.get_mut("shots").and_then(Value::as_array_mut).into_iter().flatten().filter_map(Value::as_object_mut) {
                    shot.remove("take");
                    shot.remove("take_history");
                }
                let timeline: Timeline = serde_json::from_value(plan)
                    .map_err(|e| MediaError::Config(format!("Invalid video_timeline v2: {e}")))?;
                Ok(timeline)
            }
            1 => {
                let v1: TimelineV1 = serde_json::from_value(value.clone())
                    .map_err(|e| MediaError::Config(format!("Invalid video_timeline v1: {e}")))?;
                v1.into_v2()
            }
            other => Err(MediaError::Config(format!(
                "Unsupported video timeline version {other} (expected 1 or 2)."
            ))),
        }
    }

    /// Its one shot, if that's longer than one go: made in several, which Qwen4 divides as it's rendered.
    pub fn one_long_shot(&self) -> Option<&Shot> {
        match self.shots.as_slice() {
            [shot] if shot.frames > MAX_SHOT_FRAMES_H3 && self.edit_sources.is_empty() && self.audio_tracks.is_empty() && self.clips.len() == 1 && shot.continue_from.is_none() && shot.keyframes.is_empty() => Some(shot),
            _ => None,
        }
    }

    /// Look up a shot by ID (case- and separator-insensitive via `name_key`).
    pub fn shot(&self, id: &str) -> Option<&Shot> {
        let key = name_key(id);
        self.shots.iter().find(|s| name_key(&s.id) == key)
    }

    /// Look up a shot mutably by ID (case- and separator-insensitive via `name_key`).
    pub fn shot_mut(&mut self, id: &str) -> Option<&mut Shot> {
        let key = name_key(id);
        self.shots.iter_mut().find(|s| name_key(&s.id) == key)
    }

    /// Validate all structural, editorial, keyframe, track, and DAG invariants,
    /// returning every structured `TimelineIssue` for UI toasts and Qwen-4 self-correction.
    pub fn validate_detailed(&self) -> Vec<TimelineIssue> {
        let mut issues = Vec::new();
        let limit = i32::MAX as u32;

        // 1. Clock & duration
        if self.version != TIMELINE_V2 {
            issues.push(TimelineIssue::new(
                "version",
                "invalid_version",
                format!("Canonical timeline version must be {TIMELINE_V2}, got {}.", self.version),
                Some(format!("Set `version` to {TIMELINE_V2}.")),
            ));
        }
        if self.fps.num == 0 || self.fps.den == 0 {
            issues.push(TimelineIssue::new(
                "fps",
                "invalid_fps",
                "Timeline frame rate needs positive `num` and `den`.",
                Some("Set `fps` to `{ \"num\": 24, \"den\": 1 }`.".into()),
            ));
        }
        if self.frames == 0 || self.frames > limit {
            issues.push(TimelineIssue::new(
                "frames",
                "invalid_frames",
                format!("Timeline `frames` must be in 1..={limit}, got {}.", self.frames),
                Some("Set `frames` to a positive integer frame count.".into()),
            ));
        }

        // 2. Shot IDs & basic bounds (collect lookup map first)
        let mut shot_by_key: BTreeMap<String, (usize, &Shot)> = BTreeMap::new();
        for (si, shot) in self.shots.iter().enumerate() {
            if !is_valid_shot_id(&shot.id) {
                issues.push(TimelineIssue::new(
                    format!("shots[{si}].id"),
                    "invalid_shot_id",
                    format!(
                        "Shot id `{}` must match [A-Za-z0-9_-]+, contain at least one non-digit, and not be `self`.",
                        shot.id
                    ),
                    Some("Use an identifier like `shot_a` or `seg1`.".into()),
                ));
            } else {
                let key = name_key(&shot.id);
                if let Some((prev_i, prev)) = shot_by_key.insert(key, (si, shot)) {
                    issues.push(TimelineIssue::new(
                        format!("shots[{si}].id"),
                        "duplicate_shot_id",
                        format!(
                            "Shot id `{}` conflicts with `shots[{prev_i}].id` (`{}`).",
                            shot.id, prev.id
                        ),
                        Some("Give every shot a distinct ID.".into()),
                    ));
                }
            }
            if shot.frames == 0 {
                issues.push(TimelineIssue::new(
                    format!("shots[{si}].frames"),
                    "shot_frames_out_of_range",
                    format!(
                        "Shot `{}` has {} frames, outside 1..={MAX_SHOT_FRAMES_H3} (<= 15 s at 24 fps).",
                        shot.id, shot.frames
                    ),
                    Some(format!(
                        "Split the shot into <= {MAX_SHOT_FRAMES_H3}-frame shots chained with `continue_from`."
                    )),
                ));
            }
            if let Some(color) = shot.color
                && color >= 8
            {
                issues.push(TimelineIssue::new(
                    format!("shots[{si}].color"),
                    "invalid_shot_color",
                    format!("Shot `{}` color index {color} must be in 0..8.", shot.id),
                    Some("Use a palette index between 0 and 7.".into()),
                ));
            }
        }

        // Validate Edit Sources first so clip boundary checks can reference valid edit_sources
        let mut es_ids = BTreeSet::new();
        let mut es_intervals: Vec<(usize, u32, u32, &EditSourceClip)> = Vec::new();
        for (ei, es) in self.edit_sources.iter().enumerate() {
            if es.id.trim().is_empty() || !es_ids.insert(es.id.as_str()) {
                issues.push(TimelineIssue::new(
                    format!("edit_sources[{ei}].id"),
                    "invalid_edit_source_id",
                    format!("Edit source at index {ei} needs a distinct non-empty `id`."),
                    None,
                ));
            }
            if !is_valid_sha256(&es.sha256) {
                issues.push(TimelineIssue::new(
                    format!("edit_sources[{ei}].sha256"),
                    "invalid_sha256",
                    format!("Edit source `{}` needs an exact `sha256:<64 hex>` digest.", es.id),
                    None,
                ));
            }
            if es.take_id.as_ref().is_some_and(|t| t.trim().is_empty()) {
                issues.push(TimelineIssue::new(
                    format!("edit_sources[{ei}].take_id"),
                    "invalid_take_id",
                    format!("Edit source `{}` has an empty `take_id`.", es.id),
                    Some("Omit `take_id` or supply a non-empty take ID.".into()),
                ));
            }
            if es.start >= es.end
                || es.end > limit
                || es.at >= self.frames
                || es.end - es.start > self.frames - es.at
            {
                issues.push(TimelineIssue::new(
                    format!("edit_sources[{ei}]"),
                    "edit_source_out_of_bounds",
                    format!(
                        "Edit source `{}` [{}, {}) at {} does not fit in timeline 0..{}.",
                        es.id, es.start, es.end, es.at, self.frames
                    ),
                    None,
                ));
            } else {
                es_intervals.push((ei, es.at, es.end_at(), es));
            }
        }
        es_intervals.sort_by_key(|(_, start, _, _)| *start);
        for pair in es_intervals.windows(2) {
            if pair[1].1 < pair[0].2 {
                issues.push(TimelineIssue::new(
                    format!("edit_sources[{}]", pair[1].0),
                    "overlapping_edit_sources",
                    format!(
                        "Edit source `{}` [{}, {}) overlaps `{}` [{}, {}).",
                        pair[1].3.id, pair[1].1, pair[1].2, pair[0].3.id, pair[0].1, pair[0].2
                    ),
                    Some("Trim or reposition edit sources so their output ranges do not overlap.".into()),
                ));
            }
        }

        // 4. Clips (`V1` and `V2`) & Edit Source 1:1 frame-lock check
        let mut clip_ids = BTreeSet::new();
        let mut v1_intervals: Vec<(usize, u32, u32, &Clip)> = Vec::new();
        let mut v2_intervals: Vec<(usize, u32, u32, &Clip)> = Vec::new();
        let mut edit_shot_v1_clips: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        let mut shot_has_v2_clip: BTreeSet<String> = BTreeSet::new();
        let mut shot_inside_edit_source: BTreeSet<String> = BTreeSet::new();
        let mut shot_outside_edit_source: BTreeSet<String> = BTreeSet::new();
        let mut shot_crosses_edit_source: BTreeSet<String> = BTreeSet::new();

        for (ci, clip) in self.clips.iter().enumerate() {
            if clip.id.trim().is_empty() || !clip_ids.insert(clip.id.as_str()) {
                issues.push(TimelineIssue::new(
                    format!("clips[{ci}].id"),
                    "invalid_clip_id",
                    format!("Clip at index {ci} needs a distinct non-empty `id`."),
                    None,
                ));
            }
            if let Some(gain) = clip.audio_gain_db
                && (!gain.is_finite() || !(-60.0..=12.0).contains(&gain))
            {
                issues.push(TimelineIssue::new(
                    format!("clips[{ci}].audio_gain_db"),
                    "invalid_audio_gain",
                    format!("Clip `{}` audio_gain_db ({gain}) must be finite in [-60.0, 12.0].", clip.id),
                    None,
                ));
            }
            let shot_key = name_key(&clip.shot_id);
            let Some((_, shot)) = shot_by_key.get(&shot_key).copied() else {
                issues.push(TimelineIssue::new(
                    format!("clips[{ci}].shot_id"),
                    "unknown_shot_id",
                    format!("Clip `{}` references unknown shot `{}`.", clip.id, clip.shot_id),
                    Some("Reference an existing shot ID in `shots`.".into()),
                ));
                continue;
            };
            if clip.start >= clip.end || clip.end > shot.frames {
                issues.push(TimelineIssue::new(
                    format!("clips[{ci}]"),
                    "clip_slice_out_of_bounds",
                    format!(
                        "Clip `{}` slice [{}, {}) exceeds shot `{}` length {} frames.",
                        clip.id, clip.start, clip.end, shot.id, shot.frames
                    ),
                    None,
                ));
                continue;
            }
            let len = clip.len();
            if clip.at > self.frames || len > self.frames - clip.at {
                issues.push(TimelineIssue::new(
                    format!("clips[{ci}].at"),
                    "clip_out_of_timeline",
                    format!(
                        "Clip `{}` [{}, {}) exceeds timeline length {} frames.",
                        clip.id,
                        clip.at,
                        clip.at.saturating_add(len),
                        self.frames
                    ),
                    None,
                ));
                continue;
            }
            let c_start = clip.at;
            let c_end = clip.end_at();
            match clip.track {
                VideoTrack::V1 => {
                    v1_intervals.push((ci, c_start, c_end, clip));
                    // Check EditSource boundary containment
                    let mut fully_inside = false;
                    let mut crossed = false;
                    for &(_, es_start, es_end, es) in &es_intervals {
                        if c_end <= es_start || c_start >= es_end {
                            continue;
                        }
                        if c_start >= es_start && c_end <= es_end {
                            fully_inside = true;
                        } else {
                            crossed = true;
                            let split_frame = if c_start < es_start { es_start } else { es_end };
                            issues.push(TimelineIssue::new(
                                format!("clips[{ci}]"),
                                "clip_crosses_edit_source",
                                format!(
                                    "V1 clip `{}` [{c_start}, {c_end}) crosses edit source `{}` [{es_start}, {es_end}) at frame {split_frame}.",
                                    clip.id, es.id
                                ),
                                Some(format!("Split the clip at frame {split_frame}.")),
                            ));
                        }
                    }
                    if !crossed {
                        if fully_inside {
                            shot_inside_edit_source.insert(shot_key.clone());
                            edit_shot_v1_clips.entry(shot_key).or_default().push(ci);
                        } else {
                            shot_outside_edit_source.insert(shot_key);
                        }
                    } else {
                        shot_crosses_edit_source.insert(shot_key);
                    }
                }
                VideoTrack::V2 => {
                    v2_intervals.push((ci, c_start, c_end, clip));
                    shot_has_v2_clip.insert(shot_key);
                }
            }
        }

        for (track_name, intervals) in [("V1", &mut v1_intervals), ("V2", &mut v2_intervals)] {
            intervals.sort_by_key(|(_, start, _, _)| *start);
            for pair in intervals.windows(2) {
                if pair[1].1 < pair[0].2 {
                    issues.push(TimelineIssue::new(
                        format!("clips[{}]", pair[1].0),
                        "overlapping_clips",
                        format!(
                            "{track_name} clip `{}` [{}, {}) overlaps `{}` [{}, {}).",
                            pair[1].3.id, pair[1].1, pair[1].2, pair[0].3.id, pair[0].1, pair[0].2
                        ),
                        Some(format!(
                            "Trim clips on {track_name} so they do not overlap, or place cutaways on V2."
                        )),
                    ));
                }
            }
        }

        // Check Edit Shot vs Generate Shot invariants + continue_from + keyframes + refs + prompt mentions
        let referenced_shot_keys: BTreeSet<String> = self
            .dependency_edges()
            .into_iter()
            .map(|e| name_key(&e.from_shot))
            .collect();
        let fps_valid = self.fps.num > 0 && self.fps.den > 0;
        for (si, shot) in self.shots.iter().enumerate() {
            let skey = name_key(&shot.id);
            let is_edit_shot = shot_inside_edit_source.contains(&skey);
            if shot.frames > MAX_SHOT_FRAMES_H3 {
                // Allow a plain undivided standalone V1 shot (> 15 s) so legacy undivided drafts
                // stay intact until Qwen-4 divides them, without weakening concrete v2 caps.
                let v1_clips_for_shot: Vec<&Clip> = v1_intervals
                    .iter()
                    .filter(|(_, _, _, c)| name_key(&c.shot_id) == skey)
                    .map(|(_, _, _, c)| *c)
                    .collect();
                let is_plain_undivided = !is_edit_shot
                    && !shot_crosses_edit_source.contains(&skey)
                    && !shot_has_v2_clip.contains(&skey)
                    && shot.frames <= self.frames
                    && shot.continue_from.is_none()
                    && shot.refs.is_empty()
                    && shot.keyframes.is_empty()
                    && shot.edit_mode.is_none()
                    && shot.hear_source_audio.is_none()
                    && shot.generate_audio.is_none()
                    && shot.seed.is_none()
                    && shot.quality.is_none()
                    && shot.turbo.is_none()
                    && v1_clips_for_shot.len() == 1
                    && v1_clips_for_shot[0].start == 0
                    && v1_clips_for_shot[0].end == shot.frames
                    && v1_clips_for_shot[0].audio_mode.is_none()
                    && v1_clips_for_shot[0].audio_gain_db.is_none()
                    && !referenced_shot_keys.contains(&skey);
                if !is_plain_undivided {
                    issues.push(TimelineIssue::new(
                        format!("shots[{si}].frames"),
                        "shot_frames_out_of_range",
                        format!(
                            "Shot `{}` has {} frames, outside 1..={MAX_SHOT_FRAMES_H3} (<= 15 s at 24 fps).",
                            shot.id, shot.frames
                        ),
                        Some(format!(
                            "Split the shot into <= {MAX_SHOT_FRAMES_H3}-frame shots chained with `continue_from`."
                        )),
                    ));
                }
            }
            if is_edit_shot {
                if let Some(v1_list) = edit_shot_v1_clips.get(&skey) {
                    if v1_list.len() > 1 {
                        issues.push(TimelineIssue::new(
                            format!("shots[{si}]"),
                            "edit_shot_multiple_clips",
                            format!(
                                "Edit shot `{}` has {} V1 clips; an edit shot must stay frame-locked 1:1 to a single Edit Source window.",
                                shot.id,
                                v1_list.len()
                            ),
                            Some("Use separate edit shots for distinct source intervals.".into()),
                        ));
                    }
                    for &ci in v1_list {
                        let clip = &self.clips[ci];
                        if clip.start != 0 || clip.end != shot.frames {
                            issues.push(TimelineIssue::new(
                                format!("clips[{ci}]"),
                                "edit_shot_clip_not_full_shot",
                                format!(
                                    "Edit shot `{}` V1 clip `{}` slice [{}, {}) must match the full shot [0, {}) 1:1 with the Edit Source window.",
                                    shot.id, clip.id, clip.start, clip.end, shot.frames
                                ),
                                Some(format!(
                                    "Set `clips[{ci}].in = 0`, `clips[{ci}].out = {}`, and `shots[{si}].frames = {}`.",
                                    clip.len(),
                                    clip.len()
                                )),
                            ));
                        }
                    }
                }
                if shot_outside_edit_source.contains(&skey) {
                    issues.push(TimelineIssue::new(
                        format!("shots[{si}]"),
                        "edit_shot_outside_source",
                        format!(
                            "Edit shot `{}` is placed both inside and outside an Edit Source.",
                            shot.id
                        ),
                        None,
                    ));
                }
                if shot_has_v2_clip.contains(&skey) {
                    issues.push(TimelineIssue::new(
                        format!("shots[{si}]"),
                        "edit_shot_on_v2",
                        format!(
                            "Edit shot `{}` cannot be placed on V2; cutaways over source footage must be Generate shots on V2.",
                            shot.id
                        ),
                        None,
                    ));
                }
                if shot.continue_from.is_some() {
                    issues.push(TimelineIssue::new(
                        format!("shots[{si}].continue_from"),
                        "edit_shot_cannot_continue",
                        format!("Edit shot `{}` cannot set `continue_from`.", shot.id),
                        Some("Remove `continue_from` on this edit shot.".into()),
                    ));
                }
                if !shot.keyframes.is_empty() {
                    issues.push(TimelineIssue::new(
                        format!("shots[{si}].keyframes"),
                        "edit_shot_cannot_use_keyframes",
                        format!(
                            "Edit shot `{}` cannot set `keyframes`; `minimax-h3/edit` follows the source plate directly.",
                            shot.id
                        ),
                        Some("Remove `keyframes` on this edit shot or place a Generate shot on V2.".into()),
                    ));
                }
            } else if shot.edit_mode.is_some() {
                issues.push(TimelineIssue::new(
                    format!("shots[{si}].edit_mode"),
                    "edit_mode_without_edit_source",
                    format!(
                        "Shot `{}` sets `edit_mode` but does not lie on an Edit Source.",
                        shot.id
                    ),
                    Some("Remove `edit_mode` or place this shot's V1 clip inside an Edit Source.".into()),
                ));
            }

            // continue_from validation
            if let Some(cf) = &shot.continue_from {
                if !VALID_CARRIED_FRAMES.contains(&cf.carried_frames) {
                    issues.push(TimelineIssue::new(
                        format!("shots[{si}].continue_from.carried_frames"),
                        "invalid_carried_frames",
                        format!(
                            "Shot `{}` carried_frames must be one of 22, 39, or 56 (got {}).",
                            shot.id, cf.carried_frames
                        ),
                        Some("Set `carried_frames` to 22, 39, or 56.".into()),
                    ));
                } else if shot.frames > MAX_SHOT_FRAMES_H3.saturating_sub(cf.carried_frames) {
                    let max_new = MAX_SHOT_FRAMES_H3 - cf.carried_frames;
                    issues.push(TimelineIssue::new(
                        format!("shots[{si}].frames"),
                        "continued_shot_too_long",
                        format!(
                            "Continued shot `{}` has {} frames, exceeding {} ({MAX_SHOT_FRAMES_H3} - {} carried).",
                            shot.id, shot.frames, max_new, cf.carried_frames
                        ),
                        Some(format!(
                            "Reduce `shots[{si}].frames` to at most {max_new} or lower `carried_frames`."
                        )),
                    ));
                }
                if let Some((_, prev)) = shot_by_key.get(&name_key(&cf.shot_id)).copied() {
                    let out = cf.out_frame.unwrap_or(prev.frames);
                    if out < cf.carried_frames || out > prev.frames {
                        issues.push(TimelineIssue::new(
                            format!("shots[{si}].continue_from.out_frame"),
                            "invalid_continue_out_frame",
                            format!(
                                "Continuation from `{}` at frame {out} needs out_frame in {}..={}.",
                                prev.id, cf.carried_frames, prev.frames
                            ),
                            Some(format!(
                                "Use an `out_frame` in {}..={} or switch to a hard cut (`continue_from: null`).",
                                cf.carried_frames, prev.frames
                            )),
                        ));
                    }
                } else {
                    issues.push(TimelineIssue::new(
                        format!("shots[{si}].continue_from.shot_id"),
                        "unknown_continue_shot",
                        format!(
                            "Shot `{}` continues from unknown shot `{}`.",
                            shot.id, cf.shot_id
                        ),
                        Some("Point `continue_from.shot_id` to an existing shot or set `continue_from: null`.".into()),
                    ));
                }
            }

            // Keyframes validation (`cr-757`)
            if shot.keyframes.len() > MAX_SHOT_KEYFRAMES {
                issues.push(TimelineIssue::new(
                    format!("shots[{si}].keyframes"),
                    "too_many_keyframes",
                    format!(
                        "Shot `{}` has {} keyframes (max {MAX_SHOT_KEYFRAMES}).",
                        shot.id,
                        shot.keyframes.len()
                    ),
                    Some(format!("Keep at most {MAX_SHOT_KEYFRAMES} keyframes per shot.")),
                ));
            }
            let mut seen_kf_frames: BTreeMap<u32, usize> = BTreeMap::new();
            for (ki, kf) in shot.keyframes.iter().enumerate() {
                if !kf.at_s.is_finite() || kf.at_s < 0.0 {
                    issues.push(TimelineIssue::new(
                        format!("shots[{si}].keyframes[{ki}].at_s"),
                        "invalid_keyframe_time",
                        format!("Keyframe timestamp {}s must be finite and >= 0.", kf.at_s),
                        None,
                    ));
                } else if fps_valid && shot.frames > 0 {
                    let raw = kf.at_s * self.fps.as_f64();
                    let quantized = if raw.is_finite() && raw <= u32::MAX as f64 {
                        raw.round() as u32
                    } else {
                        u32::MAX
                    };
                    if quantized >= shot.frames {
                        issues.push(TimelineIssue::new(
                            format!("shots[{si}].keyframes[{ki}].at_s"),
                            "keyframe_out_of_range",
                            format!(
                                "Keyframe at {}s (frame {quantized}) is past shot `{}`'s {} frames.",
                                kf.at_s, shot.id, shot.frames
                            ),
                            Some(format!(
                                "Set `at_s` below {:.3}s.",
                                f64::from(shot.frames - 1) / self.fps.as_f64()
                            )),
                        ));
                    } else if let Some(prev_ki) = seen_kf_frames.insert(quantized, ki) {
                        issues.push(TimelineIssue::new(
                            format!("shots[{si}].keyframes[{ki}].at_s"),
                            "duplicate_keyframe_frame",
                            format!(
                                "Keyframe [{ki}] ({}s) lands on the same frame ({quantized}) as keyframe [{prev_ki}].",
                                kf.at_s
                            ),
                            Some("Move one keyframe to a distinct frame timestamp.".into()),
                        ));
                    }
                }
                if !is_valid_sha256(&kf.image) {
                    let Some(inner) = unwrap_single_mention(&kf.image) else {
                        issues.push(TimelineIssue::new(
                            format!("shots[{si}].keyframes[{ki}].image"),
                            "invalid_keyframe_image",
                            format!(
                                "Keyframe image `{}` must be a `<Mention>` or `sha256:<64 hex>`.",
                                kf.image
                            ),
                            None,
                        ));
                        continue;
                    };
                    let Some(parsed) = parse_inline_frame_mention(inner) else {
                        issues.push(TimelineIssue::new(
                            format!("shots[{si}].keyframes[{ki}].image"),
                            "invalid_keyframe_mention",
                            format!("Keyframe image `<{inner}>` is not a valid mention."),
                            None,
                        ));
                        continue;
                    };
                    if let Some((_, target_shot)) = shot_by_key.get(&name_key(parsed.name)).copied() {
                        match parsed.selector {
                            Some(sel) if fps_valid => {
                                if let Err(e) = sel.resolve_editorial_frame(target_shot.frames, self.fps) {
                                    issues.push(TimelineIssue::new(
                                        format!("shots[{si}].keyframes[{ki}].image"),
                                        "shot_frame_out_of_bounds",
                                        e.to_string(),
                                        None,
                                    ));
                                }
                            }
                            None => {
                                issues.push(TimelineIssue::new(
                                    format!("shots[{si}].keyframes[{ki}].image"),
                                    "shot_ref_needs_frame_selector",
                                    format!(
                                        "Keyframe `<{inner}>` references shot `{}` without a single-frame selector.",
                                        target_shot.id
                                    ),
                                    Some(format!(
                                        "Specify a single frame like `<{}:last>` or `<{}:2.0s>`.",
                                        target_shot.id, target_shot.id
                                    )),
                                ));
                            }
                            _ => {}
                        }
                    }
                }
            }

            // Reference Tray validation
            let mut whom = BTreeSet::new();
            for (ri, r) in shot.refs.iter().enumerate() {
                match r {
                    ShotRef::ShotFrame { shot_id, selector, label, subject, place } => {
                        let name = label.as_deref().map(str::trim).unwrap_or_default();
                        let looks = subject.as_deref().map(str::trim);
                        let wrong = match looks {
                            None if *place => Some("`place` needs a `subject`: what the place looks like."),
                            None => None,
                            Some(looks) if looks.is_empty() || looks.chars().count() > MAX_LOOKS => Some("`subject` says in 1 to 400 characters what they look like."),
                            Some(_) if !is_plain_name(name) => Some("Who's taken over from another shot needs a `label`, their name: letters, digits, spaces, `_` and `-`, 48 at most."),
                            Some(_) if !whom.insert(name_key(name)) => Some("Two of the same name are taken over into one shot."),
                            Some(_) => None,
                        };
                        if let Some(why) = wrong {
                            issues.push(TimelineIssue::new(format!("shots[{si}].refs[{ri}]"), "invalid_shot_subject", why.to_owned(), None));
                        }
                        let Some((_, target_shot)) = shot_by_key.get(&name_key(shot_id)).copied() else {
                            issues.push(TimelineIssue::new(
                                format!("shots[{si}].refs[{ri}].shot_id"),
                                "unknown_ref_shot",
                                format!("ShotFrame ref names unknown shot `{shot_id}`."),
                                None,
                            ));
                            continue;
                        };
                        if fps_valid
                            && let Err(e) = selector.resolve_editorial_frame(target_shot.frames, self.fps)
                        {
                            issues.push(TimelineIssue::new(
                                format!("shots[{si}].refs[{ri}].selector"),
                                "shot_frame_out_of_bounds",
                                e.to_string(),
                                None,
                            ));
                        }
                    }
                    ShotRef::Mention { mention, .. } => {
                        if let Some(inner) = unwrap_single_mention(mention)
                            && let Some(parsed) = parse_inline_frame_mention(inner)
                            && let Some((_, target_shot)) = shot_by_key.get(&name_key(parsed.name)).copied()
                        {
                            match parsed.selector {
                                Some(sel) if fps_valid => {
                                    if let Err(e) = sel.resolve_editorial_frame(target_shot.frames, self.fps) {
                                        issues.push(TimelineIssue::new(
                                            format!("shots[{si}].refs[{ri}].mention"),
                                            "shot_frame_out_of_bounds",
                                            e.to_string(),
                                            None,
                                        ));
                                    }
                                }
                                None => {
                                    issues.push(TimelineIssue::new(
                                        format!("shots[{si}].refs[{ri}].mention"),
                                        "shot_ref_needs_frame_selector",
                                        format!(
                                            "Reference `<{inner}>` names shot `{}` without a single-frame selector.",
                                            target_shot.id
                                        ),
                                        Some(format!(
                                            "Use `<{}:last>`, `<{}:2.0s>`, or a `shot_frame` ref.",
                                            target_shot.id, target_shot.id
                                        )),
                                    ));
                                }
                                _ => {}
                            }
                        }
                    }
                    ShotRef::Digest { sha256, take_id, .. } => {
                        if !is_valid_sha256(sha256) {
                            issues.push(TimelineIssue::new(
                                format!("shots[{si}].refs[{ri}].sha256"),
                                "invalid_sha256",
                                "Digest reference needs an exact `sha256:<64 hex>` digest.",
                                None,
                            ));
                        }
                        if take_id.as_ref().is_some_and(|t| t.trim().is_empty()) {
                            issues.push(TimelineIssue::new(
                                format!("shots[{si}].refs[{ri}].take_id"),
                                "invalid_take_id",
                                "Digest reference has an empty `take_id`.",
                                None,
                            ));
                        }
                    }
                }
            }

            // Prompt inline cross-shot mentions validation
            for inner in extract_bracketed_mentions(&shot.prompt) {
                let Some(parsed) = parse_inline_frame_mention(inner) else {
                    continue;
                };
                if let Some((_, target_shot)) = shot_by_key.get(&name_key(parsed.name)).copied() {
                    match parsed.selector {
                        Some(sel) if fps_valid => {
                            if let Err(e) = sel.resolve_editorial_frame(target_shot.frames, self.fps) {
                                issues.push(TimelineIssue::new(
                                    format!("shots[{si}].prompt"),
                                    "shot_frame_out_of_bounds",
                                    format!("<{inner}>: {e}"),
                                    None,
                                ));
                            }
                        }
                        None => {
                            issues.push(TimelineIssue::new(
                                format!("shots[{si}].prompt"),
                                "shot_ref_needs_frame_selector",
                                format!(
                                    "Prompt mention `<{inner}>` references shot `{}` without a single-frame selector.",
                                    target_shot.id
                                ),
                                Some(format!(
                                    "Specify a single frame like `<{}:last>` or `<{}:2.0s>`.",
                                    target_shot.id, target_shot.id
                                )),
                            ));
                        }
                        _ => {}
                    }
                }
            }
        }

        // 6. Audio tracks validation
        let mut audio_ids = BTreeSet::new();
        let mut lanes: BTreeMap<u8, Vec<(usize, u64, u64, &AudioTrackClip)>> = BTreeMap::new();
        for (ai, clip) in self.audio_tracks.iter().enumerate() {
            if clip.id.trim().is_empty() || !audio_ids.insert(clip.id.as_str()) {
                issues.push(TimelineIssue::new(
                    format!("audio_tracks[{ai}].id"),
                    "invalid_audio_clip_id",
                    format!("Audio track clip at index {ai} needs a distinct non-empty `id`."),
                    None,
                ));
            }
            if clip.lane >= MAX_AUDIO_LANES {
                issues.push(TimelineIssue::new(
                    format!("audio_tracks[{ai}].lane"),
                    "invalid_audio_lane",
                    format!(
                        "Audio track clip `{}` lane {} must be in 0..{MAX_AUDIO_LANES}.",
                        clip.id, clip.lane
                    ),
                    Some("Use lane 0, 1, 2, or 3.".into()),
                ));
            }
            if !is_valid_sha256(&clip.sha256) {
                issues.push(TimelineIssue::new(
                    format!("audio_tracks[{ai}].sha256"),
                    "invalid_sha256",
                    format!("Audio track clip `{}` needs an exact `sha256:<64 hex>` digest.", clip.id),
                    None,
                ));
            }
            if clip.take_id.as_ref().is_some_and(|t| t.trim().is_empty()) {
                issues.push(TimelineIssue::new(
                    format!("audio_tracks[{ai}].take_id"),
                    "invalid_take_id",
                    format!("Audio track clip `{}` has an empty `take_id`.", clip.id),
                    None,
                ));
            }
            if !clip.start_s.is_finite()
                || !clip.end_s.is_finite()
                || clip.start_s < 0.0
                || clip.end_s <= clip.start_s
            {
                issues.push(TimelineIssue::new(
                    format!("audio_tracks[{ai}]"),
                    "invalid_audio_range",
                    format!(
                        "Audio track clip `{}` needs finite `0.0 <= in_s < out_s` (got {}..{}).",
                        clip.id, clip.start_s, clip.end_s
                    ),
                    None,
                ));
                continue;
            }
            if !clip.gain_db.is_finite() || !(-60.0..=12.0).contains(&clip.gain_db) {
                issues.push(TimelineIssue::new(
                    format!("audio_tracks[{ai}].gain_db"),
                    "invalid_audio_gain",
                    format!(
                        "Audio track clip `{}` gain_db ({}) must be finite in [-60.0, 12.0].",
                        clip.id, clip.gain_db
                    ),
                    None,
                ));
            }
            if clip.at >= self.frames {
                issues.push(TimelineIssue::new(
                    format!("audio_tracks[{ai}].at"),
                    "audio_clip_out_of_timeline",
                    format!(
                        "Audio track clip `{}` starts at frame {}, past timeline length {}.",
                        clip.id, clip.at, self.frames
                    ),
                    None,
                ));
            } else if fps_valid {
                let dur_f = ((clip.end_s - clip.start_s) * self.fps.as_f64()).ceil().max(1.0);
                let dur_u64 = if dur_f.is_finite() && dur_f <= u64::MAX as f64 {
                    dur_f as u64
                } else {
                    u64::MAX / 2
                };
                let start = u64::from(clip.at);
                let end = start.saturating_add(dur_u64);
                lanes.entry(clip.lane).or_default().push((ai, start, end, clip));
            }
        }
        for (lane, mut items) in lanes {
            items.sort_by_key(|(_, start, _, _)| *start);
            for pair in items.windows(2) {
                if pair[1].1 < pair[0].2 {
                    issues.push(TimelineIssue::new(
                        format!("audio_tracks[{}]", pair[1].0),
                        "overlapping_audio_clips",
                        format!(
                            "Audio lane {lane} clip `{}` overlaps `{}`.",
                            pair[1].3.id, pair[0].3.id
                        ),
                        Some("Move one audio clip to another lane (0..3) or trim its range.".into()),
                    ));
                }
            }
        }

        // 7. Continuity ledger validation (`cl-1846`/`cl-1848`)
        if let Some(ledger) = &self.continuity {
            validate_continuity_ledger(ledger, &shot_by_key, &mut issues);
        }

        // 8. DAG acyclicity (skip when duplicate shot IDs exist to avoid aliasing distinct shots)
        let has_duplicate_shot_ids = issues.iter().any(|i| i.code == "duplicate_shot_id");
        if !has_duplicate_shot_ids && let Err(cycle) = self.schedule() {
            let chain = cycle.cycle_shots.join(" -> ");
            let remedy = cycle.suggested_break.as_ref().map(|edge| {
                format!(
                    "Remove dependency `{}` -> `{}` at `{}`.",
                    edge.from_shot, edge.to_shot, edge.field_path
                )
            });
            let path = cycle
                .participating_edges
                .first()
                .map(|e| e.field_path.clone())
                .unwrap_or_else(|| "shots".to_owned());
            issues.push(TimelineIssue::new(
                path,
                "timeline_dependency_cycle",
                format!("Cyclic shot dependency detected: {chain}."),
                remedy,
            ));
        }

        issues
    }

    /// Validate all structural and DAG invariants, failing on the first issue.
    pub fn validate(&self) -> Result<()> {
        if let Some(first) = self.validate_detailed().into_iter().next() {
            return Err(MediaError::Config(first.message));
        }
        Ok(())
    }
}

/// The most characters that say how somebody looks.
pub const MAX_LOOKS: usize = 400;

/// Whether `name` can stand in a shot's words as `<name>` and be nothing else there.
pub fn is_plain_name(name: &str) -> bool {
    let allowed = |c: char| c.is_alphanumeric() || matches!(c, ' ' | '_' | '-');
    name.starts_with(char::is_alphabetic) && name.chars().count() <= 48 && name.chars().all(allowed)
}

fn is_valid_continuity_slug(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 48
        && id
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'_' | b'-'))
}

fn validate_continuity_ledger(
    ledger: &ContinuityLedger,
    shot_by_key: &BTreeMap<String, (usize, &Shot)>,
    issues: &mut Vec<TimelineIssue>,
) {
    if ledger.version != CONTINUITY_LEDGER_VERSION {
        issues.push(TimelineIssue::new(
            "continuity.version",
            "invalid_continuity_version",
            format!(
                "Continuity ledger version must be {CONTINUITY_LEDGER_VERSION}, got {}.",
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
                "Continuity ledger holds {} entities (max {MAX_CONTINUITY_ENTITIES}).",
                ledger.entities.len()
            ),
            None,
        ));
    }
    if ledger.setting.props.len() > MAX_CONTINUITY_PROPS {
        issues.push(TimelineIssue::new(
            "continuity.setting.props",
            "too_many_continuity_props",
            format!(
                "Continuity ledger holds {} props (max {MAX_CONTINUITY_PROPS}).",
                ledger.setting.props.len()
            ),
            None,
        ));
    }
    if ledger.state_log.len() > MAX_CONTINUITY_STATE_LOG {
        issues.push(TimelineIssue::new(
            "continuity.state_log",
            "too_many_continuity_state_log",
            format!(
                "Continuity ledger holds {} state_log entries (max {MAX_CONTINUITY_STATE_LOG}).",
                ledger.state_log.len()
            ),
            None,
        ));
    }
    let mut seen_props = BTreeSet::new();
    for (pi, prop) in ledger.setting.props.iter().enumerate() {
        if !is_valid_continuity_slug(&prop.id) || !seen_props.insert(prop.id.as_str()) {
            issues.push(TimelineIssue::new(
                format!("continuity.setting.props[{pi}].id"),
                "invalid_continuity_prop_id",
                format!(
                    "Continuity prop id `{}` must be unique and match [a-z0-9_-]{{1,48}}.",
                    prop.id
                ),
                None,
            ));
        }
    }
    let mut seen_entities = BTreeSet::new();
    for (ei, entity) in ledger.entities.iter().enumerate() {
        if !is_valid_continuity_slug(&entity.id) || !seen_entities.insert(entity.id.as_str()) {
            issues.push(TimelineIssue::new(
                format!("continuity.entities[{ei}].id"),
                "invalid_continuity_entity_id",
                format!(
                    "Continuity entity id `{}` must be unique and match [a-z0-9_-]{{1,48}}.",
                    entity.id
                ),
                None,
            ));
        }
    }
    for (li, entry) in ledger.state_log.iter().enumerate() {
        if !shot_by_key.contains_key(&name_key(&entry.shot_id)) {
            issues.push(TimelineIssue::new(
                format!("continuity.state_log[{li}].shot_id"),
                "unknown_continuity_shot_id",
                format!(
                    "Continuity state_log[{li}] references unknown shot `{}`.",
                    entry.shot_id
                ),
                None,
            ));
        }
        if entry.deltas.len() > MAX_STATE_LOG_DELTAS {
            issues.push(TimelineIssue::new(
                format!("continuity.state_log[{li}].deltas"),
                "too_many_continuity_deltas",
                format!(
                    "Continuity state_log[{li}] has {} deltas (max {MAX_STATE_LOG_DELTAS}).",
                    entry.deltas.len()
                ),
                None,
            ));
        }
    }
    if let Ok(encoded) = serde_json::to_vec(ledger)
        && encoded.len() > MAX_CONTINUITY_JSON_BYTES
    {
        issues.push(TimelineIssue::new(
            "continuity",
            "continuity_ledger_too_large",
            format!(
                "Continuity ledger serialized size is {} bytes (max {MAX_CONTINUITY_JSON_BYTES}).",
                encoded.len()
            ),
            Some("Keep continuity notes concise and prune stale state_log entries.".into()),
        ));
    }
}

mod dag;
pub use dag::{CycleError, DepEdge, DepKind, Schedule};

mod windows;
pub use windows::{
    AssemblyPlan, AudioLane, AudioLaneClip, AudioPiece, AudioPieceSource, EditPlateSpec, Goes,
    ShotFramePlan, VideoPiece, VideoPieceSource,
};

#[cfg(feature = "ffmpeg")]
mod media;
#[cfg(feature = "ffmpeg")]
pub use media::{Prepared, ShotMedia, extract_single_frame_png, materialize_audio_slice};

#[cfg(test)]
mod tests;

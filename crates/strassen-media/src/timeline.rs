//! Project video timeline. All intervals are zero-based and end-exclusive.
//! Drafts may have gaps and empty prompts. Rendering requires a complete plan.
use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::{MediaError, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rate {
    pub num: u32,
    pub den: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Source {
    /// Output frame where the trimmed clip begins.
    pub at: u32,
    #[serde(rename = "in")]
    pub start: u32,
    #[serde(rename = "out")]
    pub end: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub take_id: Option<String>,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Span {
    pub id: String,
    pub start: u32,
    pub end: u32,
    pub prompt: String,
    /// False continues the preceding shot when there is one.
    pub cut: bool,
    /// What holds in all of a shot that's longer than its model makes in one go, as Qwen-4 divided it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub same: Option<Same>,
    /// What happens in each of its segments. They fill it, and a line between two is no cut.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub segments: Option<Vec<Segment>>,
}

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

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Segment {
    pub start: u32,
    pub end: u32,
    pub prompt: String,
    /// The moment it ends on, where the next one begins.
    #[serde(default)]
    pub ends: String,
    /// Whom the picture shows at that moment, and whether it shows the place. None: nobody said.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub in_picture: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub place_in_picture: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Timeline {
    pub version: u32,
    pub fps: Rate,
    pub frames: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<Source>,
    pub generate: Vec<Span>,
}

impl Timeline {
    /// Validate the editable rows without opening media, running models or changing the draft.
    pub fn validate(&self) -> Result<()> {
        self.ordered().map(drop)
    }

    fn ordered(&self) -> Result<Vec<(usize, &Span)>> {
        let invalid = |why: &str| MediaError::Config(why.to_owned());
        let limit = i32::MAX as u32;
        if self.version != 1 {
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
            let digest = src.sha256.strip_prefix("sha256:").unwrap_or_default();
            if digest.len() != 64
                || !digest
                    .bytes()
                    .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
                || src.take_id.as_ref().is_some_and(|id| id.trim().is_empty())
            {
                return Err(invalid(
                    "The source needs an exact sha256: digest and a valid take ID if supplied.",
                ));
            }
        }
        let mut ids = BTreeSet::new();
        let mut spans: Vec<_> = self.generate.iter().enumerate().collect();
        spans.sort_unstable_by_key(|(_, s)| s.start);
        let mut cursor = 0;
        for &(_, span) in &spans {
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
                let filled = segments.iter().try_fold(span.start, |at, part| (part.start == at && part.end > at).then_some(part.end));
                if filled != Some(span.end) {
                    return Err(invalid("A shot's segments must fill it without gaps."));
                }
            }
            cursor = span.end;
        }
        Ok(spans)
    }
}

mod windows;
pub use windows::{Goes, Kind, Plan, Window};

#[cfg(feature = "ffmpeg")]
mod media;
#[cfg(feature = "ffmpeg")]
pub use media::Prepared;

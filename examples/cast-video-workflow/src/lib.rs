//! A small caller of the published H3 functions. No model loading or video processing.
#![forbid(unsafe_code)]

use cozy_sdk::models::{MinimaxH3EditRequest, MinimaxH3GenerateRequest};
use cozy_sdk::{CallSpec, CozyCtx, CozyError, ModelRequest, ScopedArtifact};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::HashSet;

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Intent {
    /// Preserve the original shot. Each actor identifies a performer to replace.
    Swap,
    /// Borrow the performance with the motion adapter and generate a new setting.
    Motion,
    /// Use the clip as a visual example, with no demand for frame-aligned motion.
    Inspiration,
    /// No source clip. The prompt supplies the action and scene.
    Create,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Actor {
    /// Named image input, also the name used in angle brackets in the action.
    pub name: String,
    /// Description of the destination character and requested look.
    pub appearance: String,
    /// Optional second image input for body and wardrobe.
    pub body: Option<String>,
    /// Appearance or role in the original shot, only for a swap or motion transfer.
    pub source_role: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Shot {
    pub intent: Intent,
    pub cast: Vec<Actor>,
    pub action: String,
    pub seconds: u8,
    pub seed: i64,
    /// Return the actual outgoing request without scheduling a render.
    #[serde(default)]
    pub preview: bool,
}

fn invalid(reason: impl Into<String>) -> CozyError {
    CozyError::validation("cast_video", reason)
}

fn prose(text: &str) -> bool {
    !text.trim().is_empty() && !text.contains(['<', '>', '\r', '\n'])
}

fn label(text: &str) -> bool {
    !text.is_empty()
        && text != "source"
        && text
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-'))
}

fn action_text(input: &str, cast: &[Actor]) -> Result<String, CozyError> {
    let mut text = input;
    let mut out = String::new();
    while let Some((before, rest)) = text.split_once('<') {
        if before.contains('>') {
            return Err(invalid("Unmatched > in the action."));
        }
        let (name, tail) = rest
            .split_once('>')
            .ok_or_else(|| invalid("Unclosed actor name."))?;
        let index = cast
            .iter()
            .position(|a| a.name == name)
            .ok_or_else(|| invalid(format!("Unknown actor <{name}>.")))?;
        out.push_str(before);
        out.push_str(&format!("<Subject {}>", index + 1));
        text = tail;
    }
    if text.contains('>') || input.contains(['\r', '\n']) || input.trim().is_empty() {
        return Err(invalid(
            "Use a nonempty, single-line action with <actor> references.",
        ));
    }
    out.push_str(text);
    Ok(out)
}

/// Build only a call description. The caller remains responsible for owning input handles.
/// All actor positions and picture numbers follow the supplied order.
pub fn plan(
    shot: &Shot,
    source: Option<&str>,
    mut image: impl FnMut(&str) -> Result<String, CozyError>,
) -> Result<CallSpec, CozyError> {
    if shot.cast.is_empty() || !(5..=15).contains(&shot.seconds) || shot.seed < 0 {
        return Err(invalid(
            "Supply a cast, 5–15 seconds, and a nonnegative seed.",
        ));
    }
    let count = shot
        .cast
        .iter()
        .map(|a| 1 + usize::from(a.body.is_some()))
        .sum::<usize>();
    if count > 9 {
        return Err(invalid(
            "H3 allows up to nine pictures. Reduce the number of views.",
        ));
    }
    let aligned = matches!(shot.intent, Intent::Swap | Intent::Motion);
    let mut inputs = HashSet::new();
    let mut roles = HashSet::new();
    let mut pictures = vec![];
    let mut definitions = vec![];
    let mut assignments = vec![];
    for (i, a) in shot.cast.iter().enumerate() {
        if !prose(&a.appearance) {
            return Err(invalid(
                "Use a plain appearance description for each actor.",
            ));
        }
        let mut view = |name: &str| -> Result<usize, CozyError> {
            if !label(name) || !inputs.insert(name.to_owned()) {
                return Err(invalid(format!("Invalid or reused image input {name:?}.")));
            }
            let number = pictures.len() + 1;
            pictures.push(json!({"key":format!("Picture {number}"),"type":"image","file":image(name)?,"role":"reference","asset_type":"character"}));
            Ok(number)
        };
        let portrait = view(&a.name)?;
        let outfit = match &a.body {
            Some(b) => format!(", with clothing and build from <Picture {}>", view(b)?),
            None => String::new(),
        };
        let subject = format!("<Subject {}>", i + 1);
        definitions.push(format!(
            "{subject} is {}. Use the identity from <Picture {portrait}>{outfit}.",
            a.appearance.trim()
        ));
        match (&shot.intent, a.source_role.as_deref()) {
            (Intent::Swap | Intent::Motion, Some(role))
                if prose(role) && roles.insert(role.trim().to_lowercase()) =>
            {
                let instruction = if matches!(shot.intent, Intent::Swap) {
                    format!(
                        "Replace {} with {subject} throughout the shot.",
                        role.trim()
                    )
                } else {
                    format!("{subject} follows the movements of {}.", role.trim())
                };
                assignments.push(instruction);
            }
            (Intent::Create | Intent::Inspiration, None) => {}
            _ => {
                return Err(invalid(
                    "Provide one distinct original role per performer only for swap or motion.",
                ));
            }
        }
    }
    let action = action_text(&shot.action, &shot.cast)?;
    let goal = match shot.intent {
        Intent::Swap => {
            "Keep all other people, action, framing, lighting and the original scene exactly as filmed."
        }
        Intent::Motion => {
            "Use only the performance and timing from the guide. Use the new setting and the pictured characters."
        }
        Intent::Inspiration => "Use <Video 1> as a visual example for a new shot.",
        Intent::Create => "",
    };
    let mut input = json!({"seed":shot.seed,"duration_s":shot.seconds});
    let target = if aligned {
        let plate = source.ok_or_else(|| invalid("Supply a source video."))?;
        input["plate"] = json!(plate);
        input["edit"] = json!(if matches!(shot.intent, Intent::Swap) {
            "character_swap"
        } else {
            "motion_transfer"
        });
        MinimaxH3EditRequest::TARGET
    } else {
        match (&shot.intent, source) {
            (Intent::Inspiration, Some(clip)) => pictures
                .push(json!({"key":"Video 1","file":clip,"role":"reference","type":"video"})),
            (Intent::Create, None) => {}
            _ => {
                return Err(invalid(
                    "Inspiration requires a source video. Create takes no source video.",
                ));
            }
        }
        MinimaxH3GenerateRequest::TARGET
    };
    let summary = format!("{} {action}", assignments.join(" "));
    let text = format!(
        "subject_definitions:\n{}\n\nsummary:\n{}\n\ndetailed_description:\n[Shot 1] {action} {goal}",
        definitions.join("\n"),
        summary.trim()
    );
    input["prompt"] = json!({"text":text.trim(),"references":pictures});
    Ok(CallSpec::new(target, input))
}

pub async fn run(ctx: &CozyCtx, shot: Shot) -> Result<Value, CozyError> {
    let source = ctx.get_input("source");
    let mut held = Vec::new();
    let spec = plan(&shot, source.as_ref().map(ScopedArtifact::id), |name| {
        let art = ctx
            .get_input(name)
            .ok_or_else(|| invalid(format!("Missing input {name}.")))?;
        let id = art.id().to_owned();
        held.push(art);
        Ok(id)
    })?;
    if shot.preview {
        return Ok(json!({"target":spec.target,"input":spec.input}));
    }
    let target = spec.target.clone();
    let result = ctx.call(spec).await?;
    let mut movie = result
        .into_artifacts()
        .into_iter()
        .find(|v| v.media_type().starts_with("video/"))
        .ok_or_else(|| invalid("The render returned no video."))?;
    ctx.emit_output("video", &mut movie).await?;
    Ok(json!({"target":target,"video":movie.id()}))
}

#[cfg(target_arch = "wasm32")]
cozy_sdk::export_workflow!(run);

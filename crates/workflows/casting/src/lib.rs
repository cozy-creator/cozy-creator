//! A separate, opt-in shot inspection. The editor owns the replacement bindings.
//! Only the source clip and the original performers' descriptions go to Qwen.
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use cozy_model_catalog::models::{
    casting::{PlanInput, SPEC},
    qwen4::AskInput,
};
use cozy_plugin_spec::ModelInputs as _;
use serde::{Deserialize, Serialize};
use serde_json::json;
use strassen::prelude::*;
use strassen_model::{EntrypointPrepareHints, TypedEntrypointPackage};

#[derive(Clone, Debug, Serialize, Deserialize, WireSchema)]
pub struct Plan {
    /// Exactly one record per requested role, in the caller's order.
    pub observations: Vec<Observation>,
}

#[derive(Clone, Debug, Serialize, Deserialize, WireSchema)]
pub struct Observation {
    pub source: String,
    pub status: String,
    pub appearance: String,
    pub motion: String,
}

pub fn package() -> TypedEntrypointPackage {
    TypedEntrypointPackage::new(&SPEC).with_entrypoint(&PLAN_REGISTRATION, |_: &PlanInput, ctx| {
        Ok(EntrypointPrepareHints::typed(ctx.entrypoint))
    })
}

fn invalid(message: impl ToString) -> AuthorError {
    AuthorError::InvalidOp {
        op: "casting".into(),
        detail: message.to_string(),
    }
}

fn question(input: &PlanInput) -> Result<AskInput> {
    if !(2..=4).contains(&input.roles.len()) {
        return Err(invalid("Describe two to four distinct source performers."));
    }
    let mut seen = BTreeSet::new();
    let mut sources = BTreeMap::new();
    let mut properties = BTreeMap::new();
    for (i, source) in input.roles.iter().enumerate() {
        let normalized = source.split_whitespace().collect::<Vec<_>>().join(" ");
        if normalized.is_empty()
            || normalized.len() > 512
            || source.contains(['<', '>'])
            || !seen.insert(normalized.to_lowercase())
        {
            return Err(invalid(
                "Use a different short description for each original performer, without media tags.",
            ));
        }
        let key = format!("source_{}", i + 1);
        sources.insert(key.clone(), normalized);
        properties.insert(
            key,
            json!({
                "type": "object",
                "properties": {
                    "status": {"type": "string", "enum": ["seen", "ambiguous", "absent"]},
                    "appearance": {"type": "string"},
                    "motion": {"type": "string"}
                },
                "required": ["status", "appearance", "motion"],
                "additionalProperties": false
            }),
        );
    }

    // The video is already a staged clip. Reuse the LLM's bounded, timestamped
    // sampler in the GPU child. The orchestrator never decodes or exports frames.
    AskInput::from_wire_value(json!({
        "system": include_str!("casting.txt").trim(),
        "prompt": serde_json::to_string(&sources).map_err(invalid)?,
        "videos": [input.plate.id()],
        "fps": 2.0, "max_frames": 12, "max_edge": 768,
        "temperature": 0.0, "thinking": false, "max_tokens": 512,
        "schema": {
            "type": "object", "properties": properties,
            "required": sources.keys().collect::<Vec<_>>(),
            "additionalProperties": false
        }
    }))
    .map_err(invalid)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Evidence {
    status: String,
    appearance: String,
    motion: String,
}

fn observations(roles: Vec<String>, answer: &str) -> Result<Plan> {
    let mut by_key: BTreeMap<String, Evidence> = serde_json::from_str(answer).map_err(invalid)?;
    let mut observations = Vec::with_capacity(roles.len());
    for (i, source) in roles.into_iter().enumerate() {
        let key = format!("source_{}", i + 1);
        let evidence = by_key
            .remove(&key)
            .ok_or_else(|| invalid(format!("Missing {key}.")))?;
        // Report uncertainty without turning guesses into instructions. An
        // observation never supplies a picture index or a destination identity.
        let (appearance, motion) = match evidence.status.as_str() {
            "seen" => {
                let cue = |s: &str| -> Result<String> {
                    let text = s.split_whitespace().collect::<Vec<_>>().join(" ");
                    if text.is_empty() || text.contains(['<', '>']) {
                        return Err(invalid(format!("Missing or invalid visual cue for {key}.")));
                    }
                    Ok(text)
                };
                (cue(&evidence.appearance)?, cue(&evidence.motion)?)
            }
            "ambiguous" | "absent" => (String::new(), String::new()),
            _ => return Err(invalid("Unexpected performer status.")),
        };
        observations.push(Observation {
            source,
            status: evidence.status,
            appearance,
            motion,
        });
    }
    if !by_key.is_empty() {
        return Err(invalid("The answer added unrequested performers."));
    }
    Ok(Plan { observations })
}

#[entrypoint(package = "_/casting")]
async fn plan(req: &mut Request<'_>, input: PlanInput) -> Result<Plan> {
    let ask = question(&input)?;
    req.stage("Inspecting the original performers");
    let reply = req.spawn(qwen_lm::qwen4_ops::ASK, ask).await?;
    req.check_cancelled()?;
    let [answer] = reply.texts.as_slice() else {
        return Err(invalid("Expected one casting report."));
    };
    observations(input.roles, answer)
}

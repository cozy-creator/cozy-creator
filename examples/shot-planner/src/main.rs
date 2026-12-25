//! Local editorial planning. Only sampled frames and source cues go to the named
//! Qwen4 worker. Character bindings and the decision to render stay with the editor.
#![forbid(unsafe_code)]

mod cuts;

use clap::Parser;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{collections::BTreeSet, path::PathBuf, process::Command};

#[derive(Parser)]
struct Args {
    /// Local, edited source clip. Run from a scratch Cozy project.
    video: PathBuf,
    /// One existing machine for Qwen4. No automatic machine selection or rental.
    #[arg(long)]
    on: String,
    /// Source performer cue and replacement Character name, optionally with .Look.
    #[arg(long = "replace", value_name = "SOURCE=CHARACTER", required = true)]
    cast: Vec<String>,
    /// Locate cuts and print the ranges without submitting any model calls.
    #[arg(long)]
    cuts_only: bool,
}

struct Role {
    cue: String,
    name: String,
}

// Match Calcifer's project::graph::name_key without linking the server.
fn name_key(name: &str) -> String {
    name.replace(['_', '-'], " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn roles(specs: &[String]) -> Result<Vec<Role>, String> {
    if !(1..=4).contains(&specs.len()) {
        return Err("Provide one to four source performers.".into());
    }
    let mut cues = BTreeSet::new();
    let mut actors = BTreeSet::new();
    let mut out = vec![];
    for spec in specs {
        let (cue, name) = spec
            .split_once('=')
            .ok_or("Use --replace 'source cue=Character.Look'")?;
        let cue = cue.split_whitespace().collect::<Vec<_>>().join(" ");
        let name = name.trim();
        let token = |s: &str| {
            !s.is_empty()
                && s.chars()
                    .all(|c| c.is_alphanumeric() || c == '_' || c == '-')
        };
        let (actor, look) = name
            .split_once('.')
            .map_or((name, None), |(a, b)| (a, Some(b)));
        let actor_key = name_key(actor);
        if cue.is_empty()
            || cue.len() > 256
            || cue.contains(['<', '>'])
            || !token(actor)
            || matches!(actor_key.as_str(), "" | "self")
            || look.is_some_and(|l| {
                !token(l)
                    || !l.chars().any(char::is_alphabetic)
                    || matches!(
                        name_key(l).as_str(),
                        "cleaned" | "image" | "video" | "audio" | "file"
                    )
            })
        {
            return Err(
                "Use plain source cues and valid Character or Character.Look names.".into(),
            );
        }
        if !cues.insert(cue.to_lowercase()) || !actors.insert(actor_key) {
            return Err("Each source cue and replacement Character must be distinct.".into());
        }
        out.push(Role {
            cue,
            name: name.into(),
        });
    }
    Ok(out)
}

fn key(i: usize) -> String {
    format!("source_{}", i + 1)
}

fn question(cast: &[Role]) -> (Value, Value) {
    let mut sources = json!({});
    let mut fields = json!({});
    for (i, role) in cast.iter().enumerate() {
        sources[key(i)] = json!(role.cue);
        fields[key(i)] = json!({
            "type":"object","properties":{
                "status":{"type":"string","enum":["seen","ambiguous","absent"]},
                "cue":{"type":"string"},"action":{"type":"string"}
            },"required":["status","cue","action"],"additionalProperties":false
        });
    }
    let schema = json!({"type":"object","properties":fields,
        "required":(0..cast.len()).map(key).collect::<Vec<_>>(),"additionalProperties":false});
    (sources, schema)
}

fn inspect_shot(on: &str, shot: &cuts::Shot, cast: &[Role]) -> Result<(String, Value), String> {
    let (sources, schema) = question(cast);
    let mut cmd = Command::new("cozy");
    cmd.args([
        "run",
        "_/qwen4/ask",
        "--on",
        on,
        "--no-enhance",
        "--full",
        "--json",
        "temperature=0",
        "thinking=false",
        "max_tokens=768",
    ]);
    for path in &shot.stills {
        cmd.arg("--file").arg(format!("images={}", path.display()));
    }
    let response = cmd
        .arg(format!("system={}", include_str!("evidence.txt").trim()))
        .arg(format!("prompt:={}", json!(sources.to_string())))
        .arg(format!("schema:={schema}"))
        .output()
        .map_err(|e| format!("Could not run cozy: {e}"))?;
    let result = response
        .stdout
        .split(|&b| b == b'\n')
        .rev()
        .find(|s| !s.is_empty())
        .and_then(|line| serde_json::from_slice::<Value>(line).ok())
        .ok_or_else(|| {
            format!(
                "No Cozy receipt: {}",
                String::from_utf8_lossy(&response.stderr)
            )
        })?;
    let r = &result["run"];
    if !response.status.success() || r["status"] != "completed" || r["machine"] != on {
        return Err(format!(
            "Inspection on {on} failed: {}",
            result.get("error").unwrap_or(r)
        ));
    }
    let text = r["result"]["texts"][0]
        .as_str()
        .ok_or("Qwen4 did not return a report")?;
    let report = serde_json::from_str(text).map_err(|e| format!("Invalid report: {e}"))?;
    Ok((r["name"].as_str().unwrap_or_default().to_owned(), report))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Evidence {
    status: String,
    cue: String,
    action: String,
}

fn decision(cast: &[Role], report: Value) -> Result<Value, String> {
    let mut by_key = serde_json::from_value::<std::collections::BTreeMap<String, Evidence>>(report)
        .map_err(|e| e.to_string())?;
    let mut found = vec![];
    let mut notes = vec![];
    let mut edits = vec![];
    let mut uncertain = false;
    let mut cues = BTreeSet::new();
    for (i, role) in cast.iter().enumerate() {
        let row = by_key
            .remove(&key(i))
            .ok_or_else(|| format!("Missing {}", key(i)))?;
        let mut note = json!({"source":role.cue,"replacement":role.name,"status":row.status});
        match row.status.as_str() {
            "seen" => {
                if row.cue.trim().is_empty()
                    || row.action.trim().is_empty()
                    || !cues.insert(row.cue.trim().to_lowercase())
                {
                    uncertain = true;
                }
                note["visible_cue"] = json!(row.cue);
                note["action"] = json!(row.action);
                found.push(role.name.as_str());
                edits.push(format!("Replace the {} with <{}>.", role.cue, role.name));
            }
            "absent" => {}
            "ambiguous" => uncertain = true,
            _ => return Err("Unknown visibility status".into()),
        }
        notes.push(note);
    }
    if !by_key.is_empty() {
        return Err("Unexpected performer in report".into());
    }
    let proposal = if uncertain {
        found.clear();
        "review"
    } else if found.is_empty() {
        "keep_source"
    } else {
        "replace"
    };
    // Only the editor can supply casting instructions. Model prose remains
    // evidence for review and is never pasted into an executable prompt.
    let prompt = (!found.is_empty()).then(|| {
        format!(
            "{} Keep the original camera, action, lighting and other people unchanged.",
            edits.join(" ")
        )
    });
    Ok(
        json!({"proposal":proposal, "characters":found, "observations":notes, "edit_instruction":prompt}),
    )
}

fn run(args: Args) -> Result<Value, String> {
    // The CLI folds machine names before submission. Verify the same spelling on return.
    let on = args.on.to_ascii_lowercase();
    if on.trim().is_empty()
        || on.trim() != on
        || on.contains([',', ':'])
        || matches!(on.as_str(), "any" | "new")
    {
        return Err("Pass one existing machine with --on.".into());
    }
    let cast = roles(&args.cast)?;
    let dir = tempfile::tempdir().map_err(|e| e.to_string())?;
    let shots = cuts::inspect(&args.video, dir.path())?;
    let mut output = vec![];
    for (i, shot) in shots.iter().enumerate() {
        let mut entry = json!({"shot":i+1,"first_frame":shot.first,"end_frame_exclusive":shot.end,
            "start_s":shot.start_s,"end_s":shot.end_s,"sample_count":shot.stills.len()});
        if !args.cuts_only {
            let (job, report) =
                inspect_shot(&on, shot, &cast).map_err(|e| format!("Shot {}: {e}", i + 1))?;
            entry["run"] = json!(job);
            entry["casting"] = decision(&cast, report)?;
        }
        output.push(entry);
    }
    Ok(json!({"review_required":true,"shots":output}))
}

fn main() -> Result<(), String> {
    println!(
        "{}",
        serde_json::to_string_pretty(&run(Args::parse())?).map_err(|e| e.to_string())?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_guess_can_reassign_or_introduce_a_character() {
        let cast = roles(&[
            "person in blue=Eve".into(),
            "person in red=Jay.Winter".into(),
        ])
        .unwrap();
        assert!(roles(&["blue=Jay-One".into(), "red=jay__one.Winter".into()]).is_err());
        for invalid in ["blue=-_", "blue=Self", "blue=Jay.Video"] {
            assert!(roles(&[invalid.into()]).is_err());
        }
        let (_, schema) = question(&cast);
        assert_eq!(schema["required"], json!(["source_1", "source_2"]));
        let yes = json!({"status":"seen","cue":"single red shirt","action":"waves"});
        let no = json!({"status":"absent","cue":"","action":""});
        let mut reply = json!({"source_2":yes,"source_1":no});
        assert_eq!(
            decision(&cast, reply.clone()).unwrap()["characters"],
            json!(["Jay.Winter"])
        );
        reply["source_1"] = yes.clone();
        let conflict = decision(&cast, reply.clone()).unwrap();
        assert_eq!(conflict["proposal"], "review");
        assert_eq!(conflict["characters"], json!([]));
        assert!(conflict["edit_instruction"].is_null());
        reply["source_1"]["status"] = json!("ambiguous");
        assert_eq!(
            decision(&cast, reply.clone()).unwrap()["proposal"],
            "review"
        );
        reply["source_1"] = no.clone();
        reply["source_2"] = no;
        assert_eq!(
            decision(&cast, reply.clone()).unwrap()["proposal"],
            "keep_source"
        );
        reply["source_3"] = yes;
        assert!(decision(&cast, reply).is_err());
        assert!(decision(&cast, json!({})).is_err());
        let four = roles(&["a=A".into(), "b=B".into(), "c=C".into(), "d=D".into()]).unwrap();
        assert_eq!(question(&four).1["required"].as_array().unwrap().len(), 4);
    }
}

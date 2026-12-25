//! Local Qwen4 editorial shot planning onto Cozy's common `video_timeline` v1 schema.
//! Only sampled frames and source cues go to the named Qwen4 worker. Character bindings,
//! timeline editing, and the decision to render always stay with the editor.
#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

mod brief;
mod cuts;
mod plan;
mod project;

use std::path::{Path, PathBuf};
use std::process::Command;

use clap::Parser;
use serde_json::{Value, json};
use strassen_media::timeline::{Source, Timeline};

use brief::{SourceRef, name_key, parse_brief, parse_explicit_roles, parse_video_node_arg};
use plan::{
    ShotSpec, ValidatedBrief, brief_extraction_request, build_timeline_plan, from_explicit_roles,
    shot_inspection_request, validate_brief_extraction,
};
use project::{
    apply_timeline_draft, fetch_target_video_node_rev, fetch_video_node, sha256_file,
};

#[derive(Parser)]
#[command(
    name = "shot-planner",
    about = "Plan per-shot Character edits with Qwen4 and emit an editable Cozy video_timeline v1 draft (never auto-renders)"
)]
struct Args {
    /// Optional local video file. Omit when referencing a project node via `<Edit:VideoNode>` or `--video-node`.
    video: Option<PathBuf>,
    /// One existing machine for Qwen4 (`_/qwen4/ask`). No automatic machine selection or rental.
    #[arg(long, required_unless_present = "cuts_only")]
    on: Option<String>,
    /// Natural-language editing instruction containing `<Character>` / `<Face:Character>` tags
    /// and optionally `<Edit:VideoNode>`.
    #[arg(long, value_name = "INSTRUCTION", conflicts_with = "cast")]
    brief: Option<String>,
    /// Explicit source video node in the current Cozy project (e.g. `Video1` or `Video1.2`).
    #[arg(long, value_name = "VIDEO_NODE")]
    video_node: Option<String>,
    /// Source performer cue and replacement Character (`SOURCE=Character[.Look]` or `SOURCE=Face:Character[.Look]`).
    #[arg(long = "replace", value_name = "SOURCE=CHARACTER", conflicts_with = "brief")]
    cast: Vec<String>,
    /// Optional video-wide edit description (applies to every shot even when named actors are absent).
    #[arg(long, value_name = "TEXT", conflicts_with = "brief")]
    global_edit: Option<String>,
    /// Locate cuts and print source metadata without submitting any model calls.
    #[arg(long)]
    cuts_only: bool,
    /// Opt-in: write the validated `video_timeline` v1 draft onto this project video node via `cozy apply` (never renders).
    #[arg(long, value_name = "VIDEO_NODE", conflicts_with = "cuts_only")]
    apply: Option<String>,
}

struct ResolvedSource {
    path: PathBuf,
    sha256: String,
    take_id: Option<String>,
    node: Option<String>,
    take_number: Option<u32>,
    node_rev: Option<String>,
}

fn validate_machine(raw: &str) -> Result<String, String> {
    // The CLI folds machine names before submission. Verify the same spelling on return.
    let on = raw.to_ascii_lowercase();
    if on.is_empty()
        || on.starts_with('-')
        || on.chars().any(char::is_whitespace)
        || on.contains([',', ':'])
        || matches!(on.as_str(), "any" | "new")
    {
        return Err("Pass one existing machine with --on.".into());
    }
    Ok(on)
}

fn run_qwen4_ask(
    on: &str,
    system: &str,
    prompt_payload: &Value,
    schema: &Value,
    stills: &[PathBuf],
) -> Result<(String, Value), String> {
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
    for path in stills {
        cmd.arg("--file").arg(format!("images={}", path.display()));
    }
    let response = cmd
        .arg(format!("system={}", system.trim()))
        .arg(format!("prompt:={}", json!(prompt_payload.to_string())))
        .arg(format!("schema:={schema}"))
        .output()
        .map_err(|e| format!("Could not run cozy: {e}"))?;
    let result = response
        .stdout
        .split(|&b| b == b'\n')
        .rev()
        .find(|s| !s.trim_ascii().is_empty())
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
            "Qwen4 request on {on} failed: {}",
            result.get("error").unwrap_or(r)
        ));
    }
    let text = r["result"]["texts"][0]
        .as_str()
        .ok_or("Qwen4 did not return a structured JSON report.")?;
    let report = serde_json::from_str(text).map_err(|e| format!("Invalid JSON report: {e}"))?;
    Ok((r["name"].as_str().unwrap_or_default().to_owned(), report))
}

fn resolve_source(
    local_video: Option<&Path>,
    brief_source: Option<&SourceRef>,
    video_node_arg: Option<&SourceRef>,
    apply_target: Option<&SourceRef>,
) -> Result<ResolvedSource, String> {
    let declared_node = match (brief_source, video_node_arg) {
        (Some(a), Some(b)) => {
            if name_key(&a.node) != name_key(&b.node)
                || (a.version.is_some() && b.version.is_some() && a.version != b.version)
            {
                return Err(format!(
                    "`--video-node {}` conflicts with `<Edit:{}>` in `--brief`.",
                    b.node, a.node
                ));
            }
            Some(SourceRef {
                node: a.node.clone(),
                version: a.version.or(b.version),
            })
        }
        (Some(a), None) => Some(a.clone()),
        (None, Some(b)) => Some(b.clone()),
        (None, None) => None,
    };

    if let Some(path) = local_video {
        let local_sha = sha256_file(path)?;
        if let Some(node_ref) = declared_node.as_ref().or(apply_target) {
            let resolved = fetch_video_node(&node_ref.node, node_ref.version)?;
            if resolved.sha256 != local_sha {
                return Err(format!(
                    "Local file {} ({local_sha}) does not match pinned take {} of `{}` ({}).",
                    path.display(),
                    resolved.take_number,
                    resolved.canonical_name,
                    resolved.sha256
                ));
            }
            return Ok(ResolvedSource {
                path: path.to_path_buf(),
                sha256: resolved.sha256,
                take_id: resolved.take_id,
                node: Some(resolved.canonical_name),
                take_number: Some(resolved.take_number),
                node_rev: Some(resolved.rev),
            });
        }
        return Ok(ResolvedSource {
            path: path.to_path_buf(),
            sha256: local_sha,
            take_id: None,
            node: None,
            take_number: None,
            node_rev: None,
        });
    }

    let node_ref = declared_node
        .as_ref()
        .or(apply_target)
        .ok_or("Provide a local video path, `<Edit:VideoNode>` in `--brief`, or `--video-node`.")?;
    let resolved = fetch_video_node(&node_ref.node, node_ref.version)?;
    let local_path = resolved.local_file.ok_or_else(|| {
        format!(
            "Take {} of video node `{}` is not available locally on disk.",
            resolved.take_number, resolved.canonical_name
        )
    })?;
    Ok(ResolvedSource {
        path: local_path,
        sha256: resolved.sha256,
        take_id: resolved.take_id,
        node: Some(resolved.canonical_name),
        take_number: Some(resolved.take_number),
        node_rev: Some(resolved.rev),
    })
}

fn build_applied_next_commands(canonical_target: &str, planned: &plan::TimelinePlan) -> Vec<String> {
    let mut cmds = vec![format!("cozy get {canonical_target}")];
    let is_24fps = u64::from(planned.video_timeline.fps.num)
        == u64::from(planned.video_timeline.fps.den) * 24;
    if !planned.has_unresolved_review_shots
        && let [span] = planned.video_timeline.generate.as_slice()
        && !span.prompt.trim().is_empty()
        && is_24fps
        && (120..=360).contains(&(span.end.saturating_sub(span.start)))
    {
        cmds.push(format!("cozy plan {canonical_target}"));
        cmds.push(format!(
            "cozy render {canonical_target} --video-span {} --on <machine>",
            span.id
        ));
    }
    cmds
}

fn run(args: Args) -> Result<Value, String> {
    let parsed_brief = args.brief.as_deref().map(parse_brief).transpose()?;
    let explicit_roles = if !args.cast.is_empty() {
        Some(parse_explicit_roles(&args.cast)?)
    } else {
        None
    };
    if !args.cuts_only && parsed_brief.is_none() && explicit_roles.is_none() {
        return Err(
            "Provide either `--brief '<Edit:Video1> ...'` or one or more `--replace 'cue=Character'` flags (or `--cuts-only`)."
                .into(),
        );
    }

    let video_node_ref = args
        .video_node
        .as_deref()
        .map(|s| parse_video_node_arg(s, true))
        .transpose()?;
    let apply_target_ref = args
        .apply
        .as_deref()
        .map(|s| parse_video_node_arg(s, false))
        .transpose()?;

    let on = if args.cuts_only {
        None
    } else {
        let raw = args
            .on
            .as_deref()
            .ok_or("Pass one existing machine with --on.")?;
        Some(validate_machine(raw)?)
    };

    let source = resolve_source(
        args.video.as_deref(),
        parsed_brief.as_ref().and_then(|b| b.source.as_ref()),
        video_node_ref.as_ref(),
        apply_target_ref.as_ref(),
    )?;

    // Validate `--apply <TargetNode>` before incurring any FFmpeg work or paid Qwen4 calls.
    let validated_apply_target = if let Some(target_ref) = apply_target_ref {
        let pair = match (&source.node, &source.node_rev) {
            (Some(src_name), Some(src_rev)) if name_key(src_name) == name_key(&target_ref.node) => {
                (src_name.clone(), src_rev.clone())
            }
            _ => fetch_target_video_node_rev(&target_ref.node)?,
        };
        Some(pair)
    } else {
        None
    };

    let dir = tempfile::tempdir().map_err(|e| e.to_string())?;
    let media = cuts::inspect(&source.path, dir.path(), !args.cuts_only)?;

    let source_meta = json!({
        "node": source.node,
        "take_number": source.take_number,
        "take_id": source.take_id,
        "sha256": source.sha256,
        "fps": media.fps,
        "frames": media.total_frames,
        "duration_s": media.duration_s,
    });

    if args.cuts_only {
        let timeline = Timeline {
            version: 1,
            fps: media.fps,
            frames: media.total_frames,
            source: Some(Source {
                at: 0,
                start: 0,
                end: media.total_frames,
                take_id: source.take_id.clone(),
                sha256: source.sha256.clone(),
            }),
            generate: Vec::new(),
        };
        timeline
            .validate()
            .map_err(|e| format!("Invalid source video_timeline: {e}"))?;
        let shots: Vec<Value> = media
            .shots
            .iter()
            .enumerate()
            .map(|(i, s)| {
                json!({
                    "shot": i + 1,
                    "first_frame": s.first,
                    "end_frame_exclusive": s.end,
                    "start_s": s.start_s,
                    "end_s": s.end_s,
                    "sample_frames": s.sample_frames,
                    "sample_count": s.sample_frames.len(),
                })
            })
            .collect();
        return Ok(json!({
            "review_required": true,
            "cuts_only": true,
            "source": source_meta,
            "shots": shots,
            "video_timeline": timeline,
        }));
    }

    let machine = on.as_deref().expect("validated machine when not cuts_only");
    let (validated_brief, extract_run, raw_instruction): (ValidatedBrief, Option<String>, Option<String>) =
        if let Some(pb) = parsed_brief {
            let (payload, schema) = brief_extraction_request(&pb);
            let (run_name, report) = run_qwen4_ask(
                machine,
                include_str!("brief_extract.txt"),
                &payload,
                &schema,
                &[],
            )
            .map_err(|e| format!("Brief extraction: {e}"))?;
            let validated = validate_brief_extraction(&pb.slots, report)?;
            (validated, Some(run_name), Some(pb.instruction))
        } else {
            let roles = explicit_roles.expect("checked above");
            let validated = from_explicit_roles(roles, args.global_edit)?;
            (validated, None, None)
        };

    let shot_specs: Vec<ShotSpec> = media
        .shots
        .iter()
        .enumerate()
        .map(|(i, s)| ShotSpec {
            shot: i + 1,
            first: s.first,
            end: s.end,
            start_s: s.start_s,
            end_s: s.end_s,
            sample_frames: s.sample_frames.clone(),
        })
        .collect();

    let mut reports = Vec::with_capacity(media.shots.len());
    if validated_brief.is_resolved() {
        let (payload, schema) = shot_inspection_request(&validated_brief.roles)?;
        for (i, shot) in media.shots.iter().enumerate() {
            let (job, report) = run_qwen4_ask(
                machine,
                include_str!("evidence.txt"),
                &payload,
                &schema,
                &shot.stills,
            )
            .map_err(|e| format!("Shot {}: {e}", i + 1))?;
            reports.push((Some(job), Some(report)));
        }
    } else {
        for _ in &media.shots {
            reports.push((None, None));
        }
    }

    let planned = build_timeline_plan(
        media.fps,
        media.total_frames,
        source.sha256.clone(),
        source.take_id.clone(),
        &validated_brief,
        &shot_specs,
        reports,
    )?;

    let applied = if let Some((canonical_target, target_rev)) = validated_apply_target {
        let receipt = apply_timeline_draft(&canonical_target, &target_rev, &planned.video_timeline)?;
        let next_cmds = build_applied_next_commands(&canonical_target, &planned);
        Some(json!({
            "node": canonical_target,
            "applied": true,
            "changed": receipt["nodes"][0]["changed"],
            "rev": receipt["merged"]["rev"],
            "next": next_cmds,
        }))
    } else {
        None
    };

    Ok(json!({
        "review_required": planned.review_required,
        "has_unresolved_review_shots": planned.has_unresolved_review_shots,
        "source": source_meta,
        "brief": {
            "instruction": raw_instruction,
            "extract_run": extract_run,
            "global_edit": validated_brief.global_edit,
            "cast": validated_brief.roles,
        },
        "review_notes": planned.review_notes,
        "shots": planned.shots,
        "video_timeline": planned.video_timeline,
        "applied": applied,
    }))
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
    use brief::Scope;
    use plan::Proposal;
    use strassen_media::timeline::{Kind, Rate};

    const SAMPLE_SHA: &str =
        "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    fn three_shots_24fps() -> Vec<ShotSpec> {
        vec![
            ShotSpec {
                shot: 1,
                first: 0,
                end: 144,
                start_s: 0.0,
                end_s: 6.0,
                sample_frames: cuts::sample_indices(0, 144, 6.0),
            },
            ShotSpec {
                shot: 2,
                first: 144,
                end: 288,
                start_s: 6.0,
                end_s: 12.0,
                sample_frames: cuts::sample_indices(144, 288, 6.0),
            },
            ShotSpec {
                shot: 3,
                first: 288,
                end: 432,
                start_s: 12.0,
                end_s: 18.0,
                sample_frames: cuts::sample_indices(288, 432, 6.0),
            },
        ]
    }

    #[test]
    fn parses_natural_language_brief_scopes_looks_and_rejects_conflicts() {
        let parsed = parse_brief(
            "<Edit:Video1> replace the woman with sunglasses with <Character1> and the blue-haired woman with <Face:Character2>, keeping her outfit.",
        )
        .unwrap();
        assert_eq!(
            parsed.source,
            Some(SourceRef {
                node: "Video1".into(),
                version: None,
            })
        );
        assert_eq!(parsed.slots.len(), 2);
        assert_eq!(parsed.slots[0].id, "slot_1");
        assert_eq!(parsed.slots[0].character, "Character1");
        assert_eq!(parsed.slots[0].look, None);
        assert_eq!(parsed.slots[0].scope, Scope::Full);
        assert_eq!(parsed.slots[0].tag, "<Character1>");

        assert_eq!(parsed.slots[1].id, "slot_2");
        assert_eq!(parsed.slots[1].character, "Character2");
        assert_eq!(parsed.slots[1].look, None);
        assert_eq!(parsed.slots[1].scope, Scope::FaceOnly);
        assert_eq!(parsed.slots[1].tag, "<Face:Character2>");

        // Named Looks and take-pinned Edit sources parse cleanly.
        let with_looks = parse_brief(
            "<edit:Video1.2> swap singer with <Eve.Winter> and drummer with <face:Jay.Stage>.",
        )
        .unwrap();
        assert_eq!(
            with_looks.source,
            Some(SourceRef {
                node: "Video1".into(),
                version: Some(2),
            })
        );
        assert_eq!(with_looks.slots[0].tag, "<Eve.Winter>");
        assert_eq!(with_looks.slots[0].look.as_deref(), Some("Winter"));
        assert_eq!(with_looks.slots[0].scope, Scope::Full);
        assert_eq!(with_looks.slots[1].tag, "<Face:Jay.Stage>");
        assert_eq!(with_looks.slots[1].look.as_deref(), Some("Stage"));
        assert_eq!(with_looks.slots[1].scope, Scope::FaceOnly);

        // Reject conflicting scopes, conflicting Looks, duplicates, aliases, and malformed mentions.
        for bad in [
            "<Edit:Video1> swap a with <Character1> and b with <Face:Character1>",
            "<Edit:Video1> swap a with <Character1> and b with <Character1.Winter>",
            "<Edit:Video1> swap a with <Character_1> and b with <character-1>",
            "<Edit:Video1> <Edit:Video2> swap a with <Character1>",
            "<Edit:Hero> swap a with <Hero>",
            "<Edit:Video1> swap a with <Self>",
            "<Edit:Video1> swap a with <Jay.Video>",
            "<Edit:Video1> swap a with <Jay.2>",
            "<Edit:Video1> swap a with <FirstFrame:Jay>",
            "<Edit:Video1> swap a with <>",
            "<Edit:Video1> no character tags at all",
            "<Edit:> swap a with <Character1>",
            "<Edit:Video1> swap a with <Character1",
        ] {
            assert!(parse_brief(bad).is_err(), "expected error for: {bad}");
        }

        // Explicit --replace accepts Face: prefix and rejects invalid/duplicate specs.
        let explicit = parse_explicit_roles(&[
            "woman with sunglasses=Character1".into(),
            "blue-haired woman=Face:Character2.Winter".into(),
        ])
        .unwrap();
        assert_eq!(explicit[0].slot.scope, Scope::Full);
        assert_eq!(explicit[0].slot.tag, "<Character1>");
        assert_eq!(explicit[1].slot.scope, Scope::FaceOnly);
        assert_eq!(explicit[1].slot.tag, "<Face:Character2.Winter>");
        assert!(parse_explicit_roles(&["blue=Jay-One".into(), "red=jay__one.Winter".into()]).is_err());
        for invalid in ["blue=-_", "blue=Self", "blue=Jay.Video"] {
            assert!(parse_explicit_roles(&[invalid.into()]).is_err());
        }
    }

    #[test]
    fn brief_and_visibility_produce_validated_video_timeline_with_keep_source_gap() {
        let parsed = parse_brief(
            "<Edit:Video1> replace the woman with sunglasses with <Character1> and the blue-haired woman with <Face:Character2>, keeping her outfit.",
        )
        .unwrap();
        let (_, extract_schema) = brief_extraction_request(&parsed);
        assert_eq!(
            extract_schema["properties"]["slots"]["required"],
            json!(["slot_1", "slot_2"])
        );

        let validated = validate_brief_extraction(
            &parsed.slots,
            json!({
                "slots": {
                    "slot_1": {
                        "source_cue": "woman with sunglasses",
                        "exceptions": "",
                        "ambiguous": false
                    },
                    "slot_2": {
                        "source_cue": "blue-haired woman",
                        "exceptions": "keeping her outfit",
                        "ambiguous": false
                    }
                },
                "global_edit": "",
                "notes": ""
            }),
        )
        .unwrap();
        assert!(validated.is_resolved());
        assert_eq!(validated.global_edit, None);

        let shots = three_shots_24fps();
        // Shots > 4s sample 5 evenly-spaced frames.
        assert_eq!(shots[0].sample_frames, vec![14, 43, 72, 100, 129]);
        assert_eq!(cuts::sample_indices(0, 72, 3.0), vec![10, 36, 61]);

        let reports = vec![
            (
                Some("SHE-1".into()),
                Some(json!({
                    "performers": {
                        "slot_1": {
                            "status": "seen",
                            "visible_cue": "woman in dark sunglasses at center",
                            "action": "walks along the sidewalk"
                        },
                        "slot_2": { "status": "absent", "visible_cue": "", "action": "" }
                    },
                    "scene": "Sunny sidewalk medium tracking shot"
                })),
            ),
            (
                Some("SHE-2".into()),
                Some(json!({
                    "performers": {
                        "slot_1": { "status": "absent", "visible_cue": "", "action": "" },
                        "slot_2": { "status": "absent", "visible_cue": "", "action": "" }
                    },
                    "scene": "Empty café terrace establishing shot"
                })),
            ),
            (
                Some("SHE-3".into()),
                Some(json!({
                    "performers": {
                        "slot_1": { "status": "absent", "visible_cue": "", "action": "" },
                        "slot_2": {
                            "status": "seen",
                            "visible_cue": "woman with blue hair near doorway",
                            "action": "turns toward camera smiling"
                        }
                    },
                    "scene": "Warm interior doorway medium shot"
                })),
            ),
        ];

        let planned = build_timeline_plan(
            Rate { num: 24, den: 1 },
            432,
            SAMPLE_SHA.into(),
            Some("take-1".into()),
            &validated,
            &shots,
            reports,
        )
        .unwrap();

        assert!(!planned.has_unresolved_review_shots);
        planned.video_timeline.validate().unwrap();
        let exec_plan = planned.video_timeline.plan().unwrap();
        assert_eq!(exec_plan.windows.len(), 3);
        assert_eq!(exec_plan.windows[0].kind, Kind::Edit);
        assert_eq!((exec_plan.windows[0].start, exec_plan.windows[0].end), (0, 144));
        assert_eq!(exec_plan.windows[1].kind, Kind::Keep);
        assert_eq!((exec_plan.windows[1].start, exec_plan.windows[1].end), (144, 288));
        assert_eq!(exec_plan.windows[2].kind, Kind::Edit);
        assert_eq!((exec_plan.windows[2].start, exec_plan.windows[2].end), (288, 432));

        // Only Shot 1 and Shot 3 are in `generate`; Shot 2 is omitted so zero H3 calls run on untouched footage.
        assert_eq!(planned.video_timeline.generate.len(), 2);
        let s1 = &planned.video_timeline.generate[0];
        assert_eq!((s1.id.as_str(), s1.start, s1.end, s1.cut), ("shot-1", 0, 144, true));
        assert!(s1.prompt.contains("<Character1>"));
        assert!(!s1.prompt.contains("<Face:Character2>"));
        assert!(!s1.prompt.contains("<Edit:"));
        assert!(s1.prompt.contains("full character replacement"));

        assert_eq!(planned.shots[1].proposal, Proposal::KeepSource);
        assert!(planned.shots[1].edit_instruction.is_none());
        assert!(
            planned
                .review_notes
                .iter()
                .any(|n| n.contains("provisional"))
        );

        let s3 = &planned.video_timeline.generate[1];
        assert_eq!((s3.id.as_str(), s3.start, s3.end, s3.cut), ("shot-3", 288, 432, true));
        assert!(s3.prompt.contains("<Face:Character2>"));
        assert!(!s3.prompt.contains("<Character1>"));
        assert!(s3.prompt.contains("face-only replacement"));
        assert!(s3.prompt.contains("keeping her outfit"));
    }

    #[test]
    fn global_edit_never_skips_shots_with_absent_actors() {
        let parsed = parse_brief(
            "<Edit:Video1> turn the whole video to moody noir black and white and replace the woman with sunglasses with <Character1>.",
        )
        .unwrap();
        let validated = validate_brief_extraction(
            &parsed.slots,
            json!({
                "slots": {
                    "slot_1": {
                        "source_cue": "woman with sunglasses",
                        "exceptions": "",
                        "ambiguous": false
                    }
                },
                "global_edit": "moody noir black and white",
                "notes": ""
            }),
        )
        .unwrap();
        assert_eq!(
            validated.global_edit.as_deref(),
            Some("moody noir black and white")
        );

        let shots = three_shots_24fps();
        let absent = json!({
            "performers": {
                "slot_1": { "status": "absent", "visible_cue": "", "action": "" }
            },
            "scene": "Empty street crossing"
        });
        let seen = json!({
            "performers": {
                "slot_1": {
                    "status": "seen",
                    "visible_cue": "woman in sunglasses",
                    "action": "crosses the street"
                }
            },
            "scene": "Wide street crossing"
        });

        let planned = build_timeline_plan(
            Rate { num: 24, den: 1 },
            432,
            SAMPLE_SHA.into(),
            None,
            &validated,
            &shots,
            vec![
                (None, Some(seen)),
                (None, Some(absent.clone())),
                (None, Some(absent)),
            ],
        )
        .unwrap();

        planned.video_timeline.validate().unwrap();
        assert_eq!(planned.video_timeline.generate.len(), 3);
        assert_eq!(planned.shots[1].proposal, Proposal::Replace);
        assert!(
            planned.video_timeline.generate[1]
                .prompt
                .contains("moody noir black and white")
        );
        assert!(
            !planned.video_timeline.generate[1]
                .prompt
                .contains("<Character1>")
        );
        let exec_plan = planned.video_timeline.plan().unwrap();
        assert!(exec_plan.windows.iter().all(|w| w.kind == Kind::Edit));
    }

    #[test]
    fn ambiguous_actor_and_cue_collision_flag_review_without_auto_skip() {
        let parsed = parse_brief(
            "<Edit:Video1> replace the woman with sunglasses with <Character1> and the blue-haired woman with <Face:Character2>.",
        )
        .unwrap();
        let validated = validate_brief_extraction(
            &parsed.slots,
            json!({
                "slots": {
                    "slot_1": {
                        "source_cue": "woman with sunglasses",
                        "exceptions": "",
                        "ambiguous": false
                    },
                    "slot_2": {
                        "source_cue": "blue-haired woman",
                        "exceptions": "",
                        "ambiguous": false
                    }
                },
                "global_edit": "",
                "notes": ""
            }),
        )
        .unwrap();

        let shots = three_shots_24fps();
        let reports = vec![
            // Shot 1: ambiguous performer
            (
                None,
                Some(json!({
                    "performers": {
                        "slot_1": { "status": "ambiguous", "visible_cue": "", "action": "" },
                        "slot_2": { "status": "absent", "visible_cue": "", "action": "" }
                    },
                    "scene": "Crowded doorway with backlighting"
                })),
            ),
            // Shot 2: two slots collide on the same visible cue
            (
                None,
                Some(json!({
                    "performers": {
                        "slot_1": {
                            "status": "seen",
                            "visible_cue": "woman in blue jacket",
                            "action": "waves"
                        },
                        "slot_2": {
                            "status": "seen",
                            "visible_cue": "the woman in blue jacket",
                            "action": "waves"
                        }
                    },
                    "scene": "Single performer in frame"
                })),
            ),
            // Shot 3: clean mixed-scope shot keeps both scopes and emits mixed-scope review note
            (
                None,
                Some(json!({
                    "performers": {
                        "slot_1": {
                            "status": "seen",
                            "visible_cue": "woman with sunglasses on left",
                            "action": "steps right"
                        },
                        "slot_2": {
                            "status": "seen",
                            "visible_cue": "blue-haired woman on right",
                            "action": "steps left"
                        }
                    },
                    "scene": "Two women crossing paths on sidewalk"
                })),
            ),
        ];

        let planned = build_timeline_plan(
            Rate { num: 24, den: 1 },
            432,
            SAMPLE_SHA.into(),
            None,
            &validated,
            &shots,
            reports,
        )
        .unwrap();

        assert!(planned.has_unresolved_review_shots);
        // Draft still passes Timeline::validate(), but Timeline::plan() blocks execution until reviewed.
        planned.video_timeline.validate().unwrap();
        assert!(planned.video_timeline.plan().is_err());

        assert_eq!(planned.shots[0].proposal, Proposal::Review);
        assert!(planned.shots[0].edit_instruction.is_none());
        assert_eq!(planned.video_timeline.generate[0].id, "shot-1-review");
        assert!(planned.video_timeline.generate[0].prompt.is_empty());

        assert_eq!(planned.shots[1].proposal, Proposal::Review);
        assert!(planned.shots[1].edit_instruction.is_none());
        assert_eq!(planned.video_timeline.generate[1].id, "shot-2-review");
        assert!(planned.video_timeline.generate[1].prompt.is_empty());

        assert_eq!(planned.shots[2].proposal, Proposal::Replace);
        assert!(planned.shots[2].review_warnings.iter().any(|w| w.contains("mixes full replacement")));
        assert!(planned.video_timeline.generate[2].prompt.contains("<Character1>"));
        assert!(planned.video_timeline.generate[2].prompt.contains("<Face:Character2>"));

        // Brief extraction rejecting duplicate/ambiguous source cues.
        let dup_brief = validate_brief_extraction(
            &parsed.slots,
            json!({
                "slots": {
                    "slot_1": { "source_cue": "woman on left", "exceptions": "", "ambiguous": false },
                    "slot_2": { "source_cue": "the woman on left", "exceptions": "", "ambiguous": false }
                },
                "global_edit": "",
                "notes": ""
            }),
        )
        .unwrap();
        assert!(!dup_brief.is_resolved());

        // Unexpected performer key fails validation strictly.
        let extra = build_timeline_plan(
            Rate { num: 24, den: 1 },
            144,
            SAMPLE_SHA.into(),
            None,
            &validated,
            &shots[..1],
            vec![(
                None,
                Some(json!({
                    "performers": {
                        "slot_1": { "status": "absent", "visible_cue": "", "action": "" },
                        "slot_2": { "status": "absent", "visible_cue": "", "action": "" },
                        "slot_3": { "status": "seen", "visible_cue": "extra", "action": "walks" }
                    },
                    "scene": "Street"
                })),
            )],
        );
        assert!(extra.is_err());
    }

    #[test]
    fn project_node_parser_selects_approved_take_and_builds_valid_apply_payload() {
        let nodes_json = json!({
            "nodes": {
                "Video_1": {
                    "kind": "video",
                    "approved": 1,
                    "rev": "a1b2c3d4",
                    "takes": [
                        {
                            "number": 1,
                            "state": "done",
                            "id": "ver-approved",
                            "file": "/tmp/video1.mp4",
                            "sha256": SAMPLE_SHA
                        },
                        {
                            "number": 2,
                            "state": "done",
                            "id": "ver-newer",
                            "file": "/tmp/video1-v2.mp4",
                            "sha256": "sha256:fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210"
                        }
                    ]
                }
            },
            "rev": "a1b2c3d4"
        });
        let resolved = project::parse_video_node_json(&nodes_json, "video-1", None).unwrap();
        assert_eq!(resolved.canonical_name, "Video_1");
        assert_eq!(resolved.take_number, 1);
        assert_eq!(resolved.take_id.as_deref(), Some("ver-approved"));
        assert_eq!(resolved.sha256, SAMPLE_SHA);

        let v2 = project::parse_video_node_json(&nodes_json, "Video_1", Some(2)).unwrap();
        assert_eq!(v2.take_number, 2);
        assert_eq!(v2.take_id.as_deref(), Some("ver-newer"));

        let tl = Timeline {
            version: 1,
            fps: Rate { num: 24, den: 1 },
            frames: 432,
            source: Some(Source {
                at: 0,
                start: 0,
                end: 432,
                take_id: resolved.take_id.clone(),
                sha256: resolved.sha256.clone(),
            }),
            generate: vec![],
        };
        let payload = project::build_apply_payload(&resolved.canonical_name, &resolved.rev, &tl).unwrap();
        assert_eq!(payload["Video_1"]["rev"], "a1b2c3d4");
        assert_eq!(payload["Video_1"]["video_timeline"]["version"], 1);
        assert_eq!(payload["Video_1"]["video_timeline"]["source"]["take_id"], "ver-approved");
    }

    #[test]
    fn cli_flags_and_rational_fps_reduction_work_cleanly() {
        let brief_args = Args::try_parse_from([
            "shot-planner",
            "--on",
            "gpu-1",
            "--brief",
            "<Edit:Video1> replace woman with <Character1>",
            "--apply",
            "Video1",
        ])
        .unwrap();
        assert_eq!(brief_args.on.as_deref(), Some("gpu-1"));
        assert_eq!(brief_args.apply.as_deref(), Some("Video1"));
        assert!(brief_args.brief.is_some());

        let cuts_args = Args::try_parse_from(["shot-planner", "clip.mp4", "--cuts-only"]).unwrap();
        assert!(cuts_args.cuts_only);
        assert!(cuts_args.on.is_none());

        assert!(
            Args::try_parse_from([
                "shot-planner",
                "--on",
                "gpu-1",
                "--brief",
                "<Edit:Video1> swap a with <Character1>",
                "--replace",
                "a=Character1",
            ])
            .is_err()
        );
        assert!(
            Args::try_parse_from([
                "shot-planner",
                "clip.mp4",
                "--cuts-only",
                "--apply",
                "Video1",
            ])
            .is_err()
        );
        assert!(
            Args::try_parse_from([
                "shot-planner",
                "--brief",
                "<Edit:Video1> swap a with <Character1>",
            ])
            .is_err()
        );

        assert_eq!(cuts::reduce_rate(24000, 1000).unwrap(), Rate { num: 24, den: 1 });
        assert_eq!(
            cuts::reduce_rate(24000, 1001).unwrap(),
            Rate {
                num: 24000,
                den: 1001
            }
        );
        assert!(cuts::reduce_rate(0, 1).is_err());
        assert!(cuts::reduce_rate(24, 0).is_err());

        assert_eq!(validate_machine("Brioche").unwrap(), "brioche");
        for bad_machine in ["", "-x", "--help", "gpu 1", "gpu\t1", "any", "new", "a,b", "a:b"] {
            assert!(
                validate_machine(bad_machine).is_err(),
                "expected machine error for {bad_machine:?}"
            );
        }
    }

    #[test]
    fn brief_extraction_request_strips_all_angle_brackets_for_qwen4_binder() {
        let parsed = parse_brief(
            "<Edit:Video1> replace the woman with sunglasses with <Character1> and the blue-haired woman with <Face:Character2.Winter>, keeping her outfit (under < 5s).",
        )
        .unwrap();
        assert_eq!(
            parsed.redacted_instruction,
            "[source_video] replace the woman with sunglasses with [slot_1] and the blue-haired woman with [slot_2], keeping her outfit (under ( 5s)."
        );

        let (payload, schema) = brief_extraction_request(&parsed);
        assert_eq!(payload["slots"]["slot_1"], json!({ "scope": "full" }));
        assert_eq!(payload["slots"]["slot_2"], json!({ "scope": "face_only" }));
        assert!(payload["slots"]["slot_1"].get("tag").is_none());
        assert!(payload["slots"]["slot_2"].get("tag").is_none());

        for wire in [
            payload.to_string(),
            schema.to_string(),
            include_str!("brief_extract.txt").to_owned(),
            include_str!("evidence.txt").to_owned(),
        ] {
            assert!(
                !wire.contains(['<', '>']),
                "found angle bracket in Qwen4 request surface: {wire}"
            );
        }
    }

    #[test]
    fn hardening_invariants_notes_contradictory_absent_non24fps_and_next_cmds() {
        let parsed =
            parse_brief("<Edit:Video1> replace the woman with sunglasses with <Character1>.")
                .unwrap();

        // Brief notes containing `<...>` are sanitized and preserved, never silently dropped.
        let validated = validate_brief_extraction(
            &parsed.slots,
            json!({
                "slots": {
                    "slot_1": {
                        "source_cue": "woman with sunglasses",
                        "exceptions": "",
                        "ambiguous": false
                    }
                },
                "global_edit": "moody rain",
                "notes": "Verify <Character1> continuity across cuts"
            }),
        )
        .unwrap();
        assert!(
            validated
                .review_notes
                .iter()
                .any(|n| n == "Brief note: Verify Character1 continuity across cuts")
        );

        let shots = three_shots_24fps();

        // Contradictory `"absent"` row carrying non-empty visible_cue/action must flag Review.
        let contradictory = build_timeline_plan(
            Rate { num: 24, den: 1 },
            144,
            SAMPLE_SHA.into(),
            None,
            &validated,
            &shots[..1],
            vec![(
                None,
                Some(json!({
                    "performers": {
                        "slot_1": {
                            "status": "absent",
                            "visible_cue": "woman in sunglasses",
                            "action": ""
                        }
                    },
                    "scene": "Street"
                })),
            )],
        )
        .unwrap();
        assert!(contradictory.has_unresolved_review_shots);
        assert_eq!(contradictory.shots[0].proposal, Proposal::Review);
        assert_eq!(contradictory.video_timeline.generate[0].id, "shot-1-review");
        assert!(contradictory.video_timeline.generate[0].prompt.is_empty());
        assert_eq!(
            build_applied_next_commands("Video1", &contradictory),
            vec!["cozy get Video1"]
        );

        // Global edit with absent actors records provisional sampled-absence warning,
        // non-24fps warning is emitted ONCE at timeline level, and multi-span timelines
        // surface the single-span limit and omit `cozy render` from `applied.next`.
        let absent = json!({
            "performers": {
                "slot_1": { "status": "absent", "visible_cue": "", "action": "" }
            },
            "scene": "Empty street"
        });
        let multi_30fps = build_timeline_plan(
            Rate { num: 30, den: 1 },
            432,
            SAMPLE_SHA.into(),
            None,
            &validated,
            &shots,
            vec![
                (None, Some(absent.clone())),
                (None, Some(absent.clone())),
                (None, Some(absent)),
            ],
        )
        .unwrap();
        assert_eq!(multi_30fps.video_timeline.generate.len(), 3);
        assert!(
            multi_30fps.shots[0]
                .review_warnings
                .iter()
                .any(|w| w.contains("provisional"))
        );
        let non24_count = multi_30fps
            .review_notes
            .iter()
            .filter(|n| n.contains("30/1 fps"))
            .count();
        assert_eq!(non24_count, 1);
        assert!(
            multi_30fps
                .review_notes
                .iter()
                .any(|n| n.contains("single-interval H3 executor"))
        );
        assert_eq!(
            build_applied_next_commands("Video1", &multi_30fps),
            vec!["cozy get Video1"]
        );

        // Single clean 24fps span (144 frames in 120..=360) emits get + plan + render.
        let single_ok = build_timeline_plan(
            Rate { num: 24, den: 1 },
            144,
            SAMPLE_SHA.into(),
            None,
            &validated,
            &shots[..1],
            vec![(
                None,
                Some(json!({
                    "performers": {
                        "slot_1": {
                            "status": "seen",
                            "visible_cue": "woman in dark sunglasses",
                            "action": "walks across street"
                        }
                    },
                    "scene": "Sunny sidewalk"
                })),
            )],
        )
        .unwrap();
        assert_eq!(
            build_applied_next_commands("Video1", &single_ok),
            vec![
                "cozy get Video1",
                "cozy plan Video1",
                "cozy render Video1 --video-span shot-1 --on <machine>",
            ]
        );
    }
}

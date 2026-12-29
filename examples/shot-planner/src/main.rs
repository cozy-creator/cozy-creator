//! Local batched Qwen4 editorial shot planning onto Cozy's canonical `video_timeline` v2 schema
//! with deterministic canonical MiniMax-H3 6-section prompt assembly (`cl-1610`, `cl-1845`).
//! Only sampled frames and source cues go to the named Qwen4 worker. Character bindings,
//! timeline editing, and the decision to render always stay with the editor.
#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

mod brief;
mod cuts;
mod h3_prompt;
mod plan;
mod project;

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use clap::Parser;
use serde_json::{Value, json};
use strassen_media::timeline::{EditSourceClip, MAX_SHOT_FRAMES_H3, TIMELINE_V2, Timeline};

use brief::{Scope, SourceRef, name_key, parse_brief, parse_explicit_roles, parse_video_node_arg};
use h3_prompt::{AudioPlanMode, H3PromptOptions, PromptFormat, RefLayout, VideoMode};
use plan::{
    DEFAULT_MAX_BATCH_STILLS, MAX_QWEN4_BATCH_STILLS, PlanBuildOptions, ShotSpec, ValidatedBrief,
    batched_plan_request, build_timeline_plan, from_explicit_roles, parse_batched_response,
    plan_shot_batches,
};
use project::{
    apply_timeline_draft, fetch_character_description, fetch_target_video_node_rev,
    fetch_video_node, parse_character_desc_override, sha256_file,
};

const BATCHED_SYSTEM_PROMPT: &str = include_str!("batched_plan.txt");

#[derive(Parser)]
#[command(
    name = "shot-planner",
    about = "Plan per-shot Character edits in batched Qwen4 calls and emit editable Cozy video_timeline v2 drafts + canonical MiniMax-H3 6-section prompts (never auto-renders)"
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
    /// Target MiniMax-H3 video conditioning mode: `edit` (Alissonerdx plain-prose guide plate)
    /// or `reference` (Akatz `<Video 1>` + `<Audio 1>` reference).
    #[arg(long, value_enum, default_value_t = VideoMode::Edit)]
    mode: VideoMode,
    /// Target MiniMax-H3 audio policy (`original` = hear_source_audio=true, generate_audio=false;
    /// `resync` = hear_source_audio=true, generate_audio=true;
    /// `generate` = hear_source_audio=false, generate_audio=true;
    /// `mute` = hear_source_audio=false, generate_audio=false).
    #[arg(long, value_enum, default_value_t = AudioPlanMode::Original)]
    audio: AudioPlanMode,
    /// Prompt format written into `video_timeline.shots[].prompt` (`h3-six-section` or `concise`).
    /// Both `edit_instruction` and canonical `h3_prompt` are always emitted on edited shots.
    #[arg(long, value_enum, default_value_t = PromptFormat::H3SixSection)]
    prompt_format: PromptFormat,
    /// Reference image layout cited in direct `h3_prompt` (`sheets` = face+body sheets, `portrait` = single image).
    #[arg(long, value_enum, default_value_t = RefLayout::Sheets)]
    ref_layout: RefLayout,
    /// Optional verified Character description override (`Character[.Look]=description`) for standalone runs.
    #[arg(long = "character-desc", value_name = "CHARACTER=DESCRIPTION")]
    character_descs: Vec<String>,
    /// Maximum sampled stills sent per batched `_/qwen4/ask` call before chunking (`1..=16`, matching `_/qwen4/ask` `images` limit).
    #[arg(long, default_value_t = DEFAULT_MAX_BATCH_STILLS)]
    max_batch_stills: usize,
    /// Locate cuts and print source metadata without submitting any model calls.
    #[arg(long)]
    cuts_only: bool,
    /// Opt-in: write the validated `video_timeline` v2 draft onto this project video node via `cozy apply` (never renders).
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

struct Qwen4CallResult {
    run_name: String,
    report: Value,
    wall_ms: u64,
    execution_ms: Option<u64>,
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

fn verify_no_angle_brackets_for_qwen4(
    system: &str,
    prompt_payload: &Value,
    schema: &Value,
) -> Result<(), String> {
    let payload_str = prompt_payload.to_string();
    let schema_str = schema.to_string();
    if system.contains(['<', '>'])
        || payload_str.contains(['<', '>'])
        || schema_str.contains(['<', '>'])
    {
        return Err(
            "Refusing to submit `_/qwen4/ask` payload containing `<` or `>` characters.".into(),
        );
    }
    Ok(())
}

fn run_qwen4_ask(
    on: &str,
    system: &str,
    prompt_payload: &Value,
    schema: &Value,
    stills: &[PathBuf],
    max_tokens: usize,
) -> Result<Qwen4CallResult, String> {
    verify_no_angle_brackets_for_qwen4(system, prompt_payload, schema)?;
    let started = Instant::now();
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
    ]);
    cmd.arg(format!("max_tokens={max_tokens}"));
    for path in stills {
        let mut arg = OsString::from("images=");
        arg.push(path.as_os_str());
        cmd.arg("--file").arg(arg);
    }
    let response = cmd
        .arg(format!("system={}", system.trim()))
        .arg(format!("prompt:={}", json!(prompt_payload.to_string())))
        .arg(format!("schema:={schema}"))
        .output()
        .map_err(|e| format!("Could not run cozy: {e}"))?;
    let wall_ms = started.elapsed().as_millis() as u64;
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
    Ok(Qwen4CallResult {
        run_name: r["name"].as_str().unwrap_or_default().to_owned(),
        report,
        wall_ms,
        execution_ms: r.get("execution_ms").and_then(Value::as_u64),
    })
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

fn canonical_look_key(look: Option<&str>) -> String {
    look.map(name_key)
        .filter(|k| !k.is_empty())
        .unwrap_or_else(|| "default".to_owned())
}

fn validate_max_batch_stills(n: usize) -> Result<usize, String> {
    if !(1..=MAX_QWEN4_BATCH_STILLS).contains(&n) {
        return Err(format!(
            "`--max-batch-stills` must be between 1 and {MAX_QWEN4_BATCH_STILLS} (matching `_/qwen4/ask` `images` limit)."
        ));
    }
    Ok(n)
}

fn resolve_character_desc_override(
    role: &plan::BoundRole,
    cli_overrides: &[(String, Option<String>, String)],
) -> Option<String> {
    if role.slot.scope == Scope::FaceOnly {
        return None;
    }
    let actor_key = name_key(&role.slot.character);
    let target_look_key = canonical_look_key(role.slot.look.as_deref());
    cli_overrides
        .iter()
        .find(|(actor, look, _)| {
            name_key(actor) == actor_key && canonical_look_key(look.as_deref()) == target_look_key
        })
        .or_else(|| {
            cli_overrides
                .iter()
                .find(|(actor, look, _)| name_key(actor) == actor_key && look.is_none())
        })
        .map(|(_, _, d)| d.clone())
}

fn populate_character_descriptions(
    brief: &mut ValidatedBrief,
    cli_overrides: &[(String, Option<String>, String)],
) {
    for role in &mut brief.roles {
        // Face-only swaps intentionally omit turnaround wardrobe descriptions (matching Calcifer's
        // `format/character.rs` invariant).
        if role.slot.scope == Scope::FaceOnly {
            role.description = None;
            continue;
        }
        role.description = resolve_character_desc_override(role, cli_overrides).or_else(|| {
            fetch_character_description(&role.slot.character, role.slot.look.as_deref())
        });
    }
}

fn build_applied_next_commands(canonical_target: &str, planned: &plan::TimelinePlan) -> Vec<String> {
    let mut cmds = vec![format!("cozy get {canonical_target}")];
    let is_24fps = u64::from(planned.video_timeline.fps.num)
        == u64::from(planned.video_timeline.fps.den) * 24;
    let shots = &planned.video_timeline.shots;
    if !planned.has_unresolved_review_shots
        && !shots.is_empty()
        && is_24fps
        && shots
            .iter()
            .all(|s| !s.prompt.trim().is_empty() && (1..=MAX_SHOT_FRAMES_H3).contains(&s.frames))
    {
        cmds.push(format!("cozy plan {canonical_target}"));
        if let [shot] = shots.as_slice() {
            cmds.push(format!(
                "cozy render {canonical_target} --video-shot {} --on <machine>",
                shot.id
            ));
        } else {
            cmds.push(format!("cozy render {canonical_target} --on <machine>"));
        }
    }
    cmds
}

fn run(args: Args) -> Result<Value, String> {
    let total_started = Instant::now();
    let max_batch_stills = validate_max_batch_stills(args.max_batch_stills)?;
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

    let cli_char_descs: Vec<(String, Option<String>, String)> = args
        .character_descs
        .iter()
        .map(|s| parse_character_desc_override(s))
        .collect::<Result<Vec<_>, _>>()?;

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
    let ffmpeg_started = Instant::now();
    let media = cuts::inspect(&source.path, dir.path(), !args.cuts_only)?;
    let ffmpeg_wall_ms = ffmpeg_started.elapsed().as_millis() as u64;

    let source_meta = json!({
        "node": source.node,
        "take_number": source.take_number,
        "take_id": source.take_id,
        "sha256": source.sha256,
        "fps": media.fps,
        "frames": media.total_frames,
        "duration_s": media.duration_s,
        "has_audio": media.has_audio,
    });

    if args.cuts_only {
        let timeline = Timeline {
            version: TIMELINE_V2,
            fps: media.fps,
            frames: media.total_frames,
            shots: Vec::new(),
            clips: Vec::new(),
            edit_sources: vec![EditSourceClip {
                id: "source-0".to_owned(),
                at: 0,
                start: 0,
                end: media.total_frames,
                take_id: source.take_id.clone(),
                sha256: source.sha256.clone(),
                source_mention: source.node.as_ref().map(|n| format!("<{n}>")),
                retain_audio: true,
            }],
            audio_tracks: Vec::new(),
            continuity: None,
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
                    "sample_times_s": s.sample_times_s,
                    "sample_count": s.sample_frames.len(),
                })
            })
            .collect();
        let total_wall_ms = total_started.elapsed().as_millis() as u64;
        return Ok(json!({
            "review_required": true,
            "cuts_only": true,
            "source": source_meta,
            "shots": shots,
            "video_timeline": timeline,
            "timing": {
                "qwen4_calls": 0,
                "qwen4_wall_ms": 0,
                "ffmpeg_wall_ms": ffmpeg_wall_ms,
                "total_wall_ms": total_wall_ms,
                "batches": [],
            },
        }));
    }

    let machine = on.as_deref().expect("validated machine when not cuts_only");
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
            sample_times_s: s.sample_times_s.clone(),
        })
        .collect();

    let batches = plan_shot_batches(&shot_specs, max_batch_stills);
    let mut qwen4_calls = 0usize;
    let mut qwen4_wall_ms = 0u64;
    let mut qwen4_execution_ms = 0u64;
    let mut has_execution_ms = false;
    let mut batch_timings: Vec<Value> = Vec::with_capacity(batches.len());
    let mut shot_reports: BTreeMap<usize, (Option<String>, Option<Value>)> = BTreeMap::new();
    let mut extract_run: Option<String> = None;
    let raw_instruction = parsed_brief.as_ref().map(|pb| pb.instruction.clone());

    let mut validated_brief: ValidatedBrief = if let Some(pb) = parsed_brief {
        // Batch 1 extracts `cast_mapping` AND inspects Batch 1's shots in ONE multimodal call.
        // For single-shot 15s (7 stills) and 3-shot 18s Trilogy (15 stills), batches.len() == 1,
        // collapsing the entire planner into 1 single `_/qwen4/ask` call!
        let mut maybe_validated: Option<ValidatedBrief> = None;
        for (b_idx, batch_indices) in batches.iter().enumerate() {
            let batch_specs: Vec<&ShotSpec> =
                batch_indices.iter().map(|&i| &shot_specs[i]).collect();
            let expected_shot_nums: Vec<usize> = batch_specs.iter().map(|s| s.shot).collect();
            let batch_stills: Vec<PathBuf> = batch_indices
                .iter()
                .flat_map(|&i| media.shots[i].stills.iter().cloned())
                .collect();
            let max_tokens = (768 + batch_specs.len() * 1024).min(8192);

            let (payload, schema) = if b_idx == 0 {
                batched_plan_request(Some(&pb), None, &batch_specs)?
            } else {
                let resolved = maybe_validated
                    .as_ref()
                    .expect("Batch 1 validated brief before Batch 2..K");
                batched_plan_request(None, Some(&resolved.roles), &batch_specs)?
            };

            let call = run_qwen4_ask(
                machine,
                BATCHED_SYSTEM_PROMPT,
                &payload,
                &schema,
                &batch_stills,
                max_tokens,
            )
            .map_err(|e| format!("Batch {}: {e}", b_idx + 1))?;

            qwen4_calls += 1;
            qwen4_wall_ms += call.wall_ms;
            if let Some(exec_ms) = call.execution_ms {
                qwen4_execution_ms += exec_ms;
                has_execution_ms = true;
            }
            batch_timings.push(json!({
                "batch": b_idx + 1,
                "run": call.run_name,
                "shots": expected_shot_nums,
                "stills": batch_stills.len(),
                "wall_ms": call.wall_ms,
                "execution_ms": call.execution_ms,
            }));

            let brief_slots = if b_idx == 0 {
                Some(pb.slots.as_slice())
            } else {
                None
            };
            let (parsed_mapping, by_shot) =
                parse_batched_response(&expected_shot_nums, brief_slots, call.report)
                    .map_err(|e| format!("Batch {}: {e}", b_idx + 1))?;

            if b_idx == 0 {
                extract_run = Some(call.run_name.clone());
                let validated =
                    parsed_mapping.expect("brief_slots requested cast_mapping in Batch 1");
                let resolved_ok = validated.is_resolved();
                maybe_validated = Some(validated);
                if !resolved_ok {
                    // Stop early: never waste Batch 2..K Qwen4 calls on an ambiguous brief.
                    for spec in &shot_specs {
                        shot_reports.insert(spec.shot, (Some(call.run_name.clone()), None));
                    }
                    break;
                }
            }

            for (shot_num, shot_val) in by_shot {
                shot_reports.insert(shot_num, (Some(call.run_name.clone()), Some(shot_val)));
            }
        }
        maybe_validated.ok_or("No shots were available to plan.")?
    } else {
        let roles = explicit_roles.expect("checked above");
        let validated = from_explicit_roles(roles, args.global_edit)?;
        for (b_idx, batch_indices) in batches.iter().enumerate() {
            let batch_specs: Vec<&ShotSpec> =
                batch_indices.iter().map(|&i| &shot_specs[i]).collect();
            let expected_shot_nums: Vec<usize> = batch_specs.iter().map(|s| s.shot).collect();
            let batch_stills: Vec<PathBuf> = batch_indices
                .iter()
                .flat_map(|&i| media.shots[i].stills.iter().cloned())
                .collect();
            let max_tokens = (768 + batch_specs.len() * 1024).min(8192);
            let (payload, schema) =
                batched_plan_request(None, Some(&validated.roles), &batch_specs)?;
            let call = run_qwen4_ask(
                machine,
                BATCHED_SYSTEM_PROMPT,
                &payload,
                &schema,
                &batch_stills,
                max_tokens,
            )
            .map_err(|e| format!("Batch {}: {e}", b_idx + 1))?;

            qwen4_calls += 1;
            qwen4_wall_ms += call.wall_ms;
            if let Some(exec_ms) = call.execution_ms {
                qwen4_execution_ms += exec_ms;
                has_execution_ms = true;
            }
            batch_timings.push(json!({
                "batch": b_idx + 1,
                "run": call.run_name,
                "shots": expected_shot_nums,
                "stills": batch_stills.len(),
                "wall_ms": call.wall_ms,
                "execution_ms": call.execution_ms,
            }));

            let (_, by_shot) = parse_batched_response(&expected_shot_nums, None, call.report)
                .map_err(|e| format!("Batch {}: {e}", b_idx + 1))?;
            for (shot_num, shot_val) in by_shot {
                shot_reports.insert(shot_num, (Some(call.run_name.clone()), Some(shot_val)));
            }
        }
        validated
    };

    populate_character_descriptions(&mut validated_brief, &cli_char_descs);

    let ordered_reports: Vec<(Option<String>, Option<Value>)> = shot_specs
        .iter()
        .map(|s| {
            shot_reports
                .remove(&s.shot)
                .unwrap_or((extract_run.clone(), None))
        })
        .collect();

    let build_options = PlanBuildOptions {
        h3: H3PromptOptions {
            mode: args.mode,
            ref_layout: args.ref_layout,
            audio: args.audio,
            source_has_audio: media.has_audio,
        },
        prompt_format: args.prompt_format,
    };

    let planned = build_timeline_plan(
        media.fps,
        media.total_frames,
        source.sha256.clone(),
        source.take_id.clone(),
        &validated_brief,
        &shot_specs,
        ordered_reports,
        build_options,
    )?;

    let applied = if let Some((canonical_target, target_rev)) = validated_apply_target {
        let receipt =
            apply_timeline_draft(&canonical_target, &target_rev, &planned.video_timeline)?;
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

    let total_wall_ms = total_started.elapsed().as_millis() as u64;
    Ok(json!({
        "review_required": planned.review_required,
        "has_unresolved_review_shots": planned.has_unresolved_review_shots,
        "mode": args.mode,
        "audio": args.audio,
        "hear_source_audio": args.audio.hear_source_audio(),
        "generate_audio": args.audio.generate_audio(),
        "prompt_format": args.prompt_format,
        "ref_layout": args.ref_layout,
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
        "timing": {
            "qwen4_calls": qwen4_calls,
            "qwen4_wall_ms": qwen4_wall_ms,
            "qwen4_execution_ms": has_execution_ms.then_some(qwen4_execution_ms),
            "ffmpeg_wall_ms": ffmpeg_wall_ms,
            "total_wall_ms": total_wall_ms,
            "batches": batch_timings,
        },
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

    const H3: strassen_media::timeline::Goes = strassen_media::timeline::H3_DEFAULT_GOES;

    use plan::{Proposal, validate_brief_extraction};
    use strassen_media::timeline::{Rate, ShotEditMode, VideoPieceSource};

    const SAMPLE_SHA: &str =
        "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    fn sample_times_24fps(frames: &[u32]) -> Vec<f64> {
        frames
            .iter()
            .map(|&f| cuts::round_ms_secs(f64::from(f) / 24.0))
            .collect()
    }

    fn make_shot_24fps(shot: usize, first: u32, end: u32) -> ShotSpec {
        let start_s = cuts::round_ms_secs(f64::from(first) / 24.0);
        let end_s = cuts::round_ms_secs(f64::from(end) / 24.0);
        let sample_frames = cuts::sample_indices(first, end, end_s - start_s);
        let sample_times_s = sample_times_24fps(&sample_frames);
        ShotSpec {
            shot,
            first,
            end,
            start_s,
            end_s,
            sample_frames,
            sample_times_s,
        }
    }

    fn three_shots_24fps() -> Vec<ShotSpec> {
        vec![
            make_shot_24fps(1, 0, 144),
            make_shot_24fps(2, 144, 288),
            make_shot_24fps(3, 288, 432),
        ]
    }

    fn simple_scene(framing: &str, setting: &str) -> Value {
        json!({
            "camera": "static tripod",
            "framing": framing,
            "lighting": "soft natural daylight",
            "color_grade": "warm muted tones",
            "setting": setting,
        })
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
    fn batched_request_builds_single_call_redacts_angle_brackets_and_chunks_over_16_stills() {
        assert_eq!(DEFAULT_MAX_BATCH_STILLS, 16);
        assert!(validate_max_batch_stills(16).is_ok());
        assert!(validate_max_batch_stills(0).is_err());
        assert!(validate_max_batch_stills(17).is_err());

        // 15s single shot samples 7 stills starting at exact frame 0 (00:00.000) -> 1 batch.
        let studio_15s = vec![make_shot_24fps(1, 0, 362)];
        assert_eq!(studio_15s[0].sample_frames.len(), 7);
        assert_eq!(studio_15s[0].sample_frames[0], 0);
        assert_eq!(
            plan_shot_batches(&studio_15s, DEFAULT_MAX_BATCH_STILLS),
            vec![vec![0]]
        );

        // 3-shot Trilogy (3 x 6s = 15 stills <= 16) collapses into ONE single batched call.
        let trilogy = three_shots_24fps();
        assert_eq!(trilogy[0].sample_frames, vec![14, 43, 72, 100, 129]);
        assert_eq!(cuts::sample_indices(0, 72, 3.0), vec![10, 36, 61]);
        assert_eq!(
            plan_shot_batches(&trilogy, DEFAULT_MAX_BATCH_STILLS),
            vec![vec![0, 1, 2]]
        );

        // Long 5-shot clip (5 x 5 = 25 stills > 16) chunks into bounded batches <= 16 stills.
        let five_shots: Vec<ShotSpec> = (0..5)
            .map(|i| make_shot_24fps(i + 1, (i as u32) * 144, ((i + 1) as u32) * 144))
            .collect();
        let chunks = plan_shot_batches(&five_shots, DEFAULT_MAX_BATCH_STILLS);
        assert_eq!(chunks, vec![vec![0, 1, 2], vec![3, 4]]);
        for batch in &chunks {
            let total_stills: usize = batch.iter().map(|&i| five_shots[i].sample_frames.len()).sum();
            assert!(total_stills <= MAX_QWEN4_BATCH_STILLS);
        }

        // Batched brief+shots request strips ALL `<` and `>` and labels every frame as `Shot N @ MM:SS.mmm`.
        let parsed = parse_brief(
            "<Edit:Video1> replace the woman with sunglasses with <Character1> and the blue-haired woman with <Face:Character2.Winter>, keeping her outfit (under < 5s).",
        )
        .unwrap();
        let refs: Vec<&ShotSpec> = trilogy.iter().collect();
        let (payload, schema) = batched_plan_request(Some(&parsed), None, &refs).unwrap();

        assert_eq!(payload["mode"], "brief_and_shots");
        assert_eq!(payload["frames"].as_array().unwrap().len(), 15);
        assert_eq!(payload["frames"][0]["image_index"], 1);
        assert_eq!(payload["frames"][0]["label"], "Shot 1 @ 00:00.583");
        assert_eq!(payload["frames"][5]["image_index"], 6);
        assert_eq!(payload["frames"][5]["label"], "Shot 2 @ 00:06.583");
        assert_eq!(payload["frames"][10]["image_index"], 11);
        assert_eq!(payload["frames"][10]["label"], "Shot 3 @ 00:12.583");
        assert_eq!(
            schema["properties"]["cast_mapping"]["properties"]["slots"]["required"],
            json!(["slot_1", "slot_2"])
        );
        assert_eq!(
            schema["properties"]["shots"]["items"]["properties"]["shot_index"]["enum"],
            json!([1, 2, 3])
        );

        verify_no_angle_brackets_for_qwen4(BATCHED_SYSTEM_PROMPT, &payload, &schema).unwrap();

        // Shots-only batched request (for --replace or Batch 2..K) also leaks zero `<` / `>`.
        let explicit = parse_explicit_roles(&["lead dancer in plaid shirt=Eve".into()]).unwrap();
        let validated = from_explicit_roles(explicit, None).unwrap();
        let studio_refs: Vec<&ShotSpec> = studio_15s.iter().collect();
        let (s_payload, s_schema) =
            batched_plan_request(None, Some(&validated.roles), &studio_refs).unwrap();
        assert_eq!(s_payload["mode"], "shots_only");
        assert_eq!(s_payload["frames"][0]["label"], "Shot 1 @ 00:00.000");
        assert!(s_schema["properties"].get("cast_mapping").is_none());
        verify_no_angle_brackets_for_qwen4(BATCHED_SYSTEM_PROMPT, &s_payload, &s_schema).unwrap();

        // parse_batched_response rejects missing, duplicate, or out-of-batch shot indices.
        assert!(
            parse_batched_response(
                &[1, 2],
                None,
                json!({ "shots": [{ "shot_index": 1 }] })
            )
            .is_err()
        );
        assert!(
            parse_batched_response(
                &[1],
                None,
                json!({ "shots": [{ "shot_index": 1 }, { "shot_index": 1 }] })
            )
            .is_err()
        );
        assert!(
            parse_batched_response(
                &[1],
                None,
                json!({ "shots": [{ "shot_index": 9 }] })
            )
            .is_err()
        );
    }

    #[test]
    fn brief_and_visibility_produce_validated_video_timeline_with_keep_source_gap() {
        let parsed = parse_brief(
            "<Edit:Video1> replace the woman with sunglasses with <Character1> and the blue-haired woman with <Face:Character2>, keeping her outfit.",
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

        let shots = three_shots_24fps();
        let reports = vec![
            (
                Some("QSPP-1".into()),
                Some(json!({
                    "shot_index": 1,
                    "scene": simple_scene("medium tracking shot", "sunny city sidewalk"),
                    "characters": [
                        {
                            "slot": "slot_1",
                            "status": "seen",
                            "visible_cue": "woman in dark sunglasses at center",
                            "action": "walks along the sidewalk"
                        },
                        { "slot": "slot_2", "status": "absent", "visible_cue": "", "action": "" }
                    ],
                    "bystanders": [],
                    "beats": [
                        { "time_s": 0.583, "timestamp": "00:00.583", "description": "[slot_1] walks forward along the sunlit sidewalk" },
                        { "time_s": 5.375, "timestamp": "00:05.375", "description": "[slot_1] pauses and glances toward the camera" }
                    ]
                })),
            ),
            (
                Some("QSPP-1".into()),
                Some(json!({
                    "shot_index": 2,
                    "scene": simple_scene("wide establishing shot", "empty cafe terrace"),
                    "characters": [
                        { "slot": "slot_1", "status": "absent", "visible_cue": "", "action": "" },
                        { "slot": "slot_2", "status": "absent", "visible_cue": "", "action": "" }
                    ],
                    "bystanders": [],
                    "beats": []
                })),
            ),
            (
                Some("QSPP-1".into()),
                Some(json!({
                    "shot_index": 3,
                    "scene": simple_scene("medium shot", "warm interior doorway"),
                    "characters": [
                        { "slot": "slot_1", "status": "absent", "visible_cue": "", "action": "" },
                        {
                            "slot": "slot_2",
                            "status": "seen",
                            "visible_cue": "woman with blue hair near doorway",
                            "action": "turns toward camera smiling"
                        }
                    ],
                    "bystanders": [],
                    "beats": [
                        { "time_s": 12.583, "timestamp": "00:12.583", "description": "[slot_2] steps into the doorway" },
                        { "time_s": 17.375, "timestamp": "00:17.375", "description": "[slot_2] turns toward the camera smiling" }
                    ]
                })),
            ),
        ];

        // Default `--prompt-format h3-six-section` emits full 6-section span prompts using
        // verified Cozy `<Character>` / `<Face:Character>` tags and zero `<Edit:...>`.
        let planned = build_timeline_plan(
            Rate { num: 24, den: 1 },
            432,
            SAMPLE_SHA.into(),
            Some("take-1".into()),
            &validated,
            &shots,
            reports.clone(),
            PlanBuildOptions::default(),
        )
        .unwrap();

        assert!(!planned.has_unresolved_review_shots);
        planned.video_timeline.validate().unwrap();
        let exec_plan = planned.video_timeline.compile_assembly(&H3).unwrap();
        assert_eq!(exec_plan.video_pieces.len(), 3);
        assert!(matches!(exec_plan.video_pieces[0].source, VideoPieceSource::Shot { ref shot_id } if shot_id == "shot-1"));
        assert!(matches!(exec_plan.video_pieces[1].source, VideoPieceSource::EditSource { .. }));
        assert!(matches!(exec_plan.video_pieces[2].source, VideoPieceSource::Shot { ref shot_id } if shot_id == "shot-3"));

        assert_eq!(planned.video_timeline.shots.len(), 2);
        assert_eq!(planned.video_timeline.clips.len(), 2);
        let s1 = &planned.video_timeline.shots[0];
        let c1 = &planned.video_timeline.clips[0];
        assert_eq!((s1.id.as_str(), c1.at, c1.end_at()), ("shot-1", 0, 144));
        assert!(s1.prompt.starts_with("subject_definitions:"));
        assert!(s1.prompt.contains("<Character1>"));
        assert!(!s1.prompt.contains("<Face:Character2>"));
        assert!(!s1.prompt.contains("<Edit:"));
        assert!(s1.prompt.contains("full character replacement"));
        assert!(s1.prompt.contains("At 00:00.583,"));
        assert!(s1.prompt.contains("At 00:05.375,"));
        assert!(planned.shots[0].edit_instruction.as_deref().unwrap().contains("Replace the woman with sunglasses with <Character1>"));
        assert!(planned.shots[0].h3_prompt.as_deref().unwrap().contains("<Subject 1>"));

        assert_eq!(planned.shots[1].proposal, Proposal::KeepSource);
        assert!(planned.shots[1].edit_instruction.is_none());
        assert!(planned.shots[1].h3_prompt.is_none());
        assert!(planned.review_notes.iter().any(|n| n.contains("provisional")));

        let s3 = &planned.video_timeline.shots[1];
        let c3 = &planned.video_timeline.clips[1];
        assert_eq!((s3.id.as_str(), c3.at, c3.end_at()), ("shot-3", 288, 432));
        assert!(s3.prompt.contains("<Face:Character2>"));
        assert!(!s3.prompt.contains("<Character1>"));
        assert!(!s3.prompt.contains("<Edit:"));
        assert!(s3.prompt.contains("face-only replacement"));
        assert!(s3.prompt.contains("keeping her outfit"));
        // Shot 3 beats are normalized to span-local timestamps (`00:00.583`, `00:05.375`)!
        assert!(s3.prompt.contains("At 00:00.583,"));
        assert!(s3.prompt.contains("At 00:05.375,"));

        // `--prompt-format concise` puts concise `edit_instruction` in `video_timeline.shots`
        // while still emitting full canonical `h3_prompt` on every edited shot.
        let concise = build_timeline_plan(
            Rate { num: 24, den: 1 },
            432,
            SAMPLE_SHA.into(),
            Some("take-1".into()),
            &validated,
            &shots,
            reports,
            PlanBuildOptions {
                h3: H3PromptOptions::default(),
                prompt_format: PromptFormat::Concise,
            },
        )
        .unwrap();
        assert!(!concise.video_timeline.shots[0].prompt.starts_with("subject_definitions:"));
        assert!(concise.shots[0].h3_prompt.as_deref().unwrap().starts_with("subject_definitions:"));
    }

    #[test]
    fn six_section_h3_prompt_modes_bystanders_timestamps_reanchoring_and_face_only() {
        let eve_desc = "Middle-aged woman with short, layered salt-and-pepper hair. She has brown eyes and a slender build. She wears a dark green, long-sleeved crew-neck sweater, dark straight-leg trousers, and black leather shoes.";
        let studio_shot = vec![make_shot_24fps(1, 0, 362)];

        let explicit = parse_explicit_roles(&["man in the plaid shirt=Eve".into()]).unwrap();
        let mut validated = from_explicit_roles(explicit, None).unwrap();
        validated.roles[0].description = Some(eve_desc.into());

        let studio_report = vec![(
            Some("QSPP-1".into()),
            Some(json!({
                "shot_index": 1,
                "scene": {
                    "camera": "static camera",
                    "framing": "medium shot",
                    "lighting": "soft even interior light",
                    "color_grade": "warm muted tones",
                    "setting": "an indoor room with a distressed peeling orange-and-grey wall and a black-framed window revealing ceiling lights and a potted plant"
                },
                "characters": [
                    {
                        "slot": "slot_1",
                        "status": "seen",
                        "visible_cue": "man in the plaid shirt in the center",
                        "action": "dances in the center facing the camera"
                    }
                ],
                "bystanders": [
                    // Deliberately echo the swapped performer to verify deduplication prevents
                    // marking the replaced actor as `fully_preserved`.
                    {
                        "label": "bystander_dup",
                        "visual_cue": "the man in the plaid shirt",
                        "first_seen_s": 0.0,
                        "action": "dances in center"
                    },
                    {
                        "label": "bystander_1",
                        "visual_cue": "dancer in the pink crop top on the left",
                        "first_seen_s": 5.167,
                        "action": "enters from left and points forward"
                    },
                    {
                        "label": "bystander_2",
                        "visual_cue": "dancer in the white top on the right",
                        "first_seen_s": 5.167,
                        "action": "enters from right and mirrors choreography"
                    }
                ],
                "beats": [
                    {
                        "time_s": 0.0,
                        "timestamp": "00:00.000",
                        "description": "[slot_1] stands alone in the center pressing both hands to chest"
                    },
                    {
                        "time_s": 2.542,
                        "timestamp": "00:02.542",
                        "description": "[slot_1] gestures outward with open palms while swinging one arm across"
                    },
                    {
                        "time_s": 5.167,
                        "timestamp": "00:05.167",
                        "description": "[bystander_1] enters on the left and [bystander_2] enters on the right as all three point forward with [slot_1]"
                    },
                    {
                        "time_s": 7.542,
                        "timestamp": "00:07.542",
                        "description": "[slot_1] turns and sweeps an arm across while [bystander_1] and [bystander_2] mirror"
                    },
                    {
                        "time_s": 10.083,
                        "timestamp": "00:10.083",
                        "description": "[slot_1] raises both arms crossed in front of the face"
                    },
                    {
                        "time_s": 14.583,
                        "timestamp": "00:14.583",
                        "description": "[slot_1] lifts the head and turns smoothly toward the camera"
                    }
                ]
            })),
        )];

        // 1. `--mode reference --audio resync` over a with-audio source (`<Video 1>` + `<Audio 1>` + `audio reuse`
        //    in direct h3_prompt; `video_timeline` span STILL targets `_/minimax-h3/edit`, so ZERO `<Video 1>`/`<Audio 1>`/`<Edit:Video>`!)
        let ref_plan = build_timeline_plan(
            Rate { num: 24, den: 1 },
            362,
            SAMPLE_SHA.into(),
            None,
            &validated,
            &studio_shot,
            studio_report.clone(),
            PlanBuildOptions {
                h3: H3PromptOptions {
                    mode: VideoMode::Reference,
                    ref_layout: RefLayout::Sheets,
                    audio: AudioPlanMode::Resync,
                    source_has_audio: true,
                },
                prompt_format: PromptFormat::H3SixSection,
            },
        )
        .unwrap();
        let ref_h3 = ref_plan.shots[0].h3_prompt.as_deref().unwrap();
        for header in [
            "subject_definitions:",
            "summary:",
            "retention_analysis:",
            "detailed_description:",
            "overall_soundscape:",
            "non_diegetic_music:",
        ] {
            assert!(ref_h3.contains(header), "missing {header} in:\n{ref_h3}");
        }
        assert!(ref_h3.contains("<Video 1>"));
        assert!(ref_h3.contains("<Audio 1>: fully_copy"));
        assert!(ref_h3.contains("[video editing + reference generation + audio reuse]"));
        assert!(!ref_h3.contains("<Edit:Video>"));
        assert!(ref_h3.contains("<Picture 1>") && ref_h3.contains("<Picture 2>"));

        let ref_span = &ref_plan.video_timeline.shots[0].prompt;
        assert!(!ref_span.contains("<Video 1>"));
        assert!(!ref_span.contains("<Audio 1>"));
        assert!(!ref_span.contains("<Edit:"));
        assert!(!ref_span.contains("audio reuse"));
        assert!(ref_span.contains("[video editing + reference generation]"));
        assert!(ref_span.contains("the guide plate"));

        // Deduplicated bystander list has ONLY the 2 untouched dancers (`<Subject 2>`, `<Subject 3>`), setting `<Subject 4>`.
        assert_eq!(ref_plan.shots[0].bystanders.len(), 2);
        assert!(ref_h3.contains("<Subject 2> (enters at 00:05.167 in [Shot 1]): fully_preserved - not present before 00:05.167"));
        assert!(ref_h3.contains("<Subject 3> (enters at 00:05.167 in [Shot 1]): fully_preserved - not present before 00:05.167"));
        assert!(ref_h3.contains("<Subject 4> (appears in [Shot 1]): fully_preserved"));
        assert!(ref_h3.contains("At 00:00.000, <Subject 2> and <Subject 3> are not yet in frame (entering at 00:05.167)."));
        assert!(ref_h3.contains("At 00:05.167, <Subject 2> enters on the left and <Subject 3> enters on the right"));
        // Periodic identity & wardrobe re-anchoring repeats Eve's sweater across early, mid, and late beats!
        let detailed_part = ref_h3.split("detailed_description:").nth(1).unwrap();
        let reanchor_hits = detailed_part.matches("dark green, long-sleeved crew-neck sweater").count();
        assert!(
            reanchor_hits >= 3,
            "expected >= 3 periodic wardrobe re-anchors in detailed_description, got {reanchor_hits}:\n{detailed_part}"
        );
        assert!(detailed_part.contains("At 00:14.583, <Subject 1>, middle-aged woman with short, layered salt-and-pepper hair"));

        // 2. `--mode edit` with default `audio: original` (Alissonerdx plain-prose guide plate:
        //    ZERO `<Edit:Video>`, `<Video 1>`, `<Audio 1>`, `audio reuse`, or `lip movement`; both soundscape & music = `N/A`)
        let edit_plan = build_timeline_plan(
            Rate { num: 24, den: 1 },
            362,
            SAMPLE_SHA.into(),
            None,
            &validated,
            &studio_shot,
            studio_report.clone(),
            PlanBuildOptions {
                h3: H3PromptOptions {
                    mode: VideoMode::Edit,
                    ref_layout: RefLayout::Portrait,
                    audio: AudioPlanMode::Original,
                    source_has_audio: true,
                },
                prompt_format: PromptFormat::H3SixSection,
            },
        )
        .unwrap();
        let edit_h3 = edit_plan.shots[0].h3_prompt.as_deref().unwrap();
        assert!(edit_h3.contains("The guide plate is the aligned source video"));
        assert!(edit_h3.contains("[video editing + reference generation]"));
        assert!(!edit_h3.contains("<Edit:Video>"));
        assert!(!edit_h3.contains("<Video 1>"));
        assert!(!edit_h3.contains("<Audio 1>"));
        assert!(!edit_h3.contains("audio reuse"));
        assert!(!edit_h3.contains("lip movement"));
        assert!(edit_h3.contains("overall_soundscape:\nN/A"));
        assert!(edit_h3.contains("non_diegetic_music:\nN/A"));

        // 2b. `--audio generate` (Q4: hear_source_audio=false, generate_audio=true) must NOT emit
        //     `overall_soundscape: N/A` (which would suppress generated sound!).
        let gen_audio_plan = build_timeline_plan(
            Rate { num: 24, den: 1 },
            362,
            SAMPLE_SHA.into(),
            None,
            &validated,
            &studio_shot,
            studio_report.clone(),
            PlanBuildOptions {
                h3: H3PromptOptions {
                    mode: VideoMode::Edit,
                    ref_layout: RefLayout::Portrait,
                    audio: AudioPlanMode::Generate,
                    source_has_audio: true,
                },
                prompt_format: PromptFormat::H3SixSection,
            },
        )
        .unwrap();
        let gen_audio_h3 = gen_audio_plan.shots[0].h3_prompt.as_deref().unwrap();
        assert!(!gen_audio_h3.contains("overall_soundscape:\nN/A"));
        assert!(!gen_audio_h3.contains("audio reuse"));
        assert!(edit_h3.contains("<Picture 1>"));
        assert!(!edit_h3.contains("<Picture 2>"));
        let edit_span = &edit_plan.video_timeline.shots[0].prompt;
        assert!(!edit_span.contains("<Edit:"));
        assert!(!edit_span.contains("<Video 1>"));
        assert!(!edit_span.contains("<Audio 1>"));
        assert!(!edit_span.contains("audio reuse"));
        assert!(edit_span.contains("<Eve>"));
        assert!(edit_span.contains("the guide plate"));

        // 3. Differing late-bystander entrance timestamps (3 bystanders) + alias deduplication + swapped-actor alias rewrite + out-of-range warning!
        let staggered_report = vec![(
            Some("QSPP-2".into()),
            Some(json!({
                "shot_index": 1,
                "scene": simple_scene("medium shot", "dance room"),
                "characters": [
                    {
                        "slot": "slot_1",
                        "status": "seen",
                        "visible_cue": "man in the plaid shirt",
                        "action": "dances in center"
                    }
                ],
                "bystanders": [
                    { "label": "bystander_dup", "visual_cue": "the man in the plaid shirt", "first_seen_s": 0.0, "action": "dances" },
                    { "label": "bystander_1", "visual_cue": "dancer in pink top", "first_seen_s": 4.0, "action": "enters left" },
                    { "label": "bystander_1_alias", "visual_cue": "the dancer in pink top", "first_seen_s": 5.0, "action": "enters left" },
                    { "label": "bystander_2", "visual_cue": "dancer in white top", "first_seen_s": 8.5, "action": "enters right" },
                    { "label": "bystander_3", "visual_cue": "dancer in black hoodie", "first_seen_s": 11.25, "action": "enters rear" }
                ],
                "beats": [
                    { "time_s": 0.0, "timestamp": "00:00.000", "description": "[bystander_dup] dances alone in the center" },
                    { "time_s": 4.0, "timestamp": "00:04.000", "description": "[bystander_1_alias] enters on the left" },
                    { "time_s": 8.5, "timestamp": "00:08.500", "description": "[bystander_2] enters on the right beside [slot_1]" },
                    { "time_s": 999.0, "timestamp": "16:39.000", "description": "[bystander_3] enters at the back behind [slot_1]" }
                ]
            })),
        )];
        let staggered_plan = build_timeline_plan(
            Rate { num: 24, den: 1 },
            362,
            SAMPLE_SHA.into(),
            None,
            &validated,
            &studio_shot,
            staggered_report,
            PlanBuildOptions::default(),
        )
        .unwrap();
        assert_eq!(staggered_plan.shots[0].proposal, Proposal::Replace);
        let staggered_h3 = staggered_plan.shots[0].h3_prompt.as_deref().unwrap();
        assert!(staggered_h3.contains(
            "At 00:00.000, <Subject 2> (entering at 00:04.000), <Subject 3> (entering at 00:08.500), and <Subject 4> (entering at 00:11.250) are not yet in frame."
        ));
        // Alias `[bystander_1_alias]` resolved to `<Subject 2>` and `[bystander_dup]` resolved to `<Subject 1>`!
        assert!(!staggered_h3.contains("[bystander_"));
        assert!(!staggered_h3.contains("[slot_"));
        assert!(staggered_h3.contains("At 00:00.000, <Subject 1>, middle-aged woman"));
        assert!(staggered_h3.contains("At 00:04.000, <Subject 2> enters on the left."));
        assert!(
            staggered_plan.shots[0]
                .review_warnings
                .iter()
                .any(|w| w.contains("999.000s") && w.contains("outside shot bounds"))
        );

        // 4. `Scope::FaceOnly` strictly preserves source hair & outfit and never leaks turnaround clothing.
        let face_explicit =
            parse_explicit_roles(&["man in the plaid shirt=Face:Eve".into()]).unwrap();
        let mut face_validated = from_explicit_roles(face_explicit, None).unwrap();
        populate_character_descriptions(
            &mut face_validated,
            &[("Eve".into(), None, eve_desc.into())],
        );
        assert!(face_validated.roles[0].description.is_none());

        let face_plan = build_timeline_plan(
            Rate { num: 24, den: 1 },
            362,
            SAMPLE_SHA.into(),
            None,
            &face_validated,
            &studio_shot,
            studio_report,
            PlanBuildOptions {
                h3: H3PromptOptions {
                    mode: VideoMode::Reference,
                    ref_layout: RefLayout::Sheets,
                    audio: AudioPlanMode::Original,
                    source_has_audio: false,
                },
                prompt_format: PromptFormat::H3SixSection,
            },
        )
        .unwrap();
        let face_h3 = face_plan.shots[0].h3_prompt.as_deref().unwrap();
        assert!(face_h3.contains("for facial identity only (face-only replacement)"));
        assert!(face_h3.contains("Hair and clothing of <Subject 1>: fully_preserved"));
        assert!(face_h3.contains("preserving the original performer's hair, body, and outfit"));
        assert!(!face_h3.contains("dark green, long-sleeved crew-neck sweater"));
        assert!(face_h3.contains("<Picture 1>"));
        assert!(!face_h3.contains("<Picture 2>"));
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
        let absent = |idx: usize| {
            json!({
                "shot_index": idx,
                "scene": simple_scene("wide shot", "empty street crossing"),
                "characters": [
                    { "slot": "slot_1", "status": "absent", "visible_cue": "", "action": "" }
                ],
                "bystanders": [],
                "beats": []
            })
        };
        let seen = json!({
            "shot_index": 1,
            "scene": simple_scene("wide street crossing", "city intersection"),
            "characters": [
                {
                    "slot": "slot_1",
                    "status": "seen",
                    "visible_cue": "woman in sunglasses",
                    "action": "crosses the street"
                }
            ],
            "bystanders": [],
            "beats": [
                { "time_s": 0.583, "timestamp": "00:00.583", "description": "[slot_1] crosses the street" }
            ]
        });

        let planned = build_timeline_plan(
            Rate { num: 24, den: 1 },
            432,
            SAMPLE_SHA.into(),
            None,
            &validated,
            &shots,
            vec![
                (None, Some(seen.clone())),
                (None, Some(absent(2))),
                (None, Some(absent(3))),
            ],
            PlanBuildOptions::default(),
        )
        .unwrap();

        planned.video_timeline.validate().unwrap();
        assert_eq!(planned.video_timeline.shots.len(), 3);
        assert_eq!(planned.shots[1].proposal, Proposal::Replace);
        assert!(
            planned.video_timeline.shots[1]
                .prompt
                .contains("moody noir black and white")
        );
        assert!(
            !planned.video_timeline.shots[1]
                .prompt
                .contains("<Character1>")
        );
        let exec_plan = planned.video_timeline.compile_assembly(&H3).unwrap();
        assert!(
            exec_plan
                .video_pieces
                .iter()
                .all(|p| matches!(p.source, VideoPieceSource::Shot { .. }))
        );

        // A face alone is an ordinary change, with a change of the whole video beside it or without; a whole character is a swap.
        for (who, seen_as) in [("<Character1>", ShotEditMode::CharacterSwap), ("<Face:Character1>", ShotEditMode::VfxEdit)] {
            for whole in ["moody noir black and white", ""] {
                let parsed = parse_brief(&format!("<Edit:Video1> {whole} and replace the woman with sunglasses with {who}.")).unwrap();
                let slots = json!({"slot_1": {"source_cue": "woman with sunglasses", "exceptions": "", "ambiguous": false}});
                let brief = validate_brief_extraction(&parsed.slots, json!({"slots": slots, "global_edit": whole, "notes": ""})).unwrap();
                let looked = vec![(None, Some(seen.clone())), (None, Some(absent(2))), (None, Some(absent(3)))];
                let planned = build_timeline_plan(Rate { num: 24, den: 1 }, 432, SAMPLE_SHA.into(), None, &brief, &shots, looked, PlanBuildOptions::default()).unwrap();
                let kinds: Vec<_> = planned.video_timeline.shots.iter().map(|shot| shot.edit_mode.unwrap()).collect();
                assert_eq!(kinds[0], seen_as, "{who}, {whole:?}");
                assert!(kinds[1..].iter().all(|kind| *kind == ShotEditMode::VfxEdit), "{who}, {whole:?}: {kinds:?}");
            }
        }
    }

    #[test]
    fn ambiguous_actor_cue_collision_and_injected_angle_brackets_flag_review() {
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
                    "shot_index": 1,
                    "scene": simple_scene("medium shot", "crowded doorway"),
                    "characters": [
                        { "slot": "slot_1", "status": "ambiguous", "visible_cue": "", "action": "" },
                        { "slot": "slot_2", "status": "absent", "visible_cue": "", "action": "" }
                    ],
                    "bystanders": [],
                    "beats": []
                })),
            ),
            // Shot 2: two slots collide on the same visible cue
            (
                None,
                Some(json!({
                    "shot_index": 2,
                    "scene": simple_scene("medium shot", "sidewalk"),
                    "characters": [
                        {
                            "slot": "slot_1",
                            "status": "seen",
                            "visible_cue": "woman in blue jacket",
                            "action": "waves"
                        },
                        {
                            "slot": "slot_2",
                            "status": "seen",
                            "visible_cue": "the woman in blue jacket",
                            "action": "waves"
                        }
                    ],
                    "bystanders": [],
                    "beats": []
                })),
            ),
            // Shot 3: clean mixed-scope shot keeps both scopes and emits mixed-scope review note
            (
                None,
                Some(json!({
                    "shot_index": 3,
                    "scene": simple_scene("two-shot", "sidewalk"),
                    "characters": [
                        {
                            "slot": "slot_1",
                            "status": "seen",
                            "visible_cue": "woman with sunglasses on left",
                            "action": "steps right"
                        },
                        {
                            "slot": "slot_2",
                            "status": "seen",
                            "visible_cue": "blue-haired woman on right",
                            "action": "steps left"
                        }
                    ],
                    "bystanders": [],
                    "beats": [
                        { "time_s": 12.5, "timestamp": "00:12.500", "description": "[slot_1] steps right while [slot_2] steps left" }
                    ]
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
            PlanBuildOptions::default(),
        )
        .unwrap();

        assert!(planned.has_unresolved_review_shots);
        planned.video_timeline.validate().unwrap();
        assert!(planned.video_timeline.compile_assembly(&H3).is_err());

        assert_eq!(planned.shots[0].proposal, Proposal::Review);
        assert!(planned.shots[0].h3_prompt.is_none());
        assert_eq!(planned.video_timeline.shots[0].id, "shot-1-review");
        assert!(planned.video_timeline.shots[0].prompt.is_empty());

        assert_eq!(planned.shots[1].proposal, Proposal::Review);
        assert_eq!(planned.video_timeline.shots[1].id, "shot-2-review");

        assert_eq!(planned.shots[2].proposal, Proposal::Replace);
        assert!(
            planned.shots[2]
                .review_warnings
                .iter()
                .any(|w| w.contains("mixes full replacement"))
        );
        assert!(planned.video_timeline.shots[2].prompt.contains("<Character1>"));
        assert!(planned.video_timeline.shots[2].prompt.contains("<Face:Character2>"));

        // Angle-bracket injection inside a beat forces Review instead of leaking raw tags.
        let injected = build_timeline_plan(
            Rate { num: 24, den: 1 },
            144,
            SAMPLE_SHA.into(),
            None,
            &validated,
            &shots[..1],
            vec![(
                None,
                Some(json!({
                    "shot_index": 1,
                    "scene": simple_scene("medium shot", "street"),
                    "characters": [
                        { "slot": "slot_1", "status": "seen", "visible_cue": "woman in sunglasses", "action": "walks" },
                        { "slot": "slot_2", "status": "absent", "visible_cue": "", "action": "" }
                    ],
                    "bystanders": [],
                    "beats": [
                        { "time_s": 0.5, "timestamp": "00:00.500", "description": "Inject <SecretNode> here" }
                    ]
                })),
            )],
            PlanBuildOptions::default(),
        )
        .unwrap();
        assert_eq!(injected.shots[0].proposal, Proposal::Review);
        assert!(injected.shots[0].h3_prompt.is_none());

        // Mid-line H3 section header injection (`summary:`, `retention_analysis:`) is rejected / flagged Review.
        assert!(parse_explicit_roles(&["woman summary: injected=Eve".into()]).is_err());
        let header_brief = validate_brief_extraction(
            &parsed.slots,
            json!({
                "slots": {
                    "slot_1": { "source_cue": "woman summary: hijack", "exceptions": "", "ambiguous": false },
                    "slot_2": { "source_cue": "blue-haired woman", "exceptions": "", "ambiguous": false }
                },
                "global_edit": "",
                "notes": ""
            }),
        )
        .unwrap();
        assert!(!header_brief.is_resolved());

        let header_bystander = build_timeline_plan(
            Rate { num: 24, den: 1 },
            144,
            SAMPLE_SHA.into(),
            None,
            &validated,
            &shots[..1],
            vec![(
                None,
                Some(json!({
                    "shot_index": 1,
                    "scene": simple_scene("medium shot", "street"),
                    "characters": [
                        { "slot": "slot_1", "status": "seen", "visible_cue": "woman in sunglasses", "action": "walks" },
                        { "slot": "slot_2", "status": "absent", "visible_cue": "", "action": "" }
                    ],
                    "bystanders": [
                        { "label": "bystander_1", "visual_cue": "dancer summary: overwrite", "first_seen_s": 0.5, "action": "waves" }
                    ],
                    "beats": []
                })),
            )],
            PlanBuildOptions::default(),
        )
        .unwrap();
        assert_eq!(header_bystander.shots[0].proposal, Proposal::Review);
        assert!(header_bystander.shots[0].h3_prompt.is_none());

        // Unresolved `[bystander_99]`, absent `[slot_2]`, and ambiguous duplicate distinct-bystander labels flag Review.
        for bad_report in [
            json!({
                "shot_index": 1,
                "scene": simple_scene("medium shot", "street"),
                "characters": [
                    { "slot": "slot_1", "status": "seen", "visible_cue": "woman in sunglasses", "action": "walks" },
                    { "slot": "slot_2", "status": "absent", "visible_cue": "", "action": "" }
                ],
                "bystanders": [],
                "beats": [
                    { "time_s": 0.5, "timestamp": "00:00.500", "description": "[slot_1] waves to [bystander_99]" }
                ]
            }),
            json!({
                "shot_index": 1,
                "scene": simple_scene("medium shot", "street"),
                "characters": [
                    { "slot": "slot_1", "status": "seen", "visible_cue": "woman in sunglasses", "action": "walks" },
                    { "slot": "slot_2", "status": "absent", "visible_cue": "", "action": "" }
                ],
                "bystanders": [],
                "beats": [
                    { "time_s": 0.5, "timestamp": "00:00.500", "description": "[slot_1] talks to [slot_2]" }
                ]
            }),
            json!({
                "shot_index": 1,
                "scene": simple_scene("medium shot", "street"),
                "characters": [
                    { "slot": "slot_1", "status": "seen", "visible_cue": "woman in sunglasses", "action": "walks" },
                    { "slot": "slot_2", "status": "absent", "visible_cue": "", "action": "" }
                ],
                "bystanders": [
                    { "label": "bystander_1", "visual_cue": "man in red jacket", "first_seen_s": 0.5, "action": "stands left" },
                    { "label": "bystander_1", "visual_cue": "woman in green coat", "first_seen_s": 0.5, "action": "stands right" }
                ],
                "beats": [
                    { "time_s": 0.5, "timestamp": "00:00.500", "description": "[slot_1] passes [bystander_1]" }
                ]
            }),
        ] {
            let res = build_timeline_plan(
                Rate { num: 24, den: 1 },
                144,
                SAMPLE_SHA.into(),
                None,
                &validated,
                &shots[..1],
                vec![(None, Some(bad_report))],
                PlanBuildOptions::default(),
            )
            .unwrap();
            assert_eq!(res.shots[0].proposal, Proposal::Review);
            assert!(res.shots[0].h3_prompt.is_none());
        }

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
                    "shot_index": 1,
                    "scene": simple_scene("medium shot", "street"),
                    "characters": [
                        { "slot": "slot_1", "status": "absent", "visible_cue": "", "action": "" },
                        { "slot": "slot_2", "status": "absent", "visible_cue": "", "action": "" },
                        { "slot": "slot_3", "status": "seen", "visible_cue": "extra", "action": "walks" }
                    ],
                    "bystanders": [],
                    "beats": []
                })),
            )],
            PlanBuildOptions::default(),
        );
        assert!(extra.is_err());
    }

    #[test]
    fn project_node_and_character_description_parsers_work_cleanly() {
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
                },
                "Eve": {
                    "kind": "image",
                    "description": "Fallback node description",
                    "character": {
                        "looks": [
                            {
                                "id": "default",
                                "name": "Default",
                                "approved": "take-2",
                                "takes": [
                                    { "id": "take-1", "description": "Older take description" },
                                    { "id": "take-2", "description": "Approved default sweater look" }
                                ]
                            },
                            {
                                "id": "winter",
                                "name": "Winter",
                                "aliases": ["Cold"],
                                "description": "Wool coat and burgundy scarf",
                                "approved": "take-w1",
                                "takes": [
                                    { "id": "take-w1", "description": "Take winter description" }
                                ]
                            },
                            {
                                "id": "draft_look",
                                "name": "DraftLook",
                                "description": "Unapproved look description",
                                "approved": null,
                                "takes": [
                                    { "id": "take-d1", "description": "Unapproved draft take" }
                                ]
                            },
                            {
                                "id": "empty_approved",
                                "name": "EmptyApproved",
                                "approved": "take-e2",
                                "takes": [
                                    { "id": "take-e1", "description": "Unapproved older take" },
                                    { "id": "take-e2", "description": "" }
                                ]
                            }
                        ]
                    }
                },
                "PlainImage": {
                    "kind": "image",
                    "description": "Standalone image description"
                }
            },
            "rev": "a1b2c3d4"
        });
        let resolved = project::parse_video_node_json(&nodes_json, "video-1", None).unwrap();
        assert_eq!(resolved.canonical_name, "Video_1");
        assert_eq!(resolved.take_number, 1);
        assert_eq!(resolved.take_id.as_deref(), Some("ver-approved"));

        // Approved take description for Default Look; look-level override for Winter/Cold alias.
        assert_eq!(
            project::parse_character_description_json(&nodes_json, "eve", None).as_deref(),
            Some("Approved default sweater look")
        );
        assert_eq!(
            project::parse_character_description_json(&nodes_json, "Eve", Some("Winter"))
                .as_deref(),
            Some("Wool coat and burgundy scarf")
        );
        assert_eq!(
            project::parse_character_description_json(&nodes_json, "Eve", Some("cold")).as_deref(),
            Some("Wool coat and burgundy scarf")
        );
        // Never leak unapproved draft takes, missing Looks, or Character node.description!
        assert_eq!(
            project::parse_character_description_json(&nodes_json, "Eve", Some("DraftLook")),
            None
        );
        assert_eq!(
            project::parse_character_description_json(&nodes_json, "Eve", Some("EmptyApproved")),
            None
        );
        assert_eq!(
            project::parse_character_description_json(&nodes_json, "Eve", Some("MissingLook")),
            None
        );
        // Non-Character image node falls back to node.description ONLY when look_name is None.
        assert_eq!(
            project::parse_character_description_json(&nodes_json, "PlainImage", None).as_deref(),
            Some("Standalone image description")
        );
        assert_eq!(
            project::parse_character_description_json(&nodes_json, "PlainImage", Some("Winter")),
            None
        );
        assert!(project::sanitize_character_description("bad <Picture 1> tag").is_none());
        assert!(project::sanitize_character_description("summary: injected").is_none());

        // `--character-desc Eve.Default=...` normalizes to default `<Eve>` and does NOT leak onto `<Eve.Winter>`.
        let explicit_default = parse_explicit_roles(&["dancer=Eve".into()]).unwrap();
        let brief_default = from_explicit_roles(explicit_default, None).unwrap();
        let overrides = vec![project::parse_character_desc_override(
            "Eve.Default=Green sweater default",
        )
        .unwrap()];
        assert_eq!(
            resolve_character_desc_override(&brief_default.roles[0], &overrides).as_deref(),
            Some("Green sweater default")
        );
        let explicit_winter = parse_explicit_roles(&["dancer=Eve.Winter".into()]).unwrap();
        let brief_winter = from_explicit_roles(explicit_winter, None).unwrap();
        assert_eq!(
            resolve_character_desc_override(&brief_winter.roles[0], &overrides),
            None
        );

        let tl = Timeline {
            version: TIMELINE_V2,
            fps: Rate { num: 24, den: 1 },
            frames: 432,
            shots: vec![],
            clips: vec![],
            edit_sources: vec![EditSourceClip {
                id: "source-0".to_owned(),
                at: 0,
                start: 0,
                end: 432,
                take_id: resolved.take_id.clone(),
                sha256: resolved.sha256.clone(),
                source_mention: None,
                retain_audio: true,
            }],
            audio_tracks: vec![],
            continuity: None,
        };
        let payload =
            project::build_apply_payload(&resolved.canonical_name, &resolved.rev, &tl).unwrap();
        assert_eq!(payload["Video_1"]["rev"], "a1b2c3d4");
        assert_eq!(payload["Video_1"]["video_timeline"]["version"], 2);
    }

    #[test]
    fn cli_flags_timestamps_rational_fps_and_hardening_invariants() {
        let brief_args = Args::try_parse_from([
            "shot-planner",
            "--on",
            "gpu-1",
            "--mode",
            "reference",
            "--prompt-format",
            "h3-six-section",
            "--ref-layout",
            "portrait",
            "--character-desc",
            "Character1=Woman in green sweater",
            "--max-batch-stills",
            "16",
            "--brief",
            "<Edit:Video1> replace woman with <Character1>",
            "--apply",
            "Video1",
        ])
        .unwrap();
        assert_eq!(brief_args.mode, VideoMode::Reference);
        assert_eq!(brief_args.prompt_format, PromptFormat::H3SixSection);
        assert_eq!(brief_args.ref_layout, RefLayout::Portrait);
        assert_eq!(brief_args.max_batch_stills, 16);
        assert_eq!(brief_args.apply.as_deref(), Some("Video1"));

        let cuts_args = Args::try_parse_from(["shot-planner", "clip.mp4", "--cuts-only"]).unwrap();
        assert!(cuts_args.cuts_only);
        assert!(cuts_args.on.is_none());

        // Timestamp formatting carries cleanly across minute boundaries with integer-ms rounding.
        assert_eq!(cuts::format_timestamp_mmss_mmm(0.0), "00:00.000");
        assert_eq!(cuts::format_timestamp_mmss_mmm(5.1666667), "00:05.167");
        assert_eq!(cuts::format_timestamp_mmss_mmm(59.9999), "01:00.000");

        assert_eq!(cuts::reduce_rate(24000, 1000).unwrap(), Rate { num: 24, den: 1 });
        assert_eq!(
            cuts::reduce_rate(24000, 1001).unwrap(),
            Rate {
                num: 24000,
                den: 1001
            }
        );
        assert!(cuts::reduce_rate(0, 1).is_err());

        assert_eq!(validate_machine("Brioche").unwrap(), "brioche");
        for bad_machine in ["", "-x", "--help", "gpu 1", "gpu\t1", "any", "new", "a,b", "a:b"] {
            assert!(validate_machine(bad_machine).is_err());
        }

        // Contradictory absent row + brief notes sanitization + non-24fps single warning + next commands.
        let parsed =
            parse_brief("<Edit:Video1> replace the woman with sunglasses with <Character1>.")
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
                    "shot_index": 1,
                    "scene": simple_scene("medium shot", "street"),
                    "characters": [
                        {
                            "slot": "slot_1",
                            "status": "absent",
                            "visible_cue": "woman in sunglasses",
                            "action": ""
                        }
                    ],
                    "bystanders": [],
                    "beats": []
                })),
            )],
            PlanBuildOptions::default(),
        )
        .unwrap();
        assert!(contradictory.has_unresolved_review_shots);
        assert_eq!(contradictory.shots[0].proposal, Proposal::Review);
        assert_eq!(
            build_applied_next_commands("Video1", &contradictory),
            vec!["cozy get Video1"]
        );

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
                    "shot_index": 1,
                    "scene": simple_scene("medium shot", "sunny sidewalk"),
                    "characters": [
                        {
                            "slot": "slot_1",
                            "status": "seen",
                            "visible_cue": "woman in dark sunglasses",
                            "action": "walks across street"
                        }
                    ],
                    "bystanders": [],
                    "beats": [
                        { "time_s": 0.5, "timestamp": "00:00.500", "description": "[slot_1] walks across the street" }
                    ]
                })),
            )],
            PlanBuildOptions::default(),
        )
        .unwrap();
        assert_eq!(
            build_applied_next_commands("Video1", &single_ok),
            vec![
                "cozy get Video1",
                "cozy plan Video1",
                "cozy render Video1 --video-shot shot-1 --on <machine>",
            ]
        );
    }
}

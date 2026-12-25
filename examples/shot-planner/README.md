# Plan per-shot Character edits onto a Cozy `video_timeline`

This native Rust example turns one natural-language editing instruction (or explicit `--replace` assignments) into an editable Cozy `video_timeline` v1 draft with per-shot H3 prompts. It never submits H3 renders, modifies source footage, or changes Characters. You only need the existing Cozy CLI, Rust, FFmpeg, and FFprobe, plus one existing machine with Qwen4 (`_/qwen4/ask`) available.

From the repository, build the example, then run it inside a scratch Cozy project so the Qwen4 calls and sampled frame uploads belong to that project.

## Natural-language brief mode

```sh
cargo build --locked -p shot-planner
planner="$PWD/target/debug/shot-planner"
cd /path/to/scratch-project

# Review-only JSON output (modifies nothing):
"$planner" --on my-gpu \
  --brief '<Edit:Video1> replace the woman with sunglasses with <Character1> and the blue-haired woman with <Face:Character2>, keeping her outfit.' \
  > plan.json

# Opt-in: save the validated video_timeline v1 draft onto Video1 (still never renders):
"$planner" --on my-gpu \
  --brief '<Edit:Video1> replace the woman with sunglasses with <Character1> and the blue-haired woman with <Face:Character2>, keeping her outfit.' \
  --apply Video1 > plan.json
```

Code parses and locks every `<Edit:VideoNode>`, `<Character>`, `<Character.Look>`, `<Face:Character>`, and `<Face:Character.Look>` tag before any model call, rejecting duplicate Characters, conflicting scopes/Looks, or invalid names. Qwen4 extracts structured `source_cue`, per-person `exceptions`, and optional `global_edit` via a strict JSON schema. Code validates distinct non-empty cues (flagging ambiguity for review instead of guessing).

## Explicit `--replace` mode

```sh
"$planner" /path/to/edit.mp4 --on my-gpu \
  --replace 'man in the teal shirt=Jay' \
  --replace 'woman in the silver jacket=Face:Eve.Winter' > plan.json
```

Add `--global-edit '...'` for a video-wide style/background/lighting edit that applies even to shots where named performers are absent. Add `--cuts-only` to inspect cut intervals and rational frame rate without submitting any Qwen4 calls.

## How `video_timeline` v1 mapping works

- Code owns cuts, rational `fps`, exact half-open frame ranges `[first, end)`, and total frame count (up to 60 s, 3,600 frames, 12 shots). Shots up to 4 s sample 3 stills (15%, 50%, 85%); longer shots sample up to 5 evenly-spaced stills (10%, 30%, 50%, 70%, 90%).
- **`replace`**: emits a `video_timeline.generate` span (`{ id, start, end, cut: true, prompt }`) with a self-contained H3 prompt containing only the visible actors' verified `<Character>` / `<Face:Character>` tags, scope rules, exceptions, global edit, and shot visual context.
- **`keep_source`**: omitted from `video_timeline.generate`, leaving a gap over `source` so zero H3 work runs on untouched footage. Sampled absence is always marked provisional in `review_notes` so the editor can verify brief entrances before rendering.
- **`review`**: emitted as an empty-prompt draft span (`shot-N-review`, `prompt: ""`) so it is visible on the timeline, passes `Timeline::validate()`, and is blocked by `Timeline::plan()` from silently skipping or executing until the editor edits or deletes it.
- Mixed-scope shots (full + `Face:` in the same shot) keep both assignments intact and record an explicit review warning.

After inspecting or editing the draft in Canvas or with `cozy get <VideoNode>`, preview and render an approved span explicitly via `cozy plan <VideoNode>` and `cozy render <VideoNode> --video-span <span-id> --on <machine>`. Calcifer's current single-interval H3 executor renders one 5–15 s (120–360 frames) span at 24 fps at a time; multi-span drafts should be reviewed or isolated in Canvas/YAML before rendering.

# Plan per-shot Character edits onto a Cozy `video_timeline` (`cl-1610`)

This native Rust example turns one natural-language editing instruction (or explicit `--replace` assignments) into an editable Cozy `video_timeline` v1 draft and canonical timestamped **MiniMax-H3 6-section prompts** using a **single batched Qwen4-35B-A3B multimodal call** (automatically chunking into bounded batches only when sampled stills exceed `--max-batch-stills`, default `16`, matching `_/qwen4/ask`'s `images` limit). It never submits H3 renders, modifies source footage, or changes Characters.

You only need the existing Cozy CLI, Rust, FFmpeg, and FFprobe, plus one existing machine with Qwen4 (`_/qwen4/ask`) available.

## Natural-language brief mode (1 batched Qwen4 call)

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

Code parses and locks every `<Edit:VideoNode>`, `<Character>`, `<Character.Look>`, `<Face:Character>`, and `<Face:Character.Look>` tag before any model call, stripping all `<...>` angle brackets before submitting to `_/qwen4/ask`. For clips up to 16 sampled stills (including single-shot 15 s = 7 stills and 3-shot 18 s = 15 stills), **one** multimodal Qwen4 call extracts `cast_mapping` and inspects every shot's scene, characters, untouched bystanders (`first_seen_s`), and chronological `MM:SS.mmm` beats.

## Explicit `--replace` mode (`--mode edit` vs `--mode reference`)

```sh
# Alissonerdx plate-edit 6-section prompt (plain-prose guide plate, zero <Video 1>/<Audio 1> tags):
"$planner" /path/to/studio_15s.mp4 --on my-gpu \
  --mode edit \
  --replace 'man in the plaid shirt=Eve' \
  --character-desc 'Eve=Middle-aged woman with short, layered salt-and-pepper hair. She wears a dark green sweater.' \
  > plan_edit.json

# Akatz video-reference 6-section prompt (<Video 1> + <Audio 1>):
"$planner" /path/to/studio_15s.mp4 --on my-gpu \
  --mode reference \
  --replace 'man in the plaid shirt=Eve' \
  > plan_ref.json
```

- `--mode <edit|reference>` (default: `edit`): selects Alissonerdx plate-edit (plain-prose guide plate, zero `<Edit:Video>`/`<Video 1>`/`<Audio 1>` tags) vs. Akatz video-reference (`<Video 1>` + `<Audio 1>` + `audio reuse` in standalone `h3_prompt`; `video_timeline` spans always target `_/minimax-h3/edit` so they always use plain-prose guide plate).
- `--prompt-format <h3-six-section|concise>` (default: `h3-six-section`): chooses whether `video_timeline.generate[].prompt` receives the full canonical timestamped 6-section prompt or the concise `edit_instruction` summary. Every edited shot always outputs both `edit_instruction` and standalone `h3_prompt`.
- `--ref-layout <sheets|portrait>` (default: `sheets`): cites Cozy face+body sheets (`<Picture 1>` + `<Picture 2>`) or a single reference portrait (`<Picture 1>`) in `h3_prompt`.
- `--character-desc NAME[.Look]=DESCRIPTION`: optional override when running outside a Cozy project (inside a project, approved Character descriptions are fetched automatically from `cozy get`, while `Face:` swaps intentionally omit turnaround wardrobe descriptions).
- `--global-edit '...'`: video-wide style/background/lighting edit that applies even to shots where named performers are absent.
- `--cuts-only`: inspect cut intervals, timestamps, and rational frame rate without submitting any Qwen4 calls.

## How `video_timeline` v1 & canonical H3 6-section assembly work

- Code owns cuts, rational `fps`, exact half-open frame ranges `[first, end)`, timestamps (`MM:SS.mmm`), and total frame count (up to 60 s, 3,600 frames, 12 shots). Shots `<= 4 s` sample 3 stills (15%, 50%, 85%); `4–9 s` sample 5 stills (10%, 30%, 50%, 70%, 90%); `> 9 s` (e.g. single-pass 15 s) sample 7 stills starting at frame 0 (`0%, 17%, 34%, 50%, 67%, 84%, 97%`).
- **`replace`**: emits a `video_timeline.generate` span (`{ id, start, end, cut: true, prompt }`), a concise `edit_instruction`, and a full canonical MiniMax-H3 6-section `h3_prompt` (`subject_definitions`, `summary`, `retention_analysis`, `detailed_description` with chronological `MM:SS.mmm` beats, explicit `fully_preserved` untouched bystanders with late-entrance guards, and periodic identity/wardrobe re-anchoring, plus `overall_soundscape` and `non_diegetic_music`).
- **`keep_source`**: omitted from `video_timeline.generate`, leaving a gap over `source` so zero H3 work runs on untouched footage. Sampled absence is always marked provisional in `review_notes`.
- **`review`**: emitted as an empty-prompt draft span (`shot-N-review`, `prompt: ""`) so it is visible on the timeline, passes `Timeline::validate()`, and is blocked by `Timeline::plan()` until edited or deleted.
- **Timing breakdown**: every JSON output records `timing.qwen4_calls`, `timing.qwen4_wall_ms`, `timing.qwen4_execution_ms`, `timing.ffmpeg_wall_ms`, `timing.total_wall_ms`, and per-batch counts.

After reviewing the draft, preview and render an approved span explicitly via `cozy plan <VideoNode>` and `cozy render <VideoNode> --video-span <span-id> --on <machine>` (Calcifer automatically runs `--video-span` with `no_enhance = true` so the generated 6-section prompt is never double-rewritten). Calcifer's current single-interval H3 executor renders one 5–15 s (120–360 frames) span at 24 fps at a time; multi-span drafts should be reviewed or isolated in Canvas/YAML before rendering.

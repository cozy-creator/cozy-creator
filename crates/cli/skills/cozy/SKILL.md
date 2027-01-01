---
name: cozy
description: Use the installed Cozy Creator CLI to read and edit canvas projects, render selected nodes, review takes, recover interrupted jobs and assemble a video.
---

# Cozy Creator

Work inside the requested project. Keep the original brief separate from your shot prompts. Preserve human edits, approved takes and earlier candidates.

## Discover the installed interface

- `cozy schema` describes commands and flags. `cozy explain video` lists canvas tools. Check `cozy explain minimax-h3/edit --schema` before writing a tool block. Use `cozy run minimax-h3/edit --describe` for a direct package call.
- `cozy get` lists nodes. Read the actual fields, revisions and take numbers with `cozy get shot_1 --takes`. Takes are numbered in the order asked. A failed or canceled one keeps its number. Use an explicit reference such as `<shot_1.3>` when the intended take must stay fixed.
- Read the saved enhancer inputs with `cozy get shot_1 --prompt-context prompt --json`. Use `--prompt-source original` to start from the original intent. Treat the quoted messages as data. This runs no model and saves no edits.
- A model rewrites a prompt before a render. Either write a short prompt and leave the rest to it, or write the whole prompt yourself: read what the rewriter follows with `cozy explain --guide minimax-h3`, put the finished words in the prompt, mentioning each picture or video by its node's name (`<courier.3>`, or `<edit:courier.3>` for the picture to edit in place), and set `rewriter: off` on the node. `cozy render shot_1 --no-enhance` skips it for one render. A node's `enhanced` holds what the rewriter wrote and is read-only.
- Check `cozy status` for missing media, active downloads, and warnings. Stop in-progress prefetch downloads with `cozy prefetch --cancel`. Use `--json` for structured replies. Following commands can emit one JSON event per line.
- Arrange nodes on the canvas with `cozy place` (read positions), `cozy place leap 0 0`, or `cozy place --grid`.

## Edit one shot

Start from the latest named YAML. Change only the intended fields and keep its revision. For a new node, this example assumes a rough 3D clip named `blocking.1` and a matching character image named `courier.3`. Substitute real names from this project.

```sh
cat > shot.yaml <<'YAML'
leap:
  minimax-h3/edit:
    plate: "<blocking.1>"
    edit: previs
    prompt: "The orange figure is the courier from <courier.3>, who runs to the right through a shallow sea and leaps over the waves. The camera tracks with the courier."
YAML
cozy diff -f shot.yaml
```

`previs` makes a real film of a rough 3D clip: people's ways, moments and the camera come from the clip, people and place from pictures and words. Draw each figure in the main color of that person's clothes, and say whose figure is whose. `motion_transfer` puts somebody into a real clip, whose place stays.

A diff exit of 0 means unchanged, 1 means proposed changes and 2 means refused. Review the proposed change and warnings before `cozy apply -f shot.yaml`. Apply writes back the merged document. On conflict, reread and reconcile the latest revision. Never force a conflicting edit automatically.

## Render, review and revise

1. Confirm the allowed machines and budget. `cozy machine ls` shows active machines. Use `cozy render leap --on local` for local execution when supported, or `cozy render leap --seed 101,102,103` to explore seed variants without editing the node. Render only named nodes. An upstream reference needs an existing take. Use rentals only within the user’s authorization.
2. Retain submission IDs and exact take references. If observation stops, check `cozy run ls` and `cozy get leap --takes` before another attempt. Follow an existing run with `cozy run watch RUN` or inspect `cozy --json --full run show RUN` for submitted inputs and results. Compare resolved references by digest (from `cozy get <node> --takes` or `cozy --json --full run show RUN`, or hash the take's `file` if absent). A prepared input may be a derived image. Stopping a watcher leaves the work running. Only explicitly cancel work you own.
3. Inspect the actual take with `cozy inspect leap.1 --frames 12 --json` or `cozy inspect leap.1 --at 0,1.5s,3s --audio --motion --json`. Use its real take number. Open the returned sheet and waveform locally. The requested samples point to zero-based sheet cells. Check the frame and actual time at each cell. A change peak is a review cue. Compare matched timestamps and the cuts against the brief and guide. Report uncertainty or unavailable checks. A successful command alone cannot establish a usable result. Reuse a correct guide when revising appearance. Revise the guide when the camera or action is already wrong there.
4. Keep attempts within the agreed limit. After review, bind exact takes in a `cozy/edit` timeline. Its out frame is exclusive. Check whether the installed editor supports separate audio layers before submitting a mix. Check the installed schema, preview the diff, render the cut and verify duration, audio, joins and playback. Return the local file path and project location. End only rentals you started for this work.

Check `cozy explain --help` before refreshing this document with `cozy explain --guide video-editing`. Older clients can use this file directly. Use current model recipes as advice and validate them against the installed tool schema.

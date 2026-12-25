# Review a character swap shot by shot

This native Rust example runs from a Cozy project. Give it an edited video and one to four assignments. It writes a JSON proposal. It never starts H3, modifies the video or changes a Character. You only need the existing Cozy CLI, Rust, FFmpeg and FFprobe. Use an existing machine with Qwen4 available. The source file can stay on the workstation.

From the repository, build the example. Then run it in a scratch project so that the vision calls and sampled frame uploads belong to that project.

```sh
cargo build --locked -p shot-planner
planner="$PWD/target/debug/shot-planner"
cd /path/to/scratch-project
"$planner" /path/to/edit.mp4 --on my-gpu \
  --replace 'man in the teal shirt=Jay' \
  --replace 'woman in the silver jacket=Eve.Winter' > plan.json
```

Add `--cuts-only` to check the intervals without submitting any model calls. The example reads up to 60 seconds and 3,600 frames, with at most twelve shots. It uses the existing `strassen-media` detector on low-resolution pictures, then picks three frames per shot at approximately 15%, 50% and 85%. Short shots may have fewer distinct frames. Frame indices start at zero and the end is exclusive. Seconds follow the source timestamps. One shot can require several H3 calls. These boundaries are editorial suggestions, not H3 render windows.

Each shot costs one `_/qwen4/ask` request on the selected machine. The VLM sees the ordered sampled frames and original performer cues. It does not choose replacement identities. The example preserves the supplied mapping, retains only visible roles in the proposed edit instruction and suppresses that instruction when the report is ambiguous or two matches share the same cue. The instruction omits the video itself. If approved, use the selected shot as the source in H3 Edit with Character Swap.

Check every `replace`, `review` and `keep_source` proposal against the original clip. A performer can enter and leave between samples. A single view cannot establish identity through an occlusion. Cuts, fades and camera flashes can also confuse the detector. No unattended rendering or automatic shot skipping is justified by this report.

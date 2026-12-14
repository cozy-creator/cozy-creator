# Editable motion guide · Salt Flat

[Tracker xs-239](https://github.com/cozy-creator/tracker/blob/master/tracker/cross-cutting/xs-239-blender-blocking.md) explores blocking an original shot in stock Blender. The editable scene and a silent reference movie travel separately. Only the movie needs to reach the inference worker.

The [shot](shot.json) uses zero-based presentation frame numbers and half-open intervals. At 24 fps the gold-spotted ray crosses behind the pillar during [72, 96). The courier takes off at 168 and touches down at 252. The second revision moves the landing to 258. The output is 360 frames at 672 × 384, matching the aspect of a 1344 × 768 delivery. The 15-second reference excludes model-specific tail frames.

The camera tracks in meters. The orthographic projection makes it easy to compare motion without perspective changing the actor's size. Preserve the first scene and its rendered guide when revising.

## Run the example

Use a disposable CPU worker with Blender **4.5.17 LTS**, Python 3.11 or later, FFmpeg with libx264 and FFprobe. Set `BLENDER` to an absolute executable path if the binary is outside PATH. Each command expects a fresh output directory and writes a JSON receipt. Run from the repository root.

```sh
pilot=examples/blender-blocking/pilot.py
python3 -I "$pilot" author out/first
python3 -I "$pilot" render out/base --source out/first/guide.blend
python3 -I "$pilot" plan out/diff --source out/first/guide.blend
python3 -m json.tool out/diff/changes.json
hash=$(python3 -c 'import json;print(json.load(open("out/diff/receipt.json"))["source_sha256"])')
python3 -I "$pilot" revise out/second --source out/first/guide.blend --expected-sha256 "$hash"
python3 -I "$pilot" render out/later --source out/second/guide.blend
python3 -I "$pilot" render out/preview --source out/second/guide.blend --start 168 --end 264
```

Open either `guide.blend` in stock Blender to inspect or edit the objects. The procedural builder creates meshes, a camera and keyed transforms without add-ons or embedded scripts. Save artist changes into another file and point `plan` at that file. The generated shot has a fixed frame rate, dimensions and action markers. The one supported revision retimes the jump's vertical curve and water impact by six frames. A plan reports the touched channels, original digest and affected range. A changed source requires a fresh plan. For an arbitrary change use the regular Blender editor.

The Blender process opens a copy under a private working directory, receives an explicit environment and runs in offline mode with automatic scripts disabled. Only the packaged scripts are invoked. The launcher bounds source size, frame count, resolution and process time. Linked scenes, external textures, script-dependent animation and unsupported rigs fail preflight. This trusted example **requires a worker isolated from secrets and unrelated files**. Blender's offline and script settings cannot confine untrusted files. There is no service endpoint that accepts scripts or scene uploads.

`render` runs Cycles on CPU with three samples and a specular reflection. It checks each source frame, encodes silent BT.709 H.264 and verifies the decoded count, frame rate, dimensions, duration and zero-based presentation start. A preview covers `[start,end)`, so `[168,264)` corresponds to Blender frames 169 through 264. `key-*.png` uses original zero-based frame indices. The `motion.json` sidecar contains full-scene projected anchors, camera matrices and the height of each sole. An anchor can be occluded. The numbers describe the guide and provide no proof that an inference engine saw or followed it.

## Use the guide in an existing Cozy project

The import uses the public asset format. On the controller, create a new video node using an absolute path to the copied MP4. Inspect the diff and use the actual take identity returned by the project. Leave the `.blend` and the measurement sidecar on the authoring side.

```yaml
blocking:
  kind: video
  description: "The gold-spotted manta disappears behind a pillar, then the courier leaps over the other ray."
  takes:
    - file: /absolute/path/to/out/base/guide.mp4
```

```sh
cozy diff -f blocking.yaml
cozy apply -f blocking.yaml
cozy get blocking --takes
```

## Regression

```sh
bash e2e/cli/blender-blocking.sh /path/to/fresh/results
```

The optional cell uses the installed Blender. It checks the frame mapping, artist camera round trip, missing-texture refusal, stale input refusal and actual 96-frame previews before and after revision. It evaluates both soles throughout the jump. Merely moving the marker fails. Keep the private result directory for its receipts and two editable scenes.

This standalone pilot does not connect to Calcifer job control, project retention or encrypted staging. Those integration and automated RC checks remain separate from the example.

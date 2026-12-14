# Editable motion guide · Salt Flat

[Tracker xs-239](https://github.com/cozy-creator/tracker/blob/master/tracker/cross-cutting/xs-239-blender-blocking.md) explores blocking an original shot in stock Blender. The editable scene and a silent reference movie travel separately. Only the movie needs to reach the inference worker.

Choose `--preset minute` for a continuous one-minute 3D set, `--preset orbit` for two views of one jump, or `--preset flat` (the default) for the earlier orthographic timing exercise. All use zero-based presentation frames at 24 fps.

The [flat shot](shot.json) uses zero-based presentation frame numbers and half-open intervals. At 24 fps the gold-spotted ray crosses behind the pillar during [72, 96). The courier takes off at 168 and touches down at 252. The second revision moves the landing to 258. The output is 360 frames at 672 × 384, matching the aspect of a 1344 × 768 delivery. The 15-second reference excludes model-specific tail frames.

The camera tracks in meters. The orthographic projection makes it easy to compare motion without perspective changing the actor's size. Preserve the first scene and its rendered guide when revising.

## Worker requirements

Use a disposable CPU worker with Blender **4.5.17 LTS**, Python 3.11 or later, FFmpeg with libx264 and FFprobe. Set `BLENDER` to an absolute executable path if the binary is outside PATH. Each command expects a fresh output directory and writes a JSON receipt. Run from the repository root.

## Block a minute with perspective cameras

```sh
pilot=examples/blender-blocking/pilot.py
python3 -I "$pilot" author out/minute --preset minute
scene=out/minute/guide.blend
python3 -I "$pilot" export out/model --source "$scene" --preset minute
python3 -I "$pilot" render out/jump --source "$scene" --preset minute --start 156 --end 276
python3 -I "$pilot" render out/film --source "$scene" --preset minute
```

The [choreography](choreography.py) and [camera edit](minute.py) share one world across all 1,440 frames. The courier has a keyed pelvis and two-link legs. Planted feet stay fixed in world space while the pelvis advances. The figure uses matte geometry on a one-meter grid. Each manta has a separate curved flight path with articulated wings and a moving tail. The camera cuts at 0, 96, 390, 524, 614, 682, 777, 964, 1070, 1222, 1272 and 1350 are bound to named Blender timeline markers. Camera changes do not reset the actor clocks.

| Zero-based frames | Staging |
|---|---|
| 0–275 | Track a sprint. One continuous orbit covers the leap over the low ray, leaving the deck on 168 and touching it again on 252. |
| 276–587 | Follow the turn into a curved run. The courier ducks as the coral ray passes at 483. |
| 588–851 | Slow to a crouch, rise and signal. An overhead camera reveals the opposing flight paths. |
| 852–1072 | Accelerate and vault between the rays from 936 to 1020. The 964 cut changes the view during flight. |
| 1073–1439 | Run to the gate, look up and hold as the camera cranes out and the rays climb. |

Both airborne pelvis paths follow `height = 0.862 + 0.5 × 9.81 × duration² × u × (1 − u)` in meters. The two leaps span 1.20 and 1.12 physical seconds respectively, each expanded into 84 presentation intervals. This is keyframed choreography with analytic motion. It is not a rigid-body simulation. The rays follow authored splines. The landing frames denote first simultaneous sole contact. The heading, raised arm and gate cues are editorial beats.

`export` produces the editable scene's independent browser copy `guide.glb` with baked motion, and `motion.json` with the active camera per frame. Keep the Blender file for revisions. Use `samples[i].camera_id` to select the camera and `camera_by_id[id].vertical_fov_deg` to set the field of view. Camera matrices are row-major Blender transforms. The actor origins in `world` are the pelvis and the two ray roots. Map Blender coordinates `(x,y,z)` to `(x,z,-y)` in the Y-up GLB. At 24 fps the last keyed pose is 1439/24 s. Hold it to the exclusive end. A GLB viewer needs to apply the camera choice itself.

## Compare angles on one jump

```sh
pilot=examples/blender-blocking/pilot.py
python3 -I "$pilot" author out/orbit --preset orbit
scene=out/orbit/guide.blend
for view in A B; do
  python3 -I "$pilot" render "out/view-$view" --source "$scene" --preset orbit --view "$view" --start 156 --end 276
done
python3 -I "$pilot" export out/web --source "$scene" --preset orbit
```

These two 120-frame views come from one scene. Camera A follows the courier from behind through a low orbit and reveals the touchdown from the front. Camera B stays elevated and still. The full 15-second version uses A. The later minute refines the planted feet, ray paths and set, so compare the pair from the same orbit source when isolating camera changes.

## Leave the gait to the video model

Use `standin` on a copy of either perspective scene above. It replaces **all** descendants of the courier with a tapered orange body and a dark sphere offset toward the direction of travel. Save any custom props outside that hierarchy first. The animated root, rays, set, lights and cameras remain in place. The marker shows position, scale, facing and ground contact. It leaves out limbs, walking cycles, gestures, facial features and clothing.

```sh
pilot=examples/blender-blocking/pilot.py
python3 -I "$pilot" standin out/marker --preset orbit --source out/orbit/guide.blend
python3 -I "$pilot" render out/marker-A --preset orbit --view A --source out/marker/guide.blend --start 156 --end 276
python3 -I "$pilot" standin out/marker-minute --preset minute --source out/minute/guide.blend
python3 -I "$pilot" render out/marker-film --preset minute --source out/marker-minute/guide.blend
python3 -I "$pilot" export out/marker-model --preset minute --source out/marker-minute/guide.blend
```

The crown sits 0.847 m above the original pelvis, roughly 1.71 m above the deck when upright. The bottom follows the two ballistic arcs during flight. Otherwise it stays on the deck as the top follows the original rise and crouch. The motion sidecar uses `courier_variant: "standin"` and a single `base_z` height in meters in place of `sole_z`. The first takeoff and landing occur at offsets 12 and 96 in the five-second camera A clip. The original event markers remain even for gestures the marker cannot perform.

To compare the two guides in inference, fix the source scene, camera, range, prompt, seed, model and settings. Check the output against the same jump, contact and occlusion times. The simpler input is a hypothesis about gait quality.

## Revise the orthographic timing exercise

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

The additional perspective cell exercises both camera views, a 96-frame excerpt from the minute, and the two GLB exports. Its independent mesh and contact checks apply to the authored fixture.

```sh
bash e2e/cli/blender-orbit.sh /path/to/another/fresh/results
```

The stand-in cell reuses those two authored scenes. It checks all 1,800 camera and actor samples, marker heights, two-mesh topology, source digests, refusal of a repeat conversion and a real 120-frame render.

```sh
bash e2e/cli/blender-standin.sh /path/to/another/fresh/results /path/to/new/marker/results
```

The [geometric audit](audit_minute.py) samples integer frames. It checks leg lengths, planted ankle movement, sole height, wing clearance, close actor pairs for triangle overlap, and whether a post hides the pelvis. It cannot establish continuous collision freedom between samples, style quality or model adherence.

This standalone pilot does not connect to Calcifer job control, project retention or encrypted staging. Those integration and automated RC checks remain separate from the example.

# Subject stabilization

Given positions of one chosen point over a shot, return camera translations over time. For example, an editor can run a tracker once, smooth the resulting path, then apply the curve to the original shot and its matte. There is no video encoder, face tracker or model call in the workflow.

## Input and output

Supply one JSON file named `track` with dimensions in square display pixels. Positions use the top left as origin, with positive x to the right and positive y down. Give each frame its original, strictly increasing presentation time in integer microseconds, in the same timeline used by the compositor. Include a null point when the tracker loses the subject. Set `cut` on the first frame of a new shot or subject.

```json
{
  "width": 1280, "height": 720,
  "samples": [
    {"pts_us": 0, "point": [210, 310]},
    {"pts_us": 50000, "point": [235, 300]},
    {"pts_us": 100000, "point": [230, 310]},
    {"pts_us": 150000, "point": null},
    {"pts_us": 210000, "point": [600, 200], "cut": true}
  ]
}
```

The example can also be called as a Rust library through `subject_stabilize::stabilize`, or as a native JSON filter. To try the native filter, save the input above as `track.json` and run from the repository root.

```sh
cargo run --quiet --locked -p subject-stabilize -- '{"radius_ms":100,"strength":1}' < track.json > curve.json
```

The workflow accepts the same settings as JSON parameters. For a host that only exposes the Cozy workflow imports, build a component without WASI imports. The following uses the external `wasm-tools` component encoder.

```sh
cargo build --locked -p subject-stabilize --lib --target wasm32-unknown-unknown
wasm-tools component new target/wasm32-unknown-unknown/debug/subject_stabilize.wasm -o stabilize.wasm
cozy workflow run stabilize.wasm --input track=track.json --param radius_ms=100 --param strength=1 --on "$MACHINE" --json --full |
  jq 'select(.type == "workflow.done") | .state.result | fromjson' > curve.json
```

The workflow returns JSON in its final state. A consumer adds `dx` and `dy` to the **original** layer position at each `pts_us`. These are absolute offsets. Do not accumulate them. Keep scale 1 and use the original frame and audio timestamps. In the example the second frame moves by (−7.5, 5) pixels. Missing data produces an unshifted, untracked sample. Never interpolate across `reset`.

The returned `bounds` include the original rectangle and every translated frame. A viewer can pan beyond the old viewport. For an export containing every pixel use a transparent surface sized `right - left` by `bottom - top` and place each frame at `(dx - left, dy - top)`. Allow extra space for downstream filter footprints or codec alignment if needed. A fixed-size export can clip the far edge even if zoom is disabled.

## Smoothing behavior

A triangular time window fits a local straight line through the observed positions. The difference between its center and the measured position is the correction. A constant-velocity pan is unchanged, including at shot boundaries and with unequal frame spacing. The default half-window is 250 ms. A longer radius also damps more intentional subject motion. Strength varies from 0 (identity) to 1 (full correction).

Use a reliable landmark. A single point cannot distinguish body movement from camera motion or estimate rotation or zoom. Mark unreliable observations missing. The fit restarts at missing data, cuts and timestamp gaps at least as long as the radius. It eases to identity next to missing samples. Fewer than three observations in the window produce no correction. To bound work and the size of the returned JSON, split a long sequence into shots before reaching 65,536 samples or four million fitting contributions.

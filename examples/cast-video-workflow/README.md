# Video with a cast

A small Rust caller for published video functions. The same portraits can accompany a shot to edit, a performance to borrow, or a scene imagined from scratch. The caller selects the operation. A plate in the H3 wire format can drive either an edit or a new performance.

| Intent | Requires source | Caller supplies | Expected result |
|---|---|---|---|
| `swap` | yes | original roles and replacements | Keep the source scene and performances |
| `motion` | yes | source roles and a new scene | Transfer the performance using the motion adapter |
| `inspiration` | yes | a new scene | Use the footage as a loose visual example |
| `create` | no | a new scene | Generate from text and the cast alone |

Build a component from the workspace root. This host exposes only the Cozy interface. The Rust wasip2 target also imports system interfaces and the host rejects it. With wasm-tools available, build and run the example with a named performance and two views of the same character.

```sh
rustup target add wasm32-unknown-unknown
cargo build --locked --target wasm32-unknown-unknown -p cast-video-workflow
wasm-tools component new target/wasm32-unknown-unknown/debug/cast_video_workflow.wasm -o cast-video.wasm
cozy workflow run cast-video.wasm \
    --on "$MACHINE" \
    --input source=dance.mp4 --input Mara=head.png --input Coat=coat.png \
    --param intent=motion --param seconds=15 --param seed=2749 \
    --param 'cast=[{"name":"Mara","body":"Coat","appearance":"an adult woman with blonde hair and a navy coat","source_role":"the lead dancer"}]' \
    --param 'action=<Mara> dances on a lantern-lit rooftop in winter.' \
    --param preview=true
```

Preview returns the planned child call. Omit `--param preview=true` to run it. The first image input for each actor has the actor's name. A second view belongs to that same subject. Input names are case sensitive. Provide a separate, distinct source cue for each role in aligned modes. The action can mention actors by name in angle brackets. For creative use without timed motion, omit source roles. For creation, also omit the source clip.

The workflow accepts already chosen pictures and roles, so callers can prepare them manually or through separate packages. The host owns input staging. It does not run character preparation, segmentation, color grading or stabilization. A successful submission does not guarantee that the model followed the assignments. Inspect faces through entrances and crossings, and compare background fidelity separately.

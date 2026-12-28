import assert from "node:assert/strict"
import { existsSync, readFileSync } from "node:fs"
import { registerHooks } from "node:module"
import { dirname, resolve } from "node:path"
import { describe, it } from "node:test"
import { fileURLToPath, pathToFileURL } from "node:url"

import ts from "typescript"

globalThis.document ??= { visibilityState: "visible", addEventListener() {}, removeEventListener() {} }
globalThis.window ??= globalThis.document

registerHooks({
  resolve(specifier, context, nextResolve) {
    if ((specifier.startsWith("./") || specifier.startsWith("../")) && context.parentURL?.startsWith("file:")) {
      const baseDir = dirname(fileURLToPath(context.parentURL))
      for (const candidate of [
        resolve(baseDir, `${specifier}.ts`),
        resolve(baseDir, `${specifier}.tsx`),
        resolve(baseDir, specifier, "index.ts"),
      ]) {
        if (existsSync(candidate)) {
          return { url: pathToFileURL(candidate).href, shortCircuit: true }
        }
      }
    }
    return nextResolve(specifier, context)
  },
  load(url, context, nextLoad) {
    if (url.endsWith(".json")) {
      const source = `export default ${readFileSync(fileURLToPath(url), "utf8")};`
      return { format: "module", source, shortCircuit: true }
    }
    if (url.endsWith(".ts") || url.endsWith(".tsx")) {
      const raw = readFileSync(fileURLToPath(url), "utf8")
      const { outputText } = ts.transpileModule(raw, {
        compilerOptions: {
          module: ts.ModuleKind.ESNext,
          target: ts.ScriptTarget.ES2022,
          jsx: ts.JsxEmit.ReactJSX,
        },
        fileName: fileURLToPath(url),
      })
      return { format: "module", source: outputText, shortCircuit: true }
    }
    return nextLoad(url, context)
  },
})

const {
  addAudioTrackDrop,
  addEditSourceDrop,
  addShotAndClip,
  allShotTakes,
  classifySavedPlan,
  clipsForShot,
  computeLaneLayout,
  digestOf,
  ensurePlanV2,
  findFirstUncoveredGap,
  findSnapFrame,
  initialPlan,
  initialPlanV2,
  isEditShot,
  makeIndependentShot,
  moveKeyframe,
  parseShotFrameRef,
  pinKeyframe,
  planAsV1View,
  rateOf,
  razorSplitAtFrame,
  razorSplitClip,
  removeClip,
  removeKeyframe,
  selectShotTake,
  sourceFrames,
  spanAt,
  splitAt,
  timelineExtentFrames,
  trimClip,
  upgradePlan,
  validPlan,
  validPlanV1,
  validPlanV2,
} = await import("../src/canvas/timeline/videoPlan.ts")
const {
  createDirectorClient,
  directorEditKey,
  directorEndpoint,
} = await import("../src/canvas/timeline/directorClient.ts")
const {
  angleOf,
  baseOf,
  formatFramePoint,
  framePointOf,
  framePointToken,
  rangeOf,
  rawBaseOf,
  splitRolePrefix,
} = await import("../src/canvas/ranges.ts")

const SHA1 = "a".repeat(64)

function makeTake(overrides = {}) {
  return {
    name: "Clip.1",
    takeId: "take-1",
    number: 1,
    file: {
      output: "video",
      path: "/v1/files/clip.mp4",
      sha256: SHA1,
      field: "video",
      fps: 24,
      duration_ms: 5083,
      frames: 122,
      ...overrides,
    },
  }
}

describe("videoPlan: sourceFrames, initialPlan, validPlan, and splitAt", () => {
  it("prefers exact container frame count over rounded duration_ms", () => {
    assert.equal(sourceFrames(makeTake({ frames: 122, duration_ms: 5083, fps: 24 })), 122)
    assert.equal(sourceFrames(makeTake({ frames: undefined, duration_ms: 5083, fps: 24 })), 122)
    assert.equal(sourceFrames(undefined, 5), 120)
  })

  it("preserves exact NTSC fractional rates and canonical sha256 digests", () => {
    const plan = initialPlan(makeTake({ fps: 30000 / 1001, frames: 150 }), 5)
    assert.deepEqual(plan.fps, { num: 30000, den: 1001 })
    assert.equal(plan.frames, 150)
    assert.equal(plan.source?.out, 150)
    assert.equal(plan.source?.sha256, `sha256:${SHA1}`)
    assert.equal(digestOf(makeTake().file), `sha256:${SHA1}`)
    assert.ok(Math.abs(rateOf(plan) - 30000 / 1001) < 1e-9)
    assert.equal(validPlan(plan), true)
  })

  it("rejects overlapping generation spans and invalid source bounds", () => {
    const base = initialPlan(makeTake({ frames: 240 }), 10)
    assert.equal(
      validPlan({
        ...base,
        generate: [
          { id: "a", start: 0, end: 120, cut: true, prompt: "first" },
          { id: "b", start: 100, end: 240, cut: true, prompt: "overlap" },
        ],
      }),
      false,
    )
    assert.equal(
      validPlan({
        ...base,
        source: { ...base.source, at: 20, in: 0, out: 240 },
      }),
      false,
    )
  })

  it("splits gaps up to the next span and toggles cut mode when splitting at a span start", () => {
    const base = initialPlan(makeTake({ frames: 240 }), 10)
    const first = splitAt(base, 120, true)
    assert.equal(first.plan.generate.length, 1)
    assert.deepEqual([first.plan.generate[0].start, first.plan.generate[0].end], [120, 240])

    const earlier = splitAt(first.plan, 24, true)
    assert.equal(earlier.plan.generate.length, 2)
    assert.deepEqual([earlier.plan.generate[0].start, earlier.plan.generate[0].end], [24, 120])

    const toggled = splitAt(earlier.plan, 24, false)
    assert.equal(toggled.plan.generate.length, 2)
    assert.equal(toggled.plan.generate[0].cut, false)
    assert.equal(spanAt(toggled.plan, 24)?.id, toggled.selected)
    assert.equal(spanAt(toggled.plan, 10), undefined)
  })

  it("validates canonical v2 plans and upgrades v1 plans into v2 cleanly", () => {
    const v1 = initialPlan(makeTake({ frames: 240 }), 10)
    const { plan: withSpan } = splitAt(v1, 120, true)
    const v2 = upgradePlan(withSpan)
    assert.equal(v2.version, 2)
    assert.equal(v2.edit_sources?.length, 1)
    assert.equal(v2.shots.length, 1)
    assert.equal(v2.clips.length, 1)
    assert.equal(validPlanV2(v2), true)
    assert.equal(validPlan(v2), true)

    const projected = planAsV1View(v2)
    assert.equal(projected.version, 1)
    assert.equal(projected.generate.length, 1)

    // Guard v2 timelines as read-only for the legacy v1 editor so edits never overwrite v2 data.
    assert.equal(classifySavedPlan(null).kind, "empty")
    assert.equal(classifySavedPlan(withSpan).kind, "editable_v1")
    assert.equal(classifySavedPlan(v2).kind, "readonly_v2")
    assert.equal(classifySavedPlan({ version: 2, fps: { num: 24, den: 1 }, frames: 0, shots: [], clips: [] }).kind, "invalid")

    // `upgradePlan` chunks >362-frame v1 spans (both source-overlapping edits and standalone gens)
    // and sanitizes spaces/punctuation in span IDs so upgraded v2 plans always pass `validPlanV2`.
    const longEditV1 = {
      version: 1,
      fps: { num: 24, den: 1 },
      frames: 720,
      source: { at: 0, in: 0, out: 720, sha256: `sha256:${SHA1}` },
      generate: [{ id: "Shot 1: intro!", start: 0, end: 720, cut: true, prompt: "Swap coat" }],
    }
    const longEditV2 = upgradePlan(longEditV1)
    assert.equal(validPlanV2(longEditV2), true)
    assert.deepEqual(
      longEditV2.shots.map((s) => s.frames),
      [362, 358],
    )
    assert.ok(longEditV2.shots.every((s) => s.edit_mode === "vfx_edit" && s.continue_from == null))

    const longGenV1 = {
      version: 1,
      fps: { num: 24, den: 1 },
      frames: 1440,
      generate: [{ id: "walk: 1m", start: 0, end: 1440, cut: true, prompt: "A minute walk" }],
    }
    const longGenV2 = upgradePlan(longGenV1)
    assert.equal(validPlanV2(longGenV2), true)
    assert.equal(longGenV2.shots.length, 5)
    assert.ok(longGenV2.shots.every((s) => s.frames <= 362))
    assert.equal(longGenV2.shots[0].continue_from, undefined)
    for (let i = 1; i < longGenV2.shots.length; i += 1) {
      assert.equal(longGenV2.shots[i].continue_from?.shot_id, longGenV2.shots[i - 1].id)
    }

    // `planAsV1View` emits unique span IDs even when a single shot has 2 V1 clips.
    const splitV2 = {
      version: 2,
      fps: { num: 24, den: 1 },
      frames: 240,
      shots: [{ id: "master", frames: 240, prompt: "Wide shot" }],
      clips: [
        { id: "c1", shot_id: "master", track: "V1", at: 0, in: 0, out: 120 },
        { id: "c2", shot_id: "master", track: "V1", at: 120, in: 120, out: 240 },
      ],
    }
    const splitProjected = planAsV1View(splitV2)
    assert.equal(validPlanV1(splitProjected), true)
    assert.notEqual(splitProjected.generate[0].id, splitProjected.generate[1].id)

    // Rejects >362 frames and overlapping V2 clips
    assert.equal(
      validPlanV2({
        version: 2,
        fps: { num: 24, den: 1 },
        frames: 480,
        shots: [{ id: "s1", frames: 363, prompt: "too long" }],
        clips: [],
      }),
      false,
    )
    assert.equal(
      validPlanV2({
        version: 2,
        fps: { num: 24, den: 1 },
        frames: 240,
        shots: [{ id: "b1", frames: 120, prompt: "B1" }],
        clips: [
          { id: "c1", shot_id: "b1", track: "V2", at: 0, in: 0, out: 120 },
          { id: "c2", shot_id: "b1", track: "V2", at: 60, in: 0, out: 120 },
        ],
      }),
      false,
    )
  })
})

describe("cl-1847: Razor linked slices, Make independent shot, cr-757 keyframes, lane layout & <segN:t> parsing", () => {
  it("rejects unsupported future timeline versions non-destructively while upgrading v1 cleanly", () => {
    assert.deepEqual(ensurePlanV2({ version: 99, fps: { num: 24, den: 1 }, frames: 240 }), { invalid: true })

    const v1 = initialPlan(makeTake({ frames: 240 }), 10)
    const { plan: withSpan } = splitAt(v1, 120, true)
    const res = ensurePlanV2(withSpan)
    assert.equal(res.invalid, false)
    assert.equal(res.migratedFromV1, true)
    assert.equal(res.plan.version, 2)
    assert.equal(res.plan.shots.length, 1)
  })

  it("Razor splits a Shot into linked slices sharing shot_id, and Make independent shot clones & remaps keyframes", () => {
    const empty = initialPlanV2(undefined, 20)
    const { plan: p1, shotId, clipId } = addShotAndClip(empty, {
      at: 0,
      frames: 360, // 15s @ 24fps
      label: "Shot A",
      prompt: "Tracking shot through rain",
      keyframes: [
        { image: "<HeroStart>", at_s: 0.0 },
        { image: "<MidPose>", at_s: 6.0 },
        { image: "<EndPose>", at_s: 12.5 },
      ],
    })

    // Razor split at 10.0s (frame 240)
    const split = razorSplitClip(p1, clipId, 240)
    assert.ok(split)
    const slices = clipsForShot(split.plan, shotId)
    assert.equal(slices.length, 2)
    assert.equal(slices[0].shot_id, shotId)
    assert.equal(slices[1].shot_id, shotId)
    assert.deepEqual([slices[0].in, slices[0].out], [0, 240])
    assert.deepEqual([slices[1].in, slices[1].out], [240, 360])
    assert.equal(split.plan.shots.length, 1, "Razor split must not duplicate Shot or trigger re-render")

    // razorSplitAtFrame splits whichever clip covers the playhead
    const splitAgain = razorSplitAtFrame(split.plan, 120)
    assert.ok(splitAgain)
    assert.equal(clipsForShot(splitAgain.plan, shotId).length, 3)

    // Make independent shot on slice 2 ([240, 360) -> 5.0s) remaps only keyframes in [10.0s, 15.0s] shifted by -10.0s
    const detached = makeIndependentShot(split.plan, split.rightClipId)
    assert.ok(detached)
    assert.notEqual(detached.newShotId, shotId)
    const origShot = detached.plan.shots.find((s) => s.id === shotId)
    const newShot = detached.plan.shots.find((s) => s.id === detached.newShotId)
    assert.ok(origShot && newShot)
    assert.notEqual(newShot.color, origShot.color)
    assert.equal(newShot.frames, 120)
    assert.deepEqual(newShot.keyframes, [{ image: "<EndPose>", at_s: 2.5 }])
    // Original sibling slice stays bound to original Shot with all 3 original keyframes intact
    assert.equal(origShot.keyframes?.length, 3)
    assert.equal(clipsForShot(detached.plan, shotId).length, 1)
    assert.equal(clipsForShot(detached.plan, detached.newShotId).length, 1)
  })

  it("enforces cr-757 keyframe pinning invariants (<= 16 cap, distinct frames, continuation at_s > 0, safe sliding)", () => {
    const base = initialPlanV2(undefined, 15)
    const { plan: p1, shotId } = addShotAndClip(base, { at: 0, frames: 240, prompt: "Shot 1" })

    const r1 = pinKeyframe(p1, shotId, { image: "<Start>", at_s: 0 })
    assert.equal(r1.ok, true)
    // Duplicate quantized frame rejected (0.01s rounds to frame 0 at 24fps)
    const dup = pinKeyframe(r1.plan, shotId, { image: "<Dup>", at_s: 0.01 })
    assert.equal(dup.ok, false)

    // Fill to 16 keyframes cleanly, then reject #17
    let cur = r1.plan
    for (let i = 1; i < 16; i++) {
      const next = pinKeyframe(cur, shotId, { image: `<KF${i}>`, at_s: i * 0.5 })
      assert.equal(next.ok, true)
      cur = next.plan
    }
    const overCap = pinKeyframe(cur, shotId, { image: "<KF17>", at_s: 9.0 })
    assert.equal(overCap.ok, false)

    // Sliding keyframe avoids colliding with an occupied frame
    const moved = moveKeyframe(r1.plan, shotId, 0, 2.5)
    assert.equal(moved.ok, true)
    assert.equal(moved.at_s, 2.5)
    const removed = removeKeyframe(moved.plan, shotId, 0)
    assert.equal(removed.shots[0].keyframes, undefined)

    // Continuation shot forbids pinning keyframe at frame 0 (at_s == 0.0)
    const { plan: p2, shotId: contId } = addShotAndClip(p1, {
      at: 240,
      frames: 120,
      prompt: "Shot 2",
      continueFrom: { shot_id: shotId, carried_frames: 22 },
    })
    assert.equal(pinKeyframe(p2, contId, { image: "<Zero>", at_s: 0 }).ok, false)
    assert.equal(pinKeyframe(p2, contId, { image: "<Later>", at_s: 1.0 }).ok, true)
  })

  it("computes multi-track 1:1 lane layout with fixed 44px arc lane and auto-revealed V2/Edit/Audio tracks", () => {
    const empty = initialPlanV2(undefined, 15)
    const idleLayout = computeLaneLayout(empty)
    assert.equal(idleLayout.byId.ruler.height, 30)
    assert.equal(idleLayout.byId.arcs.height, 44)
    assert.equal(idleLayout.byId.V2.visible, false)
    assert.equal(idleLayout.byId.V2.height, 0)
    assert.equal(idleLayout.byId.V1.visible, true)
    assert.equal(idleLayout.byId.V1.height, 76)
    assert.equal(idleLayout.byId.edit_source.visible, false)
    assert.equal(idleLayout.byId.audio.visible, false)

    // Lifting a clip toward V2 reveals V2 without altering the 44px arc lane
    const liftingLayout = computeLaneLayout(empty, { draggingToV2: true })
    assert.equal(liftingLayout.byId.arcs.height, 44)
    assert.equal(liftingLayout.byId.V2.visible, true)
    assert.equal(liftingLayout.byId.V2.height, 48)

    // Full multi-track plan shows all 4 media tracks in strict top-to-bottom order
    const full = {
      ...empty,
      shots: [{ id: "seg1", frames: 120, prompt: "A" }],
      clips: [
        { id: "c1", shot_id: "seg1", track: "V1", at: 0, in: 0, out: 120 },
        { id: "c2", shot_id: "seg1", track: "V2", at: 24, in: 0, out: 60 },
      ],
      edit_sources: [{ id: "es1", at: 0, in: 0, out: 120, sha256: `sha256:${SHA1}` }],
      audio_tracks: [{ id: "au1", at: 0, in_s: 0, out_s: 10, sha256: `sha256:${SHA1}` }],
    }
    const fullLayout = computeLaneLayout(full)
    assert.equal(fullLayout.byId.V2.y, 74)
    assert.equal(fullLayout.byId.V1.y, 122)
    assert.equal(fullLayout.byId.edit_source.y, 198)
    assert.equal(fullLayout.byId.audio.y, 250)
    assert.equal(fullLayout.totalHeight, 296)

    // Snap helper snaps within 8px radius and stays raw outside
    assert.deepEqual(findSnapFrame(119, 4, [120], 8), { frame: 120, snapped: true })
    assert.deepEqual(findSnapFrame(110, 4, [120], 8), { frame: 110, snapped: false })
  })

  it("parses <segN:t> and <Video:t> single-frame selectors without breaking ranges, angles, or role prefixes", () => {
    assert.deepEqual(framePointOf("seg1:7.2s"), {
      base: "seg1",
      selector: { by: "seconds", at_s: 7.2 },
      rawSelector: "7.2s",
    })
    assert.deepEqual(framePointOf("seg1:172"), {
      base: "seg1",
      selector: { by: "frame", frame: 172 },
      rawSelector: "172",
    })
    assert.deepEqual(framePointOf("seg1:last"), {
      base: "seg1",
      selector: { by: "last" },
      rawSelector: "last",
    })
    assert.deepEqual(framePointOf("Video1.2:4.5s"), {
      base: "Video1.2",
      selector: { by: "seconds", at_s: 4.5 },
      rawSelector: "4.5s",
    })
    assert.equal(formatFramePoint({ by: "seconds", at_s: 7.2 }), "0:07.2")
    assert.equal(framePointToken("seg1", { by: "seconds", at_s: 7.2 }), "seg1:7.2s")
    assert.equal(rawBaseOf("seg1:7.2s"), "seg1")

    // Must not confuse single-frame selectors with slot prefixes, frame ranges, or orbit angles
    assert.deepEqual(splitRolePrefix("seg1:7.2s"), { role: { kind: "reference" }, rest: "seg1:7.2s" })
    assert.deepEqual(splitRolePrefix("edit:Video1"), { role: { kind: "edit" }, rest: "Video1" })
    assert.deepEqual(splitRolePrefix("first-frame:Hero"), {
      role: { kind: "slot", raw: "first-frame", key: "first_frame" },
      rest: "Hero",
    })
    assert.equal(framePointOf("Video1:48-120"), null)
    assert.ok(rangeOf("Video1:48-120"))
    assert.equal(framePointOf("orbit:90deg"), null)
    assert.ok(angleOf("orbit:90deg"))

    // Rust timeline.rs parity: reject all-digit bases (16:9, 3:00, 0:07), leading-zero frames, and URLs
    assert.equal(framePointOf("16:9"), null)
    assert.equal(framePointOf("3:00"), null)
    assert.equal(framePointOf("0:07"), null)
    assert.equal(framePointOf("123.1:5s"), null)
    assert.equal(framePointOf("seg1:07"), null)
    assert.equal(framePointOf("seg1:00"), null)
    assert.equal(framePointOf("https://example.com:8080"), null)
    assert.deepEqual(framePointOf("seg1:0"), {
      base: "seg1",
      selector: { by: "frame", frame: 0 },
      rawSelector: "0",
    })

    // Rust timeline.rs parity: `<first-frame:last>` and `<last-frame:last>` are known media slot prefixes
    assert.deepEqual(splitRolePrefix("first-frame:last"), {
      role: { kind: "slot", raw: "first-frame", key: "first_frame" },
      rest: "last",
    })
    assert.deepEqual(splitRolePrefix("last-frame:last"), {
      role: { kind: "slot", raw: "last-frame", key: "last_frame" },
      rest: "last",
    })
    assert.equal(framePointOf("first-frame:last"), null)
    assert.equal(framePointOf("last-frame:last"), null)

    // Role-prefixed shot frame mentions parse cleanly and resolve against plan.shots
    assert.deepEqual(framePointOf("first-frame:seg1:7.2s"), {
      base: "first-frame:seg1",
      selector: { by: "seconds", at_s: 7.2 },
      rawSelector: "7.2s",
    })
    assert.equal(baseOf("first-frame:seg1:7.2s"), "seg1")
    const { plan: pRole } = addShotAndClip(initialPlanV2(), { frames: 240, prompt: "A" })
    const parsedRole = parseShotFrameRef(pRole, "<first-frame:seg1:7.2s>")
    assert.ok(parsedRole)
    assert.equal(parsedRole.shot.id, "seg1")
    assert.deepEqual(parsedRole.selector, { by: "seconds", at_s: 7.2 })
  })

  it("maintains tight plan.frames on brand-new video happy path (no uncovered [120, 360) gap) and detects real gaps", () => {
    const empty = initialPlanV2()
    assert.equal(empty.frames, 0)
    assert.equal(empty.shots.length, 0)
    assert.equal(findFirstUncoveredGap(empty), null)

    const { plan: one, clipId: c1 } = addShotAndClip(empty, { frames: 120, prompt: "Opening shot" })
    assert.equal(one.frames, 120)
    assert.equal(validPlanV2(one), true)
    assert.equal(findFirstUncoveredGap(one), null)

    const { plan: two, clipId: c2 } = addShotAndClip(one, { frames: 120, prompt: "Second shot" })
    assert.equal(two.frames, 240)
    assert.equal(findFirstUncoveredGap(two), null)

    // Removing trailing clip shrinks plan.frames back to 120; removing last clip returns frames: 0
    const backToOne = removeClip(two, c2)
    assert.equal(backToOne.frames, 120)
    assert.equal(findFirstUncoveredGap(backToOne), null)
    const backToEmpty = removeClip(backToOne, c1)
    assert.equal(backToEmpty.frames, 0)
    assert.equal(backToEmpty.shots.length, 0)

    // Interior gap is detected
    const gapped = {
      ...two,
      clips: [
        { id: "c1", shot_id: "seg1", track: "V1", at: 0, in: 0, out: 120 },
        { id: "c2", shot_id: "seg2", track: "V1", at: 180, in: 0, out: 120 },
      ],
      frames: 300,
    }
    assert.deepEqual(findFirstUncoveredGap(gapped), [120, 180])
  })

  it("lists both active take and take_history (deduplicated) and switches takes losslessly", () => {
    const t1 = { take_id: "t1", video_sha256: `sha256:${"1".repeat(64)}`, model_frames: 122, input_digest: `sha256:${SHA1}` }
    const t2 = { take_id: "t2", video_sha256: `sha256:${"2".repeat(64)}`, model_frames: 122, input_digest: `sha256:${SHA1}` }
    const t3 = { take_id: "t3", video_sha256: `sha256:${"3".repeat(64)}`, model_frames: 122, input_digest: `sha256:${SHA1}` }

    const { plan: base, shotId } = addShotAndClip(initialPlanV2(), { frames: 120, prompt: "Hero" })
    const twoTakePlan = {
      ...base,
      shots: [{ ...base.shots[0], take: t2, take_history: [t1] }],
    }
    assert.deepEqual(
      allShotTakes(twoTakePlan.shots[0]).map((t) => t.take_id),
      ["t2", "t1"],
    )

    // Lossless switch T2 -> T1 -> T2
    const switchedTo1 = selectShotTake(twoTakePlan, shotId, "t1")
    assert.equal(switchedTo1.shots[0].take?.take_id, "t1")
    assert.deepEqual(
      switchedTo1.shots[0].take_history?.map((t) => t.take_id),
      ["t2"],
    )
    const switchedBackTo2 = selectShotTake(switchedTo1, shotId, "t2")
    assert.equal(switchedBackTo2.shots[0].take?.take_id, "t2")
    assert.deepEqual(
      switchedBackTo2.shots[0].take_history?.map((t) => t.take_id),
      ["t1"],
    )

    // 3-take shot deduplicates if active take was also repeated in history
    const threeTakeShot = { ...base.shots[0], take: t3, take_history: [t1, t2, t3] }
    assert.deepEqual(
      allShotTakes(threeTakeShot).map((t) => t.take_id),
      ["t3", "t2", "t1"],
    )
  })

  it("enforces Calcifer Timeline::validate_detailed() invariants on removeClip, makeIndependentShot, trimClip & media drops", () => {
    // 1. removeClip cleans dangling ShotFrame, Mention, keyframe, prompt mention, and continue_from refs
    const s1 = addShotAndClip(initialPlanV2(), { frames: 120, prompt: "Shot 1" })
    const s2 = addShotAndClip(s1.plan, {
      frames: 120,
      prompt: "Match <first-frame:seg1:2.0s> and <seg1:last> lighting",
      continueFrom: { shot_id: "seg1", carried_frames: 22 },
      refs: [
        { kind: "shot_frame", shot_id: "seg1", selector: { by: "last" } },
        { kind: "mention", mention: "<first-frame:seg1:1.0s>" },
        { kind: "mention", mention: "<Hero>" },
      ],
      keyframes: [
        { image: "<seg1:2.0s>", at_s: 1.0 },
        { image: "<Hero>", at_s: 2.0 },
      ],
    })
    const afterDelete = removeClip(s2.plan, s1.clipId)
    assert.equal(afterDelete.shots.length, 1)
    assert.equal(afterDelete.shots[0].continue_from, null)
    assert.deepEqual(afterDelete.shots[0].refs, [{ kind: "mention", mention: "<Hero>" }])
    assert.deepEqual(afterDelete.shots[0].keyframes, [{ image: "<Hero>", at_s: 2.0 }])
    assert.equal(afterDelete.shots[0].prompt, "Match and lighting")

    // 2. makeIndependentShot clamps shifted keyframes strictly < sliceFrames and drops edit_mode
    const kfEndPlan = addShotAndClip(initialPlanV2(), {
      frames: 240,
      prompt: "Long shot",
      keyframes: [{ image: "<AtBoundary>", at_s: 10.0 }], // right on sliceOutS of [120, 240)
    })
    const split = razorSplitClip(kfEndPlan.plan, kfEndPlan.clipId, 120)
    assert.ok(split)
    // Simulate a legacy edit_mode field on parent to verify makeIndependentShot never copies it
    const withStaleEditMode = {
      ...split.plan,
      shots: split.plan.shots.map((s) => ({ ...s, edit_mode: "vfx_edit" })),
    }
    const detached = makeIndependentShot(withStaleEditMode, split.rightClipId)
    assert.ok(detached)
    const detachedShot = detached.plan.shots.find((s) => s.id === detached.newShotId)
    assert.ok(detachedShot)
    assert.equal(detachedShot.edit_mode, undefined)
    assert.equal(detachedShot.keyframes?.length, 1)
    assert.ok(
      Math.round(detachedShot.keyframes[0].at_s * 24) < detachedShot.frames,
      `quantized frame must be < ${detachedShot.frames}`,
    )

    // 3. trimClip shrinks keyframes, repairs downstream continue_from & cross-shot refs, and drops short takes on extend
    const take120 = { take_id: "t120", video_sha256: `sha256:${"4".repeat(64)}`, model_frames: 120, input_digest: `sha256:${SHA1}` }
    const baseTrim = {
      version: 2,
      fps: { num: 24, den: 1 },
      frames: 240,
      shots: [
        {
          id: "seg1",
          frames: 120,
          prompt: "A",
          keyframes: [
            { image: "<Start>", at_s: 0 },
            { image: "<Late>", at_s: 4.5 },
          ],
          take: take120,
        },
        {
          id: "seg2",
          frames: 120,
          prompt: "Ref <seg1:4.5s> and <first-frame:seg1:110>",
          continue_from: { shot_id: "seg1", carried_frames: 22, out_frame: 110 },
          refs: [{ kind: "shot_frame", shot_id: "seg1", selector: { by: "frame", frame: 115 } }],
          keyframes: [{ image: "<seg1:4.5s>", at_s: 1.0 }],
        },
      ],
      clips: [
        { id: "c1", shot_id: "seg1", track: "V1", at: 0, in: 0, out: 120 },
        { id: "c2", shot_id: "seg2", track: "V1", at: 120, in: 0, out: 120 },
      ],
    }
    // Shrink seg1 from 120 -> 48 frames (2.0s)
    const shrunk = trimClip(baseTrim, "c1", "end", -72)
    assert.equal(shrunk.plan.shots[0].frames, 48)
    assert.deepEqual(shrunk.plan.shots[0].keyframes, [{ image: "<Start>", at_s: 0 }])
    assert.equal(shrunk.plan.shots[1].continue_from?.out_frame, 48)
    assert.deepEqual(shrunk.plan.shots[1].refs?.[0], {
      kind: "shot_frame",
      shot_id: "seg1",
      selector: { by: "frame", frame: 47 },
    })
    assert.ok(shrunk.plan.shots[1].prompt.includes("<first-frame:seg1:47>"))
    assert.ok(!shrunk.plan.shots[1].prompt.includes("4.5s"))
    assert.equal(validPlanV2(shrunk.plan), true)

    // Shrink seg1 below carried_frames (22) -> clears downstream continue_from cleanly
    const tooShort = trimClip(baseTrim, "c1", "end", -104)
    assert.equal(tooShort.plan.shots[0].frames, 16)
    assert.equal(tooShort.plan.shots[1].continue_from, null)

    // Extending seg1 beyond take.model_frames clears short take (`short_shot_take`)
    const standalone = {
      ...baseTrim,
      frames: 120,
      shots: [baseTrim.shots[0]],
      clips: [baseTrim.clips[0]],
    }
    const extended = trimClip(standalone, "c1", "end", 24)
    assert.equal(extended.plan.shots[0].frames, 144)
    assert.equal(extended.plan.shots[0].take, null)
    assert.equal(extended.plan.frames, 144)

    // 4. Edit Source 1:1 invariants: razorSplitClip + pinKeyframe blocked; 2nd video/audio drops never collide
    const drop1 = addEditSourceDrop(initialPlanV2(), {
      sha256: `sha256:${SHA1}`,
      frames: 120,
      sourceMention: "<Edit:ClipA>",
    })
    assert.equal(validPlanV2(drop1.plan), true)
    assert.equal(isEditShot(drop1.plan, drop1.shotId), true)
    assert.equal(razorSplitClip(drop1.plan, drop1.clipId, 60), null)
    assert.equal(pinKeyframe(drop1.plan, drop1.shotId, { image: "<Ref>", at_s: 1.0 }).ok, false)

    const drop2 = addEditSourceDrop(drop1.plan, {
      sha256: `sha256:${"b".repeat(64)}`,
      frames: 120,
      sourceMention: "<Edit:ClipB>",
    })
    assert.equal(validPlanV2(drop2.plan), true)
    assert.equal(drop2.plan.edit_sources?.length, 2)
    assert.equal(drop2.plan.edit_sources?.[1].at, 120)
    assert.equal(drop2.plan.frames, 240)
    assert.equal(timelineExtentFrames(drop2.plan), 240)

    // Audio drops allocate free lanes 0..3 cleanly and reject overflow without overlapping_audio_clips
    let audioPlan = drop2.plan
    for (let lane = 0; lane < 4; lane++) {
      const res = addAudioTrackDrop(audioPlan, {
        sha256: `sha256:${String(lane + 1).repeat(64)}`,
        durationS: 10,
        sourceMention: `<Stem${lane}>`,
      })
      assert.equal(res.ok, true)
      assert.equal(res.lane, lane)
      assert.equal(res.at, 0)
      assert.equal("beats_s" in res.plan.audio_tracks[lane], false)
      audioPlan = res.plan
    }
    assert.equal(validPlanV2(audioPlan), true)
    const overflow = addAudioTrackDrop(audioPlan, {
      sha256: `sha256:${"9".repeat(64)}`,
      durationS: 10,
      sourceMention: "<Stem5>",
    })
    assert.equal(overflow.ok, false)
  })

  it("wires directorClient to exact cl-1846 GET/POST/DELETE .../director routes, wire types & edit keys", async () => {
    assert.equal(directorEndpoint("proj-1", "Scene 1"), "/v1/projects/proj-1/assets/Scene%201/director")
    assert.equal(directorEditKey({ turn_id: "t-42", timeline_committed: true }), "director_chat:t-42")
    assert.equal(directorEditKey({ turn_id: "t-42", timeline_committed: false }), undefined)

    const calls = []
    const mockClient = {
      transport: {
        async fetch(path, init) {
          calls.push({ path, method: init?.method ?? "GET", body: init?.body ? JSON.parse(init.body) : null })
          if ((init?.method ?? "GET") === "GET") {
            return new Response(
              JSON.stringify({
                box_id: "b1",
                box_name: "Scene 1",
                turns: [
                  {
                    turn_id: "t-1",
                    ord: 1,
                    at_ms: 1000,
                    user_text: "Make 2 shots",
                    answer_text: "Done",
                    timeline_committed: true,
                  },
                ],
                running: false,
                timeline_etag: "etag-1",
              }),
              { status: 200 },
            )
          }
          if (init?.method === "POST") {
            return new Response(
              JSON.stringify({
                box_id: "b1",
                box_name: "Scene 1",
                turn: {
                  turn_id: "t-2",
                  ord: 2,
                  at_ms: 2000,
                  user_text: "Add rain",
                  answer_text: "Updated shot 1",
                  timeline_committed: true,
                },
                turns_added: [],
                timeline_committed: true,
                retry_exhausted: false,
                timeline_etag: "etag-2",
                sync_cursor: { last_seen_op_id: 2, last_seen_etag: "etag-2" },
              }),
              { status: 200 },
            )
          }
          return new Response(JSON.stringify({ box_id: "b1", cleared: 2 }), { status: 200 })
        },
      },
    }

    const dc = createDirectorClient(mockClient)
    const thread = await dc.readThread("proj-1", "Scene 1")
    assert.equal(thread?.turns[0].user_text, "Make 2 shots")
    assert.equal(thread?.turns[0].timeline_committed, true)

    const reply = await dc.sendMessage("proj-1", "Scene 1", {
      message: "Add rain",
      on: ["local"],
      hub: "",
    })
    assert.equal(reply?.timeline_committed, true)
    assert.equal(reply?.turn.turn_id, "t-2")

    const cleared = await dc.clearThread("proj-1", "Scene 1")
    assert.equal(cleared?.cleared, 2)

    assert.deepEqual(
      calls.map((c) => [c.method, c.path]),
      [
        ["GET", "/v1/projects/proj-1/assets/Scene%201/director"],
        ["POST", "/v1/projects/proj-1/assets/Scene%201/director"],
        ["DELETE", "/v1/projects/proj-1/assets/Scene%201/director"],
      ],
    )
    assert.deepEqual(calls[1].body, { message: "Add rain", on: ["local"], hub: "" })

    // 404 degrades gracefully to null
    const unavailable = createDirectorClient({
      transport: { async fetch() { return new Response("", { status: 404 }) } },
    })
    assert.equal(await unavailable.readThread("p", "v"), null)
  })

  it("addShotAndClip skips uncovered EditSourceClip tails on V1 and timelineExtentFrames guards audio_clip_out_of_timeline", () => {
    let plan = initialPlanV2(undefined, 0)
    plan = {
      ...plan,
      frames: 480,
      edit_sources: [
        { id: "es1", at: 0, in: 0, out: 480, sha256: `sha256:${"a".repeat(64)}`, source_mention: "<Src>" },
      ],
      shots: [{ id: "seg1", label: "Edit 1", frames: 120, prompt: "edit", edit_mode: "inpaint" }],
      clips: [{ id: "c1", shot_id: "seg1", track: "V1", at: 0, in: 0, out: 120 }],
    }
    const added = addShotAndClip(plan, { prompt: "After source", frames: 120 })
    const newClip = added.plan.clips.find((c) => c.id === added.clipId)
    assert.equal(newClip?.at, 480)
    assert.equal(validPlanV2(added.plan), true)

    // Explicit edit-mode shot still fits inside the EditSourceClip interval
    const editAdded = addShotAndClip(plan, { at: 120, frames: 120, prompt: "Edit tail", editMode: "inpaint" })
    const editClip = editAdded.plan.clips.find((c) => c.id === editAdded.clipId)
    assert.equal(editClip?.at, 120)

    // Audio clip starting past shortened videoEnd keeps plan.frames > max audio at
    const audioExtent = timelineExtentFrames({
      fps: { num: 24, den: 1 },
      clips: [{ id: "c1", shot_id: "seg1", track: "V1", at: 0, in: 0, out: 72 }],
      edit_sources: [],
      audio_tracks: [
        { id: "a1", lane: 0, at: 120, in_s: 0, out_s: 3, sha256: `sha256:${"b".repeat(64)}`, feed_to_model: false },
      ],
    })
    assert.equal(audioExtent, 121)
  })
})

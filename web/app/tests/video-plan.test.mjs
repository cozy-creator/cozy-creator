import assert from "node:assert/strict"
import { existsSync, readFileSync } from "node:fs"
import { registerHooks } from "node:module"
import { dirname, resolve } from "node:path"
import { describe, it } from "node:test"
import { fileURLToPath, pathToFileURL } from "node:url"

import ts from "typescript"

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
  addShotAndClip,
  classifySavedPlan,
  clipsForShot,
  computeLaneLayout,
  digestOf,
  ensurePlanV2,
  findSnapFrame,
  initialPlan,
  initialPlanV2,
  makeIndependentShot,
  moveKeyframe,
  pinKeyframe,
  planAsV1View,
  rateOf,
  razorSplitAtFrame,
  razorSplitClip,
  removeKeyframe,
  sourceFrames,
  spanAt,
  splitAt,
  upgradePlan,
  validPlan,
  validPlanV1,
  validPlanV2,
} = await import("../src/canvas/timeline/videoPlan.ts")
const {
  angleOf,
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
  })
})

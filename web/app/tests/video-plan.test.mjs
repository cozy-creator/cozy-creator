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
  applyTrimOnLatest,
  canonicalPlanJson,
  clipsForShot,
  computeLaneLayout,
  digestOf,
  filmsForShot,
  findFirstUncoveredGap,
  findSnapFrame,
  formatDurationClean,
  initialPlanV2,
  isEditShot,
  makeIndependentShot,
  moveKeyframe,
  orphanedFilms,
  parseShotFrameRef,
  parseVideoPlan,
  pinKeyframe,
  playingFilmForShot,
  rateOf,
  razorSplitAtFrame,
  razorSplitClip,
  readyShotCount,
  removeAudioTrack,
  removeClip,
  removeEditSource,
  removeKeyframe,
  removeShot,
  removeShotRef,
  replaceShotRefWithPicture,
  shotDisplayLabel,
  shotRefIndex,
  shotRefPictureVersion,
  shotsNeedingRender,
  sourceFrames,
  timelineExtentFrames,
  trimClip,
  updateShotRefSelector,
  validPlanV2,
} = await import("../src/canvas/timeline/videoPlan.ts")
const {
  startKeyframeOf,
  toggleSeamContinuity,
} = await import("../src/canvas/timeline/timelineGraph.ts")
const {
  createDirectorClient,
  directorEditKey,
  directorEndpoint,
  directorStopEndpoint,
  groupDirectorMessages,
  humanizeDirectorCall,
  isPreAcceptanceRefusal,
  threadAcceptedMessage,
} = await import("../src/canvas/timeline/directorClient.ts")
const {
  computeCausalLayout,
  formatCausalEdgeBadge,
  summarizeEditorialSlices,
} = await import("../src/canvas/timeline/causalLayout.ts")
const { Client } = await import("../src/api/client.ts")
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

describe("videoPlan: canonical v2 parsing, sourceFrames & server-owned v1->v2 authority", () => {
  it("prefers exact container frame count over rounded duration_ms and preserves NTSC fractional rates", () => {
    assert.equal(sourceFrames(makeTake({ frames: 122, duration_ms: 5083, fps: 24 })), 122)
    assert.equal(sourceFrames(makeTake({ frames: undefined, duration_ms: 5083, fps: 24 })), 122)
    assert.equal(sourceFrames(undefined, 5), 120)

    const ntsc = initialPlanV2(makeTake({ fps: 30000 / 1001, frames: 150 }), 5)
    assert.deepEqual(ntsc.fps, { num: 30000, den: 1001 })
    assert.equal(ntsc.frames, 0)
    assert.equal(digestOf(makeTake().file), `sha256:${SHA1}`)
    assert.ok(Math.abs(rateOf(ntsc) - 30000 / 1001) < 1e-9)
  })

  it("never runs a lossy client-side v1 re-slice and preserves a Calcifer-upgraded v2 plan verbatim when editing one word in shot 2", () => {
    // Missing/null field on a brand-new box initializes an empty v2 workspace cleanly
    const fresh = parseVideoPlan(null)
    assert.equal(fresh.invalid, false)
    assert.equal(fresh.plan.version, 2)
    assert.equal(fresh.plan.frames, 0)
    assert.deepEqual(fresh.plan.shots, [])
    assert.deepEqual(fresh.plan.clips, [])

    // Raw legacy v1 payload with `same` / `segments` is NEVER lossily re-sliced on the frontend
    const legacyV1WithSameAndSegments = {
      version: 1,
      fps: { num: 24, den: 1 },
      frames: 480,
      generate: [
        {
          id: "scene_1",
          start: 0,
          end: 480,
          cut: true,
          prompt: "Walk through neon market",
          same: { world: "Rainy cyberpunk market", style: "35mm anamorphic" },
          segments: [
            { start: 0, end: 240, prompt: "Wide establishing entrance" },
            { start: 240, end: 480, prompt: "Close-up stepping over puddle" },
          ],
        },
      ],
    }
    assert.deepEqual(parseVideoPlan(legacyV1WithSameAndSegments), { invalid: true })
    assert.deepEqual(parseVideoPlan({ version: 99, fps: { num: 24, den: 1 }, frames: 240 }), { invalid: true })

    // Canonical v2 plan served by Calcifer's lossless `TimelineV1::into_v2` passes through verbatim
    const calciferUpgradedV2 = {
      version: 2,
      fps: { num: 24, den: 1 },
      frames: 480,
      shots: [
        {
          id: "scene_1__p1",
          frames: 240,
          prompt: "World: Rainy cyberpunk market\nStyle: 35mm anamorphic\nWide establishing entrance",
          refs: [{ kind: "mention", mention: "<Hero>" }],
        },
        {
          id: "scene_1__p2",
          frames: 240,
          prompt: "World: Rainy cyberpunk market\nStyle: 35mm anamorphic\nClose-up stepping over puddle",
          continue_from: { shot_id: "scene_1__p1", carried_frames: 22 },
          keyframes: [{ image: "<MidPose>", at_s: 2.0 }],
        },
      ],
      clips: [
        { id: "clip-scene_1__p1", shot_id: "scene_1__p1", track: "V1", at: 0, in: 0, out: 240 },
        { id: "clip-scene_1__p2", shot_id: "scene_1__p2", track: "V1", at: 240, in: 0, out: 240 },
      ],
      continuity: { style_bible: "35mm anamorphic neon" },
    }
    const parsed = parseVideoPlan(calciferUpgradedV2)
    assert.equal(parsed.invalid, false)
    assert.deepEqual(parsed.plan, calciferUpgradedV2)

    // Editing one word in shot 2 preserves shot 1, continue_from, keyframes, refs, clips, and extra fields verbatim
    const edited = {
      ...parsed.plan,
      shots: parsed.plan.shots.map((s) =>
        s.id === "scene_1__p2" ? { ...s, prompt: s.prompt.replace("puddle", "reflection") } : s,
      ),
    }
    const reparsed = parseVideoPlan(edited)
    assert.equal(reparsed.invalid, false)
    assert.equal(reparsed.plan.shots[0].prompt, calciferUpgradedV2.shots[0].prompt)
    assert.deepEqual(reparsed.plan.shots[0].refs, calciferUpgradedV2.shots[0].refs)
    assert.deepEqual(reparsed.plan.shots[1].continue_from, { shot_id: "scene_1__p1", carried_frames: 22 })
    assert.deepEqual(reparsed.plan.shots[1].keyframes, [{ image: "<MidPose>", at_s: 2.0 }])
    assert.equal(reparsed.plan.shots[1].prompt.includes("reflection"), true)
    assert.deepEqual(reparsed.plan.clips, calciferUpgradedV2.clips)
    assert.deepEqual(reparsed.plan.continuity, { style_bible: "35mm anamorphic neon" })

    // Accepts an undivided >362-frame standalone V1 shot served by Calcifer from a legacy v1 draft.
    const undividedLong = {
      version: 2,
      fps: { num: 24, den: 1 },
      frames: 720,
      shots: [{ id: "long_walk", frames: 720, prompt: "A 30-second walk across town." }],
      clips: [{ id: "clip-long_walk", shot_id: "long_walk", track: "V1", at: 0, in: 0, out: 720 }],
    }
    assert.equal(validPlanV2(undividedLong), true)

    // And one beside others: how long a shot may be is Calcifer's to say, and what it serves has to open.
    assert.equal(
      validPlanV2({
        ...undividedLong,
        frames: 840,
        shots: [...undividedLong.shots, { id: "seg2", frames: 120, prompt: "She rests." }],
        clips: [...undividedLong.clips, { id: "c2", shot_id: "seg2", track: "V1", at: 720, in: 0, out: 120 }],
      }),
      true,
    )

    // Rejects overlapping V2 clips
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
  it("removeShot removes an unplaced shot and cleans dangling downstream references", () => {
    const plan = {
      version: 2,
      fps: { num: 24, den: 1 },
      frames: 120,
      shots: [
        { id: "seg1", frames: 120, prompt: "Unplaced master" },
        {
          id: "seg2",
          frames: 120,
          prompt: "Ref <seg1:last>",
          continue_from: { shot_id: "seg1", carried_frames: 22 },
          refs: [{ kind: "shot_frame", shot_id: "seg1", selector: { by: "last" } }],
        },
      ],
      clips: [{ id: "c2", shot_id: "seg2", track: "V1", at: 0, in: 0, out: 120 }],
    }
    const cleaned = removeShot(plan, "seg1")
    assert.deepEqual(cleaned.shots.map((s) => s.id), ["seg2"])
    assert.equal(cleaned.shots[0].continue_from, null)
    assert.equal(cleaned.shots[0].refs, undefined)
    assert.equal(cleaned.shots[0].prompt, "Ref")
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
    const { plan: pRole, shotId: roleShot } = addShotAndClip(initialPlanV2(), { frames: 240, prompt: "A" })
    const parsedRole = parseShotFrameRef(pRole, `<first-frame:${roleShot}:7.2s>`)
    assert.ok(parsedRole)
    assert.equal(parsedRole.shot.id, roleShot)
    assert.deepEqual(parsedRole.selector, { by: "seconds", at_s: 7.2 })
  })

  it("gives a shot an id that nobody else gives, and none again that was removed", () => {
    const one = addShotAndClip(initialPlanV2(), { frames: 120, prompt: "A" })
    const [here, there] = [1, 2].map(() => addShotAndClip(one.plan, { frames: 120, prompt: "B" }))
    assert.notEqual(here.shotId, there.shotId, "two pages that add a shot at the same moment")
    assert.notEqual(here.clipId, there.clipId)
    const again = addShotAndClip(removeClip(here.plan, here.clipId), { frames: 120, prompt: "C" })
    assert.notEqual(again.shotId, here.shotId, "a removed shot's films aren't the next one's")
    assert.deepEqual(here.plan.shots.map((shot) => shotDisplayLabel(shot)), ["Shot 1", "Shot 2"])
    assert.equal(validPlanV2(here.plan), true)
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

  it("resolves finished shot films from asset.films (plays, suits, offset, orphans, render counts) and formats plain labels", () => {
    const s1 = addShotAndClip(initialPlanV2(), { frames: 120, prompt: "Shot 1" })
    const s2 = addShotAndClip(s1.plan, { frames: 120, prompt: "Shot 2" })
    const s3 = addShotAndClip(s2.plan, { frames: 120, prompt: "Shot 3" })
    const f1 = {
      id: "film-1",
      shot: s1.shotId,
      number: 1,
      plays: true,
      suits: true,
      offset: 22,
      holds: 120,
      frames: 120,
      main: { output: "video", path: "/v1/files/f1.mp4", sha256: "1".repeat(64), field: "video", frames: 142, fps: 24 },
    }
    const f2 = {
      id: "film-2",
      shot: s2.shotId,
      number: 2,
      plays: true,
      suits: false,
      offset: 0,
      holds: 120,
      frames: 120,
      main: { output: "video", path: "/v1/files/f2.mp4", sha256: "2".repeat(64), field: "video", frames: 120, fps: 24 },
    }
    const orphan = {
      id: "film-3",
      shot: "removed_shot",
      number: 3,
      offset: 0,
      holds: 120,
      frames: 120,
      main: { output: "video", path: "/v1/files/f3.mp4", sha256: "3".repeat(64), field: "video", frames: 120, fps: 24 },
    }

    const allFilms = [f1, f2, orphan]

    assert.equal(playingFilmForShot(allFilms, s1.shotId)?.id, "film-1")
    assert.equal(playingFilmForShot(allFilms, s1.shotId)?.offset, 22)
    assert.equal(playingFilmForShot(allFilms, s2.shotId)?.suits, false)
    assert.equal(playingFilmForShot(allFilms, s3.shotId), undefined)
    assert.deepEqual(filmsForShot(allFilms, s1.shotId).map((f) => f.id), ["film-1"])
    assert.deepEqual(orphanedFilms(s3.plan, allFilms).map((f) => f.id), ["film-3"])

    // Only seg1 has plays && suits; seg2 (stale) and seg3 (unrendered) need rendering
    assert.equal(readyShotCount(s3.plan, allFilms), 1)
    assert.deepEqual(shotsNeedingRender(s3.plan, allFilms).map((s) => s.id), [s2.shotId, s3.shotId])

    // Canonical plan JSON matches across key order / undefined fields to prevent phantom Undo on no-op drops
    const copyReordered = {
      clips: s3.plan.clips,
      shots: s3.plan.shots.map((s) => ({ prompt: s.prompt, frames: s.frames, id: s.id, label: s.label, color: s.color, continue_from: undefined })),
      frames: s3.plan.frames,
      fps: { den: 1, num: 24 },
      version: 2,
    }
    assert.equal(canonicalPlanJson(s3.plan), canonicalPlanJson(copyReordered))

    // Plain human formatting: no ugly `long__p1` or `5.0s (120f)`
    assert.equal(shotDisplayLabel({ id: "long__p1", frames: 120, prompt: "" }), "Shot 1")
    assert.equal(shotDisplayLabel({ id: "seg2", frames: 120, prompt: "" }), "Shot 2")
    assert.equal(formatDurationClean(5.0), "5 s")
    assert.equal(formatDurationClean(7.5), "7.5 s")

    // Director helpers: pre-acceptance 4xx refusal vs mid-stream persisted turn + plain call descriptions
    assert.equal(humanizeDirectorCall({ name: "edit_video_timeline", did: "Updated Shot 2 script" }), "Updated Shot 2 script")
    assert.equal(humanizeDirectorCall({ name: "edit_video_timeline" }), "Updated timeline")
    assert.equal(
      threadAcceptedMessage(
        { running: false, turns: [{ turn_id: "t1", ord: 1, at_ms: 1, user_text: "Add rain", answer_text: "", timeline_committed: false }] },
        new Set(),
        "Add rain",
      ),
      true,
    )
    assert.equal(
      threadAcceptedMessage(
        { running: false, turns: [{ turn_id: "t0", ord: 1, at_ms: 1, user_text: "Old", answer_text: "Ok", timeline_committed: false }] },
        new Set(["t0"]),
        "Add rain",
      ),
      false,
    )
    assert.equal(isPreAcceptanceRefusal(new Error("network drop")), false)
  })

  it("enforces Calcifer Timeline::validate_detailed() invariants on removeClip, makeIndependentShot, trimClip & media drops", () => {
    // 1. removeClip cleans dangling ShotFrame, Mention, keyframe, prompt mention, and continue_from refs
    const s1 = addShotAndClip(initialPlanV2(), { frames: 120, prompt: "Shot 1" })
    const s2 = addShotAndClip(s1.plan, {
      frames: 120,
      prompt: `Match <first-frame:${s1.shotId}:2.0s> and <${s1.shotId}:last> lighting`,
      continueFrom: { shot_id: s1.shotId, carried_frames: 22 },
      refs: [
        { kind: "shot_frame", shot_id: s1.shotId, selector: { by: "last" } },
        { kind: "mention", mention: `<first-frame:${s1.shotId}:1.0s>` },
        { kind: "mention", mention: "<Hero>" },
      ],
      keyframes: [
        { image: `<${s1.shotId}:2.0s>`, at_s: 1.0 },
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

    // 3. trimClip shrinks keyframes, repairs downstream continue_from & cross-shot refs, and never touches external films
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

    // Extending seg1 updates frames cleanly without writing shot.take / take_history
    const standalone = {
      ...baseTrim,
      frames: 120,
      shots: [baseTrim.shots[0]],
      clips: [baseTrim.clips[0]],
    }
    const extended = trimClip(standalone, "c1", "end", 24)
    assert.equal(extended.plan.shots[0].frames, 144)
    assert.equal("take" in extended.plan.shots[0], false)
    assert.equal("take_history" in extended.plan.shots[0], false)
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

  it("wires directorClient through Client.write with Idempotency-Key, pasted ranges, running/stop, and single-Undo message grouping", async () => {
    assert.equal(directorEndpoint("proj-1", "Scene 1"), "/v1/projects/proj-1/assets/Scene%201/director")
    assert.equal(directorStopEndpoint("proj-1", "Scene 1"), "/v1/projects/proj-1/assets/Scene%201/director/stop")
    assert.equal(directorEditKey({ turn_id: "t-42", timeline_committed: true }), "director_chat:t-42")
    assert.equal(
      directorEditKey({ turn_id: "t-42", timeline_committed: true, undo_tag: "director_chat:msg-7" }),
      "director_chat:msg-7",
    )
    assert.equal(directorEditKey({ turn_id: "t-42", timeline_committed: false, undo_tag: "director_chat:msg-7" }), undefined)

    // Grouping multi-step tool turns produces ONE Undo button at the end of each user message reply
    const grouped = groupDirectorMessages([
      {
        turn_id: "t-1",
        ord: 1,
        at_ms: 1000,
        user_text: "Build two shots",
        answer_text: "",
        calls: [{ id: "c1", name: "list_boxes", arguments: "{}", own: true }],
        timeline_committed: false,
      },
      {
        turn_id: "t-2",
        ord: 2,
        at_ms: 1100,
        user_text: "",
        answer_text: "",
        calls: [{ id: "c2", name: "edit_video_timeline", arguments: "{}", own: true }],
        timeline_committed: true,
        undo_tag: "director_chat:msg-1",
      },
      {
        turn_id: "t-3",
        ord: 3,
        at_ms: 1200,
        user_text: "",
        answer_text: "Added 2 shots to V1.",
        timeline_committed: true,
        undo_tag: "director_chat:msg-1",
      },
      {
        turn_id: "t-4",
        ord: 4,
        at_ms: 2000,
        user_text: "What fps is this?",
        answer_text: "24 fps.",
        timeline_committed: false,
      },
    ])
    assert.equal(grouped.length, 2)
    assert.equal(grouped[0].steps.length, 3)
    assert.equal(grouped[0].timelineCommitted, true)
    assert.equal(grouped[0].undoKey, "director_chat:msg-1")
    assert.equal(grouped[1].steps.length, 1)
    assert.equal(grouped[1].timelineCommitted, false)
    assert.equal(grouped[1].undoKey, undefined)

    const calls = []
    const realClient = new Client(
      {
        async fetch(path, init) {
          const headers = new Headers(init?.headers)
          calls.push({
            path,
            method: init?.method ?? "GET",
            idempotencyKey: headers.get("Idempotency-Key"),
            body: init?.body ? JSON.parse(String(init.body)) : null,
          })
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
                    undo_tag: "director_chat:msg-1",
                  },
                ],
                running: true,
                active_turn_id: "t-active",
                timeline_etag: "etag-1",
              }),
              { status: 200 },
            )
          }
          if (init?.method === "POST" && path.endsWith("/director/stop")) {
            return new Response(JSON.stringify({ box_id: "b1", stopped: true, active_turn_id: "t-active" }), {
              status: 200,
            })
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
                  undo_tag: "director_chat:msg-2",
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
        retireProject() {},
        allowProject() {},
      },
      { signedOut() {}, attempt() {} },
    )

    const dc = createDirectorClient(realClient)
    const thread = await dc.readThread("proj-1", "Scene 1")
    assert.equal(thread?.turns[0].user_text, "Make 2 shots")
    assert.equal(thread?.running, true)
    assert.equal(thread?.active_turn_id, "t-active")

    const reply = await dc.sendMessage("proj-1", "Scene 1", {
      message: "Add rain",
      pasted: [[4, 8]],
      on: ["local"],
      hub: "",
    })
    assert.equal(reply?.timeline_committed, true)
    assert.equal(reply?.turn.turn_id, "t-2")

    const stopped = await dc.stopRun("proj-1", "Scene 1")
    assert.equal(stopped?.stopped, true)

    const cleared = await dc.clearThread("proj-1", "Scene 1")
    assert.equal(cleared?.cleared, 2)

    assert.deepEqual(
      calls.map((c) => [c.method, c.path]),
      [
        ["GET", "/v1/projects/proj-1/assets/Scene%201/director"],
        ["POST", "/v1/projects/proj-1/assets/Scene%201/director"],
        ["POST", "/v1/projects/proj-1/assets/Scene%201/director/stop"],
        ["DELETE", "/v1/projects/proj-1/assets/Scene%201/director"],
      ],
    )
    assert.ok(calls[1].idempotencyKey?.startsWith("director-send-"), "sendMessage must include Idempotency-Key")
    assert.ok(calls[2].idempotencyKey?.startsWith("director-stop-"), "stopRun must include Idempotency-Key")
    assert.ok(calls[3].idempotencyKey?.startsWith("director-clear-"), "clearThread must include Idempotency-Key")
    assert.deepEqual(calls[1].body, { message: "Add rain", pasted: [[4, 8]], on: ["local"], hub: "" })

    // 404 degrades gracefully to null on GET, POST, stop, and DELETE
    const unavailable = createDirectorClient(
      new Client(
        {
          async fetch() {
            return new Response("", { status: 404 })
          },
          retireProject() {},
          allowProject() {},
        },
        { signedOut() {}, attempt() {} },
      ),
    )
    assert.equal(await unavailable.readThread("p", "v"), null)
    assert.equal(await unavailable.sendMessage("p", "v", { message: "hi", pasted: [], on: [], hub: "" }), null)
    assert.equal(await unavailable.stopRun("p", "v"), null)
    assert.equal(await unavailable.clearThread("p", "v"), null)
  })

  it("computes Causal wave layout: collapses razor-split shots into 1 node with slice pills, cross-wave edges & cycle column", () => {
    const plan = {
      version: 2,
      fps: { num: 24, den: 1 },
      frames: 480,
      shots: [
        { id: "seg1", label: "Shot 1", frames: 192, prompt: "Master shot split across timeline" },
        {
          id: "seg2",
          label: "Shot 2",
          frames: 120,
          prompt: "Continues motion from Shot 1",
          continue_from: { shot_id: "seg1", carried_frames: 22 },
        },
        {
          id: "seg3",
          label: "Shot 3",
          frames: 120,
          prompt: "Independent parallel establish",
        },
        {
          id: "seg4",
          label: "Shot 4",
          frames: 120,
          prompt: "Matches <seg1:2.0s> and pins <seg2:last>",
          refs: [{ kind: "shot_frame", shot_id: "seg1", selector: { by: "seconds", at_s: 2.0 } }],
          keyframes: [{ image: "<seg2:last>", at_s: 4.0 }],
        },
        {
          id: "seg5",
          label: "Unplaced Shot",
          frames: 120,
          prompt: "Not yet placed on timeline",
        },
      ],
      clips: [
        // Shot 1 razor-split into 2 slices on V1 (0:00-0:04) and V2 (0:08-0:11)
        { id: "c1a", shot_id: "seg1", track: "V1", at: 0, in: 0, out: 96 },
        { id: "c1b", shot_id: "seg1", track: "V2", at: 192, in: 96, out: 168 },
        { id: "c2", shot_id: "seg2", track: "V1", at: 96, in: 0, out: 120 },
        { id: "c3", shot_id: "seg3", track: "V1", at: 216, in: 0, out: 120 },
        { id: "c4", shot_id: "seg4", track: "V1", at: 336, in: 0, out: 120 },
      ],
    }

    const layout = computeCausalLayout(plan)
    assert.equal(layout.cycle, null)
    // Strictly 1 node per Shot (5 shots, NOT 6 clips)
    assert.equal(layout.nodes.length, 5)
    assert.equal(layout.columns.length, 3)
    assert.deepEqual(
      layout.columns.map((c) => [c.title, c.subtitle, c.shotIds]),
      [
        ["Step 1", "3 at once", ["seg1", "seg3", "seg5"]],
        ["Step 2", "1 shot", ["seg2"]],
        ["Step 3", "1 shot", ["seg4"]],
      ],
    )

    // Razor-split Shot 1 appears ONCE with clickable editorial slice summaries
    const node1 = layout.nodeByShotId.get("seg1")
    assert.ok(node1)
    assert.equal(node1.sliceHeaderSummary, "2 clips · 0:00, 0:08")
    assert.deepEqual(
      node1.slices.map((s) => s.pillLabel),
      ["V1 0:00–0:04", "V2 0:08–0:11"],
    )

    // Unplaced shot shows Unplaced
    const unplaced = summarizeEditorialSlices(plan, "seg5")
    assert.equal(unplaced.headerSummary, "Unplaced")
    assert.equal(unplaced.slices.length, 0)

    // Cross-wave edges carry expected badges and valid SVG Bezier paths
    const contEdge = layout.edges.find((e) => e.fromShot === "seg1" && e.toShot === "seg2")
    const refEdge = layout.edges.find((e) => e.fromShot === "seg1" && e.toShot === "seg4" && e.edge.sourceKind === "ref")
    const kfEdge = layout.edges.find((e) => e.fromShot === "seg2" && e.toShot === "seg4" && e.edge.sourceKind === "keyframe")
    assert.ok(contEdge && refEdge && kfEdge)
    assert.equal(contEdge.badge, "Continue · 22f")
    assert.equal(refEdge.badge, "@ 2.0s")
    assert.equal(kfEdge.badge, "Pin @ 4.0s")
    assert.equal(formatCausalEdgeBadge(contEdge.edge), "Continue · 22f")
    assert.ok(contEdge.d.startsWith("M ") && contEdge.d.includes(" C "))
    assert.ok(refEdge.x1 < refEdge.x2, "cross-wave edge flows left-to-right")

    // Cycle fallback column: acyclic Wave 0 preserved, Tarjan SCC loop in `Loop 1`, downstream shot in `Blocked`
    const cyclicPlan = {
      version: 2,
      fps: { num: 24, den: 1 },
      frames: 480,
      shots: [
        { id: "seg1", frames: 120, prompt: "Root" },
        {
          id: "seg2",
          frames: 120,
          prompt: "Cycle A",
          continue_from: { shot_id: "seg1", carried_frames: 22 },
          refs: [{ kind: "shot_frame", shot_id: "seg3", selector: { by: "last" } }],
        },
        {
          id: "seg3",
          frames: 120,
          prompt: "Cycle B",
          continue_from: { shot_id: "seg2", carried_frames: 22 },
        },
        {
          id: "seg4",
          frames: 120,
          prompt: "Downstream of cycle",
          refs: [{ kind: "shot_frame", shot_id: "seg3", selector: { by: "seconds", at_s: 1.0 } }],
        },
      ],
      clips: [
        { id: "c1", shot_id: "seg1", track: "V1", at: 0, in: 0, out: 120 },
        { id: "c2", shot_id: "seg2", track: "V1", at: 120, in: 0, out: 120 },
        { id: "c3", shot_id: "seg3", track: "V1", at: 240, in: 0, out: 120 },
        { id: "c4", shot_id: "seg4", track: "V1", at: 360, in: 0, out: 120 },
      ],
    }
    const cyclicLayout = computeCausalLayout(cyclicPlan)
    assert.ok(cyclicLayout.cycle)
    assert.equal(cyclicLayout.loops.length, 1)
    assert.equal(cyclicLayout.nodes.length, 4)
    assert.equal(cyclicLayout.columns.length, 3)
    assert.equal(cyclicLayout.columns[0].isCycle, false)
    assert.deepEqual(cyclicLayout.columns[0].shotIds, ["seg1"])
    assert.equal(cyclicLayout.columns[1].isCycle, true)
    assert.equal(cyclicLayout.columns[1].title, "Loop 1")
    assert.deepEqual(cyclicLayout.columns[1].shotIds, ["seg2", "seg3"])
    assert.equal(cyclicLayout.columns[2].title, "Blocked")
    assert.equal(cyclicLayout.columns[2].isCycle, false)
    assert.deepEqual(cyclicLayout.columns[2].shotIds, ["seg4"])
    assert.equal(cyclicLayout.nodeByShotId.get("seg4")?.inCycle, false)
    assert.equal(cyclicLayout.nodeByShotId.get("seg4")?.blockedByCycle, true)
    const redEdges = cyclicLayout.edges.filter((e) => e.isCycle)
    assert.equal(redEdges.length, 2)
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

  it("Item 16: applyTrimOnLatest applies only the clip trim onto the latest live plan without clobbering concurrent script edits", () => {
    const s1 = addShotAndClip(initialPlanV2(undefined, 0), { at: 0, frames: 120, prompt: "Original shot 1" })
    const s2 = addShotAndClip(s1.plan, { at: 120, frames: 120, prompt: "Original shot 2" })
    const dragStartPlan = s2.plan

    // While the user is mid-trim on c1 (dragging end +24f from 120 -> 144),
    // another tab / Director chat / CLI edits BOTH shot 2's script AND shot 1's script and adds shot 3!
    const concurrentEdit = addShotAndClip(
      {
        ...dragStartPlan,
        shots: dragStartPlan.shots.map((shot) =>
          shot.id === s1.shotId
            ? { ...shot, prompt: "Updated shot 1 from Director" }
            : shot.id === s2.shotId
              ? { ...shot, prompt: "Updated shot 2 from another tab" }
              : shot,
        ),
        // Move s2 right so c1 has room to grow +24f (or test shrinking -24f as well)
        clips: dragStartPlan.clips.map((c) => (c.id === s2.clipId ? { ...c, at: 168 } : c)),
        frames: 288,
      },
      { at: 288, frames: 96, prompt: "Concurrent shot 3" },
    )

    const trimmed = applyTrimOnLatest(concurrentEdit.plan, s1.clipId, "end", 24)
    assert.equal(trimmed.changed, true)
    assert.equal(trimmed.plan.clips.find((c) => c.id === s1.clipId)?.out, 144)
    assert.equal(trimmed.plan.shots.find((s) => s.id === s1.shotId)?.frames, 144)
    // Both concurrent prompt edits AND the concurrent shot 3 survive 100% intact
    assert.equal(trimmed.plan.shots.find((s) => s.id === s1.shotId)?.prompt, "Updated shot 1 from Director")
    assert.equal(trimmed.plan.shots.find((s) => s.id === s2.shotId)?.prompt, "Updated shot 2 from another tab")
    assert.equal(trimmed.plan.shots.find((s) => s.id === concurrentEdit.shotId)?.prompt, "Concurrent shot 3")

    // Zero delta or concurrently deleted clip is a clean no-op
    assert.equal(applyTrimOnLatest(concurrentEdit.plan, s1.clipId, "end", 0).changed, false)
    assert.equal(applyTrimOnLatest(concurrentEdit.plan, "deleted-clip", "end", 24).changed, false)
  })

  it("Item 17: removeShot and removeClip leave untouched shots' prompts strictly byte-identical", () => {
    const untouchedPromptA = "  Line one with leading space.\n\tIndented line two.  \nDouble  space   kept!  "
    const untouchedPromptB = "\n  Wide  establishing shot\n  "
    const s1 = addShotAndClip(initialPlanV2(undefined, 0), { at: 0, frames: 120, prompt: "Shot to delete" })
    const s2 = addShotAndClip(s1.plan, { at: 120, frames: 120, prompt: untouchedPromptA })
    const s3 = addShotAndClip(s2.plan, {
      at: 240,
      frames: 120,
      prompt: `References <${s1.shotId}:2.0s> cleanly`,
    })
    const s4 = addShotAndClip(s3.plan, { at: 360, frames: 120, prompt: untouchedPromptB })

    const afterRemoveShot = removeShot(s4.plan, s1.shotId)
    assert.strictEqual(afterRemoveShot.shots.find((s) => s.id === s2.shotId)?.prompt, untouchedPromptA)
    assert.strictEqual(afterRemoveShot.shots.find((s) => s.id === s4.shotId)?.prompt, untouchedPromptB)
    assert.equal(afterRemoveShot.shots.find((s) => s.id === s3.shotId)?.prompt, "References cleanly")

    // Same invariant through removeClip (deleting s3's last clip must leave s2 and s4 byte-identical)
    const afterRemoveClip = removeClip(afterRemoveShot, s3.clipId)
    assert.strictEqual(afterRemoveClip.shots.find((s) => s.id === s2.shotId)?.prompt, untouchedPromptA)
    assert.strictEqual(afterRemoveClip.shots.find((s) => s.id === s4.shotId)?.prompt, untouchedPromptB)
  })

  it("Item 19: removes dropped audio/edit-source tracks cleanly and warns when Continue drops a 0:00 pinned picture", () => {
    // 19(a): Remove dropped audio track and edit source video
    const base = addShotAndClip(initialPlanV2(undefined, 0), { at: 0, frames: 120, prompt: "Opening shot" })
    const withAudio = addAudioTrackDrop(base.plan, {
      sha256: `sha256:${"b".repeat(64)}`,
      durationS: 8,
      sourceMention: "<Rain>",
    })
    assert.equal(withAudio.ok, true)
    assert.equal(withAudio.plan.audio_tracks?.length, 1)
    const afterRemoveAudio = removeAudioTrack(withAudio.plan, withAudio.audioId)
    assert.equal(afterRemoveAudio.audio_tracks?.length, 0)
    assert.equal(afterRemoveAudio.frames, 120)
    assert.equal(validPlanV2(afterRemoveAudio), true)

    const withSource = addEditSourceDrop(afterRemoveAudio, {
      sha256: `sha256:${"c".repeat(64)}`,
      frames: 144,
      sourceMention: "<Edit:Plate>",
      prompt: "  Keep exact edit prompt  ",
    })
    assert.equal(withSource.plan.edit_sources?.length, 1)
    assert.equal(withSource.plan.shots.find((s) => s.id === withSource.shotId)?.edit_mode, "vfx_edit")
    const afterRemoveSource = removeEditSource(withSource.plan, withSource.editSourceId)
    assert.equal(afterRemoveSource.edit_sources?.length, 0)
    // Clearing edit_mode preserves Rust edit_mode_without_edit_source invariant while keeping script intact
    assert.equal(afterRemoveSource.shots.find((s) => s.id === withSource.shotId)?.edit_mode, undefined)
    assert.strictEqual(
      afterRemoveSource.shots.find((s) => s.id === withSource.shotId)?.prompt,
      "  Keep exact edit prompt  ",
    )
    assert.equal(validPlanV2(afterRemoveSource), true)

    // 19(b): Switching Hard Cut -> Continue warns when shot has a picture pinned at 0:00
    const a = addShotAndClip(initialPlanV2(undefined, 0), { at: 0, frames: 120, prompt: "Shot A" })
    const b = addShotAndClip(a.plan, {
      at: 120,
      frames: 120,
      prompt: "Shot B",
      keyframes: [
        { image: "<HeroPoster>", at_s: 0 },
        { image: "<MidPose>", at_s: 2.5 },
      ],
    })
    assert.equal(startKeyframeOf(b.plan, b.shotId)?.image, "<HeroPoster>")

    const switched = toggleSeamContinuity(b.plan, a.clipId, b.clipId)
    assert.equal(switched.ok, true)
    assert.equal(switched.enabled, true)
    assert.equal(switched.droppedStartKeyframe?.image, "<HeroPoster>")
    assert.match(switched.message ?? "", /0:00/)
    assert.match(switched.message ?? "", /HeroPoster/)
    const bAfter = switched.plan.shots.find((s) => s.id === b.shotId)
    assert.equal(bAfter?.continue_from?.shot_id, a.shotId)
    // 0:00 picture dropped, 2.5s picture kept
    assert.deepEqual(bAfter?.keyframes, [{ image: "<MidPose>", at_s: 2.5 }])

    // Switching back to Hard Cut and then Continue WITHOUT a 0:00 keyframe produces no drop warning
    const hardCut = toggleSeamContinuity(switched.plan, a.clipId, b.clipId)
    assert.equal(hardCut.ok, true)
    assert.equal(hardCut.enabled, false)
    const reContinued = toggleSeamContinuity(hardCut.plan, a.clipId, b.clipId)
    assert.equal(reContinued.ok, true)
    assert.equal(reContinued.enabled, true)
    assert.equal(reContinued.droppedStartKeyframe, undefined)
    assert.equal(reContinued.message, undefined)
  })
})

describe("cl-1848: Shot reference cutout thumbnail URL, timestamp swap & custom picture swap", () => {
  it("updates a shot-frame reference selector (First / Middle / Last / clamped seconds) while preserving subject/label/place", () => {
    const plan = {
      version: 2,
      fps: { num: 24, den: 1 },
      frames: 240,
      shots: [
        { id: "s1", frames: 120, prompt: "Mara on the quay." },
        {
          id: "s2",
          frames: 120,
          prompt: "<Mara> looks out over the harbor.",
          refs: [
            {
              kind: "shot_frame",
              shot_id: "s1",
              selector: { by: "seconds", at_s: 1.0 },
              label: "Mara",
              subject: "woman in red wool coat",
              place: false,
            },
            { kind: "mention", mention: "<s1:last>" },
          ],
        },
      ],
      clips: [
        { id: "c1", shot_id: "s1", track: "V1", at: 0, in: 0, out: 120 },
        { id: "c2", shot_id: "s2", track: "V1", at: 120, in: 0, out: 120 },
      ],
    }

    // Pick another second (2.5s) on the continuity cutout ref
    const at25 = updateShotRefSelector(plan, "s2", 0, { by: "seconds", at_s: 2.5 })
    assert.deepEqual(at25.shots[1].refs[0], {
      kind: "shot_frame",
      shot_id: "s1",
      selector: { by: "seconds", at_s: 2.5 },
      label: "Mara",
      subject: "woman in red wool coat",
      place: false,
    })
    assert.equal(at25.shots[1].prompt, "<Mara> looks out over the harbor.")
    assert.equal(validPlanV2(at25), true)

    // Pick First (0s) and Last, and verify out-of-range seconds clamp strictly below shot.frames / fps
    const atFirst = updateShotRefSelector(at25, "s2", 0, { by: "seconds", at_s: -2 })
    assert.deepEqual(atFirst.shots[1].refs[0].selector, { by: "seconds", at_s: 0 })

    const atOverflow = updateShotRefSelector(at25, "s2", 0, { by: "seconds", at_s: 99 })
    assert.equal(atOverflow.shots[1].refs[0].selector.by, "seconds")
    assert.ok(Math.round(atOverflow.shots[1].refs[0].selector.at_s * 24) < 120)

    const atLast = updateShotRefSelector(at25, "s2", 0, { by: "last" })
    assert.deepEqual(atLast.shots[1].refs[0].selector, { by: "last" })

    // Inline `<s1:last>` mention ref updates cleanly too
    const inlineUpdated = updateShotRefSelector(plan, "s2", 1, { by: "seconds", at_s: 3.2 })
    assert.deepEqual(inlineUpdated.shots[1].refs[1], { kind: "mention", mention: "<s1:3.2s>" })
  })

  it("replaces a continuity cutout or plain frame ref with a picture of the user's own in one undoable edit without leaving dangling mentions", () => {
    const plan = {
      version: 2,
      fps: { num: 24, den: 1 },
      frames: 240,
      shots: [
        { id: "s1", frames: 120, prompt: "Mara on the quay." },
        {
          id: "s2",
          frames: 120,
          prompt: "<Mara> walks past the lantern while <Mara> adjusts her collar.",
          refs: [
            {
              kind: "shot_frame",
              shot_id: "s1",
              selector: { by: "seconds", at_s: 1.0 },
              label: "Mara",
              subject: "woman in red wool coat",
            },
            { kind: "shot_frame", shot_id: "s1", selector: { by: "last" } },
          ],
        },
      ],
      clips: [
        { id: "c1", shot_id: "s1", track: "V1", at: 0, in: 0, out: 120 },
        { id: "c2", shot_id: "s2", track: "V1", at: 120, in: 0, out: 120 },
      ],
    }

    // Swapping the continuity cutout with user's own picture box rewrites `<Mara>` -> `<MaraPortrait>` and replaces refs[0]
    const swappedCutout = replaceShotRefWithPicture(plan, "s2", 0, "MaraPortrait")
    assert.deepEqual(swappedCutout.shots[1].refs[0], { kind: "mention", mention: "<MaraPortrait>" })
    assert.deepEqual(swappedCutout.shots[1].refs[1], { kind: "shot_frame", shot_id: "s1", selector: { by: "last" } })
    assert.equal(
      swappedCutout.shots[1].prompt,
      "<MaraPortrait> walks past the lantern while <MaraPortrait> adjusts her collar.",
    )
    assert.equal(validPlanV2(swappedCutout), true)

    // Swapping a plain frame ref replaces only that ref without altering unrelated script text
    const swappedPlain = replaceShotRefWithPicture(swappedCutout, "s2", 1, "<OwnFrame>")
    assert.deepEqual(swappedPlain.shots[1].refs, [
      { kind: "mention", mention: "<MaraPortrait>" },
      { kind: "mention", mention: "<OwnFrame>" },
    ])
    assert.equal(swappedPlain.shots[1].prompt, swappedCutout.shots[1].prompt)

    // Picking a picture already present in refs deduplicates cleanly
    const deduped = replaceShotRefWithPicture(swappedPlain, "s2", 1, "<MaraPortrait>")
    assert.deepEqual(deduped.shots[1].refs, [{ kind: "mention", mention: "<MaraPortrait>" }])
  })

  it("finds a reference by itself, not by the place it had as an upload for it began", () => {
    const from = (shot_id, at_s) => ({ kind: "shot_frame", shot_id, selector: { by: "seconds", at_s } })
    const [a, b, c] = [from("s1", 1), from("s1", 2), from("s1", 3)]
    const plan = (refs) => ({ shots: [{ id: "s1", frames: 120, prompt: "" }, { id: "s2", frames: 120, prompt: "", refs }] })
    assert.equal(shotRefIndex(plan([a, b, c]), "s2", b), 1)
    const left = removeShotRef(plan([a, b, c]), "s2", 0)
    const at = shotRefIndex(left, "s2", b)
    assert.deepEqual(replaceShotRefWithPicture(left, "s2", at, "<Own>").shots[1].refs, [{ kind: "mention", mention: "<Own>" }, c])
    assert.equal(shotRefIndex(plan([a, c]), "s2", b), -1, "taken out")
    assert.equal(shotRefIndex(plan([a, from("s1", 4), c]), "s2", b), -1, "of another second by now")
  })

  it("builds opaque versioned shotRefPicture URLs that bust cache on film/selector/cutout changes without leaking private text", () => {
    const refA = {
      kind: "shot_frame",
      shot_id: "s1",
      selector: { by: "seconds", at_s: 1.0 },
      label: "Mara",
      subject: "secret private red wool coat description",
    }
    const refB = { ...refA, selector: { by: "seconds", at_s: 3.0 } }
    const film1 = {
      id: "film-1",
      shot: "s1",
      number: 1,
      plays: true,
      suits: true,
      offset: 0,
      holds: 120,
      frames: 120,
      main: { output: "video", path: "/v1/files/f1.mp4", sha256: "1".repeat(64), field: "video", frames: 120, fps: 24 },
    }
    const film2 = { ...film1, id: "film-2", main: { ...film1.main, sha256: "2".repeat(64) } }
    const s2Film = { ...film1, id: "film-s2", shot: "s2" }

    // Unrendered source shot -> null (no HTTP request issued)
    assert.equal(shotRefPictureVersion(refA, undefined, []), null)

    const v1 = shotRefPictureVersion(refA, film1, [], "draft")
    const v2 = shotRefPictureVersion(refB, film1, [], "draft")
    const vFilm = shotRefPictureVersion(refA, film2, [], "draft")
    const vCutoutLanded = shotRefPictureVersion(refA, film1, [s2Film], "ready")

    assert.ok(v1 && /^[0-9a-f]{8}$/.test(v1))
    assert.notEqual(v1, v2, "timestamp change must bust version key")
    assert.notEqual(v1, vFilm, "source film change must bust version key")
    assert.notEqual(v1, vCutoutLanded, "rendering the shot (landing cutout) must bust version key")

    const client = new Client({}, { signedOut() {}, attempt() {} })
    const url = client.shotRefPicture("proj-1", "Scene 1", "s2", 0, v1)
    assert.equal(url, `/v1/projects/proj-1/assets/Scene%201/shots/s2/refs/0/picture?v=${v1}`)
    assert.equal(url.includes("secret"), false, "private subject text must never leak into URL")
  })
})

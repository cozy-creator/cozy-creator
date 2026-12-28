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
  classifySavedPlan,
  digestOf,
  initialPlan,
  planAsV1View,
  rateOf,
  sourceFrames,
  spanAt,
  splitAt,
  upgradePlan,
  validPlan,
  validPlanV1,
  validPlanV2,
} = await import("../src/canvas/timeline/videoPlan.ts")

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

  it("validates ContinuityLedger and unified ShotAnchor references (cl-1848)", () => {
    const valid = {
      version: 2,
      fps: { num: 24, den: 1 },
      frames: 240,
      shots: [
        { id: "shot_1", frames: 120, prompt: "Elena walks in the rain" },
        {
          id: "shot_2",
          frames: 120,
          prompt: "Elena looks back",
          refs: [
            {
              kind: "shot_anchor",
              key: "elena_anchor",
              from_shot: "shot_1",
              at: { kind: "auto" },
              mode: { mode: "subject_cutout", subject: "Elena in yellow raincoat" },
              role: "returns_subject",
              description: "Elena in yellow raincoat",
              added_by: "qwen4",
            },
          ],
        },
      ],
      clips: [
        { id: "c1", shot_id: "shot_1", track: "V1", at: 0, in: 0, out: 120 },
        { id: "c2", shot_id: "shot_2", track: "V1", at: 120, in: 0, out: 120 },
      ],
      continuity: {
        version: 1,
        revision: 1,
        setting: { location: "Rainy alley", lighting: "neon reflections" },
        entities: [
          {
            id: "elena",
            name: "Elena",
            kind: "character",
            origin: { kind: "invented_in_shot", shot_id: "shot_1", take_id: "tk_1" },
            appearance: "yellow raincoat",
            user_locked: true,
          },
        ],
        state_log: [
          {
            shot_id: "shot_1",
            take_id: "tk_1",
            observed_at_ms: 1000,
            summary: "Elena enters alley",
            source: "vlm_observed",
          },
        ],
      },
    }
    assert.equal(validPlanV2(valid), true)

    // Rejects `auto` time with `frame` mode
    assert.equal(
      validPlanV2({
        ...valid,
        shots: [
          valid.shots[0],
          {
            ...valid.shots[1],
            refs: [
              {
                kind: "shot_anchor",
                key: "bad_frame",
                from_shot: "shot_1",
                at: { kind: "auto" },
                mode: { mode: "frame" },
                role: "world_state",
                added_by: "user",
              },
            ],
          },
        ],
      }),
      false,
    )

    // Rejects invalid ContinuityLedger version
    assert.equal(validPlanV2({ ...valid, continuity: { ...valid.continuity, version: 2 } }), false)

    // Parity with Rust & JSON Schema: exact ID dedupe (`red_lamp` + `red-lamp` both allowed),
    // empty `name` allowed, slug regex enforced, entity kind/origin + state_log fields + deltas <= 12,
    // AnchorTime::Auto `from_s < until_s`, and ShotAnchor.key forbids `<` / `>` / `\n`.
    assert.equal(
      validPlanV2({
        ...valid,
        continuity: {
          ...valid.continuity,
          setting: {
            location: "Bar",
            props: [
              { id: "red_lamp", name: "", position: "left", state: "lit" },
              { id: "red-lamp", name: "Second lamp", position: "right", state: "off" },
            ],
          },
          entities: [
            { id: "hero_1", name: "", kind: "character", origin: { kind: "planned" } },
            { id: "hero-1", name: "Double", kind: "character", origin: { kind: "user_referenced", mention: "<Hero>" } },
          ],
        },
      }),
      true,
    )
    // Rejects uppercase/bad slug IDs
    assert.equal(
      validPlanV2({
        ...valid,
        continuity: {
          ...valid.continuity,
          entities: [{ id: "BadSlug!", name: "Elena", kind: "character", origin: { kind: "planned" } }],
        },
      }),
      false,
    )
    // Rejects invalid entity kind or origin
    assert.equal(
      validPlanV2({
        ...valid,
        continuity: {
          ...valid.continuity,
          entities: [{ id: "elena", name: "Elena", kind: "vehicle", origin: { kind: "planned" } }],
        },
      }),
      false,
    )
    assert.equal(
      validPlanV2({
        ...valid,
        continuity: {
          ...valid.continuity,
          entities: [{ id: "elena", name: "Elena", kind: "character", origin: { kind: "invented_in_shot", shot_id: "shot_1" } }],
        },
      }),
      false,
    )
    // Rejects state_log missing required fields or >12 deltas
    assert.equal(
      validPlanV2({
        ...valid,
        continuity: {
          ...valid.continuity,
          state_log: [{ shot_id: "shot_1", summary: "missing take_id/observed_at_ms/source" }],
        },
      }),
      false,
    )
    assert.equal(
      validPlanV2({
        ...valid,
        continuity: {
          ...valid.continuity,
          state_log: [{ ...valid.continuity.state_log[0], deltas: Array.from({ length: 13 }, (_, i) => `d${i}`) }],
        },
      }),
      false,
    )
    // Rejects AnchorTime::Auto with from_s >= until_s and ShotAnchor.key with angle brackets
    assert.equal(
      validPlanV2({
        ...valid,
        shots: [
          valid.shots[0],
          {
            ...valid.shots[1],
            refs: [{ ...valid.shots[1].refs[0], at: { kind: "auto", from_s: 4.0, until_s: 2.0 } }],
          },
        ],
      }),
      false,
    )
    assert.equal(
      validPlanV2({
        ...valid,
        shots: [
          valid.shots[0],
          {
            ...valid.shots[1],
            refs: [{ ...valid.shots[1].refs[0], key: "<elena>" }],
          },
        ],
      }),
      false,
    )
  })
})

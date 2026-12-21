import assert from "node:assert/strict"
import { describe, it } from "node:test"
import {
  assertBrowserKeyframesValid, assertComposedCutTake, assertGeneratedTakeAndRunMatch, assertMediaInspection,
  assertPromptAlignment, assertRenderNdjsonClean, buildVideoShotYaml, computeRgbaFrameDelta, computeRgbaFrameStats,
  extractBoundPromptText, toolMatches, type InspectReport, type RunRecord, type TakeRecord,
} from "./video-verify.ts"

const PROMPT =
  "Bright sunlit blue sky over turquoise ocean waves crashing continuously against a red-and-white coastal lighthouse on dark cliff rocks, smooth tracking shot, roaring surf audio"
const ANCHORS = [
  ["lighthouse", "beacon"],
  ["ocean", "sea", "wave", "waves", "surf", "coast", "coastal", "shore"],
  ["rock", "rocks", "cliff", "cliffs", "sunlit", "sun", "sky", "daylight", "bright"],
]

function makeRgba(width: number, height: number, phase: number, flatGray?: number): Uint8Array {
  const buf = new Uint8Array(width * height * 4)
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const i = (y * width + x) * 4
      if (flatGray != null) { buf[i] = buf[i + 1] = buf[i + 2] = flatGray; buf[i + 3] = 255; continue }
      const sky = y < height / 2
      buf[i] = sky ? 80 + ((x + phase * 17) % 100) : 20 + ((x * 2 + phase * 23) % 180)
      buf[i + 1] = sky ? 160 + ((y + phase * 11) % 80) : 90 + ((y * 3 + phase * 19) % 120)
      buf[i + 2] = sky ? 235 : 140 + ((x + y + phase * 29) % 110)
      buf[i + 3] = 255
    }
  }
  return buf
}

const validTake = (o: Partial<TakeRecord> = {}): TakeRecord => ({
  number: 1, state: "done", id: "take-new-001", origin: "generated", run: 7, run_id: "run-abc",
  tool: "ltx-2.5/generate@0.4.0", availability: "local", sha256: "sha256:" + "a".repeat(64),
  fields: { prompt: PROMPT }, warnings: [], ...o,
})
const validRun = (o: Partial<RunRecord> = {}): RunRecord => ({
  id: "run-abc", number: 7, target: "ltx-2.5/generate@0.4.0", machine: "pod-5090", status: "completed",
  created_at_ms: 1_700_000_005_000, execution_ms: 18_400, memo: { memoized: false }, warnings: [], adjustments: [],
  request: { target: "ltx-2.5/generate@0.4.0", input: { prompt: PROMPT, duration_s: 3, audio: true }, seed: 4242 }, ...o,
})
const validInspect = (o: Partial<InspectReport> = {}): InspectReport => ({
  take: "shot.1", take_id: "take-new-001", sha256: "sha256:" + "a".repeat(64), rev: "deadbeef",
  duration_s: 3.0, frames: 72, samples: [{ frame: 0, time_s: 0, cell: 0 }],
  motion: { mean_change: 0.024, peak_frame: 18, peak_time_s: 0.75, peak_change: 0.085 },
  audio: { present: true, sample_rate: 48_000, channels: 2, peak_dbfs: -6.2, integrated_lufs: -18.5, silence_s: 0.0 }, ...o,
})

describe("UI-4 content verification mutations", () => {
  it("builds valid YAML for ltx-2.5 and minimax-h3 with zero retired fields", () => {
    const ltx = buildVideoShotYaml("shot", "ltx-2.5/generate", PROMPT, 123)
    assert.equal(ltx.expectedDurationS, 3)
    assert.equal(ltx.expectAudio, true)
    assert.match(ltx.yaml, /audio: true/)
    const h3 = buildVideoShotYaml("shot", "minimax-h3/generate", PROMPT, 123)
    assert.equal(h3.expectedDurationS, 5)
    assert.equal(h3.expectAudio, true)
    assert.match(h3.yaml, /turbo: true/)
    for (const retired of ["instructions:", "summary:", "beats:", "soundscape:", "music:"]) assert.ok(!h3.yaml.includes(retired))
    assert.equal(toolMatches("cozy/ltx-2.5/generate@0.4.0", "ltx-2.5/generate"), true)
    assert.equal(toolMatches("evil-ltx-2.5/generate", "ltx-2.5/generate"), false)
  })

  it("rejects empty prompt, #5054 single-letter token garbage, and wrong-subject prompts", () => {
    assert.throws(() => assertPromptAlignment({ expectedPrompt: PROMPT, persistedPrompt: "", submittedPrompt: PROMPT, requiredAnchorGroups: ANCHORS }), /missing or empty/)
    assert.throws(() => assertPromptAlignment({ expectedPrompt: PROMPT, persistedPrompt: PROMPT, submittedPrompt: "", requiredAnchorGroups: ANCHORS }), /empty or truncated/)
    const garbage5054 = Array.from({ length: 80 }, (_, i) => String.fromCharCode(97 + (i % 26))).join(" ")
    assert.throws(() => assertPromptAlignment({ expectedPrompt: PROMPT, persistedPrompt: PROMPT, submittedPrompt: garbage5054, requiredAnchorGroups: ANCHORS }), /corrupted\/garbage/)
    assert.throws(() => assertPromptAlignment({ expectedPrompt: PROMPT, persistedPrompt: PROMPT, submittedPrompt: "Close-up portrait of a smiling woman standing in a warmly lit indoor studio", requiredAnchorGroups: ANCHORS }), /semantic keyword match/)
    const h3Prompt = extractBoundPromptText({ prompt: { text: "A sunlit coastal beacon stands on dark cliffs while turquoise ocean waves crash and roar below.", references: [] } })
    assert.equal(assertPromptAlignment({ expectedPrompt: PROMPT, persistedPrompt: PROMPT, submittedPrompt: h3Prompt, requiredAnchorGroups: ANCHORS }).matchedAnchorGroups.length, 3)
  })

  it("rejects stale/memoized/wrong-model runs and option_retired signals", () => {
    const base = { take: validTake(), run: validRun(), expectedTool: "ltx-2.5/generate", expectedMachine: "pod-5090", expectedPrompt: PROMPT, requiredAnchorGroups: ANCHORS, expectedSeed: 4242, testStartedAtMs: 1_700_000_000_000 }
    assert.doesNotThrow(() => assertGeneratedTakeAndRunMatch(base))
    assert.throws(() => assertGeneratedTakeAndRunMatch({ ...base, run: validRun({ memo: { memoized: true } }) }), /memoized/)
    assert.throws(() => assertGeneratedTakeAndRunMatch({ ...base, run: validRun({ created_at_ms: 1_699_999_000_000 }) }), /stale/)
    assert.throws(() => assertGeneratedTakeAndRunMatch({ ...base, run: validRun({ target: "qwen-image-2/image" }) }), /Run target.*!=/)
    assert.throws(() => assertGeneratedTakeAndRunMatch({ ...base, take: validTake({ warnings: ["option_retired: beats"] }) }), /option_retired/)
    assert.throws(() => assertRenderNdjsonClean('{"type":"asked","said":[{"level":"warn","message":"option_retired"}]}\n', "shot"), /option_retired/)
  })

  it("rejects frozen, blank, truncated, silent-audio, and missing-audio media", () => {
    const opts = { label: "shot.1", expectedTakeId: "take-new-001", expectedSha256: "sha256:" + "a".repeat(64), minFrames: 36, minDurationS: 2.25, maxDurationS: 4.05, requireAudio: true }
    assert.doesNotThrow(() => assertMediaInspection(validInspect(), opts))
    assert.throws(() => assertMediaInspection(validInspect({ frames: 1, duration_s: 0.04 }), opts), /frame count/)
    assert.throws(() => assertMediaInspection(validInspect({ duration_s: 0.5 }), opts), /duration/)
    assert.throws(() => assertMediaInspection(validInspect({ motion: { mean_change: 0, peak_frame: 1, peak_time_s: 0.04, peak_change: 0 } }), opts), /frozen/)
    assert.throws(() => assertMediaInspection(validInspect({ audio: { present: false } }), opts), /missing required audio/)
    assert.throws(() => assertMediaInspection(validInspect({ audio: { present: true, sample_rate: 48_000, channels: 2, peak_dbfs: -90, integrated_lufs: -70, silence_s: 3.0 } }), opts), /silent/)

    const f0 = makeRgba(80, 45, 0), f1 = makeRgba(80, 45, 3), f2 = makeRgba(80, 45, 6)
    const kfs = [
      { label: "start", timeS: 0.1, pngPath: "s.png", stats: computeRgbaFrameStats(f0, 640, 360, 80, 45) },
      { label: "mid", timeS: 1.5, pngPath: "m.png", stats: computeRgbaFrameStats(f1, 640, 360, 80, 45) },
      { label: "end", timeS: 2.8, pngPath: "e.png", stats: computeRgbaFrameStats(f2, 640, 360, 80, 45) },
    ]
    const deltas = [computeRgbaFrameDelta("start", f0, "mid", f1), computeRgbaFrameDelta("mid", f1, "end", f2)]
    assert.doesNotThrow(() => assertBrowserKeyframesValid(kfs, deltas, { label: "shot", minFrames: 3, requireDaylightColorSanity: true }))
    assert.throws(() => assertBrowserKeyframesValid(kfs, [computeRgbaFrameDelta("start", f0, "mid", f0)], { label: "shot", minFrames: 3 }), /frozen\/static/)
    const flat = makeRgba(80, 45, 0, 128)
    assert.throws(() => assertBrowserKeyframesValid([{ label: "start", timeS: 0.1, pngPath: "s.png", stats: computeRgbaFrameStats(flat, 640, 360, 80, 45) }], deltas, { label: "shot", minFrames: 1 }), /blank\/flat/)
  })

  it("verifies composed cut provenance against shot.1 sha256", () => {
    const shotSha = "sha256:" + "a".repeat(64), cutSha = "sha256:" + "b".repeat(64)
    assert.doesNotThrow(() => assertComposedCutTake({ cutTake: validTake({ id: "cut-001", origin: "composed", sha256: cutSha, clips: [{ clip: "<shot.1>", out: 36, sha256: shotSha }] }), shotTakeId: "take-new-001", shotSha256: shotSha, expectedOutFrames: 36 }))
    assert.throws(() => assertComposedCutTake({ cutTake: validTake({ id: "cut-001", origin: "composed", sha256: cutSha, clips: [{ clip: "<shot.1>", out: 36, sha256: "sha256:" + "c".repeat(64) }] }), shotTakeId: "take-new-001", shotSha256: shotSha, expectedOutFrames: 36 }), /exact sha256/)
  })
})

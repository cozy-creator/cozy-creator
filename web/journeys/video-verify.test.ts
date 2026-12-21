import assert from "node:assert/strict"
import fs from "node:fs"
import os from "node:os"
import path from "node:path"
import { describe, it } from "node:test"
import { inflateSync } from "node:zlib"
import {
  assertBrowserKeyframesValid, assertComposedCutTake, assertGeneratedTakeAndRunMatch, assertMediaInspection,
  assertPromptAlignment, assertRenderNdjsonClean, buildVideoShotYaml, computeRgbaFrameDelta, computeRgbaFrameStats,
  extractBoundPromptText, toolMatches, type InspectReport, type RunRecord, type TakeRecord,
} from "./video-verify.ts"
import {
  assertVlmVisualContent, buildCozyRunVlmArgs, buildCozyRunVlmAskPayload, generateNegativeControlPng,
  parseCozyRunAskTexts, parseVlmJudgeVerdict, runVlmVisualJudge, VLM_VERDICT_JSON_SCHEMA, type VlmVerdict,
} from "./vlm-judge.ts"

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

const POS_VERDICT: VlmVerdict = {
  matches_subject: true, score_0_10: 8.5, observed_subject: "red-and-white lighthouse on dark cliff over turquoise waves",
  rationale: "Clearly shows the coastal lighthouse, sunlit sky, and crashing ocean surf.",
}
const NEG_REJECTED: VlmVerdict = {
  matches_subject: false, score_0_10: 0.5, observed_subject: "crimson and yellow geometric checkerboard pattern",
  rationale: "Abstract test pattern bears zero resemblance to the requested coastal lighthouse.",
}

describe("UI-4 VLM visual-content judge & mandatory negative control", () => {
  it("parses strict verdict JSON across <think>, fenced blocks, clamping, and rejects malformed output", () => {
    const fenced = `<think>Checking... {"matches_subject": false}</think>\n\`\`\`json\n{"matches_subject": true, "score_0_10": 11.5, "observed_subject": "coastal lighthouse", "rationale": "Exact match."}\n\`\`\``
    assert.deepEqual(parseVlmJudgeVerdict(fenced), { matches_subject: true, score_0_10: 10, observed_subject: "coastal lighthouse", rationale: "Exact match." })
    assert.equal(parseVlmJudgeVerdict('{"matches_subject":false,"score_0_10":-3,"observed_subject":"blank","rationale":"Wrong."}').score_0_10, 0)
    assert.equal(parseVlmJudgeVerdict('<|channel>thought\nreasoning<channel|>{"matches_subject":true,"score_0_10":7,"observed_subject":"lighthouse","rationale":"Visible."}').score_0_10, 7)
    assert.throws(() => parseVlmJudgeVerdict(""), /empty response/)
    assert.throws(() => parseVlmJudgeVerdict("not json at all"), /Malformed VLM judge verdict/)
    assert.throws(() => parseVlmJudgeVerdict('{"matches_subject":"yes","score_0_10":8,"observed_subject":"x","rationale":"y"}'), /matches_subject must be boolean/)
    assert.throws(() => parseVlmJudgeVerdict('{"matches_subject":true,"score_0_10":"8","observed_subject":"x","rationale":"y"}'), /score_0_10 must be finite number/)
    assert.throws(() => parseVlmJudgeVerdict('{"matches_subject":true,"score_0_10":8,"observed_subject":"  ","rationale":"y"}'), /observed_subject/)
    assert.throws(() => parseVlmJudgeVerdict('{"matches_subject":true,"score_0_10":8,"observed_subject":"x"}'), /rationale/)
  })

  it("constructs exact qwen4/ask catalog payload and CLI args with zero retired keys", () => {
    const payload = buildCozyRunVlmAskPayload([
      { text: "Judge shot.1", images: ["/tmp/shot_start.png", "/tmp/shot_end.png"] },
      { text: "Judge neg", images: ["/tmp/neg.png"] },
    ], { seed: 4242, maxTokens: 384, temperature: 0 })
    assert.equal(payload.thinking, false); assert.equal(payload.temperature, 0); assert.equal(payload.max_tokens, 384); assert.equal(payload.seed, 4242)
    assert.deepEqual(payload.schema, VLM_VERDICT_JSON_SCHEMA)
    assert.deepEqual(payload.prompts[0], { text: "Judge shot.1", images: ["/tmp/shot_start.png", "/tmp/shot_end.png"], videos: [] })
    assert.equal("instructions" in payload || "prompt" in payload || "images" in payload, false)
    assert.deepEqual(buildCozyRunVlmArgs("qwen4/ask", "/tmp/req.json", "pod-5090"), ["run", "qwen4/ask", "--input", "/tmp/req.json", "--json", "-y", "--on", "pod-5090"])
    assert.throws(() => buildCozyRunVlmArgs("--evil", "/tmp/req.json", "pod-5090"), /must not start with "-"/)
  })

  it("parses cozy run NDJSON texts while ignoring run.log and surfacing run.failed", () => {
    const ndjson = '{"type":"run.created","run":{"status":"queued"}}\n{"type":"run.log","text":"loading..."}\n{"type":"run.completed","run":{"status":"completed","result":{"texts":["a","b"]}}}\n'
    assert.deepEqual(parseCozyRunAskTexts(ndjson, 2), ["a", "b"])
    assert.throws(() => parseCozyRunAskTexts(ndjson, 4), /returned 2 text\(s\), expected 4/)
    assert.throws(() => parseCozyRunAskTexts('{"type":"run.failed","run":{"reason":{"code":"oom","message":"VRAM exhausted"}}}', 1), /VRAM exhausted/)
  })

  it("enforces positive match AND fails loudly on wrong-subject video or rubber-stamp negative controls", () => {
    const ok = { positiveShot: POS_VERDICT, positiveCut: POS_VERDICT, negativePromptVerdict: NEG_REJECTED, negativeImageVerdict: NEG_REJECTED }
    assert.doesNotThrow(() => assertVlmVisualContent(ok))
    assert.throws(() => assertVlmVisualContent({ ...ok, positiveShot: { ...POS_VERDICT, matches_subject: false, score_0_10: 2 } }), /check FAILED for shot\.1/)
    assert.throws(() => assertVlmVisualContent({ ...ok, positiveCut: { ...POS_VERDICT, score_0_10: 4.5 } }), /check FAILED for cut\.1/)
    assert.throws(() => assertVlmVisualContent({ ...ok, negativePromptVerdict: POS_VERDICT }), /negative control FAILED.*wrong-subject prompt/)
    assert.throws(() => assertVlmVisualContent({ ...ok, negativeImageVerdict: { ...NEG_REJECTED, score_0_10: 5 } }), /negative control FAILED.*synthetic PNG/)
  })

  it("generates a valid decodable negative-control PNG and runs end-to-end via stubbed CLI + OpenAI HTTP", async () => {
    const png = generateNegativeControlPng(64, 64)
    assert.deepEqual(png.subarray(0, 8), Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]))
    assert.equal(png.subarray(12, 16).toString("ascii"), "IHDR")
    assert.equal(png.readUInt32BE(16), 64); assert.equal(png.readUInt32BE(20), 64)
    const idatLen = png.readUInt32BE(33)
    assert.equal(png.subarray(37, 41).toString("ascii"), "IDAT")
    assert.equal(inflateSync(png.subarray(41, 41 + idatLen)).length, 64 * (1 + 64 * 3))

    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "ui4-vlm-test-"))
    try {
      const shotPng = path.join(tmp, "shot.png"), cutPng = path.join(tmp, "cut.png")
      fs.writeFileSync(shotPng, png); fs.writeFileSync(cutPng, png)
      const cliOut = JSON.stringify({ type: "run.completed", run: { status: "completed", result: { texts: [POS_VERDICT, POS_VERDICT, NEG_REJECTED, NEG_REJECTED].map((v) => JSON.stringify(v)) } } }) + "\n"
      let capturedArgs: string[] = []
      const receipt = await runVlmVisualJudge({
        machine: "pod-5090", projectDir: tmp, evidenceDir: tmp, targetPrompt: PROMPT, shotImagePaths: [shotPng], cutImagePaths: [cutPng],
        config: { vlmTool: "qwen4/ask", vlmUrl: null, seed: 77 },
        runCozyCli: (args) => {
          capturedArgs = args
          const req = JSON.parse(fs.readFileSync(args[args.indexOf("--input") + 1], "utf8")) as { prompts: unknown[]; thinking: boolean }
          assert.equal(req.prompts.length, 4); assert.equal(req.thinking, false)
          return cliOut
        },
      })
      assert.equal(capturedArgs[1], "qwen4/ask"); assert.equal(receipt.backend, "cozy_run")
      assert.equal(receipt.positive_shot.matches_subject, true); assert.equal(receipt.negative_control.control_rejected, true)
      assert.ok(fs.existsSync(receipt.negative_control.negative_image_path))

      // Rubber-stamp CLI response must fail runVlmVisualJudge loudly.
      await assert.rejects(() => runVlmVisualJudge({
        machine: "pod-5090", projectDir: tmp, evidenceDir: tmp, targetPrompt: PROMPT, shotImagePaths: [shotPng], cutImagePaths: [cutPng],
        config: { vlmTool: "qwen4/ask", vlmUrl: null, seed: 77 },
        runCozyCli: () => JSON.stringify({ type: "run.completed", run: { status: "completed", result: { texts: [POS_VERDICT, POS_VERDICT, POS_VERDICT, POS_VERDICT].map((v) => JSON.stringify(v)) } } }) + "\n",
      }), /negative control FAILED/)

      let httpCalls = 0
      const httpReceipt = await runVlmVisualJudge({
        machine: "pod-5090", projectDir: tmp, evidenceDir: tmp, targetPrompt: PROMPT, shotImagePaths: [shotPng], cutImagePaths: [cutPng],
        config: { vlmUrl: "http://127.0.0.1:8080/v1", vlmModel: "qwen4-35b", seed: 77 },
        runCozyCli: () => { throw new Error("CLI must not run when vlmUrl is set") },
        fetchFn: async (url, init) => {
          assert.equal(url, "http://127.0.0.1:8080/v1/chat/completions")
          assert.equal((JSON.parse(init.body) as { messages: unknown[] }).messages.length, 2)
          const verdict = httpCalls++ < 2 ? POS_VERDICT : NEG_REJECTED
          return { ok: true, status: 200, text: async () => JSON.stringify({ choices: [{ message: { content: JSON.stringify(verdict) } }] }) }
        },
      })
      assert.equal(httpCalls, 4); assert.equal(httpReceipt.backend, "openai_http"); assert.equal(httpReceipt.negative_control.control_rejected, true)
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true })
    }
  })
})

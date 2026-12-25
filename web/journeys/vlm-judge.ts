import fs from "node:fs"
import path from "node:path"
import { deflateSync } from "node:zlib"

const MIN_POSITIVE_SCORE = 6
const MAX_NEGATIVE_SCORE = 3
const NEGATIVE_CONTROL_PROMPT =
  "A bright white polar bear walking across an arctic glacier in broad daylight"
const VLM_JUDGE_SYSTEM_PROMPT =
  "You are a strict visual content verifier for an automated video-generation end-to-end test. " +
  "Judge ONLY what is visibly depicted in the supplied image(s). Never assume unseen elements. " +
  "Return ONLY a JSON object with keys: matches_subject (boolean), score_0_10 (number 0-10), " +
  "observed_subject (concise plain description of what is visibly shown), and rationale (1-2 sentences)."
const VERDICT_SCHEMA = {
  type: "object",
  properties: { matches_subject: { type: "boolean" }, score_0_10: { type: "number" }, observed_subject: { type: "string" }, rationale: { type: "string" } },
  required: ["matches_subject", "score_0_10", "observed_subject", "rationale"],
  additionalProperties: false,
}

export interface VlmPromptTurn { text: string; images: string[] }
export interface VlmVerdict { matches_subject: boolean; score_0_10: number; observed_subject: string; rationale: string }
export interface VlmPositiveVerdictRecord extends VlmVerdict { images_sent: string[] }
export interface VlmVisualContentReceipt {
  min_positive_score: number; max_negative_score: number; target_prompt: string
  positive_shot: VlmPositiveVerdictRecord; positive_cut: VlmPositiveVerdictRecord
  negative_control: {
    negative_prompt: string; negative_image_path: string; negative_prompt_images_sent: string[]
    negative_image_verdict: VlmVerdict; negative_prompt_verdict: VlmVerdict
  }
}
export interface RunVlmVisualJudgeParams {
  evidenceDir: string; targetPrompt: string
  shotImagePaths: string[]; cutImagePaths: string[]; seed: number
  /** Runs the model on a file with its inputs and gives back what `cozy run --json` printed. */
  ask: (inputs: string) => string
}

const CRC32_TABLE = (() => {
  const t = new Uint32Array(256)
  for (let i = 0; i < 256; i += 1) { let c = i; for (let k = 0; k < 8; k += 1) c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; t[i] = c >>> 0 }
  return t
})()

function pngChunk(type: string, data: Uint8Array): Buffer {
  const len = Buffer.alloc(4); len.writeUInt32BE(data.length, 0)
  const typeBuf = Buffer.from(type, "ascii"), body = Buffer.concat([typeBuf, data])
  let c = 0xffffffff
  for (let i = 0; i < body.length; i += 1) c = CRC32_TABLE[(c ^ body[i]) & 0xff] ^ (c >>> 8)
  const crc = Buffer.alloc(4); crc.writeUInt32BE((c ^ 0xffffffff) >>> 0, 0)
  return Buffer.concat([len, body, crc])
}

/** Generate a crisp 256x256 crimson/yellow geometric checkerboard+stripes PNG (zero external assets). */
export function generateNegativeControlPng(width = 256, height = 256): Buffer {
  if (!Number.isInteger(width) || !Number.isInteger(height) || width < 32 || height < 32) {
    throw new Error(`Invalid negative-control PNG dimensions: ${width}x${height}`)
  }
  const ihdr = Buffer.alloc(13); ihdr.writeUInt32BE(width, 0); ihdr.writeUInt32BE(height, 4); ihdr[8] = 8; ihdr[9] = 2
  const stride = 1 + width * 3, raw = Buffer.alloc(stride * height)
  for (let y = 0; y < height; y += 1) {
    const rowOff = y * stride, ty = y >> 5
    const darkRow = (y & 31) < 3 || ((ty & 1) === 1 && (y & 15) >= 6 && (y & 15) <= 9)
    for (let x = 0; x < width; x += 1) {
      const p = rowOff + 1 + x * 3
      if (darkRow || (x & 31) < 3) { raw[p] = 20; raw[p + 1] = 20; raw[p + 2] = 20 }
      else if ((((x >> 5) + ty) & 1) === 0) { raw[p] = 220; raw[p + 1] = 24; raw[p + 2] = 48 }
      else { raw[p] = 255; raw[p + 1] = 224; raw[p + 2] = 24 }
    }
  }
  const sig = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])
  return Buffer.concat([sig, pngChunk("IHDR", ihdr), pngChunk("IDAT", deflateSync(raw)), pngChunk("IEND", Buffer.alloc(0))])
}

export function buildVlmSubjectJudgePrompt(expectedPrompt: string, imageCount: number, clipLabel: string): string {
  return (
    `You are given ${imageCount} image(s) extracted from "${clipLabel}" (contact sheet and/or ordered video frames).\n` +
    `Expected subject prompt: ${expectedPrompt}\n\n` +
    "Judge strictly whether the visible pixels depict the primary subject and setting described in the expected prompt:\n" +
    "- Set matches_subject=true and score_0_10 >= 6 ONLY if the primary subject and setting genuinely match.\n" +
    "- Set matches_subject=false and score_0_10 <= 3 if the images show an unrelated subject/scene, an abstract or geometric pattern, blank/corrupted frames, or omit the core subject.\n" +
    'Respond ONLY with valid JSON: {"matches_subject": <boolean>, "score_0_10": <0-10>, "observed_subject": "<what is visibly shown>", "rationale": "<1-2 sentences>"}'
  )
}

export function stripReasoningAndPreamble(raw: string): string {
  return raw.replace(/<think>[\s\S]*?<\/think>/gi, "").replace(/<think>[\s\S]*$/gi, "").replace(/<\|channel>thought[\s\S]*?<channel\|>/gi, "").trim()
}

function collectBalancedJsonObjects(text: string): string[] {
  const found: string[] = []
  for (let idx = 0; idx < text.length;) {
    const start = text.indexOf("{", idx)
    if (start < 0) break
    let depth = 0, inStr = false, escaped = false, end = -1
    for (let i = start; i < text.length; i += 1) {
      const ch = text[i]
      if (inStr) { if (escaped) escaped = false; else if (ch === "\\") escaped = true; else if (ch === '"') inStr = false }
      else if (ch === '"') inStr = true
      else if (ch === "{") depth += 1
      else if (ch === "}" && --depth === 0) { end = i; break }
    }
    if (end < 0) break
    found.push(text.slice(start, end + 1)); idx = end + 1
  }
  return found
}

/** Parse and strictly validate a VLM verdict JSON object, stripping `<think>` blocks and code fences. */
export function parseVlmJudgeVerdict(rawText: string): VlmVerdict {
  const cleaned = stripReasoningAndPreamble(rawText)
  if (!cleaned) throw new Error("VLM judge returned empty response")
  const candidates: string[] = []
  for (const m of cleaned.matchAll(/```(?:json)?\s*([\s\S]*?)```/gi)) if (m[1]) candidates.push(...collectBalancedJsonObjects(m[1]))
  candidates.push(...collectBalancedJsonObjects(cleaned))
  let lastErr = "no JSON object found"
  for (const candidate of candidates) {
    let parsed: unknown
    try { parsed = JSON.parse(candidate) } catch (e) { lastErr = e instanceof Error ? e.message : String(e); continue }
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) { lastErr = "verdict is not a JSON object"; continue }
    const o = parsed as Record<string, unknown>
    if (typeof o.matches_subject !== "boolean") { lastErr = "matches_subject must be boolean"; continue }
    if (typeof o.score_0_10 !== "number" || !Number.isFinite(o.score_0_10)) { lastErr = "score_0_10 must be finite number"; continue }
    if (typeof o.observed_subject !== "string" || !o.observed_subject.trim()) { lastErr = "observed_subject must be non-empty string"; continue }
    if (typeof o.rationale !== "string" || !o.rationale.trim()) { lastErr = "rationale must be non-empty string"; continue }
    return {
      matches_subject: o.matches_subject, score_0_10: Math.min(10, Math.max(0, o.score_0_10)),
      observed_subject: o.observed_subject.trim(), rationale: o.rationale.trim(),
    }
  }
  throw new Error(`Malformed VLM judge verdict (${lastErr}): ${rawText.slice(0, 300)}`)
}

export function assertVlmVisualContent(params: {
  positiveShot: VlmVerdict; positiveCut: VlmVerdict; negativePromptVerdict: VlmVerdict; negativeImageVerdict: VlmVerdict
}): void {
  const checkNeg = (label: string, v: VlmVerdict) => {
    if (v.matches_subject || v.score_0_10 > MAX_NEGATIVE_SCORE) {
      throw new Error(`VLM negative control FAILED (${label} was NOT rejected — rubber-stamp judge!): matches_subject=${v.matches_subject}, score_0_10=${v.score_0_10} (required <= ${MAX_NEGATIVE_SCORE}), observed=${JSON.stringify(v.observed_subject)}, rationale=${JSON.stringify(v.rationale)}`)
    }
  }
  const checkPos = (label: string, v: VlmVerdict) => {
    if (!v.matches_subject || v.score_0_10 < MIN_POSITIVE_SCORE) {
      throw new Error(`VLM visual content check FAILED for ${label}: matches_subject=${v.matches_subject}, score_0_10=${v.score_0_10} (required >= ${MIN_POSITIVE_SCORE}), observed=${JSON.stringify(v.observed_subject)}, rationale=${JSON.stringify(v.rationale)}`)
    }
  }
  checkNeg("wrong-subject prompt on shot.1", params.negativePromptVerdict)
  checkNeg("wrong-subject synthetic PNG on target prompt", params.negativeImageVerdict)
  checkPos("shot.1", params.positiveShot)
  checkPos("cut.1", params.positiveCut)
}

/** Ask every question in one run and return the answers in order. */
function askAboutImages(turns: VlmPromptTurn[], params: RunVlmVisualJudgeParams): string[] {
  const request = path.join(params.evidenceDir, "vlm_judge_request.json")
  fs.writeFileSync(request, JSON.stringify({
    prompts: turns.map((t) => ({ text: t.text, images: t.images })), system: VLM_JUDGE_SYSTEM_PROMPT,
    schema: VERDICT_SCHEMA, thinking: false, temperature: 0, max_tokens: 384, seed: params.seed,
  }))
  const printed = params.ask(request).trim().split("\n")
  const texts = (JSON.parse(printed[printed.length - 1]) as { run?: { result?: { texts?: string[] } } }).run?.result?.texts
  if (texts?.length !== turns.length) throw new Error(`the visual judge answered ${texts?.length ?? 0} of ${turns.length} questions: ${printed[printed.length - 1].slice(0, 300)}`)
  return texts
}

function assertExistingImages(label: string, paths: string[]): string[] {
  const resolved = paths.map((p) => path.resolve(p))
  if (!resolved.length) throw new Error(`VLM judge requires at least 1 image for ${label}`)
  for (const p of resolved) if (!fs.existsSync(p)) throw new Error(`VLM judge missing image for ${label}: ${p}`)
  return resolved
}

/** Judge `shot.1` and `cut.1`, with two controls that must be rejected: another subject, and a picture of nothing asked for. */
export function runVlmVisualJudge(params: RunVlmVisualJudgeParams): VlmVisualContentReceipt {
  const shotImages = assertExistingImages("shot.1", params.shotImagePaths), cutImages = assertExistingImages("cut.1", params.cutImagePaths)
  fs.mkdirSync(params.evidenceDir, { recursive: true })
  const negativeImagePath = path.resolve(path.join(params.evidenceDir, "vlm_negative_control.png"))
  fs.writeFileSync(negativeImagePath, generateNegativeControlPng(256, 256))

  const [positiveShot, positiveCut, negativePromptVerdict, negativeImageVerdict] = askAboutImages([
    { text: buildVlmSubjectJudgePrompt(params.targetPrompt, shotImages.length, "shot.1"), images: shotImages },
    { text: buildVlmSubjectJudgePrompt(params.targetPrompt, cutImages.length, "cut.1"), images: cutImages },
    { text: buildVlmSubjectJudgePrompt(NEGATIVE_CONTROL_PROMPT, shotImages.length, "shot.1 (negative-prompt control)"), images: shotImages },
    { text: buildVlmSubjectJudgePrompt(params.targetPrompt, 1, "negative-control synthetic pattern"), images: [negativeImagePath] },
  ], params).map(parseVlmJudgeVerdict)
  const receipt: VlmVisualContentReceipt = {
    min_positive_score: MIN_POSITIVE_SCORE, max_negative_score: MAX_NEGATIVE_SCORE, target_prompt: params.targetPrompt,
    positive_shot: { ...positiveShot, images_sent: shotImages },
    positive_cut: { ...positiveCut, images_sent: cutImages },
    negative_control: {
      negative_prompt: NEGATIVE_CONTROL_PROMPT, negative_image_path: negativeImagePath, negative_prompt_images_sent: shotImages,
      negative_image_verdict: negativeImageVerdict, negative_prompt_verdict: negativePromptVerdict,
    },
  }
  fs.writeFileSync(path.join(params.evidenceDir, "vlm-judge-verdict.json"), JSON.stringify(receipt, null, 2) + "\n")
  assertVlmVisualContent({ positiveShot, positiveCut, negativePromptVerdict, negativeImageVerdict })
  return receipt
}
